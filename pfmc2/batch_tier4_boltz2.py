#!/usr/bin/env python3
"""Gated GPU batch pipeline for Tier-4 Boltz-2 co-folding expansion.

Targets the two specific biological regimes demonstrated to require explicit structural
co-folding beyond Tiers 1-3:
  1. Unmodeled human C2H2 zinc-finger motifs (`catalogue_v4/manifest.tsv` minus `atlas_v03`),
     automatically extracting each TF's C2H2 zinc-finger DBD array from UniProt, generating
     the HT-SELEX consensus duplex (+ 3-bp GC-balanced flanks) + Zn2+ ions, and pairing
     EVERY target with a mandatory composition-matched shuffled-DNA negative control.
  2. Tight composite heterodimers flagged by straight-DNA CAP-SELEX / crystal benchmarks
     (5 `POU + T-box` CAP-SELEX composites) using UniProt-cropped POU and T-box DBDs,
     also paired with composition-matched shuffled-DNA negative controls.

Enforces 4 mandatory Tier-4 acceptance gates (derived from the OSR1 shuffled-DNA control):
  - Gate 1: complex_pLDDT >= 0.90 AND confidence_score >= 0.90
  - Gate 2: Shuffled-DNA specificity delta: (conf_true - conf_shuf >= 0.05) OR (pLDDT_true - pLDDT_shuf >= 0.05)
  - Gate 3: Centered in-motif groove occupancy (>= 50% of motif columns with Major/Minor contact <= 4.5 A)
  - Gate 4: Strict Tier-4 provenance (evidence_flag=4, com_scope_flag=1, 12 experimental contact rows strictly ND,
            plus Row 26 body_sec6 and validated `_provenance.json` sidecar)

Supports `--dry-run` (CPU-safe manifest + YAML generation & validation), shared MSA
deduplication across identical protein sequences (`true` vs `shuf` + multi-motif TFs),
batched directory GPU inference, and `--shard i/N` for multi-GPU / SLURM arrays.
"""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import time
from datetime import date
from pathlib import Path

import numpy as np

from audit_tiered_atlas import validate_pfmc2_file
from benchmark_footprint_cooccupancy import _count_clashes
from dna_motif_vector import read_pfm, unit
from footprint import _heavy_atom_coords, format_body_sec6_row, read_pfmc2_footprint
from generate_pfmc2 import FORMAT_VERSION, ROOT, VERSION, _all_dna_strand, _detect_pdb_duplexes, _fmt_num, fetch, read_cif
from pilot_orthologs import fetch_human_uniprot_seq
from pilot_tier4_boltz2 import _rc_dna, analyze_single_tf_cif

C2H2_REGEX = re.compile(r"C.{2,4}C.{12}H.{3,5}H")
BASES = "ACGT"

# Verified human UniProt 1-based DBD boundaries (+5 aa flanks) for flagged POU + T-box CAP-SELEX dimers
POU_TBX_DBD_BOUNDS = {
    "POU2F1": ("P14859", 275, 443),  # POU-specific (280-354) + Homeobox (379-438)
    "POU4F1": ("Q01851", 256, 419),  # POU-specific (261-338) + Homeobox (356-415)
    "POU2F2": ("P09086", 190, 361),  # POU-specific (195-269) + Homeobox (297-356)
    "EOMES":  ("O95936", 271, 461),  # T-box (276-456)
    "TBX21":  ("Q9UL17", 136, 331),  # T-box (141-326)
}


def extract_c2h2_dbd(seq, *, flank_aa=6, max_fingers=12):
    """Extract contiguous/clustered C2H2 zinc-finger array from a human UniProt protein sequence."""
    hits = [(m.start(), m.end()) for m in C2H2_REGEX.finditer(seq)]
    if not hits:
        return None, 0
    # Group fingers separated by <= 45 aa into clusters and pick the largest cluster
    clusters = [[hits[0]]]
    for st, en in hits[1:]:
        if st - clusters[-1][-1][1] <= 45:
            clusters[-1].append((st, en))
        else:
            clusters.append([(st, en)])
    best = max(clusters, key=len)
    if len(best) > max_fingers:
        best = best[:max_fingers]
    lo = max(0, best[0][0] - flank_aa)
    hi = min(len(seq), best[-1][1] + flank_aa)
    return seq[lo:hi], len(best)


def pfm_to_logodds(pfm, pseudocount=0.10):
    """Convert a 4xW PFM to log2-odds PWM against uniform 0.25 background."""
    arr = np.asarray(pfm, dtype=np.float64)
    col_sums = np.maximum(arr.sum(axis=0, keepdims=True), 1e-12)
    probs = (arr / col_sums + pseudocount) / (1.0 + 4.0 * pseudocount)
    return np.log2(probs / 0.25)


def score_pfm_max_window(pfm, dna_seq, *, pseudocount=0.10):
    """Return (max_score_bits, best_pos, best_strand) across all sliding W-mer windows on both strands."""
    pwm = pfm_to_logodds(pfm, pseudocount=pseudocount)
    w = pwm.shape[1]
    base_map = {"A": 0, "C": 1, "G": 2, "T": 3}

    def _scan_one(seq):
        n = len(seq)
        if n < w:
            return -1e9, 0
        idx = [base_map.get(c, -1) for c in seq.upper()]
        best_s = -1e9
        best_p = 0
        for start in range(n - w + 1):
            s = 0.0
            valid = True
            for j in range(w):
                bi = idx[start + j]
                if bi < 0:
                    valid = False
                    break
                s += pwm[bi, j]
            if valid and s > best_s:
                best_s = s
                best_p = start
        return float(best_s), int(best_p)

    s_fwd, p_fwd = _scan_one(dna_seq)
    s_rc, p_rc = _scan_one(_rc_dna(dna_seq))
    if s_rc > s_fwd:
        return s_rc, p_rc, "-"
    return s_fwd, p_fwd, "+"


def _max_sliding_identity(cons, dna_seq):
    """Return maximum base-identity fraction of `cons` against any W-mer window in `dna_seq` (both strands)."""
    w = len(cons)
    if w == 0 or len(dna_seq) < w:
        return 0.0
    best = 0
    for strand_seq in (dna_seq.upper(), _rc_dna(dna_seq.upper())):
        for start in range(len(strand_seq) - w + 1):
            m = sum(a == b for a, b in zip(strand_seq[start : start + w], cons))
            if m > best:
                best = m
    return best / float(w)


def _max_homopolymer_run(seq):
    if not seq:
        return 0
    best = cur = 1
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best


def _seq_shannon_entropy(seq):
    if not seq:
        return 0.0
    n = len(seq)
    ent = 0.0
    for b in BASES:
        c = seq.count(b)
        if c > 0:
            p = c / n
            ent -= p * float(np.log2(p))
    return ent


def make_consensus_and_shuffled(pfm, *, flank="CGA", seed=42, n_shuffles=400):
    """Build consensus duplex + composition-matched shuffled-DNA control.

    Minimizes the maximum sliding-window PFM log-odds score across the full flanked duplex
    on both strands (breaking ties by sliding base identity and homopolymer run length),
    while strictly preserving the exact mononucleotide composition of the motif core.
    """
    w = pfm.shape[1]
    cons = "".join(BASES[int(np.argmax(pfm[:, i]))] for i in range(w))
    rng = np.random.default_rng(seed)
    chars = list(cons)
    best_shuf = None
    best_key = (1e18, 1.0, w + 1, w + 1)
    best_matches = w + 1
    for _ in range(n_shuffles):
        rng.shuffle(chars)
        cand = "".join(chars)
        full_cand = flank + cand + flank
        # Score full flanked duplex across all sliding windows on both strands so shifted
        # core hits (e.g. ETS GGAA/TTCC) are penalized directly.
        s_max, _, _ = score_pfm_max_window(pfm, full_cand)
        id_max = _max_sliding_identity(cons, full_cand)
        run_max = _max_homopolymer_run(cand)
        m_fwd = sum(a == b for a, b in zip(cand, cons))
        m_rc = sum(a == b for a, b in zip(_rc_dna(cand), cons))
        m_max = max(m_fwd, m_rc)
        key = (round(s_max, 6), round(id_max, 6), run_max, m_max)
        if key < best_key:
            best_key = key
            best_matches = m_max
            best_shuf = cand
    return flank + cons + flank, flank + best_shuf + flank, cons, best_shuf, int(best_matches)


def make_consensus_and_control(
    pfm,
    *,
    flank="CGA",
    seed=42,
    mode="auto",
    max_pfm_retention=0.45,
    max_sliding_identity=0.65,
    min_entropy_bits=1.15,
    n_shuffles=400,
    n_disrupted_trials=400,
):
    """Build consensus duplex and a verified motif-disrupting negative control.

    For normal-complexity motifs, uses a PFM-minimized composition-preserving shuffle
    (`control_type='composition_shuffle'`). For low-complexity / homopolymeric motifs
    (e.g. SP1/SP3/KLF GC-boxes) or motifs where even the best composition-preserving
    permutation retains a strong motif hit (`shuf_retention > max_pfm_retention`), high
    sliding identity (`>= max_sliding_identity`), low base entropy (`< min_entropy_bits`),
    or a `>= 5`-bp homopolymer tract, falls back in `mode='auto'` (or always in
    `mode='motif_disrupted'`) to a non-homopolymeric motif-disrupting control
    (`control_type='motif_disrupted_control'`) of identical duplex length.
    """
    if mode not in ("auto", "composition", "motif_disrupted"):
        raise ValueError(f"Unsupported control mode: {mode}")

    dna_true, dna_shuf, cons, shuf_core, shuf_matches = make_consensus_and_shuffled(
        pfm, flank=flank, seed=seed, n_shuffles=n_shuffles
    )
    cons_bits, _, _ = score_pfm_max_window(pfm, dna_true)
    shuf_bits, _, _ = score_pfm_max_window(pfm, dna_shuf)
    denom = max(cons_bits, 1e-6)
    shuf_retention = shuf_bits / denom
    shuf_sliding_id = _max_sliding_identity(cons, dna_shuf)
    shuf_max_run = _max_homopolymer_run(shuf_core)
    cons_entropy = _seq_shannon_entropy(cons)

    fallback_reasons = []
    if shuf_retention > max_pfm_retention:
        fallback_reasons.append(f"pfm_retention={shuf_retention:.2f}")
    if shuf_sliding_id >= max_sliding_identity:
        fallback_reasons.append(f"sliding_id={shuf_sliding_id:.2f}")
    if cons_entropy < min_entropy_bits:
        fallback_reasons.append(f"low_entropy={cons_entropy:.2f}")
    if shuf_max_run >= 5:
        fallback_reasons.append(f"homopolymer_run={shuf_max_run}")

    use_disrupted = (mode == "motif_disrupted") or (mode == "auto" and len(fallback_reasons) > 0)
    if not use_disrupted:
        return dict(
            dna_true=dna_true,
            dna_ctrl=dna_shuf,
            cons=cons,
            ctrl_core=shuf_core,
            best_matches=int(shuf_matches),
            control_type="composition_shuffle",
            fallback_reasons=[],
            cons_pfm_bits=round(cons_bits, 4),
            shuf_pfm_bits=round(shuf_bits, 4),
            ctrl_pfm_bits=round(shuf_bits, 4),
            shuf_pfm_retention=round(shuf_retention, 4),
            ctrl_pfm_retention=round(shuf_retention, 4),
            shuf_sliding_identity=round(shuf_sliding_id, 4),
            ctrl_sliding_identity=round(shuf_sliding_id, 4),
            cons_entropy_bits=round(cons_entropy, 4),
        )

    # Construct non-homopolymeric motif-disrupting candidate cores (exact same length W):
    # combine deterministic transversions, worst-PFM-column base picks, and anti-consensus draws,
    # keeping max homopolymer run <= 3 to avoid degenerate poly-N tracts.
    w = pfm.shape[1]
    pwm = pfm_to_logodds(pfm)
    rng = np.random.default_rng(seed + 10007)
    tv1 = {"A": "C", "C": "A", "G": "T", "T": "G"}
    tv2 = {"A": "T", "T": "A", "G": "C", "C": "G"}
    candidates = [
        "".join(tv1[b] for b in cons),
        "".join(tv2[b] for b in cons),
        "".join(BASES[int(np.argmin(pwm[:, j]))] for j in range(w)),
    ]
    col_probs = []
    for j in range(w):
        logits = -pwm[:, j]
        logits = logits - logits.max()
        pr = np.exp(logits)
        pr = pr / pr.sum()
        col_probs.append(pr)
    for _ in range(n_disrupted_trials):
        cand = "".join(BASES[int(rng.choice(4, p=col_probs[j]))] for j in range(w))
        candidates.append(cand)
    for pat in ("ATAT", "TATA", "ATCA", "TGAT", "CTAG", "GATC"):
        candidates.append((pat * ((w // len(pat)) + 2))[:w])

    best_core = None
    best_bits = 1e18
    best_matches = w + 1
    best_id = 1.0
    best_key = (1, 1e18, 1.0, w + 1)
    for cand in candidates:
        full_cand = flank + cand + flank
        run_pen = 1 if _max_homopolymer_run(full_cand) > 3 else 0
        s_max, _, _ = score_pfm_max_window(pfm, full_cand)
        id_max = _max_sliding_identity(cons, full_cand)
        m_max = max(
            sum(a == b for a, b in zip(cand, cons)),
            sum(a == b for a, b in zip(_rc_dna(cand), cons)),
        )
        key = (run_pen, round(s_max, 6), round(id_max, 6), m_max)
        if key < best_key:
            best_key = key
            best_core = cand
            best_bits = s_max
            best_id = id_max
            best_matches = m_max

    dna_ctrl = flank + best_core + flank
    ctrl_retention = best_bits / denom
    return dict(
        dna_true=dna_true,
        dna_ctrl=dna_ctrl,
        cons=cons,
        ctrl_core=best_core,
        best_matches=int(best_matches),
        control_type="motif_disrupted_control",
        fallback_reasons=fallback_reasons,
        cons_pfm_bits=round(cons_bits, 4),
        shuf_pfm_bits=round(shuf_bits, 4),
        ctrl_pfm_bits=round(best_bits, 4),
        shuf_pfm_retention=round(shuf_retention, 4),
        ctrl_pfm_retention=round(ctrl_retention, 4),
        shuf_sliding_identity=round(shuf_sliding_id, 4),
        ctrl_sliding_identity=round(best_id, 4),
        cons_entropy_bits=round(cons_entropy, 4),
    )



def write_yaml(out_path, proteins, dna_fwd, n_zn=0, msa_map=None):
    lines = ["version: 1", "sequences:"]
    msa_map = msa_map or {}
    for cid, seq in proteins:
        lines.extend(["  - protein:", f"      id: {cid}", f"      sequence: {seq}"])
        if seq in msa_map and msa_map[seq]:
            lines.append(f"      msa: {msa_map[seq]}")
    dna_ids = ("C", "D") if len(proteins) == 2 else ("B", "C")
    lines.extend([
        "  - dna:", f"      id: {dna_ids[0]}", f"      sequence: {dna_fwd}",
        "  - dna:", f"      id: {dna_ids[1]}", f"      sequence: {_rc_dna(dna_fwd)}",
    ])
    zn_ids = [f"Z{i}" if i >= 5 else "ZYXWV"[i] for i in range(n_zn)]
    for zid in zn_ids:
        lines.extend(["  - ligand:", f"      id: {zid}", "      ccd: ZN"])
    out_path.write_text("\n".join(lines) + "\n")


def evaluate_tier4_gates(true_conf, shuf_conf, true_geom, width, *, min_plddt=0.90, min_conf=0.90, min_delta=0.05, min_groove_frac=0.50):
    """Apply the 4 mandatory Tier-4 scientific acceptance gates."""
    reasons = []
    c_true = float(true_conf.get("confidence_score", 0.0))
    p_true = float(true_conf.get("complex_plddt", 0.0))
    c_shuf = float(shuf_conf.get("confidence_score", 0.0)) if shuf_conf else 0.0
    p_shuf = float(shuf_conf.get("complex_plddt", 0.0)) if shuf_conf else 0.0

    if p_true < min_plddt or c_true < min_conf:
        reasons.append(f"low_conf(conf={c_true:.3f},pLDDT={p_true:.3f})")
    if shuf_conf is not None and (c_true - c_shuf < min_delta) and (p_true - p_shuf < min_delta):
        reasons.append(f"failed_shuffled_control(dconf={c_true-c_shuf:+.3f},dpLDDT={p_true-p_shuf:+.3f})")
    if "error" in true_geom:
        reasons.append(f"geom_error({true_geom['error']})")
        groove_frac = 0.0
    else:
        masks = true_geom.get("col_masks") or []
        n_base_grv = sum(1 for m in masks if m != "ND" and (int(m) & 3))
        groove_frac = n_base_grv / max(1, width)
        if groove_frac < min_groove_frac:
            reasons.append(f"off_motif_docking(grv_frac={groove_frac:.2f})")
    return dict(
        passed=(len(reasons) == 0),
        reasons=reasons,
        conf_true=round(c_true, 4),
        plddt_true=round(p_true, 4),
        conf_shuf=round(c_shuf, 4) if shuf_conf else None,
        plddt_shuf=round(p_shuf, 4) if shuf_conf else None,
        conf_delta=round(c_true - c_shuf, 4) if shuf_conf else None,
        plddt_delta=round(p_true - p_shuf, 4) if shuf_conf else None,
        groove_frac=round(groove_frac, 3),
    )


def emit_tier4_pfmc2(
    out_path,
    pfm,
    motif_id,
    geom,
    *,
    motif_meta=None,
    job=None,
    true_conf=None,
    shuf_conf=None,
    gate=None,
    cache_dir=None,
):
    """Write validated 26-row Tier-4 (evidence_flag=4, com_scope_flag=1, Row 26 body_sec6) PFMC2 v0.3 file + provenance JSON."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w = pfm.shape[1]
    env = geom["envelope"]
    z_val = geom.get("z_A")
    if z_val is None:
        z_val = (float(geom["pfm_position"]) - 1.0) * 3.4
    motif_start = geom.get("motif_start", 4)
    overlap_bp = geom.get("overlap_bp", w)
    min_heavy = geom.get("min_heavy_dist_A")
    mean_rise = geom.get("mean_rise_A")
    study = (motif_meta or {}).get("study", "")
    motif_pmid = "23332764" if "2013" in study else "31819256"

    lines = [
        "\t".join(str(int(round(x))) if abs(x - round(x)) < 1e-6 else f"{x:.6g}" for x in pfm[row])
        for row in range(4)
    ]
    lines.extend(["\t".join(["ND"] * w) for _ in range(12)])
    lines.append("\t".join([
        _fmt_num(geom["pfm_position"], 6),
        _fmt_num(geom["phi_deg"], 6),
        _fmt_num(geom["r_A"], 6),
        _fmt_num(z_val, 6),
    ]))
    lines.append(f"{motif_pmid}\tND\tBOLTZ2\t{motif_id}")
    lines.append(f"dna_motif_vector\t{VERSION}")
    lines.append("ND\tND")
    lines.append(f"{FORMAT_VERSION}\t1\tB\tC\tA\tboltz2\t4\t0\t1")
    lines.append("\t".join([
        _fmt_num(geom.get("score_bits"), 4),
        "ND",
        "ND",
        _fmt_num(motif_start, 0),
        _fmt_num(overlap_bp, 0),
        _fmt_num(min_heavy, 3),
    ]))
    lines.append("\t".join([
        "ND",
        _fmt_num(geom.get("n_paired_bp"), 0),
        _fmt_num(geom.get("axis_rms_A"), 4),
        _fmt_num(mean_rise, 4),
        "0",
        "1",
        "1",
    ]))
    lines.append("\t".join(_fmt_num(env[k], 2) for k in ("dna_pos_min", "dna_pos_max", "body_pos_min", "body_pos_max", "phi_start", "phi_span", "r_min_A", "r_max_A")))
    lines.append("\t".join("ND" if x == "ND" else str(int(x)) for x in geom["col_masks"]))
    lines.append(format_body_sec6_row(geom.get("body_sec6")))
    out_path.write_text("\n".join(lines) + "\n")

    if motif_meta is not None or gate is not None:
        prov = dict(
            motif=motif_meta or dict(motif_ID=motif_id, filename=(job or {}).get("pfm_filename", "")),
            motif_source=ROOT,
            run_date=str(date.today()),
            pfmc2_format_version=FORMAT_VERSION,
            footprint_version=VERSION,
            evidence_tier=4,
            evidence_method="boltz2_cofolding",
            uniprot_accessions=[job["uniprot"]] if job and job.get("uniprot") else [],
            dbd_info=dict(
                n_zf=(job or {}).get("n_zf"),
                dbd_len=(job or {}).get("dbd_len"),
                n_tokens=(job or {}).get("n_tokens"),
                consensus=(job or {}).get("consensus"),
                shuf_core=(job or {}).get("shuf_core"),
                shuf_max_match=(job or {}).get("shuf_max_match"),
            ),
            fit_stats=dict(
                motif_fit=dict(
                    score_bits=geom.get("score_bits"),
                    score_gap_bits=None,
                    empirical_p=None,
                    motif_start=motif_start,
                    overlap_bp=overlap_bp,
                    min_heavy_dist_A=min_heavy,
                ),
                struct_fit=dict(
                    resolution_A=None,
                    n_paired_bp=geom.get("n_paired_bp"),
                    axis_rms_A=geom.get("axis_rms_A"),
                    mean_rise_A=mean_rise,
                    symmetry_flag=0,
                    total_modes=1,
                    symmetry_group_size=1,
                ),
            ),
            footprint=dict(
                envelope=env,
                envelope_raw=geom.get("envelope_raw") or {},
                col_masks=geom["col_masks"],
                body_sec6=geom.get("body_sec6"),
            ),
            boltz2_confidence=true_conf,
            shuffled_control_confidence=shuf_conf,
            tier4_gate=gate,
        )
        prov_path = out_path.with_name(out_path.stem + "_provenance.json")
        prov_path.write_text(json.dumps(prov, indent=2, allow_nan=False) + "\n")
        if cache_dir is not None:
            errs = validate_pfmc2_file(out_path, 4, cache_dir)
            if errs:
                raise ValueError(f"Tier-4 validation failed for {out_path.name}: {errs}")

    parsed = read_pfmc2_footprint(out_path)
    assert parsed["width"] == w and parsed["evidence_flag"] == 4 and parsed["com_scope_flag"] == 1
    return parsed


def analyze_pou_tbx_dimer_cif(cif_path, cid_pou="A", cid_tbx="B"):
    """Analyze a Boltz-2 co-folded POU + T-box ternary DNA complex."""
    chains = read_cif(cif_path)
    dups = _detect_pdb_duplexes(chains)
    if not dups:
        return dict(error="no_duplex_detected")
    dup = max(dups, key=lambda d: len(d["pairs"]))
    c1_id, c2_id = dup["chain1"], dup["chain2"]
    s1, s2 = _all_dna_strand(chains, c1_id), _all_dna_strand(chains, c2_id)
    idx1 = {nid: i for i, nid in enumerate(dup["strand1_nucs"])}
    idx2 = {nid: i for i, nid in enumerate(dup["strand2_nucs"])}
    pairs = [(idx1[a], idx2[b]) for a, b, _ in dup["pairs"] if a in idx1 and b in idx2]
    bp = np.array([0.5 * (s1[i1][2]["C1'"][0] + s2[i2][2]["C1'"][0]) for i1, i2 in pairs], dtype=float)
    ctr = bp.mean(axis=0)
    _, _, vt = np.linalg.svd(bp - ctr)
    ez = unit(vt[0])
    if np.dot(bp[-1] - bp[0], ez) < 0:
        ez = -ez
    proj = (bp - ctr) @ ez
    perp = (bp - ctr) - proj[:, None] * ez[None, :]
    axis_rms_A = float(np.sqrt(np.mean(np.sum(perp * perp, axis=1))))
    mid = len(bp) // 2
    v1 = unit(bp[mid] - bp[0])
    v2 = unit(bp[-1] - bp[mid])
    bend_deg = float(np.rad2deg(np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))))
    p_pou = _heavy_atom_coords(chains[cid_pou])
    p_tbx = _heavy_atom_coords(chains[cid_tbx])
    dna_xyz = np.vstack([_heavy_atom_coords(chains[c1_id]), _heavy_atom_coords(chains[c2_id])])
    n_clash = _count_clashes(p_pou, p_tbx, cut_A=2.5)
    n_ppi = _count_clashes(p_pou, p_tbx, cut_A=4.5)
    com_dist = float(np.linalg.norm(p_pou.mean(axis=0) - p_tbx.mean(axis=0)))
    pou_dna = int(np.sum(np.linalg.norm(p_pou[:, None, :] - dna_xyz[None, :, :], axis=2).min(axis=1) <= 4.5))
    tbx_dna = int(np.sum(np.linalg.norm(p_tbx[:, None, :] - dna_xyz[None, :, :], axis=2).min(axis=1) <= 4.5))
    return dict(
        n_paired_bp=len(pairs),
        axis_rms_A=round(axis_rms_A, 3),
        dna_bend_deg=round(bend_deg, 1),
        prot_prot_clashes_2p5A=int(n_clash),
        prot_prot_contacts_4p5A=int(n_ppi),
        pou_tbx_com_dist_A=round(com_dist, 2),
        pou_dna_atoms_4p5A=pou_dna,
        tbx_dna_atoms_4p5A=tbx_dna,
    )


def prefetch_unique_msas(seq_list, msa_cache_dir, *, batch_size=12):
    """Fetch ColabFold MMseqs2 monomer MSAs once per unique protein sequence (cached by SHA1)."""
    from boltz.data.msa.mmseqs2 import run_mmseqs2

    msa_cache_dir = Path(msa_cache_dir).resolve()
    msa_cache_dir.mkdir(parents=True, exist_ok=True)
    uniq = sorted(set(seq_list))
    seq_to_a3m = {}
    missing = []
    for s in uniq:
        h = hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]
        p = msa_cache_dir / f"{h}.a3m"
        seq_to_a3m[s] = str(p)
        if not p.exists() or p.stat().st_size < len(s):
            missing.append((s, p))

    if not missing:
        print(f"All {len(uniq)} unique protein MSAs already cached in {msa_cache_dir}", flush=True)
        return seq_to_a3m

    print(f"Pre-fetching {len(missing)}/{len(uniq)} unique protein MSAs in batches of {batch_size}...", flush=True)
    for start in range(0, len(missing), batch_size):
        chunk = missing[start : start + batch_size]
        seqs = [s for s, _ in chunk]
        tmp_prefix = str(msa_cache_dir / f"mmseqs_batch_{start}")
        a3m_lines = run_mmseqs2(seqs, tmp_prefix, use_env=True, use_filter=True, use_pairing=False)
        for (s, p), text in zip(chunk, a3m_lines):
            # Strip NUL bytes if any (ColabFold tar output sometimes embeds \x00)
            clean = text.replace("\x00", "")
            p.write_text(clean)
        print(f"  Fetched MSAs {start + len(chunk)}/{len(missing)}", flush=True)
    return seq_to_a3m


def _ensure_cache_pfm(cache_dir, mmeta, *, subdir=None):
    fname = Path(mmeta["filename"]).name
    dst = (cache_dir / subdir / fname) if subdir else (cache_dir / fname)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        try:
            fetch(ROOT + "Data/PWMs/pfms_tab/" + fname, dst)
        except Exception:
            rel = mmeta["filename"].lstrip("./")
            fetch(ROOT + rel, dst)
    return dst


def build_manifest_and_yamls(
    atlas_dir,
    tier1_summary,
    capselex_json,
    cache_dir,
    out_dir,
    *,
    max_tokens=420,
    msa_map=None,
    control_mode="auto",
    max_pfm_retention=0.45,
):
    """Build complete Tier-4 target manifest and Boltz-2 YAML files (C2H2 ZFs + POU/T-box composites)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    yaml_dir = out_dir / "yamls"
    yaml_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Ensure metadata.tsv exists in cache_dir
    meta_path = fetch(ROOT + "Data/SELEX-motif-collection/metadata_final.tsv", cache_dir / "metadata.tsv")

    # 1. Identify all covered (tf, motif_id) in atlas_v03 (excluding tier4 so reruns are idempotent)
    covered = set()
    with (atlas_dir / "atlas_v03_index.tsv").open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if str(r.get("tier", "")) != "4":
                covered.add((r["tf"].upper(), r["motif_id"]))

    meta_by_mid = {}
    with meta_path.open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            meta_by_mid[r.get("motif_ID", "")] = r

    t1 = json.loads(tier1_summary.read_text())
    manifest = []
    skipped = []
    protein_seqs = {}  # job_id -> list[(cid, seq)]

    # 2. Unmodeled human C2H2 ZFs
    for idx, r in enumerate(t1):
        fam = r.get("family") or ""
        if "C2H2" not in fam:
            continue
        tf, mid = r["tf"].upper(), r["motif_id"]
        if (tf, mid) in covered:
            continue
        ups = (r.get("summary") or {}).get("uniprot_accessions") or []
        if not ups:
            skipped.append((tf, mid, "no_uniprot"))
            continue
        try:
            seq = fetch_human_uniprot_seq(ups[0], cache_dir)
        except Exception as exc:
            skipped.append((tf, mid, f"uniprot_err:{type(exc).__name__}"))
            continue
        dbd_seq, n_zf = extract_c2h2_dbd(seq)
        if not dbd_seq or n_zf < 2:
            skipped.append((tf, mid, f"no_c2h2_array(n_zf={n_zf})"))
            continue
        mmeta = meta_by_mid.get(mid)
        if not mmeta:
            skipped.append((tf, mid, "no_meta_pfm"))
            continue
        pfm_path = _ensure_cache_pfm(cache_dir, mmeta)
        pfm = read_pfm(pfm_path)
        w = int(pfm.shape[1])
        ctrl = make_consensus_and_control(
            pfm, seed=100 + idx, mode=control_mode, max_pfm_retention=max_pfm_retention
        )
        dna_true, dna_shuf = ctrl["dna_true"], ctrl["dna_ctrl"]
        cons, shuf_core, max_m = ctrl["cons"], ctrl["ctrl_core"], ctrl["best_matches"]
        n_tokens = len(dbd_seq) + 2 * len(dna_true) + n_zf
        if n_tokens > max_tokens:
            skipped.append((tf, mid, f"too_large({n_tokens}>{max_tokens})"))
            continue

        job_id = f"{tf}_{mid}"
        y_true = yaml_dir / f"{job_id}_true.yaml"
        y_shuf = yaml_dir / f"{job_id}_shuf.yaml"
        prots = [("A", dbd_seq)]
        protein_seqs[job_id] = (prots, dna_true, dna_shuf, n_zf)
        write_yaml(y_true, prots, dna_true, n_zn=n_zf, msa_map=msa_map)
        write_yaml(y_shuf, prots, dna_shuf, n_zn=n_zf, msa_map=msa_map)
        manifest.append(dict(
            job_id=job_id,
            category="c2h2_zf",
            tf=tf,
            motif_id=mid,
            uniprot=ups[0],
            n_zf=n_zf,
            dbd_len=len(dbd_seq),
            motif_width=w,
            n_tokens=n_tokens,
            consensus=cons,
            shuf_core=shuf_core,
            shuf_max_match=max_m,
            control_type=ctrl["control_type"],
            cons_pfm_bits=ctrl["cons_pfm_bits"],
            ctrl_pfm_bits=ctrl["ctrl_pfm_bits"],
            ctrl_pfm_retention=ctrl["ctrl_pfm_retention"],
            pfm_filename=Path(mmeta["filename"]).name,
            yaml_true=str(y_true.relative_to(out_dir)),
            yaml_shuf=str(y_shuf.relative_to(out_dir)),
        ))

    # 3. High-clash composite CAP-SELEX heterodimers (5 POU + T-box motifs with UniProt DBD crops)
    if capselex_json and capselex_json.exists():
        cap = json.loads(capselex_json.read_text())
        seen_cap = set()
        cap_idx = 0
        for item in cap.get("aligned_motifs", []):
            if "POU" in item.get("fam_pair", "") and "T-box" in item.get("fam_pair", "") and item.get("bal_clash"):
                mid = item["motif_id"]
                if mid in seen_cap:
                    continue
                seen_cap.add(mid)
                mmeta = meta_by_mid.get(mid)
                if not mmeta:
                    continue
                cap_pfm_p = _ensure_cache_pfm(cache_dir, mmeta, subdir="capselex_pfms")
                cap_pfm = read_pfm(cap_pfm_p)
                tf1, tf2 = item["tf1"].upper(), item["tf2"].upper()
                b1, b2 = POU_TBX_DBD_BOUNDS.get(tf1), POU_TBX_DBD_BOUNDS.get(tf2)
                if b1 is None or b2 is None:
                    continue
                up1, s1, e1 = b1
                up2, s2, e2 = b2
                dbd1 = fetch_human_uniprot_seq(up1, cache_dir)[s1 - 1 : e1]
                dbd2 = fetch_human_uniprot_seq(up2, cache_dir)[s2 - 1 : e2]
                ctrl = make_consensus_and_control(
                    cap_pfm, flank="CGA", seed=900 + cap_idx, mode=control_mode, max_pfm_retention=max_pfm_retention
                )
                dna_true, dna_shuf = ctrl["dna_true"], ctrl["dna_ctrl"]
                cons, shuf_core, max_m = ctrl["cons"], ctrl["ctrl_core"], ctrl["best_matches"]
                cap_idx += 1
                job_id = f"{item['symbol']}_{mid}"
                y_true = yaml_dir / f"{job_id}_true.yaml"
                y_shuf = yaml_dir / f"{job_id}_shuf.yaml"
                prots = [("A", dbd1), ("B", dbd2)]
                protein_seqs[job_id] = (prots, dna_true, dna_shuf, 0)
                write_yaml(y_true, prots, dna_true, n_zn=0, msa_map=msa_map)
                write_yaml(y_shuf, prots, dna_shuf, n_zn=0, msa_map=msa_map)
                manifest.append(dict(
                    job_id=job_id,
                    category="capselex_composite_clash",
                    tf=item["symbol"],
                    motif_id=mid,
                    uniprot=f"{up1}+{up2}",
                    n_zf=0,
                    dbd_len=len(dbd1) + len(dbd2),
                    motif_width=int(cap_pfm.shape[1]),
                    n_tokens=len(dbd1) + len(dbd2) + 2 * len(dna_true),
                    consensus=cons,
                    shuf_core=shuf_core,
                    shuf_max_match=max_m,
                    control_type=ctrl["control_type"],
                    cons_pfm_bits=ctrl["cons_pfm_bits"],
                    ctrl_pfm_bits=ctrl["ctrl_pfm_bits"],
                    ctrl_pfm_retention=ctrl["ctrl_pfm_retention"],
                    pfm_filename=Path(mmeta["filename"]).name,
                    yaml_true=str(y_true.relative_to(out_dir)),
                    yaml_shuf=str(y_shuf.relative_to(out_dir)),
                ))

    # Write manifest TSV & summary JSON
    tsv_path = out_dir / "tier4_manifest.tsv"
    if manifest:
        with tsv_path.open("w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(manifest[0].keys()), delimiter="\t", lineterminator="\n")
            wr.writeheader()
            wr.writerows(manifest)

    c2h2_jobs = [m for m in manifest if m["category"] == "c2h2_zf"]
    cap_jobs = [m for m in manifest if m["category"] == "capselex_composite_clash"]
    est_gpu_min = round(len(c2h2_jobs) * 2 * 0.12 + len(cap_jobs) * 2 * 0.25, 1)
    summary = dict(
        n_c2h2_ready=len(c2h2_jobs),
        n_c2h2_skipped=len(skipped),
        n_capselex_composite_flagged=len(cap_jobs),
        control_mode=control_mode,
        max_pfm_retention=max_pfm_retention,
        n_motif_disrupted_controls=sum(1 for m in manifest if m.get("control_type") == "motif_disrupted_control"),
        median_c2h2_tokens=int(np.median([m["n_tokens"] for m in c2h2_jobs])) if c2h2_jobs else 0,
        max_c2h2_tokens=int(max(m["n_tokens"] for m in c2h2_jobs)) if c2h2_jobs else 0,
        est_single_gpu_minutes=est_gpu_min,
        skipped_sample=skipped[:15],
        gates=dict(
            min_complex_plddt=0.90,
            min_confidence_score=0.90,
            min_shuffled_delta=0.05,
            min_in_motif_groove_frac=0.50,
        ),
    )
    (out_dir / "tier4_manifest_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return manifest, summary, protein_seqs, meta_by_mid


def _run_boltz_batch_dir(yaml_dir, out_dir, boltz_cache, *, accelerator="gpu", recycling=3, sampling_steps=50, no_kernels=False):
    cmd = [
        "boltz", "predict", str(yaml_dir),
        "--out_dir", str(out_dir),
        "--cache", str(boltz_cache),
        "--model", "boltz2",
        "--accelerator", accelerator,
        "--recycling_steps", str(recycling),
        "--sampling_steps", str(sampling_steps),
        "--diffusion_samples", "1",
        "--output_format", "mmcif",
        "--num_workers", "2",
        "--preprocessing-threads", "4",
        "--seed", "42",
    ]
    if accelerator == "cpu" or no_kernels:
        cmd.append("--no_kernels")
    subprocess.run(cmd, check=True)
    return out_dir / f"boltz_results_{yaml_dir.name}" / "predictions"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--atlas", type=Path, default=Path("atlas_v03"))
    ap.add_argument("--tier1-summary", type=Path, default=Path("catalogue_v4/run/summary.json"))
    ap.add_argument("--capselex-json", type=Path, default=Path("capselex_pilot/capselex_benchmark.json"))
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("tier4_boltz2_batch"))
    ap.add_argument("--boltz-cache", type=Path, default=Path.home() / ".boltz")
    ap.add_argument("--msa-cache", type=Path, default=None)
    ap.add_argument("--accelerator", choices=("gpu", "cpu"), default="gpu")
    ap.add_argument("--no-kernels", action="store_true", help="Pass --no_kernels to boltz (needed if cuequivariance_torch is not installed)")
    ap.add_argument("--shard", default="1/1", help="Shard index/total (e.g. 1/4) for parallel GPU arrays")
    ap.add_argument("--dry-run", action="store_true", help="Build manifest & YAMLs without running Boltz-2")
    ap.add_argument("--recycling", type=int, default=3)
    ap.add_argument("--sampling-steps", type=int, default=50)
    ap.add_argument("--skip-dimers", action="store_true", help="Skip the 5 POU+T-box CAP-SELEX dimer co-folding jobs")
    ap.add_argument(
        "--control-mode",
        choices=("auto", "composition", "motif_disrupted"),
        default="auto",
        help="Negative DNA control strategy (auto uses motif-disrupted control when composition shuffle retains > max_pfm_retention)",
    )
    ap.add_argument("--max-pfm-retention", type=float, default=0.45)
    args = ap.parse_args()

    t0 = time.monotonic()
    manifest, summary, protein_seqs, meta_by_mid = build_manifest_and_yamls(
        args.atlas,
        args.tier1_summary,
        args.capselex_json,
        args.cache,
        args.out,
        control_mode=args.control_mode,
        max_pfm_retention=args.max_pfm_retention,
    )
    print(f"Built Tier-4 batch manifest in {time.monotonic()-t0:.1f}s:", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    if args.dry_run:
        print("Dry-run complete (no Boltz-2 inference launched). Use without --dry-run on a GPU node to execute.")
        return

    # Auto-detect whether cuequivariance_torch is available; fall back cleanly to --no_kernels
    use_no_kernels = args.no_kernels
    if not use_no_kernels and args.accelerator == "gpu":
        try:
            import cuequivariance_torch  # noqa: F401
        except ImportError:
            print("cuequivariance_torch not installed; using --no_kernels on GPU.", flush=True)
            use_no_kernels = True

    shard_i, shard_n = [int(x) for x in args.shard.split("/")]
    c2h2_jobs = [m for m in manifest if m["category"] == "c2h2_zf"]
    my_c2h2 = [j for idx, j in enumerate(c2h2_jobs) if idx % shard_n == (shard_i - 1)]
    cap_jobs = [] if args.skip_dimers else [m for m in manifest if m["category"] == "capselex_composite_clash"]
    my_cap = cap_jobs if shard_i == 1 else []

    all_selected = my_c2h2 + my_cap
    # 1. Deduplicated MSA prefetch across all unique protein sequences (true & shuf share exact identical MSA!)
    msa_dir = args.msa_cache or (args.cache / "boltz_msas")
    uniq_seqs = [seq for j in all_selected for _, seq in protein_seqs[j["job_id"]][0]]
    msa_map = prefetch_unique_msas(uniq_seqs, msa_dir, batch_size=12)

    # 2. Rewrite selected shard YAMLs into a dedicated shard directory with embedded `msa:` paths
    shard_yaml_dir = args.out / f"shard_{shard_i}_of_{shard_n}_yamls"
    shard_yaml_dir.mkdir(parents=True, exist_ok=True)
    for j in all_selected:
        jid = j["job_id"]
        prots, dna_true, dna_shuf, n_zf = protein_seqs[jid]
        write_yaml(shard_yaml_dir / f"{jid}_true.yaml", prots, dna_true, n_zn=n_zf, msa_map=msa_map)
        write_yaml(shard_yaml_dir / f"{jid}_shuf.yaml", prots, dna_shuf, n_zn=n_zf, msa_map=msa_map)

    print(
        f"Running shard {shard_i}/{shard_n}: {len(my_c2h2)} C2H2 ZF + {len(my_cap)} POU+T-box dimer targets "
        f"({2 * len(all_selected)} Boltz-2 predictions) in ONE batched GPU call on {args.accelerator}",
        flush=True,
    )
    run_dir = args.out / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    t_gpu = time.monotonic()
    preds_root = _run_boltz_batch_dir(
        shard_yaml_dir,
        run_dir,
        args.boltz_cache,
        accelerator=args.accelerator,
        recycling=args.recycling,
        sampling_steps=args.sampling_steps,
        no_kernels=use_no_kernels,
    )
    gpu_s = time.monotonic() - t_gpu
    print(f"Boltz-2 GPU batch completed in {gpu_s/60.0:.2f} min ({gpu_s/max(1, 2*len(all_selected)):.2f} s/structure)", flush=True)

    # 3. Evaluate all 4 automated Tier-4 gates on C2H2 ZFs & emit validated 26-row .pfmc2 + provenance JSON
    pfmc2_dir = args.out / "tier4_pfmc2"
    pfmc2_dir.mkdir(parents=True, exist_ok=True)
    results = []
    n_pass = 0
    for job in my_c2h2:
        jid = job["job_id"]
        out_pair = {}
        missing = False
        for tag in ("true", "shuf"):
            stem = f"{jid}_{tag}"
            pdir = preds_root / stem
            cifs = sorted(pdir.glob("*.cif")) if pdir.exists() else []
            confs = sorted(pdir.glob("confidence_*.json")) if pdir.exists() else []
            if not cifs or not confs:
                missing = True
                break
            out_pair[tag] = (cifs[0], json.loads(confs[0].read_text()))
        if missing:
            results.append(dict(job_id=jid, tf=job["tf"], motif_id=job["motif_id"], category="c2h2_zf", status="missing_prediction"))
            continue

        pfm = read_pfm(args.cache / job["pfm_filename"])
        geom_true = analyze_single_tf_cif(out_pair["true"][0], pfm, prot_cid="A")
        gate = evaluate_tier4_gates(out_pair["true"][1], out_pair["shuf"][1], geom_true, job["motif_width"])
        pfmc2_out = None
        if gate["passed"]:
            n_pass += 1
            pfmc2_out = pfmc2_dir / f"{jid}_boltz2_t4.pfmc2"
            emit_tier4_pfmc2(
                pfmc2_out,
                pfm,
                job["motif_id"],
                geom_true,
                motif_meta=meta_by_mid.get(job["motif_id"]),
                job=job,
                true_conf=out_pair["true"][1],
                shuf_conf=out_pair["shuf"][1],
                gate=gate,
                cache_dir=args.cache,
            )
        results.append(dict(
            job_id=jid,
            tf=job["tf"],
            motif_id=job["motif_id"],
            uniprot=job["uniprot"],
            n_zf=job["n_zf"],
            n_tokens=job["n_tokens"],
            category="c2h2_zf",
            gate=gate,
            geom_summary={k: geom_true.get(k) for k in ("pfm_position", "phi_deg", "r_A", "z_A", "axis_rms_A", "score_bits", "n_paired_bp", "n_prot_dna_atoms_4p5A", "error") if k in geom_true},
            pfmc2_file=str(pfmc2_out) if pfmc2_out else None,
        ))

    # 4. Evaluate the 5 flagged POU + T-box CAP-SELEX ternary dimers (true vs shuffled DNA)
    dimer_results = []
    for job in my_cap:
        jid = job["job_id"]
        rec = dict(job_id=jid, tf=job["tf"], motif_id=job["motif_id"], uniprot=job["uniprot"], consensus=job["consensus"], n_tokens=job["n_tokens"])
        for tag in ("true", "shuf"):
            stem = f"{jid}_{tag}"
            pdir = preds_root / stem
            cifs = sorted(pdir.glob("*.cif")) if pdir.exists() else []
            confs = sorted(pdir.glob("confidence_*.json")) if pdir.exists() else []
            if cifs and confs:
                cobj = json.loads(confs[0].read_text())
                rec[f"conf_{tag}"] = dict(
                    confidence_score=round(float(cobj.get("confidence_score", 0.0)), 4),
                    complex_plddt=round(float(cobj.get("complex_plddt", 0.0)), 4),
                    iptm=round(float(cobj.get("iptm", 0.0)), 4),
                    ptm=round(float(cobj.get("ptm", 0.0)), 4),
                )
                rec[f"geom_{tag}"] = analyze_pou_tbx_dimer_cif(cifs[0], cid_pou="A", cid_tbx="B")
        if "conf_true" in rec and "conf_shuf" in rec:
            rec["conf_delta"] = round(rec["conf_true"]["confidence_score"] - rec["conf_shuf"]["confidence_score"], 4)
            rec["plddt_delta"] = round(rec["conf_true"]["complex_plddt"] - rec["conf_shuf"]["complex_plddt"], 4)
            rec["resolved_clash"] = bool(
                rec.get("geom_true", {}).get("prot_prot_clashes_2p5A", 99) == 0
                and rec.get("geom_true", {}).get("pou_dna_atoms_4p5A", 0) >= 10
                and rec.get("geom_true", {}).get("tbx_dna_atoms_4p5A", 0) >= 10
            )
        dimer_results.append(rec)

    out_payload = dict(
        shard=args.shard,
        accelerator=args.accelerator,
        gpu_batch_s=round(gpu_s, 1),
        n_c2h2_evaluated=len(results),
        n_c2h2_passed=n_pass,
        n_unique_c2h2_tfs_passed=len({r["tf"] for r in results if r.get("gate", {}).get("passed")}),
        c2h2_results=results,
        capselex_pou_tbx_dimers=dimer_results,
    )
    res_path = args.out / f"shard_{shard_i}_of_{shard_n}_results.json"
    res_path.write_text(json.dumps(out_payload, indent=2) + "\n")
    print(
        f"Tier-4 batch done: {n_pass}/{len(results)} C2H2 ZF motifs passed all 4 gates "
        f"({out_payload['n_unique_c2h2_tfs_passed']} unique human TFs); "
        f"{len(dimer_results)} POU+T-box dimers analyzed -> {res_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
