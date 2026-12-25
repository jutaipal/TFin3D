#!/usr/bin/env python3
"""Gated GPU batch pipeline for Tier-4 Boltz-2 co-folding expansion.

Targets the two specific biological regimes demonstrated to require explicit structural
co-folding beyond Tiers 1-3:
  1. Unmodeled human C2H2 zinc-finger motifs (`catalogue_v4/manifest.tsv` minus `atlas_v03`),
     automatically extracting each TF's C2H2 zinc-finger DBD array from UniProt, generating
     the HT-SELEX consensus duplex (+ 3-bp GC-balanced flanks) + Zn2+ ions, and pairing
     EVERY target with a mandatory composition-matched shuffled-DNA negative control.
  2. Tight composite heterodimers flagged by straight-DNA CAP-SELEX / crystal benchmarks
     (e.g. `POU + T-box` CAP-SELEX composites and DNA-bending heterodimers).

Enforces 4 mandatory Tier-4 acceptance gates (derived from the OSR1 shuffled-DNA control):
  - Gate 1: complex_pLDDT >= 0.90 AND confidence_score >= 0.90
  - Gate 2: Shuffled-DNA specificity delta: (conf_true - conf_shuf >= 0.05) OR (pLDDT_true - pLDDT_shuf >= 0.05)
  - Gate 3: Centered in-motif groove occupancy (>= 50% of motif columns with Major/Minor contact <= 4.5 A)
  - Gate 4: Strict Tier-4 provenance (evidence_flag=4, com_scope_flag=1, 12 experimental contact rows strictly ND)

Supports `--dry-run` (CPU-safe manifest + YAML generation & validation) and `--run` with
`--accelerator gpu` (plus `--shard i/N` for multi-GPU / SLURM arrays).
"""
import argparse
import csv
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from dna_motif_vector import read_pfm
from footprint import read_pfmc2_footprint
from generate_pfmc2 import FORMAT_VERSION, _fmt_num
from pilot_orthologs import fetch_human_uniprot_seq
from pilot_tier4_boltz2 import _rc_dna, analyze_single_tf_cif

C2H2_REGEX = re.compile(r"C.{2,4}C.{12}H.{3,5}H")
BASES = "ACGT"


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


def make_consensus_and_shuffled(pfm, *, flank="CGA", seed=42):
    """Build consensus duplex + composition-matched shuffled-DNA control (verified low similarity)."""
    w = pfm.shape[1]
    cons = "".join(BASES[int(np.argmax(pfm[:, i]))] for i in range(w))
    rng = np.random.default_rng(seed)
    chars = list(cons)
    best_shuf = None
    best_matches = w + 1
    for _ in range(200):
        rng.shuffle(chars)
        cand = "".join(chars)
        # Check similarity on both strands so shuffled control doesn't accidentally match RC!
        m_fwd = sum(a == b for a, b in zip(cand, cons))
        m_rc = sum(a == b for a, b in zip(_rc_dna(cand), cons))
        m_max = max(m_fwd, m_rc)
        if m_max < best_matches:
            best_matches = m_max
            best_shuf = cand
    return flank + cons + flank, flank + best_shuf + flank, cons, best_shuf, int(best_matches)


def write_yaml(out_path, proteins, dna_fwd, n_zn=0):
    lines = ["version: 1", "sequences:"]
    for cid, seq in proteins:
        lines.extend(["  - protein:", f"      id: {cid}", f"      sequence: {seq}"])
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
        conf_delta=round(c_true - c_shuf, 4) if shuf_conf else None,
        plddt_delta=round(p_true - p_shuf, 4) if shuf_conf else None,
        groove_frac=round(groove_frac, 3),
    )


def emit_tier4_pfmc2(out_path, pfm, motif_id, geom):
    """Write validated 25-row Tier-4 (evidence_flag=4, com_scope_flag=1) PFMC2 v0.3 file."""
    w = pfm.shape[1]
    env = geom["envelope"]
    lines = [
        "\t".join(str(int(round(x))) if abs(x - round(x)) < 1e-6 else f"{x:.6g}" for x in pfm[row])
        for row in range(4)
    ]
    lines.extend(["\t".join(["ND"] * w) for _ in range(12)])
    lines.append("\t".join([_fmt_num(geom["pfm_position"], 6), _fmt_num(geom["phi_deg"], 6), _fmt_num(geom["r_A"], 6)]))
    lines.append("31819256\tND")
    lines.append(f"{motif_id}\tBOLTZ2")
    lines.append("ND\tND")
    lines.append(f"{FORMAT_VERSION}\t0.5.0\tB\tC\tA\tboltz2\t4\t0\t1")
    lines.append(f"{geom['score_bits']:.2f}\tND\tND\t4\t{w}\tND")
    lines.append(f"ND\t{geom['n_paired_bp']}\t{geom['axis_rms_A']:.3f}\tND\t0\t1\t1")
    lines.append("\t".join(_fmt_num(env[k], 2) for k in ("dna_pos_min", "dna_pos_max", "body_pos_min", "body_pos_max", "phi_start", "phi_span", "r_min_A", "r_max_A")))
    lines.append("\t".join("ND" if x == "ND" else str(int(x)) for x in geom["col_masks"]))
    out_path.write_text("\n".join(lines) + "\n")
    parsed = read_pfmc2_footprint(out_path)
    assert parsed["width"] == w and parsed["evidence_flag"] == 4 and parsed["com_scope_flag"] == 1
    return parsed


def build_manifest_and_yamls(atlas_dir, tier1_summary, capselex_json, cache_dir, out_dir, *, max_tokens=420):
    """Build complete Tier-4 target manifest and Boltz-2 YAML files (C2H2 ZFs + POU/T-box composites)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    yaml_dir = out_dir / "yamls"
    yaml_dir.mkdir(parents=True, exist_ok=True)

    # 1. Identify all covered (tf, motif_id) in atlas_v03
    covered = set()
    with (atlas_dir / "atlas_v03_index.tsv").open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            covered.add((r["tf"].upper(), r["motif_id"]))

    # Load metadata.tsv for exact PFM filenames
    meta_by_mid = {}
    with (cache_dir / "metadata.tsv").open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            meta_by_mid[r.get("motif_ID", "")] = r

    t1 = json.loads(tier1_summary.read_text())
    manifest = []
    skipped = []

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
        pfm_path = cache_dir / Path(mmeta["filename"]).name
        if not pfm_path.exists():
            skipped.append((tf, mid, "missing_cached_pfm"))
            continue
        pfm = read_pfm(pfm_path)
        w = int(pfm.shape[1])
        dna_true, dna_shuf, cons, shuf_core, max_m = make_consensus_and_shuffled(pfm, seed=100 + idx)
        n_tokens = len(dbd_seq) + 2 * len(dna_true) + n_zf
        if n_tokens > max_tokens:
            skipped.append((tf, mid, f"too_large({n_tokens}>{max_tokens})"))
            continue

        job_id = f"{tf}_{mid}"
        y_true = yaml_dir / f"{job_id}_true.yaml"
        y_shuf = yaml_dir / f"{job_id}_shuf.yaml"
        write_yaml(y_true, [("A", dbd_seq)], dna_true, n_zn=n_zf)
        write_yaml(y_shuf, [("A", dbd_seq)], dna_shuf, n_zn=n_zf)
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
            pfm_filename=Path(mmeta["filename"]).name,
            yaml_true=str(y_true.relative_to(out_dir)),
            yaml_shuf=str(y_shuf.relative_to(out_dir)),
        ))

    # 3. High-clash composite CAP-SELEX heterodimers (e.g. POU + T-box)
    if capselex_json and capselex_json.exists():
        cap = json.loads(capselex_json.read_text())
        # Map TF -> uniprot from t1
        tf_up = {}
        for r in t1:
            ups = (r.get("summary") or {}).get("uniprot_accessions") or []
            if ups and r["tf"].upper() not in tf_up:
                tf_up[r["tf"].upper()] = ups[0]
        seen_cap = set()
        for item in cap.get("aligned_motifs", []):
            if "POU" in item.get("fam_pair", "") and "T-box" in item.get("fam_pair", "") and item.get("bal_clash"):
                mid = item["motif_id"]
                if mid in seen_cap:
                    continue
                seen_cap.add(mid)
                mmeta = meta_by_mid.get(mid)
                if not mmeta:
                    continue
                cap_pfm_p = cache_dir / "capselex_pfms" / Path(mmeta["filename"]).name
                if not cap_pfm_p.exists():
                    continue
                cap_pfm = read_pfm(cap_pfm_p)
                cons = "".join(BASES[int(np.argmax(cap_pfm[:, i]))] for i in range(cap_pfm.shape[1]))
                dna_cap = "CG" + cons + "CG"
                manifest.append(dict(
                    job_id=f"{item['symbol']}_{mid}",
                    category="capselex_composite_clash",
                    tf=item["symbol"],
                    motif_id=mid,
                    uniprot=f"{tf_up.get(item['tf1'],'ND')}+{tf_up.get(item['tf2'],'ND')}",
                    n_zf=0,
                    dbd_len=0,
                    motif_width=int(cap_pfm.shape[1]),
                    n_tokens=230 + 2 * len(dna_cap),
                    consensus=cons,
                    shuf_core="NA",
                    shuf_max_match=0,
                    pfm_filename=Path(mmeta["filename"]).name,
                    yaml_true="TBD_dbd_crop",
                    yaml_shuf="NA",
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
    est_gpu_min = round(len(c2h2_jobs) * 2 * 0.12 + len(cap_jobs) * 0.25, 1)  # ~7s/structure on A100/L4
    summary = dict(
        n_c2h2_ready=len(c2h2_jobs),
        n_c2h2_skipped=len(skipped),
        n_capselex_composite_flagged=len(cap_jobs),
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
    return manifest, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--atlas", type=Path, default=Path("atlas_v03"))
    ap.add_argument("--tier1-summary", type=Path, default=Path("catalogue_v4/run/summary.json"))
    ap.add_argument("--capselex-json", type=Path, default=Path("capselex_pilot/capselex_benchmark.json"))
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("tier4_boltz2_batch"))
    ap.add_argument("--boltz-cache", type=Path, default=None)
    ap.add_argument("--accelerator", choices=("gpu", "cpu"), default="gpu")
    ap.add_argument("--shard", default="1/1", help="Shard index/total (e.g. 1/4) for parallel GPU arrays")
    ap.add_argument("--dry-run", action="store_true", help="Build manifest & YAMLs without running Boltz-2")
    ap.add_argument("--recycling", type=int, default=3)
    ap.add_argument("--sampling-steps", type=int, default=50)
    args = ap.parse_args()

    t0 = time.monotonic()
    manifest, summary = build_manifest_and_yamls(
        args.atlas, args.tier1_summary, args.capselex_json, args.cache, args.out,
    )
    print(f"Built Tier-4 batch manifest in {time.monotonic()-t0:.1f}s:")
    print(json.dumps(summary, indent=2))
    if args.dry_run:
        print("Dry-run complete (no Boltz-2 inference launched). Use without --dry-run on a GPU node to execute.")
        return

    # Sharded GPU execution with mandatory paired shuffled-DNA gating
    shard_i, shard_n = [int(x) for x in args.shard.split("/")]
    c2h2_jobs = [m for m in manifest if m["category"] == "c2h2_zf"]
    my_jobs = [j for idx, j in enumerate(c2h2_jobs) if idx % shard_n == (shard_i - 1)]
    print(f"Running shard {shard_i}/{shard_n}: {len(my_jobs)} C2H2 ZF targets ({2*len(my_jobs)} Boltz-2 predictions) on {args.accelerator}")

    run_dir = args.out / "runs"
    pfmc2_dir = args.out / "tier4_pfmc2"
    pfmc2_dir.mkdir(parents=True, exist_ok=True)
    bcache = args.boltz_cache or (args.out / "boltz_cache")
    results = []
    for job in my_jobs:
        jid = job["job_id"]
        out_pair = {}
        for tag, yrel in (("true", job["yaml_true"]), ("shuf", job["yaml_shuf"])):
            ypath = args.out / yrel
            cmd = [
                "boltz", "predict", str(ypath),
                "--out_dir", str(run_dir),
                "--cache", str(bcache),
                "--model", "boltz2",
                "--accelerator", args.accelerator,
                "--use_msa_server",
                "--recycling_steps", str(args.recycling),
                "--sampling_steps", str(args.sampling_steps),
                "--diffusion_samples", "1",
                "--output_format", "mmcif",
                "--seed", "42",
            ]
            if args.accelerator == "cpu":
                cmd.append("--no_kernels")
            subprocess.run(cmd, check=True)
            pdir = run_dir / f"boltz_results_{ypath.stem}" / "predictions" / ypath.stem
            out_pair[tag] = (sorted(pdir.glob("*.cif"))[0], json.loads(sorted(pdir.glob("confidence_*.json"))[0].read_text()))

        pfm = read_pfm(args.cache / job["pfm_filename"])
        geom_true = analyze_single_tf_cif(out_pair["true"][0], pfm, prot_cid="A")
        gate = evaluate_tier4_gates(out_pair["true"][1], out_pair["shuf"][1], geom_true, job["motif_width"])
        pfmc2_out = None
        if gate["passed"]:
            pfmc2_out = pfmc2_dir / f"{jid}_boltz2_t4.pfmc2"
            emit_tier4_pfmc2(pfmc2_out, pfm, job["motif_id"], geom_true)
        results.append(dict(job_id=jid, gate=gate, pfmc2_file=str(pfmc2_out) if pfmc2_out else None))
        (args.out / f"shard_{shard_i}_of_{shard_n}_results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
