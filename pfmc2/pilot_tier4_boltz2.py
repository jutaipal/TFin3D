#!/usr/bin/env python3
"""Targeted Tier-4 co-folding pilot using Boltz-2 (CPU, 3 compact cases + 1 shuffled-DNA control).

Evaluates Boltz-2 explicitly in the two regimes our crystal & CAP-SELEX benchmarks proved
require explicit structural co-folding:
  1. Known-crystal C2H2 ZF control (`HIC2` ID-0015, PDB `7TXC`, 84 aa + 3 Zn + 16 bp dsDNA):
     directly calibrates Tier-4 accuracy (`dpos`, `dphi`, `dr`, Row 24/25 groove recovery)
     against experimental X-ray ground truth in `atlas_v03/tier1/HIC2_ID-0015/HIC2_7TXC.pfmc2`.
  2. Unmodeled human C2H2 ZF (`OSR1` ID-3720, 88 aa 3-finger DBD + 3 Zn + 16 bp consensus dsDNA,
     ZERO PDB structures) + matched shuffled-DNA negative control: tests whether Boltz-2
     confidence (ipTM / chain-pair ipTM / base H-bonds) separates true consensus from shuffled
     DNA and generates a validated Tier-4 (`evidence_flag = 4`) `.pfmc2` v0.3 file.
  3. DNA-bending ternary heterodimer (`SOX2 + POU5F1` on `UTF1`, PDB `6HT5` — the SOLE 1/7
     real heterodimer missed by straight-DNA single-TF footprints due to 65-deg SOX bending):
     tests whether ternary Boltz-2 co-folding resolves the DNA bend (`axis_rms_A`), eliminates
     steric clash (`AtomCl = 0`), and recovers crystal heterodimer geometry.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from benchmark_footprint_cooccupancy import _count_clashes
from benchmark_heterodimers import _locate_tf_on_duplex
from dna_motif_vector import B_RISE, B_TWIST, MASS, axial_to_pfm, pwm_from_pfm, read_pfm, unit
from footprint import _heavy_atom_coords, compute_structural_footprint, read_pfmc2_footprint
from generate_pfmc2 import _all_dna_strand, _detect_pdb_duplexes, read_cif
from homology_transfer import circular_diff_deg
from partial_alignment import partial_hits


def _rc_dna(seq):
    return seq.translate(str.maketrans("ACGTacgt", "TGCAtgca"))[::-1]


CASES = {
    "HIC2_7TXC": dict(
        kind="c2h2_control",
        tf="HIC2",
        motif_id="ID-0015",
        ref_pfmc2="atlas_v03/tier1/HIC2_ID-0015/HIC2_7TXC.pfmc2",
        ref_pdb="7TXC",
        proteins=[("A", "SRPFKCSVCEKTYKDPATLRQHEKTHWLTRPFPCNICGKMFTQRGTMTRHMRSHLGLKPFACDECGMRFTRQYRLTEHMRVHSG")],
        dna_fwd="AGATAATGCCAACAGT",
        n_zn=3,
    ),
    "OSR1_ID3720": dict(
        kind="c2h2_unmodeled",
        tf="OSR1",
        motif_id="ID-3720",
        pfm_name="OSR1_HT-SELEX_TTGTCT40NCCA_KR_NGCTACYGTN_1_3.pfm",
        proteins=[("A", "KTKKEFVCKFCGRHFTKSYNLLIHERTHTDERPYTCDICHKAFRRQDHLRDHRYIHSKEKPFKCQECGKGFCQSRTLAVHKTLHSQVK")],
        dna_fwd="CGATGCTACTGTTCGA",  # CGA + TGCTACTGTT (consensus) + CGA
        n_zn=3,
    ),
    "OSR1_ID3720_shuf": dict(
        kind="c2h2_shuffled_control",
        tf="OSR1",
        motif_id="ID-3720",
        pfm_name="OSR1_HT-SELEX_TTGTCT40NCCA_KR_NGCTACYGTN_1_3.pfm",
        proteins=[("A", "KTKKEFVCKFCGRHFTKSYNLLIHERTHTDERPYTCDICHKAFRRQDHLRDHRYIHSKEKPFKCQECGKGFCQSRTLAVHKTLHSQVK")],
        dna_fwd="CGACATTTGTGTGCGA",  # CGA + shuffled core (same base composition, 3/10 matches) + CGA
        n_zn=3,
    ),
    "SOX2_POU5F1_6HT5": dict(
        kind="heterodimer_bend",
        tf="SOX2_POU5F1",
        ref_pdb="6HT5",
        proteins=[
            ("A", "GAMDRVKRPMNAFMVWSRGQRRKMAQENPKMHNSEISKRLGAEWKLLSETEKRPFIDEAKRLRALHMKEHPDYKYRPRRKTKT"),
            ("B", "GADMKALQKELEQFAKLLKQKRITLGYTQADVGLTLGVLFGKVFSQTTISRFEALQLSLKNMSKLRPLLEKWVEEADNNENLQEISKSETLVQARKRKRTSIENRVRWSLETMFLKSPKPSLQQITHIANQLGLEKDVVRVWFSNRRQKGKRSS"),
        ],
        dna_fwd="CTCATTGTTATGCTAGTGAAG",  # 21-bp paired UTF1 duplex from 6HT5
        n_zn=0,
    ),
}


def write_boltz_yaml(case_name, cfg, out_yaml):
    """Write Boltz-2 YAML specification with proteins, dsDNA, and optional Zn2+ ions."""
    lines = ["version: 1", "sequences:"]
    for cid, seq in cfg["proteins"]:
        lines.extend([
            "  - protein:",
            f"      id: {cid}",
            f"      sequence: {seq}",
        ])
    dna_f = cfg["dna_fwd"]
    dna_r = _rc_dna(dna_f)
    dna_ids = ("C", "D") if len(cfg["proteins"]) == 2 else ("B", "C")
    lines.extend([
        "  - dna:",
        f"      id: {dna_ids[0]}",
        f"      sequence: {dna_f}",
        "  - dna:",
        f"      id: {dna_ids[1]}",
        f"      sequence: {dna_r}",
    ])
    zn_ids = ["Z", "Y", "X", "W", "V"]
    for zi in range(cfg.get("n_zn", 0)):
        lines.extend([
            "  - ligand:",
            f"      id: {zn_ids[zi]}",
            "      ccd: ZN",
        ])
    out_yaml.write_text("\n".join(lines) + "\n")
    return dna_ids


def run_boltz_case(yaml_path, out_dir, boltz_cache, *, recycling=1, sampling_steps=25, seed=42, reuse=True):
    stem = yaml_path.stem
    pred_dir = out_dir / f"boltz_results_{stem}" / "predictions" / stem
    if reuse and pred_dir.exists():
        cifs = sorted(pred_dir.glob("*.cif"))
        confs = sorted(pred_dir.glob("confidence_*.json"))
        if cifs:
            print(f"Reusing cached Boltz-2 prediction: {cifs[0]}", flush=True)
            return (cifs[0], confs[0] if confs else None), 0.0, None
    cmd = [
        "boltz", "predict", str(yaml_path),
        "--out_dir", str(out_dir),
        "--cache", str(boltz_cache),
        "--model", "boltz2",
        "--accelerator", "cpu",
        "--no_kernels",
        "--use_msa_server",
        "--recycling_steps", str(recycling),
        "--sampling_steps", str(sampling_steps),
        "--diffusion_samples", "1",
        "--output_format", "mmcif",
        "--num_workers", "1",
        "--seed", str(seed),
    ]
    t0 = time.monotonic()
    res = subprocess.run(cmd)
    dt = time.monotonic() - t0
    if res.returncode != 0:
        print(f"Boltz failed ({res.returncode}) in {dt:.1f}s", flush=True)
        return None, dt, f"exit_code={res.returncode}"
    cifs = sorted(pred_dir.glob("*.cif"))
    confs = sorted(pred_dir.glob("confidence_*.json"))
    return (cifs[0] if cifs else None, confs[0] if confs else None), dt, None


def analyze_single_tf_cif(cif_path, pfm, prot_cid="A"):
    """Extract PFMC2 v0.3 cylindrical coordinates (pos, phi, r, axis_rms_A) + Row 24/25 footprint from a co-folded CIF."""
    chains = read_cif(cif_path)
    dups = _detect_pdb_duplexes(chains)
    if not dups:
        return dict(error="no_duplex_detected")
    dup = max(dups, key=lambda d: len(d["pairs"]))
    w = pfm.shape[1]
    pwm = pwm_from_pfm(pfm)

    c1_id, c2_id = dup["chain1"], dup["chain2"]
    s1 = _all_dna_strand(chains, c1_id)
    s2 = _all_dna_strand(chains, c2_id)
    idx1 = {nid: i for i, nid in enumerate(dup["strand1_nucs"])}
    idx2 = {nid: i for i, nid in enumerate(dup["strand2_nucs"])}
    pairs = [(idx1[a], idx2[b]) for a, b, _ in dup["pairs"] if a in idx1 and b in idx2]

    # Align PFM onto duplex strands
    best_hit = None
    for st, seq, sres, f_cid, r_cid, is_rev in [
        ("+", dup["seq1"], s1, c1_id, c2_id, False),
        ("-", dup["seq2"], s2, c2_id, c1_id, True),
    ]:
        hits = partial_hits([(st, seq)], pwm, min_overlap=min(6, w), min_information_fraction=0.6)
        if hits:
            h = hits[0]
            if best_hit is None or h["score"] > best_hit[0]:
                best_hit = (h["score"], h, f_cid, r_cid, is_rev)
    if best_hit is None:
        return dict(error="no_pfm_alignment")
    _, hit, m_cid, p_cid, is_rev = best_hit
    off = hit["offset"]

    # Build paired geometry ordered 5'->3' along motif strand
    if not is_rev:
        ordered_pairs = pairs
        ms, ps = s1, s2
    else:
        ordered_pairs = [(i2, i1) for i1, i2 in reversed(pairs)]
        ms, ps = s2, s1

    c1_pts = np.array([ms[i1][2]["C1'"][0] for i1, _ in ordered_pairs], dtype=float)
    c2_pts = np.array([ps[i2][2]["C1'"][0] for _, i2 in ordered_pairs], dtype=float)
    bp = 0.5 * (c1_pts + c2_pts)
    t_cols = np.array([float(i1 - off + 1) for i1, _ in ordered_pairs], dtype=float)

    # PCA helical axis
    ctr = bp.mean(axis=0)
    _, _, vt = np.linalg.svd(bp - ctr)
    ez = unit(vt[0])
    if np.dot(bp[-1] - bp[0], ez) < 0:
        ez = -ez
    proj = (bp - ctr) @ ez
    perp = (bp - ctr) - proj[:, None] * ez[None, :]
    axis_rms_A = float(np.sqrt(np.mean(np.sum(perp * perp, axis=1))))

    # Origin at PFM base 1
    idx0 = int(np.argmin(np.abs(t_cols - 1.0)))
    step = 1.0 - float(t_cols[idx0])
    p0 = bp[idx0] + step * B_RISE * ez
    v0 = c2_pts[idx0] - c1_pts[idx0]
    ex_i = unit(v0 - np.dot(v0, ez) * ez)
    ey_i = unit(np.cross(ez, ex_i))
    th = np.deg2rad(step * B_TWIST)
    ex0 = np.cos(th) * ex_i + np.sin(th) * ey_i
    ey0 = unit(np.cross(ez, ex0))
    z_bp = (bp - p0) @ ez

    # Protein heavy-atom mass-weighted COM
    pts, ws = [], []
    for _, amap in chains[prot_cid].values():
        for _, v in amap.items():
            if v[1] != "H":
                pts.append(v[0])
                ws.append(MASS.get(v[1], 12.0))
    pts = np.asarray(pts, dtype=float)
    ws = np.asarray(ws, dtype=float)
    com = np.average(pts, axis=0, weights=ws)
    rel = com - p0
    z_com = float(np.dot(rel, ez))
    pfm_pos = float(axial_to_pfm(z_com, z_bp, t_cols))
    vx, vy = float(np.dot(rel, ex0)), float(np.dot(rel, ey0))
    r_A = float(np.hypot(vx, vy))
    phi_deg = float(np.rad2deg(np.arctan2(vy, vx)) % 360.0)

    # Footprint Row 24 + Row 25 + Row 26 (body_sec6)
    fp = compute_structural_footprint(bp, c1_pts, c2_pts, ez, t_cols, chains[m_cid], chains[p_cid], chains[prot_cid], w)
    # Count direct protein-DNA contacts <= 4.0 A
    dna_xyz = np.vstack([_heavy_atom_coords(chains[m_cid]), _heavy_atom_coords(chains[p_cid])])
    dmin_all = np.linalg.norm(pts[:, None, :] - dna_xyz[None, :, :], axis=2).min(axis=1)
    n_close_3p5 = int(np.sum(dmin_all <= 3.5))
    n_close_4p5 = int(np.sum(dmin_all <= 4.5))
    min_heavy_dist_A = float(np.min(dmin_all)) if len(dmin_all) else None
    mean_rise_A = float(np.mean(np.diff(z_bp))) if len(z_bp) >= 2 else None
    motif_start = int(off + 1)
    overlap_bp = int(hit.get("overlap", w))

    return dict(
        pfm_position=round(pfm_pos, 6),
        phi_deg=round(phi_deg, 6),
        r_A=round(r_A, 6),
        z_A=round(z_com, 6),
        axis_rms_A=round(axis_rms_A, 4),
        mean_rise_A=round(mean_rise_A, 4) if mean_rise_A is not None else None,
        score_bits=round(float(hit["score"]), 4),
        motif_start=motif_start,
        overlap_bp=overlap_bp,
        min_heavy_dist_A=round(min_heavy_dist_A, 3) if min_heavy_dist_A is not None else None,
        n_paired_bp=len(pairs),
        n_prot_dna_atoms_3p5A=n_close_3p5,
        n_prot_dna_atoms_4p5A=n_close_4p5,
        envelope={k: (round(v, 2) if v is not None else None) for k, v in fp["envelope"].items()},
        envelope_raw=fp.get("envelope_raw") or {},
        col_masks=fp["col_masks"],
        body_sec6=fp.get("body_sec6"),
    )


def analyze_heterodimer_cif(cif_path, ref_cif_path):
    """Compare Boltz-2 predicted SOX2+POU5F1 UTF1 ternary complex against crystal 6HT5."""
    def stats_for(path, cid_sox, cid_pou):
        chains = read_cif(path)
        dups = _detect_pdb_duplexes(chains)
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
        # DNA bend angle between first-half and second-half helical vectors
        mid = len(bp) // 2
        v1 = unit(bp[mid] - bp[0])
        v2 = unit(bp[-1] - bp[mid])
        bend_deg = float(np.rad2deg(np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))))
        # Protein-protein clashes (<2.5 A) and PPI contacts (<4.5 A)
        p_sox = _heavy_atom_coords(chains[cid_sox])
        p_pou = _heavy_atom_coords(chains[cid_pou])
        n_clash = _count_clashes(p_sox, p_pou, cut_A=2.5)
        n_ppi = _count_clashes(p_sox, p_pou, cut_A=4.5)
        # Inter-COM distance between SOX2 and POU5F1
        com_dist = float(np.linalg.norm(p_sox.mean(axis=0) - p_pou.mean(axis=0)))
        # SOX2 DNA-contact count
        dna_xyz = np.vstack([_heavy_atom_coords(chains[c1_id]), _heavy_atom_coords(chains[c2_id])])
        sox_dna = int(np.sum(np.linalg.norm(p_sox[:, None, :] - dna_xyz[None, :, :], axis=2).min(axis=1) <= 4.5))
        pou_dna = int(np.sum(np.linalg.norm(p_pou[:, None, :] - dna_xyz[None, :, :], axis=2).min(axis=1) <= 4.5))
        return dict(
            n_paired_bp=len(pairs),
            axis_rms_A=round(axis_rms_A, 2),
            dna_bend_deg=round(bend_deg, 1),
            prot_prot_clashes_2p5A=n_clash,
            prot_prot_contacts_4p5A=n_ppi,
            sox_pou_com_dist_A=round(com_dist, 2),
            sox_dna_atoms_4p5A=sox_dna,
            pou_dna_atoms_4p5A=pou_dna,
        )

    pred = stats_for(cif_path, "A", "B")
    ref = stats_for(ref_cif_path, "D", "E")
    return dict(boltz2=pred, crystal_6HT5=ref)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--boltz-cache", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("tier4_boltz2_pilot"))
    ap.add_argument("--cases", nargs="+", default=list(CASES.keys()))
    ap.add_argument("--recycling", type=int, default=2)
    ap.add_argument("--sampling-steps", type=int, default=50)
    args = ap.parse_args()

    args.work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    args.boltz_cache.mkdir(parents=True, exist_ok=True)

    out_json = args.out / "tier4_boltz2_pilot.json"
    results = json.loads(out_json.read_text()) if out_json.exists() else {}
    for cname in args.cases:
        cfg = CASES[cname]
        print(f"\n=== Running Boltz-2 Tier-4 case: {cname} ({cfg['kind']}) ===", flush=True)
        ypath = args.work / f"{cname}.yaml"
        write_boltz_yaml(cname, cfg, ypath)
        pred, dt, err = run_boltz_case(
            ypath, args.work / "runs", args.boltz_cache,
            recycling=args.recycling, sampling_steps=args.sampling_steps,
        )
        if err or pred is None or pred[0] is None:
            results[cname] = dict(status="error", elapsed_s=round(dt, 1), error=err)
            out_json.write_text(json.dumps(results, indent=2) + "\n")
            continue
        cif_path, conf_path = pred
        conf = json.loads(conf_path.read_text()) if conf_path else {}
        rec = dict(
            status="ok",
            elapsed_s=round(dt, 1),
            cif_path=str(cif_path),
            confidence=dict(
                confidence_score=round(float(conf.get("confidence_score", 0.0)), 4),
                ptm=round(float(conf.get("ptm", 0.0)), 4),
                iptm=round(float(conf.get("iptm", 0.0)), 4),
                complex_plddt=round(float(conf.get("complex_plddt", 0.0)), 4),
                chains_ptm={k: round(float(v), 4) for k, v in (conf.get("chains_ptm") or {}).items()},
            ),
        )
        if cfg["kind"] == "c2h2_control":
            ref_lines = Path(cfg["ref_pfmc2"]).read_text().splitlines()
            pfm = np.array([[float(x) for x in ref_lines[r].split("\t")] for r in range(4)], dtype=float)
            geom = analyze_single_tf_cif(cif_path, pfm, prot_cid="A")
            ref_r17 = ref_lines[16].split("\t")
            ref_r23 = ref_lines[22].split("\t")
            ref_fp = read_pfmc2_footprint(cfg["ref_pfmc2"])
            ref_pos, ref_phi, ref_r = float(ref_r17[0]), float(ref_r17[1]), float(ref_r17[2])
            rec["geometry"] = geom
            if "error" not in geom:
                # Compare groove mask Jaccard / agreement
                rm, pm = ref_fp["col_masks"], geom["col_masks"]
                maj_ref = {i for i, m in enumerate(rm) if m != "ND" and (int(m) & 1)}
                maj_pred = {i for i, m in enumerate(pm) if m != "ND" and (int(m) & 1)}
                jacc = len(maj_ref & maj_pred) / max(1, len(maj_ref | maj_pred))
                rec["vs_crystal_7TXC"] = dict(
                    ref_pfm_position=ref_pos, ref_phi_deg=ref_phi, ref_r_A=ref_r,
                    dpos_bp=round(abs(geom["pfm_position"] - ref_pos), 3),
                    dphi_deg=round(circular_diff_deg(geom["phi_deg"], ref_phi), 2),
                    dr_A=round(abs(geom["r_A"] - ref_r), 2),
                    major_groove_jaccard=round(jacc, 3),
                    ref_col_masks=rm,
                    pred_col_masks=pm,
                )
        elif cfg["kind"] in ("c2h2_unmodeled", "c2h2_shuffled_control"):
            import csv
            pfm_path = None
            with (args.cache / "metadata.tsv").open() as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    if row.get("motif_ID") == cfg["motif_id"]:
                        pfm_path = args.cache / Path(row["filename"]).name
                        break
            pfm = read_pfm(pfm_path)
            rec["geometry"] = analyze_single_tf_cif(cif_path, pfm, prot_cid="A")
        elif cfg["kind"] == "heterodimer_bend":
            rec["heterodimer_comparison"] = analyze_heterodimer_cif(cif_path, args.cache / f"{cfg['ref_pdb']}.cif")

        results[cname] = rec
        print(json.dumps(rec, indent=2), flush=True)

    out_json = args.out / "tier4_boltz2_pilot.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved Tier-4 Boltz-2 pilot results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
