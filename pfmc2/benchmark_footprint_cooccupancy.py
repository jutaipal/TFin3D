#!/usr/bin/env python3
"""Benchmark PFMC2 v0.3 dual-shell 3D footprint (Row 24 + Row 25) for TF-TF co-occupancy
and steric-clash prediction against exact 3D all-atom clashes across real co-bound
multi-chain TF-DNA crystal complexes and helically screw-shifted placements.
"""
import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from batch_pfmc2 import _load_cached_chains
from benchmark_paralog_transfer import _reconstruct_duplex_geom
from dna_motif_vector import B_RISE, B_TWIST, unit
from footprint import _heavy_atom_coords, compute_structural_footprint, score_pair_cooccupancy


def _rodrigues(axis, angle_rad):
    k = unit(axis)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle_rad) * K + (1.0 - np.cos(angle_rad)) * (K @ K)


def _screw_transform_coords(pts, p_axis, ez, delta_bp):
    """Rigidly screw-translate points along B-DNA helical axis (p_axis, ez) by delta_bp steps."""
    R = _rodrigues(ez, np.deg2rad(delta_bp * B_TWIST))
    rel = pts - p_axis
    return (rel @ R.T) + p_axis + (delta_bp * B_RISE) * ez


def _count_clashes(pts_a, pts_b, cut_A=2.5):
    if len(pts_a) == 0 or len(pts_b) == 0:
        return 0
    cnt = 0
    for s0 in range(0, len(pts_a), 256):
        sub = pts_a[s0 : s0 + 256]
        d = np.linalg.norm(sub[:, None, :] - pts_b[None, :, :], axis=2)
        cnt += int(np.sum(d < cut_A))
    return cnt


def _relative_placement_on_duplex(mp_a, mp_b):
    """Given two motif mappings on the same duplex, return (g_start_b, strand_b) when motif A is at (1, '+')."""
    # Map nucleotide IDs on A's motif strand and partner strand to genomic positions (where A col k -> g = k)
    fwd_a_nid_to_g = {}
    rev_a_nid_to_g = {}
    for row in mp_a["nucleotide_mapping"]:
        if row.get("observed"):
            g = int(row["column"])
            if row.get("forward"):
                fwd_a_nid_to_g[row["forward"]] = g
            if row.get("reverse"):
                rev_a_nid_to_g[row["reverse"]] = g

    wb = len(mp_b["nucleotide_mapping"])
    if mp_b["motif_chain"] == mp_a["motif_chain"]:
        # Same strand ('+'): B col k sits at g = g_start_b + (k - 1) => g_start_b = g - k + 1
        vals = []
        for row in mp_b["nucleotide_mapping"]:
            if row.get("observed") and row.get("forward") in fwd_a_nid_to_g:
                vals.append(fwd_a_nid_to_g[row["forward"]] - int(row["column"]) + 1)
        if not vals:
            return None
        return int(round(np.median(vals))), "+"
    elif mp_b["motif_chain"] == mp_a["partner_chain"]:
        # Opposite strand ('-'): B col k sits at g = g_start_b + (wb - k) => g_start_b = g - wb + k
        vals = []
        for row in mp_b["nucleotide_mapping"]:
            if row.get("observed") and row.get("forward") in rev_a_nid_to_g:
                vals.append(rev_a_nid_to_g[row["forward"]] - wb + int(row["column"]))
        if not vals:
            return None
        return int(round(np.median(vals))), "-"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tier1-run", type=Path, default=Path("catalogue_v4/run"))
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("footprint_pilot"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    t1 = json.loads((args.tier1_run / "summary.json").read_text())
    chain_cache = {}
    seen_pairs = set()
    crystal_pairs = []

    for r in t1:
        if r.get("status") != "validated":
            continue
        s = r.get("summary") or {}
        w = int(s.get("motif_width", 0))
        tf, mid = r["tf"].upper(), r["motif_id"]
        fam = (r.get("family") or "NA").replace("_", " ")
        jdir = args.tier1_run / f"{tf}_{mid}"
        for st in s.get("structures") or []:
            pdb = st["pdb"]
            cs = st.get("coordinate_source", "rcsb_asu_cif")
            valid = [
                m for m in (st.get("modes") or [])
                if m.get("geometry_status") == "ok"
                and m.get("empirical_p") is not None
                and m["empirical_p"] <= 0.05
                and 1.0 <= m["pfm_position"] <= w
                and m.get("direct_base_hbonds", 0) >= 1
            ]
            by_dup = defaultdict(dict)
            for m in valid:
                dkey = tuple(sorted([m["motif_chain"], m["partner_chain"]]))
                # Keep highest-scoring mode per distinct protein chain on this duplex
                pch = m["protein_chain"]
                if pch not in by_dup[dkey] or m["score_bits"] > by_dup[dkey][pch]["score_bits"]:
                    by_dup[dkey][pch] = m
            for dkey, pmap in by_dup.items():
                if len(pmap) < 2:
                    continue
                for pa, pb in itertools.combinations(sorted(pmap.keys()), 2):
                    ukey = (pdb, dkey, pa, pb)
                    if ukey in seen_pairs:
                        continue
                    seen_pairs.add(ukey)
                    ma, mb = pmap[pa], pmap[pb]
                    mp_a = json.loads((jdir / ma["pfmc2_file"]).with_suffix("").with_name(Path(ma["pfmc2_file"]).stem + "_motif_mapping.json").read_text())
                    mp_b = json.loads((jdir / mb["pfmc2_file"]).with_suffix("").with_name(Path(mb["pfmc2_file"]).stem + "_motif_mapping.json").read_text())
                    rel = _relative_placement_on_duplex(mp_a, mp_b)
                    if rel is None:
                        continue
                    g_b, strand_b = rel
                    ckey = (pdb, cs)
                    if ckey not in chain_cache:
                        chain_cache[ckey] = _load_cached_chains(args.cache, pdb, cs)
                    chains = chain_cache[ckey]
                    geom_a = _reconstruct_duplex_geom(mp_a, chains)
                    geom_b = _reconstruct_duplex_geom(mp_b, chains)
                    if geom_a is None or geom_b is None:
                        continue
                    crystal_pairs.append(dict(
                        tf=tf, family=fam, pdb=pdb, dkey=dkey, pa=pa, pb=pb, width=w,
                        mp_a=mp_a, mp_b=mp_b, g_b=g_b, strand_b=strand_b,
                        chains=chains, geom_a=geom_a, geom_b=geom_b,
                    ))

    print(f"Loaded {len(crystal_pairs)} unique crystal co-bound TF chain pairs across {len({c['family'] for c in crystal_pairs})} families.")

    shifts = [0, -6, -4, -3, -2, -1, 1, 2, 3, 4, 6]

    for trim in (0.02, 0.05, 0.0):
        records = []
        for cp in crystal_pairs:
            chains = cp["chains"]
            mp_a, mp_b = cp["mp_a"], cp["mp_b"]
            bp_a, c1_a, c2_a, ez_a, tcols_a = cp["geom_a"]
            bp_b, c1_b, c2_b, ez_b, tcols_b = cp["geom_b"]

            fp_a = compute_structural_footprint(
                bp_a, c1_a, c2_a, ez_a, tcols_a,
                chains[mp_a["asm_motif_chain"]], chains[mp_a["asm_partner_chain"]],
                chains[mp_a["asm_protein_chain"]], cp["width"], body_trim_frac=trim,
            )
            fp_a["width"] = cp["width"]
            fp_b = compute_structural_footprint(
                bp_b, c1_b, c2_b, ez_b, tcols_b,
                chains[mp_b["asm_motif_chain"]], chains[mp_b["asm_partner_chain"]],
                chains[mp_b["asm_protein_chain"]], cp["width"], body_trim_frac=trim,
            )
            fp_b["width"] = cp["width"]

            pts_a = _heavy_atom_coords(chains[mp_a["asm_protein_chain"]])
            pts_b = _heavy_atom_coords(chains[mp_b["asm_protein_chain"]])
            p_axis = bp_a.mean(axis=0)

            for sh in shifts:
                pts_b_sh = pts_b if sh == 0 else _screw_transform_coords(pts_b, p_axis, ez_a, sh)
                n_cl = _count_clashes(pts_a, pts_b_sh, cut_A=2.5)
                sc_bal = score_pair_cooccupancy(fp_a, 1, "+", fp_b, cp["g_b"] + sh, cp["strand_b"], mode="balanced")
                sc_str = score_pair_cooccupancy(fp_a, 1, "+", fp_b, cp["g_b"] + sh, cp["strand_b"], mode="strict")
                w = cp["width"]
                g_b_sh = cp["g_b"] + sh
                pfm_ov = max(0, min(w, g_b_sh + w - 1) - max(1, g_b_sh) + 1)
                records.append(dict(
                    tf=cp["tf"], family=cp["family"], pdb=cp["pdb"], pair=f"{cp['pa']}-{cp['pb']}",
                    shift=sh, n_atomic_clashes_2_5A=n_cl, pfm_overlap_bp=pfm_ov,
                    pred_balanced=sc_bal["is_clash"], pred_balanced_status=sc_bal["status"],
                    pred_strict=sc_str["is_clash"], pred_strict_status=sc_str["status"],
                    groove_clash_bp=sc_bal["groove_clash_bp"], dna_ov=sc_bal["dna_overlap_bp"],
                    body_ov=sc_bal["body_overlap_bp"], phi_ov=sc_bal["phi_overlap_deg"], r_ov=sc_bal["r_overlap_A"],
                ))

        pos = [x for x in records if x["n_atomic_clashes_2_5A"] >= 10]
        neg = [x for x in records if x["n_atomic_clashes_2_5A"] == 0]
        native = [x for x in records if x["shift"] == 0]

        def metrics(fn, name):
            tp = sum(1 for x in pos if fn(x))
            tn = sum(1 for x in neg if not fn(x))
            nat_ok = sum(1 for x in native if not fn(x))
            sens = 100.0 * tp / max(1, len(pos))
            spec = 100.0 * tn / max(1, len(neg))
            nat_spec = 100.0 * nat_ok / max(1, len(native))
            prec = 100.0 * tp / max(1, tp + (len(neg) - tn))
            f1 = 2 * sens * prec / max(1e-9, sens + prec)
            print(f"  {name:38s} | Sens={sens:5.1f}% ({tp:3d}/{len(pos):3d}) | Spec={spec:5.1f}% ({tn:3d}/{len(neg):3d}) | NativeDimersOK={nat_spec:5.1f}% ({nat_ok:2d}/{len(native):2d}) | F1={f1:5.1f}%")
            return dict(name=name, sens=round(sens, 2), spec=round(spec, 2), native_ok=round(nat_spec, 2), f1=round(f1, 2), tp=tp, pos=len(pos), tn=tn, neg=len(neg), nat_ok=nat_ok, nat=len(native))

        print(f"\n=== BENCHMARK (body_trim_frac={trim}, n_pairs={len(crystal_pairs)}, pos={len(pos)}, neg={len(neg)}, native={len(native)}) ===")
        m_list = [
            metrics(lambda x: x["pfm_overlap_bp"] >= 1, "Baseline 1a: 1D PFM overlap >=1bp"),
            metrics(lambda x: x["pfm_overlap_bp"] >= 3, "Baseline 1b: 1D PFM overlap >=3bp"),
            metrics(lambda x: x["dna_ov"] >= 2.0, "Baseline 2:  1D DNA-contact >=2bp"),
            metrics(lambda x: x["pred_balanced"], "PFMC2 v0.3 Hybrid (balanced)"),
            metrics(lambda x: x["pred_strict"], "PFMC2 v0.3 Hybrid (strict)"),
        ]
        if trim == 0.02:
            (args.out / "benchmark_results.json").write_text(json.dumps(dict(trim=trim, summary=m_list, records=records), indent=2) + "\n")


if __name__ == "__main__":
    main()
