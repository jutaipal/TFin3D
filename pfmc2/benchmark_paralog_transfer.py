#!/usr/bin/env python3
"""Leave-one-TF-out paralog transfer benchmark on calibrated experimental human TFs.

Tests how accurately (pfm_position, phi, r, z) transfer from a paralog template in the
same TF family using ONLY leak-free features (PFM alignment + DBD sequence identity),
comparing full-chain COM (com_scope=0) vs structurally aligned DBD-core COM (com_scope=1),
and diagnosing every wrong-angle failure mode.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from batch_pfmc2 import _load_cached_chains
from dna_motif_vector import B_RISE, B_TWIST, axial_to_pfm, read_pfm, unit
from dnaprodb_inventory import parse_dnaprodb_id
from homology_transfer import (
    align_pfms,
    align_protein_dbd_3d,
    calibrate_pfm_alignment,
    circular_diff_deg,
    transfer_cylindrical_formula,
    transfer_from_template_duplex,
)


def _reconstruct_duplex_geom(mapping_json, chains):
    """Reconstruct ordered (bp, c1, c2, ez, paired_columns) from cached chains + mapping JSON."""
    asm_m = mapping_json["asm_motif_chain"]
    asm_p = mapping_json["asm_partner_chain"]
    basis = np.asarray(mapping_json["basis"], dtype=float)
    ez = unit(basis[2])
    m_dict = chains[asm_m]
    p_dict = chains[asm_p]

    def get_c1(cdict, nid):
        _, key = parse_dnaprodb_id(nid)
        ent = cdict.get(key)
        if ent is None:
            ent = next((v for k, v in cdict.items() if k[0] == key[0]), None)
        if ent is None or "C1'" not in ent[1]:
            return None
        return ent[1]["C1'"][0]

    # Use all paired columns from nucleotide_mapping; note this covers the motif window.
    # For full duplex (matching original generator), also use origin_A & basis directly for COM projection!
    c1s, c2s, cols = [], [], []
    for item in mapping_json["nucleotide_mapping"]:
        if not item.get("observed") or not item.get("reverse"):
            continue
        x1 = get_c1(m_dict, item["forward"])
        x2 = get_c1(p_dict, item["reverse"])
        if x1 is None or x2 is None:
            continue
        c1s.append(x1)
        c2s.append(x2)
        cols.append(float(item["column"]))
    if len(c1s) < 2:
        return None
    c1 = np.asarray(c1s, float)
    c2 = np.asarray(c2s, float)
    bp = (c1 + c2) / 2.0
    return bp, c1, c2, ez, np.asarray(cols, float)


def _project_com_in_mapping_frame(mapping_json, com_xyz, duplex_geom):
    """Project an arbitrary COM (e.g. DBD-core COM) into the mode's existing PFM-base-1 frame."""
    origin = np.asarray(mapping_json["origin_A"], float)
    basis = np.asarray(mapping_json["basis"], float)
    v = basis @ (np.asarray(com_xyz, float) - origin)
    r = float(np.hypot(*v[:2]))
    phi = float(np.degrees(np.arctan2(v[1], v[0])) % 360.0) if r > 1e-8 else float("nan")
    if duplex_geom is not None:
        bp, _, _, ez, cols = duplex_geom
        paired_z = (bp - origin) @ ez
        if np.all(np.diff(paired_z) > 0):
            pos = float(axial_to_pfm(v[2], paired_z, cols))
        else:
            pos = 1.0 + float(v[2]) / B_RISE
    else:
        pos = 1.0 + float(v[2]) / B_RISE
    return dict(pfm_position=pos, phi=phi, r=r, z=float(v[2]))


def load_calibrated_entries(run_dir, cache_dir, clean_templates=False):
    """Load calibrated (p<=0.05), geometry-OK experimental modes grouped by (family, tf, motif_id)."""
    run_dir = Path(run_dir)
    cache_dir = Path(cache_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    chain_cache = {}

    def get_chains(pdb, coord_source):
        key = (pdb, coord_source)
        if key not in chain_cache:
            chain_cache[key] = _load_cached_chains(cache_dir, pdb, coord_source)
        return chain_cache[key]

    entries = []
    for r in summary:
        if r.get("status") != "validated":
            continue
        tf = r["tf"]
        mid = r["motif_id"]
        fam = (r.get("family") or "NA").replace("_", " ")
        sdata = r.get("summary") or {}
        width = int(sdata.get("motif_width", 0))
        job_dir = run_dir / f"{tf}_{mid}"
        for st in sdata.get("structures") or []:
            pdb = st["pdb"]
            valid_modes = [
                m
                for m in (st.get("modes") or [])
                if m.get("geometry_status") == "ok"
                and m.get("is_symmetry_representative", True)
                and m.get("empirical_p") is not None
                and m["empirical_p"] <= 0.05
                and m.get("phi") is not None
                and (
                    not clean_templates
                    or (
                        1.0 <= m["pfm_position"] <= width
                        and m.get("direct_base_hbonds", 0) >= 1
                    )
                )
            ]
            if not valid_modes:
                continue
            coord_source = st.get("coordinate_source", "rcsb_asu_cif")
            chains = get_chains(pdb, coord_source)
            mode_objs = []
            pfm = None
            for m in valid_modes:
                pf_path = job_dir / m["pfmc2_file"]
                prefix = pf_path.with_suffix("")
                mapping = json.loads(Path(str(prefix) + "_motif_mapping.json").read_text())
                prov = json.loads(Path(str(prefix) + "_provenance.json").read_text())
                if pfm is None:
                    pfm = read_pfm(cache_dir / Path(prov["motif"]["filename"]).name)
                asm_prot = mapping["asm_protein_chain"]
                dup_geom = _reconstruct_duplex_geom(mapping, chains)
                mode_objs.append(
                    dict(
                        meta=m,
                        mapping=mapping,
                        prov=prov,
                        prot_chain_dict=chains[asm_prot],
                        duplex_geom=dup_geom,
                    )
                )
            res_A = valid_modes[0].get("resolution_A")
            entries.append(
                dict(
                    family=fam,
                    tf=tf,
                    motif_id=mid,
                    pdb=pdb,
                    resolution_A=res_A if res_A is not None else 99.0,
                    best_score=max(m["score_bits"] for m in valid_modes),
                    pfm=pfm,
                    modes=mode_objs,
                )
            )
    return entries


def compute_within_tf_noise_floor(entries):
    """Measure cross-PDB angular and axial spread between different PDBs of the SAME (tf, motif_id)."""
    by_tm = defaultdict(list)
    for e in entries:
        by_tm[(e["tf"], e["motif_id"])].append(e)
    diffs = []
    for (tf, mid), elist in sorted(by_tm.items()):
        if len(elist) < 2:
            continue
        ref = elist[0]
        for other in elist[1:]:
            # Match each mode in other to closest mode in ref
            for om in other["modes"]:
                best = min(
                    ref["modes"],
                    key=lambda rm: (
                        abs(om["meta"]["pfm_position"] - rm["meta"]["pfm_position"]) * 34.3
                        + circular_diff_deg(om["meta"]["phi"], rm["meta"]["phi"])
                    ),
                )
                diffs.append(
                    dict(
                        tf=tf,
                        motif_id=mid,
                        pdb1=ref["pdb"],
                        pdb2=other["pdb"],
                        d_pos=abs(om["meta"]["pfm_position"] - best["meta"]["pfm_position"]),
                        d_phi=circular_diff_deg(om["meta"]["phi"], best["meta"]["phi"]),
                        d_r=abs(om["meta"]["r"] - best["meta"]["r"]),
                    )
                )
    return diffs


def run_benchmark(run_dir, cache_dir, out_dir, selection="joint", clean_templates=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = load_calibrated_entries(run_dir, cache_dir, clean_templates=clean_templates)
    noise_floor = compute_within_tf_noise_floor(entries)

    # Pick one canonical best experimental structure per (tf, motif_id) as query target & template candidate
    # (prefer highest score, then best resolution).
    best_entry = {}
    for e in entries:
        key = (e["family"], e["tf"], e["motif_id"])
        cur = best_entry.get(key)
        if cur is None or (e["best_score"], -e["resolution_A"]) > (cur["best_score"], -cur["resolution_A"]):
            best_entry[key] = e

    by_family = defaultdict(list)
    for e in best_entry.values():
        by_family[e["family"]].append(e)

    results = []
    for fam, fam_entries in sorted(by_family.items()):
        tfs_in_fam = {e["tf"] for e in fam_entries}
        if len(tfs_in_fam) < 2:
            continue
        for q in sorted(fam_entries, key=lambda x: (x["tf"], x["motif_id"])):
            # Strict leave-one-TF-out: exclude ALL entries of q["tf"]!
            cand_templates = [t for t in fam_entries if t["tf"] != q["tf"]]
            scored_cands = []
            for t in cand_templates:
                alns = align_pfms(q["pfm"], t["pfm"], min_overlap=5, min_ic_fraction=0.5)
                if not alns:
                    continue
                best_aln = alns[0]
                try:
                    dbd = align_protein_dbd_3d(
                        q["modes"][0]["prot_chain_dict"], t["modes"][0]["prot_chain_dict"]
                    )
                except Exception:
                    continue
                if dbd["seq_aligned_len"] < 20:
                    continue
                # Leak-free selection score (uses ONLY PFM alignment + sequence identity, zero 3D leakage!)
                sel_score = (
                    best_aln["score"] * dbd["seq_identity"]
                    if selection == "joint"
                    else best_aln["score"]
                )
                scored_cands.append((sel_score, best_aln["score"], dbd["seq_identity"], t, best_aln, alns, dbd))
            if not scored_cands:
                results.append(
                    dict(
                        family=fam,
                        query_tf=q["tf"],
                        query_motif=q["motif_id"],
                        query_pdb=q["pdb"],
                        status="no_valid_template",
                    )
                )
                continue
            scored_cands.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]["tf"]))
            _, _, _, t, aln, all_alns, dbd = scored_cands[0]
            pfm_p = calibrate_pfm_alignment(q["pfm"], t["pfm"], aln["score"], n_shuffles=200, seed=42)

            # Evaluate BOTH full-chain COM (com_scope=0) and DBD-core COM (com_scope=1)!
            # 1. Top-1 mode transfer (template mode 0 -> query mode 0)
            qm0 = q["modes"][0]
            tm0 = t["modes"][0]

            pred_full_formula = transfer_cylindrical_formula(
                tm0["meta"]["pfm_position"], tm0["meta"]["phi"], tm0["meta"]["r"], tm0["meta"]["z"], aln
            )
            pred_full_3d = (
                transfer_from_template_duplex(*tm0["duplex_geom"], dbd["t_full_com"], aln)
                if tm0["duplex_geom"] is not None
                else pred_full_formula
            )
            q_full_obs = dict(
                pfm_position=qm0["meta"]["pfm_position"],
                phi=qm0["meta"]["phi"],
                r=qm0["meta"]["r"],
                z=qm0["meta"]["z"],
            )

            # DBD-core COM (com_scope=1) on query and template!
            q_dbd_obs_list = []
            for qm in q["modes"]:
                try:
                    dbd_pair = align_protein_dbd_3d(qm["prot_chain_dict"], tm0["prot_chain_dict"])
                    q_dbd_obs_list.append(_project_com_in_mapping_frame(qm["mapping"], dbd_pair["q_core_com"], qm["duplex_geom"]))
                except Exception:
                    q_dbd_obs_list.append(
                        dict(pfm_position=qm["meta"]["pfm_position"], phi=qm["meta"]["phi"], r=qm["meta"]["r"], z=qm["meta"]["z"])
                    )
            q_dbd_obs0 = q_dbd_obs_list[0]

            t_dbd_preds = []
            t_full_preds = []
            # If PFM alignment has a near-tie (gap <= 0.03, e.g. palindrome), evaluate both top-1 alignment and set of near-tied alignments.
            aln_set = [aln]
            for a2 in all_alns[1:]:
                if aln["score"] - a2["score"] <= 0.03:
                    aln_set.append(a2)
                else:
                    break

            for tm in t["modes"]:
                try:
                    dbd_tm = align_protein_dbd_3d(qm0["prot_chain_dict"], tm["prot_chain_dict"])
                    t_core_com = dbd_tm["t_core_com"]
                except Exception:
                    t_core_com = dbd["t_core_com"]
                t_dbd_in_t = _project_com_in_mapping_frame(tm["mapping"], t_core_com, tm["duplex_geom"])
                for a_use in aln_set:
                    t_full_preds.append(
                        (
                            a_use is aln,
                            transfer_cylindrical_formula(
                                tm["meta"]["pfm_position"], tm["meta"]["phi"], tm["meta"]["r"], tm["meta"]["z"], a_use
                            ),
                        )
                    )
                    t_dbd_preds.append(
                        (
                            a_use is aln,
                            transfer_cylindrical_formula(
                                t_dbd_in_t["pfm_position"], t_dbd_in_t["phi"], t_dbd_in_t["r"], t_dbd_in_t["z"], a_use
                            ),
                        )
                    )

            pred_dbd_top1 = t_dbd_preds[0][1]

            def mode_err(pred, obs):
                d_pos = abs(pred["pfm_position"] - obs["pfm_position"])
                d_phi = circular_diff_deg(pred["phi"], obs["phi"])
                d_r = abs(pred["r"] - obs["r"])
                loc_p = (pred["phi"] - (pred["pfm_position"] - 1.0) * B_TWIST) % 360.0
                loc_o = (obs["phi"] - (obs["pfm_position"] - 1.0) * B_TWIST) % 360.0
                d_loc = circular_diff_deg(loc_p, loc_o)
                return d_pos, d_phi, d_loc, d_r

            # Strict top-1 errors
            f_pos1, f_phi1, f_loc1, f_r1 = mode_err(pred_full_formula, q_full_obs)
            f3_pos1, f3_phi1, _, _ = mode_err(pred_full_3d, q_full_obs)
            d_pos1, d_phi1, d_loc1, d_r1 = mode_err(pred_dbd_top1, q_dbd_obs0)

            # Best multi-mode match (all template modes + near-tied palindrome alignment vs all query modes)
            best_full_set = min(
                (mode_err(pr, dict(pfm_position=qm["meta"]["pfm_position"], phi=qm["meta"]["phi"], r=qm["meta"]["r"], z=qm["meta"]["z"]))
                 for _, pr in t_full_preds for qm in q["modes"]),
                key=lambda x: x[1] + 25.0 * x[0],
            )
            best_dbd_set = min(
                (mode_err(pr, q_obs) for _, pr in t_dbd_preds for q_obs in q_dbd_obs_list),
                key=lambda x: x[1] + 25.0 * x[0],
            )

            # Root-cause diagnosis for any wrong angle (|d_phi_full_top1| > 30 or |d_pos_full_top1| > 1.0)
            is_wrong_full = (f_phi1 > 30.0) or (f_pos1 > 1.0)
            is_wrong_dbd_top1 = (d_phi1 > 30.0) or (d_pos1 > 1.0)
            is_wrong_dbd_set = (best_dbd_set[1] > 30.0) or (best_dbd_set[0] > 1.0)

            if not is_wrong_full:
                diagnosis = "accurate_full_and_dbd"
            elif not is_wrong_dbd_top1:
                diagnosis = "construct_domain_com_shift"
            elif not is_wrong_dbd_set:
                diagnosis = "palindrome_or_dimer_orientation_flip"
            elif "C2H2" in fam:
                diagnosis = "non_transferable_c2h2_zf"
            elif aln["score"] < 0.55 or (pfm_p is not None and pfm_p > 0.05):
                diagnosis = "weak_pfm_alignment"
            elif best_dbd_set[0] >= 0.8 and best_dbd_set[2] <= 25.0:
                diagnosis = "pfm_register_shift_same_groove"
            else:
                diagnosis = "true_3d_binding_mode_divergence"

            results.append(
                dict(
                    family=fam,
                    query_tf=q["tf"],
                    query_motif=q["motif_id"],
                    query_pdb=q["pdb"],
                    query_n_modes=len(q["modes"]),
                    template_tf=t["tf"],
                    template_motif=t["motif_id"],
                    template_pdb=t["pdb"],
                    template_n_modes=len(t["modes"]),
                    status="evaluated",
                    pfm_strand=aln["strand"],
                    pfm_offset=aln["offset"],
                    pfm_score=round(aln["score"], 4),
                    pfm_mean_r=round(aln["mean_col_pearson"], 4),
                    pfm_q_ic_frac=round(aln["q_ic_fraction"], 4),
                    pfm_t_ic_frac=round(aln["t_ic_fraction"], 4),
                    pfm_top_gap=round(aln["top_gap"], 4) if aln.get("top_gap") is not None else None,
                    pfm_emp_p=round(pfm_p, 4) if pfm_p is not None else None,
                    dbd_seq_id=round(dbd["seq_identity"], 4),
                    dbd_core_len=dbd["core_len"],
                    dbd_core_rmsd_A=round(dbd["core_rmsd_A"], 3),
                    q_core_frac=round(dbd["q_core_frac"], 3),
                    t_core_frac=round(dbd["t_core_frac"], 3),
                    # Full-chain COM errors (top-1 & best multi-mode)
                    full_top1_dpos=round(f_pos1, 3),
                    full_top1_dphi=round(f_phi1, 2),
                    full_top1_dloc=round(f_loc1, 2),
                    full_top1_dr=round(f_r1, 2),
                    full_3d_top1_dphi=round(f3_phi1, 2),
                    full_set_dpos=round(best_full_set[0], 3),
                    full_set_dphi=round(best_full_set[1], 2),
                    # DBD-core COM errors (top-1 & best multi-mode)
                    dbd_top1_dpos=round(d_pos1, 3),
                    dbd_top1_dphi=round(d_phi1, 2),
                    dbd_top1_dloc=round(d_loc1, 2),
                    dbd_top1_dr=round(d_r1, 2),
                    dbd_set_dpos=round(best_dbd_set[0], 3),
                    dbd_set_dphi=round(best_dbd_set[1], 2),
                    dbd_set_dloc=round(best_dbd_set[2], 2),
                    dbd_set_dr=round(best_dbd_set[3], 2),
                    diagnosis=diagnosis,
                )
            )

    # Save JSON + TSV
    tag = f"{selection}_clean" if clean_templates else selection
    (out_dir / f"paralog_benchmark_{tag}.json").write_text(
        json.dumps({"selection": selection, "clean_templates": clean_templates, "within_tf_noise_floor": noise_floor, "results": results}, indent=2) + "\n"
    )
    eval_rows = [r for r in results if r["status"] == "evaluated"]
    if eval_rows:
        fields = list(eval_rows[0].keys())
        with (out_dir / f"paralog_benchmark_{tag}.tsv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(eval_rows)
    return noise_floor, results


def print_summary(noise_floor, results, label):
    evals = [r for r in results if r["status"] == "evaluated"]
    print(f"\n================ {label} (n={len(evals)} motif-targets across {len({r['query_tf'] for r in evals})} TFs) ================")
    if noise_floor:
        print(
            f"Within-TF experimental cross-PDB noise floor (n={len(noise_floor)} pairs): "
            f"median |dPos|={np.median([x['d_pos'] for x in noise_floor]):.2f} bp, "
            f"median |dPhi|={np.median([x['d_phi'] for x in noise_floor]):.1f}°, "
            f"p90 |dPhi|={np.percentile([x['d_phi'] for x in noise_floor], 90):.1f}°"
        )
    for name, kp, ka in [
        ("Full-chain COM (Top-1)      ", "full_top1_dpos", "full_top1_dphi"),
        ("Full-chain COM (Multi-mode) ", "full_set_dpos", "full_set_dphi"),
        ("DBD-core COM   (Top-1)      ", "dbd_top1_dpos", "dbd_top1_dphi"),
        ("DBD-core COM   (Multi-mode) ", "dbd_set_dpos", "dbd_set_dphi"),
    ]:
        dp = np.array([r[kp] for r in evals])
        da = np.array([r[ka] for r in evals])
        acc = int(np.sum((da <= 20.0) & (dp <= 0.75)))
        cat_a = int(np.sum(da > 45.0))
        cat_p = int(np.sum(dp > 1.5))
        print(
            f"  {name}: med |dPos|={np.median(dp):.2f} bp, med |dPhi|={np.median(da):5.1f}°, "
            f"accurate(<=20° & <=0.75bp)={acc}/{len(evals)} ({100*acc/len(evals):.1f}%), "
            f"catastrophic(>45°)={cat_a}/{len(evals)} ({100*cat_a/len(evals):.1f}%), (>1.5bp)={cat_p}/{len(evals)}"
        )

    # Breakdown by diagnosis
    from collections import Counter
    print("  Failure-mode diagnosis (full top-1 -> DBD multi-mode):")
    for k, v in Counter(r["diagnosis"] for r in evals).most_common():
        print(f"    {k:36s}: {v}")

    # Filtered high-confidence subset (non-C2H2, pfm_score>=0.65, pfm_emp_p<=0.05, dbd_seq_id>=0.40)
    hi = [
        r for r in evals
        if "C2H2" not in r["family"]
        and r["pfm_score"] >= 0.65
        and (r["pfm_emp_p"] is not None and r["pfm_emp_p"] <= 0.05)
        and r["dbd_seq_id"] >= 0.40
    ]
    if hi:
        dp = np.array([r["dbd_set_dpos"] for r in hi])
        da = np.array([r["dbd_set_dphi"] for r in hi])
        dp_f = np.array([r["full_set_dpos"] for r in hi])
        da_f = np.array([r["full_set_dphi"] for r in hi])
        print(f"  HIGH-CONFIDENCE GATED SUBSET (non-C2H2, pfm>=0.65, p<=0.05, seq_id>=0.40; n={len(hi)}/{len(evals)}):")
        print(f"    Full-chain (multi-mode): med |dPos|={np.median(dp_f):.2f} bp, med |dPhi|={np.median(da_f):.1f}°, >45°={int(np.sum(da_f>45))}/{len(hi)}")
        print(f"    DBD-core   (multi-mode): med |dPos|={np.median(dp):.2f} bp, med |dPhi|={np.median(da):.1f}°, >45°={int(np.sum(da>45))}/{len(hi)}")

    print("\n  Per-case table (sorted by DBD-core multi-mode |dPhi| desc):")
    for r in sorted(evals, key=lambda x: (-x["dbd_set_dphi"], -x["full_top1_dphi"])):
        print(
            f"    {r['family']:16s} {r['query_tf']:7s}({r['query_pdb']})<-{r['template_tf']:7s}({r['template_pdb']}) "
            f"pfm={r['pfm_score']:.2f}(p={r['pfm_emp_p']}) id={r['dbd_seq_id']:.2f} rmsd={r['dbd_core_rmsd_A']:.2f} "
            f"| full1=({r['full_top1_dpos']:4.2f}bp,{r['full_top1_dphi']:5.1f}°) "
            f"dbd1=({r['dbd_top1_dpos']:4.2f}bp,{r['dbd_top1_dphi']:5.1f}°) "
            f"dbdSet=({r['dbd_set_dpos']:4.2f}bp,{r['dbd_set_dphi']:5.1f}°,loc={r['dbd_set_dloc']:4.1f}°) "
            f"[{r['diagnosis']}]"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", default="pfmc2/catalogue_v4/run")
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--out-dir", default="pfmc2/homology_pilot")
    p.add_argument("--selection", choices=["joint", "pfm"], default="joint")
    p.add_argument("--clean-templates", action="store_true")
    a = p.parse_args()
    nf, res = run_benchmark(
        a.run_dir, a.cache_dir, a.out_dir, selection=a.selection, clean_templates=a.clean_templates
    )
    print_summary(nf, res, f"Leave-one-TF-out ({a.selection}, clean={a.clean_templates})")
