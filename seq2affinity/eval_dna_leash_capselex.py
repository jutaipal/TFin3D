#!/usr/bin/env python3
"""Head-to-head benchmark of Biophysical Elastic DNA Leash vs. Rigid B-DNA vs. SAN Hard-Border Leash
on:
  1. Exact CAP-SELEX spacing recovery (10 resolved Tier 1-2 CAP-SELEX TF pairs),
  2. Real-world PU classification of all 286 Tier 1-2 exact-PDB tested CAP-SELEX pairs (16 pos / 270 unl),
  3. Optionally all 808 Tier 1-3 tested CAP-SELEX pairs (79 pos / 729 unl) via `--include-tier3`.

Fixes both failure modes diagnosed in the initial DNA leash run:
  - Fix 1 (WLC unbound floor): Any clash-free unbound DNA pose has E = 0.0 and is always included
    in max/Boltzmann aggregation so unfavorable bent poses never drop a valid placement below 0.0.
  - Fix 2 (Grazing-contact shrinkage & clash penalty): Empirical-Bayes size-regularized interface
    energy `E_EB = (n0 / (n_res + n0)) * (sum_decoy - 0.35 * n_clash)` (n0 = 6.0) eliminates
    high-variance 2-residue bent grazing contacts while keeping DBD-size invariance and exact unit
    commensurability with WLC elastic cost `beta_phys * dg_dna` (in k_B T units).

Also precomputes static per-residue TF1 local 16A boxes once per monomer (~10x CPU speedup)
and uses bfloat16/batch=512 GPU inference.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist

from audit_datasets import read_xlsx_sheet
from crystal_lattice import BACKBONE_ATOMS, backbone_frame
from dna_leash import (
    KBT_KCAL,
    boltzmann_coop_free_energy,
    eb_interface_energy,
    generate_covariant_leash_poses,
)
from eval_capselex_pu_classify import load_all_t123_monomers, pu_metrics
from eval_capselex_spacing import best_pwm_match, place_in_bdna
from voxel_lattice_model import voxelize_batch_gpu
from voxel_lattice_v2 import CrystalLatticeVoxelNetV2, compute_thermo_scores_v2
from voxel_lattice_v3 import CrystalLatticeVoxelNetV3, compute_thermo_scores_v3


def prepare_monomer_cache(m: dict) -> None:
    """Precompute static TF1 local 16A boxes and bounding stats ONCE per monomer (~10x speedup)."""
    xyz1 = np.asarray(m["xyz"], dtype=np.float64)
    m["xyz"] = xyz1
    m["xyz_min"] = xyz1.min(axis=0)
    m["xyz_max"] = xyz1.max(axis=0)
    m["ctr"] = xyz1.mean(axis=0)
    m["r_max"] = float(np.max(np.linalg.norm(xyz1 - m["ctr"][None, :], axis=1)))

    res_cache = []
    cb_list = []
    for ridx, r in enumerate(m["residues"]):
        try:
            org_cb, R = backbone_frame(r["n"], r["ca"], r["c"])
        except ValueError:
            res_cache.append(None)
            cb_list.append(np.array([1e6, 1e6, 1e6], dtype=np.float64))
            continue
        loc1 = (xyz1 - org_cb[None, :]) @ R.T
        mask1 = np.all(np.abs(loc1) <= 8.0, axis=1)
        idx1 = np.nonzero(mask1)[0]
        fl1 = np.array(
            [2 if (m["ridx"][k] == ridx and m["name"][k] not in BACKBONE_ATOMS) else 0 for k in idx1],
            dtype=np.uint8,
        )
        res_cache.append((
            org_cb,
            R.T.astype(np.float64),
            loc1[idx1].astype(np.float32),
            m["tid"][idx1],
            fl1,
            int(r["aa_idx"]),
        ))
        cb_list.append(org_cb)
    m["res_cache"] = res_cache
    m["cb_xyz"] = np.asarray(cb_list, dtype=np.float64)


def _collect_contact_boxes_fast(
    m1: dict,
    m2: dict,
    xyz2: np.ndarray,
    max_soft_clashes: int = 10,
) -> tuple[int, int, list, list, list, list]:
    """Ultra-fast AABB + C-level squared-distance contact check using precomputed TF1 local boxes."""
    if np.any(m1["xyz_min"] - 5.25 > xyz2.max(axis=0)) or np.any(xyz2.min(axis=0) - 5.25 > m1["xyz_max"]):
        return 0, 0, [], [], [], []

    d2 = cdist(m1["xyz"], xyz2, metric="sqeuclidean")
    n_clash = int(np.sum(d2 < 4.0))
    if n_clash > max_soft_clashes:
        return n_clash, 0, [], [], [], []
    i1, _ = np.nonzero(d2 <= 27.04)  # 5.2^2
    if len(i1) == 0:
        return n_clash, 0, [], [], [], []
    contact_r1 = sorted(set(int(m1["ridx"][i]) for i in i1))
    if len(contact_r1) < 2:
        return n_clash, 0, [], [], [], []

    # Pre-filter TF2 atoms within 14 A (sqrt(3)*8 = 13.86 A) of each contacting CB in ONE vectorized cdist
    cb_sub = m1["cb_xyz"][contact_r1]
    d2_cb = cdist(cb_sub, xyz2, metric="sqeuclidean")

    c_l, a_l, f_l, aa_l = [], [], [], []
    res_cache = m1["res_cache"]
    tid2 = m2["tid"]
    for local_i, ridx in enumerate(contact_r1):
        rc = res_cache[ridx]
        if rc is None:
            continue
        near2 = np.nonzero(d2_cb[local_i] <= 193.0)[0]
        if len(near2) == 0:
            continue
        org_cb, RT, loc1_f32, tid1, fl1, aa_idx = rc
        loc2_cand = (xyz2[near2] - org_cb[None, :]) @ RT
        mask2 = np.all(np.abs(loc2_cand) <= 8.0, axis=1)
        if not np.any(mask2):
            continue
        idx2 = near2[mask2]
        loc2_f32 = loc2_cand[mask2].astype(np.float32)
        fl2 = np.ones(len(idx2), dtype=np.uint8)
        c_l.append(np.concatenate([loc1_f32, loc2_f32], axis=0))
        a_l.append(np.concatenate([tid1, tid2[idx2]], axis=0))
        f_l.append(np.concatenate([fl1, fl2], axis=0))
        aa_l.append(aa_idx)
    return n_clash, len(c_l), c_l, a_l, f_l, aa_l


@torch.no_grad()
def score_placements_with_leash(
    m1: dict,
    m2: dict,
    placements: list[tuple[int, bool]],
    model: CrystalLatticeVoxelNetV2,
    device: torch.device,
    n0: float = 6.0,
) -> list[dict]:
    """Score all (delta, same_strand) placements across 15 covariant DNA leash poses in ONE
    GPU batch, returning both legacy (`sum_dec`, `mean_dec`) and fixed Empirical-Bayes (`eb_dec`)
    scores across all 4 physics arms: `rigid`, `hard`, `wlc`, `boltz`."""
    xyz1 = m1["xyz"]
    c1_ctr = m1["ctr"]
    r_sum_margin = m1["r_max"] + m2["r_max"] + 12.0

    batch_c, batch_a, batch_f, batch_aa = [], [], [], []
    slices = []
    place_meta = []
    place_pose_dgs: list[list[tuple[int, float, int]]] = []

    for p_idx, (delta, ss) in enumerate(placements):
        xyz2_rig = place_in_bdna(m2["xyz"], delta, ss)
        if float(np.linalg.norm(xyz2_rig.mean(axis=0) - c1_ctr)) > r_sum_margin:
            place_meta.append({
                "delta": delta, "same_strand": ss,
                "rigid_clash": 0, "rigid_contact": 0, "leash_contact": 0,
            })
            place_pose_dgs.append([])
            continue

        poses, coords_list = generate_covariant_leash_poses(xyz1, xyz2_rig)
        pose_info: list[tuple[int, float, int]] = []
        rig_cl = 0
        rig_nres = 0
        leash_any_contact = 0

        for q_idx, (pose, cq_xyz) in enumerate(zip(poses, coords_list)):
            ncl, nres, cq, aq, fq, aaq = _collect_contact_boxes_fast(m1, m2, cq_xyz)
            if q_idx == 0:
                rig_cl = ncl
                rig_nres = nres
            if nres > 0:
                leash_any_contact = 1
                s0 = len(batch_c)
                batch_c.extend(cq); batch_a.extend(aq); batch_f.extend(fq); batch_aa.extend(aaq)
                slices.append((p_idx, q_idx, pose.dg_dna_kcal, ncl, s0, len(batch_c)))
                pose_info.append((q_idx, pose.dg_dna_kcal, 1))
            elif ncl > 10:
                pose_info.append((q_idx, pose.dg_dna_kcal, -1))
            else:
                pose_info.append((q_idx, pose.dg_dna_kcal, 0))

        place_meta.append({
            "delta": delta, "same_strand": ss,
            "rigid_clash": rig_cl, "rigid_contact": int(rig_nres > 0), "leash_contact": leash_any_contact,
        })
        place_pose_dgs.append(pose_info)

    # Fast GPU batched inference (batch_size=512 + bfloat16 autocast on CUDA)
    arr_dec = np.zeros(len(batch_c), dtype=np.float32)
    use_amp = (device.type == "cuda")
    score_fn = compute_thermo_scores_v3 if isinstance(model, CrystalLatticeVoxelNetV3) else compute_thermo_scores_v2
    for s in range(0, len(batch_c), 512):
        e = min(s + 512, len(batch_c))
        aa_t = torch.tensor(batch_aa[s:e], dtype=torch.long, device=device)
        xb, _, _ = voxelize_batch_gpu(batch_c[s:e], batch_a[s:e], batch_f[s:e], device, drop_inter=False)
        xu, _, _ = voxelize_batch_gpu(batch_c[s:e], batch_a[s:e], batch_f[s:e], device, drop_inter=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            th = score_fn(model, xb, xu, aa_t)
        arr_dec[s:e] = th["decoy_score"].float().cpu().numpy()

    pose_score_map: dict[tuple[int, int], dict] = {}
    for p_idx, q_idx, dg_dna, ncl, s0, s1 in slices:
        nres = s1 - s0
        sum_dec_raw = float(arr_dec[s0:s1].sum())
        mean_dec = sum_dec_raw / nres
        sum_dec = sum_dec_raw - 0.35 * ncl
        eb_dec = eb_interface_energy(sum_dec_raw, nres, ncl, n0=n0, clash_pen=0.35)
        pose_score_map[(p_idx, q_idx)] = {
            "dg_dna": dg_dna,
            "ncl": ncl,
            "nres": nres,
            "mean_dec": mean_dec,
            "sum_dec": sum_dec,
            "eb_dec": eb_dec,
        }

    beta_phys = 1.0 / KBT_KCAL
    out = []
    for p_idx, meta in enumerate(place_meta):
        pinfo = place_pose_dgs[p_idx]
        rig_d = pose_score_map.get((p_idx, 0))
        rig_sum = rig_d["sum_dec"] if rig_d is not None else (-5.0 if meta["rigid_clash"] > 10 else 0.0)
        rig_eb = rig_d["eb_dec"] if rig_d is not None else (-5.0 if meta["rigid_clash"] > 10 else 0.0)

        if not pinfo:
            out.append({
                **meta,
                "rigid_sum_dec": round(rig_sum, 4),
                "hard_sum_dec": round(rig_sum, 4),
                "wlc_sum_dec": round(rig_sum, 4),
                "boltz_sum_dec": round(rig_sum, 4),
                "rigid_eb_dec": round(rig_eb, 4),
                "hard_eb_dec": round(rig_eb, 4),
                "wlc_eb_dec": round(rig_eb, 4),
                "boltz_eb_dec": round(rig_eb, 4),
            })
            continue

        # Build exact conformational state vectors including unbound (E=0.0) and clash (E=-10.0)
        # Fix 1: unbound clash-free poses are ALWAYS part of the candidate set for max & Boltzmann!
        sum_states = []
        eb_states = []
        hard_sum_cands, wlc_sum_cands = [], []
        hard_eb_cands, wlc_eb_cands = [], []

        for q, dg, st in pinfo:
            if st == 1:
                d = pose_score_map[(p_idx, q)]
                sum_states.append((d["sum_dec"], dg, 1))
                eb_states.append((d["eb_dec"], dg, 1))
                hard_sum_cands.append(d["sum_dec"])
                wlc_sum_cands.append(d["sum_dec"] - beta_phys * dg)
                hard_eb_cands.append(d["eb_dec"])
                wlc_eb_cands.append(d["eb_dec"] - beta_phys * dg)
            elif st == 0:
                sum_states.append((0.0, dg, 0))
                eb_states.append((0.0, dg, 0))
                hard_sum_cands.append(0.0)
                wlc_sum_cands.append(-beta_phys * dg)
                hard_eb_cands.append(0.0)
                wlc_eb_cands.append(-beta_phys * dg)
            else:
                sum_states.append((-10.0, dg, -1))
                eb_states.append((-10.0, dg, -1))
                hard_sum_cands.append(-5.0)
                wlc_sum_cands.append(-5.0 - beta_phys * dg)
                hard_eb_cands.append(-5.0)
                wlc_eb_cands.append(-5.0 - beta_phys * dg)

        out.append({
            **meta,
            "rigid_sum_dec": round(rig_sum, 4),
            "hard_sum_dec": round(max(hard_sum_cands), 4),
            "wlc_sum_dec": round(max(wlc_sum_cands), 4),
            "boltz_sum_dec": round(boltzmann_coop_free_energy(sum_states, 0.0, -10.0, beta_phys), 4),
            "rigid_eb_dec": round(rig_eb, 4),
            "hard_eb_dec": round(max(hard_eb_cands), 4),
            "wlc_eb_dec": round(max(wlc_eb_cands), 4),
            "boltz_eb_dec": round(boltzmann_coop_free_energy(eb_states, 0.0, -10.0, beta_phys), 4),
        })
    return out


def _lse(vals: list[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(max(-60.0, v - m)) for v in vals) / len(vals))


def _summarize_pu(y: np.ndarray, scores: dict[str, list[float]], keys: list[str], label: str) -> dict:
    print(f"\n--- PU Results: {label} (n={len(y)}, pos={int(y.sum())}) ---", flush=True)
    res = {}
    for k in keys:
        m = pu_metrics(y, np.asarray(scores[k], dtype=np.float64))
        res[k] = m
        print(
            f"  {k:24s}: PU-AUC={m['pu_auroc_obs']:.4f} (est@20%={m['est_true_auroc_alpha20pct']:.4f})  "
            f"AP={m['pu_ap_obs']:.4f}  Lift@10%={m['lift_top10pct']:.2f}x  Lift@20%={m['lift_top20pct']:.2f}x "
            f"(Rec={m['recall_top20pct']:.3f})  p={m['mwu_p']}",
            flush=True,
        )
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--osmala-xlsx", type=Path, required=True)
    p.add_argument("--s2a-zip", type=Path, required=True)
    p.add_argument("--pairs-tsv", type=Path, required=True)
    p.add_argument("--atlas-index", type=Path, required=True)
    p.add_argument("--pfmc2-root", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--cif-cache", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--include-tier3", action="store_true")
    p.add_argument("--n0", type=float, default=6.0)
    args = p.parse_args()

    t0 = time.time()
    all_monomers = load_all_t123_monomers(args.atlas_index, args.pfmc2_root, args.cif_cache)
    monomers = all_monomers if args.include_tier3 else {k: v for k, v in all_monomers.items() if v["tier"] in (1, 2)}
    for m in monomers.values():
        prepare_monomer_cache(m)
    t12_set = {k for k, v in monomers.items() if v["tier"] in (1, 2)}
    print(f"Loaded & cached {len(monomers)} monomers ({len(t12_set)} Tier 1-2) in {time.time()-t0:.1f}s.", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=True)
    is_v3 = ck.get("arch") == "v3" or ("res_film.weight" in ck["state_dict"])
    cls = CrystalLatticeVoxelNetV3 if is_v3 else CrystalLatticeVoxelNetV2
    model = cls(base_ch=ck.get("base_ch", 24)).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    # ========== PART 1: EXACT CAP-SELEX SPACING RECOVERY (10 Tier 1-2 pairs) ==========
    s4 = read_xlsx_sheet(args.osmala_xlsx, 4)
    hdr = s4[0]
    s4_rows = [dict(zip(hdr, r + [""] * (len(hdr) - len(r)))) for r in s4[1:] if any(r)]
    spacing_pairs = []
    with zipfile.ZipFile(args.s2a_zip) as z:
        avail = {Path(n).stem: n for n in z.namelist()
                 if "separate_without_protein_sequences/" in n and not n.endswith("/") and "__MACOSX" not in n}
        for d in s4_rows:
            if d.get("included_in_S2A") != "yes" or d.get("experiment") != "CAP-SELEX":
                continue
            tf1, tf2 = d["TF1"].upper(), d["TF2"].upper()
            if tf1 not in t12_set or tf2 not in t12_set or d["motif_ID"] not in avail:
                continue
            with z.open(avail[d["motif_ID"]]) as f:
                f.readline()
                first = f.readline().decode().strip().split("\t")
            top_km = first[0].strip().upper().strip("N")
            if len(top_km) < 9:
                continue
            sc1, c1, s1, _ = best_pwm_match(top_km, monomers[tf1]["lo"])
            sc2, c2, s2, _ = best_pwm_match(top_km, monomers[tf2]["lo"])
            if sc1 < 3.5 or sc2 < 3.5:
                continue
            d_exp = int((c2 - c1) * s1)
            if -20 <= d_exp <= 25:
                spacing_pairs.append({
                    "motif_ID": d["motif_ID"], "tf1": tf1, "tf2": tf2,
                    "delta_exp": d_exp, "same_strand": (s1 == s2),
                })

    arms = [
        "rigid_sum_dec", "hard_sum_dec", "wlc_sum_dec", "boltz_sum_dec",
        "rigid_eb_dec", "hard_eb_dec", "wlc_eb_dec", "boltz_eb_dec",
    ]
    sp_results = []
    for pr in spacing_pairs:
        d_exp = pr["delta_exp"]
        ss = pr["same_strand"]
        deltas = list(range(max(-14, d_exp - 10), min(20, d_exp + 11)))
        if d_exp not in deltas:
            deltas.append(d_exp)
        rows = score_placements_with_leash(
            monomers[pr["tf1"]], monomers[pr["tf2"]], [(d, ss) for d in deltas], model, device, n0=args.n0
        )
        exp_r = next(x for x in rows if x["delta"] == d_exp)
        aucs = {}
        for k in arms:
            val = exp_r[k]
            better = sum(1 for x in rows if x[k] > val)
            tied = sum(1 for x in rows if x[k] == val)
            aucs[k] = round((len(rows) - 1 - better - 0.5 * (tied - 1)) / max(len(rows) - 1, 1), 4)
        sp_results.append({
            **pr,
            "rigid_contact": exp_r["rigid_contact"],
            "leash_contact": exp_r["leash_contact"],
            "aucs": aucs,
        })

    spacing_summary = {
        "n_pairs": len(sp_results),
        "n_contacting_rigid": sum(x["rigid_contact"] for x in sp_results),
        "n_contacting_leash": sum(x["leash_contact"] for x in sp_results),
        "mean_auroc": {k: round(float(np.mean([x["aucs"][k] for x in sp_results])), 4) for k in arms},
        "per_pair": sp_results,
    }
    print(f"\n=== PART 1: CAP-SELEX SPACING RECOVERY (n0={args.n0}, {time.time()-t0:.1f}s) ===", flush=True)
    print(
        f"Contacting at experimental spacing: rigid={spacing_summary['n_contacting_rigid']}/{spacing_summary['n_pairs']}  ->  "
        f"DNA leash={spacing_summary['n_contacting_leash']}/{spacing_summary['n_pairs']}",
        flush=True,
    )
    for k, v in spacing_summary["mean_auroc"].items():
        print(f"  {k:18s}: mean spacing AUROC = {v:.4f}", flush=True)

    # ========== PART 2: PU CAP-SELEX CLASSIFICATION (Tier 1-2 & Tier 1-3) ==========
    with open(args.pairs_tsv) as f:
        pair_rows = [r for r in csv.DictReader(f, delimiter="\t") if r["tf1"] in monomers and r["tf2"] in monomers]
    print(
        f"\n=== PART 2: PU CAP-SELEX CLASSIFICATION (total={len(pair_rows)}, "
        f"pos={sum(int(r['is_positive']) for r in pair_rows)}) ===",
        flush=True,
    )

    placements_54 = [(d, ss) for ss in (True, False) for d in range(-10, 17)]
    lse_keys = ["lse_rigid_eb_dec", "lse_hard_eb_dec", "lse_wlc_eb_dec", "lse_boltz_eb_dec", "lse_boltz_sum_dec"]
    metric_keys = arms + lse_keys
    pair_scores: dict[str, list[float]] = {k: [] for k in metric_keys}
    is_t12 = []

    for idx, r in enumerate(pair_rows):
        rows = score_placements_with_leash(
            monomers[r["tf1"]], monomers[r["tf2"]], placements_54, model, device, n0=args.n0
        )
        for k in arms:
            pair_scores[k].append(max(x[k] for x in rows))
        for base_k in ("rigid_eb_dec", "hard_eb_dec", "wlc_eb_dec", "boltz_eb_dec", "boltz_sum_dec"):
            pair_scores[f"lse_{base_k}"].append(_lse([x[base_k] for x in rows]))
        is_t12.append((r["tf1"] in t12_set) and (r["tf2"] in t12_set))
        if (idx + 1) % 100 == 0 or (idx + 1) == len(pair_rows):
            print(f"  Scored {idx+1}/{len(pair_rows)} pairs ({time.time()-t0:.1f}s)", flush=True)

    y_all = np.asarray([int(r["is_positive"]) for r in pair_rows], dtype=np.int64)
    t12_mask = np.asarray(is_t12, dtype=bool)
    pu_t12 = _summarize_pu(
        y_all[t12_mask],
        {k: [v for v, m in zip(pair_scores[k], is_t12) if m] for k in metric_keys},
        metric_keys,
        "Tier 1-2 Exact PDB",
    )
    pu_t123 = _summarize_pu(y_all, pair_scores, metric_keys, "Tier 1-3 All Atlas") if args.include_tier3 else None

    out = {
        "n0": args.n0,
        "spacing_benchmark": spacing_summary,
        "pu_tier1_2_benchmark": pu_t12,
        "pu_tier1_3_benchmark": pu_t123,
        "elapsed_s": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nWrote {args.out_json} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
