#!/usr/bin/env python3
"""Head-to-head benchmark of Biophysical Elastic DNA Leash vs. Rigid B-DNA vs. SAN Hard-Border Leash
on BOTH:
  1. Exact CAP-SELEX spacing recovery (10 resolved Tier 1-2 CAP-SELEX TF pairs), and
  2. Real-world Positive-Unlabeled (PU) classification of all 286 Tier 1-2 exact-PDB experimentally
     tested CAP-SELEX TF pairs (16 positives vs. 270 unlabeled).

Compares 4 physics arms on the exact same crystal-lattice 3D voxel checkpoint (v2_cryst2000_sabdab):
  - rigid:             Straight ideal B-DNA (theta=0, d_omega=0)
  - hard_border_leash: Free bending/twisting inside hard physical borders (zero elastic penalty; SAN analogue)
  - wlc_harmonic:      Exact harmonic Worm-Like Chain penalty (Lp=500A, C=850A) inside hard borders
  - wlc_boltzmann:     Exact Boltzmann free-energy partition integral over all 15 elastic leash poses
                       (incorporating `sahu-soft-spacing` continuous conformational/spacing aggregation)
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
from dna_leash import KBT_KCAL, generate_covariant_leash_poses
from eval_capselex_pu_classify import pu_metrics
from eval_capselex_spacing import best_pwm_match, load_monomer_in_bdna_frame, place_in_bdna
from voxel_lattice_model import voxelize_batch_gpu
from voxel_lattice_v2 import CrystalLatticeVoxelNetV2, compute_thermo_scores_v2


def _collect_contact_boxes(
    m1: dict,
    m2: dict,
    xyz1_min: np.ndarray,
    xyz1_max: np.ndarray,
    xyz2: np.ndarray,
    max_soft_clashes: int = 10,
) -> tuple[int, int, list, list, list, list]:
    """Fast AABB + C-level squared-distance contact & clash check + local 16A box collection."""
    # Ultra-fast AABB rejection (2 microseconds)
    if np.any(xyz1_min - 5.25 > xyz2.max(axis=0)) or np.any(xyz2.min(axis=0) - 5.25 > xyz1_max):
        return 0, 0, [], [], [], []

    xyz1 = m1["xyz"]
    d2 = cdist(xyz1, xyz2, metric="sqeuclidean")
    n_clash = int(np.sum(d2 < 4.0))
    if n_clash > max_soft_clashes:
        return n_clash, 0, [], [], [], []
    i1, _ = np.nonzero(d2 <= 27.04)  # 5.2^2
    if len(i1) == 0:
        return n_clash, 0, [], [], [], []
    contact_r1 = sorted(set(int(m1["ridx"][i]) for i in i1))
    if len(contact_r1) < 2:
        return n_clash, 0, [], [], [], []

    c_l, a_l, f_l, aa_l = [], [], [], []
    for ridx in contact_r1:
        r = m1["residues"][ridx]
        try:
            org_cb, R = backbone_frame(r["n"], r["ca"], r["c"])
        except ValueError:
            continue
        loc1 = (xyz1 - org_cb[None, :]) @ R.T
        mask1 = np.all(np.abs(loc1) <= 8.0, axis=1)
        loc2 = (xyz2 - org_cb[None, :]) @ R.T
        mask2 = np.all(np.abs(loc2) <= 8.0, axis=1)
        if not np.any(mask2):
            continue
        idx1 = np.nonzero(mask1)[0]
        fl1 = np.array(
            [2 if (m1["ridx"][k] == ridx and m1["name"][k] not in BACKBONE_ATOMS) else 0 for k in idx1],
            dtype=np.uint8,
        )
        idx2 = np.nonzero(mask2)[0]
        fl2 = np.ones(len(idx2), dtype=np.uint8)
        c_l.append(np.concatenate([loc1[idx1], loc2[idx2]], axis=0).astype(np.float32))
        a_l.append(np.concatenate([m1["tid"][idx1], m2["tid"][idx2]], axis=0))
        f_l.append(np.concatenate([fl1, fl2], axis=0))
        aa_l.append(r["aa_idx"])
    return n_clash, len(c_l), c_l, a_l, f_l, aa_l


def _boltzmann_partition_score(
    pose_states: list[tuple[float, float, int]],
    baseline_unbound: float,
    clash_val: float,
    beta_dna: float,
) -> float:
    """Exact Boltzmann cooperative free energy over all 15 DNA leash conformations:
        F = log( sum_q w_q * exp(S_q) )
    where w_q = exp(-beta_dna * dg_dna_q) / sum_j exp(-beta_dna * dg_dna_j) is the exact
    prior WLC Boltzmann probability of DNA conformation q.
      - Non-contacting clash-free poses have S_q = baseline_unbound -> contributes w_q * exp(baseline_unbound)
      - Severe clashes (> max_soft_clashes) have S_q = clash_val -> suppresses partition sum
      - Contacting poses have S_q = contact_score -> boosts partition sum when S_q > baseline_unbound
    When all poses are unbound, F == baseline_unbound identically."""
    log_w_raw = [-beta_dna * dg for (_, dg, _) in pose_states]
    m_w = max(log_w_raw)
    log_Z0 = m_w + math.log(sum(math.exp(lw - m_w) for lw in log_w_raw))

    log_terms = []
    for (score_q, dg_q, state_q), lw in zip(pose_states, log_w_raw):
        # state_q: 0 = unbound, 1 = contact, -1 = severe clash
        s_q = score_q if state_q == 1 else (clash_val if state_q == -1 else baseline_unbound)
        log_terms.append((lw - log_Z0) + s_q)

    m_t = max(log_terms)
    return m_t + math.log(sum(math.exp(max(-60.0, lt - m_t)) for lt in log_terms))


@torch.no_grad()
def score_placements_with_leash(
    m1: dict,
    m2: dict,
    placements: list[tuple[int, bool]],
    model: CrystalLatticeVoxelNetV2,
    device: torch.device,
) -> list[dict]:
    """For each (delta, same_strand) placement, generate all 15 covariant DNA leash poses,
    run ONE batched GPU forward pass over all contacting poses, and return per-placement scores
    for all 4 arms: `rigid`, `hard_border_leash`, `wlc_harmonic`, `wlc_boltzmann`."""
    xyz1 = m1["xyz"]
    xyz1_min = xyz1.min(axis=0)
    xyz1_max = xyz1.max(axis=0)
    c1_ctr = xyz1.mean(axis=0)
    r1_max = float(np.max(np.linalg.norm(xyz1 - c1_ctr[None, :], axis=1)))

    # Precompute r2_max once (invariant under rigid B-DNA placement)
    r2_max = float(np.max(np.linalg.norm(m2["xyz"] - m2["xyz"].mean(axis=0)[None, :], axis=1)))

    batch_c, batch_a, batch_f, batch_aa = [], [], [], []
    # Track slices: (place_idx, pose_idx, dg_dna, n_clash, s0, s1)
    slices = []
    # Per-placement metadata & per-pose state list [(q_idx, dg_dna, state)]
    place_meta = []
    place_pose_dgs: list[list[tuple[int, float, int]]] = []

    for p_idx, (delta, ss) in enumerate(placements):
        xyz2_rig = place_in_bdna(m2["xyz"], delta, ss)
        # Generous bounding-sphere margin (+12 A accounts for max ~24 deg DNA bend!)
        if float(np.linalg.norm(xyz2_rig.mean(axis=0) - c1_ctr)) > (r1_max + r2_max + 12.0):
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
            ncl, nres, cq, aq, fq, aaq = _collect_contact_boxes(m1, m2, xyz1_min, xyz1_max, cq_xyz)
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

    # Batched GPU scoring across all contacting poses of this pair
    arr_dec = np.zeros(len(batch_c), dtype=np.float32)
    arr_id = np.zeros(len(batch_c), dtype=np.float32)
    for s in range(0, len(batch_c), 128):
        e = min(s + 128, len(batch_c))
        aa_t = torch.tensor(batch_aa[s:e], dtype=torch.long, device=device)
        xb, _, _ = voxelize_batch_gpu(batch_c[s:e], batch_a[s:e], batch_f[s:e], device, drop_inter=False)
        xu, _, _ = voxelize_batch_gpu(batch_c[s:e], batch_a[s:e], batch_f[s:e], device, drop_inter=True)
        th = compute_thermo_scores_v2(model, xb, xu, aa_t)
        arr_dec[s:e] = th["decoy_score"].cpu().numpy()
        arr_id[s:e] = th["d_logp_id"].cpu().numpy()

    # Map (p_idx, q_idx) -> scored pose dict
    pose_score_map: dict[tuple[int, int], dict] = {}
    for p_idx, q_idx, dg_dna, ncl, s0, s1 in slices:
        mean_dec = float(arr_dec[s0:s1].mean())
        sum_dec = float(arr_dec[s0:s1].sum())
        sum_id = float(arr_id[s0:s1].sum())
        pose_score_map[(p_idx, q_idx)] = {
            "dg_dna": dg_dna,
            "ncl": ncl,
            "nres": s1 - s0,
            "mean_dec": mean_dec,
            "sum_dec": sum_dec - 0.35 * ncl,
            "sum_comb": sum_id + 0.5 * sum_dec - 0.35 * ncl,
        }

    # Physical inverse thermal energy beta = 1 / k_B T = 1.688 (kcal/mol)^-1
    beta_phys = 1.0 / KBT_KCAL
    out = []
    for p_idx, meta in enumerate(place_meta):
        pinfo = place_pose_dgs[p_idx]
        rig_d = pose_score_map.get((p_idx, 0))
        rig_sum_dec = rig_d["sum_dec"] if rig_d is not None else (-5.0 if meta["rigid_clash"] > 10 else 0.0)
        rig_mean_dec = rig_d["mean_dec"] if rig_d is not None else (-5.0 if meta["rigid_clash"] > 10 else -3.0)

        if not pinfo:
            out.append({
                **meta,
                "rigid_sum_dec": round(rig_sum_dec, 4),
                "hard_sum_dec": round(rig_sum_dec, 4),
                "wlc_sum_dec": round(rig_sum_dec, 4),
                "boltz_sum_dec": round(rig_sum_dec, 4),
                "rigid_mean_dec": round(rig_mean_dec, 4),
                "hard_mean_dec": round(rig_mean_dec, 4),
                "wlc_mean_dec": round(rig_mean_dec, 4),
                "boltz_mean_dec": round(rig_mean_dec, 4),
            })
            continue

        # Collect contacting poses for this placement
        contact_poses = [(q_idx, pose_score_map[(p_idx, q_idx)]) for (q_idx, _, st) in pinfo if st == 1]

        if not contact_poses:
            # No contacting pose in leash; still compute Boltzmann clash entropy if rigid clashes!
            sum_states = [(0.0, dg, st) for (_, dg, st) in pinfo]
            mean_states = [(-3.0, dg, st) for (_, dg, st) in pinfo]
            hard_sum_dec = 0.0 if any(st == 0 for (_, _, st) in pinfo) else -5.0
            hard_mean_dec = -3.0 if any(st == 0 for (_, _, st) in pinfo) else -5.0
            wlc_sum_dec = hard_sum_dec
            wlc_mean_dec = hard_mean_dec
            boltz_sum_dec = _boltzmann_partition_score(sum_states, 0.0, -10.0, beta_phys)
            boltz_mean_dec = _boltzmann_partition_score(mean_states, -3.0, -10.0, beta_phys)
        else:
            # Arm B: SAN Hard-Border Leash (zero elastic penalty inside physical ceiling)
            hard_sum_dec = max(d["sum_dec"] for _, d in contact_poses)
            hard_mean_dec = max(d["mean_dec"] for _, d in contact_poses)

            # Arm C: Harmonic WLC Leash (exact physical WLC energy beta_phys * dg_dna subtracted from score)
            # In dimensionless k_B T units (beta_phys = 1/0.5924 = 1.688 per kcal/mol)
            wlc_sum_dec = max(d["sum_dec"] - beta_phys * d["dg_dna"] for _, d in contact_poses)
            wlc_mean_dec = max(d["mean_dec"] - (0.5 * beta_phys) * d["dg_dna"] for _, d in contact_poses)

            # Arm D: Exact Boltzmann Partition Integral over all 15 conformations
            sum_states = [
                (pose_score_map[(p_idx, q)]["sum_dec"] if st == 1 else 0.0, dg, st)
                for (q, dg, st) in pinfo
            ]
            mean_states = [
                (pose_score_map[(p_idx, q)]["mean_dec"] if st == 1 else -3.0, dg, st)
                for (q, dg, st) in pinfo
            ]
            boltz_sum_dec = _boltzmann_partition_score(sum_states, 0.0, -10.0, beta_phys)
            boltz_mean_dec = _boltzmann_partition_score(mean_states, -3.0, -10.0, beta_phys)

        out.append({
            **meta,
            "rigid_sum_dec": round(rig_sum_dec, 4),
            "hard_sum_dec": round(hard_sum_dec, 4),
            "wlc_sum_dec": round(wlc_sum_dec, 4),
            "boltz_sum_dec": round(boltz_sum_dec, 4),
            "rigid_mean_dec": round(rig_mean_dec, 4),
            "hard_mean_dec": round(hard_mean_dec, 4),
            "wlc_mean_dec": round(wlc_mean_dec, 4),
            "boltz_mean_dec": round(boltz_mean_dec, 4),
        })
    return out


def _lse(vals: list[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(max(-60.0, v - m)) for v in vals) / len(vals))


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
    args = p.parse_args()

    t0 = time.time()
    # Load all 64 Tier 1-2 exact experimental PDB monomers
    with open(args.atlas_index) as f:
        atlas_rows = list(csv.DictReader(f, delimiter="\t"))
    monomers: dict[str, dict] = {}
    for r in atlas_rows:
        if r["tier"] not in ("1", "2") or r.get("is_sym_rep") != "1":
            continue
        tf = r["tf"].upper()
        if tf in monomers:
            continue
        pfm_p = args.pfmc2_root / "atlas_v03" / r["pfmc2_relpath"]
        cands = list(args.pfmc2_root.rglob(f"{pfm_p.stem}_motif_mapping.json"))
        if not cands:
            continue
        m = load_monomer_in_bdna_frame(pfm_p, cands[0], args.cif_cache)
        if m is not None:
            m["family"] = r["family"]
            monomers[tf] = m
    print(f"Loaded {len(monomers)} Tier 1-2 exact-PDB monomers ({time.time()-t0:.1f}s).", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=True)
    model = CrystalLatticeVoxelNetV2(base_ch=ck.get("base_ch", 24)).to(device)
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
            if tf1 not in monomers or tf2 not in monomers or d["motif_ID"] not in avail:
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
        "rigid_mean_dec", "hard_mean_dec", "wlc_mean_dec", "boltz_mean_dec",
    ]
    sp_results = []
    for pr in spacing_pairs:
        d_exp = pr["delta_exp"]
        ss = pr["same_strand"]
        deltas = list(range(max(-14, d_exp - 10), min(20, d_exp + 11)))
        if d_exp not in deltas:
            deltas.append(d_exp)
        rows = score_placements_with_leash(
            monomers[pr["tf1"]], monomers[pr["tf2"]], [(d, ss) for d in deltas], model, device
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
    print("\n=== PART 1: CAP-SELEX SPACING RECOVERY (Rigid vs. Hard-Border vs. WLC vs. Boltzmann) ===", flush=True)
    print(
        f"Contacting at experimental spacing: rigid={spacing_summary['n_contacting_rigid']}/{spacing_summary['n_pairs']}  ->  "
        f"DNA leash={spacing_summary['n_contacting_leash']}/{spacing_summary['n_pairs']}",
        flush=True,
    )
    for k, v in spacing_summary["mean_auroc"].items():
        print(f"  {k:18s}: mean spacing AUROC = {v:.4f}", flush=True)

    # ========== PART 2: REAL-WORLD PU CLASSIFICATION (ALL 286 TIER 1-2 EXACT-PDB TESTED PAIRS) ==========
    with open(args.pairs_tsv) as f:
        pair_rows = [r for r in csv.DictReader(f, delimiter="\t") if r["tf1"] in monomers and r["tf2"] in monomers]
    print(
        f"\n=== PART 2: PU CAP-SELEX CLASSIFICATION (n={len(pair_rows)} Tier 1-2 exact-PDB pairs, "
        f"pos={sum(int(r['is_positive']) for r in pair_rows)}) ===",
        flush=True,
    )

    placements_54 = [(d, ss) for ss in (True, False) for d in range(-10, 17)]
    y_pu = np.asarray([int(r["is_positive"]) for r in pair_rows], dtype=np.int64)
    # Track both max-over-placements AND soft-spacing LSE-over-placements (sahu-soft-spacing!)
    metric_keys = arms + [f"lse_{k}" for k in ("rigid_mean_dec", "hard_mean_dec", "wlc_mean_dec", "boltz_mean_dec", "boltz_sum_dec")]
    pair_scores: dict[str, list[float]] = {k: [] for k in metric_keys}
    pair_scores["n_rigid_contact_placements"] = []
    pair_scores["n_leash_contact_placements"] = []

    for idx, r in enumerate(pair_rows):
        rows = score_placements_with_leash(monomers[r["tf1"]], monomers[r["tf2"]], placements_54, model, device)
        for k in arms:
            pair_scores[k].append(max(x[k] for x in rows))
        for k in ("rigid_mean_dec", "hard_mean_dec", "wlc_mean_dec", "boltz_mean_dec", "boltz_sum_dec"):
            pair_scores[f"lse_{k}"].append(_lse([x[k] for x in rows]))
        pair_scores["n_rigid_contact_placements"].append(sum(x["rigid_contact"] for x in rows))
        pair_scores["n_leash_contact_placements"].append(sum(x["leash_contact"] for x in rows))
        if (idx + 1) % 50 == 0 or (idx + 1) == len(pair_rows):
            print(f"  Scored {idx+1}/{len(pair_rows)} Tier 1-2 pairs ({time.time()-t0:.1f}s)", flush=True)

    pu_summary = {}
    for k in metric_keys + ["n_rigid_contact_placements", "n_leash_contact_placements"]:
        m = pu_metrics(y_pu, np.asarray(pair_scores[k], dtype=np.float64))
        pu_summary[k] = m
        print(
            f"  {k:28s}: PU-AUC={m['pu_auroc_obs']:.4f} (est@20%={m['est_true_auroc_alpha20pct']:.4f})  "
            f"Lift@10%={m['lift_top10pct']:.2f}x  Lift@20%={m['lift_top20pct']:.2f}x  "
            f"Rec@20%={m['recall_top20pct']:.3f}  p={m['mwu_p']}",
            flush=True,
        )

    out = {
        "spacing_benchmark": spacing_summary,
        "pu_tier1_2_benchmark": pu_summary,
        "elapsed_s": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nWrote {args.out_json} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
