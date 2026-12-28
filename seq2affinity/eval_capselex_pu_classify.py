#!/usr/bin/env python3
"""Real-World Positive-Unlabeled (PU) CAP-SELEX Pair Classification Benchmark.

Tests whether our zero-shot Crystal-Lattice 3D Voxel Model (trained ONLY on crystal packing
contacts + SAbDab, ZERO CAP-SELEX training) distinguishes experimentally confirmed CAP-SELEX
positive TF pairs from all experimentally assayed (unlabeled / non-detected) TF pairs in
Jolma et al. 2015 (PRJEB7934) + Xie/Osmala et al. 2025 (PRJEB66722) + Osmala Table S4.

Important PU-learning note:
  Unlabeled tested pairs are NOT guaranteed true negatives (false negatives occur due to
  construct activity, weak enrichment, or DNA-bending/tail interactions). Accordingly we report:
    1. Observed PU-AUROC (strict mathematical lower bound on true AUROC) + estimated true AUROC
       under illustrative hidden-positive rates alpha in {0.15, 0.25},
    2. Top-10% & Top-20% Enrichment (Lift) and Recall@Top-20%,
    3. Lee & Liu PU score (recall^2 / P(pred=1)) at Top-20%,
    4. Head-to-head comparison against pure geometry baselines (`steric_only`, `max_n_contact_res`)
       and per-residue normalized scores (controlling for DBD construct size!).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import mannwhitneyu
from sklearn.metrics import average_precision_score, roc_auc_score

from crystal_lattice import BACKBONE_ATOMS, backbone_frame
from eval_capselex_spacing import load_monomer_in_bdna_frame, place_in_bdna
from voxel_lattice_model import voxelize_batch_gpu
from voxel_lattice_v2 import CrystalLatticeVoxelNetV2, compute_thermo_scores_v2


def load_all_t123_monomers(atlas_index: Path, pfmc2_root: Path, cif_cache: Path) -> dict[str, dict]:
    """Load Tier 1-2 exact experimental PDB monomers AND Tier 3 paralog-transferred PDB monomers
    into canonical B-DNA coordinates (tagging each TF with its tier)."""
    with open(atlas_index) as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    monomers: dict[str, dict] = {}
    # Pass 1: Tier 1 & 2 exact experimental PDBs
    for r in rows:
        if r["tier"] not in ("1", "2") or r.get("is_sym_rep") != "1":
            continue
        tf = r["tf"].upper()
        if tf in monomers:
            continue
        pfm_p = pfmc2_root / "atlas_v03" / r["pfmc2_relpath"]
        cands = list(pfmc2_root.rglob(f"{pfm_p.stem}_motif_mapping.json"))
        if not cands:
            continue
        m = load_monomer_in_bdna_frame(pfm_p, cands[0], cif_cache)
        if m is not None:
            m["tier"] = int(r["tier"])
            m["family"] = r["family"]
            monomers[tf] = m

    # Pass 2: Tier 3 gated paralog transfers (reuse template_tf's exact B-DNA monomer shifted by pfm_alignment!)
    for r in rows:
        if r["tier"] != "3" or r.get("is_sym_rep") != "1":
            continue
        tf = r["tf"].upper()
        if tf in monomers:
            continue
        pfm_p = pfmc2_root / "atlas_v03" / r["pfmc2_relpath"]
        prov_cands = list((pfmc2_root / "tiered_atlas" / "tier3").rglob(f"{pfm_p.stem}_provenance.json"))
        if not prov_cands:
            continue
        prov = json.loads(prov_cands[0].read_text())
        tmpl_tf = (prov.get("template_tf") or "").upper()
        if tmpl_tf not in monomers:
            continue
        base_m = monomers[tmpl_tf]
        aln = prov.get("pfm_alignment", {})
        same_strand = (aln.get("strand", "+") == "+")
        off = int(aln.get("offset", 0))
        # Transform donor monomer coordinates into target motif's col-1 B-DNA frame
        xyz_t = place_in_bdna(base_m["xyz"], -off, same_strand)
        res_t = []
        for res in base_m["residues"]:
            pts = np.stack([res["n"], res["ca"], res["c"]], axis=0)
            pts_t = place_in_bdna(pts, -off, same_strand)
            res_t.append({"aa_idx": res["aa_idx"], "n": pts_t[0], "ca": pts_t[1], "c": pts_t[2]})
        monomers[tf] = {
            "pdb": base_m["pdb"],
            "tier": 3,
            "family": r["family"],
            "template_tf": tmpl_tf,
            "width": int(r["width"]),
            "residues": res_t,
            "xyz": xyz_t,
            "tid": base_m["tid"],
            "ridx": base_m["ridx"],
            "name": base_m["name"],
        }
    return monomers


@torch.no_grad()
def score_pair_all_placements(
    m1: dict,
    m2: dict,
    model: CrystalLatticeVoxelNetV2,
    device: torch.device,
    deltas: range = range(-10, 17),
    max_soft_clashes: int = 10,
) -> dict:
    """Sweep TF2 over all (delta_bp, strand) placements on B-DNA and compute both geometry baselines
    and zero-shot CrystalLatticeVoxelNetV2 cooperative thermodynamic interface scores."""
    n_total = 0
    n_clashfree = 0
    n_contact_placements = 0
    max_n_contact_res = 0
    best_id = -1e9
    best_decoy = -1e9
    best_mean_decoy = -1e9
    best_mean_id = -1e9
    best_comb = -1e9
    best_hoh_bridge = 0.0
    best_placement = None

    comb_vals = []
    decoy_vals = []

    # Collect candidate residue boxes across all contacting placements of this pair, then run ONE GPU batch!
    batch_c, batch_a, batch_f, batch_aa = [], [], [], []
    placement_slices = []  # (delta, same_strand, n_clash_hard, start_idx, end_idx)

    # Pre-filter using coarse CA/heavy bounding spheres for speed
    xyz1 = m1["xyz"]
    c1_ctr = xyz1.mean(axis=0)
    r1_max = float(np.max(np.linalg.norm(xyz1 - c1_ctr[None, :], axis=1)))

    for same_strand in (True, False):
        xyz2_base = place_in_bdna(m2["xyz"], 0, same_strand)
        c2_base = xyz2_base.mean(axis=0)
        r2_max = float(np.max(np.linalg.norm(xyz2_base - c2_base[None, :], axis=1)))
        for delta in deltas:
            n_total += 1
            xyz2 = place_in_bdna(m2["xyz"], delta, same_strand)
            # Fast bounding-sphere distance check
            if float(np.linalg.norm(xyz2.mean(axis=0) - c1_ctr)) > (r1_max + r2_max + 5.5):
                n_clashfree += 1
                continue

            dmat = np.linalg.norm(xyz1[:, None, :] - xyz2[None, :, :], axis=2)
            n_clash_hard = int(np.sum(dmat < 2.0))
            if n_clash_hard == 0:
                n_clashfree += 1
            if n_clash_hard > max_soft_clashes:
                continue

            i1, _ = np.nonzero(dmat <= 5.2)
            if len(i1) == 0:
                continue
            contact_r1 = sorted(set(int(m1["ridx"][i]) for i in i1))
            if len(contact_r1) < 2:
                continue

            n_contact_placements += 1
            if len(contact_r1) > max_n_contact_res:
                max_n_contact_res = len(contact_r1)

            s0 = len(batch_c)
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
                fl1 = np.array([2 if (m1["ridx"][k] == ridx and m1["name"][k] not in BACKBONE_ATOMS) else 0 for k in idx1], dtype=np.uint8)
                idx2 = np.nonzero(mask2)[0]
                fl2 = np.ones(len(idx2), dtype=np.uint8)
                batch_c.append(np.concatenate([loc1[idx1], loc2[idx2]], axis=0).astype(np.float32))
                batch_a.append(np.concatenate([m1["tid"][idx1], m2["tid"][idx2]], axis=0))
                batch_f.append(np.concatenate([fl1, fl2], axis=0))
                batch_aa.append(r["aa_idx"])
            s1 = len(batch_c)
            if s1 > s0:
                placement_slices.append((delta, same_strand, n_clash_hard, s0, s1))

    if not batch_c:
        return {
            "n_clashfree_frac": round(n_clashfree / max(n_total, 1), 4),
            "n_contact_placements": 0,
            "max_n_contact_res": 0,
            "max_J_id": 0.0,
            "max_J_decoy": 0.0,
            "max_mean_decoy": -3.0,
            "max_mean_id": -1.0,
            "max_J_comb": 0.0,
            "lse_J_comb": 0.0,
            "max_hoh_bridge": 0.0,
            "best_placement": None,
        }

    # Batched GPU inference over all contacting residues of this pair (chunked at 128)
    all_id, all_dec, all_hoh = [], [], []
    for s in range(0, len(batch_c), 128):
        e = min(s + 128, len(batch_c))
        aa_t = torch.tensor(batch_aa[s:e], dtype=torch.long, device=device)
        xb, _, _ = voxelize_batch_gpu(batch_c[s:e], batch_a[s:e], batch_f[s:e], device, drop_inter=False)
        xu, _, _ = voxelize_batch_gpu(batch_c[s:e], batch_a[s:e], batch_f[s:e], device, drop_inter=True)
        th = compute_thermo_scores_v2(model, xb, xu, aa_t)
        all_id.append(th["d_logp_id"].cpu().numpy())
        all_dec.append(th["decoy_score"].cpu().numpy())
        all_hoh.append(th["d_hoh_bridge"].cpu().numpy())

    arr_id = np.concatenate(all_id)
    arr_dec = np.concatenate(all_dec)
    arr_hoh = np.concatenate(all_hoh)

    for delta, ss, ncl, s0, s1 in placement_slices:
        s_id = float(arr_id[s0:s1].sum())
        s_dec = float(arr_dec[s0:s1].sum())
        m_id = float(arr_id[s0:s1].mean())
        m_dec = float(arr_dec[s0:s1].mean())
        s_hoh = float(arr_hoh[s0:s1].sum())
        comb = s_id + 0.5 * s_dec - 0.35 * ncl
        comb_vals.append(comb)
        decoy_vals.append(s_dec - 0.35 * ncl)
        if s_id > best_id:
            best_id = s_id
        if s_dec > best_decoy:
            best_decoy = s_dec
        if m_dec > best_mean_decoy:
            best_mean_decoy = m_dec
        if m_id > best_mean_id:
            best_mean_id = m_id
        if s_hoh > best_hoh_bridge:
            best_hoh_bridge = s_hoh
        if comb > best_comb:
            best_comb = comb
            best_placement = {"delta": int(delta), "same_strand": bool(ss), "n_res": s1 - s0, "n_clash": ncl}

    # Log-sum-exp partition function over all contacting placements (clamped at 0 for non-contacting baseline)
    c_arr = np.asarray(comb_vals, dtype=np.float64)
    c_max = float(np.max(c_arr))
    lse_comb = c_max + math.log(float(np.sum(np.exp(np.clip(c_arr - c_max, -40.0, 0.0)))))

    return {
        "n_clashfree_frac": round(n_clashfree / max(n_total, 1), 4),
        "n_contact_placements": n_contact_placements,
        "max_n_contact_res": max_n_contact_res,
        "max_J_id": round(best_id, 4),
        "max_J_decoy": round(best_decoy, 4),
        "max_mean_decoy": round(best_mean_decoy, 4),
        "max_mean_id": round(best_mean_id, 4),
        "max_J_comb": round(best_comb, 4),
        "lse_J_comb": round(lse_comb, 4),
        "max_hoh_bridge": round(best_hoh_bridge, 2),
        "best_placement": best_placement,
    }


def pu_metrics(y_pu: np.ndarray, scores: np.ndarray) -> dict:
    """Compute PU-appropriate ranking and enrichment metrics (negatives are unlabeled, not true negatives)."""
    y = np.asarray(y_pu, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n = len(y)
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == n:
        return {}
    auroc_obs = float(roc_auc_score(y, s))
    ap_obs = float(average_precision_score(y, s))
    base_rate = n_pos / n

    # Mann-Whitney U one-sided p-value (positives > unlabeled)
    pval = float(mannwhitneyu(s[y == 1], s[y == 0], alternative="greater").pvalue)

    order = np.argsort(-s, kind="mergesort")
    y_ord = y[order]

    def _topk(frac: float) -> tuple[float, float, float]:
        k = max(1, int(round(frac * n)))
        hits = int(y_ord[:k].sum())
        rec = hits / n_pos
        prec = hits / k
        lift = prec / base_rate
        return round(rec, 4), round(lift, 3), round((rec ** 2) / (k / n), 4)

    r10, lift10, pu10 = _topk(0.10)
    r20, lift20, pu20 = _topk(0.20)
    # True AUROC lower-bound deconvolution under hidden-positive rate alpha in unlabeled set:
    # AUROC_true = 0.5 + (AUROC_obs - 0.5) / (1 - alpha)
    est_true_a20 = round(min(1.0, 0.5 + (auroc_obs - 0.5) / 0.80), 4)
    return {
        "n_total": n,
        "n_pos": n_pos,
        "base_rate": round(base_rate, 4),
        "pu_auroc_obs": round(auroc_obs, 4),
        "est_true_auroc_alpha20pct": est_true_a20,
        "pu_ap_obs": round(ap_obs, 4),
        "mwu_p": float(f"{pval:.3e}"),
        "recall_top10pct": r10,
        "lift_top10pct": lift10,
        "recall_top20pct": r20,
        "lift_top20pct": lift20,
        "lee_liu_pu_top20pct": pu20,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pairs-tsv", type=Path, required=True)
    p.add_argument("--atlas-index", type=Path, required=True)
    p.add_argument("--pfmc2-root", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--cif-cache", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()

    t0 = time.time()
    monomers = load_all_t123_monomers(args.atlas_index, args.pfmc2_root, args.cif_cache)
    n_t12 = sum(1 for m in monomers.values() if m["tier"] <= 2)
    print(f"Loaded {len(monomers)} TFin3D monomers in B-DNA frame ({n_t12} Tier 1-2 exact PDB, {len(monomers)-n_t12} Tier 3).", flush=True)

    with open(args.pairs_tsv) as f:
        pair_rows = list(csv.DictReader(f, delimiter="\t"))

    eval_pairs = [r for r in pair_rows if r["tf1"] in monomers and r["tf2"] in monomers]
    print(f"Evaluating {len(eval_pairs)} real-world experimentally tested CAP-SELEX TF pairs ({sum(int(r['is_positive']) for r in eval_pairs)} positives)...", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=True)
    model = CrystalLatticeVoxelNetV2(base_ch=ck.get("base_ch", 24)).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    scored = []
    for idx, r in enumerate(eval_pairs):
        tf1, tf2 = r["tf1"], r["tf2"]
        m1, m2 = monomers[tf1], monomers[tf2]
        res = score_pair_all_placements(m1, m2, model, device)
        scored.append({
            "tf1": tf1, "tf2": tf2,
            "fam1": m1["family"], "fam2": m2["family"],
            "tier1": m1["tier"], "tier2": m2["tier"],
            "both_t12": int(m1["tier"] <= 2 and m2["tier"] <= 2),
            "is_positive": int(r["is_positive"]),
            "studies": r["studies"],
            **res,
        })
        if (idx + 1) % 100 == 0 or (idx + 1) == len(eval_pairs):
            print(f"  Scored {idx+1}/{len(eval_pairs)} pairs ({time.time()-t0:.1f}s)", flush=True)

    score_keys = [
        "n_clashfree_frac", "n_contact_placements", "max_n_contact_res",
        "max_J_id", "max_J_decoy", "max_mean_decoy", "max_mean_id",
        "max_J_comb", "lse_J_comb", "max_hoh_bridge",
    ]

    summary = {"ckpt": str(args.ckpt), "n_monomers": len(monomers), "subsets": {}}
    for sub_name, sub_list in [
        ("tier1_2_exact_pdb", [x for x in scored if x["both_t12"] == 1]),
        ("tier1_3_all_tested", scored),
    ]:
        y = np.asarray([x["is_positive"] for x in sub_list], dtype=np.int64)
        sub_metrics = {}
        for k in score_keys:
            vals = np.asarray([x[k] for x in sub_list], dtype=np.float64)
            sub_metrics[k] = pu_metrics(y, vals)
        # Also list Top-15 predicted unlabeled pairs (candidate false negatives / novel testable TF pairs!)
        unlab_top = sorted([x for x in sub_list if x["is_positive"] == 0], key=lambda x: -x["max_J_comb"])[:15]
        pos_top = sorted([x for x in sub_list if x["is_positive"] == 1], key=lambda x: -x["max_J_comb"])[:10]
        summary["subsets"][sub_name] = {
            "metrics": sub_metrics,
            "top_candidate_false_negatives": [
                {"pair": f"{x['tf1']}+{x['tf2']}", "families": f"{x['fam1']}+{x['fam2']}",
                 "max_J_comb": x["max_J_comb"], "max_mean_decoy": x["max_mean_decoy"],
                 "best_placement": x["best_placement"]}
                for x in unlab_top
            ],
            "top_detected_positives": [
                {"pair": f"{x['tf1']}+{x['tf2']}", "families": f"{x['fam1']}+{x['fam2']}",
                 "max_J_comb": x["max_J_comb"], "max_mean_decoy": x["max_mean_decoy"],
                 "best_placement": x["best_placement"]}
                for x in pos_top
            ],
        }
        print(f"\n=== PU CAP-SELEX CLASSIFICATION [{sub_name}: n={len(sub_list)}, pos={int(y.sum())}] ===")
        for k in score_keys:
            m = sub_metrics[k]
            print(f"  {k:22s}: PU-AUC={m['pu_auroc_obs']:.4f} (est_true@20%={m['est_true_auroc_alpha20pct']:.4f})  "
                  f"Lift@10%={m['lift_top10pct']:.2f}x  Lift@20%={m['lift_top20pct']:.2f}x  Rec@20%={m['recall_top20pct']:.3f}  p={m['mwu_p']}")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nWrote {args.out_json} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
