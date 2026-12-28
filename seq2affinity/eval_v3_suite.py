#!/usr/bin/env python3
"""Head-to-head evaluation suite for v2 vs. v3 (Fix A PU water vs. Fix A+B PU water + MD/GIST) on:
  1. Full SKEMPI 2.0 (4,323 single mutations / 309 unseen PDBs; AB/AG+TCR; 298 ITC dH / -T*dS),
     including BOTH the 7 standard physical features (apples-to-apples with v2!) AND the expanded
     11-feature set with zero-shot MD/GIST water enthalpy (dH_disp, dH_bridge) & entropy (-T*dS_disp)!
  2. TFin3D 5-PDB ternary TF-TF-DNA screw-shift panel (1GT0, 1PUF, 1K78, 4L0Y, 1FOS).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path

import gemmi
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from crystal_lattice import BACKBONE_ATOMS, backbone_frame, download_cif
from eval_skempi_thermo import extract_skempi_pdb_envs, parse_skempi_single_mutations
from eval_tfin3d_ternary import TERNARY_PANEL, _dna_axis_from_gemmi, _extract_chain, _screw_shift
from voxel_lattice_model import voxelize_batch_gpu
from voxel_lattice_v2 import CrystalLatticeVoxelNetV2, compute_thermo_scores_v2
from voxel_lattice_v3 import CrystalLatticeVoxelNetV3, compute_thermo_scores_v3


def load_v2_or_v3(ckpt_path: Path, device: torch.device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    is_v3 = ck.get("arch") == "v3" or ("res_film.weight" in ck["state_dict"])
    if is_v3:
        model = CrystalLatticeVoxelNetV3(base_ch=ck.get("base_ch", 24)).to(device)
    else:
        model = CrystalLatticeVoxelNetV2(base_ch=ck.get("base_ch", 24)).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, is_v3, ck


@torch.no_grad()
def eval_skempi_any(ckpt_path: Path, envs: list[dict], device: torch.device, batch_size: int = 96) -> dict:
    model, is_v3, ck = load_v2_or_v3(ckpt_path, device)
    has_gist = bool(is_v3 and ck.get("has_md_gist", False))

    feats_base = []
    feats_gist = []
    for s in range(0, len(envs), batch_size):
        sub = envs[s : s + batch_size]
        c_l = [e["coords"] for e in sub]
        a_l = [e["atype"] for e in sub]
        f_l = [e["flags"] for e in sub]
        wt_aa = torch.tensor([e["wt_idx"] for e in sub], dtype=torch.long, device=device)
        mut_aa = torch.tensor([e["mut_idx"] for e in sub], dtype=torch.long, device=device)

        xb, _, _ = voxelize_batch_gpu(c_l, a_l, f_l, device, drop_inter=False)
        xu, _, _ = voxelize_batch_gpu(c_l, a_l, f_l, device, drop_inter=True)
        fn = compute_thermo_scores_v3 if is_v3 else compute_thermo_scores_v2
        tw = fn(model, xb, xu, wt_aa)
        tm = fn(model, xb, xu, mut_aa)

        dd_neg_logp_id = -(tm["d_logp_id"] - tw["d_logp_id"])
        dd_neg_chi_ent = -(tm["d_chi_entropy"] - tw["d_chi_entropy"])
        dd_s_chi_unbound = tm["s_chi_unbound"] - tw["s_chi_unbound"]
        dd_hoh_disp = -(tm["d_hoh_displace"] - tw["d_hoh_displace"])
        dd_hoh_bridge = -(tm["d_hoh_bridge"] - tw["d_hoh_bridge"])
        dd_neg_decoy = -(tm["decoy_score"] - tw["decoy_score"])
        dd_zb = tm["zb_bound"] - tw["zb_bound"]
        feats_base.append(torch.stack([
            dd_neg_logp_id, dd_neg_chi_ent, dd_s_chi_unbound,
            dd_hoh_disp, dd_hoh_bridge, dd_neg_decoy, dd_zb,
        ], dim=-1).cpu().numpy())

        if has_gist:
            # Mutation delta in GIST water free energies (mut - wt; >0 = destabilizing!)
            dd_gist_dH_disp = tm["gist_dH_disp"] - tw["gist_dH_disp"]
            dd_gist_TdS_disp = tm["gist_TdS_disp"] - tw["gist_TdS_disp"]
            dd_gist_dH_bridge = tm["gist_dH_bridge"] - tw["gist_dH_bridge"]
            dd_gist_TdS_bridge = tm["gist_TdS_bridge"] - tw["gist_TdS_bridge"]
            dd_gist_dG = tm["gist_dG_total"] - tw["gist_dG_total"]
            feats_gist.append(torch.stack([
                dd_gist_dH_disp, dd_gist_TdS_disp, dd_gist_dH_bridge, dd_gist_TdS_bridge, dd_gist_dG
            ], dim=-1).cpu().numpy())

    X_base = np.concatenate(feats_base, axis=0)
    names_base = ["dd_neg_logp_id", "dd_neg_chi_ent", "dd_s_chi_unbound", "dd_hoh_disp", "dd_hoh_bridge", "dd_neg_decoy", "dd_zb"]
    names_gist = ["dd_gist_dH_disp", "dd_gist_TdS_disp", "dd_gist_dH_bridge", "dd_gist_TdS_bridge", "dd_gist_dG"]

    y_ddg = np.asarray([e["ddg"] for e in envs], dtype=np.float64)
    y_ddh = np.asarray([e["ddh"] for e in envs], dtype=np.float64)
    y_ntdds = np.asarray([e["neg_t_dds"] for e in envs], dtype=np.float64)
    groups = np.asarray([e["pdb"] for e in envs])
    is_abag = np.asarray(["AB/AG" in e["hold_out_type"] or "TCR" in e["hold_out_type"] for e in envs])

    def _corr(a, b):
        if len(a) < 5 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
            return {"n": int(len(a)), "spearman": 0.0, "pearson": 0.0}
        return {
            "n": int(len(a)),
            "spearman": round(float(spearmanr(a, b).statistic), 4),
            "pearson": round(float(pearsonr(a, b).statistic), 4),
        }

    def _cv_ridge(Xs, ys, gs, feat_names):
        uniq = np.unique(gs)
        if len(uniq) < 5:
            return {"n": int(len(ys)), "n_pdbs": int(len(uniq)), "spearman": 0.0, "pearson": 0.0}
        gkf = GroupKFold(n_splits=5)
        oof = np.zeros_like(ys)
        coefs = []
        for tr, te in gkf.split(Xs, ys, gs):
            mu = Xs[tr].mean(axis=0)
            sd = np.maximum(Xs[tr].std(axis=0), 1e-6)
            reg = Ridge(alpha=20.0).fit((Xs[tr] - mu) / sd, ys[tr])
            oof[te] = reg.predict((Xs[te] - mu) / sd)
            coefs.append(reg.coef_)
        res = _corr(oof, ys)
        res["n_pdbs"] = int(len(uniq))
        res["mean_std_coefs"] = {n: round(float(v), 4) for n, v in zip(feat_names, np.mean(coefs, axis=0))}
        return res

    itc_h = ~np.isnan(y_ddh)
    itc_s = ~np.isnan(y_ntdds)

    out = {
        "tag": ck.get("tag", ckpt_path.stem),
        "arch": "v3" if is_v3 else "v2",
        "has_md_gist": has_gist,
        "n_mutations": len(envs),
        "n_pdbs": int(len(np.unique(groups))),
        "zeroshot_ddg_all": {n: _corr(X_base[:, i], y_ddg) for i, n in enumerate(names_base)},
        "cv5_7feat_ddg_all": _cv_ridge(X_base, y_ddg, groups, names_base),
        "cv5_7feat_ddg_abag_tcr": _cv_ridge(X_base[is_abag], y_ddg[is_abag], groups[is_abag], names_base),
        "zeroshot_itc_ddH": {n: _corr(X_base[itc_h, i], y_ddh[itc_h]) for i, n in enumerate(names_base)},
        "zeroshot_itc_negTddS": {n: _corr(X_base[itc_s, i], y_ntdds[itc_s]) for i, n in enumerate(names_base)},
        "cv5_7feat_itc_ddH": _cv_ridge(X_base[itc_h], y_ddh[itc_h], groups[itc_h], names_base),
        "cv5_7feat_itc_negTddS": _cv_ridge(X_base[itc_s], y_ntdds[itc_s], groups[itc_s], names_base),
    }
    if has_gist:
        X_g = np.concatenate(feats_gist, axis=0)
        X_all = np.concatenate([X_base, X_g], axis=1)
        names_all = names_base + names_gist
        out["zeroshot_gist_ddg_all"] = {n: _corr(X_g[:, i], y_ddg) for i, n in enumerate(names_gist)}
        out["zeroshot_gist_itc_ddH"] = {n: _corr(X_g[itc_h, i], y_ddh[itc_h]) for i, n in enumerate(names_gist)}
        out["zeroshot_gist_itc_negTddS"] = {n: _corr(X_g[itc_s, i], y_ntdds[itc_s]) for i, n in enumerate(names_gist)}
        out["cv5_12feat_with_gist_ddg_all"] = _cv_ridge(X_all, y_ddg, groups, names_all)
        out["cv5_12feat_with_gist_ddg_abag_tcr"] = _cv_ridge(X_all[is_abag], y_ddg[is_abag], groups[is_abag], names_all)
        out["cv5_12feat_with_gist_itc_ddH"] = _cv_ridge(X_all[itc_h], y_ddh[itc_h], groups[itc_h], names_all)
        out["cv5_12feat_with_gist_itc_negTddS"] = _cv_ridge(X_all[itc_s], y_ntdds[itc_s], groups[itc_s], names_all)
    return out


@torch.no_grad()
def eval_ternary_any(ckpt_path: Path, cache_dir: Path, device: torch.device) -> dict:
    model, is_v3, ck = load_v2_or_v3(ckpt_path, device)
    fn = compute_thermo_scores_v3 if is_v3 else compute_thermo_scores_v2

    panel_out = {}
    for item in TERNARY_PANEL:
        cif = download_cif(item["pdb"], cache_dir)
        assert cif is not None
        st = gemmi.read_structure(str(cif))
        model0 = st[0]
        origin, ez = _dna_axis_from_gemmi(model0, item["dna"][0], item["dna"][1])
        c1 = _extract_chain(model0, item["p1"])
        c2 = _extract_chain(model0, item["p2"])

        rows = []
        for delta in range(-10, 11):
            xyz2_s = _screw_shift(c2["xyz"], origin, ez, delta)
            dmat = np.linalg.norm(c1["xyz"][:, None, :] - xyz2_s[None, :, :], axis=2)
            i1, _ = np.nonzero(dmat <= 5.0)
            contact_r1 = sorted(set(int(c1["ridx"][i]) for i in i1))

            c_l, a_l, f_l, aa_l = [], [], [], []
            for ridx in contact_r1:
                r = c1["residues"][ridx]
                try:
                    org_cb, R = backbone_frame(r["n"], r["ca"], r["c"])
                except ValueError:
                    continue
                loc1 = (c1["xyz"] - org_cb[None, :]) @ R.T
                m1 = np.all(np.abs(loc1) <= 8.0, axis=1)
                loc2 = (xyz2_s - org_cb[None, :]) @ R.T
                m2 = np.all(np.abs(loc2) <= 8.0, axis=1)
                if not np.any(m2):
                    continue
                idx1 = np.nonzero(m1)[0]
                fl1 = np.array([2 if (c1["ridx"][k] == ridx and c1["name"][k] not in BACKBONE_ATOMS) else 0 for k in idx1], dtype=np.uint8)
                idx2 = np.nonzero(m2)[0]
                fl2 = np.ones(len(idx2), dtype=np.uint8)
                c_l.append(np.concatenate([loc1[idx1], loc2[idx2]], axis=0).astype(np.float32))
                a_l.append(np.concatenate([c1["tid"][idx1], c2["tid"][idx2]], axis=0))
                f_l.append(np.concatenate([fl1, fl2], axis=0))
                aa_l.append(r["aa_idx"])

            if not c_l:
                rows.append({"delta": delta, "sum_dlogp_id": 0.0, "sum_decoy": 0.0, "sum_combined": 0.0})
                continue
            aa_t = torch.tensor(aa_l, dtype=torch.long, device=device)
            xb, _, _ = voxelize_batch_gpu(c_l, a_l, f_l, device, drop_inter=False)
            xu, _, _ = voxelize_batch_gpu(c_l, a_l, f_l, device, drop_inter=True)
            th = fn(model, xb, xu, aa_t)
            s_id = float(th["d_logp_id"].sum().item())
            s_dec = float(th["decoy_score"].sum().item())
            rows.append({
                "delta": delta, "sum_dlogp_id": round(s_id, 3),
                "sum_decoy": round(s_dec, 3), "sum_combined": round(s_id + 0.5 * s_dec, 3),
            })

        r_id = next(i + 1 for i, x in enumerate(sorted(rows, key=lambda r: -r["sum_dlogp_id"])) if x["delta"] == 0)
        r_dec = next(i + 1 for i, x in enumerate(sorted(rows, key=lambda r: -r["sum_decoy"])) if x["delta"] == 0)
        r_comb = next(i + 1 for i, x in enumerate(sorted(rows, key=lambda r: -r["sum_combined"])) if x["delta"] == 0)
        panel_out[f"{item['pdb']}_{item['label']}"] = {
            "rank_dlogp_id": r_id, "rank_decoy": r_dec, "rank_combined": r_comb,
        }
    return {"tag": ck.get("tag", ckpt_path.stem), "panel": panel_out}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", type=Path, required=True)
    p.add_argument("--skempi-csv", type=Path, required=True)
    p.add_argument("--skempi-cache", type=Path, required=True)
    p.add_argument("--ternary-cache", type=Path, required=True)
    p.add_argument("--max-skempi-pdbs", type=int, default=350)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()

    muts = parse_skempi_single_mutations(args.skempi_csv, max_pdbs=args.max_skempi_pdbs)
    by_pdb: dict[str, list[dict]] = {}
    for m in muts:
        by_pdb.setdefault(m["pdb"], []).append(m)
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        list(ex.map(lambda pdb: download_cif(pdb, args.skempi_cache), by_pdb.keys()))
    envs = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(extract_skempi_pdb_envs, [(p, ml, args.skempi_cache) for p, ml in by_pdb.items()]):
            envs.extend(res)
    print(f"Extracted {len(envs)} clean SKEMPI single mutations across {len({e['pdb'] for e in envs})} PDBs.", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = {}
    for ckpt in args.ckpts:
        sk = eval_skempi_any(ckpt, envs, device)
        te = eval_ternary_any(ckpt, args.ternary_cache, device)
        summary[ckpt.stem] = {"skempi": sk, "ternary": te}
        print(f"\n=== {ckpt.stem} ({sk['arch']}, has_md_gist={sk['has_md_gist']}) ===")
        print("  SKEMPI 7-feat CV ddG all:    ", sk["cv5_7feat_ddg_all"]["spearman"], "/", sk["cv5_7feat_ddg_all"]["pearson"])
        print("  SKEMPI 7-feat CV AB/AG+TCR:  ", sk["cv5_7feat_ddg_abag_tcr"]["spearman"], "/", sk["cv5_7feat_ddg_abag_tcr"]["pearson"])
        print("  SKEMPI 7-feat CV ITC dH / -TdS:", sk["cv5_7feat_itc_ddH"]["spearman"], "/", sk["cv5_7feat_itc_negTddS"]["spearman"])
        if sk["has_md_gist"]:
            print("  SKEMPI 12-feat (+GIST) CV ddG:", sk["cv5_12feat_with_gist_ddg_all"]["spearman"], "/", sk["cv5_12feat_with_gist_ddg_all"]["pearson"])
            print("  SKEMPI 12-feat (+GIST) AB/AG: ", sk["cv5_12feat_with_gist_ddg_abag_tcr"]["spearman"], "/", sk["cv5_12feat_with_gist_ddg_abag_tcr"]["pearson"])
            print("  SKEMPI 12-feat (+GIST) ITC dH/-TdS:", sk["cv5_12feat_with_gist_itc_ddH"]["spearman"], "/", sk["cv5_12feat_with_gist_itc_negTddS"]["spearman"])
            print("  Zero-shot GIST ddG:", sk["zeroshot_gist_ddg_all"])
            print("  Zero-shot GIST ITC dH:", sk["zeroshot_gist_itc_ddH"])
            print("  Zero-shot GIST ITC -TdS:", sk["zeroshot_gist_itc_negTddS"])
        for k, v in te["panel"].items():
            print(f"  Ternary {k:18s}: id={v['rank_dlogp_id']:2d}/21 decoy={v['rank_decoy']:2d}/21 comb={v['rank_combined']:2d}/21")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
