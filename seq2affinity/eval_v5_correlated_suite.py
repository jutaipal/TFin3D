#!/usr/bin/env python3
"""Head-to-head thermodynamic & correlated-entropy evaluation suite for v4 vs. v5 on:
  1. Full SKEMPI 2.0 (4,323 single mutations / 309 unseen PDBs; 1,201 AB/AG+TCR; 298 ITC dH / -T*dS):
     - Apples-to-apples 7-feat base & 12-feat (+MD/GIST) Ridge 5-fold PDB-grouped CV
     - 16-feat (+4 exact v5 correlated side-chain entropy / mutual-information features):
         dd_neg_chi_ent_bb, dd_neg_chi_ent_corr, dd_I_sc_bound, dd_dI_sc_inter
     - Pure entropy-only 6-feat model (side-chain correlated entropy/MI + GIST water entropy) for ITC -T*ddS!
     - Zero-shot correlations of every single physical & correlated feature vs ddG, ITC ddH, ITC -T*ddS.
  2. TFin3D 5-PDB ternary TF-TF-DNA screw-shift panel (1GT0, 1PUF, 1K78, 4L0Y, 1FOS):
     - Ranks on d_logp_id, decoy_score, combined, AND backbone-only d_logp_id_bb
     - Exact multi-residue chain-rule correlated joint patch entropy at native delta=0:
         S_indep (bb-only) >= S_joint (chain rule) >= S_cond (full) and I_patch = S_indep - S_joint!
  3. Zero-shot Morgunova 2025 BARHL2 0-40 C Temperature-SELEX (strictly unseen 8PMF):
     - Standard 12 v4 features + v5 correlated side-chain entropy/MI features!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
from pathlib import Path

import gemmi
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold

from crystal_lattice import BACKBONE_ATOMS, backbone_frame, download_cif
from eval_skempi_thermo import extract_skempi_pdb_envs, parse_skempi_single_mutations
from eval_tfin3d_ternary import TERNARY_PANEL, _dna_axis_from_gemmi, _extract_chain, _screw_shift
from eval_v4_tfdna_tempselex import COMP, Barhl2DnaMutator
from voxel_lattice_model import BOX_HALF, voxelize_batch_gpu
from voxel_lattice_v3 import CrystalLatticeVoxelNetV3
from voxel_lattice_v5 import (
    BIT_OTHER_SC,
    compute_correlated_thermo_v5,
    compute_patch_chain_rule_entropy_v5,
)


def load_v3_or_v5(ckpt_path: Path, device: torch.device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = CrystalLatticeVoxelNetV3(base_ch=ck.get("base_ch", 24)).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def _corr(a: np.ndarray, b: np.ndarray) -> dict:
    if len(a) < 5 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return {"n": int(len(a)), "spearman": 0.0, "pearson": 0.0}
    return {
        "n": int(len(a)),
        "spearman": round(float(spearmanr(a, b).statistic), 4),
        "pearson": round(float(pearsonr(a, b).statistic), 4),
    }


def _cv_ridge_grouped(Xs: np.ndarray, ys: np.ndarray, gs: np.ndarray, feat_names: list[str], alpha: float = 20.0) -> dict:
    uniq = np.unique(gs)
    if len(uniq) < 5:
        return {"n": int(len(ys)), "n_pdbs": int(len(uniq)), "spearman": 0.0, "pearson": 0.0}
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros_like(ys)
    coefs = []
    for tr, te in gkf.split(Xs, ys, gs):
        mu = Xs[tr].mean(axis=0)
        sd = np.maximum(Xs[tr].std(axis=0), 1e-6)
        reg = Ridge(alpha=alpha).fit((Xs[tr] - mu) / sd, ys[tr])
        oof[te] = reg.predict((Xs[te] - mu) / sd)
        coefs.append(reg.coef_)
    res = _corr(oof, ys)
    res["n_pdbs"] = int(len(uniq))
    res["mean_std_coefs"] = {n: round(float(v), 4) for n, v in zip(feat_names, np.mean(coefs, axis=0))}
    return res


@torch.no_grad()
def eval_skempi_v5(ckpt_path: Path, envs: list[dict], device: torch.device, batch_size: int = 96) -> dict:
    model, ck = load_v3_or_v5(ckpt_path, device)
    has_gist = bool(ck.get("has_md_gist", False))

    feats_base, feats_gist, feats_corr = [], [], []
    # Track raw statistics of correlated entropy & MI on WT bound vs unbound!
    raw_I_b, raw_I_u, raw_dI = [], [], []

    for s in range(0, len(envs), batch_size):
        sub = envs[s : s + batch_size]
        c_l = [e["coords"] for e in sub]
        a_l = [e["atype"] for e in sub]
        f_l = [e["flags"] for e in sub]
        wt_aa = torch.tensor([e["wt_idx"] for e in sub], dtype=torch.long, device=device)
        mut_aa = torch.tensor([e["mut_idx"] for e in sub], dtype=torch.long, device=device)

        tw = compute_correlated_thermo_v5(model, c_l, a_l, f_l, wt_aa, device)
        tm = compute_correlated_thermo_v5(model, c_l, a_l, f_l, mut_aa, device)

        raw_I_b.append(tw["I_sc_bound"].cpu().numpy())
        raw_I_u.append(tw["I_sc_unbound"].cpu().numpy())
        raw_dI.append(tw["dI_sc_inter"].cpu().numpy())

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
            feats_gist.append(torch.stack([
                tm["gist_dH_disp"] - tw["gist_dH_disp"],
                tm["gist_TdS_disp"] - tw["gist_TdS_disp"],
                tm["gist_dH_bridge"] - tw["gist_dH_bridge"],
                tm["gist_TdS_bridge"] - tw["gist_TdS_bridge"],
                tm["gist_dG_total"] - tw["gist_dG_total"],
            ], dim=-1).cpu().numpy())

        # New v5 exact correlated side-chain entropy & mutual-information mutation deltas:
        dd_neg_chi_ent_bb = -(tm["d_chi_ent_bb"] - tw["d_chi_ent_bb"])
        dd_neg_chi_ent_corr = -(tm["d_chi_ent_corr"] - tw["d_chi_ent_corr"])
        dd_I_sc_bound = tm["I_sc_bound"] - tw["I_sc_bound"]
        dd_dI_sc_inter = tm["dI_sc_inter"] - tw["dI_sc_inter"]
        dd_s_chi_u_bb = tm["s_chi_u_bb"] - tw["s_chi_u_bb"]
        feats_corr.append(torch.stack([
            dd_neg_chi_ent_bb, dd_neg_chi_ent_corr, dd_I_sc_bound, dd_dI_sc_inter, dd_s_chi_u_bb,
        ], dim=-1).cpu().numpy())

    X_base = np.concatenate(feats_base, axis=0)
    X_corr = np.concatenate(feats_corr, axis=0)
    names_base = ["dd_neg_logp_id", "dd_neg_chi_ent", "dd_s_chi_unbound", "dd_hoh_disp", "dd_hoh_bridge", "dd_neg_decoy", "dd_zb"]
    names_gist = ["dd_gist_dH_disp", "dd_gist_TdS_disp", "dd_gist_dH_bridge", "dd_gist_TdS_bridge", "dd_gist_dG"]
    names_corr = ["dd_neg_chi_ent_bb", "dd_neg_chi_ent_corr", "dd_I_sc_bound", "dd_dI_sc_inter", "dd_s_chi_u_bb"]

    y_ddg = np.asarray([e["ddg"] for e in envs], dtype=np.float64)
    y_ddh = np.asarray([e["ddh"] for e in envs], dtype=np.float64)
    y_ntdds = np.asarray([e["neg_t_dds"] for e in envs], dtype=np.float64)
    groups = np.asarray([e["pdb"] for e in envs])
    is_abag = np.asarray(["AB/AG" in e["hold_out_type"] or "TCR" in e["hold_out_type"] for e in envs])
    itc_h = ~np.isnan(y_ddh)
    itc_s = ~np.isnan(y_ntdds)

    out = {
        "tag": ck.get("tag", ckpt_path.stem),
        "arch": ck.get("arch", "v3"),
        "has_md_gist": has_gist,
        "n_mutations": len(envs),
        "n_pdbs": int(len(np.unique(groups))),
        "wt_mi_stats": {
            "mean_I_sc_bound_nats": round(float(np.mean(np.concatenate(raw_I_b))), 4),
            "mean_I_sc_unbound_nats": round(float(np.mean(np.concatenate(raw_I_u))), 4),
            "mean_dI_sc_inter_nats": round(float(np.mean(np.concatenate(raw_dI))), 4),
            "frac_dI_pos": round(float((np.concatenate(raw_dI) > 0).mean()), 4),
        },
        "zeroshot_ddg_base": {n: _corr(X_base[:, i], y_ddg) for i, n in enumerate(names_base)},
        "zeroshot_ddg_corr": {n: _corr(X_corr[:, i], y_ddg) for i, n in enumerate(names_corr)},
        "zeroshot_itc_ddH_corr": {n: _corr(X_corr[itc_h, i], y_ddh[itc_h]) for i, n in enumerate(names_corr)},
        "zeroshot_itc_negTddS_base": {n: _corr(X_base[itc_s, i], y_ntdds[itc_s]) for i, n in enumerate(names_base)},
        "zeroshot_itc_negTddS_corr": {n: _corr(X_corr[itc_s, i], y_ntdds[itc_s]) for i, n in enumerate(names_corr)},
        "cv5_7feat_ddg_all": _cv_ridge_grouped(X_base, y_ddg, groups, names_base),
        "cv5_7feat_ddg_abag_tcr": _cv_ridge_grouped(X_base[is_abag], y_ddg[is_abag], groups[is_abag], names_base),
        "cv5_7feat_itc_ddH": _cv_ridge_grouped(X_base[itc_h], y_ddh[itc_h], groups[itc_h], names_base),
        "cv5_7feat_itc_negTddS": _cv_ridge_grouped(X_base[itc_s], y_ntdds[itc_s], groups[itc_s], names_base),
    }

    if has_gist:
        X_g = np.concatenate(feats_gist, axis=0)
        X_12 = np.concatenate([X_base, X_g], axis=1)
        names_12 = names_base + names_gist
        X_17 = np.concatenate([X_12, X_corr], axis=1)
        names_17 = names_12 + names_corr

        # Focused entropy-only feature set (side-chain correlated entropy + GIST water entropy) for ITC -T*ddS!
        X_ent = np.concatenate([X_corr, X_g[:, [1, 3]]], axis=1)  # corr(5) + gist_TdS_disp + gist_TdS_bridge
        names_ent = names_corr + ["dd_gist_TdS_disp", "dd_gist_TdS_bridge"]

        out["zeroshot_gist_ddg"] = {n: _corr(X_g[:, i], y_ddg) for i, n in enumerate(names_gist)}
        out["zeroshot_gist_itc_ddH"] = {n: _corr(X_g[itc_h, i], y_ddh[itc_h]) for i, n in enumerate(names_gist)}
        out["zeroshot_gist_itc_negTddS"] = {n: _corr(X_g[itc_s, i], y_ntdds[itc_s]) for i, n in enumerate(names_gist)}

        out["cv5_12feat_ddg_all"] = _cv_ridge_grouped(X_12, y_ddg, groups, names_12)
        out["cv5_12feat_ddg_abag_tcr"] = _cv_ridge_grouped(X_12[is_abag], y_ddg[is_abag], groups[is_abag], names_12)
        out["cv5_12feat_itc_ddH"] = _cv_ridge_grouped(X_12[itc_h], y_ddh[itc_h], groups[itc_h], names_12)
        out["cv5_12feat_itc_negTddS"] = _cv_ridge_grouped(X_12[itc_s], y_ntdds[itc_s], groups[itc_s], names_12)

        out["cv5_17feat_with_corr_ddg_all"] = _cv_ridge_grouped(X_17, y_ddg, groups, names_17)
        out["cv5_17feat_with_corr_ddg_abag_tcr"] = _cv_ridge_grouped(X_17[is_abag], y_ddg[is_abag], groups[is_abag], names_17)
        out["cv5_17feat_with_corr_itc_ddH"] = _cv_ridge_grouped(X_17[itc_h], y_ddh[itc_h], groups[itc_h], names_17)
        out["cv5_17feat_with_corr_itc_negTddS"] = _cv_ridge_grouped(X_17[itc_s], y_ntdds[itc_s], groups[itc_s], names_17)

        out["cv5_7feat_entropy_only_itc_negTddS"] = _cv_ridge_grouped(X_ent[itc_s], y_ntdds[itc_s], groups[itc_s], names_ent, alpha=30.0)
    return out


@torch.no_grad()
def eval_ternary_v5(ckpt_path: Path, cache_dir: Path, device: torch.device) -> dict:
    model, ck = load_v3_or_v5(ckpt_path, device)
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
        native_patch_stats = None
        for delta in range(-10, 11):
            xyz2_s = _screw_shift(c2["xyz"], origin, ez, delta)
            dmat = np.linalg.norm(c1["xyz"][:, None, :] - xyz2_s[None, :, :], axis=2)
            i1, i2 = np.nonzero(dmat <= 5.0)
            contact_r1 = sorted(set(int(c1["ridx"][i]) for i in i1))
            contact_r2 = sorted(set(int(c2["ridx"][i]) for i in i2))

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
                fl1 = np.array([
                    (2 if (c1["ridx"][k] == ridx and c1["name"][k] not in BACKBONE_ATOMS) else
                     (BIT_OTHER_SC if (c1["ridx"][k] != ridx and c1["name"][k] not in BACKBONE_ATOMS) else 0))
                    for k in idx1
                ], dtype=np.uint8)
                idx2 = np.nonzero(m2)[0]
                fl2 = np.array([
                    1 | (BIT_OTHER_SC if c2["name"][k] not in BACKBONE_ATOMS else 0)
                    for k in idx2
                ], dtype=np.uint8)
                c_l.append(np.concatenate([loc1[idx1], loc2[idx2]], axis=0).astype(np.float32))
                a_l.append(np.concatenate([c1["tid"][idx1], c2["tid"][idx2]], axis=0))
                f_l.append(np.concatenate([fl1, fl2], axis=0))
                aa_l.append(r["aa_idx"])

            if not c_l:
                rows.append({"delta": delta, "sum_dlogp_id": 0.0, "sum_decoy": 0.0, "sum_combined": 0.0, "sum_dI_inter": 0.0})
                continue

            aa_t = torch.tensor(aa_l, dtype=torch.long, device=device)
            th = compute_correlated_thermo_v5(model, c_l, a_l, f_l, aa_t, device)
            s_id = float(th["d_logp_id"].sum().item())
            s_dec = float(th["decoy_score"].sum().item())
            s_dI = float(th["dI_sc_inter"].sum().item())
            rows.append({
                "delta": delta, "sum_dlogp_id": round(s_id, 3),
                "sum_decoy": round(s_dec, 3), "sum_combined": round(s_id + 0.5 * s_dec, 3),
                "sum_dI_inter": round(s_dI, 3),
            })

            # At native delta == 0, run EXACT multi-residue chain-rule correlated patch entropy across BOTH chains!
            if delta == 0 and (contact_r1 or contact_r2):
                patch_res = []
                for chain_tag, c_self, c_other, xyz_self, xyz_other, rlist in [
                    (0, c1, c2, c1["xyz"], xyz2_s, contact_r1),
                    (1, c2, c1, xyz2_s, c1["xyz"], contact_r2),
                ]:
                    for ridx in rlist:
                        r = c_self["residues"][ridx]
                        try:
                            org_cb, R = backbone_frame(r["n"], r["ca"], r["c"])
                        except ValueError:
                            continue
                        loc_s = (xyz_self - org_cb[None, :]) @ R.T
                        ms = np.all(np.abs(loc_s) <= 8.0, axis=1)
                        loc_o = (xyz_other - org_cb[None, :]) @ R.T
                        mo = np.all(np.abs(loc_o) <= 8.0, axis=1)
                        if not np.any(mo):
                            continue
                        idx_s = np.nonzero(ms)[0]
                        idx_o = np.nonzero(mo)[0]
                        fl_s = np.array([
                            (2 if (c_self["ridx"][k] == ridx and c_self["name"][k] not in BACKBONE_ATOMS) else
                             (BIT_OTHER_SC if (c_self["ridx"][k] != ridx and c_self["name"][k] not in BACKBONE_ATOMS) else 0))
                            for k in idx_s
                        ], dtype=np.uint8)
                        fl_o = np.array([
                            1 | (BIT_OTHER_SC if c_other["name"][k] not in BACKBONE_ATOMS else 0)
                            for k in idx_o
                        ], dtype=np.uint8)
                        uid_s = [(chain_tag, int(c_self["ridx"][k])) for k in idx_s]
                        uid_o = [(1 - chain_tag, int(c_other["ridx"][k])) for k in idx_o]
                        patch_res.append({
                            "coords": np.concatenate([loc_s[idx_s], loc_o[idx_o]], axis=0).astype(np.float32),
                            "atype": np.concatenate([c_self["tid"][idx_s], c_other["tid"][idx_o]], axis=0),
                            "flags": np.concatenate([fl_s, fl_o], axis=0),
                            "res_uid_per_atom": uid_s + uid_o,
                            "self_uid": (chain_tag, int(ridx)),
                            "aa_idx": r["aa_idx"],
                        })
                native_patch_stats = compute_patch_chain_rule_entropy_v5(model, patch_res, device, n_perms=6, seed=42)
                native_patch_stats["n_patch_res"] = len(patch_res)

        r_id = next(i + 1 for i, x in enumerate(sorted(rows, key=lambda r: -r["sum_dlogp_id"])) if x["delta"] == 0)
        r_dec = next(i + 1 for i, x in enumerate(sorted(rows, key=lambda r: -r["sum_decoy"])) if x["delta"] == 0)
        r_comb = next(i + 1 for i, x in enumerate(sorted(rows, key=lambda r: -r["sum_combined"])) if x["delta"] == 0)
        r_dI = next(i + 1 for i, x in enumerate(sorted(rows, key=lambda r: -r["sum_dI_inter"])) if x["delta"] == 0)
        panel_out[f"{item['pdb']}_{item['label']}"] = {
            "rank_dlogp_id": r_id, "rank_decoy": r_dec, "rank_combined": r_comb,
            "rank_dI_inter": r_dI,
            "native_patch_chain_rule": native_patch_stats,
        }
    return {"tag": ck.get("tag", ckpt_path.stem), "panel": panel_out}


@torch.no_grad()
def eval_barhl2_v5(ckpt_path: Path, mutator: Barhl2DnaMutator, vh_records: list[dict], device: torch.device) -> dict:
    model, ck = load_v3_or_v5(ckpt_path, device)
    has_gist = bool(ck.get("has_md_gist", False))

    # Tag bit 32 on neighboring protein side chains in mutator.contact_res!
    for rm in mutator.contact_res:
        loc_p = (mutator.prot_xyz - rm["org_cb"][None, :]) @ rm["R"].T
        mp = np.all(np.abs(loc_p) <= BOX_HALF, axis=1)
        idx_p = np.nonzero(mp)[0]
        rm["fl_p_v5"] = np.array([
            (2 if (mutator.prot_ridx[k] == rm["ri"] and not mutator.prot_is_bb[k]) else
             (BIT_OTHER_SC if (mutator.prot_ridx[k] != rm["ri"] and not mutator.prot_is_bb[k]) else 0))
            for k in idx_p
        ], dtype=np.uint8)

    def _revcomp(s: str) -> str:
        return "".join(COMP[c] for c in reversed(s))

    seen = set()
    uniq_recs = []
    for r in vh_records:
        k = r["kmer"].upper()
        rc = _revcomp(k)
        canon = min(k, rc)
        if canon in seen:
            continue
        seen.add(canon)
        m_k = sum(a == b for a, b in zip(k, mutator.native_8mer))
        m_rc = sum(a == b for a, b in zip(rc, mutator.native_8mer))
        best_k = k if m_k >= m_rc else rc
        uniq_recs.append({**r, "oriented_kmer": best_k, "hamming": 8 - max(m_k, m_rc)})

    n_res = len(mutator.contact_res)
    c_all, a_all, f_all, aa_all = [], [], [], []
    for rec in uniq_recs:
        dna_xyz, dna_tid = mutator.build_dna_coords(rec["oriented_kmer"])
        for rm in mutator.contact_res:
            loc_d = (dna_xyz - rm["org_cb"][None, :]) @ rm["R"].T
            md = np.all(np.abs(loc_d) <= BOX_HALF, axis=1)
            idx_d = np.nonzero(md)[0]
            c_all.append(np.concatenate([rm["loc_p"], loc_d[idx_d].astype(np.float32)], axis=0))
            a_all.append(np.concatenate([rm["tid_p"], dna_tid[idx_d]], axis=0))
            f_all.append(np.concatenate([rm["fl_p_v5"], np.ones(len(idx_d), dtype=np.uint8)], axis=0))
            aa_all.append(rm["aa_idx"])

    keys = ["d_logp_id", "d_chi_entropy", "d_hoh_displace", "d_hoh_bridge", "decoy_score",
            "d_chi_ent_bb", "d_chi_ent_corr", "I_sc_bound", "dI_sc_inter"]
    if has_gist:
        keys += ["gist_dH_disp", "gist_TdS_disp", "gist_dH_bridge", "gist_TdS_bridge", "gist_dH_total", "gist_TdS_total", "gist_dG_total"]
    sums = {k: np.zeros(len(c_all), dtype=np.float32) for k in keys}

    for s in range(0, len(c_all), 256):
        e = min(s + 256, len(c_all))
        aa_t = torch.tensor(aa_all[s:e], dtype=torch.long, device=device)
        th = compute_correlated_thermo_v5(model, c_all[s:e], a_all[s:e], f_all[s:e], aa_t, device)
        for k in keys:
            sums[k][s:e] = th[k].cpu().numpy()

    M = len(uniq_recs)
    X = np.stack([sums[k].reshape(M, n_res).sum(axis=1) for k in keys], axis=1)
    y_aff = np.array([math.log(max(r["count_c4_20C"], 1.0)) for r in uniq_recs], dtype=np.float64)
    y_ddH = np.array([r["ddH_kcal_c4"] for r in uniq_recs], dtype=np.float64)
    y_ddS = np.array([r["ddS_cal_K_c4"] for r in uniq_recs], dtype=np.float64)

    def _cv5(Xs, ys):
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        oof = np.zeros_like(ys)
        for tr, te in kf.split(Xs):
            mu, sd = Xs[tr].mean(0), np.maximum(Xs[tr].std(0), 1e-6)
            reg = Ridge(alpha=5.0).fit((Xs[tr] - mu) / sd, ys[tr])
            oof[te] = reg.predict((Xs[te] - mu) / sd)
        return _corr(oof, ys)

    return {
        "tag": ck.get("tag", ckpt_path.stem),
        "n_uniq_8mers": M,
        "zeroshot_aff_20C": {k: _corr(X[:, i], y_aff) for i, k in enumerate(keys)},
        "zeroshot_ddH": {k: _corr(X[:, i], y_ddH) for i, k in enumerate(keys)},
        "zeroshot_ddS": {k: _corr(X[:, i], y_ddS) for i, k in enumerate(keys)},
        "cv5_aff_20C": _cv5(X, y_aff),
        "cv5_ddH": _cv5(X, y_ddH),
        "cv5_ddS": _cv5(X, y_ddS),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", type=Path, required=True)
    p.add_argument("--skempi-csv", type=Path, required=True)
    p.add_argument("--skempi-cache", type=Path, required=True)
    p.add_argument("--ternary-cache", type=Path, required=True)
    p.add_argument("--cif-8pmf", type=Path, required=True)
    p.add_argument("--morgunova-json", type=Path, required=True)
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
    print(f"Extracted {len(envs)} SKEMPI single mutations across {len({e['pdb'] for e in envs})} PDBs.", flush=True)

    mutator = Barhl2DnaMutator(args.cif_8pmf)
    vh = json.loads(args.morgunova_json.read_text())["vh_records"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = {}
    for ckpt in args.ckpts:
        sk = eval_skempi_v5(ckpt, envs, device)
        te = eval_ternary_v5(ckpt, args.ternary_cache, device)
        ba = eval_barhl2_v5(ckpt, mutator, vh, device)
        summary[ckpt.stem] = {"skempi": sk, "ternary": te, "barhl2": ba}

        print(f"\n================ {ckpt.stem} ================")
        print(f"  WT Side-Chain MI: I_bound={sk['wt_mi_stats']['mean_I_sc_bound_nats']:.4f} "
              f"I_unbound={sk['wt_mi_stats']['mean_I_sc_unbound_nats']:.4f} "
              f"dI_inter={sk['wt_mi_stats']['mean_dI_sc_inter_nats']:+.4f} (frac>0={sk['wt_mi_stats']['frac_dI_pos']:.3f})")
        print(f"  SKEMPI 12-feat CV ddG:  {sk['cv5_12feat_ddg_all']['spearman']:.4f} / {sk['cv5_12feat_ddg_all']['pearson']:.4f}  "
              f"AB/AG: {sk['cv5_12feat_ddg_abag_tcr']['spearman']:.4f}")
        print(f"  SKEMPI 17-feat CV ddG:  {sk['cv5_17feat_with_corr_ddg_all']['spearman']:.4f} / {sk['cv5_17feat_with_corr_ddg_all']['pearson']:.4f}  "
              f"AB/AG: {sk['cv5_17feat_with_corr_ddg_abag_tcr']['spearman']:.4f}")
        print(f"  SKEMPI ITC dH   12->17: {sk['cv5_12feat_itc_ddH']['spearman']:.4f} -> {sk['cv5_17feat_with_corr_itc_ddH']['spearman']:.4f}")
        print(f"  SKEMPI ITC -TdS 12->17->ent7: {sk['cv5_12feat_itc_negTddS']['spearman']:.4f} -> "
              f"{sk['cv5_17feat_with_corr_itc_negTddS']['spearman']:.4f} -> {sk['cv5_7feat_entropy_only_itc_negTddS']['spearman']:.4f}")
        print("  Zero-shot corr vs ITC -TdS:", {k: v["spearman"] for k, v in sk["zeroshot_itc_negTddS_corr"].items()})
        print("  Zero-shot corr vs ddG:     ", {k: v["spearman"] for k, v in sk["zeroshot_ddg_corr"].items()})
        for k, v in te["panel"].items():
            ps = v["native_patch_chain_rule"]
            ps_str = (f"K={ps['n_patch_res']} S_ind={ps['S_indep']:.2f} S_jnt={ps['S_joint']:.2f} "
                      f"S_cnd={ps['S_cond']:.2f} I_patch={ps['I_patch']:+.2f}") if ps else "no-contact"
            print(f"  Ternary {k:18s}: id={v['rank_dlogp_id']:2d}/21 dec={v['rank_decoy']:2d}/21 comb={v['rank_combined']:2d}/21 "
                  f"dI={v['rank_dI_inter']:2d}/21 | {ps_str}")
        print(f"  BARHL2 CV5 aff/ddH/ddS: {ba['cv5_aff_20C']['spearman']:.4f} / {ba['cv5_ddH']['spearman']:.4f} / {ba['cv5_ddS']['spearman']:.4f}")
        print("  BARHL2 zero-shot ddS top:",
              {k: ba["zeroshot_ddS"][k]["spearman"] for k in ["gist_dH_bridge", "d_chi_ent_corr", "dI_sc_inter", "d_chi_ent_bb", "d_chi_entropy"] if k in ba["zeroshot_ddS"]})

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
