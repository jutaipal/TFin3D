#!/usr/bin/env python3
"""Zero-shot and complex-grouped thermodynamic evaluation of CrystalLatticeVoxelNet on SKEMPI 2.0.

Evaluates single-point interface mutations across:
  1. All single-point mutations with parsed Affinity_wt/mut (ddG = RT ln(Kd_mut / Kd_wt))
  2. Loop-rich Antibody-Antigen (AB/AG) and TCR/pMHC subsets
  3. Explicit calorimetric (ITC) subset with experimental dH and dS (ddH and -T*ddS)

Strictly zero-leakage: CrystalLatticeVoxelNet was trained ONLY on crystal packing contacts from
<=30% seq-id PDBs excluding all SKEMPI PDBs. For calibrated linear combination of the 6 scalar
physical terms, we use strict PDB-complex-grouped 5-fold CV (never splitting a PDB across folds).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
from pathlib import Path

import gemmi
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from crystal_lattice import (
    AA20,
    AA_TO_IDX,
    BACKBONE_ATOMS,
    _primary_conformer_atoms,
    atom_type_id,
    backbone_frame,
    download_cif,
)
from voxel_lattice_model import CrystalLatticeVoxelNet, compute_thermo_scores, voxelize_batch_gpu

AA1_TO_AA3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}
R_KCAL = 1.98720425864083e-3  # kcal / (mol * K)


def parse_temperature(t_str: str) -> float:
    s = "".join(ch for ch in (t_str or "") if ch.isdigit() or ch == ".")
    try:
        v = float(s)
        return v if 250.0 <= v <= 360.0 else 298.15
    except ValueError:
        return 298.15


def parse_skempi_single_mutations(skempi_csv: Path, max_pdbs: int | None = None) -> list[dict]:
    out = []
    with open(skempi_csv, encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f, delimiter=";"):
            mut_str = (r.get("Mutation(s)_PDB") or "").strip()
            if not mut_str or "," in mut_str:
                continue  # single-point mutations only for clean local evaluation
            if len(mut_str) < 4:
                continue
            wt1 = mut_str[0].upper()
            chain = mut_str[1]
            mut1 = mut_str[-1].upper()
            resnum_str = mut_str[2:-1]
            if wt1 not in AA1_TO_AA3 or mut1 not in AA1_TO_AA3 or wt1 == mut1:
                continue
            # Parse insertion code if present
            icode = " "
            if resnum_str and resnum_str[-1].isalpha():
                icode = resnum_str[-1]
                resnum_str = resnum_str[:-1]
            try:
                resnum = int(resnum_str)
            except ValueError:
                continue

            try:
                kd_mut = float(r["Affinity_mut_parsed"])
                kd_wt = float(r["Affinity_wt_parsed"])
                if kd_mut <= 0 or kd_wt <= 0:
                    continue
            except (ValueError, KeyError):
                continue

            T = parse_temperature(r.get("Temperature", ""))
            ddg = R_KCAL * T * math.log(kd_mut / kd_wt)  # >0 = destabilizing

            ddh = float("nan")
            neg_t_dds = float("nan")
            try:
                dh_m = float(r.get("dH_mut (kcal mol^(-1))", ""))
                dh_w = float(r.get("dH_wt (kcal mol^(-1))", ""))
                ddh = dh_m - dh_w
            except ValueError:
                pass
            try:
                ds_m = float(r.get("dS_mut (cal mol^(-1) K^(-1))", ""))
                ds_w = float(r.get("dS_wt (cal mol^(-1) K^(-1))", ""))
                neg_t_dds = -T * (ds_m - ds_w) / 1000.0  # kcal/mol, same sign convention as ddG = ddH + (-T ddS)
            except ValueError:
                pass

            parts = r["#Pdb"].split("_")
            pdb = parts[0].upper()
            p1_chains = set(parts[1]) if len(parts) > 1 else set()
            p2_chains = set(parts[2]) if len(parts) > 2 else set()
            out.append({
                "pdb": pdb,
                "p1_chains": p1_chains,
                "p2_chains": p2_chains,
                "chain": chain,
                "resnum": resnum,
                "icode": icode,
                "wt_aa": AA1_TO_AA3[wt1],
                "mut_aa": AA1_TO_AA3[mut1],
                "wt_idx": AA_TO_IDX[AA1_TO_AA3[wt1]],
                "mut_idx": AA_TO_IDX[AA1_TO_AA3[mut1]],
                "ddg": ddg,
                "ddh": ddh,
                "neg_t_dds": neg_t_dds,
                "hold_out_type": (r.get("Hold_out_type") or "").strip(),
                "location": (r.get("iMutation_Location(s)") or "").strip(),
            })

    if max_pdbs is not None:
        # Prioritize PDBs that have ITC dH/dS and AB/AG first, then largest mutation counts
        by_pdb: dict[str, list[dict]] = {}
        for m in out:
            by_pdb.setdefault(m["pdb"], []).append(m)
        ranked = sorted(
            by_pdb.keys(),
            key=lambda p: (
                -int(any(not math.isnan(x["ddh"]) for x in by_pdb[p])),
                -int(any("AB/AG" in x["hold_out_type"] for x in by_pdb[p])),
                -len(by_pdb[p]),
            ),
        )
        keep = set(ranked[:max_pdbs])
        out = [m for m in out if m["pdb"] in keep]
    return out


def extract_skempi_pdb_envs(args: tuple[str, list[dict], Path]) -> list[dict]:
    pdb, muts, cache_dir = args
    cif = download_cif(pdb, cache_dir)
    if cif is None:
        return []
    try:
        st = gemmi.read_structure(str(cif))
        if len(st) == 0:
            return []
        model = st[0]
    except Exception:
        return []

    # Build simple Cartesian coordinate cache per chain (no symmetry mates — ASU biological complex)
    all_atoms = []  # (chain_name, res_seqid_key, resname, aname, tid, xyz)
    res_lookup: dict[tuple[str, int, str], tuple[gemmi.Residue, list[gemmi.Atom]]] = {}
    for ch in model:
        cname = ch.name
        for res in ch:
            if res.name not in AA_TO_IDX:
                continue
            atoms, _ = _primary_conformer_atoms(res)
            rkey = (cname, int(res.seqid.num), str(res.seqid.icode))
            res_lookup[rkey] = (res, atoms)
            for a in atoms:
                tid = atom_type_id(res.name, a.name, a.element.name, is_water=False)
                if tid < 0:
                    continue
                all_atoms.append((cname, rkey, a.name, tid, np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)))

    if not all_atoms:
        return []
    atom_xyz = np.stack([x[4] for x in all_atoms], axis=0)
    atom_chain = [x[0] for x in all_atoms]
    atom_rkey = [x[1] for x in all_atoms]
    atom_name = [x[2] for x in all_atoms]
    atom_tid = np.asarray([x[3] for x in all_atoms], dtype=np.uint8)

    # Deduplicate environments by (chain, resnum, icode) within this PDB
    env_cache: dict[tuple[str, int, str, frozenset[str], frozenset[str]], tuple[np.ndarray, np.ndarray, np.ndarray] | None] = {}
    results = []

    for m in muts:
        rkey = (m["chain"], m["resnum"], m["icode"])
        if rkey not in res_lookup:
            # Try blank icode fallback
            rkey_alt = (m["chain"], m["resnum"], " ")
            if rkey_alt in res_lookup:
                rkey = rkey_alt
            else:
                continue
        res, atoms = res_lookup[rkey]
        if res.name != m["wt_aa"]:
            continue

        # Determine which chains belong to "same partner" vs "other partner"
        if m["chain"] in m["p1_chains"]:
            same_chains = m["p1_chains"]
            other_chains = m["p2_chains"]
        elif m["chain"] in m["p2_chains"]:
            same_chains = m["p2_chains"]
            other_chains = m["p1_chains"]
        else:
            same_chains = {m["chain"]}
            other_chains = set(c.name for c in model) - same_chains

        ekey = (rkey[0], rkey[1], rkey[2], frozenset(same_chains), frozenset(other_chains))
        if ekey not in env_cache:
            amap = {a.name: a for a in atoms}
            if not all(k in amap for k in ("N", "CA", "C")):
                env_cache[ekey] = None
            else:
                n_xyz = np.array([amap["N"].pos.x, amap["N"].pos.y, amap["N"].pos.z], dtype=np.float64)
                ca_xyz = np.array([amap["CA"].pos.x, amap["CA"].pos.y, amap["CA"].pos.z], dtype=np.float64)
                c_xyz = np.array([amap["C"].pos.x, amap["C"].pos.y, amap["C"].pos.z], dtype=np.float64)
                try:
                    origin_cb, R = backbone_frame(n_xyz, ca_xyz, c_xyz)
                except ValueError:
                    env_cache[ekey] = None
                else:
                    dists = np.linalg.norm(atom_xyz - origin_cb[None, :], axis=1)
                    near = np.nonzero(dists <= 14.5)[0]
                    loc_all = (atom_xyz[near] - origin_cb[None, :]) @ R.T
                    in_box = np.all(np.abs(loc_all) <= 8.0, axis=1)
                    sel = near[in_box]
                    loc_sel = loc_all[in_box].astype(np.float32)

                    c_list, t_list, f_list = [], [], []
                    n_inter = 0
                    for idx, loc in zip(sel, loc_sel):
                        ch_i = atom_chain[idx]
                        if ch_i not in same_chains and ch_i not in other_chains:
                            continue
                        is_inter = ch_i in other_chains
                        is_self = atom_rkey[idx] == rkey
                        is_target_sc = is_self and (atom_name[idx] not in BACKBONE_ATOMS)
                        is_other_sc = (not is_self) and (atom_name[idx] not in BACKBONE_ATOMS)
                        fl = (1 if is_inter else 0) | (2 if is_target_sc else 0) | (32 if is_other_sc else 0)
                        if is_inter:
                            n_inter += 1
                        c_list.append(loc)
                        t_list.append(atom_tid[idx])
                        f_list.append(fl)
                    if n_inter >= 2:
                        env_cache[ekey] = (
                            np.asarray(c_list, dtype=np.float32),
                            np.asarray(t_list, dtype=np.uint8),
                            np.asarray(f_list, dtype=np.uint8),
                        )
                    else:
                        env_cache[ekey] = None

        env = env_cache[ekey]
        if env is None:
            continue
        rec = dict(m)
        rec["coords"], rec["atype"], rec["flags"] = env
        results.append(rec)
    return results


@torch.no_grad()
def score_skempi_with_checkpoint(ckpt_path: Path, envs: list[dict], device: torch.device, batch_size: int = 64) -> dict:
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = CrystalLatticeVoxelNet(base_ch=ck.get("base_ch", 24)).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    feats = []
    for s in range(0, len(envs), batch_size):
        sub = envs[s : s + batch_size]
        c_l = [e["coords"] for e in sub]
        a_l = [e["atype"] for e in sub]
        f_l = [e["flags"] for e in sub]
        wt_aa = torch.tensor([e["wt_idx"] for e in sub], dtype=torch.long, device=device)
        mut_aa = torch.tensor([e["mut_idx"] for e in sub], dtype=torch.long, device=device)

        x_b, _, _ = voxelize_batch_gpu(c_l, a_l, f_l, device, drop_inter=False)
        x_u, _, _ = voxelize_batch_gpu(c_l, a_l, f_l, device, drop_inter=True)

        th_wt = compute_thermo_scores(model, x_b, x_u, wt_aa)
        th_mut = compute_thermo_scores(model, x_b, x_u, mut_aa)

        # Mutation shifts (sign chosen so positive generally predicts destabilizing ddG > 0)
        dd_neg_logp_id = -(th_mut["d_logp_id"] - th_wt["d_logp_id"])
        dd_sc_ent = th_mut["d_sc_entropy"] - th_wt["d_sc_entropy"]
        dd_hoh_disp = -(th_mut["d_hoh_displace"] - th_wt["d_hoh_displace"])
        dd_hoh_bridge = -(th_mut["d_hoh_bridge"] - th_wt["d_hoh_bridge"])
        dd_neg_decoy = -(th_mut["decoy_score"] - th_wt["decoy_score"])
        dd_zb = th_mut["zb_bound"] - th_wt["zb_bound"]

        batch_f = torch.stack(
            [dd_neg_logp_id, dd_sc_ent, dd_hoh_disp, dd_hoh_bridge, dd_neg_decoy, dd_zb], dim=-1
        ).cpu().numpy()
        feats.append(batch_f)

    X = np.concatenate(feats, axis=0)
    feat_names = ["dd_neg_logp_id", "dd_sc_ent", "dd_hoh_disp", "dd_hoh_bridge", "dd_neg_decoy", "dd_zb"]
    y_ddg = np.asarray([e["ddg"] for e in envs], dtype=np.float64)
    y_ddh = np.asarray([e["ddh"] for e in envs], dtype=np.float64)
    y_ntdds = np.asarray([e["neg_t_dds"] for e in envs], dtype=np.float64)
    groups = np.asarray([e["pdb"] for e in envs])
    is_abag = np.asarray(["AB/AG" in e["hold_out_type"] or "TCR" in e["hold_out_type"] for e in envs])

    def _corr(a: np.ndarray, b: np.ndarray) -> dict:
        if len(a) < 5 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
            return {"n": int(len(a)), "spearman": 0.0, "pearson": 0.0}
        return {
            "n": int(len(a)),
            "spearman": round(float(spearmanr(a, b).statistic), 4),
            "pearson": round(float(pearsonr(a, b).statistic), 4),
        }

    def _cv_ridge(X_sub: np.ndarray, y_sub: np.ndarray, g_sub: np.ndarray) -> dict:
        uniq = np.unique(g_sub)
        if len(uniq) < 5:
            return {"n": int(len(y_sub)), "n_pdbs": int(len(uniq)), "spearman": 0.0, "pearson": 0.0}
        gkf = GroupKFold(n_splits=5)
        oof = np.zeros_like(y_sub)
        for tr, te in gkf.split(X_sub, y_sub, g_sub):
            mu = X_sub[tr].mean(axis=0)
            sd = np.maximum(X_sub[tr].std(axis=0), 1e-6)
            reg = Ridge(alpha=10.0)
            reg.fit((X_sub[tr] - mu) / sd, y_sub[tr])
            oof[te] = reg.predict((X_sub[te] - mu) / sd)
        res = _corr(oof, y_sub)
        res["n_pdbs"] = int(len(uniq))
        return res

    out = {
        "mode": ck["mode"],
        "n_mutations": len(envs),
        "n_pdbs": int(len(np.unique(groups))),
        "zeroshot_ddg_all": {name: _corr(X[:, i], y_ddg) for i, name in enumerate(feat_names)},
        "zeroshot_ddg_abag_tcr": {name: _corr(X[is_abag, i], y_ddg[is_abag]) for i, name in enumerate(feat_names)},
        "cv5_pdb_grouped_ddg_all": _cv_ridge(X, y_ddg, groups),
        "cv5_pdb_grouped_ddg_abag_tcr": _cv_ridge(X[is_abag], y_ddg[is_abag], groups[is_abag]),
    }

    itc_h = ~np.isnan(y_ddh)
    itc_s = ~np.isnan(y_ntdds)
    out["zeroshot_itc_ddH"] = {name: _corr(X[itc_h, i], y_ddh[itc_h]) for i, name in enumerate(feat_names)}
    out["zeroshot_itc_negTddS"] = {name: _corr(X[itc_s, i], y_ntdds[itc_s]) for i, name in enumerate(feat_names)}
    out["cv5_pdb_grouped_itc_ddH"] = _cv_ridge(X[itc_h], y_ddh[itc_h], groups[itc_h])
    out["cv5_pdb_grouped_itc_negTddS"] = _cv_ridge(X[itc_s], y_ntdds[itc_s], groups[itc_s])
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--skempi-csv", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--ckpt-dir", type=Path, required=True)
    p.add_argument("--modes", nargs="+", default=["sc_dry", "sc_water", "id_only", "joint_thermo"])
    p.add_argument("--max-pdbs", type=int, default=160)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()

    muts = parse_skempi_single_mutations(args.skempi_csv, max_pdbs=args.max_pdbs)
    by_pdb: dict[str, list[dict]] = {}
    for m in muts:
        by_pdb.setdefault(m["pdb"], []).append(m)
    print(f"Extracting SKEMPI interface environments across {len(by_pdb)} PDBs ({len(muts)} single mutations)...", flush=True)

    envs: list[dict] = []
    work = [(pdb, mlist, args.cache_dir) for pdb, mlist in by_pdb.items()]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(extract_skempi_pdb_envs, work):
            envs.extend(res)
    print(f"Extracted {len(envs)} clean interface mutations across {len({e['pdb'] for e in envs})} PDBs.", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_res = {}
    for mode in args.modes:
        ckpt = args.ckpt_dir / f"model_{mode}.pt"
        if not ckpt.exists():
            continue
        res = score_skempi_with_checkpoint(ckpt, envs, device)
        all_res[mode] = res
        print(f"\n=== SKEMPI 2.0 [{mode}] ===\n" + json.dumps(res, indent=2), flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(all_res, indent=2) + "\n")


if __name__ == "__main__":
    main()
