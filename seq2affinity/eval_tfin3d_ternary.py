#!/usr/bin/env python3
"""Zero-shot evaluation of CrystalLatticeVoxelNet on TFin3D's 5 real ternary TF-TF-DNA crystal complexes
slid along ideal B-DNA helical screw motion (delta_bp in [-10, +10]).

For each complex (1GT0 OCT1+SOX2, 1PUF HOXA9+PBX1, 1K78 PAX5+ETS1, 4L0Y RUNX1+ETS1, 1FOS FOS+JUN):
  - Fits the B-DNA helical axis from paired C1' midpoints.
  - Rigidly screw-shifts TF2 along the B-DNA helix by delta_bp in [-10, +10].
  - At every spacing delta_bp, finds all protein-protein contacting residues (<= 5.0 A) on both TFs
    and scores the interface zero-shot with our crystal-lattice 3D voxel model:
      * sum(d_logp_id):   total interface chemical complementarity gain
      * sum(decoy_score): total Head C native-vs-decoy interface compatibility
      * sum(d_hoh_bridge), sum(d_hoh_displace), sum(d_sc_entropy)
  - Checks whether the native spacing (delta_bp == 0) is ranked #1 (or top-k) among all 21 spacings!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import gemmi
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pfmc2"))
from dna_motif_vector import B_RISE, B_TWIST, unit  # noqa: E402

from crystal_lattice import (  # noqa: E402
    AA_TO_IDX,
    BACKBONE_ATOMS,
    _primary_conformer_atoms,
    atom_type_id,
    backbone_frame,
    download_cif,
)
from voxel_lattice_model import CrystalLatticeVoxelNet, compute_thermo_scores, voxelize_batch_gpu  # noqa: E402

TERNARY_PANEL = [
    dict(pdb="1GT0", dna=("A", "B"), p1="C", p2="D", label="OCT1+SOX2"),
    dict(pdb="1PUF", dna=("D", "E"), p1="A", p2="B", label="HOXA9+PBX1"),
    dict(pdb="1K78", dna=("C", "D"), p1="A", p2="B", label="PAX5+ETS1"),
    dict(pdb="4L0Y", dna=("C", "D"), p1="A", p2="B", label="RUNX1+ETS1"),
    dict(pdb="1FOS", dna=("A", "B"), p1="E", p2="F", label="FOS+JUN"),
]
DNA_RES = {"DA", "DC", "DG", "DT"}


def _dna_axis_from_gemmi(model: gemmi.Model, ch_a: str, ch_b: str) -> tuple[np.ndarray, np.ndarray]:
    def _c1_list(cname: str):
        pts = []
        for res in model[cname]:
            if res.name.strip().upper() in DNA_RES:
                a = res.find_atom("C1'", "\x00")
                if a is not None:
                    pts.append(np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64))
        return np.asarray(pts, dtype=np.float64)

    sa = _c1_list(ch_a)
    sb = _c1_list(ch_b)[::-1]
    best = None
    for off in range(-len(sa) + 2, len(sb) - 1):
        ia = max(0, -off)
        ib = ia + off
        n = min(len(sa) - ia, len(sb) - ib)
        if n < 6:
            continue
        c1, c2 = sa[ia : ia + n], sb[ib : ib + n]
        d = np.linalg.norm(c1 - c2, axis=1)
        if np.all((d > 6.0) & (d < 15.0)):
            if best is None or n > best[0]:
                best = (n, 0.5 * (c1 + c2))
    assert best is not None, f"Failed DNA axis fit for {ch_a}/{ch_b}"
    bp = best[1]
    ctr = bp.mean(axis=0)
    _, _, vh = np.linalg.svd(bp - ctr, full_matrices=False)
    ez = unit(vh[0])
    if float((bp[-1] - bp[0]) @ ez) < 0:
        ez = -ez
    return bp[0], ez


def _screw_shift(pts: np.ndarray, origin: np.ndarray, ez: np.ndarray, delta_bp: int) -> np.ndarray:
    if delta_bp == 0:
        return pts.copy()
    theta = math.radians(delta_bp * B_TWIST)
    c, s = math.cos(theta), math.sin(theta)
    k = unit(ez)
    rel = pts - origin[None, :]
    rot = rel * c + np.cross(k[None, :], rel) * s + np.outer(rel @ k, k) * (1.0 - c)
    return origin[None, :] + rot + (delta_bp * B_RISE) * k[None, :]


def _extract_chain(model: gemmi.Model, cname: str):
    residues = []
    atoms_xyz, atoms_tid, atoms_ridx, atoms_name = [], [], [], []
    for res in model[cname]:
        if res.name not in AA_TO_IDX:
            continue
        atoms, _ = _primary_conformer_atoms(res)
        amap = {a.name: a for a in atoms}
        if not all(k in amap for k in ("N", "CA", "C")):
            continue
        ridx = len(residues)
        residues.append({
            "aa_idx": AA_TO_IDX[res.name],
            "n": np.array([amap["N"].pos.x, amap["N"].pos.y, amap["N"].pos.z], dtype=np.float64),
            "ca": np.array([amap["CA"].pos.x, amap["CA"].pos.y, amap["CA"].pos.z], dtype=np.float64),
            "c": np.array([amap["C"].pos.x, amap["C"].pos.y, amap["C"].pos.z], dtype=np.float64),
        })
        for a in atoms:
            tid = atom_type_id(res.name, a.name, a.element.name, is_water=False)
            if tid < 0:
                continue
            atoms_xyz.append([a.pos.x, a.pos.y, a.pos.z])
            atoms_tid.append(tid)
            atoms_ridx.append(ridx)
            atoms_name.append(a.name)
    return {
        "residues": residues,
        "xyz": np.asarray(atoms_xyz, dtype=np.float64),
        "tid": np.asarray(atoms_tid, dtype=np.uint8),
        "ridx": np.asarray(atoms_ridx, dtype=np.int32),
        "name": atoms_name,
    }


@torch.no_grad()
def evaluate_panel(ckpt_path: Path, cache_dir: Path, device: torch.device) -> dict:
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = CrystalLatticeVoxelNet(base_ch=ck.get("base_ch", 24)).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    results = {}
    for item in TERNARY_PANEL:
        cif = download_cif(item["pdb"], cache_dir)
        assert cif is not None
        st = gemmi.read_structure(str(cif))
        model0 = st[0]
        origin, ez = _dna_axis_from_gemmi(model0, item["dna"][0], item["dna"][1])
        c1 = _extract_chain(model0, item["p1"])
        c2 = _extract_chain(model0, item["p2"])

        per_delta = []
        for delta in range(-10, 11):
            xyz2_s = _screw_shift(c2["xyz"], origin, ez, delta)
            # Compute pairwise distances between c1 and shifted c2
            dmat = np.linalg.norm(c1["xyz"][:, None, :] - xyz2_s[None, :, :], axis=2)
            min_d = float(dmat.min())
            n_clash_bb = 0
            # Count hard clashes (< 2.2 A)
            n_clash = int(np.sum(dmat < 2.2))

            # Identify contacting residues on chain 1 (within 5.0 A of shifted chain 2)
            i1, _ = np.nonzero(dmat <= 5.0)
            contact_r1 = sorted(set(int(c1["ridx"][i]) for i in i1))

            # Build local environments for contacting residues on chain 1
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
                fl1 = np.array(
                    [2 if (c1["ridx"][k] == ridx and c1["name"][k] not in BACKBONE_ATOMS) else 0 for k in idx1],
                    dtype=np.uint8,
                )
                idx2 = np.nonzero(m2)[0]
                fl2 = np.ones(len(idx2), dtype=np.uint8)
                c_l.append(np.concatenate([loc1[idx1], loc2[idx2]], axis=0).astype(np.float32))
                a_l.append(np.concatenate([c1["tid"][idx1], c2["tid"][idx2]], axis=0))
                f_l.append(np.concatenate([fl1, fl2], axis=0))
                aa_l.append(r["aa_idx"])

            if not c_l:
                per_delta.append({
                    "delta": delta, "min_d": round(min_d, 2), "n_clash": n_clash, "n_contact_res": 0,
                    "sum_dlogp_id": 0.0, "sum_decoy": 0.0, "mean_decoy": 0.0, "sum_hoh_bridge": 0.0,
                })
                continue

            aa_t = torch.tensor(aa_l, dtype=torch.long, device=device)
            xb, _, _ = voxelize_batch_gpu(c_l, a_l, f_l, device, drop_inter=False)
            xu, _, _ = voxelize_batch_gpu(c_l, a_l, f_l, device, drop_inter=True)
            th = compute_thermo_scores(model, xb, xu, aa_t)
            per_delta.append({
                "delta": delta,
                "min_d": round(min_d, 2),
                "n_clash": n_clash,
                "n_contact_res": len(c_l),
                "sum_dlogp_id": round(float(th["d_logp_id"].sum().item()), 3),
                "sum_decoy": round(float(th["decoy_score"].sum().item()), 3),
                "mean_decoy": round(float(th["decoy_score"].mean().item()), 3),
                "sum_hoh_bridge": round(float(th["d_hoh_bridge"].sum().item()), 3),
            })

        # Rank delta=0 by sum_dlogp_id and sum_decoy across all 21 spacings
        by_id = sorted(per_delta, key=lambda x: -x["sum_dlogp_id"])
        by_dec = sorted(per_delta, key=lambda x: -x["sum_decoy"])
        rank_id = next(i + 1 for i, x in enumerate(by_id) if x["delta"] == 0)
        rank_dec = next(i + 1 for i, x in enumerate(by_dec) if x["delta"] == 0)
        results[f"{item['pdb']}_{item['label']}"] = {
            "native_rank_by_sum_dlogp_id": rank_id,
            "native_rank_by_sum_decoy": rank_dec,
            "native_row": next(x for x in per_delta if x["delta"] == 0),
            "top3_by_sum_decoy": by_dec[:3],
            "top3_by_sum_dlogp_id": by_id[:3],
        }
    return {"mode": ck["mode"], "panel": results}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--modes", nargs="+", default=["sc_dry", "sc_water", "id_only", "joint_thermo"])
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_res = {}
    for mode in args.modes:
        ckpt = args.ckpt_dir / f"model_{mode}.pt"
        if not ckpt.exists():
            continue
        res = evaluate_panel(ckpt, args.cache_dir, device)
        all_res[mode] = res
        print(f"\n=== TFin3D Ternary Panel [{mode}] ===")
        for k, v in res["panel"].items():
            print(f"  {k:20s}: rank(sum_dlogp_id)={v['native_rank_by_sum_dlogp_id']:2d}/21  rank(sum_decoy)={v['native_rank_by_sum_decoy']:2d}/21  native={v['native_row']}")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(all_res, indent=2) + "\n")


if __name__ == "__main__":
    main()
