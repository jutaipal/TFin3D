#!/usr/bin/env python3
"""Zero-Shot 3D TF-DNA Affinity & Temperature-SELEX (dH / -T*dS) Benchmark on Morgunova 2025 BARHL2.

Uses the high-resolution BARHL2-DNA crystal structure (`8PMF`, strictly EXCLUDED from v4 training!)
whose central 8-mer (`TAAACGGT` / `ACCGTTTA`) is literally the #1 reference 8-mer of Morgunova et al.
2025 (`morgunova_barhl2_selex.json`, 400 8-mers with 0-40 C van 't Hoff ddH and ddS).

For every 8-mer, performs exact glycosidic-frame Watson-Crick base-pair mutagenesis on the 8-bp core
(preserving the exact sugar-phosphate backbone while swapping major/minor groove base functional groups
and thymine C7 methyls), and scores all DNA-contacting BARHL2 residues with our 3D thermodynamic voxel
U-Net (`v2` vs `v3_pu_water_md_gist` vs `v4_unified_prot_dna_md_gist`) — ZERO SELEX training!

Tests whether unified Protein+DNA voxel MD/GIST predicts:
  1. Experimental 20 C binding affinity `log(count_c4_20C)` (Delta Delta G),
  2. Experimental 0-40 C van 't Hoff enthalpy `ddH_kcal_c4`, and
  3. Experimental 0-40 C van 't Hoff entropy `ddS_cal_K_c4`!
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import gemmi
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from crystal_lattice import AA_TO_IDX, BACKBONE_ATOMS, backbone_frame
from voxel_lattice_model import BOX_HALF, voxelize_batch_gpu
from voxel_lattice_v2 import CrystalLatticeVoxelNetV2, compute_thermo_scores_v2
from voxel_lattice_v3 import CrystalLatticeVoxelNetV3, compute_thermo_scores_v3
from voxel_md_tfdna_gist import DNA_RES, atom_type_id_bio

BACKBONE_DNA = {"P", "OP1", "OP2", "OP3", "O1P", "O2P", "O3P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'"}
BASE_MAP = {"A": "DA", "C": "DC", "G": "DG", "T": "DT"}
COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}


def _base_frame(res: gemmi.Residue) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal glycosidic frame (origin=C1', ex=C1'->N9/N1, ey=in-plane minor-groove, ez=normal)."""
    amap = {a.name: np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64) for a in res if a.element.name != "H"}
    o = amap["C1'"]
    if res.name in ("DA", "DG"):
        n_att, c_ref = amap["N9"], amap["C4"]
    else:
        n_att, c_ref = amap["N1"], amap["C2"]
    ex = n_att - o
    ex = ex / np.linalg.norm(ex)
    v = c_ref - o
    ey = v - np.dot(v, ex) * ex
    ey = ey / np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    R = np.stack([ex, ey, ez], axis=0)  # rows = basis vectors
    return o, R


class Barhl2DnaMutator:
    """Exact in-silico Watson-Crick base-pair mutator anchored on 8PMF (Chain A protein, B & D DNA)."""

    def __init__(self, cif_path: Path):
        st = gemmi.read_structure(str(cif_path))
        st.remove_ligands_and_waters()
        m = st[0]
        ch_a = m["A"]
        ch_b = [r for r in m["B"] if r.name in DNA_RES]
        ch_d = [r for r in m["D"] if r.name in DNA_RES]
        assert len(ch_b) == 12 and len(ch_d) == 12

        # Extract canonical local-frame base templates for DA, DC, DG, DT directly from 8PMF
        self.base_templates: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for r in ch_b + ch_d:
            b1 = r.name[1]
            if b1 in self.base_templates:
                continue
            o, R = _base_frame(r)
            pts, tids = [], []
            for a in r:
                if a.element.name == "H" or a.name in BACKBONE_DNA:
                    continue
                tid = atom_type_id_bio(r.name, a.name, a.element.name)
                if tid >= 0:
                    pts.append((np.array([a.pos.x, a.pos.y, a.pos.z]) - o) @ R.T)
                    tids.append(tid)
            self.base_templates[b1] = (np.asarray(pts, dtype=np.float64), np.asarray(tids, dtype=np.uint8))
        assert set(self.base_templates.keys()) == {"A", "C", "G", "T"}

        # Separate static DNA atoms (backbone of all 24 nt + bases of flanking 4 bp) from mutable 8-bp core
        # Chain B positions 3..10 == TAAACGGT; paired antiparallel with Chain D positions 8..1 (ACCGTTTA reversed)!
        self.core_b_idx = list(range(3, 11))
        self.core_d_idx = list(range(8, 0, -1))
        self.native_8mer = "".join(ch_b[i].name[1] for i in self.core_b_idx)
        assert self.native_8mer == "TAAACGGT", f"Unexpected 8PMF core: {self.native_8mer}"

        static_xyz, static_tid = [], []
        self.slot_frames: list[tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]] = []
        core_b_set = set(self.core_b_idx)
        core_d_set = set(self.core_d_idx)

        for strand_idx, (ch_list, cset) in enumerate([(ch_b, core_b_set), (ch_d, core_d_set)]):
            for i, r in enumerate(ch_list):
                for a in r:
                    if a.element.name == "H":
                        continue
                    if (i in cset) and (a.name not in BACKBONE_DNA):
                        continue  # mutable core base!
                    tid = atom_type_id_bio(r.name, a.name, a.element.name)
                    if tid >= 0:
                        static_xyz.append([a.pos.x, a.pos.y, a.pos.z])
                        static_tid.append(tid)

        for ib, id_ in zip(self.core_b_idx, self.core_d_idx):
            self.slot_frames.append((_base_frame(ch_b[ib]), _base_frame(ch_d[id_])))

        self.dna_static_xyz = np.asarray(static_xyz, dtype=np.float32)
        self.dna_static_tid = np.asarray(static_tid, dtype=np.uint8)

        # Extract BARHL2 protein atoms and identify DNA-contacting residues (within 6.5 A of DNA)
        prot_xyz, prot_tid, prot_ridx, prot_is_bb = [], [], [], []
        res_info = []
        for ri, r in enumerate(ch_a):
            if r.name not in AA_TO_IDX:
                continue
            amap = {a.name: a for a in r if a.element.name != "H"}
            try:
                org_cb, R = backbone_frame(
                    np.array([amap["N"].pos.x, amap["N"].pos.y, amap["N"].pos.z]),
                    np.array([amap["CA"].pos.x, amap["CA"].pos.y, amap["CA"].pos.z]),
                    np.array([amap["C"].pos.x, amap["C"].pos.y, amap["C"].pos.z]),
                )
            except (KeyError, ValueError):
                continue
            res_info.append({"ri": ri, "resname": r.name, "aa_idx": AA_TO_IDX[r.name], "org_cb": org_cb, "R": R})
            for a in r:
                if a.element.name == "H":
                    continue
                tid = atom_type_id_bio(r.name, a.name, a.element.name)
                if tid >= 0:
                    prot_xyz.append([a.pos.x, a.pos.y, a.pos.z])
                    prot_tid.append(tid)
                    prot_ridx.append(ri)
                    prot_is_bb.append(a.name in BACKBONE_ATOMS)

        self.prot_xyz = np.asarray(prot_xyz, dtype=np.float32)
        self.prot_tid = np.asarray(prot_tid, dtype=np.uint8)
        self.prot_ridx = np.asarray(prot_ridx, dtype=np.int32)
        self.prot_is_bb = np.asarray(prot_is_bb, dtype=bool)

        nat_dna_xyz, _ = self.build_dna_coords(self.native_8mer)
        # Keep protein residues whose CB is within 8.5 A of the 8-bp core bases (groove-reading residues!)
        core_pts = nat_dna_xyz[len(self.dna_static_xyz) :]
        self.contact_res = []
        for rm in res_info:
            if float(np.linalg.norm(core_pts - rm["org_cb"][None, :], axis=1).min()) <= 9.0:
                # Precompute static intra protein local box for this residue!
                loc_p = (self.prot_xyz - rm["org_cb"][None, :]) @ rm["R"].T
                mp = np.all(np.abs(loc_p) <= BOX_HALF, axis=1)
                idx_p = np.nonzero(mp)[0]
                fl_p = np.array(
                    [2 if (self.prot_ridx[k] == rm["ri"] and not self.prot_is_bb[k]) else 0 for k in idx_p],
                    dtype=np.uint8,
                )
                rm["loc_p"] = loc_p[idx_p].astype(np.float32)
                rm["tid_p"] = self.prot_tid[idx_p]
                rm["fl_p"] = fl_p
                self.contact_res.append(rm)

    def build_dna_coords(self, kmer8: str) -> tuple[np.ndarray, np.ndarray]:
        """Build full DNA heavy-atom coords/types for any 8-mer on Chain B (5'->3')."""
        xyz_l = [self.dna_static_xyz]
        tid_l = [self.dna_static_tid]
        for ch_b, (f_b, f_d) in zip(kmer8, self.slot_frames):
            ob, Rb = f_b
            od, Rd = f_d
            pts_b, t_b = self.base_templates[ch_b]
            pts_d, t_d = self.base_templates[COMP[ch_b]]
            xyz_l.append((pts_b @ Rb + ob[None, :]).astype(np.float32))
            tid_l.append(t_b)
            xyz_l.append((pts_d @ Rd + od[None, :]).astype(np.float32))
            tid_l.append(t_d)
        return np.concatenate(xyz_l, axis=0), np.concatenate(tid_l, axis=0)


@torch.no_grad()
def eval_barhl2_tempselex(ckpt_path: Path, mutator: Barhl2DnaMutator, vh_records: list[dict], device: torch.device) -> dict:
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    is_v3 = ck.get("arch") == "v3" or ("res_film.weight" in ck["state_dict"])
    has_gist = bool(is_v3 and ck.get("has_md_gist", False))
    model = (CrystalLatticeVoxelNetV3 if is_v3 else CrystalLatticeVoxelNetV2)(base_ch=ck.get("base_ch", 24)).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    fn = compute_thermo_scores_v3 if is_v3 else compute_thermo_scores_v2

    # Deduplicate reverse-complement 8-mers: orient each pair to maximize Hamming match to native `TAAACGGT`!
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
        # Pick orientation closest to native TAAACGGT
        m_k = sum(a == b for a, b in zip(k, mutator.native_8mer))
        m_rc = sum(a == b for a, b in zip(rc, mutator.native_8mer))
        best_k = k if m_k >= m_rc else rc
        uniq_recs.append({**r, "oriented_kmer": best_k, "hamming": 8 - max(m_k, m_rc)})

    n_res = len(mutator.contact_res)
    # Build all boxes: len(uniq_recs) * n_res
    c_all, a_all, f_all, aa_all = [], [], [], []
    for rec in uniq_recs:
        dna_xyz, dna_tid = mutator.build_dna_coords(rec["oriented_kmer"])
        for rm in mutator.contact_res:
            loc_d = (dna_xyz - rm["org_cb"][None, :]) @ rm["R"].T
            md = np.all(np.abs(loc_d) <= BOX_HALF, axis=1)
            idx_d = np.nonzero(md)[0]
            c_all.append(np.concatenate([rm["loc_p"], loc_d[idx_d].astype(np.float32)], axis=0))
            a_all.append(np.concatenate([rm["tid_p"], dna_tid[idx_d]], axis=0))
            f_all.append(np.concatenate([rm["fl_p"], np.ones(len(idx_d), dtype=np.uint8)], axis=0))
            aa_all.append(rm["aa_idx"])

    keys = ["d_logp_id", "d_chi_entropy", "d_hoh_displace", "d_hoh_bridge", "decoy_score"]
    if has_gist:
        keys += ["gist_dH_disp", "gist_TdS_disp", "gist_dH_bridge", "gist_TdS_bridge", "gist_dH_total", "gist_TdS_total", "gist_dG_total"]
    sums = {k: np.zeros(len(c_all), dtype=np.float32) for k in keys}

    for s in range(0, len(c_all), 256):
        e = min(s + 256, len(c_all))
        aa_t = torch.tensor(aa_all[s:e], dtype=torch.long, device=device)
        xb, _, _ = voxelize_batch_gpu(c_all[s:e], a_all[s:e], f_all[s:e], device, drop_inter=False)
        xu, _, _ = voxelize_batch_gpu(c_all[s:e], a_all[s:e], f_all[s:e], device, drop_inter=True)
        th = fn(model, xb, xu, aa_t)
        for k in keys:
            sums[k][s:e] = th[k].cpu().numpy()

    # Aggregate over the n_res DNA-contacting BARHL2 residues per 8-mer
    M = len(uniq_recs)
    X = np.stack([sums[k].reshape(M, n_res).sum(axis=1) for k in keys], axis=1)
    y_aff = np.array([math.log(max(r["count_c4_20C"], 1.0)) for r in uniq_recs], dtype=np.float64)
    y_ddH = np.array([r["ddH_kcal_c4"] for r in uniq_recs], dtype=np.float64)
    y_ddS = np.array([r["ddS_cal_K_c4"] for r in uniq_recs], dtype=np.float64)
    ham = np.array([r["hamming"] for r in uniq_recs], dtype=np.int64)

    def _corr(a, b):
        if np.std(a) < 1e-8 or np.std(b) < 1e-8:
            return {"spearman": 0.0, "pearson": 0.0}
        return {"spearman": round(float(spearmanr(a, b).statistic), 4), "pearson": round(float(pearsonr(a, b).statistic), 4)}

    def _cv5(Xs, ys):
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        oof = np.zeros_like(ys)
        for tr, te in kf.split(Xs):
            mu, sd = Xs[tr].mean(0), np.maximum(Xs[tr].std(0), 1e-6)
            reg = Ridge(alpha=5.0).fit((Xs[tr] - mu) / sd, ys[tr])
            oof[te] = reg.predict((Xs[te] - mu) / sd)
        return _corr(oof, ys)

    # Also test close-to-native subset (Hamming <= 2, where rigid backbone approximation is exact!)
    near = ham <= 2
    return {
        "tag": ck.get("tag", ckpt_path.stem),
        "n_uniq_8mers": M,
        "n_near_ham2": int(near.sum()),
        "n_contact_res": n_res,
        "zeroshot_aff_20C_all": {k: _corr(X[:, i], y_aff) for i, k in enumerate(keys)},
        "zeroshot_aff_20C_ham2": {k: _corr(X[near, i], y_aff[near]) for i, k in enumerate(keys)},
        "zeroshot_ddH_all": {k: _corr(X[:, i], y_ddH) for i, k in enumerate(keys)},
        "zeroshot_ddS_all": {k: _corr(X[:, i], y_ddS) for i, k in enumerate(keys)},
        "cv5_aff_20C_all": _cv5(X, y_aff),
        "cv5_ddH_all": _cv5(X, y_ddH),
        "cv5_ddS_all": _cv5(X, y_ddS),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", type=Path, required=True)
    p.add_argument("--cif-8pmf", type=Path, required=True)
    p.add_argument("--morgunova-json", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()

    mutator = Barhl2DnaMutator(args.cif_8pmf)
    vh = json.loads(args.morgunova_json.read_text())["vh_records"]
    print(f"8PMF BARHL2 mutator ready: native={mutator.native_8mer}, contact_res={len(mutator.contact_res)}, raw_vh={len(vh)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for ckpt in args.ckpts:
        res = eval_barhl2_tempselex(ckpt, mutator, vh, device)
        out[ckpt.stem] = res
        print(f"\n=== {ckpt.stem} (uniq 8-mers={res['n_uniq_8mers']}, ham<=2={res['n_near_ham2']}) ===")
        print("  Zero-shot Aff 20C (all):", {k: v["spearman"] for k, v in res["zeroshot_aff_20C_all"].items()})
        print("  Zero-shot Aff 20C (ham<=2):", {k: v["spearman"] for k, v in res["zeroshot_aff_20C_ham2"].items()})
        print("  Zero-shot ddH (all):    ", {k: v["spearman"] for k, v in res["zeroshot_ddH_all"].items()})
        print("  Zero-shot ddS (all):    ", {k: v["spearman"] for k, v in res["zeroshot_ddS_all"].items()})
        print("  5-fold CV (Aff / ddH / ddS):", res["cv5_aff_20C_all"], res["cv5_ddH_all"], res["cv5_ddS_all"])

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
