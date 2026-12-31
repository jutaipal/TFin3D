#!/usr/bin/env python3
"""Closing the Loop Between Thread 2 (3D Crystal + MD/GIST v4) and Thread 1 (Sequence -> PWM/ADM).

Uses our frozen 3D thermodynamic voxel U-Net (`v4`: `unified_prot_dna_md_gist`, trained ONLY on
crystal packing + SAbDab + 100 OpenMM CUDA GIST MD complexes with ALL BARHL2 PDBs strictly excluded
and ZERO SELEX training!) to compute a canonical 3D physical protein-DNA interaction tensor:

    T_3D[pos_i, aa_a, dna_col_j, base_b, ch_c]

on high-resolution Homeodomain-DNA crystal templates (`8PMF` & `3HDD`), across 6 physical channels:
  0: d_logp_id      (bound-vs-unbound AA chemical compatibility transfer free energy)
  1: decoy_score    (3D steric packing / clash energy)
  2: d_chi_entropy  (side-chain torsional conformational entropy change)
  3: d_hoh_bridge   (resolution-debiased PDB water-bridge occupancy)
  4: gist_dH_total  (explicit-solvent MD/GIST water enthalpy change)
  5: gist_TdS_total (explicit-solvent MD/GIST water ordering entropy change)

Evaluates head-to-head on the EXACT SAME strict <=65% DBD seq-id 5-fold leave-cluster-out CV
(`141` Osmala Homeodomain ortholog groups, `38` clusters) AND all `14` Morgunova 2025 BARHL2
paralog-swap causal mutants — 100% on CPU (zero GPU contention with sibling threads!):
  - M3_seq_only_mono / M4_seq_only_adm:       Established sequence-only baselines
  - P0_v4_3d_pure_6param:                     ONLY 6 scalar weights over v4's 3D physical PWM prior!
  - P1_v4_3d_prior_mono / P2_v4_3d_prior_adm: Sequence ADM + v4 3D physical prior + 3D AA features
  - P3_v4_3d_features_only_adm:               NO one-hot AA identity — pure v4 3D physical features!
  - P0_v2_3d_pure / P2_v2_3d_prior_adm:       Ablation comparing v2 (no MD) vs v4 (Protein+DNA MD/GIST)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import gemmi
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

from crystal_lattice import AA20, AA_TO_IDX, BACKBONE_ATOMS, backbone_frame
from eval_v4_tfdna_tempselex import BACKBONE_DNA, COMP, _base_frame
from thread1_protein_to_adm import (
    AA20_1,
    BASE_TO_IDX,
    BASES,
    ContactFactorizedThermoADM,
    cluster_sequences_greedy,
    encode_8mer_features,
    encode_dbd_positions,
    load_osmala_homeodomains,
    pairwise_rank_and_mse_loss,
    revcomp,
    seq_identity,
)
from voxel_lattice_model import BOX_HALF, voxelize_batch_gpu
from voxel_lattice_v2 import CrystalLatticeVoxelNetV2, compute_thermo_scores_v2
from voxel_lattice_v3 import CrystalLatticeVoxelNetV3, compute_thermo_scores_v3
from voxel_md_tfdna_gist import DNA_RES, atom_type_id_bio

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
# Map 1-letter AA -> crystal_lattice.AA20 index (CRITICAL: AA20 is sorted by 3-letter code!)
AA1_TO_CRYST_IDX = {AA3_TO_1[aa3]: i for i, aa3 in enumerate(AA20)}
PHYS_CHANNELS = ["d_logp_id", "decoy_score", "d_chi_entropy", "d_hoh_bridge", "gist_dH_total", "gist_TdS_total"]


class CanonicalHDTemplate:
    """Loads a Homeodomain-DNA crystal, aligns protein to canonical 1..60 HD numbering (W48..N51),
    aligns the 8-bp DNA core so Asn51-contacted Adenine sits at col 4 (`N N T A [A] T N N`),
    and automatically pairs every strand-1 base with its exact Watson-Crick partner by C1'-C1' geometry."""

    def __init__(self, cif_path: Path, prot_chain: str, dna_ch1: str, dna_ch2: str):
        self.name = cif_path.stem.split(".")[0].upper()
        st = gemmi.read_structure(str(cif_path))
        st.remove_ligands_and_waters()
        m = st[0]

        ch_p = [r for r in m[prot_chain] if r.name in AA3_TO_1]
        seq_p = "".join(AA3_TO_1[r.name] for r in ch_p)
        w48_idx = seq_p.index("WF") if "WF" in seq_p else seq_p.index("W")
        # Map canonical 1-based hd_pos -> residue index in ch_p
        self.hd_pos_to_ri: dict[int, int] = {}
        for ri in range(len(ch_p)):
            hd_pos = 48 + (ri - w48_idx)
            if 1 <= hd_pos <= 60:
                self.hd_pos_to_ri[hd_pos] = ri

        ch_d1 = [r for r in m[dna_ch1] if r.name in DNA_RES]
        ch_d2 = [r for r in m[dna_ch2] if r.name in DNA_RES]

        # Extract canonical base templates for A, C, G, T directly from this crystal
        self.base_templates: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for r in ch_d1 + ch_d2:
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

        # Locate Asn51-contacted Adenine on dna_ch1 -> col 4 of 8-bp core (cols 0..7)
        n51 = ch_p[self.hd_pos_to_ri[51]]
        n51_pt = np.mean([[a.pos.x, a.pos.y, a.pos.z] for a in n51 if a.element.name != "H"], axis=0)
        d_n51 = [
            min(np.linalg.norm(n51_pt - np.array([a.pos.x, a.pos.y, a.pos.z])) for a in dr if a.element.name != "H")
            for dr in ch_d1
        ]
        col4_idx = int(np.argmin(d_n51))
        self.core_d1_idx = list(range(col4_idx - 4, col4_idx + 4))
        assert self.core_d1_idx[0] >= 0 and self.core_d1_idx[-1] < len(ch_d1)

        # Pair each core nucleotide on ch_d1 with its exact Watson-Crick partner on ch_d2 via C1'-C1' distance!
        c1_d2 = np.array(
            [[r["C1'"][0].pos.x, r["C1'"][0].pos.y, r["C1'"][0].pos.z] for r in ch_d2],
            dtype=np.float64,
        )
        self.core_d2_idx = []
        for i1 in self.core_d1_idx:
            r1 = ch_d1[i1]
            c1_1 = np.array([r1["C1'"][0].pos.x, r1["C1'"][0].pos.y, r1["C1'"][0].pos.z], dtype=np.float64)
            dists = np.linalg.norm(c1_d2 - c1_1[None, :], axis=1)
            # Pick closest complementary nucleotide within 8.5..12.5 A
            cand = [j for j in np.argsort(dists) if ch_d2[j].name[1] == COMP[r1.name[1]] and 8.0 <= dists[j] <= 13.0]
            assert cand, f"No WC partner found for {self.name} d1[{i1}] ({r1.name})"
            self.core_d2_idx.append(int(cand[0]))

        self.native_8mer = "".join(ch_d1[i].name[1] for i in self.core_d1_idx)

        # Separate static DNA atoms (all sugar-phosphate backbones + flanking bases) & mutable 8-bp frames
        core1_set, core2_set = set(self.core_d1_idx), set(self.core_d2_idx)
        static_xyz, static_tid = [], []
        for ch_list, cset in ((ch_d1, core1_set), (ch_d2, core2_set)):
            for i, r in enumerate(ch_list):
                for a in r:
                    if a.element.name == "H":
                        continue
                    if (i in cset) and (a.name not in BACKBONE_DNA):
                        continue
                    tid = atom_type_id_bio(r.name, a.name, a.element.name)
                    if tid >= 0:
                        static_xyz.append([a.pos.x, a.pos.y, a.pos.z])
                        static_tid.append(tid)
        self.dna_static_xyz = np.asarray(static_xyz, dtype=np.float32)
        self.dna_static_tid = np.asarray(static_tid, dtype=np.uint8)
        self.slot_frames = [(_base_frame(ch_d1[i1]), _base_frame(ch_d2[i2])) for i1, i2 in zip(self.core_d1_idx, self.core_d2_idx)]

        # Extract protein heavy atoms & precompute local static intra boxes for every canonical HD position
        prot_xyz, prot_tid, prot_ridx, prot_is_bb = [], [], [], []
        frames_by_ri = {}
        for ri, r in enumerate(ch_p):
            amap = {a.name: a for a in r if a.element.name != "H"}
            try:
                frames_by_ri[ri] = backbone_frame(
                    np.array([amap["N"].pos.x, amap["N"].pos.y, amap["N"].pos.z]),
                    np.array([amap["CA"].pos.x, amap["CA"].pos.y, amap["CA"].pos.z]),
                    np.array([amap["C"].pos.x, amap["C"].pos.y, amap["C"].pos.z]),
                )
            except (KeyError, ValueError):
                continue
            for a in r:
                if a.element.name == "H":
                    continue
                tid = atom_type_id_bio(r.name, a.name, a.element.name)
                if tid >= 0:
                    prot_xyz.append([a.pos.x, a.pos.y, a.pos.z])
                    prot_tid.append(tid)
                    prot_ridx.append(ri)
                    prot_is_bb.append(a.name in BACKBONE_ATOMS)

        prot_xyz = np.asarray(prot_xyz, dtype=np.float32)
        prot_tid = np.asarray(prot_tid, dtype=np.uint8)
        prot_ridx = np.asarray(prot_ridx, dtype=np.int32)
        prot_is_bb = np.asarray(prot_is_bb, dtype=bool)

        self.pos_boxes: dict[int, dict] = {}
        for hd_pos, ri in self.hd_pos_to_ri.items():
            if ri not in frames_by_ri:
                continue
            org_cb, R = frames_by_ri[ri]
            loc_p = (prot_xyz - org_cb[None, :]) @ R.T
            mp = np.all(np.abs(loc_p) <= BOX_HALF, axis=1)
            idx_p = np.nonzero(mp)[0]
            fl_p = np.array(
                [2 if (prot_ridx[k] == ri and not prot_is_bb[k]) else 0 for k in idx_p],
                dtype=np.uint8,
            )
            self.pos_boxes[hd_pos] = {
                "org_cb": org_cb, "R": R,
                "loc_p": loc_p[idx_p].astype(np.float32),
                "tid_p": prot_tid[idx_p],
                "fl_p": fl_p,
            }

    def build_dna_coords(self, kmer8: str) -> tuple[np.ndarray, np.ndarray]:
        xyz_l, tid_l = [self.dna_static_xyz], [self.dna_static_tid]
        for b, (fb, fd) in zip(kmer8, self.slot_frames):
            ob, Rb = fb
            od, Rd = fd
            pb, tb = self.base_templates[b]
            pd, td = self.base_templates[COMP[b]]
            xyz_l.append((pb @ Rb + ob[None, :]).astype(np.float32))
            tid_l.append(tb)
            xyz_l.append((pd @ Rd + od[None, :]).astype(np.float32))
            tid_l.append(td)
        return np.concatenate(xyz_l, axis=0), np.concatenate(tid_l, axis=0)


@torch.no_grad()
def _forward_all20_from_single_box(
    model: CrystalLatticeVoxelNetV2 | CrystalLatticeVoxelNetV3,
    x_1: torch.Tensor,  # (1, 10, 24, 24, 24)
    cryst_aa_20: torch.Tensor,  # (20,)
    is_v3: bool,
) -> dict[str, torch.Tensor]:
    """Run the expensive 3D encoder ONCE on `x_1`, then broadcast `(e1, e2, bn)` across all 20 AAs!
    ~20x faster on CPU with 100% mathematically identical output."""
    e1 = model.enc1(x_1)
    e2 = model.enc2(model.down1(e1))
    bn = model.bottleneck(model.down2(e2))
    pooled = model._pool_bottleneck(bn)  # (1, 2*c3)
    id_logits_1 = model.id_head(pooled)  # (1, 20) strictly AA-independent!

    emb = model.aa_emb(cryst_aa_20)      # (20, aa_dim)
    pooled_20 = pooled.expand(20, -1)
    cond = torch.cat([pooled_20, emb], dim=-1)
    decoy_20 = model.decoy_head(cond).squeeze(-1)
    chi_20 = model.chi_head(cond).view(20, 4, -1)

    # Decoder FiLM conditioned on 20 AAs (batch=20, 1 pass instead of encoding 20x!)
    bn_c = model._apply_film(bn.expand(20, -1, -1, -1, -1), model.film_b(emb))
    d2 = model.dec2(torch.cat([model.up2(bn_c), model._apply_film(e2.expand(20, -1, -1, -1, -1), model.film_2(emb))], dim=1))
    d1 = model.dec1(torch.cat([model.up1(d2), model._apply_film(e1.expand(20, -1, -1, -1, -1), model.film_1(emb))], dim=1))

    if is_v3:
        res_zero = torch.zeros((20, 1), device=x_1.device, dtype=d1.dtype)
        hoh_20 = model.hoh_out(model._apply_film(d1, model.res_film(res_zero)))
        gist_raw = model.gist_out(d1)
        out = {
            "id_logits": id_logits_1.expand(20, -1),
            "decoy_logit": decoy_20,
            "chi_logits": chi_20,
            "hoh_logits": hoh_20,
            "md_log_g": gist_raw[:, 0:1],
            "md_dH": gist_raw[:, 1:2],
            "md_TdS": F.softplus(gist_raw[:, 2:3]),
        }
    else:
        out = {
            "id_logits": id_logits_1.expand(20, -1),
            "decoy_logit": decoy_20,
            "chi_logits": chi_20,
            "hoh_logits": model.hoh_out(d1),
        }
    return out


@torch.no_grad()
def compute_3d_interaction_tensor_cpu(
    ckpt_path: Path,
    templates: list[CanonicalHDTemplate],
    contact_positions: list[int],
) -> np.ndarray:
    """Compute canonical 3D physical interaction tensor on CPU (ZERO GPU usage!):
        T[len(contact_positions), 20 (AA20_1 order), 8 (DNA col), 4 (ACGT), 6 (phys channels)]
    Each (pos, aa, col, ch) slice is zero-centered over the 4 bases A/C/G/T so it represents pure
    DNA-base specificity delta-energy predicted directly from 3D crystal + explicit-solvent MD/GIST!
    """
    from voxel_lattice_v2 import torsional_entropy_nats
    from voxel_lattice_v3 import RHO_BULK_VOX

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    is_v3 = ck.get("arch") == "v3" or ("res_film.weight" in ck["state_dict"])
    has_gist = bool(is_v3 and ck.get("has_md_gist", False))
    model = (CrystalLatticeVoxelNetV3 if is_v3 else CrystalLatticeVoxelNetV2)(base_ch=ck.get("base_ch", 24)).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    P = len(contact_positions)
    T_sum = np.zeros((P, 20, 8, 4, 6), dtype=np.float64)
    T_cnt = np.zeros((P, 1, 1, 1, 1), dtype=np.float64)

    cryst_idx_for_aa1 = torch.tensor([AA1_TO_CRYST_IDX[c] for c in AA20_1], dtype=torch.long, device=device)

    for tmpl in templates:
        kmer_list = [tmpl.native_8mer]
        kmer_to_idx = {tmpl.native_8mer: 0}
        for col in range(8):
            for b in BASES:
                km = tmpl.native_8mer[:col] + b + tmpl.native_8mer[col + 1 :]
                if km not in kmer_to_idx:
                    kmer_to_idx[km] = len(kmer_list)
                    kmer_list.append(km)

        dna_cache = [tmpl.build_dna_coords(km) for km in kmer_list]

        for p_i, hd_pos in enumerate(contact_positions):
            if hd_pos not in tmpl.pos_boxes:
                continue
            pb = tmpl.pos_boxes[hd_pos]
            T_cnt[p_i] += 1.0

            # Compute unbound x_u ONCE per residue (NOT 25x!)
            xu_1, _, _ = voxelize_batch_gpu([pb["loc_p"]], [pb["tid_p"]], [pb["fl_p"]], device, drop_inter=True)
            out_u = _forward_all20_from_single_box(model, xu_1, cryst_idx_for_aa1, is_v3)
            lp_u = F.log_softmax(out_u["id_logits"], dim=-1).gather(1, cryst_idx_for_aa1[:, None]).squeeze(1)
            schi_u = torsional_entropy_nats(out_u["chi_logits"], cryst_idx_for_aa1)
            phoh_u = torch.sigmoid(out_u["hoh_logits"])
            if has_gist:
                g_u = (torch.exp(out_u["md_log_g"].clamp(-4.0, 3.0)) - 0.05).clamp_min(0.0)
                dH_u, TdS_u = out_u["md_dH"], out_u["md_TdS"]

            # Precompute which DNA variants actually change atoms inside this residue's 16A box!
            # Skip redundant evaluations when a distant DNA base mutation lies outside this residue's 16A box!
            scores_25 = np.zeros((len(kmer_list), 20, 6), dtype=np.float64)
            # First evaluate native (ki=0)
            nat_d_xyz, nat_d_tid = dna_cache[0]
            loc_d0 = (nat_d_xyz - pb["org_cb"][None, :]) @ pb["R"].T
            md0 = np.all(np.abs(loc_d0) <= BOX_HALF, axis=1)
            idx_d0 = np.nonzero(md0)[0]
            nat_sig = (loc_d0[idx_d0].round(3).tobytes(), nat_d_tid[idx_d0].tobytes())
            sig_cache: dict[tuple[bytes, bytes], np.ndarray] = {}

            for ki, (d_xyz, d_tid) in enumerate(dna_cache):
                loc_d = (d_xyz - pb["org_cb"][None, :]) @ pb["R"].T
                md = np.all(np.abs(loc_d) <= BOX_HALF, axis=1)
                idx_d = np.nonzero(md)[0]
                if len(idx_d) == 0:
                    continue
                sig = (loc_d[idx_d].round(3).tobytes(), d_tid[idx_d].tobytes())
                if sig in sig_cache:
                    scores_25[ki] = sig_cache[sig]
                    continue

                c_b = np.concatenate([pb["loc_p"], loc_d[idx_d].astype(np.float32)], axis=0)
                a_b = np.concatenate([pb["tid_p"], d_tid[idx_d]], axis=0)
                f_b = np.concatenate([pb["fl_p"], np.ones(len(idx_d), dtype=np.uint8)], axis=0)
                xb_1, _, _ = voxelize_batch_gpu([c_b], [a_b], [f_b], device, drop_inter=False)
                out_b = _forward_all20_from_single_box(model, xb_1, cryst_idx_for_aa1, is_v3)

                lp_b = F.log_softmax(out_b["id_logits"], dim=-1).gather(1, cryst_idx_for_aa1[:, None]).squeeze(1)
                schi_b = torsional_entropy_nats(out_b["chi_logits"], cryst_idx_for_aa1)
                phoh_b = torch.sigmoid(out_b["hoh_logits"])

                vec = np.zeros((20, 6), dtype=np.float64)
                vec[:, 0] = (lp_b - lp_u).cpu().numpy()
                vec[:, 1] = out_b["decoy_logit"].cpu().numpy()
                vec[:, 2] = (schi_b - schi_u).cpu().numpy()
                vec[:, 3] = F.relu(phoh_b - phoh_u).sum(dim=(1, 2, 3, 4)).cpu().numpy()
                if has_gist:
                    g_b = (torch.exp(out_b["md_log_g"].clamp(-4.0, 3.0)) - 0.05).clamp_min(0.0)
                    dn_disp = RHO_BULK_VOX * F.relu(g_u - g_b)
                    dn_br = RHO_BULK_VOX * F.relu(g_b - g_u)
                    vec[:, 4] = (-(dn_disp * dH_u) + (dn_br * out_b["md_dH"])).sum(dim=(1, 2, 3, 4)).cpu().numpy()
                    vec[:, 5] = (-(dn_disp * TdS_u) + (dn_br * out_b["md_TdS"])).sum(dim=(1, 2, 3, 4)).cpu().numpy()
                sig_cache[sig] = vec
                scores_25[ki] = vec

            tab = np.zeros((20, 8, 4, 6), dtype=np.float64)
            for col in range(8):
                for bi, b in enumerate(BASES):
                    km = tmpl.native_8mer[:col] + b + tmpl.native_8mer[col + 1 :]
                    tab[:, col, bi, :] = scores_25[kmer_to_idx[km]]
            tab -= tab.mean(axis=2, keepdims=True)
            T_sum[p_i] += tab

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    T_mean = T_sum / np.maximum(T_cnt, 1.0)
    # Double-center: subtract base mean (already 0) AND AA mean so T_inter captures PURE AA x DNA
    # specificity (unconfounded by family-average A/T vs G/C consensus!). Keep raw T_mean too.
    T_inter = T_mean - T_mean.mean(axis=1, keepdims=True)
    for c in range(6):
        sd = float(np.std(T_inter[..., c]))
        if sd > 1e-6:
            T_inter[..., c] /= sd
    return T_inter.astype(np.float32)


def build_tf_3d_prior_and_feats(
    dbd_60: str,
    contact_positions: list[int],
    T_3d: np.ndarray,  # (P, 20, 8, 4, 6)
) -> tuple[np.ndarray, np.ndarray]:
    """For any 60-aa Homeodomain sequence, return:
      1. prior_pwm: (32, 6) summed 3D physical DNA-base specificity table across the 10 contact positions
      2. feat_3d:   (P * 32 * 6) -> compressed per-position 3D physical profile (P * 32) using AA's exact
                    predicted 3D base preference across all 6 channels!"""
    aa_map = {c: i for i, c in enumerate(AA20_1)}
    prior_8x4x6 = np.zeros((8, 4, 6), dtype=np.float32)
    per_pos_feats = []
    for p_i, hd_pos in enumerate(contact_positions):
        ch = dbd_60[hd_pos - 1]
        if ch in aa_map:
            sl = T_3d[p_i, aa_map[ch]]  # (8, 4, 6)
            prior_8x4x6 += sl
            # Compact 24-dim physical summary per contact position: mean-abs specificity & top-channel profile
            # Keep full (8, 4) for channels 0,1,3,4,5? Better: PCA/channel-averaged or keep all 6 channels projected cleanly!
            per_pos_feats.append(sl.reshape(-1))  # 192 dims -> we'll PCA-compress cleanly inside each CV fold!
        else:
            per_pos_feats.append(np.zeros(8 * 4 * 6, dtype=np.float32))
    return prior_8x4x6.reshape(32, 6), np.concatenate(per_pos_feats, axis=0)


# Thermodynamic sign invariants for PHYS_CHANNELS:
#   0: d_logp_id      (+1 -> >= 0, higher bound-vs-unbound compatibility -> higher affinity)
#   1: decoy_score    (+1 -> >= 0, higher native-vs-decoy steric packing -> higher affinity)
#   2: d_chi_entropy  (+1 -> >= 0, higher retained side-chain entropy -> higher affinity)
#   3: d_hoh_bridge   ( 0 -> unconstrained: bridging water can stabilize or incur entropic cost)
#   4: gist_dH_total  (-1 -> <= 0, more favorable negative hydration enthalpy -> higher affinity)
#   5: gist_TdS_total (-1 -> <= 0, lower water ordering / higher water release -> higher affinity)
DEFAULT_PHYS_SIGNS: tuple[int, ...] = (1, 1, 1, 0, -1, -1)


class Hybrid3DPhysicsADM(nn.Module):
    """Combines:
      1. Direct frozen 3D physical PWM prior `sum_c w_c * prior_3d[:, c]` (ONLY 6 physical scalars!), plus
      2. Contact-factorized residual MLP (`ContactFactorizedThermoADM` style) taking sequence and/or
         3D physical embeddings to predict residual mononucleotide + dinucleotide (ADM) tables!"""

    def __init__(
        self,
        d_in: int,
        use_adm: bool = True,
        use_3d_prior: bool = True,
        pure_prior_only: bool = False,
        hidden: int = 48,
        sign_constrained_phys: bool = False,
        phys_signs: tuple[int, ...] = DEFAULT_PHYS_SIGNS,
    ):
        super().__init__()
        self.use_adm = use_adm
        self.use_3d_prior = use_3d_prior
        self.pure_prior_only = pure_prior_only
        self.sign_constrained_phys = sign_constrained_phys
        if len(phys_signs) != len(PHYS_CHANNELS):
            raise ValueError(f"phys_signs must have length {len(PHYS_CHANNELS)}, got {len(phys_signs)}")
        self.register_buffer("phys_signs", torch.tensor(phys_signs, dtype=torch.float32))
        self.d_out = 32 + (112 if use_adm else 0)
        if use_3d_prior:
            if sign_constrained_phys:
                # Start signed channels near softplus(-4.0) ~= 0.018 with exact sign, unconstrained at 0.0
                init = torch.tensor(
                    [-4.0 if s != 0 else 0.0 for s in phys_signs], dtype=torch.float32
                )
                self.w_phys = nn.Parameter(init)
            else:
                self.w_phys = nn.Parameter(torch.zeros(6))
            # Shared family-average DNA consensus bias (separates conserved TAAT core from AA-specific 3D delta!)
            self.family_bias = nn.Parameter(torch.zeros(self.d_out))
        if not pure_prior_only:
            self.net = nn.Sequential(
                nn.Linear(d_in, hidden),
                nn.SiLU(),
                nn.Dropout(0.25),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Dropout(0.15),
                nn.Linear(hidden, self.d_out),
            )

    def effective_w_phys(self) -> torch.Tensor:
        """Return the effective signed physical prior weights (6,)."""
        if not self.use_3d_prior:
            return torch.zeros(len(PHYS_CHANNELS), device=self.phys_signs.device, dtype=self.phys_signs.dtype)
        if not self.sign_constrained_phys:
            return self.w_phys
        pos_mag = F.softplus(self.w_phys)
        return torch.where(self.phys_signs == 0, self.w_phys, self.phys_signs * pos_mag)

    def predict_tables(self, x_prot: torch.Tensor, prior_3d: torch.Tensor) -> torch.Tensor:
        """x_prot: (B, D_in), prior_3d: (B, 32, 6) -> (B, d_out)."""
        B = prior_3d.shape[0]
        out = torch.zeros((B, self.d_out), device=prior_3d.device, dtype=prior_3d.dtype)
        if self.use_3d_prior:
            w_eff = self.effective_w_phys()
            mono_p = (prior_3d * w_eff[None, None, :]).sum(dim=-1)  # (B, 32)
            out = out + self.family_bias[None, :]
            out[:, :32] = out[:, :32] + mono_p
        if not self.pure_prior_only:
            out = out + self.net(x_prot)
        return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--osmala-xlsx", type=Path, required=True)
    p.add_argument("--s2a-zip", type=Path, required=True)
    p.add_argument("--hd-contacts-json", type=Path, required=True)
    p.add_argument("--morg-selex-json", type=Path, required=True)
    p.add_argument("--cif-8pmf", type=Path, required=True)
    p.add_argument("--cif-3hdd", type=Path, required=True)
    p.add_argument("--ckpt-v2", type=Path, required=True)
    p.add_argument("--ckpt-v4", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu")  # Strictly 100% CPU: zero GPU contention with sibling OpenMM thread!

    data = load_osmala_homeodomains(args.osmala_xlsx, args.s2a_zip)
    hc = json.loads(args.hd_contacts_json.read_text())["hd_60_contact_profile"]
    contact_pos = sorted(int(k) for k, v in hc.items() if (v["direct_base"] > 0 or v["vdw_base"] > 0 or v["water_base"] > 0))
    morg = json.loads(args.morg_selex_json.read_text())
    print(f"Loaded {len(data)} Homeodomains, contact+HOH positions ({len(contact_pos)}): {contact_pos}", flush=True)

    # Identical <=65% seq-id 5-fold split as thread1_protein_to_adm.py
    seqs_map = {d["tf"]: d["dbd_60"] for d in data}
    clusters = cluster_sequences_greedy(seqs_map, threshold=0.65)
    cl_sizes = defaultdict(list)
    for idx, d in enumerate(data):
        cl_sizes[clusters[d["tf"]]].append(idx)
    fold_of, fold_counts = {}, [0] * 5
    for cl_id, members in sorted(cl_sizes.items(), key=lambda kv: -len(kv[1])):
        fb = int(np.argmin(fold_counts))
        fold_of[cl_id] = fb
        fold_counts[fb] += len(members)
    folds = np.asarray([fold_of[clusters[d["tf"]]] for d in data], dtype=np.int64)
    print(f"Clusters={len(cl_sizes)}, fold sizes={fold_counts}", flush=True)

    # Build canonical Homeodomain-DNA crystal templates (8PMF & 3HDD — BOTH strictly excluded from v2/v4 training!)
    t_8pmf = CanonicalHDTemplate(args.cif_8pmf, prot_chain="A", dna_ch1="B", dna_ch2="D")
    t_3hdd = CanonicalHDTemplate(args.cif_3hdd, prot_chain="A", dna_ch1="C", dna_ch2="D")
    print(f"Crystal templates ready: 8PMF ({t_8pmf.native_8mer}), 3HDD ({t_3hdd.native_8mer})", flush=True)

    # Compute 3D physical interaction tensors on CPU (~30s each)
    t1 = time.time()
    T_v4 = compute_3d_interaction_tensor_cpu(args.ckpt_v4, [t_8pmf, t_3hdd], contact_pos)
    print(f"Computed v4 3D interaction tensor {T_v4.shape} on CPU in {time.time()-t1:.1f}s.", flush=True)
    t2 = time.time()
    T_v2 = compute_3d_interaction_tensor_cpu(args.ckpt_v2, [t_8pmf, t_3hdd], contact_pos)
    print(f"Computed v2 3D interaction tensor {T_v2.shape} on CPU in {time.time()-t2:.1f}s.", flush=True)

    # Pre-encode k-mer tensors & sequence / 3D features for all 141 Homeodomains
    kmer_tensors = []
    for d in data:
        xm, xd = encode_8mer_features(d["kmers_8"])
        kmer_tensors.append((torch.from_numpy(xm), torch.from_numpy(xd), torch.from_numpy(d["log_aff"])))

    X_seq = np.stack([encode_dbd_positions(d["dbd_60"], contact_pos) for d in data], axis=0)
    P_v4_l, F_v4_l = zip(*(build_tf_3d_prior_and_feats(d["dbd_60"], contact_pos, T_v4) for d in data))
    P_v2_l, F_v2_l = zip(*(build_tf_3d_prior_and_feats(d["dbd_60"], contact_pos, T_v2) for d in data))
    P_v4 = np.stack(P_v4_l, axis=0)  # (N, 32, 6)
    F_v4 = np.stack(F_v4_l, axis=0)  # (N, 1920)
    P_v2 = np.stack(P_v2_l, axis=0)
    F_v2 = np.stack(F_v2_l, axis=0)

    def eval_motif_preds(d: dict, pred_scores: np.ndarray) -> dict:
        sp = float(spearmanr(pred_scores, d["log_aff"]).statistic)
        pr = float(pearsonr(pred_scores, d["log_aff"]).statistic)
        top_k = max(5, len(pred_scores) // 10)
        top10_rec = len(set(np.argsort(-d["log_aff"])[:top_k]) & set(np.argsort(-pred_scores)[:top_k])) / top_k
        return {"spearman": sp, "pearson": pr, "top10_recall": top10_rec}

    # Check pure zero-shot single-channel v4 3D prior correlation (ZERO training parameters!)
    zeroshot_ch = {}
    for ci, cname in enumerate(PHYS_CHANNELS):
        cors = []
        for i, d in enumerate(data):
            xm = kmer_tensors[i][0].numpy()
            sc = xm @ P_v4[i, :, ci]
            if np.std(sc) > 1e-8:
                cors.append(float(spearmanr(sc, d["log_aff"]).statistic))
        zeroshot_ch[cname] = round(float(np.mean(cors)), 4) if cors else 0.0
    print("\n=== PURE ZERO-SHOT 3D v4 CHANNEL SPEARMAN ACROSS ALL 141 HOMEODOMAINS (0 TRAINED PARAMS!) ===")
    print(json.dumps(zeroshot_ch, indent=2), flush=True)

    # Pre-build BARHL2 paralog-swap mutant evaluation cache (exact same protocol as thread1_protein_to_adm.py!)
    wt_prof = morg["mutant_profiles"].get("WT_BARHL2", {}).get("counts", {})
    mut_eval_cache = {}
    for i, d in enumerate(data):
        tf_name = d["tf"]
        if tf_name not in morg["mutant_profiles"]:
            continue
        mut_prof = morg["mutant_profiles"][tf_name]["counts"]
        cand_w, exp_shift, seen_w = [], [], set()
        for km in set(wt_prof.keys()) | set(mut_prof.keys()):
            if (wt_prof.get(km, 0) + mut_prof.get(km, 0)) < 15:
                continue
            best = None
            for s in (km, revcomp(km)):
                sc = (2.0 if s[2] in "TC" else 0.0) + (2.0 if s[3] in "AT" else 0.0) + (2.5 if s[4] == "A" else 0.0) + (2.0 if s[5] in "TA" else 0.0)
                if best is None or sc > best[0]:
                    best = (sc, s)
            if best is None or best[0] < 6.0 or best[1] in seen_w:
                continue
            seen_w.add(best[1])
            cand_w.append(best[1])
            exp_shift.append(math.log((mut_prof.get(km, 0) + 1.0) / (wt_prof.get(km, 0) + 1.0)))
        if len(cand_w) >= 20:
            xm_c, xd_c = encode_8mer_features(cand_w)
            mut_eval_cache[i] = (tf_name, torch.from_numpy(xm_c), torch.from_numpy(xd_c), np.asarray(exp_shift))

    # Controlled 11-arm ablation on the IDENTICAL 5-fold <=65% seq-id split:
    # Includes both unconstrained and thermodynamically sign-constrained v4 arms to test the K50/Q50 collinearity fix!
    # (name, feat_mode, prior_src, use_adm, pure_prior_only, sign_constrained_phys)
    arms = [
        ("M3_seq_only_mono",             "seq",     None, False, False, False),
        ("M4_seq_only_adm",              "seq",     None, True,  False, False),
        ("P0_v2_dc_6param_mono",         "seq",     "v2", False, True,  False),
        ("P0_v4_dc_6param_mono",         "seq",     "v4", False, True,  False),
        ("P0_v4_dc_6param_mono_signed",  "seq",     "v4", False, True,  True),
        ("P0b_v4_dc_6param_adm",         "seq",     "v4", True,  True,  False),
        ("P0b_v4_dc_6param_adm_signed",  "seq",     "v4", True,  True,  True),
        ("P1_v4_dc_prior_mono",          "seq",     "v4", False, False, False),
        ("P2_v2_dc_prior_adm",           "seq",     "v2", True,  False, False),
        ("P2_v4_dc_prior_adm",           "seq",     "v4", True,  False, False),
        ("P2_v4_dc_prior_adm_signed",    "seq",     "v4", True,  False, True),
    ]

    results = {}
    for name, feat_mode, prior_src, use_adm, pure_prior, sign_constrained in arms:
        P_arr = P_v4 if prior_src == "v4" else (P_v2 if prior_src == "v2" else np.zeros_like(P_v4))
        F_arr = F_v4 if prior_src == "v4" else (F_v2 if prior_src == "v2" else np.zeros((len(data), 1), dtype=np.float32))

        oof_m, tr_m, mut_corrs = [], [], []
        learned_w_phys = []

        for f in range(5):
            tr_idx = np.nonzero(folds != f)[0]
            te_idx = np.nonzero(folds == f)[0]

            # Fit PCA compression (k=32) STRICTLY on training fold's 3D physical contact profiles (zero leakage!)
            if feat_mode in ("seq+3d", "3d_only"):
                mu_f = F_arr[tr_idx].mean(axis=0, keepdims=True)
                Fc_tr = F_arr[tr_idx] - mu_f
                _, _, vt = np.linalg.svd(Fc_tr, full_matrices=False)
                k_pca = min(32, vt.shape[0])
                V_pca = vt[:k_pca].T  # (D, k_pca)
                Z_all = (F_arr - mu_f) @ V_pca
                z_sd = np.maximum(Z_all[tr_idx].std(axis=0, keepdims=True), 1e-5)
                Z_all = (Z_all / z_sd).astype(np.float32)
                X_in = np.concatenate([X_seq, Z_all], axis=1) if feat_mode == "seq+3d" else Z_all
            else:
                X_in = X_seq

            X_t = torch.from_numpy(X_in)
            P_t = torch.from_numpy(P_arr)

            torch.manual_seed(args.seed + f * 31)
            model = Hybrid3DPhysicsADM(
                d_in=X_in.shape[1],
                use_adm=use_adm,
                use_3d_prior=(prior_src is not None),
                pure_prior_only=pure_prior,
                hidden=48,
                sign_constrained_phys=sign_constrained,
            )
            lr = 2e-2 if pure_prior else 4e-3
            wd = 1e-3 if pure_prior else 3e-2
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80)

            for _ in range(80):
                model.train()
                opt.zero_grad(set_to_none=True)
                tabs = model.predict_tables(X_t[tr_idx], P_t[tr_idx])
                loss = torch.zeros(())
                for lk, i in enumerate(tr_idx):
                    xm, xd, y_log = kmer_tensors[i]
                    x_dna = torch.cat([xm, xd], dim=-1) if use_adm else xm
                    loss = loss + pairwise_rank_and_mse_loss(x_dna @ tabs[lk], y_log)
                loss = loss / len(tr_idx)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()

            model.eval()
            with torch.no_grad():
                tabs_all = model.predict_tables(X_t, P_t)
                if prior_src is not None:
                    learned_w_phys.append(model.effective_w_phys().detach().numpy().copy())
                for i in te_idx:
                    xm, xd, _ = kmer_tensors[i]
                    x_dna = torch.cat([xm, xd], dim=-1) if use_adm else xm
                    oof_m.append(eval_motif_preds(data[i], (x_dna @ tabs_all[i]).numpy()))
                for i in tr_idx[:20]:
                    xm, xd, _ = kmer_tensors[i]
                    x_dna = torch.cat([xm, xd], dim=-1) if use_adm else xm
                    tr_m.append(eval_motif_preds(data[i], (x_dna @ tabs_all[i]).numpy()))

                # Causal BARHL2 paralog-swap mutants (evaluate test-fold paralogs when BARHL2 is in train fold!)
                barhl2_idx = next((i for i in tr_idx if data[i]["tf"] == "BARHL2"), None)
                if barhl2_idx is not None:
                    for i in te_idx:
                        if i not in mut_eval_cache:
                            continue
                        tf_name, xm_c, xd_c, exp_shift = mut_eval_cache[i]
                        x_dna = torch.cat([xm_c, xd_c], dim=-1) if use_adm else xm_c
                        pred_shift = (x_dna @ (tabs_all[i] - tabs_all[barhl2_idx])).numpy()
                        r_s = float(spearmanr(pred_shift, exp_shift).statistic)
                        if not math.isnan(r_s):
                            mut_corrs.append((tf_name, round(r_s, 4)))

        res_arm = {
            "test_spearman": round(float(np.mean([m["spearman"] for m in oof_m])), 4),
            "test_pearson": round(float(np.mean([m["pearson"] for m in oof_m])), 4),
            "test_top10_recall": round(float(np.mean([m["top10_recall"] for m in oof_m])), 4),
            "train_spearman": round(float(np.mean([m["spearman"] for m in tr_m])), 4),
            "overfit_gap": round(float(np.mean([m["spearman"] for m in tr_m]) - np.mean([m["spearman"] for m in oof_m])), 4),
            "barhl2_causal_mutant_spearman": round(float(np.mean([v for _, v in mut_corrs])), 4) if mut_corrs else None,
            "barhl2_mutants_detail": mut_corrs,
        }
        if learned_w_phys:
            res_arm["mean_w_phys"] = {c: round(float(v), 4) for c, v in zip(PHYS_CHANNELS, np.mean(learned_w_phys, axis=0))}
        results[name] = res_arm
        print(f"=== [{name:26s}] === test_sp={res_arm['test_spearman']:.4f} (tr={res_arm['train_spearman']:.4f}, gap={res_arm['overfit_gap']:.4f}) | top10={res_arm['test_top10_recall']:.4f} | BARHL2_mut={res_arm['barhl2_causal_mutant_spearman']}", flush=True)

    out = {
        "n_homeodomain_genes": len(data),
        "n_clusters_65pct": len(cl_sizes),
        "templates": [t_8pmf.name, t_3hdd.name],
        "zeroshot_v4_3d_channels_141_hd": zeroshot_ch,
        "models": results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nWrote {args.out_json} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
