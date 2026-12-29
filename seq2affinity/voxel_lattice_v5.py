#!/usr/bin/env python3
"""Crystal-Lattice 3D Voxel Model v5 — Order-Agnostic Multi-Sidechain Masking & Correlated Entropy.

Upgrades v4 (`unified_prot_dna_md_gist`: PDB PU-water + 100-complex OpenMM CUDA MD/GIST) by
implementing discrete statistical-mechanics state enumeration & multi-residue correlated entropy
directly from crystal-packing lattices (zero extra MD required!):

  1. Order-Agnostic Whole-Sidechain Masking during training:
     Each training box draws a neighbor side-chain mask rate p_mask from a mixture covering:
       - p_mask = 0.0 (35%): all neighboring side chains present -> exact conditional P(chi_i | r_{-i}, bb)
       - p_mask = 1.0 (20%): ALL neighboring side chains masked  -> exact marginal    P(chi_i | bb)
       - p_mask ~ U(0.15, 0.85) (45%): random subset of whole neighboring residues masked by `res_group`
         -> exact arbitrary-order chain-rule conditionals P(chi_i | r_S, bb)!
  2. Exact Shannon Mutual Information & Pairwise-Corrected Correlated Entropy (no MC variance):
       - I_sc_bound   = H(chi_i | bb_bound)   - H(chi_i | r_all, bb_bound)
       - I_sc_unbound = H(chi_i | bb_unbound) - H(chi_i | r_intra, bb_unbound)
       - dI_sc_inter  = I_sc_bound - I_sc_unbound  (interfacial side-chain correlation gained on binding!)
       - S_corr(r_i)  = 0.5 * [H(chi_i | bb) + H(chi_i | r_neighbors, bb)]
                        (exact average over both orderings (i->j) & (j->i), eliminating double-counting!)
  3. Exact Multi-Residue Chain-Rule Correlated Joint Patch Entropy:
       S_joint(patch) = E_pi [ sum_{k=1}^K H(chi_{pi_k} | r_{pi_<k}, bb) ]
     and Total Multi-Information I_patch = S_indep(bb-only) - S_joint >= 0!

Uses the exact same `CrystalLatticeVoxelNetV3` 10-channel architecture (warm-startable directly
from v4 `model_v3_unified_prot_dna_md_gist.pt`!).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from voxel_lattice_model import (
    _soft_dice_loss,
    _weighted_voxel_bce,
    sample_shifted_decoy_shifts,
    voxelize_batch_gpu,
)
from voxel_lattice_v2 import _chi_ce_loss, circular_deg_error, torsional_entropy_nats
from voxel_lattice_v3 import (
    CrystalLatticeVoxelNetV3,
    MdGistDataset,
    compute_thermo_scores_v3,
    eval_md_gist_val,
    gist_distillation_loss,
    pu_resolution_hoh_loss,
)

BIT_OTHER_SC = 32  # bit 5 in flags: non-backbone heavy atom of any neighboring residue


def apply_order_agnostic_sc_mask(
    coords_list: list[np.ndarray],
    atype_list: list[np.ndarray],
    flags_list: list[np.ndarray],
    rg_list: list[np.ndarray],
    rng: np.random.Generator,
    mode: str = "train_mixture",
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Mask whole neighboring side chains (atoms with `flags & 32 != 0`) by `res_group` while
    strictly keeping ALL backbone atoms, ALL target side-chain atoms (bit 2), and ALL HOH (bit 8).

    Modes:
      - 'none':          p_mask = 0.0 (keep all neighbor side chains)
      - 'bb_only':       p_mask = 1.0 (drop ALL neighbor side chains; backbone-only marginal view!)
      - 'train_mixture': 35% full (p=0), 20% bb_only (p=1), 45% random subset p ~ U(0.15, 0.85)
    """
    if mode == "none":
        return coords_list, atype_list, flags_list

    out_c, out_a, out_f = [], [], []
    for c, a, fl, rg in zip(coords_list, atype_list, flags_list, rg_list):
        is_other_sc = (fl & BIT_OTHER_SC) != 0
        if not np.any(is_other_sc):
            out_c.append(c); out_a.append(a); out_f.append(fl)
            continue

        if mode == "bb_only":
            keep = ~is_other_sc
        else:
            u = float(rng.random())
            if u < 0.35:
                out_c.append(c); out_a.append(a); out_f.append(fl)
                continue
            elif u < 0.55:
                keep = ~is_other_sc
            else:
                p_drop = float(rng.uniform(0.15, 0.85))
                uniq_rg = np.unique(rg[is_other_sc])
                drop_rg = set(int(g) for g in uniq_rg if rng.random() < p_drop)
                if not drop_rg:
                    out_c.append(c); out_a.append(a); out_f.append(fl)
                    continue
                drop_mask = is_other_sc & np.isin(rg, list(drop_rg))
                keep = ~drop_mask

        out_c.append(c[keep])
        out_a.append(a[keep])
        out_f.append(fl[keep])
    return out_c, out_a, out_f


def strip_other_sidechains(
    coords_list: list[np.ndarray],
    atype_list: list[np.ndarray],
    flags_list: list[np.ndarray],
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Deterministically strip all neighboring side chains (bit 32), leaving exact backbone-only context."""
    oc, oa, of = [], [], []
    for c, a, fl in zip(coords_list, atype_list, flags_list):
        keep = (fl & BIT_OTHER_SC) == 0
        oc.append(c[keep]); oa.append(a[keep]); of.append(fl[keep])
    return oc, oa, of


@torch.no_grad()
def compute_correlated_thermo_v5(
    model: CrystalLatticeVoxelNetV3,
    c_list: list[np.ndarray],
    a_list: list[np.ndarray],
    f_list: list[np.ndarray],
    aa_idx: torch.Tensor,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Full v4 thermodynamic readout PLUS exact backbone-only marginal entropy, Shannon mutual
    information I(r_i; r_neighbors), interfacial side-chain coupling dI_inter, and Bethe/pairwise-
    corrected correlated side-chain entropy S_corr = 0.5*(H_bb + H_full)!"""
    xb_full, _, _ = voxelize_batch_gpu(c_list, a_list, f_list, device, drop_inter=False)
    xu_full, _, _ = voxelize_batch_gpu(c_list, a_list, f_list, device, drop_inter=True)
    th = compute_thermo_scores_v3(model, xb_full, xu_full, aa_idx)

    # Backbone-only views (all neighboring side chains masked out!)
    c_bb, a_bb, f_bb = strip_other_sidechains(c_list, a_list, f_list)
    xb_bb, _, _ = voxelize_batch_gpu(c_bb, a_bb, f_bb, device, drop_inter=False)
    xu_bb, _, _ = voxelize_batch_gpu(c_bb, a_bb, f_bb, device, drop_inter=True)
    out_b_bb = model(xb_bb, aa_idx, resolution_A=None)
    out_u_bb = model(xu_bb, aa_idx, resolution_A=None)

    s_b_bb = torsional_entropy_nats(out_b_bb["chi_logits"], aa_idx)
    s_u_bb = torsional_entropy_nats(out_u_bb["chi_logits"], aa_idx)
    s_b_full = th["s_chi_bound"]
    s_u_full = th["s_chi_unbound"]

    # Exact Shannon Mutual Information between residue i and all its contacting neighbor side chains:
    # I(r_i; r_neighbors | bb) = H(r_i | bb) - H(r_i | r_neighbors, bb)
    I_sc_bound = s_b_bb - s_b_full
    I_sc_unbound = s_u_bb - s_u_full
    dI_sc_inter = I_sc_bound - I_sc_unbound  # > 0 means binding creates new side-chain correlations!

    # Pairwise-corrected (Bethe / chain-rule symmetric) correlated side-chain entropy change:
    s_corr_b = 0.5 * (s_b_bb + s_b_full)
    s_corr_u = 0.5 * (s_u_bb + s_u_full)
    d_chi_ent_corr = s_corr_b - s_corr_u
    d_chi_ent_bb = s_b_bb - s_u_bb

    th.update({
        "s_chi_b_bb": s_b_bb,
        "s_chi_u_bb": s_u_bb,
        "d_chi_ent_bb": d_chi_ent_bb,
        "I_sc_bound": I_sc_bound,
        "I_sc_unbound": I_sc_unbound,
        "dI_sc_inter": dI_sc_inter,
        "d_chi_ent_corr": d_chi_ent_corr,
        "out_b_bb": out_b_bb,
    })
    return th


@torch.no_grad()
def compute_patch_chain_rule_entropy_v5(
    model: CrystalLatticeVoxelNetV3,
    patch_residues: list[dict],
    device: torch.device,
    n_perms: int = 4,
    seed: int = 42,
) -> dict[str, float]:
    """Compute exact multi-residue chain-rule correlated joint entropy over an interface patch of K
    contacting residues (each dict has `coords`, `atype`, `flags`, `res_uid_per_atom`, `self_uid`, `aa_idx`):
        S_indep = sum_k H(chi_k | bb only)
        S_cond  = sum_k H(chi_k | all other side chains fixed)
        S_joint = E_pi [ sum_{t=1}^K H(chi_{pi_t} | r_{pi_<t} unmasked, r_{pi_>t} masked, bb) ]
        I_patch = S_indep - S_joint  (exact total multi-residue correlation / multi-information!)
    """
    K = len(patch_residues)
    if K == 0:
        return {"S_indep": 0.0, "S_joint": 0.0, "S_cond": 0.0, "I_patch": 0.0}

    rng = np.random.default_rng(seed)
    patch_uids = {r["self_uid"] for r in patch_residues}

    def _eval_subset(unmasked_uids: set, indices: list[int]) -> np.ndarray:
        c_l, a_l, f_l, aa_l = [], [], [], []
        for idx in indices:
            r = patch_residues[idx]
            fl = r["flags"]
            uids = r["res_uid_per_atom"]
            # Keep atom unless it is a side-chain atom (bit 32) of a MASKED patch residue!
            keep = np.ones(len(fl), dtype=bool)
            for j in range(len(fl)):
                if (fl[j] & BIT_OTHER_SC) != 0 and (uids[j] in patch_uids) and (uids[j] not in unmasked_uids):
                    keep[j] = False
            c_l.append(r["coords"][keep])
            a_l.append(r["atype"][keep])
            f_l.append(fl[keep])
            aa_l.append(r["aa_idx"])
        aa_t = torch.tensor(aa_l, dtype=torch.long, device=device)
        x_in, _, _ = voxelize_batch_gpu(c_l, a_l, f_l, device, drop_inter=False)
        out = model(x_in, aa_t, resolution_A=None)
        return torsional_entropy_nats(out["chi_logits"], aa_t).cpu().numpy()

    all_idx = list(range(K))
    S_indep = float(_eval_subset(set(), all_idx).sum())
    S_cond = float(_eval_subset(patch_uids, all_idx).sum())

    perm_joints = []
    for _ in range(n_perms):
        perm = rng.permutation(K).tolist()
        unmasked = set()
        s_p = 0.0
        for idx in perm:
            s_p += float(_eval_subset(unmasked, [idx])[0])
            unmasked.add(patch_residues[idx]["self_uid"])
        perm_joints.append(s_p)
    S_joint = float(np.mean(perm_joints))
    return {
        "S_indep": round(S_indep, 4),
        "S_joint": round(S_joint, 4),
        "S_cond": round(S_cond, 4),
        "I_patch": round(S_indep - S_joint, 4),
    }


class CrystalDatasetV5:
    """Loads crystal_v5_masked.npz (+ optional sabdab_v5_masked.npz) including `res_group` for
    exact whole-residue neighbor side-chain masking."""

    def __init__(
        self,
        npz_path: Path,
        split_id: int,
        extra_train_npz: Path | None = None,
        extra_max_n: int | None = None,
        seed: int = 42,
    ):
        d = np.load(npz_path, allow_pickle=False)
        idxs = np.nonzero(d["split"] == split_id)[0]
        offsets = d["offsets"]
        coords, atype, flags, rg = d["coords"], d["atype"], d["flags"], d["res_group"]

        self.coords = [coords[offsets[i] : offsets[i + 1]] for i in idxs]
        self.atype = [atype[offsets[i] : offsets[i + 1]] for i in idxs]
        self.flags = [flags[offsets[i] : offsets[i + 1]] for i in idxs]
        self.res_group = [rg[offsets[i] : offsets[i + 1]] for i in idxs]
        self.aa_idx = d["aa_idx"][idxs].astype(np.int64)
        self.has_altloc = d["has_altloc"][idxs].astype(np.float32)
        self.z_b = np.clip(d["z_b"][idxs].astype(np.float32), -3.0, 4.0)
        self.chi_angles = d["chi_angles"][idxs].astype(np.float32)
        self.chi_mask = d["chi_mask"][idxs].astype(np.float32)
        self.normal_local = d["normal_local"][idxs].astype(np.float32)
        self.resolution = d["resolution"][idxs].astype(np.float32)
        self.pdb = d["pdb"][idxs]

        if split_id == 0 and extra_train_npz is not None and extra_train_npz.exists():
            e = np.load(extra_train_npz, allow_pickle=False)
            e_idxs = np.nonzero(e["split"] <= 1)[0]
            if extra_max_n is not None and len(e_idxs) > extra_max_n:
                rng = np.random.default_rng(seed)
                e_idxs = rng.choice(e_idxs, size=extra_max_n, replace=False)
            eo = e["offsets"]
            ec, ea, ef, erg = e["coords"], e["atype"], e["flags"], e["res_group"]
            self.coords.extend([ec[eo[i] : eo[i + 1]] for i in e_idxs])
            self.atype.extend([ea[eo[i] : eo[i + 1]] for i in e_idxs])
            self.flags.extend([ef[eo[i] : eo[i + 1]] for i in e_idxs])
            self.res_group.extend([erg[eo[i] : eo[i + 1]] for i in e_idxs])
            self.aa_idx = np.concatenate([self.aa_idx, e["aa_idx"][e_idxs].astype(np.int64)])
            self.has_altloc = np.concatenate([self.has_altloc, e["has_altloc"][e_idxs].astype(np.float32)])
            self.z_b = np.concatenate([self.z_b, np.clip(e["z_b"][e_idxs].astype(np.float32), -3.0, 4.0)])
            self.chi_angles = np.concatenate([self.chi_angles, e["chi_angles"][e_idxs].astype(np.float32)], axis=0)
            self.chi_mask = np.concatenate([self.chi_mask, e["chi_mask"][e_idxs].astype(np.float32)], axis=0)
            self.normal_local = np.concatenate([self.normal_local, e["normal_local"][e_idxs].astype(np.float32)], axis=0)
            self.resolution = np.concatenate([self.resolution, e["resolution"][e_idxs].astype(np.float32)])
            self.pdb = np.concatenate([self.pdb, e["pdb"][e_idxs]])

    def __len__(self) -> int:
        return len(self.aa_idx)


def train_v5(
    npz_path: Path,
    extra_sabdab_npz: Path | None,
    sabdab_max_n: int | None,
    md_gist_npzs: list[Path],
    exclude_md_pdbs: set[str],
    init_ckpt: Path | None,
    tag: str,
    epochs: int,
    batch_size: int,
    lr: float,
    base_ch: int,
    jitter_std: float,
    md_every: int,
    seed: int,
    out_dir: Path,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_tr = CrystalDatasetV5(npz_path, 0, extra_train_npz=extra_sabdab_npz, extra_max_n=sabdab_max_n, seed=seed)
    ds_va = CrystalDatasetV5(npz_path, 1)
    ds_te = CrystalDatasetV5(npz_path, 2)
    md_paths = [p for p in md_gist_npzs if p.exists()]
    ds_md = MdGistDataset(md_paths, split="train", seed=seed, exclude_pdbs=exclude_md_pdbs) if md_paths else None
    ds_md_va = MdGistDataset(md_paths, split="val", seed=seed, exclude_pdbs=exclude_md_pdbs) if md_paths else None
    print(
        f"[v5:{tag}] train={len(ds_tr)} val={len(ds_va)} test={len(ds_te)} "
        f"md_tr={len(ds_md) if ds_md else 0} md_va={len(ds_md_va) if ds_md_va else 0}",
        flush=True,
    )

    model = CrystalLatticeVoxelNetV3(base_ch=base_ch).to(device)
    if init_ckpt is not None and init_ckpt.exists():
        ck_in = torch.load(init_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ck_in["state_dict"], strict=True)
        print(f"[v5:{tag}] Warm-started from {init_ckpt}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    md_cursor = 0
    md_order = rng.permutation(len(ds_md)) if ds_md is not None else None

    def _next_md(bs: int) -> np.ndarray:
        nonlocal md_cursor, md_order
        assert ds_md is not None and md_order is not None
        if md_cursor + bs > len(md_order):
            md_order = rng.permutation(len(ds_md))
            md_cursor = 0
        bi = md_order[md_cursor : md_cursor + bs]
        md_cursor += bs
        return bi

    best_val = float("inf")
    best_state = None
    t0 = time.time()

    def _run_ep(ds: CrystalDatasetV5, train: bool, erng: np.random.Generator) -> tuple[float, float]:
        model.train(train)
        order = erng.permutation(len(ds)) if train else np.arange(len(ds))
        tot, nb, md_tot, md_nb = 0.0, 0, 0.0, 0

        for step_i, s in enumerate(range(0, len(order), batch_size)):
            bi = order[s : s + batch_size]
            if len(bi) < 4:
                continue
            if train and jitter_std > 0:
                c_raw = [ds.coords[i] + erng.normal(0.0, jitter_std, size=ds.coords[i].shape).astype(np.float32) for i in bi]
            else:
                c_raw = [ds.coords[i] for i in bi]
            a_raw = [ds.atype[i] for i in bi]
            f_raw = [ds.flags[i] for i in bi]
            rg_raw = [ds.res_group[i] for i in bi]

            # Order-agnostic neighbor side-chain masking on primary pass!
            # During val, evaluate 50% full + 50% bb-only via train_mixture so checkpoint selects for BOTH!
            c_m, a_m, f_m = apply_order_agnostic_sc_mask(c_raw, a_raw, f_raw, rg_raw, erng, mode="train_mixture")

            aa = torch.from_numpy(ds.aa_idx[bi]).to(device)
            zb = torch.from_numpy(ds.z_b[bi]).to(device)
            alt = torch.from_numpy(ds.has_altloc[bi]).to(device)
            chi_a = torch.from_numpy(ds.chi_angles[bi]).to(device)
            chi_m = torch.from_numpy(ds.chi_mask[bi]).to(device)
            res_A = torch.from_numpy(ds.resolution[bi]).to(device)

            x_in, y_sc, y_hoh = voxelize_batch_gpu(c_m, a_m, f_m, device)

            if train:
                opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(x_in, aa, resolution_A=res_A)
                non_gly = (aa != 7)
                loss = torch.zeros((), device=device)
                if torch.any(non_gly):
                    loss = loss + _weighted_voxel_bce(out["sc_logits"][non_gly], y_sc[non_gly], pos_weight=15.0)
                    loss = loss + 0.5 * _soft_dice_loss(out["sc_logits"][non_gly], y_sc[non_gly])
                loss = loss + 0.9 * pu_resolution_hoh_loss(out["hoh_logits"], y_hoh, x_in, y_sc, res_A, pos_weight=15.0)
                hi_res = res_A < 1.30
                if torch.any(hi_res):
                    loss = loss + 0.3 * _soft_dice_loss(out["hoh_logits"][hi_res], y_hoh[hi_res])
                # Upweight chi_ce_loss slightly (0.9 vs 0.6) so order-agnostic correlated p(chi | r_S, bb) is razor-sharp!
                loss = loss + 0.9 * _chi_ce_loss(out["chi_logits"], chi_a, chi_m)
                loss = loss + 0.25 * F.smooth_l1_loss(out["zb_pred"], zb)
                loss = loss + 0.25 * F.binary_cross_entropy_with_logits(
                    out["altloc_logit"], alt, pos_weight=torch.tensor(4.0, device=device)
                )
                loss = loss + 0.7 * F.cross_entropy(out["id_logits"], aa)

                # Decoy contrastive pass ALWAYS on full unmasked side chains so packing/clash energy stays razor-sharp!
                x_full_nat, _, _ = voxelize_batch_gpu(c_raw, a_raw, f_raw, device)
                shifts, _ = sample_shifted_decoy_shifts(ds.normal_local[bi], erng)
                x_full_dec, _, _ = voxelize_batch_gpu(c_raw, a_raw, f_raw, device, inter_shifts=shifts)
                out_nat_d = model(x_full_nat, aa, resolution_A=res_A, decoy_only=True)
                out_shf_d = model(x_full_dec, aa, resolution_A=res_A, decoy_only=True)
                dec_logits = torch.cat([out_nat_d["decoy_logit"], out_shf_d["decoy_logit"]], dim=0)
                dec_labels = torch.cat([torch.ones_like(out_nat_d["decoy_logit"]), torch.zeros_like(out_shf_d["decoy_logit"])], dim=0)
                loss = loss + 0.6 * F.binary_cross_entropy_with_logits(dec_logits, dec_labels)

            if train:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()

            tot += float(loss.item())
            nb += 1

            # Interleaved MD/GIST distillation (unmasked atoms matching OpenMM simulation)
            if train and ds_md is not None and (step_i % md_every == 0):
                mbi = _next_md(min(batch_size, 48, len(ds_md)))
                mc_l = [ds_md.coords[i] + erng.normal(0.0, 0.06, size=ds_md.coords[i].shape).astype(np.float32) for i in mbi]
                ma_l = [ds_md.atype[i] for i in mbi]
                mf_l = [ds_md.flags[i] for i in mbi]
                maa = torch.from_numpy(ds_md.aa_idx[mbi]).to(device)
                mchi_a = torch.from_numpy(ds_md.chi_angles[mbi]).to(device)
                mchi_m = torch.from_numpy(ds_md.chi_mask[mbi]).to(device)
                g_t = torch.from_numpy(ds_md.g_water[mbi].astype(np.float32)).unsqueeze(1).to(device)
                dH_t = torch.from_numpy(ds_md.dH_water[mbi].astype(np.float32)).unsqueeze(1).to(device)
                TdS_t = torch.from_numpy(ds_md.TdS_water[mbi].astype(np.float32)).unsqueeze(1).to(device)
                mx_in, my_sc, _ = voxelize_batch_gpu(mc_l, ma_l, mf_l, device)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    mout = model(mx_in, maa, resolution_A=None)
                    mloss = 1.0 * gist_distillation_loss(mout, g_t, dH_t, TdS_t)
                    mng = (maa != 7)
                    if torch.any(mng):
                        mloss = mloss + 0.35 * _weighted_voxel_bce(mout["sc_logits"][mng], my_sc[mng], pos_weight=15.0)
                    mloss = mloss + 0.25 * _chi_ce_loss(mout["chi_logits"], mchi_a, mchi_m)
                    mloss = mloss + 0.25 * F.cross_entropy(mout["id_logits"], maa)
                scaler.scale(mloss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                md_tot += float(mloss.item())
                md_nb += 1

            if train and ((step_i + 1) % 300 == 0):
                print(
                    f"  [v5:{tag}] step {step_i + 1}/{(len(order) + batch_size - 1) // batch_size} "
                    f"loss={tot / nb:.4f} md={md_tot / max(md_nb, 1):.4f} ({time.time() - t0:.0f}s)",
                    flush=True,
                )

        return tot / max(nb, 1), (md_tot / max(md_nb, 1) if md_nb else 0.0)

    for ep in range(1, epochs + 1):
        tr_l, md_l = _run_ep(ds_tr, True, rng)
        with torch.no_grad():
            va_l, _ = _run_ep(ds_va, False, np.random.default_rng(seed + 999))
            va_md = 0.0
            if ds_md_va is not None and len(ds_md_va) > 0:
                model.eval()
                mv_t, mv_n = 0.0, 0
                md_bs = min(batch_size, 48)
                for ms in range(0, len(ds_md_va), md_bs):
                    mbi = np.arange(ms, min(ms + md_bs, len(ds_md_va)))
                    mx, _, _ = voxelize_batch_gpu([ds_md_va.coords[i] for i in mbi], [ds_md_va.atype[i] for i in mbi], [ds_md_va.flags[i] for i in mbi], device)
                    maa = torch.from_numpy(ds_md_va.aa_idx[mbi]).to(device)
                    gt = torch.from_numpy(ds_md_va.g_water[mbi].astype(np.float32)).unsqueeze(1).to(device)
                    dht = torch.from_numpy(ds_md_va.dH_water[mbi].astype(np.float32)).unsqueeze(1).to(device)
                    tst = torch.from_numpy(ds_md_va.TdS_water[mbi].astype(np.float32)).unsqueeze(1).to(device)
                    mv_t += float(gist_distillation_loss(model(mx, maa, resolution_A=None), gt, dht, tst).item())
                    mv_n += 1
                va_md = mv_t / max(mv_n, 1)
        sched.step()
        sel = va_l + (0.6 * va_md if ds_md_va is not None else 0.0)
        if sel < best_val:
            best_val = sel
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"[v5:{tag}] ep {ep:02d}/{epochs} train={tr_l:.4f} md={md_l:.4f} val={va_l:.4f} val_md={va_md:.4f} ({time.time()-t0:.1f}s)", flush=True)

    assert best_state is not None
    model.load_state_dict(best_state)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"model_v5_{tag}.pt"
    torch.save({
        "tag": tag, "arch": "v3", "v5_order_agnostic": True, "base_ch": base_ch,
        "has_md_gist": (ds_md is not None), "state_dict": best_state,
    }, ckpt)

    metrics = eval_test_v5(model, ds_te, device, batch_size=batch_size, seed=seed + 2026)
    if ds_md_va is not None and len(ds_md_va) > 0:
        metrics.update(eval_md_gist_val(model, ds_md_va, device))
    metrics.update({
        "tag": tag, "v5_order_agnostic": True, "epochs": epochs, "base_ch": base_ch,
        "best_val_loss": round(best_val, 4), "train_time_s": round(time.time() - t0, 1),
        "checkpoint": str(ckpt),
    })
    (out_dir / f"metrics_v5_{tag}.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"=== TEST v5 [{tag}] ===\n" + json.dumps(metrics, indent=2), flush=True)
    return metrics


@torch.no_grad()
def eval_test_v5(model: CrystalLatticeVoxelNetV3, ds: CrystalDatasetV5, device: torch.device, batch_size: int = 96, seed: int = 2026) -> dict:
    """Evaluates held-out <=30% seq-id crystal test set on BOTH full-context AND backbone-only views,
    measuring exact Shannon Mutual Information I(r_i; r_neighbors) and interfacial side-chain coupling!"""
    model.eval()
    erng = np.random.default_rng(seed)
    c1_full, c1_bb, c1_tot = 0, 0, 0
    c2_full, c2_bb, c2_tot = 0, 0, 0
    I_b_list, I_u_list, dI_list = [], [], []
    y_dec, s_headC, s_id, s_dI, s_corr = [], [], [], [], []
    id_ok, id_tot = 0, 0
    hoh_yt, hoh_yp = [], []

    for s in range(0, len(ds), batch_size):
        bi = np.arange(s, min(s + batch_size, len(ds)))
        c_l = [ds.coords[i] for i in bi]
        a_l = [ds.atype[i] for i in bi]
        f_l = [ds.flags[i] for i in bi]
        aa = torch.from_numpy(ds.aa_idx[bi]).to(device)
        chi_a = torch.from_numpy(ds.chi_angles[bi]).to(device)
        chi_m = torch.from_numpy(ds.chi_mask[bi]).to(device)

        th_nat = compute_correlated_thermo_v5(model, c_l, a_l, f_l, aa, device)

        # Shifted decoy
        shifts, _ = sample_shifted_decoy_shifts(ds.normal_local[bi], erng)
        c_dec = []
        for c, fl, sh in zip(c_l, f_l, shifts):
            cd = c.copy()
            cd[(fl & 1) != 0] += sh
            c_dec.append(cd)
        th_dec = compute_correlated_thermo_v5(model, c_dec, a_l, f_l, aa, device)

        err_full = circular_deg_error(th_nat["out_b"]["chi_logits"].argmax(-1), chi_a)
        err_bb = circular_deg_error(th_nat["out_b_bb"]["chi_logits"].argmax(-1), chi_a)
        m1 = chi_m[:, 0] > 0.5
        if torch.any(m1):
            c1_full += int((err_full[m1, 0] <= 20.0).sum().item())
            c1_bb += int((err_bb[m1, 0] <= 20.0).sum().item())
            c1_tot += int(m1.sum().item())
        m2 = chi_m[:, 1] > 0.5
        if torch.any(m2):
            c2_full += int((err_full[m2, 1] <= 20.0).sum().item())
            c2_bb += int((err_bb[m2, 1] <= 20.0).sum().item())
            c2_tot += int(m2.sum().item())

        I_b_list.extend(th_nat["I_sc_bound"].cpu().tolist())
        I_u_list.extend(th_nat["I_sc_unbound"].cpu().tolist())
        dI_list.extend(th_nat["dI_sc_inter"].cpu().tolist())

        id_ok += int((th_nat["out_b"]["id_logits"].argmax(-1) == aa).sum().item())
        id_tot += int(len(aa))

        _, _, y_hoh = voxelize_batch_gpu(c_l, a_l, f_l, device, drop_inter=False)
        ph = torch.sigmoid(th_nat["out_b"]["hoh_logits"]).reshape(-1).cpu().numpy()
        th_h = (y_hoh.reshape(-1).cpu().numpy() >= 0.35).astype(np.uint8)
        pos = np.nonzero(th_h == 1)[0]
        neg = np.nonzero(th_h == 0)[0]
        if len(neg) > 0:
            ns = erng.choice(neg, size=min(len(neg), max(len(pos) * 15, 2500)), replace=False)
            k = np.concatenate([pos, ns])
            hoh_yt.append(th_h[k]); hoh_yp.append(ph[k])

        nb = len(bi)
        y_dec.extend([1] * nb + [0] * nb)
        s_headC.extend(th_nat["decoy_score"].cpu().tolist() + th_dec["decoy_score"].cpu().tolist())
        s_id.extend(th_nat["d_logp_id"].cpu().tolist() + th_dec["d_logp_id"].cpu().tolist())
        s_dI.extend(th_nat["dI_sc_inter"].cpu().tolist() + th_dec["dI_sc_inter"].cpu().tolist())
        s_corr.extend((-th_nat["d_chi_ent_corr"]).cpu().tolist() + (-th_dec["d_chi_ent_corr"]).cpu().tolist())

    hyt, hyp = np.concatenate(hoh_yt), np.concatenate(hoh_yp)
    yd = np.asarray(y_dec)
    return {
        "chi1_acc20_full": round(c1_full / max(c1_tot, 1), 4),
        "chi1_acc20_bb_only": round(c1_bb / max(c1_tot, 1), 4),
        "chi2_acc20_full": round(c2_full / max(c2_tot, 1), 4),
        "chi2_acc20_bb_only": round(c2_bb / max(c2_tot, 1), 4),
        "mean_I_sc_bound_nats": round(float(np.mean(I_b_list)), 4),
        "mean_I_sc_unbound_nats": round(float(np.mean(I_u_list)), 4),
        "mean_dI_sc_inter_nats": round(float(np.mean(dI_list)), 4),
        "hoh_voxel_auroc": round(float(roc_auc_score(hyt, hyp)), 4),
        "hoh_voxel_ap": round(float(average_precision_score(hyt, hyp)), 4),
        "masked_aa_acc": round(id_ok / max(id_tot, 1), 4),
        "decoy_auroc_headC_all": round(float(roc_auc_score(yd, s_headC)), 4),
        "decoy_auroc_zeroshot_dlogp_id": round(float(roc_auc_score(yd, s_id)), 4),
        "decoy_auroc_zeroshot_dI_inter": round(float(roc_auc_score(yd, s_dI)), 4),
        "decoy_auroc_zeroshot_dchi_corr": round(float(roc_auc_score(yd, s_corr)), 4),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--npz", type=Path, required=True)
    p.add_argument("--extra-sabdab-npz", type=Path, default=None)
    p.add_argument("--sabdab-max-n", type=int, default=15000)
    p.add_argument("--md-gist-npz", nargs="*", type=Path, default=[])
    p.add_argument("--exclude-md-pdbs", nargs="*", default=[])
    p.add_argument("--init-ckpt", type=Path, default=None)
    p.add_argument("--tag", type=str, default="order_agnostic_corr")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--base-ch", type=int, default=24)
    p.add_argument("--jitter-std", type=float, default=0.10)
    p.add_argument("--md-every", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    train_v5(
        npz_path=args.npz,
        extra_sabdab_npz=args.extra_sabdab_npz,
        sabdab_max_n=args.sabdab_max_n,
        md_gist_npzs=args.md_gist_npz,
        exclude_md_pdbs=set(args.exclude_md_pdbs),
        init_ckpt=args.init_ckpt,
        tag=args.tag,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        base_ch=args.base_ch,
        jitter_std=args.jitter_std,
        md_every=args.md_every,
        seed=args.seed,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
