#!/usr/bin/env python3
"""3D Local-Frame Voxel U-Net for Crystal-Lattice Side-Chain Packing, Explicit Water (HOH),
Conformational/Solvent Entropy, Masked Identity, and Contrastive Shifted-Decoy Energy.

All models share the exact same 3D ResUNet encoder on a 24x24x24 voxel grid spanning [-8, +8] A
centered at ideal CB (dx = 0.667 A). Input channels contain ONLY protein heavy atoms (5 intra +
5 inter = 10 channels; target side chain ALWAYS masked out; HOH NEVER given as input so the model
works at inference time on structures without crystallographic waters).

Ablation modes:
  - sc_dry:       Head A side-chain density only (no HOH, no identity, no decoy)
  - sc_water:     Head A side-chain + explicit HOH occupancy + B-factor/altloc entropy
  - id_only:      Head B masked AA identity only (chemical complementarity)
  - joint_thermo: Head A (side-chain + HOH + B-factor/altloc) + Head B (identity) + Head C (decoy)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score


GRID_SIZE = 24
BOX_HALF = 8.0
VOXEL_SIZE = (2.0 * BOX_HALF) / GRID_SIZE  # 0.6667 A


def _make_grid_centers(device: torch.device) -> torch.Tensor:
    lin = torch.linspace(-BOX_HALF + 0.5 * VOXEL_SIZE, BOX_HALF - 0.5 * VOXEL_SIZE, GRID_SIZE, device=device)
    gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
    return torch.stack([gx, gy, gz], dim=-1)  # (G, G, G, 3)


def voxelize_batch_gpu(
    coords_list: list[np.ndarray],
    atype_list: list[np.ndarray],
    flags_list: list[np.ndarray],
    device: torch.device,
    sigma: float = 0.60,
    water_sigma: float = 0.70,
    drop_inter: bool = False,
    inter_shifts: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast GPU Gaussian voxelization for a batch of local atomic environments.

    Returns:
      x_in:       (B, 10, G, G, G) input protein heavy atoms (0..4 intra sans target sc, 5..9 inter)
      y_sc:       (B, 5, G, G, G)  target masked side-chain heavy-atom occupancy in [0, 1]
      y_hoh:      (B, 1, G, G, G)  target crystallographic HOH oxygen occupancy in [0, 1]
    """
    B = len(coords_list)
    G = GRID_SIZE
    x_in = torch.zeros((B, 10, G, G, G), dtype=torch.float32, device=device)
    y_sc = torch.zeros((B, 5, G, G, G), dtype=torch.float32, device=device)
    y_hoh = torch.zeros((B, 1, G, G, G), dtype=torch.float32, device=device)

    # Concatenate all atoms with batch indices for fully vectorized scatter on GPU
    all_c, all_b, all_ch, all_kind = [], [], [], []
    # kind: 0=x_in, 1=y_sc, 2=y_hoh
    for bi in range(B):
        c = coords_list[bi]
        t = atype_list[bi]
        fl = flags_list[bi]
        if len(c) == 0:
            continue
        c = c.copy()
        is_inter = (fl & 1) != 0
        is_target_sc = (fl & 2) != 0
        is_water = (fl & 8) != 0

        if inter_shifts is not None:
            c[is_inter] += inter_shifts[bi]

        # Clip to slightly inside box for clean Gaussian stamping
        in_box = np.all(np.abs(c) <= (BOX_HALF + 0.5), axis=1)

        # 1. Input intra protein atoms (not inter, not water, NOT target side chain)
        m_intra = in_box & (~is_inter) & (~is_water) & (~is_target_sc) & (t < 5)
        if np.any(m_intra):
            n = int(np.sum(m_intra))
            all_c.append(c[m_intra])
            all_b.append(np.full(n, bi, dtype=np.int64))
            all_ch.append(t[m_intra].astype(np.int64))
            all_kind.append(np.zeros(n, dtype=np.int64))

        # 2. Input inter protein atoms
        if not drop_inter:
            m_inter = in_box & is_inter & (~is_water) & (t < 5)
            if np.any(m_inter):
                n = int(np.sum(m_inter))
                all_c.append(c[m_inter])
                all_b.append(np.full(n, bi, dtype=np.int64))
                all_ch.append((t[m_inter] + 5).astype(np.int64))
                all_kind.append(np.zeros(n, dtype=np.int64))

        # 3. Target side-chain atoms
        m_sc = in_box & is_target_sc & (t < 5)
        if np.any(m_sc):
            n = int(np.sum(m_sc))
            all_c.append(c[m_sc])
            all_b.append(np.full(n, bi, dtype=np.int64))
            all_ch.append(t[m_sc].astype(np.int64))
            all_kind.append(np.ones(n, dtype=np.int64))

        # 4. Target HOH waters
        m_w = in_box & is_water
        if np.any(m_w):
            n = int(np.sum(m_w))
            all_c.append(c[m_w])
            all_b.append(np.full(n, bi, dtype=np.int64))
            all_ch.append(np.zeros(n, dtype=np.int64))
            all_kind.append(np.full(n, 2, dtype=np.int64))

    if not all_c:
        return x_in, y_sc, y_hoh

    coords_t = torch.from_numpy(np.concatenate(all_c, axis=0)).to(device=device, dtype=torch.float32)
    b_t = torch.from_numpy(np.concatenate(all_b, axis=0)).to(device=device)
    ch_t = torch.from_numpy(np.concatenate(all_ch, axis=0)).to(device=device)
    kind_t = torch.from_numpy(np.concatenate(all_kind, axis=0)).to(device=device)

    # Stamp a 3x3x3 Gaussian neighborhood around each atom's nearest voxel
    # Continuous voxel index in [0, G-1]
    v_cont = (coords_t + BOX_HALF) / VOXEL_SIZE - 0.5
    v_ctr = torch.round(v_cont).to(torch.int64)

    offs = torch.tensor([-1, 0, 1], device=device, dtype=torch.int64)
    ox, oy, oz = torch.meshgrid(offs, offs, offs, indexing="ij")
    rel = torch.stack([ox.reshape(-1), oy.reshape(-1), oz.reshape(-1)], dim=-1)  # (27, 3)

    # Compute positions of 27 neighbor voxels for every atom: (N, 27, 3)
    v_idx = v_ctr[:, None, :] + rel[None, :, :]
    valid = (
        (v_idx[..., 0] >= 0) & (v_idx[..., 0] < G)
        & (v_idx[..., 1] >= 0) & (v_idx[..., 1] < G)
        & (v_idx[..., 2] >= 0) & (v_idx[..., 2] < G)
    )
    # Physical squared distance in Angstroms^2
    diff_A = (v_idx.to(torch.float32) - v_cont[:, None, :]) * VOXEL_SIZE
    d2 = (diff_A ** 2).sum(dim=-1)  # (N, 27)

    sig = torch.where(kind_t == 2, water_sigma, sigma)[:, None]
    w = torch.exp(-0.5 * d2 / (sig ** 2)) * valid.to(torch.float32)

    def _scatter_into(target: torch.Tensor, mask_kind: torch.Tensor) -> None:
        if not torch.any(mask_kind):
            return
        idx = torch.nonzero(mask_kind, as_tuple=False).squeeze(-1)
        vi = v_idx[idx].clamp(0, G - 1)  # (M, 27, 3)
        wm = w[idx]  # (M, 27)
        bm = b_t[idx][:, None].expand(-1, 27)
        cm = ch_t[idx][:, None].expand(-1, 27)
        flat_idx = (((bm * target.shape[1] + cm) * G + vi[..., 0]) * G + vi[..., 1]) * G + vi[..., 2]
        target.view(-1).scatter_add_(0, flat_idx.reshape(-1), wm.reshape(-1))

    _scatter_into(x_in, kind_t == 0)
    _scatter_into(y_sc, kind_t == 1)
    _scatter_into(y_hoh, kind_t == 2)

    # Smooth saturation into [0, 1] (1 - exp(-sum)) preserves additivity without exceeding 1
    x_in = 1.0 - torch.exp(-x_in)
    y_sc = 1.0 - torch.exp(-y_sc)
    y_hoh = 1.0 - torch.exp(-y_hoh)
    return x_in, y_sc, y_hoh


def sample_shifted_decoy_shifts(normals_local: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Generate rigid-body shifted-lattice decoy translation vectors for partner atoms.
    Half are tangential slides (3.0-6.5 A perpendicular to contact normal, mimicking 1-2 bp DNA shifts);
    half are steric-clash / perturbed shifts (-1.5 to -2.8 A inward along normal + 0-2 A jitter).
    Returns (shifts [B, 3], decoy_type [B] where 0=tangential_slide, 1=clash).
    """
    B = len(normals_local)
    shifts = np.zeros((B, 3), dtype=np.float32)
    dtype = np.zeros((B,), dtype=np.int64)
    for i in range(B):
        n = normals_local[i].astype(np.float64)
        n_norm = np.linalg.norm(n)
        n = n / n_norm if n_norm > 1e-6 else np.array([0.0, 0.0, 1.0])
        # Construct orthonormal tangent basis (t1, t2)
        ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        t1 = np.cross(n, ref)
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(n, t1)
        ang = rng.uniform(0.0, 2.0 * math.pi)
        tang = math.cos(ang) * t1 + math.sin(ang) * t2
        if rng.random() < 0.65:
            # Tangential slide along interface plane (hardest, most realistic TF-sliding negative)
            mag = rng.uniform(3.0, 6.5)
            n_jit = rng.uniform(-0.3, 0.8)
            shifts[i] = (mag * tang + n_jit * n).astype(np.float32)
            dtype[i] = 0
        else:
            # Inward steric collision + small tangential jitter
            inward = -rng.uniform(1.5, 2.8)
            mag = rng.uniform(0.0, 2.0)
            shifts[i] = (inward * n + mag * tang).astype(np.float32)
            dtype[i] = 1
    return shifts, dtype


class ResBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, groups: int = 8):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class CrystalLatticeVoxelNet(nn.Module):
    """Shared 3D ResUNet encoder with strictly leakage-free multi-task thermodynamic heads:
      - Head B (identity):   branches from UNCONDITIONED encoder (zero AA leakage!)
      - Head C (decoy):      branches from UNCONDITIONED encoder + AA embedding (scores native vs shifted)
      - Head A (side-chain + HOH + B-factor/altloc): decoder conditioned on target AA via FiLM
    """

    def __init__(self, base_ch: int = 24, aa_dim: int = 32):
        super().__init__()
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4  # 24, 48, 96

        # Unconditioned Encoder (24 -> 12 -> 6)
        self.enc1 = ResBlock3D(10, c1)
        self.down1 = nn.Conv3d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc2 = ResBlock3D(c2, c2)
        self.down2 = nn.Conv3d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False)
        self.bottleneck = ResBlock3D(c3, c3)

        # Head B: Masked AA Identity (strictly unconditioned on AA!)
        self.id_head = nn.Sequential(
            nn.Linear(c3 * 2, c3),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(c3, 20),
        )

        # AA embedding for Head A (decoder) & Head C (decoy energy)
        self.aa_emb = nn.Embedding(20, aa_dim)
        self.film_b = nn.Linear(aa_dim, c3 * 2)
        self.film_2 = nn.Linear(aa_dim, c2 * 2)
        self.film_1 = nn.Linear(aa_dim, c1 * 2)

        # Head C: Contrastive native vs. shifted-lattice decoy logit (higher = more native/favorable)
        self.decoy_head = nn.Sequential(
            nn.Linear(c3 * 2 + aa_dim, c3),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(c3, 1),
        )

        # Head A: Conditioned Decoder (6 -> 12 -> 24)
        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ResBlock3D(c2 * 2, c2)
        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ResBlock3D(c1 * 2, c1)

        self.sc_out = nn.Conv3d(c1, 5, kernel_size=1)    # masked target side-chain density
        self.hoh_out = nn.Conv3d(c1, 1, kernel_size=1)   # crystallographic HOH occupancy
        self.entropy_head = nn.Sequential(
            nn.Linear(c3 * 2 + aa_dim, c2),
            nn.SiLU(),
            nn.Linear(c2, 2),  # [z_B_pred, altloc_logit]
        )

    @staticmethod
    def _apply_film(feat: torch.Tensor, gamma_beta: torch.Tensor) -> torch.Tensor:
        g, b = gamma_beta.chunk(2, dim=-1)
        g = g[:, :, None, None, None]
        b = b[:, :, None, None, None]
        return feat * (1.0 + g) + b

    def _pool_bottleneck(self, b: torch.Tensor) -> torch.Tensor:
        # Concatenate global mean and center 2x2x2 mean (centered directly at ideal CB!)
        g_mean = b.mean(dim=(2, 3, 4))
        c_mean = b[:, :, 2:4, 2:4, 2:4].mean(dim=(2, 3, 4))
        return torch.cat([g_mean, c_mean], dim=-1)

    def forward(self, x_in: torch.Tensor, aa_idx: torch.Tensor) -> dict[str, torch.Tensor]:
        e1 = self.enc1(x_in)           # (B, c1, 24, 24, 24)
        e2 = self.enc2(self.down1(e1)) # (B, c2, 12, 12, 12)
        bn = self.bottleneck(self.down2(e2))  # (B, c3, 6, 6, 6)

        pooled = self._pool_bottleneck(bn)
        id_logits = self.id_head(pooled)  # Strictly unconditioned on aa_idx!

        emb = self.aa_emb(aa_idx)
        decoy_logit = self.decoy_head(torch.cat([pooled, emb], dim=-1)).squeeze(-1)
        ent_out = self.entropy_head(torch.cat([pooled, emb], dim=-1))
        zb_pred = ent_out[:, 0]
        altloc_logit = ent_out[:, 1]

        bn_c = self._apply_film(bn, self.film_b(emb))
        d2 = self.dec2(torch.cat([self.up2(bn_c), self._apply_film(e2, self.film_2(emb))], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), self._apply_film(e1, self.film_1(emb))], dim=1))

        sc_logits = self.sc_out(d1)
        hoh_logits = self.hoh_out(d1)
        return {
            "sc_logits": sc_logits,
            "hoh_logits": hoh_logits,
            "id_logits": id_logits,
            "decoy_logit": decoy_logit,
            "zb_pred": zb_pred,
            "altloc_logit": altloc_logit,
        }


def sidechain_spatial_entropy(sc_logits: torch.Tensor) -> torch.Tensor:
    """Compute spatial Shannon entropy (in nats) of predicted side-chain density over the 24^3 grid,
    averaged across the 5 heavy-atom channels. Lower entropy = tighter rotamer confinement."""
    B, C, G1, G2, G3 = sc_logits.shape
    flat = sc_logits.reshape(B, C, -1)
    log_p = F.log_softmax(flat, dim=-1)
    p = log_p.exp()
    H = -(p * log_p).sum(dim=-1)  # (B, C)
    # Weight channels by total predicted occupancy so empty atom types (e.g. S for non-Cys/Met) don't dominate
    occ = torch.sigmoid(flat).sum(dim=-1) + 1e-4  # (B, C)
    return (H * occ).sum(dim=-1) / occ.sum(dim=-1)


def compute_thermo_scores(
    model: CrystalLatticeVoxelNet,
    x_bound: torch.Tensor,
    x_unbound: torch.Tensor,
    aa_idx: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute physically decomposed bound-vs-unbound interface thermodynamic terms for a batch:
      - d_logp_id:      log p(a_i | bound) - log p(a_i | unbound)  [chemical complementarity, higher = better]
      - d_sc_entropy:   H_sc(bound) - H_sc(unbound)                [conformational entropy delta, <0 = ordered]
      - d_hoh_displace: sum_v p_hoh(unbound) * occ_inter(v)        [displaced surface hydration water -> +S_solv]
      - d_hoh_bridge:   sum_v max(0, p_hoh(bound) - p_hoh(unbound))[newly immobilized bridging water -> -H, -S_solv]
      - decoy_score:    Head C native-compatibility logit          [higher = more favorable]
      - zb_bound:       predicted bound normalized B-factor
      - altloc_prob:    predicted bound altloc probability
    """
    out_b = model(x_bound, aa_idx)
    out_u = model(x_unbound, aa_idx)

    lp_b = F.log_softmax(out_b["id_logits"], dim=-1).gather(1, aa_idx[:, None]).squeeze(1)
    lp_u = F.log_softmax(out_u["id_logits"], dim=-1).gather(1, aa_idx[:, None]).squeeze(1)
    d_logp_id = lp_b - lp_u

    h_b = sidechain_spatial_entropy(out_b["sc_logits"])
    h_u = sidechain_spatial_entropy(out_u["sc_logits"])
    d_sc_entropy = h_b - h_u

    p_hoh_b = torch.sigmoid(out_b["hoh_logits"])  # (B, 1, G, G, G)
    p_hoh_u = torch.sigmoid(out_u["hoh_logits"])
    inter_occ = x_bound[:, 5:10].max(dim=1, keepdim=True).values  # partner heavy-atom occupancy in [0, 1]
    d_hoh_displace = (p_hoh_u * inter_occ).sum(dim=(1, 2, 3, 4))
    d_hoh_bridge = F.relu(p_hoh_b - p_hoh_u).sum(dim=(1, 2, 3, 4))

    return {
        "d_logp_id": d_logp_id,
        "d_sc_entropy": d_sc_entropy,
        "d_hoh_displace": d_hoh_displace,
        "d_hoh_bridge": d_hoh_bridge,
        "decoy_score": out_b["decoy_logit"],
        "zb_bound": out_b["zb_pred"],
        "altloc_prob": torch.sigmoid(out_b["altloc_logit"]),
        "out_b": out_b,
        "out_u": out_u,
    }


def _weighted_voxel_bce(logits: torch.Tensor, target: torch.Tensor, pos_weight: float = 12.0) -> torch.Tensor:
    """Numerically stable weighted BCE for sparse 3D occupancy grids (continuous targets in [0, 1])."""
    pw = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)


def _soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(2, 3, 4))
    denom = p.sum(dim=(2, 3, 4)) + target.sum(dim=(2, 3, 4))
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


class CrystalContactDataset:
    def __init__(self, npz_path: Path, split_id: int):
        d = np.load(npz_path, allow_pickle=False)
        mask = d["split"] == split_id
        idxs = np.nonzero(mask)[0]
        offsets = d["offsets"]
        coords = d["coords"]
        atype = d["atype"]
        flags = d["flags"]

        self.coords = [coords[offsets[i] : offsets[i + 1]] for i in idxs]
        self.atype = [atype[offsets[i] : offsets[i + 1]] for i in idxs]
        self.flags = [flags[offsets[i] : offsets[i + 1]] for i in idxs]
        self.aa_idx = d["aa_idx"][idxs].astype(np.int64)
        self.has_altloc = d["has_altloc"][idxs].astype(np.float32)
        self.z_b = np.clip(d["z_b"][idxs].astype(np.float32), -3.0, 4.0)
        self.normal_local = d["normal_local"][idxs].astype(np.float32)
        self.pdb = d["pdb"][idxs]

    def __len__(self) -> int:
        return len(self.aa_idx)


def train_and_eval(
    npz_path: Path,
    mode: str,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    out_dir: Path,
    base_ch: int = 24,
) -> dict:
    assert mode in ("sc_dry", "sc_water", "id_only", "joint_thermo")
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_train = CrystalContactDataset(npz_path, split_id=0)
    ds_val = CrystalContactDataset(npz_path, split_id=1)
    ds_test = CrystalContactDataset(npz_path, split_id=2)

    model = CrystalLatticeVoxelNet(base_ch=base_ch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    use_sc = mode in ("sc_dry", "sc_water", "joint_thermo")
    use_water = mode in ("sc_water", "joint_thermo")
    use_id = mode in ("id_only", "joint_thermo")
    use_decoy = mode == "joint_thermo"

    best_val_loss = float("inf")
    best_state = None
    t0 = time.time()

    def _run_epoch(ds: CrystalContactDataset, train: bool, eval_rng: np.random.Generator) -> dict:
        model.train(train)
        order = eval_rng.permutation(len(ds)) if train else np.arange(len(ds))
        tot_loss = 0.0
        n_batches = 0
        for s in range(0, len(order), batch_size):
            bi = order[s : s + batch_size]
            if len(bi) < 4:
                continue
            c_l = [ds.coords[i] for i in bi]
            a_l = [ds.atype[i] for i in bi]
            f_l = [ds.flags[i] for i in bi]
            aa = torch.from_numpy(ds.aa_idx[bi]).to(device)
            zb = torch.from_numpy(ds.z_b[bi]).to(device)
            alt = torch.from_numpy(ds.has_altloc[bi]).to(device)

            x_in, y_sc, y_hoh = voxelize_batch_gpu(c_l, a_l, f_l, device)

            if train:
                opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(x_in, aa)
                loss = torch.zeros((), device=device)
                if use_sc:
                    # Only score side-chain loss on non-GLY residues (GLY has no side-chain heavy atoms)
                    non_gly = (aa != 7)
                    if torch.any(non_gly):
                        loss = loss + _weighted_voxel_bce(out["sc_logits"][non_gly], y_sc[non_gly], pos_weight=15.0)
                        loss = loss + 0.5 * _soft_dice_loss(out["sc_logits"][non_gly], y_sc[non_gly])
                if use_water:
                    loss = loss + 0.8 * _weighted_voxel_bce(out["hoh_logits"], y_hoh, pos_weight=15.0)
                    loss = loss + 0.3 * _soft_dice_loss(out["hoh_logits"], y_hoh)
                    loss = loss + 0.25 * F.smooth_l1_loss(out["zb_pred"], zb)
                    loss = loss + 0.25 * F.binary_cross_entropy_with_logits(
                        out["altloc_logit"], alt, pos_weight=torch.tensor(4.0, device=device)
                    )
                if use_id:
                    loss = loss + 0.7 * F.cross_entropy(out["id_logits"], aa)
                if use_decoy:
                    shifts, _ = sample_shifted_decoy_shifts(ds.normal_local[bi], eval_rng)
                    x_dec, _, _ = voxelize_batch_gpu(c_l, a_l, f_l, device, inter_shifts=shifts)
                    out_dec = model(x_dec, aa)
                    dec_logits = torch.cat([out["decoy_logit"], out_dec["decoy_logit"]], dim=0)
                    dec_labels = torch.cat([torch.ones_like(out["decoy_logit"]), torch.zeros_like(out_dec["decoy_logit"])], dim=0)
                    loss = loss + 0.6 * F.binary_cross_entropy_with_logits(dec_logits, dec_labels)

            if train:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()

            tot_loss += float(loss.item())
            n_batches += 1
        return {"loss": tot_loss / max(n_batches, 1)}

    for ep in range(1, epochs + 1):
        tr = _run_epoch(ds_train, train=True, eval_rng=rng)
        with torch.no_grad():
            va = _run_epoch(ds_val, train=False, eval_rng=np.random.default_rng(seed + 999))
        sched.step()
        if va["loss"] < best_val_loss:
            best_val_loss = va["loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"[{mode}] ep {ep:02d}/{epochs} train_loss={tr['loss']:.4f} val_loss={va['loss']:.4f} ({time.time()-t0:.1f}s)", flush=True)

    assert best_state is not None
    model.load_state_dict(best_state)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"model_{mode}.pt"
    torch.save({"mode": mode, "base_ch": base_ch, "state_dict": best_state}, ckpt_path)

    # Comprehensive evaluation on held-out TEST split (unseen <=30% seq-id PDBs)
    metrics = evaluate_test_split(model, ds_test, device, batch_size=batch_size, seed=seed + 2026)
    metrics["mode"] = mode
    metrics["epochs"] = epochs
    metrics["best_val_loss"] = best_val_loss
    metrics["train_time_s"] = round(time.time() - t0, 2)
    metrics["n_train"] = len(ds_train)
    metrics["n_val"] = len(ds_val)
    metrics["n_test"] = len(ds_test)
    metrics["checkpoint"] = str(ckpt_path)
    (out_dir / f"metrics_{mode}.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


@torch.no_grad()
def evaluate_test_split(
    model: CrystalLatticeVoxelNet,
    ds: CrystalContactDataset,
    device: torch.device,
    batch_size: int = 64,
    seed: int = 2026,
) -> dict:
    model.eval()
    eval_rng = np.random.default_rng(seed)

    sc_dice_list, sc_dice_unbound_list = [], []
    sc_nll_native, sc_nll_decoy = [], []
    hoh_y_true, hoh_y_pred = [], []
    id_correct, id_total = 0, 0
    zb_true, zb_pred = [], []
    alt_true, alt_prob = [], []

    # Decoy discrimination (native vs. shifted-lattice decoy, split by tangential slide vs. clash)
    dec_labels_all, dec_types_all = [], []
    score_headC, score_dlogp_id, score_dsc_ent, score_sc_ll, score_hoh_disp, score_hoh_bridge = [], [], [], [], [], []

    for s in range(0, len(ds), batch_size):
        bi = np.arange(s, min(s + batch_size, len(ds)))
        c_l = [ds.coords[i] for i in bi]
        a_l = [ds.atype[i] for i in bi]
        f_l = [ds.flags[i] for i in bi]
        aa = torch.from_numpy(ds.aa_idx[bi]).to(device)

        x_b, y_sc, y_hoh = voxelize_batch_gpu(c_l, a_l, f_l, device, drop_inter=False)
        x_u, _, _ = voxelize_batch_gpu(c_l, a_l, f_l, device, drop_inter=True)

        shifts, dtypes = sample_shifted_decoy_shifts(ds.normal_local[bi], eval_rng)
        x_d, _, _ = voxelize_batch_gpu(c_l, a_l, f_l, device, inter_shifts=shifts)

        th_nat = compute_thermo_scores(model, x_b, x_u, aa)
        th_dec = compute_thermo_scores(model, x_d, x_u, aa)

        # 1. Side-chain packing Dice (non-GLY) bound vs. unbound (proves partner atoms help pack side chain!)
        non_gly = (aa != 7)
        if torch.any(non_gly):
            pb = torch.sigmoid(th_nat["out_b"]["sc_logits"][non_gly])
            pu = torch.sigmoid(th_nat["out_u"]["sc_logits"][non_gly])
            yt = y_sc[non_gly]
            dice_b = (2.0 * (pb * yt).sum(dim=(1, 2, 3, 4)) + 1e-4) / (pb.sum(dim=(1, 2, 3, 4)) + yt.sum(dim=(1, 2, 3, 4)) + 1e-4)
            dice_u = (2.0 * (pu * yt).sum(dim=(1, 2, 3, 4)) + 1e-4) / (pu.sum(dim=(1, 2, 3, 4)) + yt.sum(dim=(1, 2, 3, 4)) + 1e-4)
            sc_dice_list.extend(dice_b.cpu().tolist())
            sc_dice_unbound_list.extend(dice_u.cpu().tolist())

        # Per-residue side-chain match score (negative BCE against true side-chain under native vs decoy)
        # Note: at test time on an unknown pose we don't know true sc, so also record self-consistency / Head A entropy!
        sc_bce_nat = F.binary_cross_entropy_with_logits(th_nat["out_b"]["sc_logits"], y_sc, reduction="none").mean(dim=(1, 2, 3, 4))
        sc_bce_dec = F.binary_cross_entropy_with_logits(th_dec["out_b"]["sc_logits"], y_sc, reduction="none").mean(dim=(1, 2, 3, 4))
        sc_nll_native.extend((-sc_bce_nat).cpu().tolist())
        sc_nll_decoy.extend((-sc_bce_dec).cpu().tolist())

        # 2. HOH water site recovery (subsample voxels cleanly for exact AUROC/AP without OOM)
        p_hoh = torch.sigmoid(th_nat["out_b"]["hoh_logits"]).reshape(-1).cpu().numpy()
        t_hoh = (y_hoh.reshape(-1).cpu().numpy() >= 0.35).astype(np.uint8)
        # Keep all positive voxels + 5% random negatives for unbiased fast AUROC/AP estimation
        pos_idx = np.nonzero(t_hoh == 1)[0]
        neg_idx = np.nonzero(t_hoh == 0)[0]
        if len(neg_idx) > 0:
            neg_sub = eval_rng.choice(neg_idx, size=min(len(neg_idx), max(len(pos_idx) * 20, 4000)), replace=False)
            keep = np.concatenate([pos_idx, neg_sub])
            hoh_y_true.append(t_hoh[keep])
            hoh_y_pred.append(p_hoh[keep])

        # 3. Masked AA identity accuracy
        preds = th_nat["out_b"]["id_logits"].argmax(dim=-1)
        id_correct += int((preds == aa).sum().item())
        id_total += int(len(aa))

        # 4. Disorder / entropy targets
        zb_true.extend(ds.z_b[bi].tolist())
        zb_pred.extend(th_nat["zb_bound"].cpu().tolist())
        alt_true.extend(ds.has_altloc[bi].tolist())
        alt_prob.extend(th_nat["altloc_prob"].cpu().tolist())

        # 5. Native vs. decoy scores
        n_b = len(bi)
        dec_labels_all.extend([1] * n_b + [0] * n_b)
        dec_types_all.extend([-1] * n_b + dtypes.tolist())
        score_headC.extend(th_nat["decoy_score"].cpu().tolist() + th_dec["decoy_score"].cpu().tolist())
        score_dlogp_id.extend(th_nat["d_logp_id"].cpu().tolist() + th_dec["d_logp_id"].cpu().tolist())
        # Lower conformational entropy (more negative d_sc_entropy) means tighter packing
        score_dsc_ent.extend((-th_nat["d_sc_entropy"]).cpu().tolist() + (-th_dec["d_sc_entropy"]).cpu().tolist())
        score_sc_ll.extend((-sc_bce_nat).cpu().tolist() + (-sc_bce_dec).cpu().tolist())
        score_hoh_disp.extend(th_nat["d_hoh_displace"].cpu().tolist() + th_dec["d_hoh_displace"].cpu().tolist())
        score_hoh_bridge.extend(th_nat["d_hoh_bridge"].cpu().tolist() + th_dec["d_hoh_bridge"].cpu().tolist())

    hoh_yt = np.concatenate(hoh_y_true) if hoh_y_true else np.array([0, 1])
    hoh_yp = np.concatenate(hoh_y_pred) if hoh_y_pred else np.array([0.5, 0.5])
    hoh_auroc = float(roc_auc_score(hoh_yt, hoh_yp)) if len(np.unique(hoh_yt)) > 1 else float("nan")
    hoh_ap = float(average_precision_score(hoh_yt, hoh_yp)) if len(np.unique(hoh_yt)) > 1 else float("nan")

    zb_r = float(np.corrcoef(zb_true, zb_pred)[0, 1]) if np.std(zb_pred) > 1e-6 else 0.0
    alt_auroc = float(roc_auc_score(alt_true, alt_prob)) if len(np.unique(alt_true)) > 1 else float("nan")

    y_dec = np.asarray(dec_labels_all)
    t_dec = np.asarray(dec_types_all)
    slide_mask = (t_dec == -1) | (t_dec == 0)
    clash_mask = (t_dec == -1) | (t_dec == 1)

    def _auc(scores: list[float], mask: np.ndarray | None = None) -> float:
        arr = np.asarray(scores)
        if mask is not None:
            return float(roc_auc_score(y_dec[mask], arr[mask]))
        return float(roc_auc_score(y_dec, arr))

    return {
        "sc_dice_bound": float(np.mean(sc_dice_list)),
        "sc_dice_unbound": float(np.mean(sc_dice_unbound_list)),
        "sc_dice_partner_gain": float(np.mean(sc_dice_list) - np.mean(sc_dice_unbound_list)),
        "hoh_voxel_auroc": hoh_auroc,
        "hoh_voxel_ap": hoh_ap,
        "masked_aa_acc": id_correct / max(id_total, 1),
        "zb_pearson_r": zb_r,
        "altloc_auroc": alt_auroc,
        "decoy_auroc_headC_all": _auc(score_headC),
        "decoy_auroc_headC_slide": _auc(score_headC, slide_mask),
        "decoy_auroc_headC_clash": _auc(score_headC, clash_mask),
        "decoy_auroc_zeroshot_dlogp_id_all": _auc(score_dlogp_id),
        "decoy_auroc_zeroshot_dlogp_id_slide": _auc(score_dlogp_id, slide_mask),
        "decoy_auroc_zeroshot_dsc_ent_all": _auc(score_dsc_ent),
        "decoy_auroc_zeroshot_sc_match_all": _auc(score_sc_ll),
        "decoy_auroc_zeroshot_sc_match_slide": _auc(score_sc_ll, slide_mask),
        "decoy_auroc_zeroshot_hoh_bridge": _auc(score_hoh_bridge),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--npz", type=Path, required=True)
    p.add_argument("--modes", nargs="+", default=["sc_dry", "sc_water", "id_only", "joint_thermo"])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--base-ch", type=int, default=24)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    all_metrics = {}
    for mode in args.modes:
        m = train_and_eval(
            npz_path=args.npz,
            mode=mode,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            out_dir=args.out_dir,
            base_ch=args.base_ch,
        )
        all_metrics[mode] = m
        print(f"=== TEST [{mode}] ===\n" + json.dumps(m, indent=2), flush=True)

    (args.out_dir / "ablation_summary.json").write_text(json.dumps(all_metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
