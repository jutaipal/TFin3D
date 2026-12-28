#!/usr/bin/env python3
"""Crystal-Lattice 3D Voxel Model v2:
Upgrades v1 with:
  1. Explicit 36-bin side-chain torsional rotamer head p(chi1..chi4) (10-deg bins, masked by chi_mask)
     -> computes exact atom-count-independent torsional conformational entropy:
        dS_conf = sum_k [H(chi_k | bound) - H(chi_k | unbound)] in nats (RDE-PPI style),
        plus chi1 / chi2 angular recovery accuracy within 20 degrees!
  2. Coordinate-jitter data augmentation (+/- 0.10 A Gaussian) during training to reduce overfitting.
  3. Clean support for scaled 2,000-PDB crystal lattices + optional balanced SAbDab sampling.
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

from voxel_lattice_model import (
    BOX_HALF,
    GRID_SIZE,
    VOXEL_SIZE,
    ResBlock3D,
    _soft_dice_loss,
    _weighted_voxel_bce,
    sample_shifted_decoy_shifts,
    voxelize_batch_gpu,
)

N_CHI_BINS = 36  # 10-degree bins over [-pi, pi)
# Number of canonical chi angles per AA in AA20 order:
# ALA, ARG, ASN, ASP, CYS, GLN, GLU, GLY, HIS, ILE, LEU, LYS, MET, PHE, PRO, SER, THR, TRP, TYR, VAL
AA_N_CHI = [0, 4, 2, 2, 1, 3, 3, 0, 2, 2, 2, 4, 3, 2, 2, 1, 1, 2, 2, 1]


def angles_to_bins(angles: torch.Tensor) -> torch.Tensor:
    """Map radians in [-pi, pi] to integer bin indices in [0, N_CHI_BINS - 1]."""
    norm = (angles + math.pi) / (2.0 * math.pi)
    bins = torch.floor(norm * N_CHI_BINS).to(torch.long) % N_CHI_BINS
    return bins


def circular_deg_error(pred_bins: torch.Tensor, true_angles: torch.Tensor) -> torch.Tensor:
    """Circular absolute angular error in degrees between bin centers and true radians."""
    pred_rad = ((pred_bins.to(torch.float32) + 0.5) / N_CHI_BINS) * (2.0 * math.pi) - math.pi
    diff = torch.atan2(torch.sin(pred_rad - true_angles), torch.cos(pred_rad - true_angles))
    return torch.abs(diff) * (180.0 / math.pi)


class CrystalLatticeVoxelNetV2(nn.Module):
    def __init__(self, base_ch: int = 24, aa_dim: int = 32):
        super().__init__()
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4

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
            nn.Dropout(0.20),
            nn.Linear(c3, 20),
        )

        # AA embedding for conditioned heads
        self.aa_emb = nn.Embedding(20, aa_dim)
        self.film_b = nn.Linear(aa_dim, c3 * 2)
        self.film_2 = nn.Linear(aa_dim, c2 * 2)
        self.film_1 = nn.Linear(aa_dim, c1 * 2)

        # Head C: Contrastive native vs. shifted-lattice decoy logit
        self.decoy_head = nn.Sequential(
            nn.Linear(c3 * 2 + aa_dim, c3),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(c3, 1),
        )

        # Head A-chi: Explicit 36-bin torsional rotamer head p(chi1..chi4) -> exact conformational entropy!
        self.chi_head = nn.Sequential(
            nn.Linear(c3 * 2 + aa_dim, c3 * 2),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(c3 * 2, 4 * N_CHI_BINS),
        )

        # Head A-disorder: normalized B-factor + altloc probability
        self.entropy_head = nn.Sequential(
            nn.Linear(c3 * 2 + aa_dim, c2),
            nn.SiLU(),
            nn.Linear(c2, 2),
        )

        # Head A-voxel: Conditioned Decoder (6 -> 12 -> 24) for side-chain density + HOH water density
        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ResBlock3D(c2 * 2, c2)
        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ResBlock3D(c1 * 2, c1)

        self.sc_out = nn.Conv3d(c1, 5, kernel_size=1)
        self.hoh_out = nn.Conv3d(c1, 1, kernel_size=1)

    @staticmethod
    def _apply_film(feat: torch.Tensor, gamma_beta: torch.Tensor) -> torch.Tensor:
        g, b = gamma_beta.chunk(2, dim=-1)
        return feat * (1.0 + g[:, :, None, None, None]) + b[:, :, None, None, None]

    def _pool_bottleneck(self, b: torch.Tensor) -> torch.Tensor:
        g_mean = b.mean(dim=(2, 3, 4))
        c_mean = b[:, :, 2:4, 2:4, 2:4].mean(dim=(2, 3, 4))
        return torch.cat([g_mean, c_mean], dim=-1)

    def forward(self, x_in: torch.Tensor, aa_idx: torch.Tensor) -> dict[str, torch.Tensor]:
        e1 = self.enc1(x_in)
        e2 = self.enc2(self.down1(e1))
        bn = self.bottleneck(self.down2(e2))

        pooled = self._pool_bottleneck(bn)
        id_logits = self.id_head(pooled)  # Strictly unconditioned on aa_idx

        emb = self.aa_emb(aa_idx)
        cond = torch.cat([pooled, emb], dim=-1)
        decoy_logit = self.decoy_head(cond).squeeze(-1)
        chi_logits = self.chi_head(cond).view(-1, 4, N_CHI_BINS)
        ent_out = self.entropy_head(cond)

        bn_c = self._apply_film(bn, self.film_b(emb))
        d2 = self.dec2(torch.cat([self.up2(bn_c), self._apply_film(e2, self.film_2(emb))], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), self._apply_film(e1, self.film_1(emb))], dim=1))

        return {
            "sc_logits": self.sc_out(d1),
            "hoh_logits": self.hoh_out(d1),
            "id_logits": id_logits,
            "decoy_logit": decoy_logit,
            "chi_logits": chi_logits,
            "zb_pred": ent_out[:, 0],
            "altloc_logit": ent_out[:, 1],
        }


def torsional_entropy_nats(chi_logits: torch.Tensor, aa_idx: torch.Tensor) -> torch.Tensor:
    """Exact total side-chain torsional Shannon entropy (in nats) summed over valid chi_1..chi_n(aa).
    Strictly 0 for ALA/GLY, sums 1..4 torsions for all other residues."""
    n_chi = torch.tensor(AA_N_CHI, device=aa_idx.device, dtype=torch.long)[aa_idx]  # (B,)
    k_idx = torch.arange(4, device=aa_idx.device)[None, :]  # (1, 4)
    mask = (k_idx < n_chi[:, None]).to(chi_logits.dtype)  # (B, 4)
    log_p = F.log_softmax(chi_logits, dim=-1)
    p = log_p.exp()
    H_per_chi = -(p * log_p).sum(dim=-1)  # (B, 4)
    return (H_per_chi * mask).sum(dim=-1)  # (B,)


def compute_thermo_scores_v2(
    model: CrystalLatticeVoxelNetV2,
    x_bound: torch.Tensor,
    x_unbound: torch.Tensor,
    aa_idx: torch.Tensor,
) -> dict[str, torch.Tensor]:
    out_b = model(x_bound, aa_idx)
    out_u = model(x_unbound, aa_idx)

    lp_b = F.log_softmax(out_b["id_logits"], dim=-1).gather(1, aa_idx[:, None]).squeeze(1)
    lp_u = F.log_softmax(out_u["id_logits"], dim=-1).gather(1, aa_idx[:, None]).squeeze(1)
    d_logp_id = lp_b - lp_u

    # Exact torsional conformational entropy change: H_bound - H_unbound (< 0 = ordering penalty upon binding)
    s_chi_b = torsional_entropy_nats(out_b["chi_logits"], aa_idx)
    s_chi_u = torsional_entropy_nats(out_u["chi_logits"], aa_idx)
    d_chi_entropy = s_chi_b - s_chi_u

    p_hoh_b = torch.sigmoid(out_b["hoh_logits"])
    p_hoh_u = torch.sigmoid(out_u["hoh_logits"])
    inter_occ = x_bound[:, 5:10].max(dim=1, keepdim=True).values
    d_hoh_displace = (p_hoh_u * inter_occ).sum(dim=(1, 2, 3, 4))
    d_hoh_bridge = F.relu(p_hoh_b - p_hoh_u).sum(dim=(1, 2, 3, 4))

    return {
        "d_logp_id": d_logp_id,
        "d_chi_entropy": d_chi_entropy,
        "s_chi_bound": s_chi_b,
        "s_chi_unbound": s_chi_u,
        "d_hoh_displace": d_hoh_displace,
        "d_hoh_bridge": d_hoh_bridge,
        "decoy_score": out_b["decoy_logit"],
        "zb_bound": out_b["zb_pred"],
        "altloc_prob": torch.sigmoid(out_b["altloc_logit"]),
        "out_b": out_b,
        "out_u": out_u,
    }


class CrystalDatasetV2:
    def __init__(self, npz_path: Path, split_id: int, extra_train_npz: Path | None = None, extra_max_n: int | None = None, seed: int = 42):
        d = np.load(npz_path, allow_pickle=False)
        mask = d["split"] == split_id
        idxs = np.nonzero(mask)[0]
        offsets = d["offsets"]
        coords, atype, flags = d["coords"], d["atype"], d["flags"]

        self.coords = [coords[offsets[i] : offsets[i + 1]] for i in idxs]
        self.atype = [atype[offsets[i] : offsets[i + 1]] for i in idxs]
        self.flags = [flags[offsets[i] : offsets[i + 1]] for i in idxs]
        self.aa_idx = d["aa_idx"][idxs].astype(np.int64)
        self.has_altloc = d["has_altloc"][idxs].astype(np.float32)
        self.z_b = np.clip(d["z_b"][idxs].astype(np.float32), -3.0, 4.0)
        self.chi_angles = d["chi_angles"][idxs].astype(np.float32)
        self.chi_mask = d["chi_mask"][idxs].astype(np.float32)
        self.normal_local = d["normal_local"][idxs].astype(np.float32)
        self.pdb = d["pdb"][idxs]

        # Optionally append balanced SAbDab training residues (only for split_id == 0!)
        if split_id == 0 and extra_train_npz is not None:
            e = np.load(extra_train_npz, allow_pickle=False)
            e_idxs = np.nonzero(e["split"] <= 1)[0]
            if extra_max_n is not None and len(e_idxs) > extra_max_n:
                rng = np.random.default_rng(seed)
                e_idxs = rng.choice(e_idxs, size=extra_max_n, replace=False)
            eo = e["offsets"]
            ec, ea, ef = e["coords"], e["atype"], e["flags"]
            self.coords.extend([ec[eo[i] : eo[i + 1]] for i in e_idxs])
            self.atype.extend([ea[eo[i] : eo[i + 1]] for i in e_idxs])
            self.flags.extend([ef[eo[i] : eo[i + 1]] for i in e_idxs])
            self.aa_idx = np.concatenate([self.aa_idx, e["aa_idx"][e_idxs].astype(np.int64)])
            self.has_altloc = np.concatenate([self.has_altloc, e["has_altloc"][e_idxs].astype(np.float32)])
            self.z_b = np.concatenate([self.z_b, np.clip(e["z_b"][e_idxs].astype(np.float32), -3.0, 4.0)])
            self.chi_angles = np.concatenate([self.chi_angles, e["chi_angles"][e_idxs].astype(np.float32)], axis=0)
            self.chi_mask = np.concatenate([self.chi_mask, e["chi_mask"][e_idxs].astype(np.float32)], axis=0)
            self.normal_local = np.concatenate([self.normal_local, e["normal_local"][e_idxs].astype(np.float32)], axis=0)
            self.pdb = np.concatenate([self.pdb, e["pdb"][e_idxs]])

    def __len__(self) -> int:
        return len(self.aa_idx)


def _chi_ce_loss(chi_logits: torch.Tensor, chi_angles: torch.Tensor, chi_mask: torch.Tensor) -> torch.Tensor:
    bins = angles_to_bins(chi_angles)  # (B, 4)
    # Soft circular label smoothing (0.15 across adjacent +/-10 deg bins) for smooth angular densities!
    B, K, C = chi_logits.shape
    log_p = F.log_softmax(chi_logits, dim=-1)
    nll_c = -log_p.gather(-1, bins[..., None]).squeeze(-1)
    nll_l = -log_p.gather(-1, ((bins - 1) % C)[..., None]).squeeze(-1)
    nll_r = -log_p.gather(-1, ((bins + 1) % C)[..., None]).squeeze(-1)
    loss_elem = 0.80 * nll_c + 0.10 * nll_l + 0.10 * nll_r
    denom = chi_mask.sum().clamp_min(1.0)
    return (loss_elem * chi_mask).sum() / denom


def train_v2(
    npz_path: Path,
    extra_sabdab_npz: Path | None,
    sabdab_max_n: int | None,
    tag: str,
    epochs: int,
    batch_size: int,
    lr: float,
    base_ch: int,
    jitter_std: float,
    seed: int,
    out_dir: Path,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_tr = CrystalDatasetV2(npz_path, 0, extra_train_npz=extra_sabdab_npz, extra_max_n=sabdab_max_n, seed=seed)
    ds_va = CrystalDatasetV2(npz_path, 1)
    ds_te = CrystalDatasetV2(npz_path, 2)
    print(f"[{tag}] train={len(ds_tr)} val={len(ds_va)} test={len(ds_te)} base_ch={base_ch} jitter={jitter_std}", flush=True)

    model = CrystalLatticeVoxelNetV2(base_ch=base_ch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val = float("inf")
    best_state = None
    t0 = time.time()

    def _run_ep(ds: CrystalDatasetV2, train: bool, erng: np.random.Generator) -> float:
        model.train(train)
        order = erng.permutation(len(ds)) if train else np.arange(len(ds))
        tot, nb = 0.0, 0
        for s in range(0, len(order), batch_size):
            bi = order[s : s + batch_size]
            if len(bi) < 4:
                continue
            if train and jitter_std > 0:
                c_l = [ds.coords[i] + erng.normal(0.0, jitter_std, size=ds.coords[i].shape).astype(np.float32) for i in bi]
            else:
                c_l = [ds.coords[i] for i in bi]
            a_l = [ds.atype[i] for i in bi]
            f_l = [ds.flags[i] for i in bi]
            aa = torch.from_numpy(ds.aa_idx[bi]).to(device)
            zb = torch.from_numpy(ds.z_b[bi]).to(device)
            alt = torch.from_numpy(ds.has_altloc[bi]).to(device)
            chi_a = torch.from_numpy(ds.chi_angles[bi]).to(device)
            chi_m = torch.from_numpy(ds.chi_mask[bi]).to(device)

            x_in, y_sc, y_hoh = voxelize_batch_gpu(c_l, a_l, f_l, device)

            if train:
                opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(x_in, aa)
                non_gly = (aa != 7)
                loss = torch.zeros((), device=device)
                if torch.any(non_gly):
                    loss = loss + _weighted_voxel_bce(out["sc_logits"][non_gly], y_sc[non_gly], pos_weight=15.0)
                    loss = loss + 0.5 * _soft_dice_loss(out["sc_logits"][non_gly], y_sc[non_gly])
                loss = loss + 0.8 * _weighted_voxel_bce(out["hoh_logits"], y_hoh, pos_weight=15.0)
                loss = loss + 0.3 * _soft_dice_loss(out["hoh_logits"], y_hoh)
                loss = loss + 0.6 * _chi_ce_loss(out["chi_logits"], chi_a, chi_m)
                loss = loss + 0.25 * F.smooth_l1_loss(out["zb_pred"], zb)
                loss = loss + 0.25 * F.binary_cross_entropy_with_logits(
                    out["altloc_logit"], alt, pos_weight=torch.tensor(4.0, device=device)
                )
                loss = loss + 0.7 * F.cross_entropy(out["id_logits"], aa)

                # Contrastive native vs. shifted-lattice decoy
                shifts, _ = sample_shifted_decoy_shifts(ds.normal_local[bi], erng)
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

            tot += float(loss.item())
            nb += 1
        return tot / max(nb, 1)

    for ep in range(1, epochs + 1):
        tr_l = _run_ep(ds_tr, True, rng)
        with torch.no_grad():
            va_l = _run_ep(ds_va, False, np.random.default_rng(seed + 999))
        sched.step()
        if va_l < best_val:
            best_val = va_l
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 2 == 0 or ep == epochs:
            print(f"[{tag}] ep {ep:02d}/{epochs} train={tr_l:.4f} val={va_l:.4f} ({time.time()-t0:.1f}s)", flush=True)

    assert best_state is not None
    model.load_state_dict(best_state)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"model_v2_{tag}.pt"
    torch.save({"tag": tag, "base_ch": base_ch, "state_dict": best_state}, ckpt)

    metrics = eval_test_v2(model, ds_te, device, batch_size=batch_size, seed=seed + 2026)
    metrics.update({
        "tag": tag, "epochs": epochs, "base_ch": base_ch, "best_val_loss": best_val,
        "train_time_s": round(time.time() - t0, 1),
        "n_train": len(ds_tr), "n_val": len(ds_va), "n_test": len(ds_te),
        "checkpoint": str(ckpt),
    })
    (out_dir / f"metrics_v2_{tag}.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"=== TEST v2 [{tag}] ===\n" + json.dumps(metrics, indent=2), flush=True)
    return metrics


@torch.no_grad()
def eval_test_v2(model: CrystalLatticeVoxelNetV2, ds: CrystalDatasetV2, device: torch.device, batch_size: int = 96, seed: int = 2026) -> dict:
    model.eval()
    erng = np.random.default_rng(seed)
    sc_b_l, sc_u_l = [], []
    chi1_b_ok, chi1_u_ok, chi1_tot = 0, 0, 0
    chi2_b_ok, chi2_u_ok, chi2_tot = 0, 0, 0
    dchi_ent_nat, dchi_ent_dec = [], []
    hoh_yt, hoh_yp = [], []
    id_ok, id_tot = 0, 0
    zb_t, zb_p, alt_t, alt_p = [], [], [], []
    y_dec, t_dec, s_headC, s_id, s_chi_ent = [], [], [], [], []

    for s in range(0, len(ds), batch_size):
        bi = np.arange(s, min(s + batch_size, len(ds)))
        c_l = [ds.coords[i] for i in bi]
        a_l = [ds.atype[i] for i in bi]
        f_l = [ds.flags[i] for i in bi]
        aa = torch.from_numpy(ds.aa_idx[bi]).to(device)
        chi_a = torch.from_numpy(ds.chi_angles[bi]).to(device)
        chi_m = torch.from_numpy(ds.chi_mask[bi]).to(device)

        x_b, y_sc, y_hoh = voxelize_batch_gpu(c_l, a_l, f_l, device, drop_inter=False)
        x_u, _, _ = voxelize_batch_gpu(c_l, a_l, f_l, device, drop_inter=True)
        shifts, dtypes = sample_shifted_decoy_shifts(ds.normal_local[bi], erng)
        x_d, _, _ = voxelize_batch_gpu(c_l, a_l, f_l, device, inter_shifts=shifts)

        th_b = compute_thermo_scores_v2(model, x_b, x_u, aa)
        th_d = compute_thermo_scores_v2(model, x_d, x_u, aa)

        # Side-chain Dice
        ng = (aa != 7)
        if torch.any(ng):
            pb = torch.sigmoid(th_b["out_b"]["sc_logits"][ng])
            pu = torch.sigmoid(th_b["out_u"]["sc_logits"][ng])
            yt = y_sc[ng]
            sc_b_l.extend(((2 * (pb * yt).sum((1, 2, 3, 4)) + 1e-4) / (pb.sum((1, 2, 3, 4)) + yt.sum((1, 2, 3, 4)) + 1e-4)).cpu().tolist())
            sc_u_l.extend(((2 * (pu * yt).sum((1, 2, 3, 4)) + 1e-4) / (pu.sum((1, 2, 3, 4)) + yt.sum((1, 2, 3, 4)) + 1e-4)).cpu().tolist())

        # Chi1 & Chi2 accuracy (< 20 deg) bound vs unbound!
        pbins_b = th_b["out_b"]["chi_logits"].argmax(dim=-1)
        pbins_u = th_b["out_u"]["chi_logits"].argmax(dim=-1)
        err_b = circular_deg_error(pbins_b, chi_a)
        err_u = circular_deg_error(pbins_u, chi_a)
        m1 = chi_m[:, 0] > 0.5
        if torch.any(m1):
            chi1_b_ok += int((err_b[m1, 0] <= 20.0).sum().item())
            chi1_u_ok += int((err_u[m1, 0] <= 20.0).sum().item())
            chi1_tot += int(m1.sum().item())
        m2 = chi_m[:, 1] > 0.5
        if torch.any(m2):
            chi2_b_ok += int((err_b[m2, 1] <= 20.0).sum().item())
            chi2_u_ok += int((err_u[m2, 1] <= 20.0).sum().item())
            chi2_tot += int(m2.sum().item())

        # HOH
        ph = torch.sigmoid(th_b["out_b"]["hoh_logits"]).reshape(-1).cpu().numpy()
        th = (y_hoh.reshape(-1).cpu().numpy() >= 0.35).astype(np.uint8)
        pos = np.nonzero(th == 1)[0]
        neg = np.nonzero(th == 0)[0]
        if len(neg) > 0:
            ns = erng.choice(neg, size=min(len(neg), max(len(pos) * 15, 3000)), replace=False)
            k = np.concatenate([pos, ns])
            hoh_yt.append(th[k])
            hoh_yp.append(ph[k])

        id_ok += int((th_b["out_b"]["id_logits"].argmax(dim=-1) == aa).sum().item())
        id_tot += int(len(aa))
        zb_t.extend(ds.z_b[bi].tolist())
        zb_p.extend(th_b["zb_bound"].cpu().tolist())
        alt_t.extend(ds.has_altloc[bi].tolist())
        alt_p.extend(th_b["altloc_prob"].cpu().tolist())

        nb = len(bi)
        y_dec.extend([1] * nb + [0] * nb)
        t_dec.extend([-1] * nb + dtypes.tolist())
        s_headC.extend(th_b["decoy_score"].cpu().tolist() + th_d["decoy_score"].cpu().tolist())
        s_id.extend(th_b["d_logp_id"].cpu().tolist() + th_d["d_logp_id"].cpu().tolist())
        s_chi_ent.extend((-th_b["d_chi_entropy"]).cpu().tolist() + (-th_d["d_chi_entropy"]).cpu().tolist())
        dchi_ent_nat.extend(th_b["d_chi_entropy"].cpu().tolist())
        dchi_ent_dec.extend(th_d["d_chi_entropy"].cpu().tolist())

    hyt, hyp = np.concatenate(hoh_yt), np.concatenate(hoh_yp)
    yd, td = np.asarray(y_dec), np.asarray(t_dec)
    slide = (td == -1) | (td == 0)
    clash = (td == -1) | (td == 1)

    return {
        "sc_dice_bound": round(float(np.mean(sc_b_l)), 4),
        "sc_dice_unbound": round(float(np.mean(sc_u_l)), 4),
        "chi1_acc20_bound": round(chi1_b_ok / max(chi1_tot, 1), 4),
        "chi1_acc20_unbound": round(chi1_u_ok / max(chi1_tot, 1), 4),
        "chi2_acc20_bound": round(chi2_b_ok / max(chi2_tot, 1), 4),
        "chi2_acc20_unbound": round(chi2_u_ok / max(chi2_tot, 1), 4),
        "mean_d_chi_entropy_native_nats": round(float(np.mean(dchi_ent_nat)), 4),
        "mean_d_chi_entropy_decoy_nats": round(float(np.mean(dchi_ent_dec)), 4),
        "hoh_voxel_auroc": round(float(roc_auc_score(hyt, hyp)), 4),
        "hoh_voxel_ap": round(float(average_precision_score(hyt, hyp)), 4),
        "masked_aa_acc": round(id_ok / max(id_tot, 1), 4),
        "zb_pearson_r": round(float(np.corrcoef(zb_t, zb_p)[0, 1]), 4),
        "altloc_auroc": round(float(roc_auc_score(alt_t, alt_p)), 4),
        "decoy_auroc_headC_all": round(float(roc_auc_score(yd, s_headC)), 4),
        "decoy_auroc_headC_slide": round(float(roc_auc_score(yd[slide], np.asarray(s_headC)[slide])), 4),
        "decoy_auroc_headC_clash": round(float(roc_auc_score(yd[clash], np.asarray(s_headC)[clash])), 4),
        "decoy_auroc_zeroshot_dlogp_id_all": round(float(roc_auc_score(yd, s_id)), 4),
        "decoy_auroc_zeroshot_dlogp_id_slide": round(float(roc_auc_score(yd[slide], np.asarray(s_id)[slide])), 4),
        "decoy_auroc_zeroshot_dchi_ent_all": round(float(roc_auc_score(yd, s_chi_ent)), 4),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--npz", type=Path, required=True)
    p.add_argument("--extra-sabdab-npz", type=Path, default=None)
    p.add_argument("--sabdab-max-n", type=int, default=None)
    p.add_argument("--tag", type=str, default="cryst2000")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--base-ch", type=int, default=24)
    p.add_argument("--jitter-std", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    train_v2(
        npz_path=args.npz,
        extra_sabdab_npz=args.extra_sabdab_npz,
        sabdab_max_n=args.sabdab_max_n,
        tag=args.tag,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        base_ch=args.base_ch,
        jitter_std=args.jitter_std,
        seed=args.seed,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
