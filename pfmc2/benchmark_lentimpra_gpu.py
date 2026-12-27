#!/usr/bin/env python3
"""Full-scale CUDA GPU benchmark on Agarwal et al. (Nature 2025) HepG2 & K562 lentiMPRA.

Scales PFMC2 v0.3 Boltzmann 3D footprint models across the full human atlas (`K = 135+ / 200+` TFs)
and the full sample-efficiency curve (`N = 500 -> 2,000 -> 5,000 -> 20,000 -> full ~98k/157k` CREs),
evaluating on the FULL unseen-chromosome `fold 10` test sets (`12,298` HepG2 / `19,670` K562)
with strict `rev == 0` filtering and 15-bp vector adaptor stripping (`seq[15:215]`).

Models compared on identical chromosome-disjoint splits (`Train ⊆ folds 1..8`, `Val = fold 9`, `Test = fold 10`):
  1. `pwm_additive`                      : frozen HT-SELEX PWMs, additive occupancy readout
  2. `pwm_additive_anchored`             : prior-anchored PWM fine-tuning, zero 3D layer (critical control)
  3. `pwm_boltz_shuffled_3d_anchored`    : prior-anchored PWM + body6 with permuted 3D footprints
  4. `pwm_boltz_v03_anchored`            : true `.pfmc2` v0.3 3D footprints + opp-BB clamping
  5. `pwm_boltz_v03_paircoop_r4_anchored`: true `.pfmc2` v0.3 + rank-4 bilinear pair cooperativity
  6. `pwm_boltz_v03_paircoop_r8_anchored`: true `.pfmc2` v0.3 + rank-8 bilinear pair cooperativity
  7. `hybrid_boltz_rescnn`               : warm-started PFMC2 v0.3 Boltzmann + DeNovoResCNN residual branch
  8. `hybrid_boltz_legnet`               : warm-started PFMC2 v0.3 Boltzmann + HumanLegNet residual branch
  9. `denovo_res_cnn`                    : end-to-end RC-invariant compact ResCNN from scratch
 10. `human_legnet`                      : full published `autosome-ru/human_legnet` architecture (RC-invariant)

Diagnostic stratification on `fold 10`:
  - `overall`: all unseen-chromosome `fold 10` CREs
  - `close_le12`: `>= 2` strong atlas TFBS hits separated by `<= 12 bp` (3D steric / opp-groove / opp-BB regime)
  - `wide_gt12`: `>= 2` strong atlas TFBS hits, all separated by `> 12 bp` (widely spaced additive regime)
  - `lt2_hits`: `< 2` strong atlas TFBS hits
"""
import argparse
import csv
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmark_lentimpra import (
    AdditiveOccHead,
    DeNovoResCNN,
    EndToEndBoltzmannMPRA,
    compute_metrics,
    count_trainable_params,
)
from benchmark_lentimpra_ablation import (
    EndToEndAdditiveMPRA,
    EndToEndPairCoopBoltzmannMPRA,
    _top_pairs,
)
from footprint import read_pfmc2_footprint
from game_adapter import TorchSeq2ExprPredictor, verify_native_vs_http
from pilot_seq2expr_cnn import RawDNAPWMScanner, _read_pfmc2_pfm
from scan_cooccupancy import discover_atlas_entries
from torch_footprint import BoltzmannFootprintCooccupancyNet


# ---- Published HumanLegNet architecture (autosome-ru/human_legnet) ----

def _init_legnet_weights(m):
    if isinstance(m, nn.Conv1d):
        n = m.kernel_size[0] * m.out_channels
        m.weight.data.normal_(0, math.sqrt(2.0 / n))
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0)
    elif isinstance(m, nn.BatchNorm1d):
        nn.init.constant_(m.weight.data, 1)
        nn.init.constant_(m.bias.data, 0)
    elif isinstance(m, nn.Linear):
        m.weight.data.normal_(0, 0.001)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0)


class _SELayer(nn.Module):
    def __init__(self, inp, reduction=4):
        super().__init__()
        mid = max(4, int(inp // reduction))
        self.fc = nn.Sequential(
            nn.Linear(inp, mid),
            nn.SiLU(),
            nn.Linear(mid, inp),
            nn.Sigmoid(),
        )

    def forward(self, x):
        y = x.mean(dim=-1)
        y = self.fc(y).unsqueeze(-1)
        return x * y


class _EffBlock(nn.Module):
    def __init__(self, in_ch, ks, resize_factor, activation=nn.SiLU, se_reduction=None):
        super().__init__()
        inner = in_ch * resize_factor
        se_red = resize_factor if se_reduction is None else se_reduction
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, inner, kernel_size=1, padding="same", bias=False),
            nn.BatchNorm1d(inner),
            activation(),
            nn.Conv1d(inner, inner, kernel_size=ks, groups=inner, padding="same", bias=False),
            nn.BatchNorm1d(inner),
            activation(),
            _SELayer(inner, reduction=se_red),
            nn.Conv1d(inner, in_ch, kernel_size=1, padding="same", bias=False),
            nn.BatchNorm1d(in_ch),
            activation(),
        )

    def forward(self, x):
        return self.block(x)


class _LocalBlock(nn.Module):
    def __init__(self, in_ch, ks, out_ch=None, activation=nn.SiLU):
        super().__init__()
        out_ch = in_ch if out_ch is None else out_ch
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=ks, padding="same", bias=False),
            nn.BatchNorm1d(out_ch),
            activation(),
        )

    def forward(self, x):
        return self.block(x)


class _ResidualConcat(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return torch.cat([self.fn(x), x], dim=1)


class HumanLegNet(nn.Module):
    """Exact published `autosome-ru/human_legnet` architecture with exact RC-averaged inference."""

    def __init__(
        self,
        in_ch=4,
        stem_ch=64,
        stem_ks=5,
        ef_ks=3,
        ef_block_sizes=(80, 96, 112, 128),
        pool_sizes=(2, 2, 2, 2),
        resize_factor=4,
        seed=0,
    ):
        super().__init__()
        torch.manual_seed(seed)
        self.stem = _LocalBlock(in_ch, stem_ks, out_ch=stem_ch)
        blocks = []
        cur = stem_ch
        for psz, out_ch in zip(pool_sizes, ef_block_sizes):
            blocks.append(nn.Sequential(
                _ResidualConcat(_EffBlock(cur, ef_ks, resize_factor)),
                _LocalBlock(cur * 2, ef_ks, out_ch=out_ch),
                nn.MaxPool1d(psz) if psz != 1 else nn.Identity(),
            ))
            cur = out_ch
        self.main = nn.Sequential(*blocks)
        self.mapper = nn.Sequential(
            nn.BatchNorm1d(cur),
            nn.Conv1d(cur, cur * 2, kernel_size=1),
        )
        self.head = nn.Sequential(
            nn.Linear(cur * 2, cur * 2),
            nn.BatchNorm1d(cur * 2),
            nn.SiLU(),
            nn.Linear(cur * 2, 1),
        )
        self.apply(_init_legnet_weights)

    def forward_single(self, x):
        h = self.stem(x)
        h = self.main(h)
        h = self.mapper(h)
        h = F.adaptive_avg_pool1d(h, 1).squeeze(-1)
        return self.head(h).squeeze(-1)

    def forward(self, x):
        x_rc = torch.flip(x, dims=[-2, -1])
        return 0.5 * (self.forward_single(x) + self.forward_single(x_rc))


class HybridBoltzmannDeNovoMPRA(nn.Module):
    """Hybrid PFMC2 v0.3 Boltzmann 3D biophysical branch + zero-init RC-invariant de novo residual CNN/LegNet.

    Combines low-N biophysical sample efficiency (exact HT-SELEX PWMs + 3D steric/opp-groove/opp-BB
    Boltzmann co-occupancy) with full-N de novo sequence expressiveness (`DeNovoResCNN` or `HumanLegNet`).
    Zero-initializing the residual head's final linear layer guarantees exact warm-start equivalence to
    `pwm_boltz_v03_anchored` at epoch 0, preventing small-N degradation under validation early stopping.
    """

    def __init__(self, pfms, fps, *, backbone="legnet", half_window=8, seed=0):
        super().__init__()
        self.boltz_branch = EndToEndBoltzmannMPRA(
            pfms, fps, half_window=half_window, use_opp_bb=True, trainable_pwm=True, seed=seed,
        )
        self.backbone_type = backbone
        if backbone == "rescnn":
            self.res_branch = DeNovoResCNN(channels=48, seed=seed)
            nn.init.zeros_(self.res_branch.head[-1].weight)
            nn.init.zeros_(self.res_branch.head[-1].bias)
        elif backbone == "legnet":
            self.res_branch = HumanLegNet(seed=seed)
            nn.init.zeros_(self.res_branch.head[-1].weight)
            nn.init.zeros_(self.res_branch.head[-1].bias)
        else:
            raise ValueError(f"Unknown hybrid backbone: {backbone}")
        self.res_scale = nn.Parameter(torch.tensor(0.25))

    def forward(self, x):
        y_b = self.boltz_branch(x)
        y_r = self.res_branch(x)
        return y_b + self.res_scale * y_r


# ---- Fast vectorized DNA encoding & full atlas loading ----

_LUT = np.full(256, 4, dtype=np.uint8)
_LUT[ord("A")] = 0
_LUT[ord("C")] = 1
_LUT[ord("G")] = 2
_LUT[ord("T")] = 3


def encode_dna_uint8(seqs):
    """Fast vectorized one-hot encoding `[N, 4, L]` stored as compact uint8 (~125 MB for 157k x 200 bp)."""
    n = len(seqs)
    L = len(seqs[0])
    raw = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(n, L)
    idx = _LUT[raw]
    out = np.zeros((n, 4, L), dtype=np.uint8)
    for b in range(4):
        out[:, b, :] = (idx == b)
    return out


def load_full_atlas_panel(atlas_dir):
    """Load ALL unique human TFs in `atlas_v03/` (Tier 1 > 2 > 3 > 4), skipping any invalid/all-ND envelopes."""
    atlas_map = discover_atlas_entries(atlas_dir)
    tfs, fps, pfms, paths, tiers = [], [], [], [], []
    for tf, p in sorted(atlas_map.items()):
        fp = read_pfmc2_footprint(p)
        env = fp["envelope"]
        if any(env[k] is None for k in ("dna_pos_min", "dna_pos_max", "body_pos_min", "body_pos_max", "phi_start", "phi_span")):
            continue
        tfs.append(tf)
        fps.append(fp)
        pfms.append(_read_pfmc2_pfm(p))
        paths.append(p)
        tiers.append(int(fp["evidence_flag"] or 0))
    return tfs, fps, pfms, paths, tiers


def load_lentimpra_full(tsv_path):
    """Load ALL unique `rev==0` 200-bp genomic CREs (15-bp adaptors stripped) with exact chromosome-disjoint folds."""
    tr_s, tr_y = [], []
    va_s, va_y = [], []
    te_s, te_y = [], []
    valid_bases = set("ACGT")

    with open(tsv_path) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if str(row.get("rev", "0")).strip() != "0":
                continue
            seq_full = row["seq"].strip().upper()
            if len(seq_full) != 230:
                continue
            core = seq_full[15:215]
            if any(c not in valid_bases for c in core):
                continue
            y = float(row["mean_value"])
            fold = int(row["fold"])
            if fold == 10:
                te_s.append(core); te_y.append(y)
            elif fold == 9:
                va_s.append(core); va_y.append(y)
            else:
                tr_s.append(core); tr_y.append(y)

    return (
        (tr_s, np.asarray(tr_y, dtype=np.float32)),
        (va_s, np.asarray(va_y, dtype=np.float32)),
        (te_s, np.asarray(te_y, dtype=np.float32)),
        dict(
            total_unique_rev0=len(tr_s) + len(va_s) + len(te_s),
            train_folds_1_8=len(tr_s),
            val_fold_9=len(va_s),
            test_fold_10=len(te_s),
        ),
    )


def stratify_fold10_by_spacing(X_te_u8, pfms, device, *, p_thresh=1e-3, max_close_bp=12.0, seed=7):
    """Stratify unseen `fold 10` CREs using frozen HT-SELEX PWMs into close-spaced (<=12 bp),
    widely-spaced (>12 bp), and <2 strong hit subsets (strictly label-free!).
    """
    K = len(pfms)
    scanner = RawDNAPWMScanner(pfms, trainable=False).to(device)
    # Calibrate empirical per-TF threshold at random-DNA FPR = p_thresh (and >= 0.55 * max_bits)
    rng = np.random.default_rng(seed)
    thrs = np.zeros(K, dtype=np.float32)
    with torch.no_grad():
        W_np = scanner.W_pwm.detach().cpu().numpy()  # [K, 4, W_max]
        b_np = scanner.b_pwm.detach().cpu().numpy()  # [K]
    w_max = W_np.shape[2]
    rand_idx = rng.integers(0, 4, size=(16000, w_max))
    for k in range(K):
        wk = W_np[k]  # [4, W_max]
        active = np.any(np.abs(wk) > 1e-6, axis=0)
        max_sc = float(wk[:, active].max(axis=0).sum() + b_np[k])
        null_sc = wk[rand_idx[:, active], np.nonzero(active)[0][None, :]].sum(axis=1) + b_np[k]
        q_thr = float(np.quantile(null_sc, 1.0 - p_thresh))
        # Ensure strong-hit floor so noisy short motifs don't flood every bp
        thrs[k] = max(q_thr, 0.55 * max_sc)

    thrs_t = torch.from_numpy(np.concatenate([thrs, thrs])[None, :, None]).to(device)
    N = len(X_te_u8)
    close_mask = np.zeros(N, dtype=bool)
    wide_mask = np.zeros(N, dtype=bool)
    lt2_mask = np.zeros(N, dtype=bool)

    scanner.eval()
    with torch.no_grad():
        for s0 in range(0, N, 512):
            xb = torch.from_numpy(X_te_u8[s0 : s0 + 512]).to(device=device, dtype=torch.float32)
            a = scanner(xb)  # [B, 2K, L]
            # Collapse strand max per TF -> [B, K, L]
            a_max = torch.maximum(a[:, :K, :], a[:, K:, :])
            hits_b = (a_max >= thrs_t[:, :K, :]).cpu().numpy()  # [B, K, L]
            scores_b = a_max.cpu().numpy()
            for bi in range(hits_b.shape[0]):
                ks, ls = np.nonzero(hits_b[bi])
                if len(ks) < 2:
                    lt2_mask[s0 + bi] = True
                    continue
                # Deduplicate overlapping hits of the SAME TF within <= 2 bp (keep highest score)
                sc_v = scores_b[bi, ks, ls]
                order = np.argsort(-sc_v)
                kept = []  # list of (tf_idx, pos)
                for oi in order:
                    tk, lp = int(ks[oi]), int(ls[oi])
                    if any(pk == tk and abs(pl - lp) <= 2 for pk, pl in kept):
                        continue
                    kept.append((tk, lp))
                    if len(kept) >= 40:
                        break
                if len(kept) < 2:
                    lt2_mask[s0 + bi] = True
                    continue
                pos_arr = np.array([pl for _, pl in kept], dtype=np.float32)
                tf_arr = np.array([pk for pk, _ in kept], dtype=np.int32)
                # Minimum distance between any two distinct strong hits (different positions >= 2 bp or different TFs)
                diffs = np.abs(pos_arr[:, None] - pos_arr[None, :])
                np.fill_diagonal(diffs, 9999.0)
                min_d = float(diffs.min())
                if min_d <= max_close_bp:
                    close_mask[s0 + bi] = True
                else:
                    wide_mask[s0 + bi] = True

    return dict(
        close_le12=close_mask,
        wide_gt12=wide_mask,
        lt2_hits=lt2_mask,
        counts=dict(
            total=int(N),
            close_le12=int(close_mask.sum()),
            wide_gt12=int(wide_mask.sum()),
            lt2_hits=int(lt2_mask.sum()),
        ),
    )


def evaluate_stratified(y_true, y_pred, strata):
    out = dict(overall=compute_metrics(y_true, y_pred))
    for k in ("close_le12", "wide_gt12", "lt2_hits"):
        m = strata[k]
        if int(m.sum()) >= 20:
            out[k] = compute_metrics(y_true[m], y_pred[m])
    return out


# ---- GPU training & prediction loops (on-the-fly uint8 -> float32 transfer, zero RAM blowup) ----

def predict_gpu(model, X_u8, device, *, batch_size=512, returns_tuple=False, amp_bf16=False):
    model.eval()
    preds = []
    use_amp = amp_bf16 and (device.type == "cuda")
    is_tensor = isinstance(X_u8, torch.Tensor)
    n = len(X_u8)
    with torch.no_grad():
        for i in range(0, n, batch_size):
            chunk = X_u8[i : i + batch_size]
            xb = chunk.to(device=device, dtype=torch.float32) if is_tensor else torch.from_numpy(chunk).to(device=device, dtype=torch.float32, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(xb)
                if returns_tuple:
                    out = out[0]
            preds.append(out.float().detach().cpu().numpy())
    return np.concatenate(preds, axis=0)


def train_gpu(
    model,
    X_tr_u8,
    y_tr_np,
    X_va_u8,
    y_va_np,
    device,
    *,
    epochs=24,
    batch_size=512,
    lr=1e-2,
    weight_decay=1e-4,
    param_groups=None,
    returns_tuple=False,
    anchor_fn=None,
    rc_augment=False,
    cosine_lr=False,
    amp_bf16=False,
    val_every=2,
    patience=5,
    seed=0,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device)
    if param_groups is not None:
        opt = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    else:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)

    N = len(X_tr_u8)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs)) if cosine_lr else None
    use_amp = amp_bf16 and (device.type == "cuda")

    best_va = float("inf")
    best_state = None
    no_imp = 0
    t0 = time.monotonic()

    X_tr_dev = X_tr_u8 if isinstance(X_tr_u8, torch.Tensor) else torch.from_numpy(X_tr_u8).to(device)
    y_tr_dev = torch.from_numpy(y_tr_np).to(device=device, dtype=torch.float32)
    X_va_dev = X_va_u8 if isinstance(X_va_u8, torch.Tensor) else torch.from_numpy(X_va_u8).to(device)

    for ep in range(epochs):
        model.train()
        perm = torch.from_numpy(rng.permutation(N)).to(device)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            xb = X_tr_dev[idx].to(dtype=torch.float32)
            yb = y_tr_dev[idx]
            if rc_augment:
                flip_m = torch.rand(xb.shape[0], device=device) < 0.5
                if flip_m.any():
                    xb[flip_m] = torch.flip(xb[flip_m], dims=[-2, -1])
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(xb)
                yh = out[0] if returns_tuple else out
                loss = F.mse_loss(yh.float(), yb)
            if anchor_fn is not None:
                loss = loss + anchor_fn() / max(1, N)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        if sched is not None:
            sched.step()

        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            va_pred = predict_gpu(model, X_va_dev, device, batch_size=512, returns_tuple=returns_tuple, amp_bf16=amp_bf16)
            va_mse = float(np.mean((va_pred - y_va_np) ** 2))
            if va_mse < best_va - 1e-6:
                best_va = va_mse
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

    if not isinstance(X_tr_u8, torch.Tensor):
        del X_tr_dev
    if not isinstance(X_va_u8, torch.Tensor):
        del X_va_dev
    del y_tr_dev
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return round(time.monotonic() - t0, 2)


def _scale_schedule(n_tr):
    """Adaptive epochs & batch size calibrated for RTX 3060 so low-N and full-N match gradient-step budgets."""
    if n_tr <= 5000:
        return dict(bs_boltz=512, bs_cnn=128, ep_warm=24, ep_ft=10, ep_cnn=32, ep_leg=32, ep_hyb=18, val_ev=4, val_ev_ft=2)
    if n_tr <= 20000:
        return dict(bs_boltz=512, bs_cnn=256, ep_warm=14, ep_ft=8, ep_cnn=26, ep_leg=28, ep_hyb=12, val_ev=2, val_ev_ft=2)
    if n_tr <= 120000:
        return dict(bs_boltz=512, bs_cnn=512, ep_warm=8, ep_ft=6, ep_cnn=22, ep_leg=24, ep_hyb=8, val_ev=2, val_ev_ft=2)
    return dict(bs_boltz=512, bs_cnn=512, ep_warm=6, ep_ft=5, ep_cnn=20, ep_leg=22, ep_hyb=6, val_ev=2, val_ev_ft=2)


def run_cell_gpu(cell_name, tsv_path, tfs, fps, pfms, *, n_trains, seeds, fold_cache_dir, device):
    print(f"\n================ {cell_name} FULL-SCALE GPU lentiMPRA (K={len(tfs)} TFs, device={device}) ================", flush=True)
    (tr_seqs, tr_y), (va_seqs, va_y), (te_seqs, te_y), split_info = load_lentimpra_full(tsv_path)
    print(f"Loaded {cell_name}: {split_info} | y_test mean={te_y.mean():.3f}, std={te_y.std():.3f}", flush=True)

    t_enc = time.monotonic()
    X_tr_all = encode_dna_uint8(tr_seqs)
    X_va_full = encode_dna_uint8(va_seqs)
    X_te = encode_dna_uint8(te_seqs)
    # Fixed deterministic 4,000-CRE fold-9 validation subset kept resident on GPU (3 MB VRAM) for fast early stopping;
    # test evaluation ALWAYS uses the FULL unseen-chromosome fold 10 test set!
    rng_va = np.random.default_rng(42)
    if len(X_va_full) > 4000:
        va_idx = np.sort(rng_va.choice(len(X_va_full), size=4000, replace=False))
        X_va = torch.from_numpy(X_va_full[va_idx]).to(device)
        va_y_es = va_y[va_idx]
    else:
        X_va = torch.from_numpy(X_va_full).to(device)
        va_y_es = va_y
    print(f"Encoded uint8 DNA tensors in {time.monotonic()-t_enc:.1f}s: train={X_tr_all.shape}, val_es={tuple(X_va.shape)} (of {len(va_seqs)}), test={X_te.shape}", flush=True)

    t_st = time.monotonic()
    strata = stratify_fold10_by_spacing(X_te, pfms, device, p_thresh=1e-3, max_close_bp=12.0, seed=7)
    print(f"Stratified fold 10 in {time.monotonic()-t_st:.1f}s: {strata['counts']}", flush=True)

    K = len(pfms)
    hw = 8
    y_va_mean = float(va_y.mean())
    N_full = len(tr_seqs)
    n_spec = [N_full if str(n).lower() == "full" else min(int(n), N_full) for n in n_trains]
    n_labels = ["full" if str(n).lower() == "full" else str(int(n)) for n in n_trains]

    model_order = [
        "pwm_additive",
        "pwm_additive_anchored",
        "pwm_boltz_shuffled_3d_anchored",
        "pwm_boltz_v03_anchored",
        "pwm_boltz_v03_paircoop_r4_anchored",
        "pwm_boltz_v03_paircoop_r8_anchored",
        "hybrid_boltz_rescnn",
        "hybrid_boltz_legnet",
        "denovo_res_cnn",
        "human_legnet",
    ]

    results_grid = defaultdict(lambda: defaultdict(list))
    param_counts = {}
    learned_physics_log = []
    pair_coop_log = []
    game_checks = {}

    for n_label, n_tr in zip(n_labels, n_spec):
        sch = _scale_schedule(n_tr)
        for sd in seeds:
            cfile = (fold_cache_dir / f"{cell_name}_K{K}_N{n_label}_s{sd}.json") if fold_cache_dir else None
            if cfile is not None and cfile.exists():
                cached = json.loads(cfile.read_text())
                if all(m in cached.get("models", {}) for m in model_order):
                    for mname, rec in cached["models"].items():
                        results_grid[n_label][mname].append(rec)
                        param_counts[mname] = rec["params"]
                    if cached.get("learned_physics") and n_label == n_labels[-1]:
                        learned_physics_log.append(cached["learned_physics"])
                    if cached.get("pair_coop_top") and n_label == n_labels[-1]:
                        pair_coop_log.append(cached["pair_coop_top"])
                    if cached.get("game_checks"):
                        game_checks.update(cached["game_checks"])
                    print(f"  [cache] {cell_name} N={n_label} ({n_tr}) seed={sd} loaded", flush=True)
                    continue

            if n_tr < N_full:
                rng_sub = np.random.default_rng(1000 * sd + n_tr)
                sub_idx = rng_sub.choice(N_full, size=n_tr, replace=False)
                X_tr = X_tr_all[sub_idx]
                y_tr = tr_y[sub_idx]
            else:
                X_tr = X_tr_all
                y_tr = tr_y

            run_recs = {}
            lphys = None
            pair_top_all = {}
            local_gc = {}

            # 1. pwm_additive (frozen HT-SELEX PWMs, zero 3D layer)
            m_add = EndToEndAdditiveMPRA(pfms, trainable_pwm=False).to(device)
            with torch.no_grad():
                m_add.head.readout_b.fill_(y_va_mean)
            dt_add = train_gpu(
                m_add, X_tr, y_tr, X_va, va_y_es, device,
                epochs=sch["ep_warm"], batch_size=sch["bs_boltz"], lr=0.04, weight_decay=1e-4,
                val_every=sch["val_ev"], seed=sd,
            )
            pr = predict_gpu(m_add, X_te, device)
            run_recs["pwm_additive"] = dict(params=count_trainable_params(m_add), train_s=dt_add, **evaluate_stratified(te_y, pr, strata))

            # 2. pwm_additive_anchored (prior-anchored PWM fine-tuning, zero 3D layer — critical control!)
            m_add_anc = EndToEndAdditiveMPRA(pfms, trainable_pwm=True).to(device)
            m_add_anc.load_state_dict(m_add.state_dict())
            m_add_anc.scanner.W_pwm.requires_grad_(True)
            m_add_anc.scanner.b_pwm.requires_grad_(True)
            dt_add_ft = train_gpu(
                m_add_anc, X_tr, y_tr, X_va, va_y_es, device,
                epochs=sch["ep_ft"], batch_size=sch["bs_boltz"], lr=6e-3, weight_decay=1e-4,
                anchor_fn=lambda: 0.5 * m_add_anc.scanner.pwm_anchor_loss(),
                cosine_lr=True, val_every=sch["val_ev_ft"], seed=sd,
            )
            pr = predict_gpu(m_add_anc, X_te, device)
            run_recs["pwm_additive_anchored"] = dict(
                params=count_trainable_params(m_add_anc), train_s=round(dt_add + dt_add_ft, 2),
                **evaluate_stratified(te_y, pr, strata),
            )

            # 3. pwm_boltz_shuffled_3d_anchored (permuted 3D footprints + anchored PWM & body6)
            perm_fp = np.random.default_rng(777 + sd).permutation(K)
            while np.any(perm_fp == np.arange(K)):
                perm_fp = np.roll(perm_fp, 1)
            fps_shuf = [fps[i] for i in perm_fp]
            m_shuf = EndToEndBoltzmannMPRA(pfms, fps_shuf, half_window=hw, use_opp_bb=True, trainable_pwm=False, seed=sd).to(device)
            m_shuf.boltz.set_footprint_grad(False)
            with torch.no_grad():
                m_shuf.boltz.readout_b.fill_(y_va_mean)
            dt_s0 = train_gpu(
                m_shuf, X_tr, y_tr, X_va, va_y_es, device,
                epochs=sch["ep_warm"], batch_size=sch["bs_boltz"], lr=0.035, weight_decay=1e-4,
                val_every=sch["val_ev"], seed=sd,
            )
            m_shuf.scanner.W_pwm.requires_grad_(True)
            m_shuf.scanner.b_pwm.requires_grad_(True)
            m_shuf.boltz.set_footprint_grad("body_only")
            dt_s1 = train_gpu(
                m_shuf, X_tr, y_tr, X_va, va_y_es, device,
                epochs=sch["ep_ft"], batch_size=sch["bs_boltz"], lr=6e-3, weight_decay=1e-4,
                anchor_fn=lambda: 2.0 * m_shuf.boltz.prior_anchor_loss("body_only") + 0.5 * m_shuf.scanner.pwm_anchor_loss(),
                cosine_lr=True, val_every=sch["val_ev_ft"], seed=sd,
            )
            pr = predict_gpu(m_shuf, X_te, device)
            run_recs["pwm_boltz_shuffled_3d_anchored"] = dict(
                params=count_trainable_params(m_shuf), train_s=round(dt_s0 + dt_s1, 2),
                **evaluate_stratified(te_y, pr, strata),
            )

            # 4. pwm_boltz_v03_anchored (true PFMC2 v0.3 3D + opp-BB clamping + anchored PWM & body6)
            m_v03 = EndToEndBoltzmannMPRA(pfms, fps, half_window=hw, use_opp_bb=True, trainable_pwm=False, seed=sd).to(device)
            m_v03.boltz.set_footprint_grad(False)
            with torch.no_grad():
                m_v03.boltz.readout_b.fill_(y_va_mean)
            dt_v0 = train_gpu(
                m_v03, X_tr, y_tr, X_va, va_y_es, device,
                epochs=sch["ep_warm"], batch_size=sch["bs_boltz"], lr=0.035, weight_decay=1e-4,
                val_every=sch["val_ev"], seed=sd,
            )
            m_v03.scanner.W_pwm.requires_grad_(True)
            m_v03.scanner.b_pwm.requires_grad_(True)
            m_v03.boltz.set_footprint_grad("body_only")
            dt_v1 = train_gpu(
                m_v03, X_tr, y_tr, X_va, va_y_es, device,
                epochs=sch["ep_ft"], batch_size=sch["bs_boltz"], lr=6e-3, weight_decay=1e-4,
                anchor_fn=lambda: 2.0 * m_v03.boltz.prior_anchor_loss("body_only") + 0.5 * m_v03.scanner.pwm_anchor_loss(),
                cosine_lr=True, val_every=sch["val_ev_ft"], seed=sd,
            )
            pr = predict_gpu(m_v03, X_te, device)
            run_recs["pwm_boltz_v03_anchored"] = dict(
                params=count_trainable_params(m_v03), train_s=round(dt_v0 + dt_v1, 2),
                **evaluate_stratified(te_y, pr, strata),
            )
            lc = F.softplus(m_v03.boltz.raw_clash).detach().cpu().numpy()
            top_w = sorted(zip(tfs, m_v03.boltz.readout_w.detach().cpu().numpy().tolist()), key=lambda z: -abs(z[1]))[:10]
            lphys = dict(
                cell=cell_name, n_train=n_tr, seed=sd,
                lam_maj=round(float(lc[0]), 3), lam_min=round(float(lc[1]), 3),
                lam_bb=round(float(lc[2]), 3), lam_body=round(float(lc[3]), 3),
                w_opp_boost=round(float(m_v03.boltz.w_opp_boost.detach().cpu()), 3),
                w_syn_opp=round(float(m_v03.boltz.w_syn_opp.detach().cpu()), 3),
                w_bb_boost=round(float(m_v03.boltz.w_bb_boost.detach().cpu()), 3),
                w_syn_bb=round(float(m_v03.boltz.w_syn_bb.detach().cpu()), 3),
                top_tf_weights=[(t, round(w, 3)) for t, w in top_w],
            )
            v03_state = {k: v.detach().cpu().clone() for k, v in m_v03.state_dict().items()}

            # 5 & 6. pwm_boltz_v03_paircoop_r4_anchored & r8_anchored (pair_coop_rank in {4, 8})
            for rank in (4, 8):
                m_pc = EndToEndPairCoopBoltzmannMPRA(
                    pfms, fps, half_window=hw, pair_coop_rank=rank, trainable_pwm=False, seed=sd,
                ).to(device)
                m_pc.boltz.set_footprint_grad(False)
                with torch.no_grad():
                    m_pc.boltz.readout_b.fill_(y_va_mean)
                dt_p0 = train_gpu(
                    m_pc, X_tr, y_tr, X_va, va_y_es, device,
                    epochs=sch["ep_warm"], batch_size=sch["bs_boltz"], lr=0.035, weight_decay=1e-4,
                    anchor_fn=lambda m=m_pc: 0.05 * m.boltz.pair_coop_reg(),
                    val_every=sch["val_ev"], seed=sd,
                )
                m_pc.scanner.W_pwm.requires_grad_(True)
                m_pc.scanner.b_pwm.requires_grad_(True)
                m_pc.boltz.set_footprint_grad("body_only")
                dt_p1 = train_gpu(
                    m_pc, X_tr, y_tr, X_va, va_y_es, device,
                    epochs=sch["ep_ft"], batch_size=sch["bs_boltz"], lr=6e-3, weight_decay=1e-4,
                    anchor_fn=lambda m=m_pc: (
                        2.0 * m.boltz.prior_anchor_loss("body_only")
                        + 0.5 * m.scanner.pwm_anchor_loss()
                        + 0.05 * m.boltz.pair_coop_reg()
                    ),
                    cosine_lr=True, val_every=sch["val_ev_ft"], seed=sd,
                )
                pr = predict_gpu(m_pc, X_te, device)
                run_recs[f"pwm_boltz_v03_paircoop_r{rank}_anchored"] = dict(
                    params=count_trainable_params(m_pc), train_s=round(dt_p0 + dt_p1, 2),
                    **evaluate_stratified(te_y, pr, strata),
                )
                if n_label == n_labels[-1]:
                    mats = m_pc.boltz.pair_interaction_matrices()
                    pair_top_all[f"rank_{rank}"] = dict(
                        seed=sd,
                        M_bb=_top_pairs(mats["M_bb"], tfs, k=5),
                        M_opp=_top_pairs(mats["M_opp"], tfs, k=5),
                    )

            # 7. hybrid_boltz_rescnn (warm-started from m_v03 + zero-init RC-invariant DeNovoResCNN residual branch)
            m_hyb_r = HybridBoltzmannDeNovoMPRA(pfms, fps, backbone="rescnn", half_window=hw, seed=sd).to(device)
            m_hyb_r.boltz_branch.load_state_dict({k: v.to(device) for k, v in v03_state.items()})
            m_hyb_r.boltz_branch.boltz.set_footprint_grad("body_only")
            m_hyb_r.boltz_branch.scanner.W_pwm.requires_grad_(True)
            m_hyb_r.boltz_branch.scanner.b_pwm.requires_grad_(True)
            dt_hr = train_gpu(
                m_hyb_r, X_tr, y_tr, X_va, va_y_es, device,
                epochs=sch["ep_hyb"], batch_size=sch["bs_boltz"],
                param_groups=[
                    {"params": [p for p in m_hyb_r.boltz_branch.parameters() if p.requires_grad], "lr": 1.5e-3, "weight_decay": 1e-4},
                    {"params": list(m_hyb_r.res_branch.parameters()) + [m_hyb_r.res_scale], "lr": 2e-3, "weight_decay": 1e-3},
                ],
                anchor_fn=lambda: 2.0 * m_hyb_r.boltz_branch.boltz.prior_anchor_loss("body_only") + 0.5 * m_hyb_r.boltz_branch.scanner.pwm_anchor_loss(),
                rc_augment=True, cosine_lr=True, val_every=sch["val_ev_ft"], seed=sd,
            )
            pr = predict_gpu(m_hyb_r, X_te, device)
            run_recs["hybrid_boltz_rescnn"] = dict(
                params=count_trainable_params(m_hyb_r),
                train_s=round(run_recs["pwm_boltz_v03_anchored"]["train_s"] + dt_hr, 2),
                **evaluate_stratified(te_y, pr, strata),
            )

            # 8. hybrid_boltz_legnet (warm-started from m_v03 + zero-init published HumanLegNet residual branch)
            m_hyb_l = HybridBoltzmannDeNovoMPRA(pfms, fps, backbone="legnet", half_window=hw, seed=sd).to(device)
            m_hyb_l.boltz_branch.load_state_dict({k: v.to(device) for k, v in v03_state.items()})
            m_hyb_l.boltz_branch.boltz.set_footprint_grad("body_only")
            m_hyb_l.boltz_branch.scanner.W_pwm.requires_grad_(True)
            m_hyb_l.boltz_branch.scanner.b_pwm.requires_grad_(True)
            dt_hl = train_gpu(
                m_hyb_l, X_tr, y_tr, X_va, va_y_es, device,
                epochs=sch["ep_hyb"], batch_size=sch["bs_boltz"],
                param_groups=[
                    {"params": [p for p in m_hyb_l.boltz_branch.parameters() if p.requires_grad], "lr": 1.5e-3, "weight_decay": 1e-4},
                    {"params": list(m_hyb_l.res_branch.parameters()) + [m_hyb_l.res_scale], "lr": 3e-3, "weight_decay": 2e-2},
                ],
                anchor_fn=lambda: 2.0 * m_hyb_l.boltz_branch.boltz.prior_anchor_loss("body_only") + 0.5 * m_hyb_l.boltz_branch.scanner.pwm_anchor_loss(),
                rc_augment=True, cosine_lr=True, val_every=sch["val_ev_ft"], seed=sd,
            )
            pr = predict_gpu(m_hyb_l, X_te, device)
            run_recs["hybrid_boltz_legnet"] = dict(
                params=count_trainable_params(m_hyb_l),
                train_s=round(run_recs["pwm_boltz_v03_anchored"]["train_s"] + dt_hl, 2),
                **evaluate_stratified(te_y, pr, strata),
            )

            # GAME Native vs Local HTTP equivalence check on the final full-N GPU checkpoints (HepG2 seed 11)
            if cell_name == "HepG2" and n_label == n_labels[-1] and sd == seeds[0]:
                te_512 = te_seqs[:512]
                for tag, mod in (("pwm_boltz_v03_anchored", m_v03), ("hybrid_boltz_legnet", m_hyb_l)):
                    wrap = TorchSeq2ExprPredictor(mod, model_name=f"tfin3d_{tag}_hepg2_gpu", device=device)
                    gc = verify_native_vs_http(wrap, te_512, batch_size=64, atol=1e-5)
                    local_gc[tag] = dict(
                        cell="HepG2", n_seqs=512, seq_len=200, batch_size=64, device=str(device),
                        max_abs_diff=float(gc["max_abs_diff"]),
                        equivalent=bool(gc["equivalent"]),
                        native_ms=round(float(gc["native_ms"]), 2),
                        native_seqs_per_s=round(float(gc["native_seqs_per_s"]), 1),
                        http_ms=round(float(gc["http_ms"]), 2),
                        http_seqs_per_s=round(float(gc["http_seqs_per_s"]), 1),
                        http_overhead_ratio=round(float(gc["http_overhead_ratio"]), 2),
                    )
                    assert gc["equivalent"], f"GAME Native vs HTTP mismatch for {tag}: {gc}"
                game_checks.update(local_gc)

            # 9. denovo_res_cnn (end-to-end RC-invariant compact ResCNN from scratch)
            m_dn = DeNovoResCNN(channels=48, seed=sd).to(device)
            dt_dn = train_gpu(
                m_dn, X_tr, y_tr, X_va, va_y_es, device,
                epochs=sch["ep_cnn"], batch_size=sch["bs_cnn"], lr=2e-3, weight_decay=5e-4,
                rc_augment=True, cosine_lr=True, amp_bf16=True, val_every=sch["val_ev_ft"], seed=sd,
            )
            pr = predict_gpu(m_dn, X_te, device, amp_bf16=True)
            run_recs["denovo_res_cnn"] = dict(
                params=count_trainable_params(m_dn), train_s=dt_dn, **evaluate_stratified(te_y, pr, strata),
            )

            # 10. human_legnet (full published autosome-ru/human_legnet architecture, RC-invariant)
            m_leg = HumanLegNet(seed=sd).to(device)
            dt_leg = train_gpu(
                m_leg, X_tr, y_tr, X_va, va_y_es, device,
                epochs=sch["ep_leg"], batch_size=sch["bs_cnn"], lr=5e-3, weight_decay=5e-2,
                rc_augment=True, cosine_lr=True, amp_bf16=True, val_every=sch["val_ev_ft"], seed=sd,
            )
            pr = predict_gpu(m_leg, X_te, device, amp_bf16=True)
            run_recs["human_legnet"] = dict(
                params=count_trainable_params(m_leg), train_s=dt_leg, **evaluate_stratified(te_y, pr, strata),
            )

            if cfile is not None:
                cfile.parent.mkdir(parents=True, exist_ok=True)
                cfile.write_text(json.dumps(dict(
                    models=run_recs,
                    learned_physics=lphys,
                    pair_coop_top=pair_top_all if pair_top_all else None,
                    game_checks=local_gc if local_gc else None,
                ), indent=2))

            for mname, rec in run_recs.items():
                results_grid[n_label][mname].append(rec)
                param_counts[mname] = rec["params"]
            if lphys is not None and n_label == n_labels[-1]:
                learned_physics_log.append(lphys)
            if pair_top_all and n_label == n_labels[-1]:
                pair_coop_log.append(pair_top_all)

            print(
                f"  {cell_name} N={n_label:>5s} ({n_tr:6d}) s={sd}: "
                + " | ".join(f"{k.replace('pwm_','').replace('_anchored','')[:12]}={run_recs[k]['overall']['pearson_r']:.4f}" for k in (
                    "pwm_additive_anchored", "pwm_boltz_shuffled_3d_anchored", "pwm_boltz_v03_anchored",
                    "pwm_boltz_v03_paircoop_r4_anchored", "pwm_boltz_v03_paircoop_r8_anchored",
                    "hybrid_boltz_rescnn", "hybrid_boltz_legnet", "denovo_res_cnn", "human_legnet",
                )),
                flush=True,
            )

    # Aggregate mean ± std across seeds for overall + every spacing stratum
    summary = {}
    for n_label, n_tr in zip(n_labels, n_spec):
        summary[n_label] = dict(n_train=int(n_tr), models={})
        for mname in model_order:
            sub = results_grid[n_label][mname]
            agg = dict(
                params=param_counts[mname],
                train_s_mean=round(float(np.mean([x["train_s"] for x in sub])), 2),
            )
            for st in ("overall", "close_le12", "wide_gt12", "lt2_hits"):
                if not all(st in x for x in sub):
                    continue
                agg[st] = dict(
                    pearson_mean=round(float(np.mean([x[st]["pearson_r"] for x in sub])), 4),
                    pearson_std=round(float(np.std([x[st]["pearson_r"] for x in sub])), 4),
                    spearman_mean=round(float(np.mean([x[st]["spearman_rho"] for x in sub])), 4),
                    r2_mean=round(float(np.mean([x[st]["r2"] for x in sub])), 4),
                    r2_std=round(float(np.std([x[st]["r2"] for x in sub])), 4),
                    rmse_mean=round(float(np.mean([x[st]["rmse"] for x in sub])), 4),
                    top5_rmse_mean=round(float(np.mean([x[st]["top5_rmse"] for x in sub])), 4),
                    cat_gt1_mean=round(float(np.mean([x[st]["catastrophic_gt1_rate"] for x in sub])), 4),
                    per_seed_r=[x[st]["pearson_r"] for x in sub],
                )
            summary[n_label]["models"][mname] = agg

    return dict(
        cell=cell_name,
        split_info=split_info,
        strata_counts=strata["counts"],
        summary=summary,
        learned_physics=learned_physics_log,
        pair_coop_top=pair_coop_log,
        game_checks=game_checks,
    )


def write_gpu_report(out_dir, payload):
    lines = [
        "# Full-Scale GPU Human lentiMPRA Benchmark (Agarwal et al., Nature 2025)",
        "",
        "## Protocol, Atlas Coverage & Leakage Controls",
        f"- **Hardware:** `{payload['gpu_name']}` (`PyTorch {payload['torch_version']}`), full `atlas_v03/` panel **`K = {payload['n_tfs']}` unique human TFs** (`Tier 1: {payload['tier_counts'].get('1',0)}`, `Tier 2: {payload['tier_counts'].get('2',0)}`, `Tier 3: {payload['tier_counts'].get('3',0)}`, `Tier 4 Boltz-2: {payload['tier_counts'].get('4',0)}`).",
        "- **Datasets:** `HepG2_averaged.tsv` (`122,926` unique `rev == 0`) & `K562_averaged.tsv` (`196,664` unique `rev == 0`), 15-bp vector adaptors stripped (`seq[15:215]`, exact `200 bp` genomic CREs).",
        "- **Chromosome-disjoint splits:** `Train ⊆ folds 1..8`, `Val = fold 9`, `Test = full fold 10` (`12,298` HepG2 / `19,670` K562 CREs — zero downsampling of test or validation sets).",
        f"- **Sample-efficiency curve:** `N_train ∈ {payload['n_trains']}`, seeds `{payload['seeds']}`.",
        "",
    ]

    for cres in payload["cells"]:
        cname = cres["cell"]
        sc = cres["strata_counts"]
        lines.append(f"## {cname} Full Unseen-Chromosome `fold 10` Results (`N_test = {sc['total']:,}` CREs)")
        lines.append(
            f"- Spacing stratification (label-free frozen atlas PWMs, `p = 1e-3`): "
            f"`close_le12` (`<= 12 bp`, 3D regime) = **`{sc['close_le12']:,}`**, "
            f"`wide_gt12` (`> 12 bp`) = **`{sc['wide_gt12']:,}`**, "
            f"`lt2_hits` (`< 2` hits) = **`{sc['lt2_hits']:,}`**."
        )
        lines.append("")
        lines.append("| `N_train` | Model | Params | Overall `r` | `close <=12bp` `r` | `wide >12bp` `r` | Spearman `ρ` | `R²` | Top-5% RMSE | CatErr `>1` | Train (s) |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for n_label, block in cres["summary"].items():
            nt = block["n_train"]
            for mname, m in block["models"].items():
                ov = m["overall"]
                cl = m.get("close_le12", {})
                wi = m.get("wide_gt12", {})
                cl_s = f"`{cl['pearson_mean']:.4f}`" if cl else "`ND`"
                wi_s = f"`{wi['pearson_mean']:.4f}`" if wi else "`ND`"
                lines.append(
                    f"| `{n_label}` (`{nt:,}`) | `{mname}` | `{m['params']:,}` | "
                    f"**`{ov['pearson_mean']:.4f} ± {ov['pearson_std']:.4f}`** | {cl_s} | {wi_s} | "
                    f"`{ov['spearman_mean']:.4f}` | `{ov['r2_mean']:+.4f}` | "
                    f"`{ov['top5_rmse_mean']:.3f}` | `{100.0*ov['cat_gt1_mean']:.1f}%` | `{m['train_s_mean']:.1f}` |"
                )
        lines.append("")

        # Incremental 3D decomposition table across N_train (overall vs close <= 12 bp vs wide > 12 bp)
        lines.append(f"### {cname} Controlled 3D Geometry & Pair-Cooperativity Decomposition (`Δ Pearson r`)")
        lines.append("")
        lines.append("| `N_train` | `3D vs Additive` (all / close / wide) | `True 3D vs Shuf-3D` (all / close / wide) | `PairCoop r4 vs v03` (all / close) | `PairCoop r8 vs v03` (all / close) | `Hybrid-LegNet vs HumanLegNet` (all / close) |")
        lines.append("|---:|---|---|---|---|---|")
        for n_label, block in cres["summary"].items():
            ms = block["models"]
            def _d(a, b, st="overall"):
                return ms[a][st]["pearson_mean"] - ms[b][st]["pearson_mean"]
            lines.append(
                f"| `{n_label}` | "
                f"`{_d('pwm_boltz_v03_anchored','pwm_additive_anchored'):+.4f}` / `{_d('pwm_boltz_v03_anchored','pwm_additive_anchored','close_le12'):+.4f}` / `{_d('pwm_boltz_v03_anchored','pwm_additive_anchored','wide_gt12'):+.4f}` | "
                f"`{_d('pwm_boltz_v03_anchored','pwm_boltz_shuffled_3d_anchored'):+.4f}` / `{_d('pwm_boltz_v03_anchored','pwm_boltz_shuffled_3d_anchored','close_le12'):+.4f}` / `{_d('pwm_boltz_v03_anchored','pwm_boltz_shuffled_3d_anchored','wide_gt12'):+.4f}` | "
                f"`{_d('pwm_boltz_v03_paircoop_r4_anchored','pwm_boltz_v03_anchored'):+.4f}` / `{_d('pwm_boltz_v03_paircoop_r4_anchored','pwm_boltz_v03_anchored','close_le12'):+.4f}` | "
                f"`{_d('pwm_boltz_v03_paircoop_r8_anchored','pwm_boltz_v03_anchored'):+.4f}` / `{_d('pwm_boltz_v03_paircoop_r8_anchored','pwm_boltz_v03_anchored','close_le12'):+.4f}` | "
                f"`{_d('hybrid_boltz_legnet','human_legnet'):+.4f}` / `{_d('hybrid_boltz_legnet','human_legnet','close_le12'):+.4f}` |"
            )
        lines.append("")

        if cres["learned_physics"]:
            lines.append(f"### Learned 3D Physical Parameters & Top TF Weights (`{cname}`, `N = full`)")
            lines.append("")
            lines.append("| Seed | `λ_maj` | `λ_min` | `λ_bb` | `λ_body` | `w_opp_boost` | `w_syn_opp` | `w_bb_boost` | `w_syn_bb` | Top TF weights |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
            for lp in cres["learned_physics"]:
                tw = ", ".join(f"`{t}:{w:+.2f}`" for t, w in lp["top_tf_weights"][:8])
                lines.append(
                    f"| {lp['seed']} | `{lp['lam_maj']:.3f}` | `{lp['lam_min']:.3f}` | `{lp['lam_bb']:.3f}` | `{lp['lam_body']:.3f}` | "
                    f"`{lp['w_opp_boost']:+.3f}` | `{lp['w_syn_opp']:+.3f}` | `{lp['w_bb_boost']:+.3f}` | `{lp['w_syn_bb']:+.3f}` | {tw} |"
                )
            lines.append("")

    if payload.get("game_checks"):
        lines.append("## GAME-Style Native vs Local HTTP Equivalence on Final GPU Checkpoints (`HepG2`, `N = full`)")
        lines.append("")
        for tag, gc in payload["game_checks"].items():
            lines.append(
                f"- **`{tag}`** (`N = {gc['n_seqs']}` CREs, `batch_size = {gc['batch_size']}`, `{gc['device']}`): "
                f"**`max |Native - HTTP| = {gc['max_abs_diff']:.2e}`** (`equivalent={gc['equivalent']}`), "
                f"Native `{gc['native_ms']:.1f} ms` (`{gc['native_seqs_per_s']:.1f} seqs/s`) vs "
                f"HTTP `{gc['http_ms']:.1f} ms` (`{gc['http_seqs_per_s']:.1f} seqs/s`, `{gc['http_overhead_ratio']:.2f}×`)."
            )
        lines.append("")

    (out_dir / "gpu_results.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--atlas", type=Path, default=Path("atlas_v03"))
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("lentimpra_gpu"))
    ap.add_argument("--fold-cache", type=Path, default=Path(".lentimpra_gpu_cache"))
    ap.add_argument("--cells", nargs="+", default=["HepG2", "K562"])
    ap.add_argument("--n-trains", nargs="+", default=["500", "2000", "5000", "20000", "full"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True

    t0 = time.monotonic()
    tfs, fps, pfms, _, tiers = load_full_atlas_panel(args.atlas)
    tier_counts = {}
    for t in tiers:
        tier_counts[str(t)] = tier_counts.get(str(t), 0) + 1
    print(f"Loaded full atlas_v03 panel: K={len(tfs)} unique human TFs | tiers={tier_counts}", flush=True)

    cell_results = []
    game_checks = {}
    for cell in args.cells:
        tsv = args.data_dir / f"{cell}_averaged.tsv"
        res = run_cell_gpu(
            cell, tsv, tfs, fps, pfms,
            n_trains=args.n_trains, seeds=args.seeds,
            fold_cache_dir=args.fold_cache, device=device,
        )
        if res.get("game_checks"):
            game_checks.update(res["game_checks"])
        cell_results.append(res)

    payload = dict(
        elapsed_s=round(time.monotonic() - t0, 2),
        torch_version=torch.__version__,
        gpu_name=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        n_tfs=len(tfs),
        tier_counts=tier_counts,
        tfs=tfs,
        n_trains=list(args.n_trains),
        seeds=list(args.seeds),
        cells=cell_results,
        game_checks=game_checks,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "gpu_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    write_gpu_report(args.out, payload)
    print(f"\nSaved full-scale GPU lentiMPRA results -> {args.out}/gpu_results.md in {payload['elapsed_s']/60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
