#!/usr/bin/env python3
"""High-throughput allelic-contrast Fiber-seq trainer & evaluator for TFin3D.

Engineered for speed and horizontal/GPU scaling (from 20x chr20 on 4 CPU cores to 1000x WGS on
multi-GPU nodes):
  - Asynchronous producer-consumer streaming shard DataLoader (`--shard-dir`, `--io-workers`,
    `prefetch_factor=4`, `pin_memory=True` on CUDA) so file I/O & RC augmentation run in CPU
    producer workers completely overlapped with GPU/CPU compute.
  - Memory-light on-the-fly scanning (<300 MB RAM even for 1M+ whole-genome het SNPs) with
    fused `[2*B, ...]` paired-haplotype forward passes (`model.forward_allelic_pair`).
  - Supports signed per-TF activator/repressor chromatin opening readout (`use_signed_tf_open`)
    and regularized RC-paired mononucleotide PWM delta (`train_pwm_delta`), plus `.admc3` 16-dinuc.
  - Decoupled genome-wide locus anchor + allelic contrast training (exact Wang...Battle analogue)
    preserving global locus m6A and nucleosome calibration.
  - Automatic multi-thread CPU (`--threads`), CUDA + `bfloat16` AMP, and `torchrun` DDP (`--ddp`).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from fiberseq_layer import (
    FiberSeq3DModel,
    fiberseq_allelic_contrast_loss,
    fiberseq_masked_bce_loss,
    maybe_compile_model,
    pred_m6a_window_acc,
    rc_x8_tensor,
    split_x8_tensor,
)
from fiberseq_mmap import FseqMmapFile, build_fseq_mmap_dataloader, unpack_fseq_u8_to_x8
from fiberseq_shard_loader import build_shard_dataloader
from pilot_fiberseq_121tf_vep_admc3 import (
    DEFAULT_ARM_DIR,
    DEFAULT_ATLAS,
    DEFAULT_PRECOMP_121,
    load_all_unique_tfs_panel,
    parse_locus_arm,
    spearman_r,
)
from pilot_fiberseq_gm12878 import _eval_predictions
from pilot_nucleosome_3d import build_pwm_kernels, pearson_r

BASE = Path(__file__).resolve().parent
DEFAULT_ALLELIC_DATA = Path("/tmp/tfin3d_fiberseq/gm12878_chr20_allelic_256bp.npz")
DEFAULT_OUT_DIR = Path("/tmp/tfin3d_fiberseq/allelic_contrast_runs")
DEFAULT_OUT_JSON = BASE / "diff_footprint_pilot" / "fiberseq_allelic_results.json"

# (run_name, base_arch_arm, mode, warm_start, use_signed_tf_open, train_pwm_delta)
SUITE_ARMS = (
    ("zs_4base_no_nuc", "121tf_4base_no_nuc", "zero_shot", True, False, False),
    ("zs_4base_1d", "121tf_4base_1d", "zero_shot", True, False, False),
    ("zs_4base_3d_pfmc3", "121tf_4base_3d_pfmc3", "zero_shot", True, False, False),
    ("zs_5base_3d_pfmc3", "121tf_5base_3d_pfmc3", "zero_shot", True, False, False),
    ("zs_5base_3d_admc3", "121tf_5base_3d_admc3", "zero_shot", True, False, False),
    ("ctrl_locus_only_5base_3d", "121tf_5base_3d_pfmc3", "locus_only", True, False, False),
    ("ac_ft_4base_no_nuc", "121tf_4base_no_nuc", "allelic_contrast", True, False, False),
    ("ac_ft_4base_3d_pfmc3", "121tf_4base_3d_pfmc3", "allelic_contrast", True, False, False),
    ("ac_ft_5base_3d_pfmc3", "121tf_5base_3d_pfmc3", "allelic_contrast", True, False, False),
    ("ac_ft_5base_3d_admc3", "121tf_5base_3d_admc3", "allelic_contrast", True, False, False),
    ("ac_scratch_5base_3d_pfmc3", "121tf_5base_3d_pfmc3", "allelic_contrast", False, False, False),
    # Signed per-TF activator/repressor readout & regularized RC-paired PWM delta arms
    ("ac_signed_4base_3d_pfmc3", "121tf_4base_3d_pfmc3", "allelic_contrast", True, True, False),
    ("ac_signed_pwmd_4base_3d", "121tf_4base_3d_pfmc3", "allelic_contrast", True, True, True),
    ("ac_signed_5base_3d_pfmc3", "121tf_5base_3d_pfmc3", "allelic_contrast", True, True, False),
    ("ac_signed_5base_3d_admc3", "121tf_5base_3d_admc3", "allelic_contrast", True, True, False),
    ("ac_signed_pwmd_5base_3d_admc3", "121tf_5base_3d_admc3", "allelic_contrast", True, True, True),
)


def _build_mask4(x8: torch.Tensor) -> torch.Tensor:
    """Build [B, 4, L] exact base validity mask for [mA, TomA, mC, GomC] from x8."""
    m_ma = x8[:, 0, :]
    m_toma = x8[:, 3, :]
    is_cg = x8[:, 1, :-1] * x8[:, 2, 1:]
    m_mc = F.pad(is_cg, (0, 1))
    m_gomc = F.pad(is_cg, (1, 0))
    return torch.stack([m_ma, m_toma, m_mc, m_gomc], dim=1)


def _rc_pair_batch(
    x_seq: torch.Tensor,
    y_mod: torch.Tensor,
    mask: torch.Tensor,
    x_5mc: torch.Tensor,
    a_seq: torch.Tensor,
    nuc_f: torch.Tensor,
    f_5mc: torch.Tensor,
    K: int,
    flip_idx: torch.Tensor,
):
    """Exact zero-recompute RC augmentation on selected batch indices (for precomputed features)."""
    if flip_idx.numel() == 0:
        return x_seq, y_mod, mask, x_5mc, a_seq, nuc_f, f_5mc
    x_seq = x_seq.clone()
    y_mod = y_mod.clone()
    mask = mask.clone()
    x_5mc = x_5mc.clone()
    a_seq = a_seq.clone()
    nuc_f = nuc_f.clone()
    f_5mc = f_5mc.clone()

    perm4 = torch.tensor([1, 0, 3, 2], dtype=torch.long, device=x_seq.device)
    x_seq[flip_idx] = x_seq[flip_idx].flip(1).flip(2)
    y_mod[flip_idx] = y_mod[flip_idx].index_select(1, perm4).flip(2)
    mask[flip_idx] = mask[flip_idx].index_select(1, perm4).flip(2)
    x_5mc[flip_idx] = x_5mc[flip_idx].flip(1).flip(2)
    a_sel = a_seq[flip_idx]
    a_seq[flip_idx] = torch.cat([a_sel[:, K:, :], a_sel[:, :K, :]], dim=1).flip(2)
    nuc_f[flip_idx] = nuc_f[flip_idx].flip(2)
    f_5mc[flip_idx] = f_5mc[flip_idx].flip(2)
    return x_seq, y_mod, mask, x_5mc, a_seq, nuc_f, f_5mc


def _split_nuc_f(f_b: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return (f_b[:, 0:1, :], f_b[:, 1:2, :], f_b[:, 2:3, :], f_b[:, 3:4, :])


def load_allelic_splits(d_allelic) -> dict[str, dict]:
    """Load compact float16 haplotype pairs into RAM (~95 MB total for 23,454 chr20 pairs)."""
    packed = {}
    for sp in ("tr", "va", "te"):
        x1_f16 = torch.from_numpy(d_allelic[f"{sp}_x8_hp1"])
        x2_f16 = torch.from_numpy(d_allelic[f"{sp}_x8_hp2"])
        cov1 = torch.from_numpy(d_allelic[f"{sp}_cov_hp1"].astype(np.float32))
        cov2 = torch.from_numpy(d_allelic[f"{sp}_cov_hp2"].astype(np.float32))
        acc1 = torch.from_numpy(d_allelic[f"{sp}_acc100_hp1"].astype(np.float32))
        acc2 = torch.from_numpy(d_allelic[f"{sp}_acc100_hp2"].astype(np.float32))
        cov_prec = (1.0 / (1.0 / cov1.clamp_min(1.0) + 1.0 / cov2.clamp_min(1.0))).clamp_max(25.0)
        act_w = 0.5 + 4.0 * torch.maximum(acc1, acc2)
        w_snp = cov_prec * act_w
        packed[sp] = {
            "x8_1": x1_f16,
            "x8_2": x2_f16,
            "delta_acc": d_allelic[f"{sp}_delta_acc100"].astype(np.float32),
            "delta_5mc": d_allelic[f"{sp}_delta_5mc100"].astype(np.float32),
            "w_snp": w_snp,
        }
    return packed


def load_split_from_shard_dir(split_dir: Path) -> dict:
    """Load a val/test split directory of `.npz` shards (compact float16)."""
    paths = sorted(Path(split_dir).glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No shards in {split_dir}")
    keys = ("x8_hp1", "x8_hp2", "delta_acc100", "delta_5mc100", "cov_hp1", "cov_hp2", "acc100_hp1", "acc100_hp2")
    cols = {k: [] for k in keys}
    for p in paths:
        with np.load(p) as d:
            if len(d["coords"]) == 0:
                continue
            for k in keys:
                cols[k].append(d[k])
    cat = {k: np.concatenate(cols[k], axis=0) for k in keys}
    cov1 = torch.from_numpy(cat["cov_hp1"].astype(np.float32))
    cov2 = torch.from_numpy(cat["cov_hp2"].astype(np.float32))
    acc1 = torch.from_numpy(cat["acc100_hp1"].astype(np.float32))
    acc2 = torch.from_numpy(cat["acc100_hp2"].astype(np.float32))
    cov_prec = (1.0 / (1.0 / cov1.clamp_min(1.0) + 1.0 / cov2.clamp_min(1.0))).clamp_max(25.0)
    return {
        "x8_1": torch.from_numpy(cat["x8_hp1"]),
        "x8_2": torch.from_numpy(cat["x8_hp2"]),
        "delta_acc": cat["delta_acc100"].astype(np.float32),
        "delta_5mc": cat["delta_5mc100"].astype(np.float32),
        "w_snp": cov_prec * (0.5 + 4.0 * torch.maximum(acc1, acc2)),
    }


def load_split_from_fseq(fseq_path: Path) -> dict:
    """Zero-copy mmap wrapper for a single `.fseq` file OR a directory of per-chromosome `.fseq` files."""
    p = Path(fseq_path)
    paths = sorted(p.glob("*.fseq")) if p.is_dir() else [p]
    if not paths:
        raise FileNotFoundError(f"No .fseq files found in {fseq_path}")
    mmaps = [FseqMmapFile(x) for x in paths]
    mmaps = [m for m in mmaps if len(m) > 0]
    if not mmaps:
        return {
            "fseq_mmaps": [],
            "fseq_cum": np.array([0], dtype=np.int64),
            "delta_acc": np.zeros(0, dtype=np.float32),
            "delta_5mc": np.zeros(0, dtype=np.float32),
            "w_snp": torch.zeros(0, dtype=torch.float32),
        }
    cum = np.cumsum([0] + [len(m) for m in mmaps], dtype=np.int64)
    delta_acc = np.concatenate([m.delta_acc100 for m in mmaps], axis=0).astype(np.float32)
    delta_5mc = np.concatenate([m.delta_5mc100 for m in mmaps], axis=0).astype(np.float32)
    w_snp = torch.from_numpy(np.concatenate([m.snp_weights() for m in mmaps], axis=0).astype(np.float32))
    return {
        "fseq_mmap": mmaps[0] if len(mmaps) == 1 else None,
        "fseq_mmaps": mmaps,
        "fseq_cum": cum,
        "delta_acc": delta_acc,
        "delta_5mc": delta_5mc,
        "w_snp": w_snp,
    }


def compute_uniform_pwm_stats(W_pwm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Analytical uniform-background (A=C=G=T=0.25) mean and std for `[2K, 4, k_len]` RC-paired PWMs -> `(K,)`."""
    K = W_pwm.shape[0] // 2
    w = W_pwm[:K].to(dtype=torch.float64)
    pos_mean = w.mean(dim=1)  # [K, k_len]
    pos_var = ((w - pos_mean[:, None, :]) ** 2).mean(dim=1)
    mean = pos_mean.sum(dim=1).to(dtype=torch.float32)
    std = pos_var.sum(dim=1).clamp_min(1e-6).sqrt().to(dtype=torch.float32)
    return mean, std


def load_locus_anchor(d_pre, *, win_len: int = 256) -> dict[str, torch.Tensor]:
    """Central 256-bp crop of precomputed genome-wide chr20:1-41 Mb locus windows (open + closed chromatin)."""
    L_full = int(d_pre["tr_x8"].shape[-1])
    s0 = (L_full - win_len) // 2
    sl = slice(s0, s0 + win_len)
    return {
        "x8": torch.from_numpy(d_pre["tr_x8"][:, :, sl].astype(np.float32)),
        "mask": torch.from_numpy(d_pre["tr_mask"][:, :, sl].astype(np.float32)),
        "a": torch.from_numpy(d_pre["tr_a"][:, :, sl].astype(np.float32)),
        "f": torch.from_numpy(d_pre["tr_f"][:, :, sl].astype(np.float32)),
        "f5": torch.from_numpy(d_pre["tr_f5"][:, :, sl].astype(np.float32)),
    }


def _slice_fseq_mmaps(mmaps: list[FseqMmapFile], cum: np.ndarray, s0: int, s1: int):
    idx = np.arange(s0, s1, dtype=np.int64)
    f_ids = np.searchsorted(cum[1:], idx, side="right")
    loc_ids = idx - cum[f_ids]
    L = mmaps[0].win_len
    n = len(idx)
    s1_a = np.empty((n, L), dtype=np.uint8)
    m1_a = np.empty((n, L), dtype=np.uint8)
    s2_a = np.empty((n, L), dtype=np.uint8)
    m2_a = np.empty((n, L), dtype=np.uint8)
    for fi in np.unique(f_ids):
        sel = f_ids == fi
        rec = mmaps[int(fi)].mmap[loc_ids[sel]]
        s1_a[sel] = rec["seq1"]
        m1_a[sel] = rec["mod1"]
        s2_a[sel] = rec["seq2"]
        m2_a[sel] = rec["mod2"]
    return s1_a, m1_a, s2_a, m2_a


@torch.no_grad()
def evaluate_allelic_split(
    model: FiberSeq3DModel,
    split_data: dict,
    *,
    input_mode: str,
    win_start: int,
    win_end: int,
    device: torch.device,
    use_amp: bool = False,
    batch_size: int = 32,
) -> tuple[dict, np.ndarray]:
    model.eval()
    N = len(split_data["delta_acc"])
    mm = split_data.get("fseq_mmap")
    mmaps = split_data.get("fseq_mmaps")
    cum = split_data.get("fseq_cum")
    preds = []
    for s0 in range(0, N, batch_size):
        s1 = min(s0 + batch_size, N)
        if mm is not None:
            rec = mm.mmap[s0:s1]
            s1_u8 = torch.from_numpy(np.array(rec["seq1"], copy=True)).to(device, non_blocking=True)
            m1_u8 = torch.from_numpy(np.array(rec["mod1"], copy=True)).to(device, non_blocking=True)
            s2_u8 = torch.from_numpy(np.array(rec["seq2"], copy=True)).to(device, non_blocking=True)
            m2_u8 = torch.from_numpy(np.array(rec["mod2"], copy=True)).to(device, non_blocking=True)
            x1 = unpack_fseq_u8_to_x8(s1_u8, m1_u8)
            x2 = unpack_fseq_u8_to_x8(s2_u8, m2_u8)
        elif mmaps:
            s1_a, m1_a, s2_a, m2_a = _slice_fseq_mmaps(mmaps, cum, s0, s1)
            x1 = unpack_fseq_u8_to_x8(
                torch.from_numpy(s1_a).to(device, non_blocking=True),
                torch.from_numpy(m1_a).to(device, non_blocking=True),
            )
            x2 = unpack_fseq_u8_to_x8(
                torch.from_numpy(s2_a).to(device, non_blocking=True),
                torch.from_numpy(m2_a).to(device, non_blocking=True),
            )
        else:
            x1 = split_data["x8_1"][s0:s1].to(device=device, dtype=torch.float32, non_blocking=True)
            x2 = split_data["x8_2"][s0:s1].to(device=device, dtype=torch.float32, non_blocking=True)
        xs1, _, x51 = split_x8_tensor(x1)
        xs2, _, x52 = split_x8_tensor(x2)
        m1 = _build_mask4(x1)
        m2 = _build_mask4(x2)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            l1, l2 = model.forward_allelic_pair(
                xs1, xs2,
                x_5mc_1=x51 if input_mode == "5base" else None,
                x_5mc_2=x52 if input_mode == "5base" else None,
            )
            acc1 = pred_m6a_window_acc(l1.float(), m1, win_start=win_start, win_end=win_end)
            acc2 = pred_m6a_window_acc(l2.float(), m2, win_start=win_start, win_end=win_end)
        preds.append((acc2 - acc1).cpu().numpy())

    dp = np.concatenate(preds, axis=0)
    y = split_data["delta_acc"]
    dm = split_data["delta_5mc"]
    strong = np.abs(y) >= 0.10
    epi_hi = np.abs(dm) >= 0.15
    epi_lo = np.abs(dm) < 0.05
    std_ratio = float(dp.std() / max(float(y.std()), 1e-6))

    metrics = {
        "n_snps": int(N),
        "all_r": round(pearson_r(y, dp), 5),
        "all_rho": round(spearman_r(y, dp), 5),
        "all_mae": round(float(np.abs(y - dp).mean()), 5),
        "effect_std_ratio": round(std_ratio, 4),
        "strong_n": int(strong.sum()),
        "strong_r": round(pearson_r(y[strong], dp[strong]), 5) if int(strong.sum()) >= 5 else None,
        "strong_sign_acc": round(float(np.mean(np.sign(y[strong]) == np.sign(dp[strong]))), 4)
        if int(strong.sum()) >= 5
        else None,
        "genetic_low5mc_n": int(epi_lo.sum()),
        "genetic_low5mc_r": round(pearson_r(y[epi_lo], dp[epi_lo]), 5) if int(epi_lo.sum()) >= 10 else None,
        "epigenetic_hi5mc_n": int(epi_hi.sum()),
        "epigenetic_hi5mc_r": round(pearson_r(y[epi_hi], dp[epi_hi]), 5) if int(epi_hi.sum()) >= 10 else None,
    }
    return metrics, dp


@torch.no_grad()
def evaluate_locus_test(
    model: FiberSeq3DModel,
    d_pre,
    *,
    input_mode: str,
    device: torch.device,
    use_amp: bool = False,
    batch_size: int = 32,
) -> dict:
    """Evaluate zero-regression on held-out chr20:49-63 Mb locus-level m6A (N=800 x 500 bp)."""
    model.eval()
    te_x8 = torch.from_numpy(d_pre["te_x8"])
    te_mask = d_pre["te_mask"]
    te_nuc = d_pre["te_nuc"]
    te_a = torch.from_numpy(d_pre["te_a"])
    te_f = torch.from_numpy(d_pre["te_f"])
    te_f5 = torch.from_numpy(d_pre["te_f5"])

    lg_l, cov_l = [], []
    for s0 in range(0, len(te_x8), batch_size):
        s1 = min(s0 + batch_size, len(te_x8))
        xb = te_x8[s0:s1].to(device, non_blocking=True)
        xs, _, x5 = split_x8_tensor(xb)
        ab = te_a[s0:s1].to(device, non_blocking=True)
        fb = _split_nuc_f(te_f[s0:s1].to(device, non_blocking=True))
        f5b = te_f5[s0:s1].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            lg, _, info = model(
                xs,
                x_5mc=x5 if input_mode == "5base" else None,
                a_seq_precomp=ab,
                nuc_seq_feats=fb,
                f_5mc=f5b if input_mode == "5base" else None,
                return_details=True,
            )
        lg_l.append(lg.float().cpu().numpy())
        if "cov_nuc" in info:
            cov_l.append(info["cov_nuc"].float().cpu().numpy())
    te_lg = np.concatenate(lg_l, axis=0)
    te_cov = np.concatenate(cov_l, axis=0) if cov_l else None
    ev = _eval_predictions(te_lg, d_pre["te_x8"], te_mask, te_nuc, te_cov, input_mode)
    return {
        "m6a_bp_r": ev["m6a_bp_r"],
        "m6a_acc50_r": ev["acc50_pooled_r"],
        "m6a_bce": ev["m6a_bce"],
        "nuc_cov_r": ev["internal_cov_nuc_vs_fibertools_r"],
    }


def paired_bootstrap_r(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, *, B: int = 1000, seed: int = 17) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    ra = pearson_r(y, p_a)
    rb = pearson_r(y, p_b)
    diffs = np.empty(B, dtype=np.float64)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        diffs[b] = pearson_r(y[idx], p_b[idx]) - pearson_r(y[idx], p_a[idx])
    se = float(diffs.std(ddof=1))
    z = float((rb - ra) / max(se, 1e-9))
    return {
        "r_base": round(ra, 5),
        "r_new": round(rb, 5),
        "delta_r": round(rb - ra, 5),
        "boot_se": round(se, 5),
        "z": round(z, 2),
        "p_ge_0": round(float(np.mean(diffs > 0.0)), 4),
    }


def top_tf_shifts(model: FiberSeq3DModel, init_state: dict | None, tfs: list[str], top_k: int = 10) -> dict:
    """Summarize top TF affinity shifts, pioneers, and signed activator/repressor weights."""
    out = {}
    with torch.no_grad():
        if model.head.w_tf_open_m6a is not None:
            w_open = model.head.w_tf_open_m6a.detach().cpu().numpy()
            out["signed_activators"] = [(tfs[i], round(float(w_open[i]), 4)) for i in np.argsort(-w_open)[:top_k]]
            out["signed_repressors"] = [(tfs[i], round(float(w_open[i]), 4)) for i in np.argsort(w_open)[:top_k]]
        if init_state is not None:
            cur_bias = model.coocc.aff_bias.detach().cpu().numpy()
            old_bias = init_state["coocc.aff_bias"].cpu().numpy()
            db = cur_bias - old_bias
            out["aff_bias_up"] = [(tfs[i], round(float(db[i]), 4)) for i in np.argsort(-db)[:top_k]]
            out["aff_bias_down"] = [(tfs[i], round(float(db[i]), 4)) for i in np.argsort(db)[:top_k]]
            if model.coocc.nucleosome is not None and model.coocc.nucleosome.raw_pioneer_evict is not None:
                cur_p = F.softplus(model.coocc.nucleosome.raw_pioneer_evict.detach().cpu()).numpy()
                old_p = F.softplus(init_state["coocc.nucleosome.raw_pioneer_evict"].cpu()).numpy()
                dp = cur_p - old_p
                out["top_pioneers_final"] = [(tfs[i], round(float(cur_p[i]), 4)) for i in np.argsort(-cur_p)[:top_k]]
                out["pioneer_evict_up"] = [(tfs[i], round(float(dp[i]), 4)) for i in np.argsort(-dp)[:top_k]]
    return out


def run_one_arm(
    run_name: str,
    base_arch_arm: str,
    mode: str,
    warm_start: bool,
    use_signed_tf_open: bool,
    train_pwm_delta: bool,
    packed: dict,
    shard_tr_dir: Path | None,
    fseq_tr_path: Path | None,
    locus_anchor: dict[str, torch.Tensor],
    d_pre,
    tfs: list[str],
    W_pwm: torch.Tensor,
    fps: list[dict],
    pwm_means: torch.Tensor,
    pwm_stds: torch.Tensor,
    arm_dir: Path,
    out_dir: Path,
    *,
    win_len: int,
    contrast_len: int,
    n_steps: int,
    epochs: int,
    epoch_pairs: int,
    batch_size: int,
    anchor_batch_size: int,
    io_workers: int,
    lr: float,
    lambda_anchor: float,
    lambda_locus_pair: float,
    lambda_allelic: float,
    lambda_base_diff: float,
    lambda_corr: float,
    seed: int,
    device: torch.device,
    use_amp: bool,
    ddp_rank: int = 0,
    ddp_world: int = 1,
    init_checkpoint: Path | None = None,
    reset_tf_open: bool = False,
    learn_linker_edge: bool = False,
    use_compile: bool = False,
) -> tuple[dict, np.ndarray]:
    t0 = time.perf_counter()
    torch.manual_seed(seed + ddp_rank)
    rng = np.random.default_rng(seed + ddp_rank)

    input_mode, use_nuc, nuc_mode, use_dinuc = parse_locus_arm(base_arch_arm)
    K = W_pwm.shape[0] // 2
    half = win_len // 2
    c_half = contrast_len // 2
    win_start, win_end = half - c_half, half + c_half

    base_model = FiberSeq3DModel(
        W_pwm,
        fps,
        pwm_means=pwm_means,
        pwm_stds=pwm_stds,
        input_mode=input_mode,
        use_dinuc=use_dinuc,
        use_signed_tf_open=use_signed_tf_open,
        train_pwm_delta=train_pwm_delta,
        use_nucleosome=use_nuc,
        nucleosome_mode=nuc_mode,
        decouple_active_eviction=True,
        enforce_nuc_blocking=True,
        learn_linker_edge=learn_linker_edge,
        init_alpha_nuc=0.05,
        train_footprints=False,
        n_steps=n_steps,
        seed=seed,
    ).to(device)

    init_state = None
    ckpt_path = init_checkpoint if (init_checkpoint is not None and init_checkpoint.exists()) else (arm_dir / f"state_{base_arch_arm}.pt")
    if (init_checkpoint is not None and init_checkpoint.exists()) or (warm_start and ckpt_path.exists()):
        sd = torch.load(ckpt_path, map_location=device, weights_only=True)
        # strict=False seamlessly preserves zero-initialized w_tf_open / W_pwm_delta_fwd / linker edge!
        base_model.load_state_dict(sd, strict=False)
        if reset_tf_open:
            with torch.no_grad():
                if base_model.head.w_tf_open_m6a is not None:
                    base_model.head.w_tf_open_m6a.zero_()
                if base_model.head.w_tf_open_m5c is not None:
                    base_model.head.w_tf_open_m5c.zero_()
        init_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    elif use_nuc and base_model.coocc.nucleosome is not None:
        with torch.no_grad():
            base_model.coocc.nucleosome.w_gc.fill_(0.0)
            if locus_anchor is not None:
                x0 = locus_anchor["x8"][:64].to(device=device, dtype=torch.float32)
                xs0, _, x50 = split_x8_tensor(x0)
                base_model.calibrate_nucleosome(
                    xs0,
                    x_5mc=x50 if input_mode == "5base" else None,
                    a_seq_precomp=locus_anchor["a"][:64].to(device),
                    nuc_seq_feats=_split_nuc_f(locus_anchor["f"][:64].to(device)),
                    f_5mc=locus_anchor["f5"][:64].to(device) if input_mode == "5base" else None,
                )
            elif len(packed["va"]["delta_acc"]) > 0:
                mm_v = packed["va"].get("fseq_mmap")
                mmaps_v = packed["va"].get("fseq_mmaps")
                n0 = min(64, len(packed["va"]["delta_acc"]))
                if mm_v is not None:
                    rec = mm_v.mmap[:n0]
                    x0 = unpack_fseq_u8_to_x8(
                        torch.from_numpy(np.array(rec["seq1"], copy=True)).to(device),
                        torch.from_numpy(np.array(rec["mod1"], copy=True)).to(device),
                    )
                elif mmaps_v:
                    s1_a, m1_a, _, _ = _slice_fseq_mmaps(mmaps_v, packed["va"]["fseq_cum"], 0, n0)
                    x0 = unpack_fseq_u8_to_x8(torch.from_numpy(s1_a).to(device), torch.from_numpy(m1_a).to(device))
                else:
                    x0 = packed["va"]["x8_1"][:n0].to(device=device, dtype=torch.float32)
                xs0, _, x50 = split_x8_tensor(x0)
                base_model.calibrate_nucleosome(xs0, x_5mc=x50 if input_mode == "5base" else None)

    exec_model = maybe_compile_model(base_model, device, use_compile)
    is_compiled = exec_model is not base_model
    model = DDP(exec_model, device_ids=[device.index] if device.type == "cuda" else None) if ddp_world > 1 else exec_model
    train_seqs_per_s = 0.0
    history = []
    va_final = None

    if mode != "zero_shot":
        l_anc = float(lambda_anchor) if locus_anchor is not None else 0.0
        l_loc_p = float(lambda_locus_pair)
        l_all = float(lambda_allelic) if mode == "allelic_contrast" else 0.0
        l_bd = float(lambda_base_diff) if mode == "allelic_contrast" else 0.0
        l_cor = float(lambda_corr) if mode == "allelic_contrast" else 0.0

        eff_lr = lr if warm_start else lr * 2.5
        reg_params = [
            p for n, p in model.named_parameters()
            if p.requires_grad and ("W_dinuc" in n or "W_5mc" in n or "W_pwm_delta" in n)
        ]
        signed_params = [
            p for n, p in model.named_parameters()
            if p.requires_grad and ("w_tf_open" in n or "raw_signed_patch" in n)
        ]
        reg_ids = {id(p) for p in reg_params} | {id(p) for p in signed_params}
        other_params = [p for p in model.parameters() if p.requires_grad and id(p) not in reg_ids]
        param_groups = [{"params": other_params, "lr": eff_lr, "weight_decay": 1e-4}]
        if reg_params:
            param_groups.append({"params": reg_params, "lr": eff_lr * 0.5, "weight_decay": 2e-2})
        if signed_params:
            param_groups.append({"params": signed_params, "lr": eff_lr * 2.0, "weight_decay": 1e-3})
        opt = torch.optim.AdamW(param_groups)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=eff_lr * 0.1)

        shard_ds, shard_loader = None, None
        is_fseq_stream = False
        if fseq_tr_path is not None:
            is_fseq_stream = True
            shard_ds, shard_loader = build_fseq_mmap_dataloader(
                fseq_tr_path,
                batch_size=batch_size,
                num_workers=io_workers,
                prefetch_factor=4,
                pin_memory=(device.type == "cuda"),
                rc_augment=True,
                shuffle=True,
                max_pairs_epoch=epoch_pairs,
                ddp_rank=ddp_rank,
                ddp_world=ddp_world,
                seed=seed,
            )
        elif shard_tr_dir is not None:
            shard_ds, shard_loader = build_shard_dataloader(
                shard_tr_dir,
                batch_size=batch_size,
                num_workers=io_workers,
                prefetch_factor=4,
                pin_memory=(device.type == "cuda"),
                rc_augment=True,
                shuffle=True,
                max_pairs_epoch=epoch_pairs,
                ddp_rank=ddp_rank,
                ddp_world=ddp_world,
                seed=seed,
            )

        N_anc = len(locus_anchor["x8"]) if locus_anchor is not None else 0
        best_score = -1e9
        best_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
        tot_train_seqs = 0
        t_train = time.perf_counter()

        for ep in range(1, epochs + 1):
            model.train()
            ep_stats = {"loss_total": 0.0, "loss_anchor": 0.0, "loss_allelic": 0.0, "loss_corr": 0.0}
            n_b = 0

            if shard_loader is not None and shard_ds is not None:
                shard_ds.set_epoch(ep)
                if is_fseq_stream:
                    batch_iter = (("fseq", b) for b in shard_loader)
                else:
                    batch_iter = (("shard", b) for b in shard_loader)
            else:
                tr = packed["tr"]
                N_tr = len(tr["delta_acc"])
                n_per_ep = min(N_tr, epoch_pairs) if epoch_pairs > 0 else N_tr
                perm_all = rng.permutation(N_tr)[:n_per_ep]
                perm = perm_all[ddp_rank::ddp_world]

                def _ram_iter():
                    for s0 in range(0, len(perm), batch_size):
                        idx = perm[s0 : s0 + batch_size]
                        if len(idx) < 4:
                            continue
                        idx_t = torch.from_numpy(idx)
                        yield ("ram", (tr["x8_1"][idx_t], tr["x8_2"][idx_t], tr["w_snp"][idx_t]))

                batch_iter = _ram_iter()

            for kind, batch_payload in batch_iter:
                if kind == "fseq":
                    s1_u8, m1_u8, s2_u8, m2_u8, w_raw = batch_payload
                    s1_d = s1_u8.to(device, non_blocking=True)
                    m1_d = m1_u8.to(device, non_blocking=True)
                    s2_d = s2_u8.to(device, non_blocking=True)
                    m2_d = m2_u8.to(device, non_blocking=True)
                    x1 = unpack_fseq_u8_to_x8(s1_d, m1_d)
                    x2 = unpack_fseq_u8_to_x8(s2_d, m2_d)
                    w_snp = w_raw.to(device=device, dtype=torch.float32, non_blocking=True)
                else:
                    x1_raw, x2_raw, w_raw = batch_payload
                    x1 = x1_raw.to(device=device, dtype=torch.float32, non_blocking=True)
                    x2 = x2_raw.to(device=device, dtype=torch.float32, non_blocking=True)
                    w_snp = w_raw.to(device=device, dtype=torch.float32, non_blocking=True)
                    if kind == "ram":
                        flip_mask = torch.from_numpy(rng.random(len(x1)) < 0.5).to(device)
                        if bool(flip_mask.any()):
                            x1 = torch.where(flip_mask[:, None, None], rc_x8_tensor(x1), x1)
                            x2 = torch.where(flip_mask[:, None, None], rc_x8_tensor(x2), x2)

                xs1, y1, x51 = split_x8_tensor(x1)
                xs2, y2, x52 = split_x8_tensor(x2)
                m1 = _build_mask4(x1)
                m2 = _build_mask4(x2)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    l1, l2 = base_model.forward_allelic_pair(
                        xs1, xs2,
                        x_5mc_1=x51 if input_mode == "5base" else None,
                        x_5mc_2=x52 if input_mode == "5base" else None,
                    ) if (ddp_world == 1 and not is_compiled) else model(
                        torch.cat([xs1, xs2], dim=0),
                        x_5mc=torch.cat([x51, x52], dim=0) if input_mode == "5base" else None,
                    )[0].chunk(2, dim=0)

                    loss_pair, st = fiberseq_allelic_contrast_loss(
                        l1.float(), l2.float(), y1, y2, m1, m2,
                        input_mode=input_mode,
                        lambda_locus=l_loc_p,
                        lambda_allelic=l_all,
                        lambda_base_diff=l_bd,
                        lambda_corr=l_cor,
                        win_start=win_start,
                        win_end=win_end,
                        snp_weights=w_snp,
                    )

                    if locus_anchor is not None and l_anc > 0.0 and N_anc > 0:
                        a_idx = torch.from_numpy(rng.integers(0, N_anc, size=anchor_batch_size))
                        ax8 = locus_anchor["x8"][a_idx].to(device, non_blocking=True)
                        amask = locus_anchor["mask"][a_idx].to(device, non_blocking=True)
                        aa = locus_anchor["a"][a_idx].to(device, non_blocking=True)
                        af = locus_anchor["f"][a_idx].to(device, non_blocking=True)
                        af5 = locus_anchor["f5"][a_idx].to(device, non_blocking=True)
                        axs, ay, ax5 = split_x8_tensor(ax8)
                        a_flip = torch.nonzero(torch.from_numpy(rng.random(anchor_batch_size) < 0.5).to(device), as_tuple=False).squeeze(-1)
                        axs, ay, amask, ax5, aa, af, af5 = _rc_pair_batch(axs, ay, amask, ax5, aa, af, af5, K, a_flip)
                        lg_anc, _ = model(
                            axs,
                            x_5mc=ax5 if input_mode == "5base" else None,
                            a_seq_precomp=aa,
                            nuc_seq_feats=_split_nuc_f(af),
                            f_5mc=af5 if input_mode == "5base" else None,
                        )
                        loss_anc, _ = fiberseq_masked_bce_loss(
                            lg_anc.float(), ay, amask, input_mode=input_mode,
                        )
                        loss = loss_pair + l_anc * loss_anc
                        ep_stats["loss_anchor"] += float(loss_anc.detach())
                        anc_n = anchor_batch_size
                    else:
                        loss = loss_pair
                        anc_n = 0

                loss.backward()
                torch.nn.utils.clip_grad_norm_(base_model.parameters(), 2.0)
                opt.step()

                ep_stats["loss_total"] += float(loss.detach())
                ep_stats["loss_allelic"] += st["loss_allelic"]
                ep_stats["loss_corr"] += st["loss_corr"]
                n_b += 1
                tot_train_seqs += (2 * len(x1) + anc_n) * ddp_world

            sched.step()
            for k_s in ep_stats:
                ep_stats[k_s] = round(ep_stats[k_s] / max(n_b, 1), 5)

            if ddp_rank == 0:
                va_m, _ = evaluate_allelic_split(
                    base_model, packed["va"], input_mode=input_mode, win_start=win_start, win_end=win_end,
                    device=device, use_amp=use_amp, batch_size=32,
                )
                sel_score = va_m["all_r"] if mode == "allelic_contrast" else -ep_stats["loss_anchor"]
                if sel_score > best_score:
                    best_score = sel_score
                    best_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
                    va_final = va_m
                history.append({"ep": ep, **ep_stats, "val_all_r": va_m["all_r"], "val_strong_r": va_m["strong_r"]})

        train_seqs_per_s = tot_train_seqs / max(time.perf_counter() - t_train, 1e-6)
        if ddp_rank == 0:
            base_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    if ddp_rank != 0:
        return {}, np.zeros(0, dtype=np.float32)

    if va_final is None:
        va_final, _ = evaluate_allelic_split(
            base_model, packed["va"], input_mode=input_mode, win_start=win_start, win_end=win_end,
            device=device, use_amp=use_amp, batch_size=32,
        )
    te_allelic, te_dp = evaluate_allelic_split(
        base_model, packed["te"], input_mode=input_mode, win_start=win_start, win_end=win_end,
        device=device, use_amp=use_amp, batch_size=32,
    )
    te_locus = (
        evaluate_locus_test(base_model, d_pre, input_mode=input_mode, device=device, use_amp=use_amp)
        if d_pre is not None else {}
    )

    nuc_params = {}
    if use_nuc and base_model.coocc.nucleosome is not None:
        nuc = base_model.coocc.nucleosome
        nuc_params = {
            "alpha_nuc": round(float(nuc.alpha_nuc().detach()), 4),
            "w_arm_mask": round(float(nuc.w_arm_mask().detach()), 4),
            "w_gyre": None if nuc.w_gyre() is None else round(float(nuc.w_gyre().detach()), 4),
            "edge_gain": None if nuc.linker_edge_gain() is None else round(float(nuc.linker_edge_gain().detach()), 4),
            "edge_pos_bp": None if nuc.linker_edge_pos() is None else round(float(nuc.linker_edge_pos().detach()), 2),
        }

    res = {
        "run_name": run_name,
        "base_arch": base_arch_arm,
        "mode": mode,
        "warm_start": warm_start,
        "reset_tf_open": reset_tf_open,
        "learn_linker_edge": learn_linker_edge,
        "use_signed_tf_open": use_signed_tf_open,
        "train_pwm_delta": train_pwm_delta,
        "n_steps": n_steps,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "train_seqs_per_s": round(train_seqs_per_s, 1),
        "val_allelic": va_final,
        "test_allelic": te_allelic,
        "test_locus": te_locus,
        "learned_nuc": nuc_params,
        "tf_shifts": top_tf_shifts(base_model, init_state, tfs) if mode == "allelic_contrast" else {},
        "history": history,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    if mode != "zero_shot":
        torch.save({k: v.detach().cpu() for k, v in base_model.state_dict().items()}, out_dir / f"state_{run_name}.pt")
    np.save(out_dir / f"test_dp_{run_name}.npy", te_dp.astype(np.float32))
    (out_dir / f"res_{run_name}.json").write_text(json.dumps(res, indent=2) + "\n")
    loc_str = (
        f" | TE_LOCUS bp_r={te_locus['m6a_bp_r']:.4f} acc50_r={te_locus['m6a_acc50_r']:.4f} nuc_r={te_locus['nuc_cov_r']}"
        if te_locus else ""
    )
    print(
        f"[{run_name}] {res['elapsed_s']:.1f}s ({res['train_seqs_per_s']:.0f} seq/s) | "
        f"TE_VEP all_r={te_allelic['all_r']:.4f} rho={te_allelic['all_rho']:.4f} "
        f"strong_r={te_allelic['strong_r']} sign={te_allelic['strong_sign_acc']} "
        f"gen_r={te_allelic['genetic_low5mc_r']} std_rat={te_allelic['effect_std_ratio']:.3f}{loc_str}",
        flush=True,
    )
    return res, te_dp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--allelic-data", type=Path, default=DEFAULT_ALLELIC_DATA)
    ap.add_argument("--fseq-dir", type=Path, default=None, help="Zero-copy mmap .fseq directory (tr.fseq/va.fseq/te.fseq; 1 KB/pair).")
    ap.add_argument("--shard-dir", type=Path, default=None, help="Stream training directly from producer-consumer .npz shards.")
    ap.add_argument("--io-workers", type=int, default=2, help="CPU producer workers for --fseq-dir / --shard-dir DataLoader.")
    ap.add_argument("--precomp-locus", type=Path, default=DEFAULT_PRECOMP_121)
    ap.add_argument("--atlas", type=Path, default=DEFAULT_ATLAS)
    ap.add_argument("--arm-dir", type=Path, default=DEFAULT_ARM_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--ddp", action="store_true", help="Enable torchrun DistributedDataParallel.")
    ap.add_argument("--n-steps", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--epoch-pairs", type=int, default=1536, help="Uniform random training pairs/epoch (0=all).")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--anchor-batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.006)
    ap.add_argument("--lambda-anchor", type=float, default=1.0)
    ap.add_argument("--lambda-locus-pair", type=float, default=0.25)
    ap.add_argument("--lambda-allelic", type=float, default=4.0)
    ap.add_argument("--lambda-base-diff", type=float, default=1.5)
    ap.add_argument("--lambda-corr", type=float, default=1.2)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--init-checkpoint", type=Path, default=None, help="Optional Phase-1 checkpoint to initialize from (e.g. single-molecule .fmol pretrain).")
    ap.add_argument("--reset-tf-open", action="store_true", help="Zero-init w_tf_open weights after loading --init-checkpoint (prevents locus bias leaking into allelic contrast).")
    ap.add_argument("--learn-linker-edge", action="store_true", help="Enable learnable symmetric 3D 1KX5 linker-exit radial modulation.")
    ap.add_argument("--bf16", action="store_true", help="Enable CUDA bfloat16 AMP (default: TF32/fp32 on CUDA, faster and higher precision on Ampere/Ada without Triton).")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile (Inductor C++/Triton fusion; ~1.6x CPU / ~2-3x GPU speedup).")
    ap.add_argument("--arms", nargs="*", default=None, help="Optional subset of SUITE_ARMS run names.")
    ap.add_argument("--skip-existing", action="store_true", help="Reload already-completed arms from --out-dir.")
    args = ap.parse_args()

    ddp_rank, ddp_world = 0, 1
    if args.ddp and "RANK" in os.environ:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        ddp_rank = dist.get_rank()
        ddp_world = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.cuda.set_device(device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_amp = (device.type == "cuda") and bool(args.bf16)
    if device.type == "cpu":
        torch.set_num_threads(max(1, args.threads // ddp_world))

    if ddp_rank == 0:
        print(
            f"Device={device} (amp={use_amp}, ddp_world={ddp_world}, cpu_threads={torch.get_num_threads()}, "
            f"fseq_dir={args.fseq_dir}, shard_dir={args.shard_dir}, io_workers={args.io_workers}) | "
            f"n_steps={args.n_steps}, epochs={args.epochs}, epoch_pairs={args.epoch_pairs}, bs={args.batch_size}",
            flush=True,
        )

    d_pre = (
        np.load(args.precomp_locus, allow_pickle=True)
        if (args.precomp_locus is not None and args.precomp_locus.exists()) else None
    )
    shard_tr_dir = None
    fseq_tr_path = None
    if args.fseq_dir is not None:
        manifest_path = args.fseq_dir / "manifest.json"
        allelic_stats = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        win_len = int(allelic_stats.get("win_len", 256))
        contrast_len = int(allelic_stats.get("contrast_len", 100))
        tr_cand = args.fseq_dir / "tr.fseq"
        va_cand = args.fseq_dir / "va.fseq"
        te_cand = args.fseq_dir / "te.fseq"
        fseq_tr_path = tr_cand if tr_cand.exists() else (args.fseq_dir / "tr")
        packed = {
            "va": load_split_from_fseq(va_cand if va_cand.exists() else (args.fseq_dir / "va")),
            "te": load_split_from_fseq(te_cand if te_cand.exists() else (args.fseq_dir / "te")),
        }
    elif args.shard_dir is not None:
        manifest_path = args.shard_dir / "manifest.json"
        allelic_stats = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        win_len = int(allelic_stats.get("win_len", 256))
        contrast_len = int(allelic_stats.get("contrast_len", 100))
        shard_tr_dir = args.shard_dir / "tr"
        packed = {
            "va": load_split_from_shard_dir(args.shard_dir / "va"),
            "te": load_split_from_shard_dir(args.shard_dir / "te"),
        }
    else:
        d_allelic = np.load(args.allelic_data, allow_pickle=True)
        allelic_stats = json.loads(str(d_allelic["stats_json"]))
        win_len = int(allelic_stats.get("win_len", d_allelic["tr_x8_hp1"].shape[-1]))
        contrast_len = int(allelic_stats.get("contrast_len", 100))
        packed = load_allelic_splits(d_allelic)

    tfs, pfms, fps = load_all_unique_tfs_panel(args.atlas)
    W_pwm = build_pwm_kernels(pfms, k_len=21)
    if d_pre is not None:
        pwm_means = torch.from_numpy(d_pre["pwm_means"])
        pwm_stds = torch.from_numpy(d_pre["pwm_stds"])
        locus_anchor = load_locus_anchor(d_pre, win_len=win_len)
    else:
        pwm_means, pwm_stds = compute_uniform_pwm_stats(W_pwm)
        locus_anchor = None

    selected = SUITE_ARMS if not args.arms else [a for a in SUITE_ARMS if a[0] in set(args.arms)]
    results = {}
    preds = {}
    t_suite = time.perf_counter()
    for run_name, base_arch, mode, warm_start, use_signed, train_pwmd in selected:
        res_file = args.out_dir / f"res_{run_name}.json"
        dp_file = args.out_dir / f"test_dp_{run_name}.npy"
        if args.skip_existing and res_file.exists() and dp_file.exists():
            if ddp_rank == 0:
                res = json.loads(res_file.read_text())
                dp = np.load(dp_file)
                results[run_name] = res
                preds[run_name] = dp
                te_a = res["test_allelic"]
                te_l = res.get("test_locus") or {}
                loc_str = (
                    f" | TE_LOCUS bp_r={te_l['m6a_bp_r']:.4f} acc50_r={te_l['m6a_acc50_r']:.4f} nuc_r={te_l['nuc_cov_r']}"
                    if te_l else ""
                )
                print(
                    f"[{run_name}] CACHED | TE_VEP all_r={te_a['all_r']:.4f} rho={te_a['all_rho']:.4f} "
                    f"strong_r={te_a['strong_r']} sign={te_a['strong_sign_acc']} "
                    f"gen_r={te_a['genetic_low5mc_r']} std_rat={te_a['effect_std_ratio']:.3f}{loc_str}",
                    flush=True,
                )
            continue
        res, dp = run_one_arm(
            run_name, base_arch, mode, warm_start, use_signed, train_pwmd,
            packed, shard_tr_dir, fseq_tr_path, locus_anchor, d_pre, tfs, W_pwm, fps, pwm_means, pwm_stds, args.arm_dir, args.out_dir,
            win_len=win_len, contrast_len=contrast_len,
            n_steps=args.n_steps, epochs=args.epochs, epoch_pairs=args.epoch_pairs,
            batch_size=args.batch_size, anchor_batch_size=args.anchor_batch_size, io_workers=args.io_workers,
            lr=args.lr,
            lambda_anchor=args.lambda_anchor, lambda_locus_pair=args.lambda_locus_pair,
            lambda_allelic=args.lambda_allelic, lambda_base_diff=args.lambda_base_diff,
            lambda_corr=args.lambda_corr,
            seed=args.seed, device=device, use_amp=use_amp,
            ddp_rank=ddp_rank, ddp_world=ddp_world,
            init_checkpoint=args.init_checkpoint,
            reset_tf_open=args.reset_tf_open,
            learn_linker_edge=args.learn_linker_edge,
            use_compile=args.compile,
        )
        if ddp_rank == 0:
            results[run_name] = res
            preds[run_name] = dp

    if ddp_rank == 0:
        y_te = packed["te"]["delta_acc"]
        strong_te = np.abs(y_te) >= 0.10
        gen_te = np.abs(packed["te"]["delta_5mc"]) < 0.05
        comparisons = [
            ("zs_4base_3d_pfmc3", "ac_signed_4base_3d_pfmc3"),
            ("ac_ft_4base_3d_pfmc3", "ac_signed_4base_3d_pfmc3"),
            ("zs_4base_3d_pfmc3", "ac_signed_pwmd_4base_3d"),
            ("ac_ft_4base_3d_pfmc3", "ac_signed_pwmd_4base_3d"),
            ("zs_5base_3d_pfmc3", "ac_ft_5base_3d_pfmc3"),
            ("ctrl_locus_only_5base_3d", "ac_ft_5base_3d_pfmc3"),
            ("ac_ft_5base_3d_pfmc3", "ac_signed_5base_3d_pfmc3"),
            ("zs_5base_3d_pfmc3", "ac_signed_5base_3d_pfmc3"),
            ("zs_5base_3d_admc3", "ac_signed_pwmd_5base_3d_admc3"),
            ("ac_ft_5base_3d_admc3", "ac_signed_pwmd_5base_3d_admc3"),
        ]
        boot_all, boot_strong, boot_gen = {}, {}, {}
        for a, b in comparisons:
            if a in preds and b in preds:
                key = f"{b}__vs__{a}"
                boot_all[key] = paired_bootstrap_r(y_te, preds[a], preds[b], B=1000, seed=args.seed)
                if int(strong_te.sum()) >= 5:
                    boot_strong[key] = paired_bootstrap_r(
                        y_te[strong_te], preds[a][strong_te], preds[b][strong_te], B=1000, seed=args.seed
                    )
                if int(gen_te.sum()) >= 10:
                    boot_gen[key] = paired_bootstrap_r(
                        y_te[gen_te], preds[a][gen_te], preds[b][gen_te], B=1000, seed=args.seed
                    )

        summary = {
            "hardware": {
                "device": str(device),
                "amp_bf16": use_amp,
                "ddp_world": ddp_world,
                "cpu_threads": torch.get_num_threads(),
                "shard_streaming": args.shard_dir is not None,
                "io_workers": args.io_workers,
                "n_steps": args.n_steps,
                "epochs": args.epochs,
                "epoch_pairs": args.epoch_pairs,
                "batch_size": args.batch_size,
                "anchor_batch_size": args.anchor_batch_size,
                "lr": args.lr,
                "suite_wall_s": round(time.perf_counter() - t_suite, 2),
            },
            "extraction_stats": allelic_stats,
            "arms": results,
            "paired_bootstrap_all_snps": boot_all,
            "paired_bootstrap_strong_snps": boot_strong,
            "paired_bootstrap_genetic_snps": boot_gen,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\nWrote allelic-contrast suite summary to {args.out_json} in {summary['hardware']['suite_wall_s']:.1f}s", flush=True)
        print(f"\nKEY PAIRED BOOTSTRAP (ALL {len(y_te):,} HELD-OUT SNPs):", flush=True)
        for k, v in boot_all.items():
            print(f"  {k}: {v['r_base']:.4f} -> {v['r_new']:.4f} (delta={v['delta_r']:+.4f}, z={v['z']:+.2f})", flush=True)
        print("\nKEY PAIRED BOOTSTRAP (GENETIC |d5mC|<0.05, N=%d):" % int(gen_te.sum()), flush=True)
        for k, v in boot_gen.items():
            print(f"  {k}: {v['r_base']:.4f} -> {v['r_new']:.4f} (delta={v['delta_r']:+.4f}, z={v['z']:+.2f})", flush=True)
        print("\nKEY PAIRED BOOTSTRAP (STRONG ALLELIC |dAcc|>=0.10, N=%d):" % int(strong_te.sum()), flush=True)
        for k, v in boot_strong.items():
            print(f"  {k}: {v['r_base']:.4f} -> {v['r_new']:.4f} (delta={v['delta_r']:+.4f}, z={v['z']:+.2f})", flush=True)

    if ddp_world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
