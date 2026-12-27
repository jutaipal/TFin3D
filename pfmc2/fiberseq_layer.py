"""Differentiable 4-base & 5-base Fiber-seq 3D C=10 chromatin layer for TFin3D.

Supports:
  1. Exact 8-row Fiber-seq tensor layout matching PFMC3_ADMC3_SPEC.md:
       [A, C, G, T, mA, TomA, mC, GomC]  (RC_PERM_8 = [3, 2, 1, 0, 5, 4, 7, 6])
  2. Dual input modes sharing the exact same TFin3D C=10 TF + 1KX5 nucleosome biophysical core:
       - input_mode="4base": input is [A, C, G, T]; predicts all 4 modification rows [mA, TomA, mC, GomC].
       - input_mode="5base": input is [A, C, G, T] + endogenous [mC, GomC] (adds RC-equivariant
         per-TF 5mC delta-affinity W_5mc and nucleosome 5mC stiffness w_5mc); predicts [mA, TomA]
         (mC/GomC are strictly inputs, never targets, preventing leakage).
  3. FiberSeqReadoutHead: RC-paired C=10 3D methyltransferase steric probe kernels reading the
     shared DNA occupancy fields O_tf [B, 10, L] and O_nuc [B, 10, L] + narrow 7-bp enzyme sequence
     preference, trained with exact base-masked binary cross-entropy.
"""
from __future__ import annotations

from pathlib import Path
import sysconfig
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from admc3 import RC_PERM_8, RC_PERM_16
from diff_footprint import N_CHANNELS, RC_PERM_10
from fiberseq_kmer_bg import FiberSeqKmerBackgroundLayer
from torch_diff_footprint import DiffFootprintCooccupancyLayer


def maybe_compile_model(model: nn.Module, device: torch.device, enabled: bool) -> nn.Module:
    """Wrap `model` with `torch.compile` when requested, falling back cleanly if CUDA Triton headers are missing."""
    if not enabled:
        return model
    if device.type == "cuda":
        inc_dir = sysconfig.get_path("include") or ""
        if not (Path(inc_dir) / "Python.h").exists():
            print(
                f"[warn] --compile requested on CUDA, but {inc_dir}/Python.h (python3-dev) is missing; "
                "falling back to eager CUDA mode.",
                flush=True,
            )
            return model
    return torch.compile(model)


def rc_x8_tensor(x8: torch.Tensor) -> torch.Tensor:
    """Exact reverse-complement of [B, 8, L] tensor [A, C, G, T, mA, TomA, mC, GomC]."""
    perm = torch.tensor(RC_PERM_8, dtype=torch.long, device=x8.device)
    return x8.index_select(1, perm).flip(2)


def rc_mod4_tensor(y4: torch.Tensor) -> torch.Tensor:
    """Exact reverse-complement of [B, 4, L] modification tensor [mA, TomA, mC, GomC]."""
    perm = torch.tensor([1, 0, 3, 2], dtype=torch.long, device=y4.device)
    return y4.index_select(1, perm).flip(2)


def split_x8_tensor(x8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split [B, 8, L] into (x_seq [B,4,L], y_mod4 [B,4,L], x_5mc [B,2,L])."""
    return x8[:, 0:4, :], x8[:, 4:8, :], x8[:, 6:8, :]


def seq4_to_dinuc16(x_seq: torch.Tensor) -> torch.Tensor:
    """Convert [B, 4, L] one-hot ACGT into [B, 16, L-1] adjacent dinucleotide indicators (AA..TT)."""
    B, _, L = x_seq.shape
    return (x_seq[:, :, :-1].unsqueeze(2) * x_seq[:, :, 1:].unsqueeze(1)).reshape(B, 16, L - 1)


def fiberseq_masked_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    input_mode: str = "4base",
    w_5mc_loss: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact base-masked BCE loss over [mA, TomA, mC, GomC].

    In `4base` mode: scores mA/TomA (channels 0,1) + w_5mc_loss * mC/GomC (channels 2,3).
    In `5base` mode: scores ONLY mA/TomA (channels 0,1) since mC/GomC are inputs.
    """
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    m_m6a = mask[:, 0:2, :]
    loss_m6a = (bce[:, 0:2, :] * m_m6a).sum() / m_m6a.sum().clamp_min(1.0)

    if input_mode == "5base":
        return loss_m6a, {"loss_m6a": float(loss_m6a.detach()), "loss_m5c": 0.0}

    m_m5c = mask[:, 2:4, :]
    has_5mc = float(m_m5c.sum().detach()) > 0.0
    if has_5mc:
        loss_m5c = (bce[:, 2:4, :] * m_m5c).sum() / m_m5c.sum().clamp_min(1.0)
        total = loss_m6a + float(w_5mc_loss) * loss_m5c
        return total, {"loss_m6a": float(loss_m6a.detach()), "loss_m5c": float(loss_m5c.detach())}
    return loss_m6a, {"loss_m6a": float(loss_m6a.detach()), "loss_m5c": 0.0}


def pred_m6a_window_acc(
    logits: torch.Tensor,
    mask_m6a: torch.Tensor,
    *,
    win_start: int | None = None,
    win_end: int | None = None,
) -> torch.Tensor:
    """Mean predicted m6A accessibility over [win_start:win_end] on valid A/T positions.

    Args:
        logits: [B, 4, L] (channels 0=mA, 1=TomA) or [B, 2, L].
        mask_m6a: [B, 2, L] (or [B, 4, L] where channels 0:2 are valid A/T masks).
    Returns:
        acc: [B] mean predicted m6A probability per sequence (strictly RC-invariant when
             win_start + win_end == L).
    """
    p = torch.sigmoid(logits[:, 0:2, win_start:win_end])
    m = mask_m6a[:, 0:2, win_start:win_end].to(dtype=p.dtype)
    return (p * m).sum(dim=(1, 2)) / m.sum(dim=(1, 2)).clamp_min(1.0)


def fiberseq_allelic_contrast_loss(
    logits_1: torch.Tensor,
    logits_2: torch.Tensor,
    targets_1: torch.Tensor,
    targets_2: torch.Tensor,
    mask_1: torch.Tensor,
    mask_2: torch.Tensor,
    *,
    input_mode: str = "4base",
    w_5mc_loss: float = 0.5,
    lambda_locus: float = 1.0,
    lambda_allelic: float = 10.0,
    lambda_base_diff: float = 2.0,
    lambda_corr: float = 0.25,
    win_start: int | None = None,
    win_end: int | None = None,
    snp_weights: torch.Tensor | None = None,
    huber_beta: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Joint locus BCE + allelic contrast loss for paired diploid haplotypes (HP1, HP2).

    Combines:
      1. Exact base-masked locus BCE across both haplotypes (`lambda_locus`).
      2. Coverage-weighted Huber loss on central-window Δacc = acc(HP2) - acc(HP1) (`lambda_allelic`).
      3. Spatially resolved per-base Δm6A MSE on shared A/T bases in the central window (`lambda_base_diff`),
         giving dense gradient directly at TF footprint & nucleosome shift boundaries.
      4. Batch Pearson correlation loss `1 - r(Δacc_pred, Δacc_true)` (`lambda_corr`), preventing
         variant-effect compression under regularization.
    """
    logits_cat = torch.cat([logits_1, logits_2], dim=0)
    targets_cat = torch.cat([targets_1, targets_2], dim=0)
    mask_cat = torch.cat([mask_1, mask_2], dim=0)
    loss_locus, locus_stats = fiberseq_masked_bce_loss(
        logits_cat,
        targets_cat,
        mask_cat,
        input_mode=input_mode,
        w_5mc_loss=w_5mc_loss,
    )

    p1 = torch.sigmoid(logits_1[:, 0:2, win_start:win_end])
    p2 = torch.sigmoid(logits_2[:, 0:2, win_start:win_end])
    y1 = targets_1[:, 0:2, win_start:win_end].to(dtype=p1.dtype)
    y2 = targets_2[:, 0:2, win_start:win_end].to(dtype=p2.dtype)
    m1 = mask_1[:, 0:2, win_start:win_end].to(dtype=p1.dtype)
    m2 = mask_2[:, 0:2, win_start:win_end].to(dtype=p2.dtype)

    acc1_pred = (p1 * m1).sum(dim=(1, 2)) / m1.sum(dim=(1, 2)).clamp_min(1.0)
    acc2_pred = (p2 * m2).sum(dim=(1, 2)) / m2.sum(dim=(1, 2)).clamp_min(1.0)
    acc1_true = (y1 * m1).sum(dim=(1, 2)) / m1.sum(dim=(1, 2)).clamp_min(1.0)
    acc2_true = (y2 * m2).sum(dim=(1, 2)) / m2.sum(dim=(1, 2)).clamp_min(1.0)

    d_pred = acc2_pred - acc1_pred
    d_true = acc2_true - acc1_true

    if snp_weights is not None:
        w = snp_weights.to(dtype=d_pred.dtype, device=d_pred.device).clamp_min(1e-4)
        w = w / w.mean().clamp_min(1e-6)
    else:
        w = torch.ones_like(d_pred)

    per_snp_huber = F.smooth_l1_loss(d_pred, d_true, beta=float(huber_beta), reduction="none")
    loss_allelic = (per_snp_huber * w).mean()

    # Spatially resolved per-base Δm6A MSE on shared A/T positions within the contrast window
    m_shared = m1 * m2
    base_diff_err = ((p2 - p1) - (y2 - y1)).pow(2) * m_shared
    per_snp_base = base_diff_err.sum(dim=(1, 2)) / m_shared.sum(dim=(1, 2)).clamp_min(1.0)
    loss_base_diff = (per_snp_base * w).mean()

    # Weighted batch Pearson correlation loss (active when batch has >= 4 SNPs with non-zero variance)
    if d_pred.numel() >= 4 and float(lambda_corr) > 0.0:
        w_sum = w.sum().clamp_min(1e-6)
        mp = (w * d_pred).sum() / w_sum
        mt = (w * d_true).sum() / w_sum
        dp = d_pred - mp
        dt = d_true - mt
        cov = (w * dp * dt).sum() / w_sum
        vp = ((w * dp * dp).sum() / w_sum).clamp_min(1e-8)
        vt = ((w * dt * dt).sum() / w_sum).clamp_min(1e-8)
        corr = cov / (vp.sqrt() * vt.sqrt())
        loss_corr = 1.0 - corr
    else:
        loss_corr = d_pred.new_zeros(())

    total = (
        float(lambda_locus) * loss_locus
        + float(lambda_allelic) * loss_allelic
        + float(lambda_base_diff) * loss_base_diff
        + float(lambda_corr) * loss_corr
    )
    stats = {
        "loss_total": float(total.detach()),
        "loss_locus": float(loss_locus.detach()),
        "loss_m6a": locus_stats["loss_m6a"],
        "loss_m5c": locus_stats["loss_m5c"],
        "loss_allelic": float(loss_allelic.detach()),
        "loss_base_diff": float(loss_base_diff.detach()),
        "loss_corr": float(loss_corr.detach()),
    }
    return total, stats



class FiberSeqReadoutHead(nn.Module):
    """RC-equivariant C=10 3D methyltransferase steric probe predicting [mA, TomA, mC, GomC] logits.

    When `enforce_nuc_blocking=True` (default), nucleosome m6A probe weights (`P_m6a_nuc_fwd` and
    `raw_cov_m6a`) are passed through `F.softplus` so nucleosomes can ONLY sterically block Hia5
    m6A methylation, eliminating the in-vivo GC sign-flip degeneracy.
    """

    def __init__(
        self,
        *,
        n_tfs: int = 0,
        use_signed_tf_open: bool = False,
        probe_half_window: int = 7,
        seq_half_window: int = 3,
        use_nucleosome: bool = True,
        enforce_nuc_blocking: bool = True,
        kmer_bg_logits: torch.Tensor | None = None,
        learn_kmer_bg_delta: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.n_tfs = int(n_tfs)
        self.use_signed_tf_open = bool(use_signed_tf_open)
        self.probe_hw = int(probe_half_window)
        self.probe_len = 2 * self.probe_hw + 1
        self.seq_hw = int(seq_half_window)
        self.seq_len = 2 * self.seq_hw + 1
        self.use_nucleosome = bool(use_nucleosome)
        self.enforce_nuc_blocking = bool(enforce_nuc_blocking)

        self.register_buffer("rc_perm_10", torch.tensor(RC_PERM_10, dtype=torch.long))

        # Baseline modification log-odds (m6A ~ 12% open baseline; CpG 5mC ~ 40%)
        self.b_m6a = nn.Parameter(torch.tensor(-1.8, dtype=dtype))
        self.b_m5c = nn.Parameter(torch.tensor(0.0, dtype=dtype))

        # Local enzyme sequence preference (7 bp around target base, RC-paired).
        self.W_m6a_seq_fwd = nn.Parameter(torch.zeros((1, 4, self.seq_len), dtype=dtype))
        self.W_m5c_seq_fwd = nn.Parameter(torch.zeros((1, 4, self.seq_len), dtype=dtype))

        # 3D C=10 methyltransferase steric probe over TF occupancy O_tf [B, 10, L]
        # (positive values = steric blocking under the TF reduces methylation).
        self.P_m6a_tf_fwd = nn.Parameter(
            torch.full((1, N_CHANNELS, self.probe_len), 0.05 / self.probe_len, dtype=dtype)
        )
        self.P_m5c_tf_fwd = nn.Parameter(
            torch.full((1, N_CHANNELS, self.probe_len), 0.02 / self.probe_len, dtype=dtype)
        )

        # Optional broader symmetric patch opening read from TF occupancy sum (captures local clearing
        # even in no_nuc ablation, with exact even symmetry).
        self.patch_hw = 30
        self.raw_patch_m6a = nn.Parameter(
            torch.full((1, 1, self.patch_hw + 1), 0.05 / (2 * self.patch_hw + 1), dtype=dtype)
        )
        self.raw_patch_m5c = nn.Parameter(torch.zeros((1, 1, self.patch_hw + 1), dtype=dtype))

        if self.use_signed_tf_open and self.n_tfs > 0:
            # Signed per-TF chromatin opening (+) / repression (-) drive, zero-initialized for exact
            # warm-start parity with pretrained checkpoints, convolved with an even symmetric ±30 bp kernel.
            self.w_tf_open_m6a = nn.Parameter(torch.zeros((self.n_tfs,), dtype=dtype))
            self.w_tf_open_m5c = nn.Parameter(torch.zeros((self.n_tfs,), dtype=dtype))
            # Gaussian-tapered initial symmetric patch kernel (centered at bound TF, σ ~= 15 bp)
            d_grid = torch.arange(self.patch_hw + 1, dtype=dtype)
            g_init = torch.exp(-0.5 * (d_grid / 15.0).pow(2))
            g_init = g_init / (g_init[0] + 2.0 * g_init[1:].sum())
            self.raw_signed_patch_m6a = nn.Parameter(g_init.view(1, 1, -1))
            self.raw_signed_patch_m5c = nn.Parameter(g_init.view(1, 1, -1).clone())
        else:
            self.register_parameter("w_tf_open_m6a", None)
            self.register_parameter("w_tf_open_m5c", None)
            self.register_parameter("raw_signed_patch_m6a", None)
            self.register_parameter("raw_signed_patch_m5c", None)

        if kmer_bg_logits is not None:
            self.kmer_bg = FiberSeqKmerBackgroundLayer(
                kmer_bg_logits,
                learnable_delta=learn_kmer_bg_delta,
                learnable_scale=True,
                dtype=dtype,
            )
        else:
            self.kmer_bg = None

        if self.use_nucleosome:
            # 3D C=10 steric probe over nucleosome occupancy O_nuc [B, 10, L].
            if self.enforce_nuc_blocking:
                # softplus(-4.5) ~= 0.011 per entry -> ~1.6 total blocking scale at init, strictly >= 0.
                init_nuc_m6a = torch.full((1, N_CHANNELS, self.probe_len), -4.5, dtype=dtype)
                init_cov_m6a = torch.full((1, 1, 8), -3.0, dtype=dtype)
            else:
                init_nuc_m6a = torch.full((1, N_CHANNELS, self.probe_len), 0.15 / self.probe_len, dtype=dtype)
                init_cov_m6a = torch.full((1, 1, 8), 0.25 / 15.0, dtype=dtype)
            self.P_m6a_nuc_fwd = nn.Parameter(init_nuc_m6a)
            self.P_m5c_nuc_fwd = nn.Parameter(torch.zeros((1, N_CHANNELS, self.probe_len), dtype=dtype))
            self.cov_hw = 7
            self.raw_cov_m6a = nn.Parameter(init_cov_m6a)
            self.raw_cov_m5c = nn.Parameter(torch.zeros((1, 1, self.cov_hw + 1), dtype=dtype))
        else:
            self.register_parameter("P_m6a_nuc_fwd", None)
            self.register_parameter("P_m5c_nuc_fwd", None)
            self.register_parameter("raw_cov_m6a", None)
            self.register_parameter("raw_cov_m5c", None)

    @staticmethod
    def _even_kernel(half_k: torch.Tensor) -> torch.Tensor:
        """Build exact even symmetric kernel [1, 1, 2*hw+1] from [1, 1, hw+1] (index 0 = center)."""
        return torch.cat([half_k[:, :, 1:].flip(2), half_k], dim=2)

    def _pair_c10(self, k_fwd: torch.Tensor) -> torch.Tensor:
        k_rev = k_fwd.index_select(1, self.rc_perm_10).flip(2)
        return torch.cat([k_fwd, k_rev], dim=0)  # [2, 10, L_p]

    @staticmethod
    def _pair_seq4(k_fwd: torch.Tensor) -> torch.Tensor:
        k_rev = k_fwd.flip(1).flip(2)
        return torch.cat([k_fwd, k_rev], dim=0)  # [2, 4, L_s]

    def forward(
        self,
        x_seq: torch.Tensor,
        O_tf: torch.Tensor,
        *,
        p_tf: torch.Tensor | None = None,
        O_nuc: torch.Tensor | None = None,
        cov_nuc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return [B, 4, L] logits for [mA, TomA, mC, GomC]."""
        tf_tot = O_tf.mean(dim=1, keepdim=True)  # [B, 1, L], strictly RC-invariant!

        # Fused 4-channel [mA, TomA, mC, GomC] sequence, TF steric probe, and symmetric patch convs.
        b4 = torch.stack([self.b_m6a, self.b_m6a, self.b_m5c, self.b_m5c])
        W_seq4 = torch.cat([self._pair_seq4(self.W_m6a_seq_fwd), self._pair_seq4(self.W_m5c_seq_fwd)], dim=0)
        P_tf4 = torch.cat([self._pair_c10(self.P_m6a_tf_fwd), self._pair_c10(self.P_m5c_tf_fwd)], dim=0)
        K_pat2 = torch.cat([self._even_kernel(self.raw_patch_m6a), self._even_kernel(self.raw_patch_m5c)], dim=0)

        logits = (
            F.conv1d(x_seq, W_seq4, bias=b4, padding=self.seq_hw)
            - F.conv1d(O_tf, P_tf4, padding=self.probe_hw)
            + F.conv1d(tf_tot, K_pat2, padding=self.patch_hw).repeat_interleave(2, dim=1)
        )
        if self.kmer_bg is not None:
            k_off = self.kmer_bg(x_seq)  # [B, 2, L] RC-equivariant [mA, TomA] enzyme offset
            logits = torch.cat([logits[:, 0:2, :] + k_off, logits[:, 2:4, :]], dim=1)

        # Signed per-TF activator (+) / repressor (-) chromatin opening field (strictly RC-equivariant!)
        if self.use_signed_tf_open and p_tf is not None and self.w_tf_open_m6a is not None:
            K = self.n_tfs
            p_sym = p_tf[:, :K, :] + p_tf[:, K:, :]  # [B, K, L], RC(p_sym) == p_sym.flip(2)
            W_open = torch.stack([self.w_tf_open_m6a, self.w_tf_open_m5c], dim=0)  # [2, K]
            drive2 = torch.einsum("bkl,ck->bcl", p_sym, W_open)  # [B, 2, L]
            K_sig2 = torch.cat(
                [self._even_kernel(self.raw_signed_patch_m6a), self._even_kernel(self.raw_signed_patch_m5c)],
                dim=0,
            )  # [2, 1, 2*hw+1]
            sig2 = F.conv1d(drive2, K_sig2, padding=self.patch_hw, groups=2)
            logits = logits + sig2.repeat_interleave(2, dim=1)

        if self.use_nucleosome and O_nuc is not None and self.P_m6a_nuc_fwd is not None:
            p_nuc_m6a = F.softplus(self.P_m6a_nuc_fwd) if self.enforce_nuc_blocking else self.P_m6a_nuc_fwd
            P_nuc4 = torch.cat([self._pair_c10(p_nuc_m6a), self._pair_c10(self.P_m5c_nuc_fwd)], dim=0)
            logits = logits - F.conv1d(O_nuc, P_nuc4, padding=self.probe_hw)
            if cov_nuc is not None and self.raw_cov_m6a is not None:
                c1 = cov_nuc.unsqueeze(1)  # [B, 1, L]
                cov_k_m6a = F.softplus(self.raw_cov_m6a) if self.enforce_nuc_blocking else self.raw_cov_m6a
                K_cov2 = torch.cat([self._even_kernel(cov_k_m6a), self._even_kernel(self.raw_cov_m5c)], dim=0)
                logits = logits - F.conv1d(c1, K_cov2, padding=self.cov_hw).repeat_interleave(2, dim=1)

        return logits  # [B, 4, L]


class FiberSeq3DModel(nn.Module):
    """End-to-end TFin3D Fiber-seq model supporting 4-base DNA, 5-base (DNA+mC/GomC), and .admc3 dinuc scoring.

    Wraps:
      - Fixed (or fine-tunable) RC-paired PWM scanner (`[2K, 4, W_pwm]`)
      - Optional RC-paired 16-dinucleotide ADMC3 residual scanner (`W_dinuc_fwd [K, 16, W_pwm-1]`, `use_dinuc=True`)
      - Optional RC-paired 5mC Δ-affinity scanner (`W_5mc_fwd [K, 2, W_pwm]` in `5base` mode)
      - `DiffFootprintCooccupancyLayer` (shared C=10 TF + 1KX5 3D nucleosome equilibrium)
      - `FiberSeqReadoutHead` predicting per-base `[mA, TomA, mC, GomC]` logits.
    """

    def __init__(
        self,
        W_pwm: torch.Tensor,
        init_footprints: list[dict | None],
        *,
        pwm_means: torch.Tensor | None = None,
        pwm_stds: torch.Tensor | None = None,
        pwm_shift: float = 2.5,
        input_mode: str = "4base",
        use_dinuc: bool = False,
        use_signed_tf_open: bool = False,
        train_pwm_delta: bool = False,
        use_nucleosome: bool = True,
        nucleosome_mode: str = "crystal_3d",
        decouple_active_eviction: bool = True,
        enforce_nuc_blocking: bool = True,
        learn_linker_edge: bool = False,
        init_alpha_nuc: float = 0.05,
        train_footprints: bool = False,
        half_window: int = 10,
        n_steps: int = 2,
        nucleosome_footprint_path: str | Path | None = None,
        kmer_bg_logits: torch.Tensor | None = None,
        learn_kmer_bg_delta: bool = False,
        seed: int = 0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if input_mode not in ("4base", "5base"):
            raise ValueError(f"Unknown input_mode: {input_mode}")
        self.input_mode = input_mode
        self.use_dinuc = bool(use_dinuc)
        self.use_signed_tf_open = bool(use_signed_tf_open)
        self.train_pwm_delta = bool(train_pwm_delta)
        self.K = W_pwm.shape[0] // 2
        self.pwm_len = int(W_pwm.shape[2])
        self.pwm_pad = self.pwm_len // 2
        self.pwm_shift = float(pwm_shift)

        self.register_buffer("W_pwm", W_pwm.to(dtype=dtype))
        self.register_buffer("rc_perm_16", torch.tensor(RC_PERM_16, dtype=torch.long))
        if pwm_means is None:
            pwm_means = torch.zeros(self.K, dtype=dtype)
        if pwm_stds is None:
            pwm_stds = torch.ones(self.K, dtype=dtype)
        self.register_buffer("pwm_means", pwm_means.to(dtype=dtype))
        self.register_buffer("pwm_stds", pwm_stds.to(dtype=dtype).clamp_min(1e-4))

        if self.train_pwm_delta:
            # Regularized RC-paired mononucleotide PWM delta [K, 4, W_pwm], zero-initialized.
            self.W_pwm_delta_fwd = nn.Parameter(torch.zeros((self.K, 4, self.pwm_len), dtype=dtype))
        else:
            self.register_parameter("W_pwm_delta_fwd", None)

        if self.use_dinuc:
            # Exact RC-paired 16-dinucleotide ADMC3 residual kernel [K, 16, W_pwm - 1], zero-initialized.
            self.W_dinuc_fwd = nn.Parameter(torch.zeros((self.K, 16, self.pwm_len - 1), dtype=dtype))
        else:
            self.register_parameter("W_dinuc_fwd", None)

        if input_mode == "5base":
            # Learnable RC-paired per-TF 5mC (mC, GomC) Δ-affinity kernel, zero-initialized.
            self.W_5mc_fwd = nn.Parameter(torch.zeros((self.K, 2, self.pwm_len), dtype=dtype))
        else:
            self.register_parameter("W_5mc_fwd", None)

        self.coocc = DiffFootprintCooccupancyLayer(
            self.K,
            out_dim=1,
            half_window=half_window,
            equilibrium="boltzmann",
            n_steps=n_steps,
            init_footprints=init_footprints,
            train_footprints=train_footprints,
            use_nucleosome=use_nucleosome,
            nucleosome_mode=nucleosome_mode,
            nucleosome_footprint_path=nucleosome_footprint_path,
            init_alpha_nuc=init_alpha_nuc,
            decouple_active_eviction=decouple_active_eviction,
            use_5mc_input=(input_mode == "5base"),
            learn_linker_edge=learn_linker_edge,
            seed=seed,
            dtype=dtype,
        )
        self.head = FiberSeqReadoutHead(
            n_tfs=self.K,
            use_signed_tf_open=self.use_signed_tf_open,
            use_nucleosome=use_nucleosome,
            enforce_nuc_blocking=enforce_nuc_blocking,
            kmer_bg_logits=kmer_bg_logits,
            learn_kmer_bg_delta=learn_kmer_bg_delta,
            dtype=dtype,
        )

    def scan_affinities(
        self,
        x_seq: torch.Tensor,
        *,
        x_5mc: torch.Tensor | None = None,
        a_seq_precomp: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return [B, 2K, L] standardized affinities (+ optional PWM delta + ADMC3 dinuc + 5mC Δ-affinity)."""
        has_5mc = self.input_mode == "5base" and self.W_5mc_fwd is not None and x_5mc is not None
        if a_seq_precomp is not None:
            a = a_seq_precomp
            if self.train_pwm_delta and self.W_pwm_delta_fwd is not None:
                W_d = torch.cat([self.W_pwm_delta_fwd, self.W_pwm_delta_fwd.flip(1).flip(2)], dim=0)
                a = a + F.conv1d(x_seq.to(dtype=W_d.dtype), W_d, padding=self.pwm_pad)
            if has_5mc:
                W_5mc = torch.cat([self.W_5mc_fwd, self.W_5mc_fwd.flip(1).flip(2)], dim=0)
                a = a + F.conv1d(x_5mc.to(dtype=W_5mc.dtype), W_5mc, padding=self.pwm_pad)
        else:
            # Fold (raw - m2)/s2 - pwm_shift (+ W_pwm_delta + W_5mc) into one 80-KB kernel -> ONE conv1d!
            m2 = torch.cat([self.pwm_means, self.pwm_means])
            s2 = torch.cat([self.pwm_stds, self.pwm_stds])
            W_eff = self.W_pwm / s2[:, None, None]
            b_eff = -m2 / s2 - self.pwm_shift
            if self.train_pwm_delta and self.W_pwm_delta_fwd is not None:
                W_d = torch.cat([self.W_pwm_delta_fwd, self.W_pwm_delta_fwd.flip(1).flip(2)], dim=0)
                W_eff = W_eff + W_d
            if has_5mc:
                W_5mc = torch.cat([self.W_5mc_fwd, self.W_5mc_fwd.flip(1).flip(2)], dim=0)
                x_cat = torch.cat([x_seq.to(dtype=W_eff.dtype), x_5mc.to(dtype=W_eff.dtype)], dim=1)
                W_cat = torch.cat([W_eff, W_5mc.to(dtype=W_eff.dtype)], dim=1)
                a = F.conv1d(x_cat, W_cat, bias=b_eff, padding=self.pwm_pad)
            else:
                a = F.conv1d(x_seq.to(dtype=W_eff.dtype), W_eff, bias=b_eff, padding=self.pwm_pad)

        if self.use_dinuc and self.W_dinuc_fwd is not None:
            x_di = seq4_to_dinuc16(x_seq.to(dtype=self.W_dinuc_fwd.dtype))  # [B, 16, L-1]
            x_di_pad = F.pad(x_di, (self.pwm_pad, self.pwm_pad))  # [B, 16, L + pwm_len - 2]
            W_di_rev = self.W_dinuc_fwd.index_select(1, self.rc_perm_16).flip(2)
            W_di = torch.cat([self.W_dinuc_fwd, W_di_rev], dim=0)  # [2K, 16, pwm_len - 1]
            a = a + F.conv1d(x_di_pad, W_di)
        return a

    @torch.no_grad()
    def calibrate_nucleosome(
        self,
        x_seq: torch.Tensor,
        *,
        x_5mc: torch.Tensor | None = None,
        a_seq_precomp: torch.Tensor | None = None,
        nuc_seq_feats=None,
        f_5mc: torch.Tensor | None = None,
    ) -> float:
        a = self.scan_affinities(x_seq, x_5mc=x_5mc, a_seq_precomp=a_seq_precomp)
        return self.coocc.calibrate_nucleosome_from_affinities(
            a,
            x_seq,
            nuc_seq_feats=nuc_seq_feats,
            x_5mc=x_5mc,
            f_5mc=f_5mc,
        )

    def forward(
        self,
        x_seq: torch.Tensor,
        *,
        x_5mc: torch.Tensor | None = None,
        a_seq_precomp: torch.Tensor | None = None,
        nuc_seq_feats=None,
        f_5mc: torch.Tensor | None = None,
        log_w_nuc_override: torch.Tensor | None = None,
        dyad_norm: float | None = None,
        return_details: bool = False,
    ):
        a = self.scan_affinities(x_seq, x_5mc=x_5mc, a_seq_precomp=a_seq_precomp)
        _, p, info = self.coocc(
            a,
            x_seq,
            nuc_seq_feats=nuc_seq_feats,
            x_5mc=x_5mc,
            f_5mc=f_5mc,
            log_w_nuc_override=log_w_nuc_override,
            dyad_norm=dyad_norm,
            return_nuc_info=True,
            skip_scalar_readout=True,
        )
        O_tf = info["O_tf_occ"]
        O_nuc = info.get("O_nuc_occ")
        cov_nuc = info.get("cov_nuc")
        logits = self.head(x_seq.to(dtype=O_tf.dtype), O_tf, p_tf=p, O_nuc=O_nuc, cov_nuc=cov_nuc)
        if return_details:
            return logits, p, info
        return logits, p

    def forward_allelic_pair(
        self,
        x_seq_1: torch.Tensor,
        x_seq_2: torch.Tensor,
        *,
        x_5mc_1: torch.Tensor | None = None,
        x_5mc_2: torch.Tensor | None = None,
        a_seq_1: torch.Tensor | None = None,
        a_seq_2: torch.Tensor | None = None,
        nuc_feats_1: tuple[torch.Tensor, ...] | None = None,
        nuc_feats_2: tuple[torch.Tensor, ...] | None = None,
        f_5mc_1: torch.Tensor | None = None,
        f_5mc_2: torch.Tensor | None = None,
        return_details: bool = False,
    ):
        """Fused single-pass evaluation of paired haplotypes (HP1, HP2) as one [2*B, ...] batch."""
        x_seq = torch.cat([x_seq_1, x_seq_2], dim=0)
        x_5mc = (
            torch.cat([x_5mc_1, x_5mc_2], dim=0)
            if (x_5mc_1 is not None and x_5mc_2 is not None)
            else None
        )
        a_seq = (
            torch.cat([a_seq_1, a_seq_2], dim=0)
            if (a_seq_1 is not None and a_seq_2 is not None)
            else None
        )
        nuc_feats = (
            tuple(torch.cat([t1, t2], dim=0) for t1, t2 in zip(nuc_feats_1, nuc_feats_2))
            if (nuc_feats_1 is not None and nuc_feats_2 is not None)
            else None
        )
        f_5mc = (
            torch.cat([f_5mc_1, f_5mc_2], dim=0)
            if (f_5mc_1 is not None and f_5mc_2 is not None)
            else None
        )
        out = self.forward(
            x_seq,
            x_5mc=x_5mc,
            a_seq_precomp=a_seq,
            nuc_seq_feats=nuc_feats,
            f_5mc=f_5mc,
            return_details=return_details,
        )
        if return_details:
            logits, p, info = out
            logits_1, logits_2 = logits.chunk(2, dim=0)
            p1, p2 = p.chunk(2, dim=0)
            return logits_1, logits_2, p1, p2, info
        logits, p = out
        logits_1, logits_2 = logits.chunk(2, dim=0)
        return logits_1, logits_2

