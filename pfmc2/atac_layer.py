#!/usr/bin/env python3
"""Differentiable 3D C=10 ATAC-seq chromatin readout layer sharing TFin3D's Fiber-seq physics core.

Architectural design
--------------------
`ATACSeq3DModel` reuses the **exact same** biophysical DNA + TF + 3D nucleosome equilibrium core
as `FiberSeq3DModel`:
  - Fixed (or delta-tuned) RC-paired 121-TF PWM scanner (`W_pwm`)
  - Optional RC-paired 16-dinucleotide `.admc3` residual scanner (`W_dinuc_fwd`)
  - `DiffFootprintCooccupancyLayer` (shared C=10 3D TF + 1KX5 crystal nucleosome equilibrium)

Only the assay-specific readout head (`ATACSeqReadoutHead`) differs:
  1. **Multi-scale signed per-TF chromatin opening drive** (`w_tf_open_atac` convolved with a
     narrow ±30 bp + broad ±128 bp even-symmetric opening kernel, matching ~250–400 bp ATAC peaks).
  2. **3D C=10 TF steric footprint protection** (`-conv1d(O_tf, P_atac_tf_sym)`) capturing central
     Tn5 protection directly under a bound TF (e.g., CTCF footprint dip at 1-bp resolution).
  3. **Strict 3D nucleosome blocking** (`enforce_nuc_blocking=True` via `F.softplus`) so positioned
     nucleosomes can ONLY block Tn5 transposition.
  4. **Optional RC-invariant `Tn5KmerBiasLayer`** (`±2 bp` or `±3 bp` Tn5 cut-site sequence bias).
  5. **BPNet / ChromBPNet-style decoupled outputs**:
       - `profile_logits [B, L]` (base-resolution spatial profile logits, poolable to any `bin_bp`)
       - `log_count [B]` (total core-window log1p accessibility count)
       - `peak_logit [B]` (optional peak-vs-background discrimination logit)

Exact symmetries
----------------
  - `profile_logits(rc(x_seq)) == profile_logits(x_seq).flip(-1)` to machine precision
  - `log_count(rc(x_seq)) == log_count(x_seq)` and `peak_logit(rc(x_seq)) == peak_logit(x_seq)`
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from admc3 import RC_PERM_16
from atac_data import Tn5KmerBiasLayer
from diff_footprint import N_CHANNELS, RC_PERM_10
from fiberseq_layer import seq4_to_dinuc16
from torch_diff_footprint import DiffFootprintCooccupancyLayer


def pool_profile_logits(profile_logits: torch.Tensor, bin_bp: int) -> torch.Tensor:
    """Pool `[B, L]` base-resolution profile logits to `[B, L // bin_bp]` via mean pooling."""
    if bin_bp <= 1:
        return profile_logits
    B, L = profile_logits.shape
    if L % bin_bp != 0:
        raise ValueError(f"L={L} must be divisible by bin_bp={bin_bp}")
    return profile_logits.view(B, L // bin_bp, bin_bp).mean(dim=2)


def atac_profile_count_loss(
    profile_logits: torch.Tensor,
    log_count_pred: torch.Tensor,
    peak_logit_pred: torch.Tensor,
    target_profile: torch.Tensor,
    target_log_count: torch.Tensor,
    target_is_peak: torch.Tensor | None = None,
    *,
    bin_bp: int = 32,
    core_frac: float = 0.5,
    lambda_count: float = 1.0,
    lambda_profile: float = 1.5,
    lambda_peak: float = 0.5,
    lambda_corr: float = 0.25,
    huber_beta: float = 0.5,
    min_profile_sum: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """BPNet / ChromBPNet-style decoupled ATAC-seq loss (count Huber + multinomial profile KL + peak BCE).

    Profile KL is evaluated ONLY on windows with `sum(target_profile_core) >= min_profile_sum`
    (active peaks) so flat zero-count background windows do not inject uniform-distribution noise.
    """
    prof_b = pool_profile_logits(profile_logits, bin_bp=bin_bp)  # [B, n_bins]
    n_bins = prof_b.shape[1]
    margin = int(round(n_bins * (1.0 - float(core_frac)) * 0.5))
    c_lo = margin
    c_hi = n_bins - margin

    # 1. Quantitative total log-count Huber loss
    loss_count = F.smooth_l1_loss(log_count_pred, target_log_count.to(dtype=log_count_pred.dtype), beta=float(huber_beta))

    # 2. Batch Pearson correlation loss on log_count (prevents shrinkage under regularization)
    if log_count_pred.numel() >= 4 and float(lambda_corr) > 0.0:
        dp = log_count_pred - log_count_pred.mean()
        dt = target_log_count.to(dtype=log_count_pred.dtype) - target_log_count.to(dtype=log_count_pred.dtype).mean()
        corr = (dp * dt).mean() / (dp.pow(2).mean().clamp_min(1e-8).sqrt() * dt.pow(2).mean().clamp_min(1e-8).sqrt())
        loss_corr = 1.0 - corr
    else:
        loss_corr = log_count_pred.new_zeros(())

    # 3. Spatial profile KL / multinomial NLL across core bins (only on active windows!)
    t_core = target_profile[:, c_lo:c_hi].to(dtype=prof_b.dtype).clamp_min(0.0)
    t_sum = t_core.sum(dim=1)
    active = t_sum >= float(min_profile_sum)
    if active.any():
        p_true = t_core[active] / t_sum[active].unsqueeze(1).clamp_min(1e-8)
        log_p_pred = F.log_softmax(prof_b[active, c_lo:c_hi], dim=1)
        # KL(p_true || p_pred) = sum p_true * (log p_true - log p_pred) >= 0
        ent = -(p_true * p_true.clamp_min(1e-8).log()).sum(dim=1)
        ce = -(p_true * log_p_pred).sum(dim=1)
        loss_prof = (ce - ent).mean()
    else:
        loss_prof = log_count_pred.new_zeros(())

    # 4. Optional peak-vs-background binary classification BCE
    if target_is_peak is not None and float(lambda_peak) > 0.0:
        loss_peak = F.binary_cross_entropy_with_logits(
            peak_logit_pred, target_is_peak.to(dtype=peak_logit_pred.dtype)
        )
    else:
        loss_peak = log_count_pred.new_zeros(())

    total = (
        float(lambda_count) * loss_count
        + float(lambda_profile) * loss_prof
        + float(lambda_peak) * loss_peak
        + float(lambda_corr) * loss_corr
    )
    stats = {
        "loss_total": float(total.detach()),
        "loss_count": float(loss_count.detach()),
        "loss_profile": float(loss_prof.detach()),
        "loss_peak": float(loss_peak.detach()),
        "loss_corr": float(loss_corr.detach()),
    }
    return total, stats


class ATACSeqReadoutHead(nn.Module):
    """Strictly RC-equivariant 3D C=10 ATAC-seq / Tn5 accessibility readout head."""

    def __init__(
        self,
        *,
        n_tfs: int,
        probe_half_window: int = 7,
        narrow_hw: int = 30,
        broad_hw: int = 128,
        use_nucleosome: bool = True,
        enforce_nuc_blocking: bool = True,
        tn5_bias_log_rate: torch.Tensor | None = None,
        learn_tn5_bias_delta: bool = False,
        core_frac: float = 0.5,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.n_tfs = int(n_tfs)
        self.probe_hw = int(probe_half_window)
        self.probe_len = 2 * self.probe_hw + 1
        self.narrow_hw = int(narrow_hw)
        self.broad_hw = int(broad_hw)
        self.use_nucleosome = bool(use_nucleosome)
        self.enforce_nuc_blocking = bool(enforce_nuc_blocking)
        self.core_frac = float(core_frac)

        self.register_buffer("rc_perm_10", torch.tensor(RC_PERM_10, dtype=torch.long))

        # Baseline profile bias & RC-symmetric local sequence composition (5 bp, averaged over fwd+rev)
        self.b_prof = nn.Parameter(torch.zeros((), dtype=dtype))
        self.W_seq_fwd = nn.Parameter(torch.zeros((1, 4, 5), dtype=dtype))

        # 3D C=10 TF steric footprint protection (averaged across fwd+RC so strictly RC-invariant!)
        self.P_atac_tf_fwd = nn.Parameter(
            torch.full((1, N_CHANNELS, self.probe_len), 0.02 / self.probe_len, dtype=dtype)
        )

        # Signed per-TF chromatin opening (+) / repression (-) drive at TWO biological scales:
        #   - narrow (±30 bp): local TF-proximal Tn5 accessibility shoulder
        #   - broad (±128 bp): full NFR / ATAC peak width (~250–400 bp)
        self.w_tf_open_narrow = nn.Parameter(torch.zeros((self.n_tfs,), dtype=dtype))
        self.w_tf_open_broad = nn.Parameter(torch.zeros((self.n_tfs,), dtype=dtype))

        dn = torch.arange(self.narrow_hw + 1, dtype=dtype)
        gn = torch.exp(-0.5 * (dn / 15.0).pow(2))
        gn = gn / (gn[0] + 2.0 * gn[1:].sum())
        self.raw_k_narrow = nn.Parameter(gn.view(1, 1, -1))

        db = torch.arange(self.broad_hw + 1, dtype=dtype)
        gb = torch.exp(-0.5 * (db / 64.0).pow(2))
        gb = gb / (gb[0] + 2.0 * gb[1:].sum())
        self.raw_k_broad = nn.Parameter(gb.view(1, 1, -1))

        # Global non-specific TF occupancy opening term
        self.raw_patch_tf = nn.Parameter(
            torch.full((1, 1, self.narrow_hw + 1), 0.05 / (2 * self.narrow_hw + 1), dtype=dtype)
        )

        if self.use_nucleosome:
            if self.enforce_nuc_blocking:
                init_nuc = torch.full((1, N_CHANNELS, self.probe_len), -4.5, dtype=dtype)
                init_cov = torch.full((1, 1, 8), -2.5, dtype=dtype)
            else:
                init_nuc = torch.full((1, N_CHANNELS, self.probe_len), 0.15 / self.probe_len, dtype=dtype)
                init_cov = torch.full((1, 1, 8), 0.25 / 15.0, dtype=dtype)
            self.P_atac_nuc_fwd = nn.Parameter(init_nuc)
            self.cov_hw = 7
            self.raw_cov_atac = nn.Parameter(init_cov)
        else:
            self.register_parameter("P_atac_nuc_fwd", None)
            self.register_parameter("raw_cov_atac", None)

        if tn5_bias_log_rate is not None:
            self.tn5_bias = Tn5KmerBiasLayer(
                tn5_bias_log_rate,
                learnable_delta=learn_tn5_bias_delta,
                dtype=dtype,
            )
        else:
            self.tn5_bias = None

        # Decoupled total count & peak classification affine readouts from core-window chromatin drive
        self.count_w = nn.Parameter(torch.tensor([1.0, 0.5], dtype=dtype))  # [mean_core, logsumexp_core]
        self.count_b = nn.Parameter(torch.tensor(1.0, dtype=dtype))
        self.peak_w = nn.Parameter(torch.tensor([1.0, 0.5], dtype=dtype))
        self.peak_b = nn.Parameter(torch.tensor(0.0, dtype=dtype))

    @staticmethod
    def _even_kernel(half_k: torch.Tensor) -> torch.Tensor:
        return torch.cat([half_k[:, :, 1:].flip(2), half_k], dim=2)

    def _sym_c10(self, k_fwd: torch.Tensor) -> torch.Tensor:
        """Symmetrize [1, 10, L_p] kernel under RC so output is strictly RC-equivariant scalar track."""
        k_rev = k_fwd.index_select(1, self.rc_perm_10).flip(2)
        return 0.5 * (k_fwd + k_rev)

    @staticmethod
    def _sym_seq4(k_fwd: torch.Tensor) -> torch.Tensor:
        return 0.5 * (k_fwd + k_fwd.flip(1).flip(2))

    def forward(
        self,
        x_seq: torch.Tensor,
        O_tf: torch.Tensor,
        *,
        p_tf: torch.Tensor,
        O_nuc: torch.Tensor | None = None,
        cov_nuc: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return dict with `profile_logits [B, L]`, `chromatin_drive [B, L]`, `log_count [B]`, `peak_logit [B]`."""
        tf_tot = O_tf.mean(dim=1, keepdim=True)  # [B, 1, L], RC-invariant!
        K = self.n_tfs
        p_sym = p_tf[:, :K, :] + p_tf[:, K:, :]  # [B, K, L], RC(p_sym) == p_sym.flip(2)

        # Multi-scale signed per-TF chromatin opening drive
        drive_n = torch.einsum("bkl,k->bl", p_sym, self.w_tf_open_narrow).unsqueeze(1)  # [B, 1, L]
        drive_b = torch.einsum("bkl,k->bl", p_sym, self.w_tf_open_broad).unsqueeze(1)   # [B, 1, L]
        k_n = self._even_kernel(self.raw_k_narrow)
        k_b = self._even_kernel(self.raw_k_broad)
        k_pat = self._even_kernel(self.raw_patch_tf)

        chrom = (
            F.conv1d(x_seq, self._sym_seq4(self.W_seq_fwd), padding=2) + self.b_prof
            + F.conv1d(drive_n, k_n, padding=self.narrow_hw)
            + F.conv1d(drive_b, k_b, padding=self.broad_hw)
            + F.conv1d(tf_tot, k_pat, padding=self.narrow_hw)
            - F.conv1d(O_tf, self._sym_c10(self.P_atac_tf_fwd), padding=self.probe_hw)
        )

        if self.use_nucleosome and O_nuc is not None and self.P_atac_nuc_fwd is not None:
            p_nuc = F.softplus(self.P_atac_nuc_fwd) if self.enforce_nuc_blocking else self.P_atac_nuc_fwd
            chrom = chrom - F.conv1d(O_nuc, self._sym_c10(p_nuc), padding=self.probe_hw)
            if cov_nuc is not None and self.raw_cov_atac is not None:
                c1 = cov_nuc.unsqueeze(1)
                cov_k = F.softplus(self.raw_cov_atac) if self.enforce_nuc_blocking else self.raw_cov_atac
                chrom = chrom - F.conv1d(c1, self._even_kernel(cov_k), padding=self.cov_hw)

        # Total count & peak logits read PURE chromatin drive (BEFORE Tn5 k-mer bias!)
        chrom_1d = chrom.squeeze(1)  # [B, L]
        L = chrom_1d.shape[1]
        margin = int(round(L * (1.0 - self.core_frac) * 0.5))
        core = chrom_1d[:, margin : L - margin]
        c_mean = core.mean(dim=1)
        c_lse = torch.logsumexp(core, dim=1) - float(torch.log(torch.tensor(float(core.shape[1]))))
        log_count = self.count_w[0] * c_mean + self.count_w[1] * c_lse + self.count_b
        peak_logit = self.peak_w[0] * c_mean + self.peak_w[1] * c_lse + self.peak_b

        # Add optional base-resolution RC-invariant Tn5 k-mer bias to spatial profile logits!
        prof = chrom_1d
        if self.tn5_bias is not None:
            prof = prof + self.tn5_bias(x_seq).squeeze(1)

        return {
            "profile_logits": prof,
            "chromatin_drive": chrom_1d,
            "log_count": log_count,
            "peak_logit": peak_logit,
        }


class ATACSeq3DModel(nn.Module):
    """End-to-end TFin3D ATAC-seq model sharing the exact 3D TF + 1KX5 nucleosome core with FiberSeq3DModel."""

    def __init__(
        self,
        W_pwm: torch.Tensor,
        init_footprints: list[dict | None],
        *,
        pwm_means: torch.Tensor | None = None,
        pwm_stds: torch.Tensor | None = None,
        pwm_shift: float = 2.5,
        use_dinuc: bool = True,
        train_pwm_delta: bool = False,
        use_nucleosome: bool = True,
        nucleosome_mode: str = "crystal_3d",
        decouple_active_eviction: bool = True,
        enforce_nuc_blocking: bool = True,
        learn_linker_edge: bool = False,
        init_alpha_nuc: float = 0.05,
        train_footprints: bool = False,
        half_window: int = 10,
        n_steps: int = 1,
        nucleosome_footprint_path: str | Path | None = None,
        tn5_bias_log_rate: torch.Tensor | None = None,
        learn_tn5_bias_delta: bool = False,
        core_frac: float = 0.5,
        seed: int = 0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.use_dinuc = bool(use_dinuc)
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
            self.W_pwm_delta_fwd = nn.Parameter(torch.zeros((self.K, 4, self.pwm_len), dtype=dtype))
        else:
            self.register_parameter("W_pwm_delta_fwd", None)

        if self.use_dinuc:
            self.W_dinuc_fwd = nn.Parameter(torch.zeros((self.K, 16, self.pwm_len - 1), dtype=dtype))
        else:
            self.register_parameter("W_dinuc_fwd", None)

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
            use_5mc_input=False,
            learn_linker_edge=learn_linker_edge,
            seed=seed,
            dtype=dtype,
        )
        self.head = ATACSeqReadoutHead(
            n_tfs=self.K,
            use_nucleosome=use_nucleosome,
            enforce_nuc_blocking=enforce_nuc_blocking,
            tn5_bias_log_rate=tn5_bias_log_rate,
            learn_tn5_bias_delta=learn_tn5_bias_delta,
            core_frac=core_frac,
            dtype=dtype,
        )

    def scan_affinities(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Return `[B, 2K, L]` standardized TF affinities (+ optional PWM delta + .admc3 dinuc)."""
        m2 = torch.cat([self.pwm_means, self.pwm_means])
        s2 = torch.cat([self.pwm_stds, self.pwm_stds])
        W_eff = self.W_pwm / s2[:, None, None]
        b_eff = -m2 / s2 - self.pwm_shift
        if self.train_pwm_delta and self.W_pwm_delta_fwd is not None:
            W_d = torch.cat([self.W_pwm_delta_fwd, self.W_pwm_delta_fwd.flip(1).flip(2)], dim=0)
            W_eff = W_eff + W_d
        a = F.conv1d(x_seq.to(dtype=W_eff.dtype), W_eff, bias=b_eff, padding=self.pwm_pad)
        if self.use_dinuc and self.W_dinuc_fwd is not None:
            x_di = seq4_to_dinuc16(x_seq.to(dtype=self.W_dinuc_fwd.dtype))
            x_di_pad = F.pad(x_di, (self.pwm_pad, self.pwm_pad))
            W_di_rev = self.W_dinuc_fwd.index_select(1, self.rc_perm_16).flip(2)
            W_di = torch.cat([self.W_dinuc_fwd, W_di_rev], dim=0)
            a = a + F.conv1d(x_di_pad, W_di)
        return a

    def forward(
        self,
        x_seq: torch.Tensor,
        *,
        return_details: bool = False,
    ) -> dict[str, torch.Tensor]:
        a = self.scan_affinities(x_seq)
        _, p_tf, info = self.coocc(
            a,
            x_seq,
            return_nuc_info=True,
            skip_scalar_readout=True,
        )
        O_tf = info["O_tf_occ"]
        O_nuc = info.get("O_nuc_occ")
        cov_nuc = info.get("cov_nuc")
        res = self.head(x_seq.to(dtype=O_tf.dtype), O_tf, p_tf=p_tf, O_nuc=O_nuc, cov_nuc=cov_nuc)
        if return_details:
            res["details"] = info
            res["p_tf"] = p_tf
        return res

    @torch.no_grad()
    def transfer_core_from_fiberseq(self, fiberseq_model: nn.Module) -> list[str]:
        """Copy shared 3D TF/nucleosome/dinucleotide core parameters from a trained `FiberSeq3DModel`."""
        copied: list[str] = []
        # 1. Shared dinuc & PWM delta weights
        for attr in ("W_dinuc_fwd", "W_pwm_delta_fwd"):
            src = getattr(fiberseq_model, attr, None)
            dst = getattr(self, attr, None)
            if src is not None and dst is not None and src.shape == dst.shape:
                dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
                copied.append(attr)
        # 2. Shared coocc biophysical parameters (matching names & shapes)
        src_sd = fiberseq_model.coocc.state_dict()
        dst_sd = self.coocc.state_dict()
        for k, v in src_sd.items():
            if k in dst_sd and dst_sd[k].shape == v.shape:
                dst_sd[k].copy_(v.to(device=dst_sd[k].device, dtype=dst_sd[k].dtype))
                copied.append(f"coocc.{k}")
        # 3. Optional warm-start of per-TF opening drive from Fiber-seq `w_tf_open_m6a`
        w_src = getattr(fiberseq_model.head, "w_tf_open_m6a", None)
        if w_src is not None and w_src.shape == self.head.w_tf_open_narrow.shape:
            self.head.w_tf_open_narrow.copy_(w_src.to(device=self.head.w_tf_open_narrow.device, dtype=self.head.w_tf_open_narrow.dtype))
            self.head.w_tf_open_broad.copy_(0.5 * w_src.to(device=self.head.w_tf_open_broad.device, dtype=self.head.w_tf_open_broad.dtype))
            copied.append("head.w_tf_open_from_m6a")
        return copied
