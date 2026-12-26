#!/usr/bin/env python3
"""Biophysical Masked-Fiber Discrete Diffusion (MDLM-style) prototype for TFin3D `.admc3`.

Instead of replacing the structural 3D C=10 + 1KX5 nucleosome core with a black-box transformer,
this module places absorbing-state masked discrete diffusion strictly over the *latent chromatin
state* of individual Fiber-seq molecules (`.fmol`):

  1. Partial single-molecule `m6A` observations (`y_obs`, `obs_mask` at unmasked A/T positions) are
     NEVER fed directly into the readout head (preventing trivial local label copying). Instead,
     they enter strictly as **Bayesian physical evidence potentials**:
       - Nucleosome dyad evidence (`Δlog_w_nuc`): unmethylated A/T bases inside a 147-bp nucleosome
         footprint provide positive dyad evidence (decomposed into inner H3/H4 core, outer arms, and
         outer linker exit, plus a local-density normalization); methylated A/T bases provide strong
         negative dyad evidence (sterically incompatible with histone occlusion).
       - Optional 1-step **nucleosome-nucleosome steric exclusion & array phasing** (`K_nuc_nuc`,
         strictly even over `±220 bp`): enforces `|Δd| < 147 bp` dyad-dyad exclusion and learns the
         ~180-195 bp `+1/-1` nucleosome repeat length (NRL) phasing from raw single molecules.
       - TF binding evidence (`Δa_tf`): strictly RC-paired footprint + flanking-openness evidence
         entering TF affinities before the C=10 Boltzmann equilibrium layer.
  2. Exact `t = 1.0` (100% masked, `obs_mask = 0`) identity: all evidence potentials vanish
     identically to `0`, reducing the model cleanly to pure-DNA (`4base` or `5base`) prediction
     with zero leakage for diploid allelic VEP.
  3. MDLM-style training loss: sample mask fraction `t ~ U(0, 1)` per fiber (with a configurable
     pure-DNA `t = 1.0` fraction `p_pure_dna`), compute masked BCE strictly on *masked* A/T bases
     (weighted by MDLM `1/t` or uniform), and optionally co-train pure-DNA `t = 1.0` readout.
  4. Iterative reverse-diffusion sampling (`sample_fibers`): starts from 100% masked DNA (`t = 1`)
     and iteratively unmasks `m6A` over `S` steps (`t: 1 -> 0`) using confidence/random unmasking
     through the biophysical 3D `1KX5` + TF equilibrium model, generating correlated single-molecule
     chromatin fibers with realistic nucleosome blocks and NRL phasing.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fiberseq_layer import (
    FiberSeq3DModel,
    fiberseq_masked_bce_loss,
    rc_mod4_tensor,
    rc_x8_tensor,
    split_x8_tensor,
)
from fiberseq_mmap import (
    FmolMmapFile,
    build_fmol_mmap_dataloader,
    unpack_fseq_u8_to_x8,
)
from pilot_fiberseq_121tf_vep_admc3 import (
    DEFAULT_ATLAS,
    DEFAULT_PRECOMP_121,
    auroc_binary,
    load_all_unique_tfs_panel,
    parse_locus_arm,
)
from pilot_nucleosome_3d import build_pwm_kernels, pearson_r
from train_fiberseq_allelic import (
    _build_mask4,
    compute_uniform_pwm_stats,
    evaluate_allelic_split,
    evaluate_locus_test,
    load_split_from_fseq,
    paired_bootstrap_r,
)
from train_fiberseq_single_mol import paired_bootstrap_mean_diff

BASE = Path(__file__).resolve().parent
DEFAULT_FMOL_DIR = Path("/tmp/tfin3d_fiberseq/chr20_fmol")
DEFAULT_FSEQ_DIR = Path("/tmp/tfin3d_fiberseq/chr20_fseq")
DEFAULT_OUT_DIR = Path("/tmp/tfin3d_fiberseq/gpu_masked_diff")
DEFAULT_OUT_JSON = BASE / "diff_footprint_pilot" / "fiberseq_masked_diffusion_results.json"


def sample_masked_fiber_obs(
    y4: torch.Tensor,
    mask4: torch.Tensor,
    *,
    p_pure_dna: float = 0.25,
    t_fixed: float | None = None,
    t_min: float = 0.15,
    t_max: float = 0.98,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample absorbing-state mask on valid A/T `m6A` channels (`[B, 2, L]`).

    Returns:
      obs_mask    : `[B, 2, L]` float in `{0, 1}` — unmasked A/T positions visible as evidence.
      target_mask : `[B, 2, L]` float in `{0, 1}` — masked A/T positions scored by the loss.
      t_vec       : `[B]` sampled mask fraction per fiber (`1.0` for pure-DNA rows).
    Invariant: `obs_mask * target_mask == 0` and `obs_mask + target_mask == mask4[:, 0:2, :]`.
    """
    m_at = mask4[:, 0:2, :]  # [B, 2, L]
    B, _, L = m_at.shape
    dev = m_at.device
    dtype = m_at.dtype

    if t_fixed is not None:
        t_vec = torch.full((B,), float(t_fixed), device=dev, dtype=dtype)
    else:
        u = torch.rand((B,), device=dev, dtype=dtype, generator=generator)
        t_vec = t_min + (t_max - t_min) * u
        if p_pure_dna > 0.0:
            is_pure = torch.rand((B,), device=dev, dtype=dtype, generator=generator) < float(p_pure_dna)
            t_vec = torch.where(is_pure, torch.ones_like(t_vec), t_vec)

    r = torch.rand((B, 2, L), device=dev, dtype=dtype, generator=generator)
    is_masked = (r < t_vec[:, None, None]).to(dtype=dtype)
    target_mask = m_at * is_masked
    obs_mask = m_at * (1.0 - is_masked)
    return obs_mask, target_mask, t_vec


class MaskedFiberDiffusion3D(nn.Module):
    """Biophysical Masked-Fiber Discrete Diffusion wrapper around `FiberSeq3DModel`.

    Routes partial single-molecule `m6A` evidence (`y_obs`, `obs_mask`) strictly through:
      1. Latent 3D `1KX5` nucleosome dyad log-odds (`Δlog_w_nuc` via symmetric core/arm/flank
         evidence kernels + optional 1-step steric exclusion & `+1/-1` NRL phasing kernel).
      2. Optional RC-paired TF binding affinity evidence (`Δa_tf` before C=10 equilibrium).
    Never passes raw `m6A` directly to the output logits -> forces every masked imputation to
    explain the molecule via physical 3D nucleosome & TF occupancy!
    """

    def __init__(
        self,
        base_model: FiberSeq3DModel,
        *,
        use_nuc_phasing: bool = True,
        use_tf_evidence: bool = True,
        phasing_hw: int = 210,
        tf_ev_hw: int = 20,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.base = base_model
        self.use_nuc_phasing = bool(use_nuc_phasing) and (base_model.coocc.nucleosome is not None)
        self.use_tf_evidence = bool(use_tf_evidence)
        self.phasing_hw = int(phasing_hw)
        self.tf_ev_hw = int(tf_ev_hw)

        # ---- 1. Symmetric Nucleosome Dyad Evidence Kernel (m6A -> Δlog_w_nuc) ----
        # Half-width 90 bp covers inner core (0..36), outer arms (37..56), exit (57..73), and linker flank (74..90).
        self.ev_hw = 90
        d_ev = np.arange(-self.ev_hw, self.ev_hw + 1, dtype=np.float64)
        ad_ev = np.abs(d_ev)
        # 4 physical radial basis functions (strictly even in d -> exact RC symmetry!)
        b_core = (ad_ev <= 36.0).astype(np.float64)
        b_arm = ((ad_ev > 36.0) & (ad_ev <= 56.0)).astype(np.float64)
        b_exit = ((ad_ev > 56.0) & (ad_ev <= 73.0)).astype(np.float64)
        b_flank = ((ad_ev > 73.0) & (ad_ev <= 90.0)).astype(np.float64)
        # Normalize each zone by its width so weights are O(1) independent of zone length
        zones = np.stack([
            b_core / max(b_core.sum(), 1.0),
            b_arm / max(b_arm.sum(), 1.0),
            b_exit / max(b_exit.sum(), 1.0),
            b_flank / max(b_flank.sum(), 1.0),
        ], axis=0)  # [4, 2*ev_hw + 1]
        self.register_buffer("ev_basis", torch.tensor(zones, dtype=dtype))
        self.register_buffer("ev_obs_norm", torch.tensor((ad_ev <= 73.0).astype(np.float64), dtype=dtype).view(1, 1, -1))

        # Signed radial zone weights for observed-open (m6A=1) and observed-closed (m6A=0) bases:
        # Init physically: open inside core/arm strongly opposes dyad (-); closed inside core/arm supports dyad (+);
        # open in linker flank (+74..90 bp) gently supports an adjacent nucleosome dyad (+)!
        self.w_ev_open = nn.Parameter(torch.tensor([-8.0, -4.0, -1.0, +1.5], dtype=dtype))
        self.w_ev_closed = nn.Parameter(torch.tensor([+3.0, +1.5, +0.3, -0.5], dtype=dtype))
        # Soft density normalization exponent/scale so sparse unmasked evidence (high t) stays well-scaled
        self.raw_ev_scale = nn.Parameter(torch.tensor(1.5, dtype=dtype))
        # Learnable continuous-to-discrete dyad amplitude scale when evidence sharpens single-mol peaks
        # (strictly 1.0 when obs_frac == 0 -> exact t=1.0 pure-DNA identity!).
        self.raw_ev_amp = nn.Parameter(torch.tensor(1.0, dtype=dtype))

        # ---- 2. 1-Step Symmetric Nucleosome-Nucleosome Steric Exclusion & +1/-1 NRL Phasing ----
        if self.use_nuc_phasing:
            # Smooth Gaussian radial basis over |Δd| in [1, phasing_hw]:
            #   - Steric exclusion core: centers at 15, 45, 75, 105, 130 bp (initialized negative!)
            #   - +1/-1 phased array ring: centers at 155, 175, 190, 205 bp (initialized gently positive!)
            centers = np.array([15.0, 45.0, 75.0, 105.0, 130.0, 155.0, 175.0, 190.0, 205.0], dtype=np.float64)
            sigmas = np.array([14.0, 14.0, 14.0, 14.0, 11.0, 10.0, 10.0, 10.0, 12.0], dtype=np.float64)
            d_ph = np.arange(-self.phasing_hw, self.phasing_hw + 1, dtype=np.float64)
            ad_ph = np.abs(d_ph)
            ph_basis = np.exp(-0.5 * ((ad_ph[None, :] - centers[:, None]) / sigmas[:, None]) ** 2)
            # Zero out self-position d=0 so a dyad never self-excludes!
            ph_basis[:, self.phasing_hw] = 0.0
            ph_basis = ph_basis / np.maximum(ph_basis.sum(axis=1, keepdims=True), 1e-8)
            self.register_buffer("phasing_basis", torch.tensor(ph_basis, dtype=dtype))
            # Init: mild steric exclusion (<140 bp) + gentle +1/-1 phasing (~185 bp), small so t=1 starts smooth
            init_ph = torch.tensor([-1.5, -1.5, -1.2, -0.8, -0.3, +0.1, +0.3, +0.4, +0.1], dtype=dtype)
            self.w_phasing = nn.Parameter(init_ph)
            self.raw_phasing_gate = nn.Parameter(torch.tensor(-1.5, dtype=dtype))  # softplus(-1.5) ~= 0.20
        else:
            self.register_buffer("phasing_basis", None)
            self.register_parameter("w_phasing", None)
            self.register_parameter("raw_phasing_gate", None)

        # ---- 3. Optional RC-Paired TF Binding Evidence (m6A -> Δa_tf) ----
        if self.use_tf_evidence:
            # 4 symmetric channels: [open_mA, open_TomA, closed_mA, closed_TomA] -> [K, 4, 2*tf_ev_hw+1]
            # Zero-initialized so at init TF binding relies purely on sequence + 3D nucleosome!
            self.W_ev_tf_fwd = nn.Parameter(torch.zeros((base_model.K, 4, 2 * self.tf_ev_hw + 1), dtype=dtype))
            self.register_buffer("rc_perm_ev4", torch.tensor([1, 0, 3, 2], dtype=torch.long))
        else:
            self.register_parameter("W_ev_tf_fwd", None)
            self.register_buffer("rc_perm_ev4", None)

    def _nuc_evidence_kernel(self) -> tuple[torch.Tensor, torch.Tensor]:
        k_open = torch.einsum("z,zl->l", self.w_ev_open, self.ev_basis).view(1, 1, -1)
        k_closed = torch.einsum("z,zl->l", self.w_ev_closed, self.ev_basis).view(1, 1, -1)
        return k_open, k_closed

    def _phasing_kernel(self) -> torch.Tensor:
        assert self.phasing_basis is not None and self.w_phasing is not None
        gate = F.softplus(self.raw_phasing_gate)
        return (gate * torch.einsum("z,zl->l", self.w_phasing, self.phasing_basis)).view(1, 1, -1)

    def compute_evidence_potentials(
        self,
        y_m6a: torch.Tensor | None,
        obs_mask: torch.Tensor | None,
        *,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        """Compute strictly RC-equivariant `(delta_log_w_nuc, delta_a_tf, obs_frac)` from unmasked `m6A`.

        When `obs_mask is None` or all-zero (pure DNA `t=1.0`), returns `(None, None, zeros)` cleanly.
        """
        if y_m6a is None or obs_mask is None:
            return None, None, torch.zeros((batch_size, 1, 1), device=device, dtype=dtype)

        m = obs_mask.to(device=device, dtype=dtype)  # [B, 2, L]
        y = y_m6a[:, 0:2, :].to(device=device, dtype=dtype)
        e_open2 = y * m                  # [B, 2, L]: [open_mA, open_TomA]
        e_closed2 = (1.0 - y) * m        # [B, 2, L]: [closed_mA, closed_TomA]

        # Fraction of A/T sites observed per fiber (used to smoothly scale discrete dyad amplitude)
        obs_count_fib = m.sum(dim=(1, 2), keepdim=True)  # [B, 1, 1]
        has_any_obs = (obs_count_fib > 0.5).to(dtype=dtype)

        # Strand-summed symmetric evidence [B, 1, L] for nucleosome dyad field
        e_open1 = e_open2.sum(dim=1, keepdim=True)
        e_closed1 = e_closed2.sum(dim=1, keepdim=True)
        k_open, k_closed = self._nuc_evidence_kernel()
        raw_ev = F.conv1d(e_open1, k_open, padding=self.ev_hw) + F.conv1d(e_closed1, k_closed, padding=self.ev_hw)

        # Smooth density normalization by local observed A/T count inside ±73 bp (prevents t-dependence drift!)
        # Expected A/T bases in 147 bp is ~85; when obs_local == 0, raw_ev == 0 so output is strictly 0.
        obs_local = F.conv1d(m.sum(dim=1, keepdim=True), self.ev_obs_norm, padding=self.ev_hw)  # [B, 1, L]
        scale = F.softplus(self.raw_ev_scale)
        # Smooth saturation: scales up sparse evidence (small obs_local) without blowing up at obs_local=0
        norm_factor = 147.0 / (obs_local + 12.0)
        delta_log_w = (scale * raw_ev * norm_factor).clamp(-18.0, 18.0) * has_any_obs

        delta_a_tf = None
        if self.use_tf_evidence and self.W_ev_tf_fwd is not None and self.rc_perm_ev4 is not None:
            ev4 = torch.cat([e_open2, e_closed2], dim=1)  # [B, 4, L]
            W_rev = self.W_ev_tf_fwd.index_select(1, self.rc_perm_ev4).flip(2)
            W_full = torch.cat([self.W_ev_tf_fwd, W_rev], dim=0)  # [2K, 4, 2*tf_ev_hw+1]
            delta_a_tf = F.conv1d(ev4, W_full, padding=self.tf_ev_hw) * has_any_obs

        obs_frac = (obs_count_fib / max(float(seq_len) * 0.5, 1.0)).clamp(0.0, 1.0)
        return delta_log_w, delta_a_tf, obs_frac

    def forward(
        self,
        x_seq: torch.Tensor,
        *,
        x_5mc: torch.Tensor | None = None,
        y_m6a_obs: torch.Tensor | None = None,
        obs_mask: torch.Tensor | None = None,
        a_seq_precomp: torch.Tensor | None = None,
        nuc_seq_feats=None,
        f_5mc: torch.Tensor | None = None,
        return_details: bool = False,
    ):
        B, _, L = x_seq.shape
        device = x_seq.device
        dtype = self.base.W_pwm.dtype

        a = self.base.scan_affinities(x_seq, x_5mc=x_5mc, a_seq_precomp=a_seq_precomp)
        delta_log_w, delta_a_tf, obs_frac = self.compute_evidence_potentials(
            y_m6a_obs, obs_mask, batch_size=B, seq_len=L, device=device, dtype=dtype
        )
        if delta_a_tf is not None:
            a = a + delta_a_tf

        nuc = self.base.coocc.nucleosome
        log_w_override = None
        dyad_norm = None

        if nuc is not None:
            # Base sequence + 5mC nucleosome log-Boltzmann weight [B, 1, L]
            log_w_base = nuc.log_boltzmann_weight(
                x_seq,
                seq_feats=nuc_seq_feats,
                x_5mc=x_5mc if self.base.input_mode == "5base" else None,
                f_5mc=f_5mc if self.base.input_mode == "5base" else None,
            )
            log_w = log_w_base if delta_log_w is None else (log_w_base + delta_log_w).clamp(-25.0, 25.0)

            # 1-step amortized nucleosome-nucleosome steric exclusion & +1/-1 NRL array phasing!
            if self.use_nuc_phasing:
                F_kern = self.base.coocc.render_kernels()
                _, q_naked, lam_c = self.base.coocc._compute_naked_odds(a, F_kern, need_p=False)
                log_z_tf, _ = nuc.compute_log_z_tf(
                    q_naked, F_kern=F_kern, lam_c=lam_c, tf_half_window=self.base.coocc.half_window, q_is_nonneg=True
                )
                # First-pass dyad posterior (detached like diffusion denoising -> O(1) backward cost!)
                p_dyad_1 = torch.sigmoid((log_w - log_z_tf).clamp(-20.0, 20.0)).detach()
                K_ph = self._phasing_kernel()
                delta_ph = F.conv1d(p_dyad_1, K_ph, padding=self.phasing_hw)
                log_w = (log_w + delta_ph).clamp(-25.0, 25.0)

            if delta_log_w is not None or self.use_nuc_phasing:
                log_w_override = log_w

        _, p, info = self.base.coocc(
            a,
            x_seq,
            nuc_seq_feats=nuc_seq_feats,
            x_5mc=x_5mc if self.base.input_mode == "5base" else None,
            f_5mc=f_5mc if self.base.input_mode == "5base" else None,
            log_w_nuc_override=log_w_override,
            dyad_norm=dyad_norm,
            return_nuc_info=True,
            skip_scalar_readout=True,
        )
        O_tf = info["O_tf_occ"]
        O_nuc = info.get("O_nuc_occ")
        cov_nuc = info.get("cov_nuc")
        if delta_log_w is not None and O_nuc is not None:
            # Smoothly compensate for sharp localized dyads vs mean-field 1/147 divisor (exact 1.0 at obs_frac=0).
            eff_scale = 1.0 + F.softplus(self.raw_ev_amp) * obs_frac  # [B, 1, 1]
            O_nuc = O_nuc * eff_scale
            if cov_nuc is not None:
                cov_nuc = (cov_nuc * eff_scale.squeeze(1)).clamp(0.0, 1.5)
                info = dict(info)
                info["O_nuc_occ"] = O_nuc
                info["cov_nuc"] = cov_nuc
        logits = self.base.head(x_seq.to(dtype=O_tf.dtype), O_tf, p_tf=p, O_nuc=O_nuc, cov_nuc=cov_nuc)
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
    ):
        """Pure-DNA (t=1.0, obs_mask=None) paired-haplotype evaluation for zero-leakage allelic VEP."""
        x_seq = torch.cat([x_seq_1, x_seq_2], dim=0)
        x_5mc = (
            torch.cat([x_5mc_1, x_5mc_2], dim=0)
            if (x_5mc_1 is not None and x_5mc_2 is not None)
            else None
        )
        logits, _ = self.forward(x_seq, x_5mc=x_5mc, y_m6a_obs=None, obs_mask=None)
        return logits.chunk(2, dim=0)

    @torch.no_grad()
    def sample_fibers(
        self,
        x_seq: torch.Tensor,
        *,
        x_5mc: torch.Tensor | None = None,
        n_steps: int = 8,
        temperature: float = 1.0,
        seed: int = 17,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Iterative masked-diffusion reverse sampler (`t: 1 -> 0`) from pure DNA (+ optional 5mC).

        Returns:
          y_samp  : `[B, 2, L]` binary `{0, 1}` sampled single-molecule `[mA, TomA]` tracks.
          cov_nuc : `[B, L]` final inferred latent 3D nucleosome occupancy on each sampled fiber.
        """
        self.eval()
        B, _, L = x_seq.shape
        dev = x_seq.device
        dtype = x_seq.dtype
        m_at = torch.stack([x_seq[:, 0, :], x_seq[:, 3, :]], dim=1)  # [B, 2, L]
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)

        # Assign every valid A/T base a uniform random unmasking rank in (0, 1] (MDLM linear schedule)
        u_rank = torch.rand((B, 2, L), device=dev, dtype=dtype, generator=gen)
        y_curr = torch.zeros((B, 2, L), device=dev, dtype=dtype)
        obs_mask = torch.zeros((B, 2, L), device=dev, dtype=dtype)
        last_cov = torch.zeros((B, L), device=dev, dtype=dtype)

        for step in range(1, n_steps + 1):
            lg, _, info = self.forward(
                x_seq,
                x_5mc=x_5mc,
                y_m6a_obs=y_curr if step > 1 else None,
                obs_mask=obs_mask if step > 1 else None,
                return_details=True,
            )
            if "cov_nuc" in info:
                last_cov = info["cov_nuc"]
            probs = torch.sigmoid(lg[:, 0:2, :] / max(float(temperature), 1e-3))

            # Unmask the next 1/n_steps slice of still-masked A/T positions
            thresh = float(step) / float(n_steps)
            reveal = (m_at > 0.5) & (obs_mask < 0.5) & (u_rank <= thresh + 1e-6)
            bern = (torch.rand((B, 2, L), device=dev, dtype=dtype, generator=gen) < probs).to(dtype=dtype)
            y_curr = torch.where(reveal, bern, y_curr)
            obs_mask = torch.where(reveal, torch.ones_like(obs_mask), obs_mask)

        return y_curr * m_at, last_cov


def masked_diffusion_bce_loss(
    logits: torch.Tensor,
    y4: torch.Tensor,
    target_mask_2: torch.Tensor,
    t_vec: torch.Tensor | None = None,
    *,
    mdlm_reweight: bool = True,
) -> torch.Tensor:
    """Exact masked BCE loss over masked A/T sites only (with optional MDLM `1/max(t, 0.25)` ELBO weighting)."""
    bce = F.binary_cross_entropy_with_logits(logits[:, 0:2, :], y4[:, 0:2, :], reduction="none")
    denom = target_mask_2.sum(dim=(1, 2)).clamp_min(1.0)
    per_fib = (bce * target_mask_2).sum(dim=(1, 2)) / denom
    has_tgt = (target_mask_2.sum(dim=(1, 2)) > 0.5).to(dtype=per_fib.dtype)
    if mdlm_reweight and t_vec is not None:
        # Clamped MDLM ELBO weight w(t) = 1 / max(t, 0.25) normalized to mean ~1
        w_t = 1.0 / t_vec.clamp_min(0.25)
        w_t = w_t / w_t.mean().clamp_min(1e-6)
        per_fib = per_fib * w_t
    return (per_fib * has_tgt).sum() / has_tgt.sum().clamp_min(1.0)


def compute_m6a_autocorrelation(
    y_m6a: np.ndarray,
    m_at: np.ndarray,
    max_lag: int = 230,
) -> np.ndarray:
    """Compute per-lag Pearson correlation of single-molecule binary `m6A` across lags `1..max_lag` bp.

    `y_m6a`: `[N, 2, L]` (mA, TomA), `m_at`: `[N, 2, L]` valid A/T mask.
    Collapses to strand-merged `[N, L]` binary m6A at A/T positions (ignoring G/C).
    """
    y1 = (y_m6a[:, 0, :] + y_m6a[:, 1, :]).astype(np.float64)
    m1 = ((m_at[:, 0, :] + m_at[:, 1, :]) > 0.5).astype(np.float64)
    # Global mean & var on valid A/T bases
    n_tot = max(float(m1.sum()), 1.0)
    mu = float((y1 * m1).sum() / n_tot)
    yc = (y1 - mu) * m1
    var = max(float((yc * yc).sum() / n_tot), 1e-9)

    corrs = np.zeros(max_lag, dtype=np.float64)
    for lag in range(1, max_lag + 1):
        pair_m = m1[:, :-lag] * m1[:, lag:]
        denom = max(float(pair_m.sum()), 1.0)
        cov = float((yc[:, :-lag] * yc[:, lag:]).sum() / denom)
        corrs[lag - 1] = cov / var
    return corrs


@torch.no_grad()
def evaluate_masked_diffusion(
    model: MaskedFiberDiffusion3D,
    mm: FmolMmapFile,
    *,
    input_mode: str,
    device: torch.device,
    max_eval: int = 2000,
    batch_size: int = 64,
    mask_levels: tuple[float, ...] = (0.25, 0.50, 0.75, 0.90, 1.00),
    seed: int = 17,
) -> dict:
    """Evaluate all 4 scientific axes on held-out single-molecule fibers:
      1. Masked-fiber imputation BCE & AUROC across `mask_levels` (vs local-smoothing baseline!)
      2. Unsupervised `fibertools` nucleosome discovery AUROC from raw `m6A` (`t=0.0` & `t=0.5`, ZERO ns/nl labels!)
      3. Pure-DNA (`t=1.0`) single-molecule BCE/AUROC
      4. Iterative reverse-diffusion sampling (`S=8`) autocorrelation vs `S=1` mean-field vs real fibers!
    """
    model.eval()
    N = min(len(mm), max_eval) if max_eval > 0 else len(mm)
    idx = np.linspace(0, len(mm) - 1, N, dtype=np.int64) if N < len(mm) else np.arange(len(mm), dtype=np.int64)
    rng = np.random.default_rng(seed)

    # Preload held-out evaluation fibers to CPU once (fast & deterministic across mask levels)
    rec = mm.mmap[idx]
    s_all = torch.from_numpy(np.array(rec["seq"], copy=True))
    m_all = torch.from_numpy(np.array(rec["mod"], copy=True))
    f_all = torch.from_numpy(np.array(rec["nuc_flags"], copy=True))

    # 1. Imputation across mask_levels + local-smoothing baseline (61-bp Gaussian over unmasked m6A)
    d_sm = np.arange(-30, 31, dtype=np.float32)
    k_sm = torch.tensor(np.exp(-0.5 * (d_sm / 15.0) ** 2), device=device, dtype=torch.float32).view(1, 1, -1)

    mask_metrics: dict[str, dict] = {}
    per_mol_bce_by_t: dict[float, np.ndarray] = {}

    for t_val in mask_levels:
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + int(round(t_val * 1000)))
        all_y, all_p, all_l, all_p_sm, all_cov, all_nuc = [], [], [], [], [], []
        mol_bces = np.empty(N, dtype=np.float64)
        pos = 0
        for s0 in range(0, N, batch_size):
            s1 = min(s0 + batch_size, N)
            x8 = unpack_fseq_u8_to_x8(s_all[s0:s1].to(device), m_all[s0:s1].to(device))
            xs, y4, x5 = split_x8_tensor(x8)
            mask4 = _build_mask4(x8)
            f_b = f_all[s0:s1].numpy()

            obs_m, tgt_m, _ = sample_masked_fiber_obs(y4, mask4, t_fixed=t_val, generator=gen)
            lg, _, info = model(
                xs,
                x_5mc=x5 if input_mode == "5base" else None,
                y_m6a_obs=y4 if t_val < 1.0 else None,
                obs_mask=obs_m if t_val < 1.0 else None,
                return_details=True,
            )

            # Per-molecule BCE on masked sites
            bce_map = F.binary_cross_entropy_with_logits(lg[:, 0:2, :], y4[:, 0:2, :], reduction="none")
            mbce = (bce_map * tgt_m).sum(dim=(1, 2)) / tgt_m.sum(dim=(1, 2)).clamp_min(1.0)
            mol_bces[pos : pos + (s1 - s0)] = mbce.cpu().numpy()
            pos += s1 - s0

            # Local Gaussian smoothing baseline over unmasked m6A (strictly zero-leakage)
            obs_y1 = (y4[:, 0:2, :] * obs_m).sum(dim=1, keepdim=True)
            obs_c1 = obs_m.sum(dim=1, keepdim=True)
            p_sm1 = (F.conv1d(obs_y1, k_sm, padding=30) + 0.13 * 1.5) / (F.conv1d(obs_c1, k_sm, padding=30) + 1.5)
            p_sm2 = p_sm1.expand(-1, 2, -1).clamp(1e-4, 1.0 - 1e-4)

            t_bool = (tgt_m > 0.5).cpu().numpy()
            y_np = (y4[:, 0:2, :].cpu().numpy() > 0.5).astype(np.float32)
            l_np = lg[:, 0:2, :].cpu().numpy()
            p_np = 1.0 / (1.0 + np.exp(-np.clip(l_np, -20.0, 20.0)))
            all_y.append(y_np[t_bool])
            all_p.append(p_np[t_bool])
            all_l.append(l_np[t_bool])
            all_p_sm.append(p_sm2.cpu().numpy()[t_bool])
            if "cov_nuc" in info:
                all_cov.append(info["cov_nuc"].cpu().numpy().ravel())
                all_nuc.append(((f_b & 1) != 0).astype(np.float32).ravel())

        yc = np.concatenate(all_y)
        pc = np.concatenate(all_p)
        lc = np.concatenate(all_l)
        psmc = np.concatenate(all_p_sm)
        sub = rng.choice(len(yc), size=min(200_000, len(yc)), replace=False)
        bce_m = float(np.mean(np.maximum(lc, 0.0) - lc * yc + np.log1p(np.exp(-np.abs(lc)))))
        bce_sm = float(-np.mean(yc * np.log(psmc) + (1.0 - yc) * np.log(1.0 - psmc)))
        entry = {
            "m6a_bce": round(bce_m, 5),
            "m6a_auroc": round(auroc_binary(yc[sub], pc[sub]), 5),
            "local_smooth_bce": round(bce_sm, 5),
            "local_smooth_auroc": round(auroc_binary(yc[sub], psmc[sub]), 5),
        }
        if all_cov:
            cc = np.concatenate(all_cov)
            nc = np.concatenate(all_nuc)
            csub = rng.choice(len(cc), size=min(200_000, len(cc)), replace=False)
            entry["unsup_nuc_auroc"] = round(auroc_binary(nc[csub], cc[csub]), 5)
            entry["unsup_nuc_r"] = round(pearson_r(nc[csub], cc[csub]), 5)
        mask_metrics[f"t={t_val:.2f}"] = entry
        per_mol_bce_by_t[t_val] = mol_bces

    # 2. Full-fiber (t=0.0) unsupervised nucleosome discovery AUROC (feed full raw m6A -> infer cov_nuc)
    all_cov0, all_nuc0 = [], []
    for s0 in range(0, N, batch_size):
        s1 = min(s0 + batch_size, N)
        x8 = unpack_fseq_u8_to_x8(s_all[s0:s1].to(device), m_all[s0:s1].to(device))
        xs, y4, x5 = split_x8_tensor(x8)
        mask4 = _build_mask4(x8)
        f_b = f_all[s0:s1].numpy()
        _, _, info = model(
            xs, x_5mc=x5 if input_mode == "5base" else None,
            y_m6a_obs=y4, obs_mask=mask4[:, 0:2, :], return_details=True,
        )
        if "cov_nuc" in info:
            all_cov0.append(info["cov_nuc"].cpu().numpy().ravel())
            all_nuc0.append(((f_b & 1) != 0).astype(np.float32).ravel())
    unsup_nuc_t0 = {}
    if all_cov0:
        cc0 = np.concatenate(all_cov0)
        nc0 = np.concatenate(all_nuc0)
        csub = rng.choice(len(cc0), size=min(250_000, len(cc0)), replace=False)
        unsup_nuc_t0 = {
            "unsup_nuc_auroc_t0": round(auroc_binary(nc0[csub], cc0[csub]), 5),
            "unsup_nuc_r_t0": round(pearson_r(nc0[csub], cc0[csub]), 5),
        }

    # 3. Iterative Masked-Diffusion Sampling (S=8 vs S=1 mean-field vs REAL GM12878 fibers!)
    N_samp = min(512, N)
    real_y, real_m, mf_y, diff_y = [], [], [], []
    for s0 in range(0, N_samp, batch_size):
        s1 = min(s0 + batch_size, N_samp)
        x8 = unpack_fseq_u8_to_x8(s_all[s0:s1].to(device), m_all[s0:s1].to(device))
        xs, y4, x5 = split_x8_tensor(x8)
        m_at = _build_mask4(x8)[:, 0:2, :]
        y_s1, _ = model.sample_fibers(xs, x_5mc=x5 if input_mode == "5base" else None, n_steps=1, seed=seed + s0)
        y_s8, _ = model.sample_fibers(xs, x_5mc=x5 if input_mode == "5base" else None, n_steps=8, seed=seed + s0)
        real_y.append(y4[:, 0:2, :].cpu().numpy())
        real_m.append(m_at.cpu().numpy())
        mf_y.append(y_s1.cpu().numpy())
        diff_y.append(y_s8.cpu().numpy())

    ry = np.concatenate(real_y, axis=0)
    rm = np.concatenate(real_m, axis=0)
    my = np.concatenate(mf_y, axis=0)
    dy = np.concatenate(diff_y, axis=0)

    ac_real = compute_m6a_autocorrelation(ry, rm, max_lag=220)
    ac_s1 = compute_m6a_autocorrelation(my, rm, max_lag=220)
    ac_s8 = compute_m6a_autocorrelation(dy, rm, max_lag=220)

    sampling_stats = {
        "n_sampled_fibers": int(N_samp),
        "real_mean_m6a": round(float((ry * rm).sum() / max(float(rm.sum()), 1.0)), 4),
        "s1_mean_m6a": round(float((my * rm).sum() / max(float(rm.sum()), 1.0)), 4),
        "s8_mean_m6a": round(float((dy * rm).sum() / max(float(rm.sum()), 1.0)), 4),
        "autocorr_r_s1_vs_real": round(pearson_r(ac_real, ac_s1), 4),
        "autocorr_r_s8_vs_real": round(pearson_r(ac_real, ac_s8), 4),
        "autocorr_mae_s1_vs_real": round(float(np.abs(ac_real - ac_s1).mean()), 5),
        "autocorr_mae_s8_vs_real": round(float(np.abs(ac_real - ac_s8).mean()), 5),
        "lag_summary": {
            f"lag_{lag}bp": {
                "real": round(float(ac_real[lag - 1]), 4),
                "s1_meanfield": round(float(ac_s1[lag - 1]), 4),
                "s8_diffusion": round(float(ac_s8[lag - 1]), 4),
            }
            for lag in (10, 30, 60, 100, 145, 185, 210)
        },
    }

    return {
        "mask_levels": mask_metrics,
        "unsup_nuc_t0": unsup_nuc_t0,
        "sampling": sampling_stats,
        "per_mol_bce_t1": per_mol_bce_by_t[1.00],
        "per_mol_bce_t05": per_mol_bce_by_t[0.50],
    }


def train_and_benchmark_masked_diffusion(
    *,
    fmol_dir: Path,
    fseq_dir: Path,
    precomp_locus: Path | None,
    atlas_path: Path,
    out_dir: Path,
    out_json: Path,
    epochs: int = 8,
    epoch_mols: int = 8192,
    batch_size: int = 64,
    io_workers: int = 4,
    lr: float = 0.008,
    p_pure_dna: float = 0.25,
    max_eval: int = 2000,
    seed: int = 17,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    d_pre = np.load(precomp_locus, allow_pickle=True) if (precomp_locus is not None and precomp_locus.exists()) else None
    tfs, pfms, fps = load_all_unique_tfs_panel(atlas_path)
    W_pwm = build_pwm_kernels(pfms, k_len=21)
    if d_pre is not None:
        pwm_means = torch.from_numpy(d_pre["pwm_means"])
        pwm_stds = torch.from_numpy(d_pre["pwm_stds"])
    else:
        pwm_means, pwm_stds = compute_uniform_pwm_stats(W_pwm)

    mm_va = FmolMmapFile(fmol_dir / "va.fmol")
    mm_te = FmolMmapFile(fmol_dir / "te.fmol")
    fseq_te = load_split_from_fseq(fseq_dir / "te.fseq") if (fseq_dir / "te.fseq").exists() else None

    # Controlled 3-arm comparison on the exact same 5-base 3D 1KX5 + linker-edge architecture:
    #   1. baseline_unsup_admc3       : Standard unconditioned single-mol BCE (t=1.0 always, no diffusion/phasing)
    #   2. mdlm_5base_3d_pfmc3        : Biophysical Masked-Fiber Diffusion (.pfmc3 + 1KX5 + phasing + TF evidence)
    #   3. mdlm_5base_3d_admc3        : Biophysical Masked-Fiber Diffusion (.admc3 16-dinuc + 1KX5 + phasing + TF evidence)
    arm_configs = [
        ("baseline_unsup_admc3", True, False, False, False, 1.0),
        ("mdlm_5base_3d_pfmc3", False, True, True, True, p_pure_dna),
        ("mdlm_5base_3d_admc3", True, True, True, True, p_pure_dna),
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    bce_t1_map: dict[str, np.ndarray] = {}
    bce_t05_map: dict[str, np.ndarray] = {}
    dp_map: dict[str, np.ndarray] = {}
    t_all = time.perf_counter()

    for run_name, use_dinuc, use_diff, use_phasing, use_tf_ev, p_pure in arm_configs:
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        base_m = FiberSeq3DModel(
            W_pwm, fps, pwm_means=pwm_means, pwm_stds=pwm_stds,
            input_mode="5base", use_dinuc=use_dinuc, use_signed_tf_open=True,
            use_nucleosome=True, nucleosome_mode="crystal_3d",
            decouple_active_eviction=True, enforce_nuc_blocking=True,
            learn_linker_edge=True, init_alpha_nuc=0.10, train_footprints=False,
            n_steps=1, seed=seed,
        ).to(device)
        with torch.no_grad():
            base_m.coocc.nucleosome.w_gc.fill_(0.0)
            rec0 = mm_va.mmap[:64]
            x0 = unpack_fseq_u8_to_x8(
                torch.from_numpy(np.array(rec0["seq"], copy=True)).to(device),
                torch.from_numpy(np.array(rec0["mod"], copy=True)).to(device),
            )
            xs0, _, x50 = split_x8_tensor(x0)
            base_m.calibrate_nucleosome(xs0, x_5mc=x50)

        model = MaskedFiberDiffusion3D(
            base_m, use_nuc_phasing=use_phasing, use_tf_evidence=use_tf_ev
        ).to(device)

        if not use_diff:
            # Freeze diffusion-only params for the clean unconditioned baseline
            for n, p in model.named_parameters():
                if not n.startswith("base."):
                    p.requires_grad_(False)

        reg_p = [p for n, p in model.named_parameters() if p.requires_grad and ("W_dinuc" in n or "W_5mc" in n or "W_ev_tf" in n)]
        sig_p = [p for n, p in model.named_parameters() if p.requires_grad and ("w_tf_open" in n or "raw_signed_patch" in n)]
        special = {id(p) for p in reg_p} | {id(p) for p in sig_p}
        other_p = [p for p in model.parameters() if p.requires_grad and id(p) not in special]
        groups = [{"params": other_p, "lr": lr, "weight_decay": 1e-4}]
        if reg_p:
            groups.append({"params": reg_p, "lr": lr * 0.5, "weight_decay": 2e-2})
        if sig_p:
            groups.append({"params": sig_p, "lr": lr * 1.5, "weight_decay": 1e-3})
        opt = torch.optim.AdamW(groups)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)

        sm_ds, sm_loader = build_fmol_mmap_dataloader(
            fmol_dir / "tr.fmol",
            batch_size=batch_size, num_workers=io_workers, prefetch_factor=4,
            pin_memory=(device.type == "cuda"), rc_augment=True, shuffle=True,
            max_mols_epoch=epoch_mols, seed=seed,
        )

        best_val = 1e9
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        tot_seqs = 0
        t_tr = time.perf_counter()
        gen_tr = torch.Generator(device=device)
        gen_tr.manual_seed(seed + 101)

        for ep in range(1, epochs + 1):
            model.train()
            sm_ds.set_epoch(ep)
            for s_u8, m_u8, _ in sm_loader:
                x8 = unpack_fseq_u8_to_x8(s_u8.to(device, non_blocking=True), m_u8.to(device, non_blocking=True))
                xs, y4, x5 = split_x8_tensor(x8)
                mask4 = _build_mask4(x8)

                opt.zero_grad(set_to_none=True)
                if use_diff:
                    obs_m, tgt_m, t_vec = sample_masked_fiber_obs(
                        y4, mask4, p_pure_dna=p_pure, generator=gen_tr
                    )
                    lg, _ = model(xs, x_5mc=x5, y_m6a_obs=y4, obs_mask=obs_m)
                    loss = masked_diffusion_bce_loss(lg, y4, tgt_m, t_vec, mdlm_reweight=True)
                else:
                    lg, _ = model.base(xs, x_5mc=x5)
                    loss, _ = fiberseq_masked_bce_loss(lg, y4, mask4, input_mode="5base")

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tot_seqs += len(x8)
            sched.step()

            # Fast chunked validation on 512 fibers (keeps peak VRAM bounded by batch_size)
            model.eval()
            with torch.no_grad():
                gv = torch.Generator(device=device)
                gv.manual_seed(seed + 7)
                v_sum, v_n = 0.0, 0
                for vs0 in range(0, min(512, len(mm_va)), batch_size):
                    vs1 = min(vs0 + batch_size, min(512, len(mm_va)))
                    rec_v = mm_va.mmap[vs0:vs1]
                    xv = unpack_fseq_u8_to_x8(
                        torch.from_numpy(np.array(rec_v["seq"], copy=True)).to(device),
                        torch.from_numpy(np.array(rec_v["mod"], copy=True)).to(device),
                    )
                    xsv, y4v, x5v = split_x8_tensor(xv)
                    m4v = _build_mask4(xv)
                    if use_diff:
                        om_v, tm_v, _ = sample_masked_fiber_obs(y4v, m4v, t_fixed=0.5, generator=gv)
                        lg_m, _ = model(xsv, x_5mc=x5v, y_m6a_obs=y4v, obs_mask=om_v)
                        lg_p, _ = model(xsv, x_5mc=x5v, y_m6a_obs=None, obs_mask=None)
                        vb = float(
                            0.5 * masked_diffusion_bce_loss(lg_m, y4v, tm_v, mdlm_reweight=False)
                            + 0.5 * fiberseq_masked_bce_loss(lg_p, y4v, m4v, input_mode="5base")[0]
                        )
                    else:
                        lg_p, _ = model.base(xsv, x_5mc=x5v)
                        vb = float(fiberseq_masked_bce_loss(lg_p, y4v, m4v, input_mode="5base")[0])
                    v_sum += vb * (vs1 - vs0)
                    v_n += (vs1 - vs0)
                v_score = v_sum / max(v_n, 1)
            if v_score < best_val:
                best_val = v_score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        train_seq_s = tot_seqs / max(time.perf_counter() - t_tr, 1e-6)
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        # Full held-out evaluation
        ev_md = evaluate_masked_diffusion(
            model, mm_te, input_mode="5base", device=device, max_eval=max_eval, batch_size=batch_size, seed=seed
        )
        bce_t1_map[run_name] = ev_md.pop("per_mol_bce_t1")
        bce_t05_map[run_name] = ev_md.pop("per_mol_bce_t05")

        # Pure-DNA (t=1.0) zero-shot diploid VEP on all 6,039 held-out SNPs + 800 locus windows
        te_vep, te_dp = None, None
        eval_pure = model if use_diff else model.base
        if fseq_te is not None:
            te_vep, te_dp = evaluate_allelic_split(
                eval_pure, fseq_te, input_mode="5base", win_start=78, win_end=178,
                device=device, use_amp=False, batch_size=batch_size,
            )
            dp_map[run_name] = te_dp
        te_locus = (
            evaluate_locus_test(eval_pure, d_pre, input_mode="5base", device=device, use_amp=False, batch_size=batch_size)
            if d_pre is not None else None
        )

        nuc = model.base.coocc.nucleosome
        learned = {
            "alpha_nuc": round(float(nuc.alpha_nuc().detach()), 4),
            "w_arm_mask": round(float(nuc.w_arm_mask().detach()), 4),
            "w_gyre": round(float(nuc.w_gyre().detach()), 4),
            "edge_gain": round(float(nuc.linker_edge_gain().detach()), 4),
            "edge_pos_bp": round(float(nuc.linker_edge_pos().detach()), 2),
        }
        if use_diff:
            learned["w_ev_open"] = [round(float(x), 3) for x in model.w_ev_open.detach().cpu()]
            learned["w_ev_closed"] = [round(float(x), 3) for x in model.w_ev_closed.detach().cpu()]
            if model.w_phasing is not None:
                learned["w_phasing"] = [round(float(x), 3) for x in model.w_phasing.detach().cpu()]
                learned["phasing_gate"] = round(float(F.softplus(model.raw_phasing_gate).detach()), 4)

        res = {
            "run_name": run_name,
            "use_dinuc": use_dinuc,
            "use_diffusion": use_diff,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "train_seqs_per_s": round(train_seq_s, 1),
            "masked_diffusion_eval": ev_md,
            "test_allelic_vep_t1": te_vep,
            "test_locus_t1": te_locus,
            "learned_params": learned,
        }
        results[run_name] = res
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out_dir / f"state_{run_name}.pt")
        torch.save({k: v.detach().cpu() for k, v in model.base.state_dict().items()}, out_dir / f"base_state_{run_name}.pt")
        if te_dp is not None:
            np.save(out_dir / f"te_dp_{run_name}.npy", te_dp.astype(np.float32))

        ml = ev_md["mask_levels"]
        sp = ev_md["sampling"]
        u0 = ev_md["unsup_nuc_t0"]
        vep_s = "" if te_vep is None else f" | VEP_t1 all_r={te_vep['all_r']:.4f} gen_r={te_vep['genetic_low5mc_r']}"
        print(
            f"[{run_name}] {res['elapsed_s']:.1f}s ({train_seq_s:.0f} seq/s) | "
            f"t=1.0 bce={ml['t=1.00']['m6a_bce']:.5f} auroc={ml['t=1.00']['m6a_auroc']:.4f} | "
            f"t=0.5 bce={ml['t=0.50']['m6a_bce']:.5f} auroc={ml['t=0.50']['m6a_auroc']:.4f} (smooth={ml['t=0.50']['local_smooth_auroc']:.4f}) | "
            f"unsup_nuc_t0={u0.get('unsup_nuc_auroc_t0')} | "
            f"samp_ac_r S1={sp['autocorr_r_s1_vs_real']:.3f} -> S8={sp['autocorr_r_s8_vs_real']:.3f}{vep_s}",
            flush=True,
        )

    # Paired bootstraps
    boots_t1 = {}
    boots_t05 = {}
    boots_vep = {}
    for a, b in [
        ("baseline_unsup_admc3", "mdlm_5base_3d_pfmc3"),
        ("baseline_unsup_admc3", "mdlm_5base_3d_admc3"),
        ("mdlm_5base_3d_pfmc3", "mdlm_5base_3d_admc3"),
    ]:
        if a in bce_t1_map and b in bce_t1_map:
            boots_t1[f"{b}__vs__{a}"] = paired_bootstrap_mean_diff(bce_t1_map[a], bce_t1_map[b], B=1000, seed=seed)
            boots_t05[f"{b}__vs__{a}"] = paired_bootstrap_mean_diff(bce_t05_map[a], bce_t05_map[b], B=1000, seed=seed)
        if fseq_te is not None and a in dp_map and b in dp_map:
            boots_vep[f"{b}__vs__{a}"] = paired_bootstrap_r(fseq_te["delta_acc"], dp_map[a], dp_map[b], B=1000, seed=seed)

    summary = {
        "device": str(device),
        "epochs": epochs,
        "epoch_mols": epoch_mols,
        "p_pure_dna": p_pure_dna,
        "max_eval": max_eval,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "arms": results,
        "paired_bootstrap_t1_bce": boots_t1,
        "paired_bootstrap_t05_bce": boots_t05,
        "paired_bootstrap_t1_vep": boots_vep,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nWrote {out_json} in {summary['total_wall_s']:.1f}s", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fmol-dir", type=Path, default=DEFAULT_FMOL_DIR)
    ap.add_argument("--fseq-dir", type=Path, default=DEFAULT_FSEQ_DIR)
    ap.add_argument("--precomp-locus", type=Path, default=DEFAULT_PRECOMP_121)
    ap.add_argument("--atlas", type=Path, default=DEFAULT_ATLAS)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--epoch-mols", type=int, default=8192)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--io-workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.008)
    ap.add_argument("--p-pure-dna", type=float, default=0.25)
    ap.add_argument("--max-eval", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    train_and_benchmark_masked_diffusion(
        fmol_dir=args.fmol_dir,
        fseq_dir=args.fseq_dir,
        precomp_locus=args.precomp_locus,
        atlas_path=args.atlas,
        out_dir=args.out_dir,
        out_json=args.out_json,
        epochs=args.epochs,
        epoch_mols=args.epoch_mols,
        batch_size=args.batch_size,
        io_workers=args.io_workers,
        lr=args.lr,
        p_pure_dna=args.p_pure_dna,
        max_eval=args.max_eval,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
