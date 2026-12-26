"""PyTorch end-to-end differentiable C=10 3D footprint co-occupancy layer.

Provides:
  1. Exact PyTorch F.conv1d / F.conv_transpose1d port of pfmc2/diff_footprint.py
     (`equilibrium="mean_field"`, verified < 1e-6 against the NumPy reference).
  2. Affinity-invariant Boltzmann steric partition normalization (`equilibrium="boltzmann"`)
     in the exact same O(K * C * L_K * L) shared C=10 DNA occupancy field:
       w = exp(clip(a, -15, 15))
       c_net = ReLU(correlate(Lambda_clash * splat(w, F_norm), F_norm) - w * S_self)
       p_steric = w / (1 + w + c_net)
     with exact self-exclusion, exact reverse-complement equivariance, and an optional
     second-pass cooperative modulation (Major <-> Minor opposite-groove & adjacent-sector).
  3. Prior-anchored regularization `prior_anchor_loss()` penalizing ||theta - theta_PFMC2||^2
     so structural priors do not collapse under zero-centered weight decay.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dna_motif_vector import B_TWIST
from diff_footprint import (
    N_CHANNELS,
    N_GROOVE_CH,
    N_SECTOR_CH,
    RC_PERM_10,
    SECTOR_ANGLES_DEG,
    params_from_pfmc2_footprint,
)

DEFAULT_NUCLEOSOME_FOOTPRINT_PATH = (
    Path(__file__).resolve().parent / "atlas_v03" / "nucleosome_1kx5_footprint.json"
)


def load_nucleosome_footprint_json(path: str | Path | None = None) -> dict:
    """Load crystal-derived [10, 147] C=10 nucleosome footprint JSON (default: PDB 1KX5)."""
    p = DEFAULT_NUCLEOSOME_FOOTPRINT_PATH if path is None else Path(path)
    return json.loads(p.read_text())


class Nucleosome3DCompetitionField(nn.Module):
    """Crystal-derived 3D C=10 nucleosome competition field with Mirny collaborative eviction.

    Operates in the exact same local base-pair cylindrical C=10 DNA coordinate frame as
    `DiffFootprintCooccupancyLayer` (`[Major, Minor, FwdBB, RevBB, 6 x 60 deg body sectors]`):

      - `mode="crystal_3d"` (default): loads the 1.9 A PDB 1KX5 147-bp nucleosome core particle
        footprint separated into:
          * `F_core` [10, 147] : H3/H4 tetrasome core (inner ~73 bp)
          * `F_arm`  [10, 147] : H2A/H2B outer dimers (peelable outer ~36 bp arms)
          * `F_gyre` [10, 147] : neighboring DNA superhelical gyre steric wall
        TF occupancy odds are splatted into C=10 and correlated with the nucleosome 3D kernel
        to compute steric-clash-weighted Mirny eviction `log_z_tf_3d(d)`, and nucleosome dyad
        odds `ratio_d` are splatted through `F_nuc_mask = (F_core + w_arm_mask * F_arm + w_gyre * F_gyre) / L_nuc`
        directly into the shared C=10 field `O_nuc [B, 10, L]` and correlated with TF C=10 kernels
        `F_tf_nuc`, yielding rotational-phase-aware, strand-aware, TF-specific 3D histone clash.
      - `mode="1d_two_zone"`: isotropic 1D two-zone 36-bp outer-wrap baseline (no C=10 rotational
        phase or gyre wall) for controlled 3D-vs-1D benchmarking.

    All sequence specificity, splatting, and correlation operations are strictly reverse-complement
    equivariant (`< 1e-5` in float32, `< 1e-12` in float64).
    """

    def __init__(
        self,
        K: int,
        *,
        mode: str = "crystal_3d",
        footprint_path: str | Path | None = None,
        nuc_half_window: int = 73,
        core_half_window: int = 36,
        init_alpha_nuc: float = 0.02,
        decouple_active_eviction: bool = False,
        use_5mc_input: bool = False,
        learn_linker_edge: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if mode not in ("crystal_3d", "1d_two_zone"):
            raise ValueError(f"Unknown nucleosome mode: {mode}")
        self.K = int(K)
        self.mode = mode
        self.decouple_active_eviction = bool(decouple_active_eviction)
        self.use_5mc_input = bool(use_5mc_input)
        self.learn_linker_edge = bool(learn_linker_edge) and (mode == "crystal_3d")
        self.dtype = dtype

        if mode == "crystal_3d":
            nuc_data = load_nucleosome_footprint_json(footprint_path)
            F_core = np.asarray(nuc_data["F_core"], dtype=np.float64)
            F_arm = np.asarray(nuc_data["F_arm"], dtype=np.float64)
            F_gyre = np.asarray(nuc_data["F_gyre"], dtype=np.float64)
            if F_core.ndim != 2 or F_core.shape[0] != N_CHANNELS or F_core.shape[1] % 2 != 1:
                raise ValueError(f"Expected [10, odd] nucleosome footprint, got {F_core.shape}")
            k_len = int(F_core.shape[1])
            self.half_window = k_len // 2
            self.k_len = k_len
            self.register_buffer("F_core", torch.tensor(F_core, dtype=dtype))
            self.register_buffer("F_arm", torch.tensor(F_arm, dtype=dtype))
            self.register_buffer("F_gyre", torch.tensor(F_gyre, dtype=dtype))
        else:
            self.half_window = int(nuc_half_window)
            self.k_len = 2 * self.half_window + 1
            self.register_buffer("F_core", None)
            self.register_buffer("F_arm", None)
            self.register_buffer("F_gyre", None)

        self.core_half_window = min(int(core_half_window), max(self.half_window - 1, 1))
        d = np.arange(-self.half_window, self.half_window + 1, dtype=np.float64)

        # Even sequence-affinity envelope (normalized to sum=1) and zero-mean 10.5-bp rotational kernel.
        sigma = max(4.0, 0.55 * self.half_window)
        h_env = np.exp(-0.5 * (d / sigma) ** 2)
        h_env = h_env / h_env.sum()

        h_rot = h_env * np.cos(2.0 * math.pi * d / 10.5)
        h_rot = h_rot - h_rot.mean()
        h_rot = h_rot / max(float(np.abs(h_rot).sum()), 1e-8)

        h_core = (np.abs(d) <= self.core_half_window).astype(np.float64)
        h_arm = (np.abs(d) > self.core_half_window).astype(np.float64)
        h_arm_norm = h_arm / max(float(h_arm.sum()), 1.0)

        self.register_buffer("h_env", torch.tensor(h_env, dtype=dtype).view(1, 1, self.k_len))
        self.register_buffer("h_rot", torch.tensor(h_rot, dtype=dtype).view(1, 1, self.k_len))
        self.register_buffer("h_core", torch.tensor(h_core, dtype=dtype).view(1, 1, self.k_len))
        self.register_buffer("h_arm", torch.tensor(h_arm, dtype=dtype).view(1, 1, self.k_len))
        self.register_buffer("h_arm_norm", torch.tensor(h_arm_norm, dtype=dtype).view(1, 1, self.k_len))
        self.register_buffer("abs_d", torch.tensor(np.abs(d), dtype=dtype))

        # Zero-anchored low-weight concentration coupling alpha_nuc = softplus(raw_alpha_nuc - alpha_shift).
        a0 = max(float(init_alpha_nuc), 1e-4)
        alpha_shift = -math.log(max(math.exp(a0) - 1.0, 1e-6))
        self.register_buffer("alpha_shift", torch.tensor(alpha_shift, dtype=dtype))
        self.raw_alpha_nuc = nn.Parameter(torch.tensor(0.0, dtype=dtype))
        self.mu_nuc = nn.Parameter(torch.tensor(0.0, dtype=dtype))

        # Weak RC-symmetric sequence specificity priors (all learnable, O(1) scale on random DNA).
        self.w_gc = nn.Parameter(torch.tensor(0.50, dtype=dtype))
        self.w_polyA = nn.Parameter(torch.tensor(0.60, dtype=dtype))
        self.w_rot = nn.Parameter(torch.tensor(0.30, dtype=dtype))
        self.w_polyA_arm = nn.Parameter(torch.tensor(0.0, dtype=dtype))
        if self.use_5mc_input:
            self.w_5mc = nn.Parameter(torch.tensor(0.0, dtype=dtype))
        else:
            self.register_parameter("w_5mc", None)

        # Two-zone H2A/H2B outer-arm (~36 bp) unwrapping weights relative to inner H3/H4 core (init 0.5).
        self.raw_w_arm_evict = nn.Parameter(torch.tensor(0.0, dtype=dtype))
        self.raw_w_arm_mask = nn.Parameter(torch.tensor(0.0, dtype=dtype))
        if mode == "crystal_3d":
            # Second-gyre DNA steric wall weight (sigmoid(0.85) ~= 0.70, matching 1KX5 clash atlas).
            self.raw_w_gyre = nn.Parameter(torch.tensor(0.85, dtype=dtype))
        else:
            self.register_parameter("raw_w_gyre", None)

        if self.learn_linker_edge:
            # Symmetric outer linker-exit radial modulation (strictly positive, 1.0 at init, RC-exact).
            self.raw_edge_gain = nn.Parameter(torch.tensor(0.0, dtype=dtype))
            self.raw_edge_pos = nn.Parameter(torch.tensor(0.0, dtype=dtype))
        else:
            self.register_parameter("raw_edge_gain", None)
            self.register_parameter("raw_edge_pos", None)

        # Residual per-TF sensitivity beyond 3D steric clash (sigmoid(+1.0) ~= 0.73).
        self.raw_nuc_sens = nn.Parameter(torch.full((self.K,), 1.0, dtype=dtype))
        if self.decouple_active_eviction and mode == "crystal_3d":
            # Active remodeler-mediated eviction per TF (allows low-clash pioneers to open chromatin!).
            self.raw_active_evict_scale = nn.Parameter(torch.tensor(0.0, dtype=dtype))
            self.raw_pioneer_evict = nn.Parameter(torch.zeros((self.K,), dtype=dtype))
        else:
            self.register_parameter("raw_active_evict_scale", None)
            self.register_parameter("raw_pioneer_evict", None)

    def alpha_nuc(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha_nuc - self.alpha_shift)

    def w_arm_evict(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_w_arm_evict)

    def w_arm_mask(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_w_arm_mask)

    def w_gyre(self) -> torch.Tensor | None:
        if self.raw_w_gyre is None:
            return None
        return torch.sigmoid(self.raw_w_gyre)

    def linker_edge_pos(self) -> torch.Tensor | None:
        if self.raw_edge_pos is None:
            return None
        return 48.0 + 20.0 * torch.sigmoid(self.raw_edge_pos)

    def linker_edge_gain(self) -> torch.Tensor | None:
        if self.raw_edge_gain is None:
            return None
        return self.raw_edge_gain.clamp(-2.5, 2.5)

    def linker_edge_envelope(self) -> torch.Tensor | None:
        """Strictly symmetric positive radial linker-exit envelope [1, L_nuc] (1.0 at init)."""
        if not self.learn_linker_edge or self.raw_edge_gain is None or self.raw_edge_pos is None:
            return None
        d_exit = self.linker_edge_pos()
        gain = self.linker_edge_gain()
        s_exit = torch.sigmoid((self.abs_d - d_exit) / 3.0)
        return torch.exp(gain * s_exit).unsqueeze(0)

    def effective_footprint_mask(self) -> torch.Tensor:
        """Effective [10, L_nuc] 3D nucleosome masking kernel (unnormalized per-dyad occupancy)."""
        if self.mode != "crystal_3d":
            raise RuntimeError("effective_footprint_mask is only defined for mode='crystal_3d'")
        F_eff = self.F_core + self.w_arm_mask() * self.F_arm + self.w_gyre() * self.F_gyre
        env = self.linker_edge_envelope()
        return F_eff * env if env is not None else F_eff

    def effective_footprint_evict(self) -> torch.Tensor:
        """Effective [10, L_nuc] 3D nucleosome eviction kernel."""
        if self.mode != "crystal_3d":
            raise RuntimeError("effective_footprint_evict is only defined for mode='crystal_3d'")
        F_eff = self.F_core + self.w_arm_evict() * self.F_arm + self.w_gyre() * self.F_gyre
        env = self.linker_edge_envelope()
        return F_eff * env if env is not None else F_eff

    def precompute_sequence_features(
        self, x_oh: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute strictly RC-symmetric static sequence features (f_gc, f_polyA, f_rot, f_polyA_arm)."""
        x = x_oh.to(dtype=self.h_env.dtype)
        x_a, x_c, x_g, x_t = x[:, 0, :], x[:, 1, :], x[:, 2, :], x[:, 3, :]
        ww = x_a + x_t
        ss = x_c + x_g
        gc_minus_at = (ss - ww).unsqueeze(1)  # [B, 1, L_ext]

        def _sym_dimer(pair: torch.Tensor) -> torch.Tensor:
            return 0.5 * (F.pad(pair, (0, 1)) + F.pad(pair, (1, 0)))

        aa_tt = _sym_dimer(x_a[:, :-1] * x_a[:, 1:] + x_t[:, :-1] * x_t[:, 1:]).unsqueeze(1) - 0.125
        ww_di = _sym_dimer(ww[:, :-1] * ww[:, 1:])
        ss_di = _sym_dimer(ss[:, :-1] * ss[:, 1:])
        rot_di = (ww_di - ss_di).unsqueeze(1)

        pad = self.half_window
        f_gc = F.conv1d(gc_minus_at, self.h_env, padding=pad)
        f_polyA = F.conv1d(aa_tt, self.h_env, padding=pad)
        f_rot = F.conv1d(rot_di, self.h_rot, padding=pad)
        f_polyA_arm = F.conv1d(aa_tt, self.h_arm_norm, padding=pad)
        return f_gc, f_polyA, f_rot, f_polyA_arm

    def precompute_5mc_feature(self, x_5mc: torch.Tensor) -> torch.Tensor:
        """Strictly RC-symmetric smoothed 5mC density field from [B, 2, L_ext] (mC, GomC)."""
        mc_sum = (x_5mc[:, 0:1, :] + x_5mc[:, 1:2, :]).to(dtype=self.h_env.dtype)
        return F.conv1d(mc_sum, self.h_env, padding=self.half_window)

    def sequence_affinity(
        self,
        x_oh: torch.Tensor | None = None,
        *,
        seq_feats: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        x_5mc: torch.Tensor | None = None,
        f_5mc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute strictly RC-symmetric nucleosome log-affinity field [B, 1, L_ext]."""
        if seq_feats is None:
            if x_oh is None:
                raise ValueError("Either x_oh or seq_feats must be provided")
            seq_feats = self.precompute_sequence_features(x_oh)
        f_gc, f_polyA, f_rot, f_polyA_arm = seq_feats
        a_nuc = 5.0 * (
            self.w_gc * f_gc
            - self.w_polyA * f_polyA
            + self.w_rot * f_rot
            - self.w_polyA_arm * f_polyA_arm
        )
        if self.w_5mc is not None and (x_5mc is not None or f_5mc is not None):
            if f_5mc is None:
                f_5mc = self.precompute_5mc_feature(x_5mc)
            a_nuc = a_nuc + 10.0 * self.w_5mc * f_5mc
        return a_nuc.clamp(-6.0, 6.0)

    def log_boltzmann_weight(
        self,
        x_oh: torch.Tensor | None = None,
        *,
        seq_feats: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        x_5mc: torch.Tensor | None = None,
        f_5mc: torch.Tensor | None = None,
        batch_size: int | None = None,
        seq_len_ext: int | None = None,
    ) -> torch.Tensor:
        if x_oh is None and seq_feats is None:
            if batch_size is None or seq_len_ext is None:
                raise ValueError("Provide x_oh/seq_feats or (batch_size, seq_len_ext)")
            return self.mu_nuc.clamp(-25.0, 25.0).view(1, 1, 1).expand(batch_size, 1, seq_len_ext)
        return (
            self.mu_nuc + self.sequence_affinity(x_oh, seq_feats=seq_feats, x_5mc=x_5mc, f_5mc=f_5mc)
        ).clamp(-25.0, 25.0)

    def _normalized_tf_nuc_kernels(self, F_kern: torch.Tensor, lam_c: torch.Tensor) -> torch.Tensor:
        """Normalize [2K, 10, L_K] TF kernels by RC-symmetric channel weights for O(1) 3D clash."""
        lam_norm = lam_c / lam_c.mean().clamp_min(1e-6)
        F_w = F_kern * lam_norm[None, :, None]
        mass = F_w.sum(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        return F_w / mass

    def compute_log_z_tf(
        self,
        q: torch.Tensor,
        *,
        F_kern: torch.Tensor | None = None,
        lam_c: torch.Tensor | None = None,
        tf_half_window: int = 10,
        left_pad: int = 0,
        right_pad: int = 0,
        q_is_nonneg: bool = False,
        s2_precomp: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute Mirny eviction log_z_tf [B, 1, L_ext] (and F_tf_nuc when crystal_3d)."""
        q_pos = q if q_is_nonneg else q.clamp_min(0.0)
        pad = self.half_window
        if s2_precomp is None:
            sens = torch.sigmoid(self.raw_nuc_sens)  # [K]
            s2 = torch.cat([sens, sens])[None, :, None]  # [1, 2K, 1]
        else:
            s2 = s2_precomp
        log1p_q = torch.log1p(q_pos)  # computed ONCE and shared across 3D + active eviction!

        if self.mode == "crystal_3d":
            if F_kern is None or lam_c is None:
                raise ValueError("mode='crystal_3d' requires F_kern and lam_c")
            F_tf_nuc = self._normalized_tf_nuc_kernels(F_kern, lam_c)  # [2K, 10, L_K]
            ell_u = s2 * log1p_q  # [B, 2K, L]
            # Exact adjoint of 3D C=10 nucleosome-TF steric clash:
            # log_z_tf(d) = sum_{u, l} s_u * log(1 + q_{u,l}) * gamma_3d(u, l - d)
            O_ell = F.conv_transpose1d(ell_u, F_tf_nuc, padding=tf_half_window)  # [B, 10, L]
            if left_pad > 0 or right_pad > 0:
                O_ell_ext = F.pad(O_ell, (left_pad, right_pad))  # [B, 10, L_ext]
            else:
                O_ell_ext = O_ell
            F_ev = self.effective_footprint_evict().unsqueeze(0)  # [1, 10, L_nuc]
            log_z_tf = F.conv1d(O_ell_ext, F_ev, padding=pad)  # [B, 1, L_ext]
            if self.raw_active_evict_scale is not None and self.raw_pioneer_evict is not None:
                # Decoupled active remodeler-mediated eviction (pioneers can bind solvent face AND evict!).
                p_ev = torch.sigmoid(self.raw_pioneer_evict)  # [K]
                p_ev2 = torch.cat([p_ev, p_ev])
                ell_act = torch.einsum("bul,u->bl", log1p_q, p_ev2).unsqueeze(1)
                if left_pad > 0 or right_pad > 0:
                    ell_act = F.pad(ell_act, (left_pad, right_pad))
                h_ev = self.h_core + self.w_arm_evict() * self.h_arm
                log_z_tf = log_z_tf + F.softplus(self.raw_active_evict_scale) * F.conv1d(ell_act, h_ev, padding=pad)
            return log_z_tf.clamp(0.0, 40.0), F_tf_nuc

        ell_tf = torch.einsum("bul,u->bl", log1p_q, s2.view(-1)).unsqueeze(1)  # [B, 1, L]
        if left_pad > 0 or right_pad > 0:
            ell_tf_ext = F.pad(ell_tf, (left_pad, right_pad))
        else:
            ell_tf_ext = ell_tf
        h_ev = self.h_core + self.w_arm_evict() * self.h_arm
        log_z_tf = F.conv1d(ell_tf_ext, h_ev, padding=pad).clamp(0.0, 40.0)
        return log_z_tf, None

    def apply_competition(
        self,
        log_w_nuc: torch.Tensor,
        q: torch.Tensor,
        *,
        F_kern: torch.Tensor | None = None,
        lam_c: torch.Tensor | None = None,
        tf_half_window: int = 10,
        left_pad: int = 0,
        right_pad: int = 0,
        q_is_nonneg: bool = False,
        dyad_norm: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Apply nucleosome-TF competition and return (p_post, cov_nuc, diagnostics)."""
        pad = self.half_window
        L = q.shape[2]
        q_pos = q if q_is_nonneg else q.clamp_min(0.0)
        sens = torch.sigmoid(self.raw_nuc_sens)  # [K]
        s2 = torch.cat([sens, sens])[None, :, None]  # [1, 2K, 1]

        log_z_tf, F_tf_nuc = self.compute_log_z_tf(
            q_pos,
            F_kern=F_kern,
            lam_c=lam_c,
            tf_half_window=tf_half_window,
            left_pad=left_pad,
            right_pad=right_pad,
            q_is_nonneg=True,
            s2_precomp=s2,
        )

        # Mirny dyad occupancy p_nuc(d) = sigmoid(log_w_nuc(d) - log_z_tf(d))
        diff = (log_w_nuc - log_z_tf).clamp(-20.0, 20.0)
        p_nuc_dyad = torch.sigmoid(diff)  # [B, 1, L_ext]

        # Normalize by 147 bp for dense mean-field dyad density, or 1.0 for discrete single-molecule dyads.
        norm_div = float(self.k_len) if dyad_norm is None else float(dyad_norm)
        h_mk = (self.h_core + self.w_arm_mask() * self.h_arm) / norm_div
        cov_ext = F.conv1d(p_nuc_dyad, h_mk, padding=pad).squeeze(1)  # [B, L_ext]
        cov_nuc = cov_ext[:, left_pad : left_pad + L]

        # Leave-self-out nucleosome competition odds.
        alpha = self.alpha_nuc()
        ratio_d = torch.exp(diff.clamp(-30.0, 12.0))  # [B, 1, L_ext]

        if self.mode == "crystal_3d":
            assert F_tf_nuc is not None
            # Fused single conv1d over [ratio_d; p_nuc_dyad] for 2x better kernel L2 cache reuse.
            F_nuc_mask = self.effective_footprint_mask() / norm_div  # [10, L_nuc]
            F_nuc_splat = F_nuc_mask.flip(1).unsqueeze(1).contiguous()  # [10, 1, L_nuc]
            O_both = F.conv1d(torch.cat([ratio_d, p_nuc_dyad], dim=0), F_nuc_splat, padding=pad)
            O_nuc_ext, O_nuc_occ_ext = O_both.chunk(2, dim=0)
            O_nuc_ins = O_nuc_ext[:, :, left_pad : left_pad + L]  # [B, 10, L]
            O_nuc_occ = O_nuc_occ_ext[:, :, left_pad : left_pad + L]
            # Correlate with each TF's C=10 footprint -> rotational-phase-specific 3D histone clash!
            c_nuc = F.conv1d(O_nuc_ins, F_tf_nuc, padding=tf_half_window)  # [B, 2K, L]
        else:
            r_nuc_ext = F.conv1d(ratio_d, h_mk, padding=pad)  # [B, 1, L_ext]
            c_nuc = r_nuc_ext[:, :, left_pad : left_pad + L]  # [B, 1, L] broadcast to [B, 2K, L]
            O_nuc_occ = cov_nuc.unsqueeze(1).expand(-1, N_CHANNELS, -1)

        one_plus_q = 1.0 + q_pos
        B_nuc = ((alpha * s2) * (c_nuc * one_plus_q).clamp(0.0, 100.0)).clamp(0.0, 1e4)
        p = q_pos / (one_plus_q + B_nuc)
        info = {
            "cov_nuc": cov_nuc,
            "c_nuc": c_nuc,
            "p_nuc_dyad": p_nuc_dyad,
            "log_z_tf": log_z_tf,
            "O_nuc_occ": O_nuc_occ,
        }
        return p, cov_nuc, info


class DiffFootprintCooccupancyLayer(nn.Module):
    """End-to-end differentiable C=10 3D footprint co-occupancy layer in PyTorch.

    Input:
      a_raw : [B, 2*K, L] raw per-TF, per-strand binding log-affinities (first K = '+', next K = '-')
      x_oh  : optional [B, 4, L_ext] one-hot DNA (A, C, G, T) used when `use_nucleosome=True`
    Output:
      y_hat   : [B, out_dim] predicted sequence activity (squeeze to [B] if out_dim == 1)
      p_final : [B, 2*K, L] equilibrium per-site binding occupancies in (0, 1)
    """

    def __init__(
        self,
        K: int,
        *,
        out_dim: int = 1,
        half_window: int = 10,
        equilibrium: str = "boltzmann",
        n_steps: int = 2,
        damping: float = 0.7,
        tau_z: float = 0.5,
        tau_phi: float = 0.15,
        init_footprints: list[dict | None] | None = None,
        train_footprints: bool = True,
        use_nucleosome: bool = False,
        nucleosome_mode: str = "crystal_3d",
        nucleosome_footprint_path: str | Path | None = None,
        init_alpha_nuc: float = 0.02,
        nuc_half_window: int = 73,
        nuc_core_half_window: int = 36,
        decouple_active_eviction: bool = False,
        use_5mc_input: bool = False,
        learn_linker_edge: bool = False,
        seed: int = 0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if equilibrium not in ("mean_field", "boltzmann"):
            raise ValueError(f"Unknown equilibrium mode: {equilibrium}")
        self.K = int(K)
        self.out_dim = int(out_dim)
        self.half_window = int(half_window)
        self.k_len = 2 * self.half_window + 1
        self.equilibrium = equilibrium
        self.n_steps = int(n_steps)
        self.damping = float(damping)
        self.tau_z = float(tau_z)
        self.tau_phi = float(tau_phi)
        self.train_footprints = bool(train_footprints)
        self.use_nucleosome = bool(use_nucleosome)

        rng = np.random.default_rng(seed)
        groove_logits = rng.normal(0.0, 0.3, size=(self.K, N_GROOVE_CH, self.k_len))
        body_d_min = rng.uniform(-4.0, -1.5, size=self.K)
        body_d_max = rng.uniform(1.5, 4.0, size=self.K)
        angs = rng.uniform(0.0, 2.0 * math.pi, size=self.K)
        phi_cos = np.cos(angs)
        phi_sin = np.sin(angs)
        logit_h = np.zeros(self.K, dtype=float)
        has_prior = np.zeros(self.K, dtype=bool)

        if init_footprints is not None:
            if len(init_footprints) != self.K:
                raise ValueError(f"Expected {self.K} footprints, got {len(init_footprints)}")
            for k, fp in enumerate(init_footprints):
                if fp is None:
                    continue
                p = params_from_pfmc2_footprint(fp, half_window=self.half_window)
                groove_logits[k] = p["groove_logits"]
                body_d_min[k] = p["body_d_min"]
                body_d_max[k] = p["body_d_max"]
                phi_cos[k] = p["phi_cos"]
                phi_sin[k] = p["phi_sin"]
                logit_h[k] = p["logit_h"]
                has_prior[k] = True

        self.groove_logits = nn.Parameter(torch.tensor(groove_logits, dtype=dtype), requires_grad=train_footprints)
        self.body_d_min = nn.Parameter(torch.tensor(body_d_min, dtype=dtype), requires_grad=train_footprints)
        self.body_d_max = nn.Parameter(torch.tensor(body_d_max, dtype=dtype), requires_grad=train_footprints)
        self.phi_cos = nn.Parameter(torch.tensor(phi_cos, dtype=dtype), requires_grad=train_footprints)
        self.phi_sin = nn.Parameter(torch.tensor(phi_sin, dtype=dtype), requires_grad=train_footprints)
        self.logit_h = nn.Parameter(torch.tensor(logit_h, dtype=dtype), requires_grad=train_footprints)

        # Store frozen PFMC2 prior copies for prior-anchored regularization (only active where has_prior=True).
        self.register_buffer("has_prior", torch.tensor(has_prior, dtype=torch.bool))
        self.register_buffer("prior_groove_logits", self.groove_logits.detach().clone())
        self.register_buffer("prior_body_d_min", self.body_d_min.detach().clone())
        self.register_buffer("prior_body_d_max", self.body_d_max.detach().clone())
        self.register_buffer("prior_phi_cos", self.phi_cos.detach().clone())
        self.register_buffer("prior_phi_sin", self.phi_sin.detach().clone())
        self.register_buffer("prior_logit_h", self.logit_h.detach().clone())

        # Fixed geometric buffers (computed in float64 then cast to target dtype).
        deltas = np.arange(-self.half_window, self.half_window + 1, dtype=np.float64)
        alpha_rad = np.deg2rad(SECTOR_ANGLES_DEG[:, None] + B_TWIST * deltas[None, :])
        self.register_buffer("deltas", torch.tensor(deltas, dtype=dtype))
        self.register_buffer("cos_a", torch.tensor(np.cos(alpha_rad), dtype=dtype))
        self.register_buffer("sin_a", torch.tensor(np.sin(alpha_rad), dtype=dtype))
        self.register_buffer("rc_perm", torch.tensor(RC_PERM_10, dtype=torch.long))

        # RC-symmetric interaction parameters: [Major, Minor, BB, Body] clash weights.
        if equilibrium == "boltzmann":
            init_clash = torch.tensor([0.5, 0.5, -1.0, 0.2], dtype=dtype)
        else:
            init_clash = torch.tensor([0.5, 0.5, 0.0, -0.5], dtype=dtype)
        self.raw_clash = nn.Parameter(init_clash)
        self.raw_kappa = nn.Parameter(torch.tensor(1.2, dtype=dtype))
        self.w_opp_groove = nn.Parameter(torch.tensor(0.0, dtype=dtype))
        self.w_adj_body = nn.Parameter(torch.tensor(0.0, dtype=dtype))
        self.w_syn_opp = nn.Parameter(torch.zeros(self.out_dim, dtype=dtype))

        self.aff_scale = nn.Parameter(torch.ones(self.K, dtype=dtype))
        self.aff_bias = nn.Parameter(torch.zeros(self.K, dtype=dtype))
        self.readout_w = nn.Parameter(torch.ones(self.K, self.out_dim, dtype=dtype))
        self.readout_b = nn.Parameter(torch.zeros(self.out_dim, dtype=dtype))

        if self.use_nucleosome:
            self.nucleosome: Nucleosome3DCompetitionField | None = Nucleosome3DCompetitionField(
                self.K,
                mode=nucleosome_mode,
                footprint_path=nucleosome_footprint_path,
                nuc_half_window=nuc_half_window,
                core_half_window=nuc_core_half_window,
                init_alpha_nuc=init_alpha_nuc,
                decouple_active_eviction=decouple_active_eviction,
                use_5mc_input=use_5mc_input,
                learn_linker_edge=learn_linker_edge,
                dtype=dtype,
            )
            self.w_nuc_basal = nn.Parameter(torch.zeros(self.out_dim, dtype=dtype))
        else:
            self.nucleosome = None
            self.register_parameter("w_nuc_basal", None)
        self._cached_F_kern: torch.Tensor | None = None

    def _load_from_state_dict(self, *args, **kwargs):
        self._cached_F_kern = None
        return super()._load_from_state_dict(*args, **kwargs)

    def set_footprints_trainable(self, flag: bool) -> None:
        self.train_footprints = bool(flag)
        self._cached_F_kern = None
        for p in (self.groove_logits, self.body_d_min, self.body_d_max,
                  self.phi_cos, self.phi_sin, self.logit_h):
            p.requires_grad_(self.train_footprints)

    def prior_anchor_loss(self, groove_weight: float = 1.0, geom_weight: float = 1.0) -> torch.Tensor:
        """Prior-centered L2 loss ||theta - theta_PFMC2||^2 over TFs that have structural priors."""
        if not bool(self.has_prior.any()):
            return self.raw_clash.new_tensor(0.0)
        m = self.has_prior
        g_loss = (self.groove_logits[m] - self.prior_groove_logits[m]).pow(2).mean()
        geom = (
            (self.body_d_min[m] - self.prior_body_d_min[m]).pow(2).mean()
            + (self.body_d_max[m] - self.prior_body_d_max[m]).pow(2).mean()
            + (self.phi_cos[m] - self.prior_phi_cos[m]).pow(2).mean()
            + (self.phi_sin[m] - self.prior_phi_sin[m]).pow(2).mean()
            + (self.logit_h[m] - self.prior_logit_h[m]).pow(2).mean()
        )
        return groove_weight * g_loss + geom_weight * geom

    def render_kernels(self) -> torch.Tensor:
        """Render exact RC-equivariant C=10 kernels F_full of shape [2*K, 10, L_K]."""
        is_compiling = hasattr(torch, "compiler") and torch.compiler.is_compiling()
        if (
            not self.train_footprints
            and not is_compiling
            and self._cached_F_kern is not None
            and self._cached_F_kern.device == self.groove_logits.device
            and self._cached_F_kern.dtype == self.groove_logits.dtype
        ):
            return self._cached_F_kern

        F_grv = torch.sigmoid(self.groove_logits)  # [K, 4, L_K]

        s_lo = torch.sigmoid((self.deltas[None, :] - self.body_d_min[:, None]) / self.tau_z)
        s_hi = torch.sigmoid((self.body_d_max[:, None] - self.deltas[None, :]) / self.tau_z)
        g_ax = s_lo * s_hi  # [K, L_K]

        norm = torch.sqrt(self.phi_cos.pow(2) + self.phi_sin.pow(2) + 1e-12)
        c_hat = self.phi_cos / norm
        s_hat = self.phi_sin / norm

        h_rad = (math.pi / 180.0) * (10.0 + 165.0 * torch.sigmoid(self.logit_h))
        cos_h = torch.cos(h_rad)

        dot_ang = c_hat[:, None, None] * self.cos_a[None, :, :] + s_hat[:, None, None] * self.sin_a[None, :, :]
        g_ang = torch.sigmoid((dot_ang - cos_h[:, None, None]) / self.tau_phi)  # [K, 6, L_K]

        F_body = g_ax[:, None, :] * g_ang  # [K, 6, L_K]
        F_pos = torch.cat([F_grv, F_body], dim=1)  # [K, 10, L_K]
        F_neg = F_pos.index_select(1, self.rc_perm).flip(2)
        F_full = torch.cat([F_pos, F_neg], dim=0).contiguous()  # [2K, 10, L_K]
        if not self.train_footprints and not is_compiling:
            self._cached_F_kern = F_full.detach()
        return F_full

    def _channel_clash_vec(self) -> torch.Tensor:
        lam4 = F.softplus(self.raw_clash)
        return torch.stack([
            lam4[0], lam4[1], lam4[2], lam4[2],
            lam4[3], lam4[3], lam4[3], lam4[3], lam4[3], lam4[3],
        ])

    def _build_interaction_matrix(self) -> torch.Tensor:
        lam_c = self._channel_clash_vec()
        M = -torch.diag(lam_c)
        M = M.clone()
        M[0, 1] = M[0, 1] + self.w_opp_groove
        M[1, 0] = M[1, 0] + self.w_opp_groove
        for m in range(N_SECTOR_CH):
            c1 = N_GROOVE_CH + m
            c2 = N_GROOVE_CH + ((m + 1) % N_SECTOR_CH)
            M[c1, c2] = M[c1, c2] + self.w_adj_body
            M[c2, c1] = M[c2, c1] + self.w_adj_body
        return M

    def _build_coop_matrix(self) -> torch.Tensor:
        M_coop = self.raw_clash.new_zeros((N_CHANNELS, N_CHANNELS))
        M_coop[0, 1] = self.w_opp_groove
        M_coop[1, 0] = self.w_opp_groove
        for m in range(N_SECTOR_CH):
            c1 = N_GROOVE_CH + m
            c2 = N_GROOVE_CH + ((m + 1) % N_SECTOR_CH)
            M_coop[c1, c2] = M_coop[c1, c2] + self.w_adj_body
            M_coop[c2, c1] = M_coop[c2, c1] + self.w_adj_body
        return M_coop

    def _splat(self, p: torch.Tensor, F_kern: torch.Tensor) -> torch.Tensor:
        # O[b, c, l] = sum_{u, j} p[b, u, l - delta_j] F[u, c, j]
        # Equivalent to F.conv_transpose1d(p, F_kern, padding=half_window)!
        return F.conv_transpose1d(p, F_kern, padding=self.half_window)

    def _correlate(self, O: torch.Tensor, F_kern: torch.Tensor) -> torch.Tensor:
        # E[b, u, l] = sum_{c, j} O[b, c, l + delta_j] F[u, c, j]
        # Exact match to F.conv1d(O, F_kern, padding=half_window)!
        return F.conv1d(O, F_kern, padding=self.half_window)

    def _compute_naked_odds(
        self, a_raw: torch.Tensor, F_kern: torch.Tensor, *, need_p: bool = True
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Compute pre-nucleosome TF equilibrium occupancy p_naked and effective odds q."""
        scale2 = torch.cat([self.aff_scale, self.aff_scale])[None, :, None]
        bias2 = torch.cat([self.aff_bias, self.aff_bias])[None, :, None]
        a = scale2 * a_raw + bias2
        lam_c = self._channel_clash_vec()

        if self.equilibrium == "mean_field":
            M = self._build_interaction_matrix()
            MF = torch.einsum("cd,udj->ucj", M, F_kern)
            S_self = torch.einsum("ucj,ucj->u", F_kern, MF)
            p = torch.sigmoid(a)
            eta = self.damping
            for _ in range(self.n_steps):
                O = self._splat(p, F_kern)
                MO = torch.einsum("cd,bdl->bcl", M, O)
                E_net = self._correlate(MO, F_kern) - p * S_self[None, :, None]
                q_mf = torch.sigmoid(a + E_net)
                p = (1.0 - eta) * p + eta * q_mf
            q = p / (1.0 - p).clamp_min(1e-6)
            return p, q, lam_c

        # Affinity-invariant Boltzmann steric partition normalization in the shared C=10 field.
        sqrt_lam = torch.sqrt(lam_c + 1e-12)
        F_w = F_kern * sqrt_lam[None, :, None]  # [2K, 10, L_K]
        self_norm = F_w.pow(2).sum(dim=(1, 2), keepdim=True).clamp_min(1e-6)  # [2K, 1, 1]
        F_clash = F_w / torch.sqrt(self_norm)
        S_clash_self = F_clash.pow(2).sum(dim=(1, 2))  # [2K], == 1.0

        a_clamped = a.clamp(-15.0, 15.0)
        w = torch.exp(a_clamped)  # [B, 2K, L]

        O_w = self._splat(w, F_clash)
        c_net = F.relu(self._correlate(O_w, F_clash) - w * S_clash_self[None, :, None])
        kappa = F.softplus(self.raw_kappa)
        denom = 1.0 + kappa * c_net
        q = w / denom

        if self.n_steps >= 2:
            p = w / (denom + w)
            M_coop = self._build_coop_matrix()
            MF_coop = torch.einsum("cd,udj->ucj", M_coop, F_kern)
            S_coop_self = torch.einsum("ucj,ucj->u", F_kern, MF_coop)
            O_p = self._splat(p, F_kern)
            MO_p = torch.einsum("cd,bdl->bcl", M_coop, O_p)
            E_coop = (self._correlate(MO_p, F_kern) - p * S_coop_self[None, :, None]).clamp(-8.0, 8.0)
            w_eff = torch.exp((a_clamped + E_coop).clamp(-15.0, 15.0))
            O_w2 = self._splat(w_eff, F_clash)
            c_net2 = F.relu(self._correlate(O_w2, F_clash) - w_eff * S_clash_self[None, :, None])
            denom2 = 1.0 + kappa * c_net2
            q = w_eff / denom2
            p = w_eff / (denom2 + w_eff) if need_p else None
            return p, q, lam_c

        p = w / (denom + w) if need_p else None
        return p, q, lam_c

    @torch.no_grad()
    def calibrate_nucleosome_from_affinities(
        self,
        a_raw: torch.Tensor,
        x_oh: torch.Tensor | None = None,
        *,
        left_pad: int = 0,
        right_pad: int = 0,
        nuc_seq_feats: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        x_5mc: torch.Tensor | None = None,
        f_5mc: torch.Tensor | None = None,
    ) -> float:
        """Set nucleosome chemical potential mu_nuc to median(log_z_tf) so p_nuc_dyad starts ~0.5."""
        if self.nucleosome is None:
            return 0.0
        F_kern = self.render_kernels()
        _, q, lam_c = self._compute_naked_odds(a_raw, F_kern, need_p=False)
        log_z_tf, _ = self.nucleosome.compute_log_z_tf(
            q,
            F_kern=F_kern,
            lam_c=lam_c,
            tf_half_window=self.half_window,
            left_pad=left_pad,
            right_pad=right_pad,
            q_is_nonneg=True,
        )
        if x_oh is not None or nuc_seq_feats is not None:
            a_nuc = self.nucleosome.sequence_affinity(x_oh, seq_feats=nuc_seq_feats, x_5mc=x_5mc, f_5mc=f_5mc)
            target = float(torch.median(log_z_tf - a_nuc).clamp(-20.0, 20.0).item())
        else:
            target = float(torch.median(log_z_tf).clamp(-20.0, 20.0).item())
        self.nucleosome.mu_nuc.fill_(target)
        return target

    def forward(
        self,
        a_raw: torch.Tensor,
        x_oh: torch.Tensor | None = None,
        *,
        left_pad: int = 0,
        right_pad: int = 0,
        nuc_seq_feats: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        x_5mc: torch.Tensor | None = None,
        f_5mc: torch.Tensor | None = None,
        log_w_nuc_override: torch.Tensor | None = None,
        dyad_norm: float | None = None,
        return_nuc_info: bool = False,
        skip_scalar_readout: bool = False,
    ):
        K = self.K
        F_kern = self.render_kernels()  # [2K, 10, L_K]
        p, q, lam_c = self._compute_naked_odds(a_raw, F_kern, need_p=(self.nucleosome is None))

        nuc_info: dict[str, torch.Tensor] | None = None
        cov_nuc: torch.Tensor | None = None
        if self.nucleosome is not None:
            B, _, L = a_raw.shape
            L_ext = left_pad + L + right_pad
            if log_w_nuc_override is not None:
                log_w_nuc = log_w_nuc_override
            else:
                log_w_nuc = self.nucleosome.log_boltzmann_weight(
                    x_oh,
                    seq_feats=nuc_seq_feats,
                    x_5mc=x_5mc,
                    f_5mc=f_5mc,
                    batch_size=B,
                    seq_len_ext=L_ext,
                )
            p, cov_nuc, nuc_info = self.nucleosome.apply_competition(
                log_w_nuc,
                q,
                F_kern=F_kern,
                lam_c=lam_c,
                tf_half_window=self.half_window,
                left_pad=left_pad,
                right_pad=right_pad,
                q_is_nonneg=True,
                dyad_norm=dyad_norm,
            )

        # Shared C=10 equilibrium TF occupancy field.
        O_fin = self._splat(p, F_kern)
        if skip_scalar_readout:
            out_info = {} if nuc_info is None else dict(nuc_info)
            out_info["O_tf_occ"] = O_fin
            return None, p, out_info

        # Readout: equilibrium per-TF total occupancy + self-excluded opposite-groove synergy.
        F01_self = (F_kern[:, 0, :] * F_kern[:, 1, :]).sum(dim=1)  # [2K]
        syn_feat = (O_fin[:, 0, :] * O_fin[:, 1, :]).sum(dim=1) - torch.einsum("bul,u->b", p * p, F01_self)  # [B]

        p_sum_tf = p[:, :K, :].sum(dim=2) + p[:, K:, :].sum(dim=2)  # [B, K]
        y_hat = p_sum_tf @ self.readout_w + self.readout_b[None, :] + syn_feat[:, None] * self.w_syn_opp[None, :]
        if self.nucleosome is not None and cov_nuc is not None and self.w_nuc_basal is not None:
            basal_gate = torch.tanh(self.nucleosome.alpha_nuc())
            y_hat = y_hat + (basal_gate * cov_nuc.mean(dim=1, keepdim=True)) * self.w_nuc_basal[None, :]

        if self.out_dim == 1:
            y_hat = y_hat.squeeze(1)
        if return_nuc_info:
            out_info = {} if nuc_info is None else dict(nuc_info)
            out_info["O_tf_occ"] = O_fin
            return y_hat, p, out_info
        return y_hat, p


def copy_numpy_to_torch_layer(np_model, torch_layer: DiffFootprintCooccupancyLayer) -> None:
    """Copy all parameters from DifferentiableFootprintCooccupancyModel into a PyTorch layer."""
    dt = torch_layer.groove_logits.dtype
    with torch.no_grad():
        torch_layer.groove_logits.copy_(torch.tensor(np_model.groove_logits, dtype=dt))
        torch_layer.body_d_min.copy_(torch.tensor(np_model.body_d_min, dtype=dt))
        torch_layer.body_d_max.copy_(torch.tensor(np_model.body_d_max, dtype=dt))
        torch_layer.phi_cos.copy_(torch.tensor(np_model.phi_cos, dtype=dt))
        torch_layer.phi_sin.copy_(torch.tensor(np_model.phi_sin, dtype=dt))
        torch_layer.logit_h.copy_(torch.tensor(np_model.logit_h, dtype=dt))
        torch_layer.raw_clash.copy_(torch.tensor(np_model.raw_clash, dtype=dt))
        torch_layer.w_opp_groove.copy_(torch.tensor(float(np_model.w_opp_groove), dtype=dt))
        torch_layer.w_adj_body.copy_(torch.tensor(float(np_model.w_adj_body), dtype=dt))
        torch_layer.w_syn_opp.copy_(torch.tensor([float(np_model.w_syn_opp)], dtype=dt))
        torch_layer.aff_scale.copy_(torch.tensor(np_model.aff_scale, dtype=dt))
        torch_layer.aff_bias.copy_(torch.tensor(np_model.aff_bias, dtype=dt))
        torch_layer.readout_w.copy_(torch.tensor(np_model.readout_w[:, None], dtype=dt))
        torch_layer.readout_b.copy_(torch.tensor([float(np_model.readout_b)], dtype=dt))
