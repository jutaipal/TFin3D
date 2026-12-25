"""PyTorch nn.Module implementation of the PFMC2 v0.3 differentiable Boltzmann 3D footprint layer.

Drop-in GPU/CPU PyTorch module (`BoltzmannFootprintCooccupancyNet`) for genomic sequence-to-expression
CNNs (and GAME predictor adapters), numerically equivalent to the NumPy reference implementation
`BoltzmannFootprintCooccupancyModel` in `diff_footprint.py` (max diff < 1e-12 in float64).

Architecture:
  Input: per-TF, per-strand binding log-affinities `a_raw` of shape `[B, 2*K, L]`
         (channels `0..K-1` forward strand '+', `K..2K-1` reverse strand '-').
  1. Renders each TF's compact 3D structural parameters (`groove_logits`, `body_d_min`, `body_d_max`,
     `phi_cos`, `phi_sin`, `logit_h`) into an exact RC-equivariant C=10 local base-pair-frame kernel
     `F` of shape `[2*K, 10, 2*half_window+1]` (4 inner groove/BB + 6 outer 60-deg helical sectors).
  2. Applies 1-step divisive Boltzmann partition competition with exact self-exclusion via
     `F.conv_transpose1d` (splat) + `F.conv1d` (correlate), contrast-sharpened opposite-groove
     coupling (`w_opp_boost`), and saturating transcriptional synergy readout (`w_syn_opp`).
  3. Exposes `prior_anchor_loss()` for warmup + prior-anchored fine-tuning alpha * ||theta - theta_PFMC2||^2.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from diff_footprint import (
    N_GROOVE_CH,
    N_SECTOR_CH,
    RC_PERM_10,
    SECTOR_ANGLES_DEG,
    params_from_pfmc2_footprint,
)
from dna_motif_vector import B_TWIST
from footprint import read_pfmc2_footprint


class BoltzmannFootprintCooccupancyNet(nn.Module):
    """End-to-end differentiable PyTorch Boltzmann 3D footprint co-occupancy module."""

    def __init__(
        self,
        K,
        *,
        half_window=10,
        tau_z=0.5,
        tau_phi=0.15,
        init_footprints=None,
        seed=0,
        dtype=torch.float32,
    ):
        super().__init__()
        self.K = int(K)
        self.half_window = int(half_window)
        self.k_len = 2 * self.half_window + 1
        self.tau_z = float(tau_z)
        self.tau_phi = float(tau_phi)

        rng = np.random.default_rng(seed)
        if init_footprints is not None:
            assert len(init_footprints) == K
            p_list = [params_from_pfmc2_footprint(fp, half_window=self.half_window) for fp in init_footprints]
            groove_logits = np.stack([x["groove_logits"] for x in p_list], axis=0)
            body_d_min = np.array([x["body_d_min"] for x in p_list], dtype=np.float64)
            body_d_max = np.array([x["body_d_max"] for x in p_list], dtype=np.float64)
            phi_cos = np.array([x["phi_cos"] for x in p_list], dtype=np.float64)
            phi_sin = np.array([x["phi_sin"] for x in p_list], dtype=np.float64)
            logit_h = np.array([x["logit_h"] for x in p_list], dtype=np.float64)
        else:
            groove_logits = rng.normal(0.0, 0.3, size=(K, N_GROOVE_CH, self.k_len))
            body_d_min = rng.uniform(-4.0, -1.5, size=K)
            body_d_max = rng.uniform(1.5, 4.0, size=K)
            angs = rng.uniform(0.0, 2.0 * math.pi, size=K)
            phi_cos = np.cos(angs)
            phi_sin = np.sin(angs)
            logit_h = np.zeros(K, dtype=np.float64)

        self.groove_logits = nn.Parameter(torch.tensor(groove_logits, dtype=dtype))
        self.body_d_min = nn.Parameter(torch.tensor(body_d_min, dtype=dtype))
        self.body_d_max = nn.Parameter(torch.tensor(body_d_max, dtype=dtype))
        self.phi_cos = nn.Parameter(torch.tensor(phi_cos, dtype=dtype))
        self.phi_sin = nn.Parameter(torch.tensor(phi_sin, dtype=dtype))
        self.logit_h = nn.Parameter(torch.tensor(logit_h, dtype=dtype))

        # Non-trainable snapshots of PFMC2 structural priors for prior-anchored regularization
        self.register_buffer("prior_groove_logits", self.groove_logits.detach().clone())
        self.register_buffer("prior_body_d_min", self.body_d_min.detach().clone())
        self.register_buffer("prior_body_d_max", self.body_d_max.detach().clone())
        self.register_buffer("prior_phi_cos", self.phi_cos.detach().clone())
        self.register_buffer("prior_phi_sin", self.phi_sin.detach().clone())
        self.register_buffer("prior_logit_h", self.logit_h.detach().clone())

        # Fixed geometry buffers
        deltas = torch.arange(-self.half_window, self.half_window + 1, dtype=dtype)
        twist_rad = torch.deg2rad(deltas * float(B_TWIST))
        sec_rad = torch.deg2rad(torch.tensor(SECTOR_ANGLES_DEG, dtype=dtype))
        self.register_buffer("deltas", deltas)
        self.register_buffer("twist_cos", torch.cos(twist_rad))
        self.register_buffer("twist_sin", torch.sin(twist_rad))
        self.register_buffer("sec_cos", torch.cos(sec_rad))
        self.register_buffer("sec_sin", torch.sin(sec_rad))
        self.register_buffer("rc_perm", torch.tensor(RC_PERM_10, dtype=torch.long))

        # Interaction & readout parameters (RC-symmetric)
        self.raw_clash = nn.Parameter(torch.tensor([0.8, 0.8, 0.0, 0.8], dtype=dtype))
        self.w_opp_boost = nn.Parameter(torch.tensor(0.0, dtype=dtype))
        self.w_syn_opp = nn.Parameter(torch.tensor(0.0, dtype=dtype))
        self.raw_syn_gain = nn.Parameter(torch.tensor(0.5, dtype=dtype))
        self.aff_scale = nn.Parameter(torch.ones(K, dtype=dtype))
        self.aff_bias = nn.Parameter(torch.zeros(K, dtype=dtype))
        self.readout_w = nn.Parameter(torch.ones(K, dtype=dtype))
        self.readout_b = nn.Parameter(torch.tensor(0.0, dtype=dtype))

    @classmethod
    def from_pfmc2_files(cls, paths, **kwargs):
        fps = [read_pfmc2_footprint(p) for p in paths]
        return cls(len(fps), init_footprints=fps, **kwargs)

    def load_from_numpy_model(self, np_model):
        """Copy all weights from a NumPy `BoltzmannFootprintCooccupancyModel` for exact parity testing."""
        dtype = self.groove_logits.dtype
        device = self.groove_logits.device
        with torch.no_grad():
            for name in (
                "groove_logits", "body_d_min", "body_d_max", "phi_cos", "phi_sin", "logit_h",
                "raw_clash", "w_opp_boost", "w_syn_opp", "raw_syn_gain",
                "aff_scale", "aff_bias", "readout_w", "readout_b",
            ):
                getattr(self, name).copy_(torch.tensor(getattr(np_model, name), dtype=dtype, device=device))

    def set_footprint_grad(self, mode="all"):
        """Control which structural footprint parameters receive gradients: False | 'body_only' | 'all'."""
        body_params = (self.body_d_min, self.body_d_max, self.phi_cos, self.phi_sin, self.logit_h)
        if mode is False or mode == "none":
            self.groove_logits.requires_grad_(False)
            for p in body_params:
                p.requires_grad_(False)
        elif mode == "body_only":
            self.groove_logits.requires_grad_(False)
            for p in body_params:
                p.requires_grad_(True)
        elif mode == "all" or mode is True:
            self.groove_logits.requires_grad_(True)
            for p in body_params:
                p.requires_grad_(True)
        else:
            raise ValueError(f"Unknown footprint grad mode: {mode}")

    def prior_anchor_loss(self, mode="all"):
        """Return 0.5 * ||theta - theta_PFMC2||^2 over active structural footprint parameters."""
        loss = (
            ((self.body_d_min - self.prior_body_d_min) ** 2).sum()
            + ((self.body_d_max - self.prior_body_d_max) ** 2).sum()
            + ((self.phi_cos - self.prior_phi_cos) ** 2).sum()
            + ((self.phi_sin - self.prior_phi_sin) ** 2).sum()
            + ((self.logit_h - self.prior_logit_h) ** 2).sum()
        )
        if mode == "all":
            loss = loss + ((self.groove_logits - self.prior_groove_logits) ** 2).sum()
        return 0.5 * loss

    def render_kernels(self):
        """Render `[2*K, 10, L_K]` RC-equivariant local base-pair-frame 3D footprint kernels."""
        # Inner groove/BB 4 channels
        F_grv = torch.sigmoid(self.groove_logits)  # [K, 4, L_K]

        # Smooth axial box
        s_lo = torch.sigmoid((self.deltas[None, :] - self.body_d_min[:, None]) / self.tau_z)
        s_hi = torch.sigmoid((self.body_d_max[:, None] - self.deltas[None, :]) / self.tau_z)
        axial = s_lo * s_hi  # [K, L_K]

        # Unit-normalized motif-center azimuth rotated along helical twist into local bp frame
        r_norm = torch.sqrt(self.phi_cos * self.phi_cos + self.phi_sin * self.phi_sin + 1e-12)
        u_c = self.phi_cos / r_norm
        u_s = self.phi_sin / r_norm
        loc_c = u_c[:, None] * self.twist_cos[None, :] + u_s[:, None] * self.twist_sin[None, :]  # [K, L_K]
        loc_s = u_s[:, None] * self.twist_cos[None, :] - u_c[:, None] * self.twist_sin[None, :]  # [K, L_K]

        # Angular cosine similarity against the 6 60-deg sectors
        cos_diff = (
            self.sec_cos[None, :, None] * loc_c[:, None, :]
            + self.sec_sin[None, :, None] * loc_s[:, None, :]
        )  # [K, 6, L_K]

        h_rad = (math.pi / 180.0) * (10.0 + 165.0 * torch.sigmoid(self.logit_h))  # [K]
        cos_h = torch.cos(h_rad)
        angular = torch.sigmoid((cos_diff - cos_h[:, None, None]) / self.tau_phi)  # [K, 6, L_K]
        F_body = axial[:, None, :] * angular  # [K, 6, L_K]

        F_plus = torch.cat([F_grv, F_body], dim=1)  # [K, 10, L_K]
        F_minus = torch.flip(F_plus[:, self.rc_perm, :], dims=[2])  # exact RC kernel
        return torch.cat([F_plus, F_minus], dim=0)  # [2K, 10, L_K]

    def _expand_lam(self):
        lam4 = F.softplus(self.raw_clash)
        return torch.stack([
            lam4[0], lam4[1], lam4[2], lam4[2],
            lam4[3], lam4[3], lam4[3], lam4[3], lam4[3], lam4[3],
        ])

    def forward(self, a_raw):
        """Forward pass: a_raw [B, 2*K, L] -> (y_hat [B], p [B, 2*K, L])."""
        K = self.K
        hw = self.half_window
        scale2 = torch.cat([self.aff_scale, self.aff_scale])[None, :, None]
        bias2 = torch.cat([self.aff_bias, self.aff_bias])[None, :, None]
        a = scale2 * a_raw + bias2
        z = torch.exp(torch.clamp(a, -25.0, 10.0))  # [B, 2K, L]
        p0 = z / (1.0 + z)

        Fp = self.render_kernels()  # [2K, 10, L_K]
        n_grv = torch.sqrt((Fp[:, :N_GROOVE_CH, :] ** 2).sum(dim=(1, 2)) + 1e-8)
        n_body = torch.sqrt((Fp[:, N_GROOVE_CH:, :] ** 2).sum(dim=(1, 2)) + 1e-8)
        F_tilde = torch.cat([
            Fp[:, :N_GROOVE_CH, :] / n_grv[:, None, None],
            Fp[:, N_GROOVE_CH:, :] / n_body[:, None, None],
        ], dim=1)

        # Contrast-sharpened opposite-groove partner field E_opp (Major 0 <-> Minor 1) with exact self-exclusion
        F01_sq = Fp[:, :2, :] ** 2
        n_opp = torch.sqrt((F01_sq ** 2).sum(dim=(1, 2)) + 1e-2)
        Ft_opp = F01_sq / n_opp[:, None, None]  # [2K, 2, L_K]

        # Note: conv_transpose1d(x, W, padding=hw) computes O[b,c,g] = sum_{u,j} x[b,u,g-(j-hw)] * W[u,c,j],
        # which is IDENTICAL to _splat_forward(x, W)! And conv1d(O, W, padding=hw) is IDENTICAL to _correlate_forward(O, W)!
        O_p0 = F.conv_transpose1d(p0, Ft_opp, padding=hw)  # [B, 2, L]
        O_p0_swap = O_p0[:, [1, 0], :]
        S_opp_self = 2.0 * (Ft_opp[:, 0, :] * Ft_opp[:, 1, :]).sum(dim=1)  # [2K]
        E_opp = torch.clamp(F.conv1d(O_p0_swap, Ft_opp, padding=hw) - p0 * S_opp_self[None, :, None], min=0.0)
        boost = torch.exp(torch.clamp(self.w_opp_boost * torch.tanh(E_opp), -8.0, 8.0))
        z_eff = z * boost

        # 1-step Boltzmann divisive partition competition with exact self-exclusion
        # Clamp Z_comp >= 0 to prevent float32 cancellation when z ~ exp(10) at strong consensus DNA hits
        lam_c = self._expand_lam()
        lam_Ft = lam_c[None, :, None] * F_tilde
        S_self = (F_tilde * lam_Ft).sum(dim=(1, 2))  # [2K]
        Oz = F.conv_transpose1d(z, F_tilde, padding=hw)  # [B, 10, L]
        Z_comp = torch.clamp(F.conv1d(lam_c[None, :, None] * Oz, F_tilde, padding=hw) - z * S_self[None, :, None], min=0.0)
        p = z_eff / (1.0 + z_eff + Z_comp)

        # Width-invariant saturating opposite-groove transcriptional synergy readout
        O_p01 = F.conv_transpose1d(p, Ft_opp, padding=hw)  # [B, 2, L]
        F01_self = (Ft_opp[:, 0, :] * Ft_opp[:, 1, :]).sum(dim=1)  # [2K]
        syn_raw = torch.clamp(
            (O_p01[:, 0, :] * O_p01[:, 1, :]).sum(dim=1) - ((p * p) * F01_self[None, :, None]).sum(dim=(1, 2)),
            min=0.0,
        )
        gamma = F.softplus(self.raw_syn_gain)
        syn_sat = torch.tanh(gamma * syn_raw)

        p_sum_tf = p[:, :K, :].sum(dim=2) + p[:, K:, :].sum(dim=2)  # [B, K]
        y_hat = p_sum_tf @ self.readout_w + self.readout_b + self.w_syn_opp * syn_sat
        return y_hat, p
