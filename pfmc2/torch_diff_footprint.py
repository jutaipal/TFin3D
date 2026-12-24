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

import math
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


class DiffFootprintCooccupancyLayer(nn.Module):
    """End-to-end differentiable C=10 3D footprint co-occupancy layer in PyTorch.

    Input:
      a_raw : [B, 2*K, L] raw per-TF, per-strand binding log-affinities (first K = '+', next K = '-')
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

    def set_footprints_trainable(self, flag: bool) -> None:
        self.train_footprints = bool(flag)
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
        return torch.cat([F_pos, F_neg], dim=0)  # [2K, 10, L_K]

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

    def forward(self, a_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        K = self.K
        scale2 = torch.cat([self.aff_scale, self.aff_scale])[None, :, None]
        bias2 = torch.cat([self.aff_bias, self.aff_bias])[None, :, None]
        a = scale2 * a_raw + bias2

        F_kern = self.render_kernels()  # [2K, 10, L_K]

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
                q = torch.sigmoid(a + E_net)
                p = (1.0 - eta) * p + eta * q
        else:
            # Affinity-invariant Boltzmann steric partition normalization in the shared C=10 field.
            # Normalize per-TF weighted clash energy so self-overlap == 1 and pairwise overlap <= 1
            # (Cauchy-Schwarz bound), keeping competition scale-calibrated across all binding affinities.
            lam_c = self._channel_clash_vec()  # [10], >= 0
            sqrt_lam = torch.sqrt(lam_c + 1e-12)
            F_w = F_kern * sqrt_lam[None, :, None]  # [2K, 10, L_K]
            self_norm = F_w.pow(2).sum(dim=(1, 2), keepdim=True).clamp_min(1e-6)  # [2K, 1, 1]
            # Per-channel normalized clash kernel: <F_clash[u], F_clash[u]> == 1, <u, v> in [0, 1].
            F_clash = F_w / torch.sqrt(self_norm)
            # Separate learnable global competition sharpness kappa (derived from sum(lam_c) scale)
            # so strong clashes saturate smoothly while weak glances remain permissive.
            # S_self for F_clash is identically 1.0 per (TF, strand).
            S_clash_self = F_clash.pow(2).sum(dim=(1, 2))  # [2K], == 1.0

            a_clamped = a.clamp(-15.0, 15.0)
            w = torch.exp(a_clamped)  # [B, 2K, L]

            # Pass 1: exact Boltzmann steric partition competition.
            O_w = self._splat(w, F_clash)
            c_net = F.relu(self._correlate(O_w, F_clash) - w * S_clash_self[None, :, None])
            # Scale c_net by learnable steric sharpness kappa >= 0.
            kappa = F.softplus(self.raw_kappa)
            p = w / (1.0 + w + kappa * c_net)

            # Optional cooperative refinement pass (Major <-> Minor opposite-groove / adjacent-body).
            if self.n_steps >= 2:
                M_coop = self._build_coop_matrix()
                MF_coop = torch.einsum("cd,udj->ucj", M_coop, F_kern)
                S_coop_self = torch.einsum("ucj,ucj->u", F_kern, MF_coop)
                O_p = self._splat(p, F_kern)
                MO_p = torch.einsum("cd,bdl->bcl", M_coop, O_p)
                E_coop = (self._correlate(MO_p, F_kern) - p * S_coop_self[None, :, None]).clamp(-8.0, 8.0)
                w_eff = torch.exp((a_clamped + E_coop).clamp(-15.0, 15.0))
                O_w2 = self._splat(w_eff, F_clash)
                c_net2 = F.relu(self._correlate(O_w2, F_clash) - w_eff * S_clash_self[None, :, None])
                p = w_eff / (1.0 + w_eff + kappa * c_net2)

        # Readout: equilibrium per-TF total occupancy + self-excluded opposite-groove synergy.
        O_fin = self._splat(p, F_kern)
        F01_self = (F_kern[:, 0, :] * F_kern[:, 1, :]).sum(dim=1)  # [2K]
        syn_feat = (O_fin[:, 0, :] * O_fin[:, 1, :]).sum(dim=1) - torch.einsum("bul,u->b", p * p, F01_self)  # [B]

        p_sum_tf = p[:, :K, :].sum(dim=2) + p[:, K:, :].sum(dim=2)  # [B, K]
        y_hat = p_sum_tf @ self.readout_w + self.readout_b[None, :] + syn_feat[:, None] * self.w_syn_opp[None, :]
        if self.out_dim == 1:
            y_hat = y_hat.squeeze(1)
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
