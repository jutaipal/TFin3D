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
from dna_motif_vector import B_RISE, B_TWIST
from footprint import read_pfmc2_footprint

RC_PERM_6 = np.array([3, 2, 1, 0, 5, 4], dtype=int)


def charge_kernels_from_atomic_model(
    tf_atomic_model,
    fp,
    *,
    half_window=10,
    sigma_z=1.5,
    kappa_phi=4.0,
    r_min_A=12.0,
):
    """Build exact 3D-rotated 6-sector non-negative `(Q_pos, Q_neg)` electrostatic kernels `[6, 2*hw+1]`.

    Restricts by default to the outer protein–protein electrostatic shell (`r >= 12.0 Å` from the
    DNA helical axis, with `kappa_phi = 4.0` matched to 60° helical sectors) to exclude the universal
    inner DNA-binding basic patch (Arg/Lys on phosphates) that otherwise confounds steric spacing.
    Separating positive (`Arg/Lys/His`) and negative (`Asp/Glu`) surface charge densities prevents
    net-charge cancellation and lets like-charge repulsion (`Q_pos·Q_pos`, `Q_neg·Q_neg`) enter the
    Boltzmann denominator as strictly non-negative partition competition.
    """
    k_len = 2 * int(half_window) + 1
    deltas = np.arange(-int(half_window), int(half_window) + 1, dtype=np.float64)
    sec_rad = np.deg2rad(np.asarray(SECTOR_ANGLES_DEG, dtype=np.float64))
    w = int(fp["width"])
    c_mid = 0.5 * (w + 1.0)
    twist_bins = np.deg2rad((c_mid + deltas - 1.0) * float(B_TWIST))

    coords = np.asarray(tf_atomic_model["coords_local"], dtype=np.float64)
    q = np.asarray(tf_atomic_model["charge"], dtype=np.float64)
    q_pos = np.zeros((N_SECTOR_CH, k_len), dtype=np.float64)
    q_neg = np.zeros((N_SECTOR_CH, k_len), dtype=np.float64)

    r_cyl = np.sqrt(coords[:, 0] ** 2 + coords[:, 1] ** 2) if len(coords) else np.zeros(0)
    charged = np.abs(q) > 1e-6
    keep = charged & (r_cyl >= float(r_min_A))
    if not np.any(keep) and float(r_min_A) > 0.0:
        keep = charged

    for i in np.nonzero(keep)[0]:
        x, y, z = float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])
        d_bp = (1.0 + z / float(B_RISE)) - c_mid
        # Exact 3D-consistent angle in each axial bin delta's local bp frame
        phi_loc_bins = math.atan2(y, x) - twist_bins
        ang_w = np.exp(float(kappa_phi) * (np.cos(sec_rad[:, None] - phi_loc_bins[None, :]) - 1.0))
        ang_w /= np.maximum(ang_w.sum(axis=0, keepdims=True), 1e-12)
        ax_w = np.exp(-0.5 * ((deltas - d_bp) / float(sigma_z)) ** 2)
        if q[i] > 0.0:
            q_pos += float(q[i]) * ang_w * ax_w[None, :]
        else:
            q_neg += float(-q[i]) * ang_w * ax_w[None, :]

    n_p = float(np.linalg.norm(q_pos))
    n_n = float(np.linalg.norm(q_neg))
    if n_p > 1e-8:
        q_pos = q_pos / n_p
    if n_n > 1e-8:
        q_neg = q_neg / n_n
    return q_pos, q_neg


class BoltzmannFootprintCooccupancyNet(nn.Module):
    """End-to-end differentiable PyTorch Boltzmann 3D footprint co-occupancy module.

    Optional physical extensions (disabled by default for exact `< 1e-12` parity with `diff_footprint.py`):
      - `use_opp_bb_clamping=True`: adds exact RC-equivariant asymmetric opposite-strand phosphate
        clamping (`ReLU(FWD_BB - REV_BB) <-> ReLU(REV_BB - FWD_BB)` from `.pfmc2` v0.3 Row 25,
        mirroring `3WU1` & `31CY` DNA-mediated clamping while staying zero on both-strand clashes).
      - `init_charge_kernels=(Q_pos, Q_neg)`: adds 6-sector non-negative outer-shell `Q_pos`/`Q_neg`
        like-charge Boltzmann partition repulsion (`raw_q_rep`, fused into the `Z_comp` conv pass),
        with optional `use_q_attr=True` for opposite-charge readout (`w_q_attr`).
    """

    def __init__(
        self,
        K,
        *,
        half_window=10,
        tau_z=0.5,
        tau_phi=0.15,
        init_footprints=None,
        use_opp_bb_clamping=False,
        init_charge_kernels=None,
        use_q_attr=False,
        pair_coop_rank=0,
        seed=0,
        dtype=torch.float32,
    ):
        super().__init__()
        self.K = int(K)
        self.half_window = int(half_window)
        self.k_len = 2 * self.half_window + 1
        self.tau_z = float(tau_z)
        self.tau_phi = float(tau_phi)
        self.use_opp_bb_clamping = bool(use_opp_bb_clamping)
        self.use_electrostatics = init_charge_kernels is not None
        self.use_q_attr = bool(use_q_attr) and self.use_electrostatics
        self.pair_coop_rank = int(pair_coop_rank)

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
        self.register_buffer("rc_perm_6", torch.tensor(RC_PERM_6, dtype=torch.long))

        # Interaction & readout parameters (RC-symmetric)
        self.raw_clash = nn.Parameter(torch.tensor([0.8, 0.8, 0.0, 0.8], dtype=dtype))
        self.w_opp_boost = nn.Parameter(torch.tensor(0.0, dtype=dtype))
        self.w_syn_opp = nn.Parameter(torch.tensor(0.0, dtype=dtype))
        self.raw_syn_gain = nn.Parameter(torch.tensor(0.5, dtype=dtype))
        self.aff_scale = nn.Parameter(torch.ones(K, dtype=dtype))
        self.aff_bias = nn.Parameter(torch.zeros(K, dtype=dtype))
        self.readout_w = nn.Parameter(torch.ones(K, dtype=dtype))
        self.readout_b = nn.Parameter(torch.tensor(0.0, dtype=dtype))

        # Optional asymmetric opposite-strand phosphate clamping parameters (FWD_BB_only <-> REV_BB_only)
        if self.use_opp_bb_clamping:
            self.w_bb_boost = nn.Parameter(torch.tensor(0.0, dtype=dtype))
            self.w_syn_bb = nn.Parameter(torch.tensor(0.0, dtype=dtype))
            self.raw_bb_gain = nn.Parameter(torch.tensor(1.0, dtype=dtype))

        # Optional 6-sector non-negative outer-shell surface electrostatic repulsion (Q_pos, Q_neg)
        if self.use_electrostatics:
            q_pos_np, q_neg_np = init_charge_kernels
            q_pos_np = np.asarray(q_pos_np, dtype=np.float64)
            q_neg_np = np.asarray(q_neg_np, dtype=np.float64)
            assert q_pos_np.shape == (K, N_SECTOR_CH, self.k_len)
            assert q_neg_np.shape == (K, N_SECTOR_CH, self.k_len)
            self.register_buffer("q_pos_plus", torch.tensor(np.maximum(0.0, q_pos_np), dtype=dtype))
            self.register_buffer("q_neg_plus", torch.tensor(np.maximum(0.0, q_neg_np), dtype=dtype))
            # Positive like-charge repulsion weights [lam_q_pos, lam_q_neg] in Boltzmann Z_comp
            self.raw_q_rep = nn.Parameter(torch.tensor([-0.5, -0.5], dtype=dtype))
            if self.use_q_attr:
                self.w_q_attr = nn.Parameter(torch.tensor(0.0, dtype=dtype))

        # Optional O(R*L) RC-invariant symmetric rank-R TF-pair cooperativity for opposite-groove & opp-BB
        if self.pair_coop_rank > 0:
            R = self.pair_coop_rank
            s_init = np.array([0.05 if (m % 2 == 0) else -0.05 for m in range(R)], dtype=np.float64)
            self.pair_u_opp = nn.Parameter(torch.tensor(rng.normal(0.0, 0.5, size=(K, R)), dtype=dtype))
            self.pair_s_opp = nn.Parameter(torch.tensor(s_init, dtype=dtype))
            if self.use_opp_bb_clamping:
                self.pair_u_bb = nn.Parameter(torch.tensor(rng.normal(0.0, 0.5, size=(K, R)), dtype=dtype))
                self.pair_s_bb = nn.Parameter(torch.tensor(s_init, dtype=dtype))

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

    def pair_coop_reg(self):
        """L2 regularization 0.5 * ||U, s||^2 for optional rank-R pair-conditioned 3D cooperativity."""
        if self.pair_coop_rank <= 0:
            return self.readout_b.new_tensor(0.0)
        reg = (self.pair_u_opp ** 2).sum() + (self.pair_s_opp ** 2).sum()
        if self.use_opp_bb_clamping:
            reg = reg + (self.pair_u_bb ** 2).sum() + (self.pair_s_bb ** 2).sum()
        return 0.5 * reg

    def pair_interaction_matrices(self):
        """Return detached symmetric `[K, K]` pair cooperativity matrices `M = U diag(s) U^T`."""
        out = {}
        if self.pair_coop_rank > 0:
            with torch.no_grad():
                u_o = self.pair_u_opp.detach()
                out["M_opp"] = ((u_o * self.pair_s_opp.detach()[None, :]) @ u_o.T).cpu().numpy()
                if self.use_opp_bb_clamping:
                    u_b = self.pair_u_bb.detach()
                    out["M_bb"] = ((u_b * self.pair_s_bb.detach()[None, :]) @ u_b.T).cpu().numpy()
        return out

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

    def _render_charge_kernels(self):
        """Return exact RC-equivariant `(Q_pos_full, Q_neg_full)` of shape `[2*K, 6, L_K]`."""
        qp_m = torch.flip(self.q_pos_plus[:, self.rc_perm_6, :], dims=[2])
        qn_m = torch.flip(self.q_neg_plus[:, self.rc_perm_6, :], dims=[2])
        return torch.cat([self.q_pos_plus, qp_m], dim=0), torch.cat([self.q_neg_plus, qn_m], dim=0)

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

        # Contrast-sharpened opposite-groove (Major 0 <-> Minor 1) + optional opposite-strand BB (2 <-> 3)
        F01_sq = Fp[:, :2, :] ** 2
        n_opp = torch.sqrt((F01_sq ** 2).sum(dim=(1, 2)) + 1e-2)
        Ft_opp = F01_sq / n_opp[:, None, None]  # [2K, 2, L_K]

        if self.use_opp_bb_clamping:
            # Pure asymmetric strand clamping: ReLU(FWD_BB - REV_BB) vs ReLU(REV_BB - FWD_BB).
            # Exact RC-equivariant, identically zero on head-on both-strand clashes, and zero self-overlap.
            f_fwd_only = F.relu(Fp[:, 2, :] - Fp[:, 3, :])
            f_rev_only = F.relu(Fp[:, 3, :] - Fp[:, 2, :])
            F23_asym = torch.stack([f_fwd_only, f_rev_only], dim=1)  # [2K, 2, L_K]
            n_bb = torch.sqrt((F23_asym ** 2).sum(dim=(1, 2)) + 1e-2)
            Ft_bb = F23_asym / n_bb[:, None, None]  # [2K, 2, L_K]
            Ft_pair = torch.cat([Ft_opp, Ft_bb], dim=1)  # [2K, 4, L_K]
            O_pair0 = F.conv_transpose1d(p0, Ft_pair, padding=hw)  # [B, 4, L]
            O_pair0_swap = O_pair0[:, [1, 0, 3, 2], :]
            S_opp_self = 2.0 * (Ft_opp[:, 0, :] * Ft_opp[:, 1, :]).sum(dim=1)  # [2K]
            E_opp = torch.clamp(F.conv1d(O_pair0_swap[:, :2, :], Ft_opp, padding=hw) - p0 * S_opp_self[None, :, None], min=0.0)
            E_opp_bb = torch.clamp(F.conv1d(O_pair0_swap[:, 2:, :], Ft_bb, padding=hw), min=0.0)
            boost_arg = self.w_opp_boost * torch.tanh(E_opp) + self.w_bb_boost * torch.tanh(E_opp_bb)
        else:
            O_p0 = F.conv_transpose1d(p0, Ft_opp, padding=hw)  # [B, 2, L]
            O_p0_swap = O_p0[:, [1, 0], :]
            S_opp_self = 2.0 * (Ft_opp[:, 0, :] * Ft_opp[:, 1, :]).sum(dim=1)  # [2K]
            E_opp = torch.clamp(F.conv1d(O_p0_swap, Ft_opp, padding=hw) - p0 * S_opp_self[None, :, None], min=0.0)
            boost_arg = self.w_opp_boost * torch.tanh(E_opp)

        boost = torch.exp(torch.clamp(boost_arg, -8.0, 8.0))
        z_eff = z * boost

        # 1-step Boltzmann divisive partition competition (fused steric + optional Q_pos/Q_neg like-charge repulsion)
        # Clamp Z_comp >= 0 to prevent float32 cancellation when z ~ exp(10) at strong consensus DNA hits
        lam_c = self._expand_lam()
        if self.use_electrostatics:
            Q_pos, Q_neg = self._render_charge_kernels()  # [2K, 6, L_K] each
            lam_q = F.softplus(self.raw_q_rep)
            F_comp = torch.cat([F_tilde, Q_pos, Q_neg], dim=1)  # [2K, 22, L_K]
            lam_comp = torch.cat([lam_c, lam_q[0].expand(N_SECTOR_CH), lam_q[1].expand(N_SECTOR_CH)])  # [22]
        else:
            F_comp = F_tilde  # [2K, 10, L_K]
            lam_comp = lam_c  # [10]

        S_self = (F_comp * (lam_comp[None, :, None] * F_comp)).sum(dim=(1, 2))  # [2K]
        Oz = F.conv_transpose1d(z, F_comp, padding=hw)  # [B, 10 or 22, L]
        Z_comp = torch.clamp(F.conv1d(lam_comp[None, :, None] * Oz, F_comp, padding=hw) - z * S_self[None, :, None], min=0.0)

        p = z_eff / (1.0 + z_eff + Z_comp)

        # Fused readout splat across opposite-groove (+ optional asymmetric BB + Q_pos/Q_neg + rank-R pair coop)
        read_chunks = [Ft_opp]
        if self.use_opp_bb_clamping:
            read_chunks.append(Ft_bb)
        if self.use_q_attr:
            read_chunks.extend([Q_pos, Q_neg])
        if self.pair_coop_rank > 0:
            R = self.pair_coop_rank
            u2_opp = torch.cat([self.pair_u_opp, self.pair_u_opp], dim=0)  # [2K, R]
            W_opp_r = (u2_opp[:, :, None, None] * Ft_opp[:, None, :, :]).reshape(2 * K, 2 * R, self.k_len)
            read_chunks.append(W_opp_r)
            if self.use_opp_bb_clamping:
                u2_bb = torch.cat([self.pair_u_bb, self.pair_u_bb], dim=0)  # [2K, R]
                W_bb_r = (u2_bb[:, :, None, None] * Ft_bb[:, None, :, :]).reshape(2 * K, 2 * R, self.k_len)
                read_chunks.append(W_bb_r)

        W_read = read_chunks[0] if len(read_chunks) == 1 else torch.cat(read_chunks, dim=1)
        O_read = F.conv_transpose1d(p, W_read, padding=hw)  # [B, C_read, L]

        # Width-invariant saturating opposite-groove transcriptional synergy readout
        O_p01 = O_read[:, :2, :]
        F01_self = (Ft_opp[:, 0, :] * Ft_opp[:, 1, :]).sum(dim=1)  # [2K]
        syn_raw = torch.clamp(
            (O_p01[:, 0, :] * O_p01[:, 1, :]).sum(dim=1) - ((p * p) * F01_self[None, :, None]).sum(dim=(1, 2)),
            min=0.0,
        )
        gamma = F.softplus(self.raw_syn_gain)
        syn_sat = torch.tanh(gamma * syn_raw)

        p_sum_tf = p[:, :K, :].sum(dim=2) + p[:, K:, :].sum(dim=2)  # [B, K]
        y_hat = p_sum_tf @ self.readout_w + self.readout_b + self.w_syn_opp * syn_sat

        off = 2
        if self.use_opp_bb_clamping:
            O_p23 = O_read[:, off : off + 2, :]
            off += 2
            syn_bb_raw = torch.clamp((O_p23[:, 0, :] * O_p23[:, 1, :]).sum(dim=1), min=0.0)
            y_hat = y_hat + self.w_syn_bb * torch.tanh(F.softplus(self.raw_bb_gain) * syn_bb_raw)

        if self.use_q_attr:
            Op_qp = O_read[:, off : off + N_SECTOR_CH, :]
            Op_qn = O_read[:, off + N_SECTOR_CH : off + 2 * N_SECTOR_CH, :]
            off += 2 * N_SECTOR_CH
            Qpn_self = (Q_pos * Q_neg).sum(dim=(1, 2))  # [2K]
            q_attr_raw = torch.clamp(
                (Op_qp * Op_qn).sum(dim=(1, 2)) - ((p * p) * Qpn_self[None, :, None]).sum(dim=(1, 2)),
                min=0.0,
            )
            y_hat = y_hat + self.w_q_attr * torch.tanh(q_attr_raw)

        if self.pair_coop_rank > 0:
            R = self.pair_coop_rank
            O_or = O_read[:, off : off + 2 * R, :].reshape(p.shape[0], R, 2, p.shape[2])
            off += 2 * R
            raw_or = (O_or[:, :, 0, :] * O_or[:, :, 1, :]).sum(dim=2)  # [B, R]
            p_sq_self = ((p * p) * F01_self[None, :, None]).sum(dim=2)  # [B, 2K]
            self_or = p_sq_self @ (u2_opp * u2_opp)  # [B, R]
            y_hat = y_hat + torch.tanh(raw_or - self_or) @ self.pair_s_opp
            if self.use_opp_bb_clamping:
                O_br = O_read[:, off : off + 2 * R, :].reshape(p.shape[0], R, 2, p.shape[2])
                off += 2 * R
                raw_br = (O_br[:, :, 0, :] * O_br[:, :, 1, :]).sum(dim=2)  # [B, R] (self-overlap == 0 identically)
                y_hat = y_hat + torch.tanh(raw_br) @ self.pair_s_bb

        return y_hat, p
