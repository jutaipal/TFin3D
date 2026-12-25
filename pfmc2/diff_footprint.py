"""End-to-end differentiable 3D structural DNA footprint and co-occupancy layer for CNNs.

Renders PFMC2 v0.3 structural footprints (Row 24 cylindrical envelope + Row 25 per-column
groove/backbone masks) into a compact, translation- and reverse-complement-equivariant
C=10 local base-pair-frame 1D convolution kernel:
  - Inner DNA-surface shell (4 channels): [Major, Minor, Fwd-BB, Rev-BB]
  - Outer protein-body shell (6 channels): 60-deg angular sectors [0, 60, 120, 180, 240, 300 deg]

All operations use pure O(K * C * L_K * L) 1D convolutions over a shared [B, C, L] DNA
occupancy field with exact algebraic self-exclusion, supporting:
  1. Direct continuous steric clash scoring (benchmarkable on real crystal dimers).
  2. End-to-end differentiable unrolled mean-field co-occupancy updates learning both
     steric clash weights (lambda_c) and cooperative cross-groove / halo rules (W_coop),
     as well as refining or de-novo learning per-TF 3D footprint parameters (p_min, p_max,
     phi_cos, phi_sin, logit_h, groove_logits) via exact analytical backprop.
"""
import math
import numpy as np

from dna_motif_vector import B_TWIST
from footprint import read_pfmc2_footprint

# Reverse-complement channel permutation for C=10:
#   Groove/BB [0:Maj, 1:Min, 2:FwdBB, 3:RevBB] -> [0, 1, 3, 2]
#   Sectors   [4:0°, 5:60°, 6:120°, 7:180°, 8:240°, 9:300°] reflected by (180 - theta) mod 360:
#     0<->180 (4<->7), 60<->120 (5<->6), 240<->300 (8<->9)
RC_PERM_10 = np.array([0, 1, 3, 2, 7, 6, 5, 4, 9, 8], dtype=int)
SECTOR_ANGLES_DEG = np.array([0.0, 60.0, 120.0, 180.0, 240.0, 300.0], dtype=float)
N_GROOVE_CH = 4
N_SECTOR_CH = 6
N_CHANNELS = N_GROOVE_CH + N_SECTOR_CH


def _sigmoid(x):
    x = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def _softplus(x):
    return np.where(x > 30.0, x, np.log1p(np.exp(np.clip(x, -40.0, 30.0))))


def _softplus_grad(x):
    return _sigmoid(x)


def params_from_pfmc2_footprint(fp, half_window=10, logit_scale=3.0):
    """Initialize differentiable footprint parameters directly from a PFMC2 v0.3 footprint dict.

    Motif-centered coordinate convention:
      offset delta = pos - center, where center = (W + 1) / 2.0.
      Kernel index j in 0..2*half_window corresponds to delta = j - half_window.
    """
    w = int(fp["width"])
    env = fp["envelope"]
    masks = fp["col_masks"]
    center = 0.5 * (w + 1.0)
    k_len = 2 * half_window + 1
    deltas = np.arange(-half_window, half_window + 1, dtype=float)

    # 1. Inner groove/backbone 4-channel logits initialized from Row 25 + Row 24 DNA overhangs.
    # Use exact linear (tent) interpolation onto integer bins so even-width motifs (half-integer
    # d_col = ±0.5, ±1.5, ...) distribute symmetrically without banker's-rounding picket-fencing.
    occ = np.zeros((N_GROOVE_CH, k_len), dtype=float)
    for col_1based, m in enumerate(masks, 1):
        if m == "ND" or m is None:
            continue
        mi = int(m)
        x = (col_1based - center) + half_window
        j_lo = int(math.floor(x))
        frac = x - j_lo
        for j, wt in ((j_lo, 1.0 - frac), (j_lo + 1, frac)):
            if wt > 1e-9 and 0 <= j < k_len:
                for b in range(4):
                    if mi & (1 << b):
                        occ[b, j] += wt
    g_prob = 0.05 + 0.90 * np.clip(occ, 0.0, 1.0)

    # If DNA contact footprint overhangs beyond motif edges, smoothly populate backbone flanks
    dna_min = env.get("dna_pos_min")
    dna_max = env.get("dna_pos_max")
    if dna_min is not None and dna_max is not None:
        d_lo = dna_min - center
        d_hi = dna_max - center
        for j, dv in enumerate(deltas):
            col_est = dv + center
            if (col_est < 1.0 or col_est > w) and (d_lo - 0.5 <= dv <= d_hi + 0.5):
                # Flanking backbone contact prior (moderate occupancy 0.5 on both backbones)
                g_prob[2, j] = max(g_prob[2, j], 0.5)
                g_prob[3, j] = max(g_prob[3, j], 0.5)

    groove_logits = np.log(g_prob / (1.0 - g_prob))
    groove_logits = np.clip(groove_logits, -logit_scale, logit_scale)

    # 2. Outer body continuous scalars from Row 24
    b_min = env.get("body_pos_min")
    b_max = env.get("body_pos_max")
    if b_min is None or b_max is None:
        body_d_min, body_d_max = -2.5, 2.5
    else:
        body_d_min = float(b_min - center)
        body_d_max = float(b_max - center)

    phi_start = env.get("phi_start")
    phi_span = env.get("phi_span")
    if phi_start is None or phi_span is None:
        phi_center_deg, half_span_deg = 90.0, 60.0
    else:
        # Convert global PFM-base-1 phi center to motif-center frame (so RC reflection works cleanly around delta=0!)
        # Global angle at motif center: phi_at_center = phi_PFM1 - B_TWIST * (center - 1)
        phi_pfm1_mid = (float(phi_start) + 0.5 * float(phi_span)) % 360.0
        phi_center_deg = (phi_pfm1_mid - B_TWIST * (center - 1.0)) % 360.0
        half_span_deg = float(np.clip(0.5 * float(phi_span), 15.0, 170.0))

    phi_rad = math.radians(phi_center_deg)
    phi_cos = float(math.cos(phi_rad))
    phi_sin = float(math.sin(phi_rad))
    # Map half_span_deg in [10, 175] -> logit_h
    frac_h = np.clip((half_span_deg - 10.0) / 165.0, 0.02, 0.98)
    logit_h = float(math.log(frac_h / (1.0 - frac_h)))

    return dict(
        groove_logits=groove_logits,
        body_d_min=body_d_min,
        body_d_max=body_d_max,
        phi_cos=phi_cos,
        phi_sin=phi_sin,
        logit_h=logit_h,
        width=w,
        center=center,
    )


def render_kernels_forward_and_cache(
    groove_logits,
    body_d_min,
    body_d_max,
    phi_cos,
    phi_sin,
    logit_h,
    *,
    half_window=10,
    tau_z=0.5,
    tau_phi=0.15,
):
    """Analytically render C=10 per-TF differentiable kernels F_pos [K, 10, L_K] and RC twin F_full [2K, 10, L_K].

    All inputs are arrays with leading dimension K:
      groove_logits : [K, 4, L_K]
      body_d_min, body_d_max, phi_cos, phi_sin, logit_h : [K]
    """
    K = groove_logits.shape[0]
    k_len = 2 * half_window + 1
    deltas = np.arange(-half_window, half_window + 1, dtype=float)  # [L_K]

    # Inner groove shell [K, 4, L_K]
    F_grv = _sigmoid(groove_logits)

    # Outer body axial window [K, L_K]
    z_lo = (deltas[None, :] - body_d_min[:, None]) / tau_z
    z_hi = (body_d_max[:, None] - deltas[None, :]) / tau_z
    s_lo = _sigmoid(z_lo)
    s_hi = _sigmoid(z_hi)
    g_ax = s_lo * s_hi  # [K, L_K]

    # Outer body angular wedge at each (sector m, offset delta)
    # Local sector angle theta_m at offset delta maps to motif-center global angle:
    #   alpha(m, delta) = theta_m + B_TWIST * delta
    alpha_rad = np.deg2rad(SECTOR_ANGLES_DEG[:, None] + B_TWIST * deltas[None, :])  # [6, L_K]
    cos_a = np.cos(alpha_rad)  # [6, L_K]
    sin_a = np.sin(alpha_rad)  # [6, L_K]

    norm = np.sqrt(phi_cos ** 2 + phi_sin ** 2 + 1e-12)  # [K]
    c_hat = phi_cos / norm  # [K]
    s_hat = phi_sin / norm  # [K]

    sig_h = _sigmoid(logit_h)  # [K]
    h_rad = np.deg2rad(10.0 + 165.0 * sig_h)  # [K]
    cos_h = np.cos(h_rad)  # [K]

    # cos(alpha - phi_bar) = cos(alpha)*c_hat + sin(alpha)*s_hat  -> [K, 6, L_K]
    dot_ang = c_hat[:, None, None] * cos_a[None, :, :] + s_hat[:, None, None] * sin_a[None, :, :]
    u_ang = (dot_ang - cos_h[:, None, None]) / tau_phi
    g_ang = _sigmoid(u_ang)  # [K, 6, L_K]

    F_body = g_ax[:, None, :] * g_ang  # [K, 6, L_K]
    F_pos = np.concatenate([F_grv, F_body], axis=1)  # [K, 10, L_K]

    # Exact reverse-complement equivariant twin
    F_neg = F_pos[:, RC_PERM_10, ::-1]
    F_full = np.concatenate([F_pos, F_neg], axis=0)  # [2K, 10, L_K]

    cache = dict(
        K=K, half_window=half_window, tau_z=tau_z, tau_phi=tau_phi,
        F_grv=F_grv, s_lo=s_lo, s_hi=s_hi, g_ax=g_ax,
        cos_a=cos_a, sin_a=sin_a, norm=norm, c_hat=c_hat, s_hat=s_hat,
        sig_h=sig_h, h_rad=h_rad, g_ang=g_ang, F_body=F_body,
        phi_cos=phi_cos, phi_sin=phi_sin,
    )
    return F_full, cache


def render_kernels_backward(dF_full, cache):
    """Exact analytical backward pass from dL/dF_full [2K, 10, L_K] to all footprint parameters."""
    K = cache["K"]
    tau_z = cache["tau_z"]
    tau_phi = cache["tau_phi"]

    # Fold RC twin gradient back into F_pos (exact transpose of RC permutation & reversal)
    dF_pos = dF_full[:K] + dF_full[K:][:, RC_PERM_10, ::-1]  # [K, 10, L_K]
    dF_grv = dF_pos[:, :N_GROOVE_CH, :]
    dF_body = dF_pos[:, N_GROOVE_CH:, :]

    # Groove logits gradient
    F_grv = cache["F_grv"]
    d_groove_logits = dF_grv * F_grv * (1.0 - F_grv)

    # Axial window gradients
    g_ax = cache["g_ax"]  # [K, L_K]
    g_ang = cache["g_ang"]  # [K, 6, L_K]
    s_lo, s_hi = cache["s_lo"], cache["s_hi"]

    dg_ax = np.sum(dF_body * g_ang, axis=1)  # [K, L_K]
    ds_lo = dg_ax * s_hi
    ds_hi = dg_ax * s_lo
    d_body_d_min = np.sum(ds_lo * s_lo * (1.0 - s_lo) * (-1.0 / tau_z), axis=1)  # [K]
    d_body_d_max = np.sum(ds_hi * s_hi * (1.0 - s_hi) * (1.0 / tau_z), axis=1)  # [K]

    # Angular wedge gradients
    dg_ang = dF_body * g_ax[:, None, :]  # [K, 6, L_K]
    du_ang = dg_ang * g_ang * (1.0 - g_ang) / tau_phi  # [K, 6, L_K]

    d_c_hat = np.sum(du_ang * cache["cos_a"][None, :, :], axis=(1, 2))  # [K]
    d_s_hat = np.sum(du_ang * cache["sin_a"][None, :, :], axis=(1, 2))  # [K]
    # Backprop through normalization (c_hat, s_hat) = (phi_cos, phi_sin) / norm
    norm = cache["norm"]
    c_hat, s_hat = cache["c_hat"], cache["s_hat"]
    proj = d_c_hat * c_hat + d_s_hat * s_hat
    d_phi_cos = (d_c_hat - proj * c_hat) / norm
    d_phi_sin = (d_s_hat - proj * s_hat) / norm

    # Backprop through cos_h = cos(deg2rad(10 + 165 * sigmoid(logit_h)))
    d_cos_h = -np.sum(du_ang, axis=(1, 2))  # [K]
    d_h_rad = d_cos_h * (-np.sin(cache["h_rad"]))
    sig_h = cache["sig_h"]
    d_logit_h = d_h_rad * math.radians(165.0) * sig_h * (1.0 - sig_h)

    return dict(
        groove_logits=d_groove_logits,
        body_d_min=d_body_d_min,
        body_d_max=d_body_d_max,
        phi_cos=d_phi_cos,
        phi_sin=d_phi_sin,
        logit_h=d_logit_h,
    )


def _splat_forward(p, F):
    """Splat occupancy p [B, U, L] onto DNA field O [B, C, L] using kernels F [U, C, L_K].

    O[b, c, g] = sum_{u, d} p[b, u, g - d] * F[u, c, d + half_w]
    """
    B, U, L = p.shape
    _, C, L_K = F.shape
    hw = L_K // 2
    p_pad = np.pad(p, ((0, 0), (0, 0), (hw, hw)), mode="constant")
    # windows[b, u, g, w] = p_pad[b, u, g + w] for w in 0..L_K-1
    # Need p_pad[b, u, g + 2*hw - j] -> reverse F along j!
    win = np.lib.stride_tricks.sliding_window_view(p_pad, L_K, axis=2)  # [B, U, L, L_K]
    # Reshape to BLAS matmul: [B*L, U*L_K] @ [U*L_K, C] -> [B*L, C]
    X = np.ascontiguousarray(win.transpose(0, 2, 1, 3)).reshape(B * L, U * L_K)
    W = np.ascontiguousarray(F[:, :, ::-1].transpose(0, 2, 1)).reshape(U * L_K, C)
    return (X @ W).reshape(B, L, C).transpose(0, 2, 1)


def _correlate_forward(O, F):
    """Read back field O [B, C, L] to TF positions E [B, U, L] using kernels F [U, C, L_K].

    E[b, u, x] = sum_{c, d} F[u, c, d + half_w] * O[b, c, x + d]
    """
    B, C, L = O.shape
    U, _, L_K = F.shape
    hw = L_K // 2
    O_pad = np.pad(O, ((0, 0), (0, 0), (hw, hw)), mode="constant")
    win = np.lib.stride_tricks.sliding_window_view(O_pad, L_K, axis=2)  # [B, C, L, L_K]
    X = np.ascontiguousarray(win.transpose(0, 2, 1, 3)).reshape(B * L, C * L_K)
    W = np.ascontiguousarray(F.reshape(U, C * L_K).T)  # [C*L_K, U]
    return (X @ W).reshape(B, L, U).transpose(0, 2, 1)


def _splat_backward(dO, p, F):
    """Exact backward pass of _splat_forward(p, F) -> (dp, dF)."""
    B, U, L = p.shape
    _, C, L_K = F.shape
    hw = L_K // 2
    dp = _correlate_forward(dO, F)
    p_pad = np.pad(p, ((0, 0), (0, 0), (hw, hw)), mode="constant")
    win = np.lib.stride_tricks.sliding_window_view(p_pad, L_K, axis=2)  # [B, U, L, L_K]
    X = np.ascontiguousarray(win.transpose(0, 2, 1, 3)).reshape(B * L, U * L_K)
    Y = np.ascontiguousarray(dO.transpose(0, 2, 1)).reshape(B * L, C)
    dW = (X.T @ Y).reshape(U, L_K, C).transpose(0, 2, 1)  # corresponds to F[:, :, ::-1]
    return dp, dW[:, :, ::-1]


def _correlate_backward(dE, O, F):
    """Exact backward pass of _correlate_forward(O, F) -> (dO, dF)."""
    B, C, L = O.shape
    U, _, L_K = F.shape
    hw = L_K // 2
    dO = _splat_forward(dE, F)
    O_pad = np.pad(O, ((0, 0), (0, 0), (hw, hw)), mode="constant")
    win = np.lib.stride_tricks.sliding_window_view(O_pad, L_K, axis=2)  # [B, C, L, L_K]
    X = np.ascontiguousarray(win.transpose(0, 2, 1, 3)).reshape(B * L, C * L_K)
    Y = np.ascontiguousarray(dE.transpose(0, 2, 1)).reshape(B * L, U)
    dF = (Y.T @ X).reshape(U, C, L_K)
    return dO, dF


class DifferentiableFootprintCooccupancyModel:
    """End-to-end differentiable 3D footprint + unrolled mean-field co-occupancy CNN model (pure NumPy).

    Takes per-TF, per-strand binding log-affinities `a` [B, 2K, L] (e.g. from PWM conv1d),
    runs T damped unrolled equilibrium steps through the shared C=10 DNA occupancy field
    (steric clash inhibition + learned cross-channel cooperativity), and outputs sequence
    activity predictions `y_hat` [B] plus per-site equilibrium occupancies `p_final` [B, 2K, L].
    """

    def __init__(
        self,
        K,
        *,
        half_window=10,
        n_steps=2,
        damping=0.7,
        tau_z=0.5,
        tau_phi=0.15,
        init_footprints=None,
        seed=0,
    ):
        self.K = int(K)
        self.half_window = int(half_window)
        self.k_len = 2 * self.half_window + 1
        self.n_steps = int(n_steps)
        self.damping = float(damping)
        self.tau_z = float(tau_z)
        self.tau_phi = float(tau_phi)
        rng = np.random.default_rng(seed)

        if init_footprints is not None:
            assert len(init_footprints) == K
            p_list = [params_from_pfmc2_footprint(fp, half_window=self.half_window) for fp in init_footprints]
            self.groove_logits = np.stack([x["groove_logits"] for x in p_list], axis=0)
            self.body_d_min = np.array([x["body_d_min"] for x in p_list], dtype=float)
            self.body_d_max = np.array([x["body_d_max"] for x in p_list], dtype=float)
            self.phi_cos = np.array([x["phi_cos"] for x in p_list], dtype=float)
            self.phi_sin = np.array([x["phi_sin"] for x in p_list], dtype=float)
            self.logit_h = np.array([x["logit_h"] for x in p_list], dtype=float)
        else:
            # Neutral random initialization (de-novo footprint learning!)
            self.groove_logits = rng.normal(0.0, 0.3, size=(K, N_GROOVE_CH, self.k_len))
            self.body_d_min = rng.uniform(-4.0, -1.5, size=K)
            self.body_d_max = rng.uniform(1.5, 4.0, size=K)
            angs = rng.uniform(0.0, 2.0 * math.pi, size=K)
            self.phi_cos = np.cos(angs)
            self.phi_sin = np.sin(angs)
            self.logit_h = np.zeros(K, dtype=float)

        # Learnable channel clash penalties (softplus -> strictly >= 0):
        #   [Major, Minor, Fwd-BB, Rev-BB, 6 outer sectors]
        # RC-symmetric parameterization: 4 independent clash scalars (Major, Minor, BB, Body)!
        self.raw_clash = np.array([0.5, 0.5, 0.0, -0.5], dtype=float)
        # Learnable opposite-groove cooperativity (Major <-> Minor) and adjacent-body cooperativity
        self.w_opp_groove = np.array(0.0, dtype=float)
        self.w_adj_body = np.array(0.0, dtype=float)
        # Learnable transcriptional synergy readout on equilibrium opposite-groove co-occupancy
        self.w_syn_opp = np.array(0.0, dtype=float)
        # Per-TF affinity scale/bias and readout weights
        self.aff_scale = np.ones(K, dtype=float)
        self.aff_bias = np.zeros(K, dtype=float)
        self.readout_w = np.ones(K, dtype=float)
        self.readout_b = np.array(0.0, dtype=float)

    def _build_interaction_matrix(self):
        """Construct RC-equivariant C x C channel interaction matrix M_int:
        M_int[c1, c2] = -lambda[c1] (on diagonal: steric clash!) + coop off-diagonal (e.g. Major <-> Minor).
        """
        lam4 = _softplus(self.raw_clash)  # [lam_maj, lam_min, lam_bb, lam_body]
        lam_c = np.array([
            lam4[0], lam4[1], lam4[2], lam4[2],
            lam4[3], lam4[3], lam4[3], lam4[3], lam4[3], lam4[3],
        ], dtype=float)
        M = -np.diag(lam_c)
        # Opposite-groove cooperativity (Major=0 <-> Minor=1)
        M[0, 1] += float(self.w_opp_groove)
        M[1, 0] += float(self.w_opp_groove)
        # Adjacent outer-body sector cooperativity (sectors separated by 60 deg on the ring)
        for m in range(N_SECTOR_CH):
            c1 = N_GROOVE_CH + m
            c2 = N_GROOVE_CH + ((m + 1) % N_SECTOR_CH)
            M[c1, c2] += float(self.w_adj_body)
            M[c2, c1] += float(self.w_adj_body)
        return M, lam4

    def forward(self, a_raw):
        """Forward pass from raw binding scores a_raw [B, 2K, L] -> (y_hat [B], p_final [B, 2K, L], cache)."""
        K = self.K
        scale2 = np.concatenate([self.aff_scale, self.aff_scale])[None, :, None]
        bias2 = np.concatenate([self.aff_bias, self.aff_bias])[None, :, None]
        a = scale2 * a_raw + bias2

        F, k_cache = render_kernels_forward_and_cache(
            self.groove_logits, self.body_d_min, self.body_d_max,
            self.phi_cos, self.phi_sin, self.logit_h,
            half_window=self.half_window, tau_z=self.tau_z, tau_phi=self.tau_phi,
        )
        M, lam4 = self._build_interaction_matrix()
        # Self-interaction scalar per (TF, strand): S_self[u] = sum_{c1, c2, j} F[u,c1,j] M[c1,c2] F[u,c2,j]
        MF = np.einsum("cd,udj->ucj", M, F)  # [2K, C, L_K]
        S_self = np.einsum("ucj,ucj->u", F, MF)  # [2K]

        p = _sigmoid(a)
        step_caches = []
        eta = self.damping
        for _ in range(self.n_steps):
            O = _splat_forward(p, F)  # [B, C, L]
            MO = np.einsum("cd,bdl->bcl", M, O)  # [B, C, L]
            E_raw = _correlate_forward(MO, F)  # [B, 2K, L]
            E_net = E_raw - p * S_self[None, :, None]  # exact self-exclusion!
            z_step = a + E_net
            q = _sigmoid(z_step)
            p_next = (1.0 - eta) * p + eta * q
            step_caches.append((p, O, MO, q))
            p = p_next

        # Activity readout: linear equilibrium occupancy + self-excluded opposite-groove transcriptional synergy!
        # Using Major (ch 0) x Minor (ch 1) on the final equilibrium field O_fin:
        O_fin = _splat_forward(p, F)  # [B, C, L]
        # Exact self-excluded Major*Minor co-occupancy: sum_g O_fin[:,0,g]*O_fin[:,1,g] - sum_{u,x} p^2 * sum_j F[u,0,j]*F[u,1,j]
        F01_self = np.einsum("uj,uj->u", F[:, 0, :], F[:, 1, :])  # [2K]
        syn_feat = np.einsum("bl,bl->b", O_fin[:, 0, :], O_fin[:, 1, :]) - np.einsum("bul,u->b", p * p, F01_self)  # [B]

        p_sum_tf = p[:, :K, :].sum(axis=2) + p[:, K:, :].sum(axis=2)  # [B, K]
        y_hat = p_sum_tf @ self.readout_w + float(self.readout_b) + float(self.w_syn_opp) * syn_feat

        cache = dict(
            a_raw=a_raw, a=a, F=F, k_cache=k_cache, M=M, MF=MF, S_self=S_self,
            step_caches=step_caches, p_sum_tf=p_sum_tf, p0=_sigmoid(a),
            p_fin=p, O_fin=O_fin, F01_self=F01_self, syn_feat=syn_feat,
        )
        return y_hat, p, cache

    def backward(self, dy_hat, cache, *, train_footprints=True, dp_extra=None):
        """Exact analytical backward pass from dL/dy_hat [B] (and optional dL/dp_final)."""
        K = self.K
        F = cache["F"]
        M = cache["M"]
        MF = cache["MF"]
        S_self = cache["S_self"]
        eta = self.damping

        # Readout gradients
        d_readout_w = dy_hat @ cache["p_sum_tf"]  # [K]
        d_readout_b = np.array(np.sum(dy_hat), dtype=float)
        d_w_syn_opp = np.array(float(dy_hat @ cache["syn_feat"]), dtype=float)

        w2 = np.concatenate([self.readout_w, self.readout_w])[None, :, None]
        dp = dy_hat[:, None, None] * w2 * np.ones_like(cache["a"])
        if dp_extra is not None:
            dp = dp + dp_extra

        da = np.zeros_like(cache["a"])
        dF = np.zeros_like(F)
        dM = np.zeros_like(M)
        dS_self = np.zeros_like(S_self)

        # Backprop through opposite-groove synergy readout: y += w_syn_opp * (sum O0*O1 - sum p^2 * F01_self)
        dsyn = dy_hat * float(self.w_syn_opp)  # [B]
        O_fin = cache["O_fin"]
        p_fin = cache["p_fin"]
        F01_self = cache["F01_self"]
        dO_fin = np.zeros_like(O_fin)
        dO_fin[:, 0, :] = dsyn[:, None] * O_fin[:, 1, :]
        dO_fin[:, 1, :] = dsyn[:, None] * O_fin[:, 0, :]
        dp_syn, dF_syn = _splat_backward(dO_fin, p_fin, F)
        dp += dp_syn - 2.0 * dsyn[:, None, None] * p_fin * F01_self[None, :, None]
        dF += dF_syn
        dF01 = -np.einsum("b,bul->u", dsyn, p_fin * p_fin)  # [2K]
        dF[:, 0, :] += dF01[:, None] * F[:, 1, :]
        dF[:, 1, :] += dF01[:, None] * F[:, 0, :]

        # Unrolled reverse-mode backprop through equilibrium steps
        for p_prev, O, MO, q in reversed(cache["step_caches"]):
            dq = eta * dp
            dp_next = (1.0 - eta) * dp
            dz = dq * q * (1.0 - q)
            da += dz
            dE_net = dz
            dp_next += dE_net * (-S_self[None, :, None])
            dS_self += np.sum(dE_net * (-p_prev), axis=(0, 2))

            # Backprop through E_raw = _correlate_forward(MO, F)
            dMO, dF_corr = _correlate_backward(dE_net, MO, F)
            dF += dF_corr

            # Backprop through MO = M @ O
            dM += np.einsum("bcl,bdl->cd", dMO, O)
            dO = np.einsum("cd,bcl->bdl", M, dMO)

            # Backprop through O = _splat_forward(p_prev, F)
            dp_splat, dF_splat = _splat_backward(dO, p_prev, F)
            dF += dF_splat
            dp = dp_next + dp_splat

        # Backprop through initial p0 = sigmoid(a)
        p0 = cache["p0"]
        da += dp * p0 * (1.0 - p0)

        # Backprop through S_self[u] = sum F[u,c1,j] M[c1,c2] F[u,c2,j]
        # Since M is symmetric: dS/dF = 2 * dS_self[:,None,None] * (M @ F)
        dF += 2.0 * dS_self[:, None, None] * MF
        dM += np.einsum("u,ucj,udj->cd", dS_self, F, F)

        # Backprop through interaction matrix M -> (raw_clash, w_opp_groove, w_adj_body)
        d_lam_c = -np.diag(dM)
        d_lam4 = np.array([
            d_lam_c[0],
            d_lam_c[1],
            d_lam_c[2] + d_lam_c[3],
            np.sum(d_lam_c[4:]),
        ], dtype=float)
        d_raw_clash = d_lam4 * _softplus_grad(self.raw_clash)
        d_w_opp_groove = np.array(dM[0, 1] + dM[1, 0], dtype=float)
        d_w_adj = 0.0
        for m in range(N_SECTOR_CH):
            c1 = N_GROOVE_CH + m
            c2 = N_GROOVE_CH + ((m + 1) % N_SECTOR_CH)
            d_w_adj += dM[c1, c2] + dM[c2, c1]
        d_w_adj_body = np.array(d_w_adj, dtype=float)

        # Backprop through affinity scale/bias
        d_aff_scale = np.sum(da[:, :K, :] * cache["a_raw"][:, :K, :] + da[:, K:, :] * cache["a_raw"][:, K:, :], axis=(0, 2))
        d_aff_bias = np.sum(da[:, :K, :] + da[:, K:, :], axis=(0, 2))

        grads = dict(
            raw_clash=d_raw_clash,
            w_opp_groove=d_w_opp_groove,
            w_adj_body=d_w_adj_body,
            w_syn_opp=d_w_syn_opp,
            aff_scale=d_aff_scale,
            aff_bias=d_aff_bias,
            readout_w=d_readout_w,
            readout_b=d_readout_b,
        )
        if train_footprints:
            fp_grads = render_kernels_backward(dF, cache["k_cache"])
            grads.update(fp_grads)
        return grads

    def param_dict(self, include_footprints=True):
        d = dict(
            raw_clash=self.raw_clash,
            w_opp_groove=self.w_opp_groove,
            w_adj_body=self.w_adj_body,
            w_syn_opp=self.w_syn_opp,
            aff_scale=self.aff_scale,
            aff_bias=self.aff_bias,
            readout_w=self.readout_w,
            readout_b=self.readout_b,
        )
        if include_footprints:
            d.update(dict(
                groove_logits=self.groove_logits,
                body_d_min=self.body_d_min,
                body_d_max=self.body_d_max,
                phi_cos=self.phi_cos,
                phi_sin=self.phi_sin,
                logit_h=self.logit_h,
            ))
        return d


def continuous_pair_clash_score(fp_a, g_start_a, strand_a, fp_b, g_start_b, strand_b, *, half_window=10, w_groove=1.0, w_bb=0.3, w_body=0.4):
    """Evaluate continuous C=10 differentiable kernel overlap between two PFMC2 v0.3 footprints.

    Uses the exact same conv1d splat/correlate representation used by DifferentiableFootprintCooccupancyModel,
    allowing direct apples-to-apples benchmarking against the discrete crystal-dimer benchmark!
    """
    pa = params_from_pfmc2_footprint(fp_a, half_window=half_window)
    pb = params_from_pfmc2_footprint(fp_b, half_window=half_window)
    Fa_full, _ = render_kernels_forward_and_cache(
        pa["groove_logits"][None], np.array([pa["body_d_min"]]), np.array([pa["body_d_max"]]),
        np.array([pa["phi_cos"]]), np.array([pa["phi_sin"]]), np.array([pa["logit_h"]]),
        half_window=half_window,
    )
    Fb_full, _ = render_kernels_forward_and_cache(
        pb["groove_logits"][None], np.array([pb["body_d_min"]]), np.array([pb["body_d_max"]]),
        np.array([pb["phi_cos"]]), np.array([pb["phi_sin"]]), np.array([pb["logit_h"]]),
        half_window=half_window,
    )
    ka = Fa_full[0] if strand_a == "+" else Fa_full[1]  # [10, L_K]
    kb = Fb_full[0] if strand_b == "+" else Fb_full[1]  # [10, L_K]

    # Motif centers on the '+' genomic coordinate axis:
    # For window [g0, g0 + W - 1], center is g0 + (W - 1) / 2 on BOTH '+' and '-' strands!
    ca = float(g_start_a) + 0.5 * (fp_a["width"] - 1.0)
    cb = float(g_start_b) + 0.5 * (fp_b["width"] - 1.0)
    shift = cb - ca  # kb[c, delta_b] aligns to ka[c, delta_a = delta_b + shift]

    # Linearly interpolate kb onto ka's delta grid so half-integer motif-width differences are exact!
    deltas = np.arange(-half_window, half_window + 1, dtype=float)
    q_d = deltas - shift  # delta_b corresponding to delta_a = deltas
    kb_shifted = np.zeros_like(ka)
    for c in range(N_CHANNELS):
        kb_shifted[c] = np.interp(q_d, deltas, kb[c], left=0.0, right=0.0)

    ov_c = np.sum(ka * kb_shifted, axis=1)  # [10]
    grv_ov = float(ov_c[0] + ov_c[1])
    bb_ov = float(ov_c[2] + ov_c[3])
    body_ov = float(np.sum(ov_c[4:]))
    opp_grv = float(np.sum(ka[0] * kb_shifted[1] + ka[1] * kb_shifted[0]))
    score = w_groove * grv_ov + w_bb * bb_ov + w_body * body_ov
    return dict(
        clash_energy=score,
        groove_overlap=grv_ov,
        backbone_overlap=bb_ov,
        body_overlap=body_ov,
        opposite_groove=opp_grv,
    )


class BoltzmannFootprintCooccupancyModel:
    """1-step differentiable Boltzmann partition-function 3D footprint CNN layer (pure NumPy).

    Replaces iterative symmetric mean-field inhibition with statistical-mechanical
    divisive partition normalization over a shell-L2-normalized C=10 DNA occupancy field:
      z(b,u,x)     = exp(a(b,u,x)),   p0 = z / (1 + z)
      z_eff(b,u,x) = z(b,u,x) * exp(clip(w_opp_boost * tanh(E_opp(b,u,x)), -8, 8))
      p(b,u,x)     = z_eff(b,u,x) / (1 + z_eff(b,u,x) + Z_comp(b,u,x))
    where Z_comp is the exact self-excluded competing Boltzmann weight from colliding TFs
    and E_opp is the exact self-excluded opposite-groove (Major x Minor) partner field.
    Guarantees p1 + p2 -> 1.0 for same-groove clashing pairs of arbitrary affinity ratio,
    p1 + p2 -> 2.0 for non-clashing pairs, cooperative rescue/enhancement for opposite-groove
    pairs even under partial backbone/body overlap, zero oscillation, exact RC equivariance,
    and width-invariant saturating tanh(gamma * syn_raw) transcriptional synergy readout.
    """

    def __init__(
        self,
        K,
        *,
        half_window=10,
        tau_z=0.5,
        tau_phi=0.15,
        init_footprints=None,
        seed=0,
    ):
        self.K = int(K)
        self.half_window = int(half_window)
        self.k_len = 2 * self.half_window + 1
        self.tau_z = float(tau_z)
        self.tau_phi = float(tau_phi)
        rng = np.random.default_rng(seed)

        if init_footprints is not None:
            assert len(init_footprints) == K
            p_list = [params_from_pfmc2_footprint(fp, half_window=self.half_window) for fp in init_footprints]
            self.groove_logits = np.stack([x["groove_logits"] for x in p_list], axis=0)
            self.body_d_min = np.array([x["body_d_min"] for x in p_list], dtype=float)
            self.body_d_max = np.array([x["body_d_max"] for x in p_list], dtype=float)
            self.phi_cos = np.array([x["phi_cos"] for x in p_list], dtype=float)
            self.phi_sin = np.array([x["phi_sin"] for x in p_list], dtype=float)
            self.logit_h = np.array([x["logit_h"] for x in p_list], dtype=float)
        else:
            self.groove_logits = rng.normal(0.0, 0.3, size=(K, N_GROOVE_CH, self.k_len))
            self.body_d_min = rng.uniform(-4.0, -1.5, size=K)
            self.body_d_max = rng.uniform(1.5, 4.0, size=K)
            angs = rng.uniform(0.0, 2.0 * math.pi, size=K)
            self.phi_cos = np.cos(angs)
            self.phi_sin = np.sin(angs)
            self.logit_h = np.zeros(K, dtype=float)

        # Snapshot initial structural priors for prior-anchored fine-tuning regularization
        self.prior_init = dict(
            groove_logits=self.groove_logits.copy(),
            body_d_min=self.body_d_min.copy(),
            body_d_max=self.body_d_max.copy(),
            phi_cos=self.phi_cos.copy(),
            phi_sin=self.phi_sin.copy(),
            logit_h=self.logit_h.copy(),
        )

        # RC-symmetric clash weights: [lam_maj, lam_min, lam_bb, lam_body] (softplus >= 0)
        self.raw_clash = np.array([0.8, 0.8, 0.0, 0.8], dtype=float)
        # Cooperative Boltzmann numerator boost for opposite-groove partners: exp(w_opp_boost * tanh(E_opp))
        self.w_opp_boost = np.array(0.0, dtype=float)
        # Saturating opposite-groove transcriptional synergy: w_syn_opp * tanh(softplus(raw_syn_gain) * syn_raw)
        self.w_syn_opp = np.array(0.0, dtype=float)
        self.raw_syn_gain = np.array(0.5, dtype=float)
        # Per-TF affinity scale/bias and readout weights
        self.aff_scale = np.ones(K, dtype=float)
        self.aff_bias = np.zeros(K, dtype=float)
        self.readout_w = np.ones(K, dtype=float)
        self.readout_b = np.array(0.0, dtype=float)

    def _expand_lam(self):
        lam4 = _softplus(self.raw_clash)
        lam_c = np.array([
            lam4[0], lam4[1], lam4[2], lam4[2],
            lam4[3], lam4[3], lam4[3], lam4[3], lam4[3], lam4[3],
        ], dtype=float)
        return lam_c, lam4

    def forward(self, a_raw):
        K = self.K
        scale2 = np.concatenate([self.aff_scale, self.aff_scale])[None, :, None]
        bias2 = np.concatenate([self.aff_bias, self.aff_bias])[None, :, None]
        a = scale2 * a_raw + bias2
        a_clip = np.clip(a, -25.0, 10.0)
        z = np.exp(a_clip)  # [B, 2K, L]
        p0 = z / (1.0 + z)  # [B, 2K, L], bounded initial single-TF occupancy in (0, 1)

        F, k_cache = render_kernels_forward_and_cache(
            self.groove_logits, self.body_d_min, self.body_d_max,
            self.phi_cos, self.phi_sin, self.logit_h,
            half_window=self.half_window, tau_z=self.tau_z, tau_phi=self.tau_phi,
        )
        # Per-TF, per-shell L2 normalization (Cauchy-Schwarz keeps pairwise overlap <= 1.0 across all motif widths!)
        n_grv = np.sqrt(np.sum(F[:, :N_GROOVE_CH, :] ** 2, axis=(1, 2)) + 1e-8)  # [2K]
        n_body = np.sqrt(np.sum(F[:, N_GROOVE_CH:, :] ** 2, axis=(1, 2)) + 1e-8)  # [2K]
        F_tilde = np.empty_like(F)
        F_tilde[:, :N_GROOVE_CH, :] = F[:, :N_GROOVE_CH, :] / n_grv[:, None, None]
        F_tilde[:, N_GROOVE_CH:, :] = F[:, N_GROOVE_CH:, :] / n_body[:, None, None]

        lam_c, lam4 = self._expand_lam()
        lam_Ft = lam_c[None, :, None] * F_tilde  # [2K, 10, L_K]
        S_self = np.einsum("ucj,ucj->u", F_tilde, lam_Ft)  # [2K]

        # Opposite-groove cooperative partner field E_opp (Major ch 0 <-> Minor ch 1) with exact self-exclusion.
        # Squaring F[:, :2, :] sharpens occupied vs unoccupied groove contrast (~400x) so baseline sigmoid(-3)
        # tails never trigger spurious opposite-groove boosts during same-groove clashes.
        F01 = F[:, :2, :]  # [2K, 2, L_K]
        F01_sq = F01 * F01
        n_opp = np.sqrt(np.sum(F01_sq * F01_sq, axis=(1, 2)) + 1e-2)  # [2K]
        Ft_opp = F01_sq / n_opp[:, None, None]  # [2K, 2, L_K]

        O_p0 = _splat_forward(p0, Ft_opp)  # [B, 2, L]
        O_p0_swap = O_p0[:, [1, 0], :]  # [B, 2, L]
        S_opp_self = 2.0 * np.einsum("uj,uj->u", Ft_opp[:, 0, :], Ft_opp[:, 1, :])  # [2K]
        E_opp = _correlate_forward(O_p0_swap, Ft_opp) - p0 * S_opp_self[None, :, None]  # [B, 2K, L]
        g_opp = np.tanh(E_opp)
        u_boost = float(self.w_opp_boost) * g_opp
        boost = np.exp(np.clip(u_boost, -8.0, 8.0))
        z_eff = z * boost

        # 1-step Boltzmann partition competition
        Oz = _splat_forward(z, F_tilde)  # [B, 10, L]
        lam_Oz = lam_c[None, :, None] * Oz  # [B, 10, L]
        Z_raw = _correlate_forward(lam_Oz, F_tilde)  # [B, 2K, L]
        Z_comp = Z_raw - z * S_self[None, :, None]  # exact self-exclusion (>= 0)
        D = 1.0 + z_eff + Z_comp
        p = z_eff / D  # [B, 2K, L]

        # Width-invariant saturating opposite-groove transcriptional synergy readout (Major ch 0 x Minor ch 1)
        O_p01 = _splat_forward(p, Ft_opp)  # [B, 2, L]
        F01_self = np.einsum("uj,uj->u", Ft_opp[:, 0, :], Ft_opp[:, 1, :])  # [2K]
        syn_raw = np.einsum("bl,bl->b", O_p01[:, 0, :], O_p01[:, 1, :]) - np.einsum("bul,u->b", p * p, F01_self)
        gamma = float(_softplus(self.raw_syn_gain))
        syn_sat = np.tanh(gamma * syn_raw)

        p_sum_tf = p[:, :K, :].sum(axis=2) + p[:, K:, :].sum(axis=2)  # [B, K]
        y_hat = p_sum_tf @ self.readout_w + float(self.readout_b) + float(self.w_syn_opp) * syn_sat

        cache = dict(
            a_raw=a_raw, a=a, z=z, p0=p0, F=F, k_cache=k_cache,
            n_grv=n_grv, n_body=n_body, F_tilde=F_tilde, n_opp=n_opp, Ft_opp=Ft_opp,
            lam_c=lam_c, lam_Ft=lam_Ft, S_self=S_self,
            O_p0_swap=O_p0_swap, S_opp_self=S_opp_self, g_opp=g_opp, u_boost=u_boost, boost=boost, z_eff=z_eff,
            Oz=Oz, lam_Oz=lam_Oz, D=D, p=p,
            O_p01=O_p01, F01_self=F01_self, syn_raw=syn_raw, gamma=gamma, syn_sat=syn_sat,
            p_sum_tf=p_sum_tf,
        )
        return y_hat, p, cache

    def backward(self, dy_hat, cache, *, train_footprints="all", dp_extra=None):
        """Exact analytical backward pass. train_footprints: False | 'body_only' | 'all'."""
        K = self.K
        F = cache["F"]
        F_tilde = cache["F_tilde"]
        Ft_opp = cache["Ft_opp"]
        lam_c = cache["lam_c"]
        z = cache["z"]
        p0 = cache["p0"]
        boost = cache["boost"]
        D = cache["D"]
        p = cache["p"]

        # Readout gradients
        d_readout_w = dy_hat @ cache["p_sum_tf"]
        d_readout_b = np.array(np.sum(dy_hat), dtype=float)
        d_w_syn_opp = np.array(float(dy_hat @ cache["syn_sat"]), dtype=float)

        w2 = np.concatenate([self.readout_w, self.readout_w])[None, :, None]
        dp = dy_hat[:, None, None] * w2 * np.ones_like(z)
        if dp_extra is not None:
            dp = dp + dp_extra

        dFt = np.zeros_like(F_tilde)
        dFt_opp = np.zeros_like(Ft_opp)

        # Backprop through saturating opposite-groove synergy: w_syn_opp * tanh(gamma * syn_raw)
        dsyn_sat = dy_hat * float(self.w_syn_opp)
        dtanh = dsyn_sat * (1.0 - cache["syn_sat"] ** 2)
        d_raw_syn_gain = np.array(float(dtanh @ cache["syn_raw"]) * float(_softplus_grad(self.raw_syn_gain)), dtype=float)
        dsyn_raw = dtanh * cache["gamma"]  # [B]

        O_p01 = cache["O_p01"]
        dO_p01 = np.empty_like(O_p01)
        dO_p01[:, 0, :] = dsyn_raw[:, None] * O_p01[:, 1, :]
        dO_p01[:, 1, :] = dsyn_raw[:, None] * O_p01[:, 0, :]
        dp_syn, dFt_opp_syn = _splat_backward(dO_p01, p, Ft_opp)
        dp += dp_syn - 2.0 * dsyn_raw[:, None, None] * p * cache["F01_self"][None, :, None]
        dFt_opp += dFt_opp_syn
        dF01_s = -np.einsum("b,bul->u", dsyn_raw, p * p)
        dFt_opp[:, 0, :] += dF01_s[:, None] * Ft_opp[:, 1, :]
        dFt_opp[:, 1, :] += dF01_s[:, None] * Ft_opp[:, 0, :]

        # Backprop through p = z_eff / (1 + z_eff + Z_comp)
        dz_eff = dp * (1.0 - p) / D
        dZ_comp = -dp * p / D

        # Backprop through z_eff = z * exp(clip(w_opp_boost * tanh(E_opp), -8, 8))
        dz = dz_eff * boost
        dboost = dz_eff * z
        u_boost = cache["u_boost"]
        g_opp = cache["g_opp"]
        du_boost = dboost * boost * ((u_boost > -8.0) & (u_boost < 8.0))
        d_w_opp_boost = np.array(float(np.sum(du_boost * g_opp)), dtype=float)
        dE_opp = du_boost * float(self.w_opp_boost) * (1.0 - g_opp * g_opp)

        # Backprop through E_opp = _correlate_forward(O_p0_swap, Ft_opp) - p0 * S_opp_self
        dp0 = dE_opp * (-cache["S_opp_self"][None, :, None])
        dS_opp_self = np.sum(dE_opp * (-p0), axis=(0, 2))  # [2K]
        dO_p0_swap, dFt_opp_corr = _correlate_backward(dE_opp, cache["O_p0_swap"], Ft_opp)
        dO_p0 = dO_p0_swap[:, [1, 0], :]
        dp0_splat, dFt_opp_splat = _splat_backward(dO_p0, p0, Ft_opp)
        dp0 += dp0_splat
        dFt_opp += dFt_opp_corr + dFt_opp_splat
        dFt_opp[:, 0, :] += 2.0 * dS_opp_self[:, None] * Ft_opp[:, 1, :]
        dFt_opp[:, 1, :] += 2.0 * dS_opp_self[:, None] * Ft_opp[:, 0, :]
        # Through p0 = z / (1 + z): dp0/dz = 1 / (1 + z)^2 = (1 - p0)^2
        dz += dp0 * ((1.0 - p0) ** 2)

        # Backprop through Z_comp = _correlate_forward(lam_Oz, F_tilde) - z * S_self
        dz += dZ_comp * (-cache["S_self"][None, :, None])
        dS_self = np.sum(dZ_comp * (-z), axis=(0, 2))  # [2K]

        dlam_Oz, dFt_corr = _correlate_backward(dZ_comp, cache["lam_Oz"], F_tilde)
        dFt += dFt_corr

        # Backprop through lam_Oz = lam_c * Oz
        d_lam_c = np.einsum("bcl,bcl->c", dlam_Oz, cache["Oz"])
        dOz = lam_c[None, :, None] * dlam_Oz

        # Backprop through Oz = _splat_forward(z, F_tilde)
        dz_splat, dFt_splat = _splat_backward(dOz, z, F_tilde)
        dz += dz_splat
        dFt += dFt_splat

        # Backprop through S_self[u] = sum_{c,j} lam_c * F_tilde[u,c,j]^2
        dFt += 2.0 * dS_self[:, None, None] * cache["lam_Ft"]
        d_lam_c += np.einsum("u,ucj->c", dS_self, F_tilde * F_tilde)

        # Backprop through shell L2-normalization F_tilde -> F
        n_grv = cache["n_grv"][:, None, None]
        n_body = cache["n_body"][:, None, None]
        Ft_g = F_tilde[:, :N_GROOVE_CH, :]
        Ft_b = F_tilde[:, N_GROOVE_CH:, :]
        dFt_g = dFt[:, :N_GROOVE_CH, :]
        dFt_b = dFt[:, N_GROOVE_CH:, :]
        proj_g = np.sum(dFt_g * Ft_g, axis=(1, 2), keepdims=True)
        proj_b = np.sum(dFt_b * Ft_b, axis=(1, 2), keepdims=True)
        dF = np.empty_like(F)
        dF[:, :N_GROOVE_CH, :] = (dFt_g - proj_g * Ft_g) / n_grv
        dF[:, N_GROOVE_CH:, :] = (dFt_b - proj_b * Ft_b) / n_body

        # Backprop through Ft_opp = (F[:, :2, :] ** 2) / n_opp -> F[:, :2, :]
        n_opp = cache["n_opp"][:, None, None]
        proj_opp = np.sum(dFt_opp * Ft_opp, axis=(1, 2), keepdims=True)
        dF01_sq = (dFt_opp - proj_opp * Ft_opp) / n_opp
        dF[:, :2, :] += 2.0 * F[:, :2, :] * dF01_sq

        # Backprop through lam_c -> raw_clash
        d_lam4 = np.array([
            d_lam_c[0],
            d_lam_c[1],
            d_lam_c[2] + d_lam_c[3],
            np.sum(d_lam_c[4:]),
        ], dtype=float)
        d_raw_clash = d_lam4 * _softplus_grad(self.raw_clash)

        # Backprop through z = exp(clip(a, -25, 10))
        a = cache["a"]
        in_range = (a > -25.0) & (a < 10.0)
        da = dz * z * in_range
        d_aff_scale = np.sum(da[:, :K, :] * cache["a_raw"][:, :K, :] + da[:, K:, :] * cache["a_raw"][:, K:, :], axis=(0, 2))
        d_aff_bias = np.sum(da[:, :K, :] + da[:, K:, :], axis=(0, 2))

        grads = dict(
            raw_clash=d_raw_clash,
            w_opp_boost=d_w_opp_boost,
            w_syn_opp=d_w_syn_opp,
            raw_syn_gain=d_raw_syn_gain,
            aff_scale=d_aff_scale,
            aff_bias=d_aff_bias,
            readout_w=d_readout_w,
            readout_b=d_readout_b,
        )
        if train_footprints:
            fp_grads = render_kernels_backward(dF, cache["k_cache"])
            if train_footprints == "body_only":
                fp_grads.pop("groove_logits", None)
            grads.update(fp_grads)
        return grads

    def param_dict(self, include_footprints="all"):
        d = dict(
            raw_clash=self.raw_clash,
            w_opp_boost=self.w_opp_boost,
            w_syn_opp=self.w_syn_opp,
            raw_syn_gain=self.raw_syn_gain,
            aff_scale=self.aff_scale,
            aff_bias=self.aff_bias,
            readout_w=self.readout_w,
            readout_b=self.readout_b,
        )
        if include_footprints == "body_only":
            d.update(dict(
                body_d_min=self.body_d_min,
                body_d_max=self.body_d_max,
                phi_cos=self.phi_cos,
                phi_sin=self.phi_sin,
                logit_h=self.logit_h,
            ))
        elif include_footprints:
            d.update(dict(
                groove_logits=self.groove_logits,
                body_d_min=self.body_d_min,
                body_d_max=self.body_d_max,
                phi_cos=self.phi_cos,
                phi_sin=self.phi_sin,
                logit_h=self.logit_h,
            ))
        return d
