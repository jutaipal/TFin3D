"""PFMC2 v0.4 / ADMC2: Denoised adjacent-dinucleotide extension (Rows 28-44) for PFMC2.

Strictly backward-compatible superset of PFMC2 v0.3 (27 rows):
  - Rows 1-27:  Identical to PFMC2 v0.3 (4xW PFM, 12 contact rows, Row 17 3D COM, provenance,
                Row 21 version='0.4', Rows 22-23 fit diagnostics, Row 24 steric envelope,
                Rows 25-27 groove/backbone occlusion).
  - Row 28:     Per-step dinucleotide mutual information MI_j in bits (W-1 tab-separated numbers;
                0.0 when tested and replaced by mononucleotide outer product; ND when untested).
  - Rows 29-44: Full rectangular 16 x (W-1) adjacent-dinucleotide matrix in canonical `motifscan`
                order (`first_base * 4 + second_base`: AA, AC, AG, AT, CA, CC, CG, CT, GA, GC,
                GG, GT, TA, TC, TG, TT). Non-significant steps are filled with the exact
                mononucleotide outer product P_j(a) * P_{j+1}(b) (zero PMI, zero overfitting);
                significant steps use mononucleotide-product Dirichlet shrinkage to preserve
                exact marginals while preventing rare-cell overfitting.

Pure NumPy / stdlib (zero SciPy or PyTorch dependency).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DINUC_ORDER: tuple[str, ...] = (
    'AA', 'AC', 'AG', 'AT',
    'CA', 'CC', 'CG', 'CT',
    'GA', 'GC', 'GG', 'GT',
    'TA', 'TC', 'TG', 'TT',
)
# Reverse-complement permutation index for 16 dinucleotides (first*4 + second):
# RC(a, b) = (3 - b, 3 - a) -> (3 - b)*4 + (3 - a)
DINUC_RC_PERM: np.ndarray = np.array(
    [(3 - (idx % 4)) * 4 + (3 - (idx // 4)) for idx in range(16)],
    dtype=np.int64,
)


def chi2_sf_df9(g_stat: float) -> float:
    """Exact survival function P(chi2_9 >= g_stat) via regularized incomplete gamma Q(9/2, g/2)."""
    if g_stat <= 0.0:
        return 1.0
    x = 0.5 * float(g_stat)
    if x > 700.0:
        return 0.0
    sx = math.sqrt(x)
    ex = math.exp(-x)
    # Q(9/2, x) = erfc(sqrt(x)) + exp(-x) * sum_{m=0..3} x^(m + 1/2) / Gamma(m + 3/2)
    term = 0.0
    for m in range(4):
        term += (x ** (m + 0.5)) / math.gamma(m + 1.5)
    val = math.erfc(sx) + ex * term
    return float(min(1.0, max(0.0, val)))


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Return Benjamini-Hochberg FDR-adjusted q-values for 1D p-values."""
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    if n == 0:
        return p.copy()
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(n, dtype=np.float64)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = ranked[i] * n / (i + 1)
        prev = min(prev, val)
        q[order[i]] = min(1.0, prev)
    return q


def _normalize_mono(counts: np.ndarray, pseudocount: float = 0.0) -> np.ndarray:
    c = np.asarray(counts, dtype=np.float64) + pseudocount
    return c / np.maximum(c.sum(axis=0, keepdims=True), 1e-12)


def _step_mi_bits(joint_4x4: np.ndarray) -> float:
    """Mutual information I(X_j; X_{j+1}) in bits for a normalized 4x4 joint probability matrix."""
    p = np.asarray(joint_4x4, dtype=np.float64)
    p = p / max(float(p.sum()), 1e-12)
    px = p.sum(axis=1, keepdims=True)
    py = p.sum(axis=0, keepdims=True)
    prod = px * py
    mask = (p > 1e-15) & (prod > 1e-15)
    return float(np.sum(p[mask] * np.log2(p[mask] / prod[mask])))


def _sinkhorn_to_marginals(
    weights_4x4: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    n_iter: int = 30,
) -> np.ndarray:
    """Iterative proportional fitting (Sinkhorn) so 4x4 joint matrix matches exact marginals px, py."""
    M = np.maximum(np.asarray(weights_4x4, dtype=np.float64), 1e-15).copy()
    px = np.maximum(np.asarray(px, dtype=np.float64), 1e-12)
    py = np.maximum(np.asarray(py, dtype=np.float64), 1e-12)
    px = px / px.sum()
    py = py / py.sum()
    for _ in range(n_iter):
        M *= (px / np.maximum(M.sum(axis=1), 1e-15))[:, None]
        M *= (py / np.maximum(M.sum(axis=0), 1e-15))[None, :]
    return M / max(float(M.sum()), 1e-15)


@dataclass(frozen=True)
class Admc2DinucBlock:
    """Rows 28-44 adjacent-dinucleotide block for .admc2 (PFMC2 v0.4)."""
    mi_bits: np.ndarray        # (W-1,) float64; 0.0 = gated/mononucleotide-filled, NaN = ND/untested
    dinuc_table: np.ndarray    # (16, W-1) float64; denoised dinucleotide counts/frequencies (NaN = ND)

    @property
    def n_steps(self) -> int:
        return int(self.mi_bits.shape[0])

    @property
    def active_steps(self) -> np.ndarray:
        return np.isfinite(self.mi_bits) & (self.mi_bits > 0.0)

    def dinuc_probs(self) -> np.ndarray:
        """Return (16, W-1) column-normalized dinucleotide probabilities."""
        t = np.asarray(self.dinuc_table, dtype=np.float64)
        col_sum = np.sum(t, axis=0, keepdims=True)
        return np.where(np.isfinite(col_sum) & (col_sum > 0.0), t / np.maximum(col_sum, 1e-12), np.nan)

    def to_rows28_44(self) -> list[str]:
        def _fmt(arr: np.ndarray, decimals: int = 4) -> str:
            fmt = f'{{:.{decimals}f}}'
            return '\t'.join('ND' if not np.isfinite(v) else fmt.format(float(v)) for v in arr)

        rows = [_fmt(self.mi_bits, decimals=4)]
        for r in range(16):
            rows.append(_fmt(self.dinuc_table[r], decimals=4))
        return rows

    @classmethod
    def from_rows28_44(cls, lines: list[str], width: int) -> Admc2DinucBlock | None:
        if len(lines) < 17 or width < 2:
            return None
        n_steps = width - 1

        def _parse(line: str) -> np.ndarray:
            toks = line.strip().split('\t')
            out = np.full(n_steps, np.nan, dtype=np.float64)
            for j, tok in enumerate(toks[:n_steps]):
                if tok != 'ND':
                    out[j] = float(tok)
            return out

        mi = _parse(lines[0])
        table = np.vstack([_parse(lines[1 + r]) for r in range(16)])
        return cls(mi_bits=mi, dinuc_table=table)


def fit_denoised_dinuc_from_counts(
    mono_counts: np.ndarray,
    raw_dinuc_counts: np.ndarray,
    fdr_alpha: float = 1e-3,
    min_mi_bits: float = 0.04,
    prior_alpha: float = 15.0,
    effective_n_scale: float = 1.0,
    unfiltered: bool = False,
) -> tuple[Admc2DinucBlock, dict]:
    """Fit noise-filtered ADMC2 dinucleotide block from observed mononucleotide & dinucleotide counts.

    - Dual step-level gate: G-test BH-FDR <= fdr_alpha AND MI_j >= min_mi_bits.
    - Non-significant steps are filled with the exact mononucleotide outer product N_j * P_j(a) * P_{j+1}(b)
      (so PMI == 0 identically and zero extra parameters are spent on independent steps).
    - Significant steps apply mononucleotide-product Dirichlet shrinkage:
        P_tilde(a, b) = (N_obs(a, b) + prior_alpha * P_j(a) * P_{j+1}(b)) / (N_j + prior_alpha)
      preserving exact mononucleotide marginals P_j and P_{j+1} while preventing rare-cell overfitting.
    """
    mono = np.asarray(mono_counts, dtype=np.float64)
    raw = np.asarray(raw_dinuc_counts, dtype=np.float64)
    W = mono.shape[1]
    n_steps = W - 1
    if raw.shape != (16, n_steps):
        raise ValueError(f'Expected raw_dinuc_counts shape (16, {n_steps}), got {raw.shape}')

    mono_p = _normalize_mono(mono, pseudocount=0.0)
    raw_mi = np.zeros(n_steps, dtype=np.float64)
    pvals = np.ones(n_steps, dtype=np.float64)
    col_ns = np.sum(raw, axis=0)

    for j in range(n_steps):
        N_j = float(col_ns[j])
        if N_j <= 0.0:
            continue
        p_obs = (raw[:, j] / N_j).reshape(4, 4)
        mi_j = _step_mi_bits(p_obs)
        raw_mi[j] = mi_j
        # Exact G-statistic = 2 * N_eff * ln(2) * MI_bits ~ chi2_9 under independence
        g_stat = 2.0 * (N_j * effective_n_scale) * math.log(2.0) * mi_j
        pvals[j] = chi2_sf_df9(g_stat)

    qvals = benjamini_hochberg(pvals)
    mi_out = np.zeros(n_steps, dtype=np.float64)
    dinuc_out = np.zeros((16, n_steps), dtype=np.float64)

    for j in range(n_steps):
        N_j = float(col_ns[j]) if col_ns[j] > 0.0 else float(np.sum(mono[:, j]))
        # Exact independent outer product from mononucleotides
        outer = np.outer(mono_p[:, j], mono_p[:, j + 1])  # (4, 4)
        is_sig = unfiltered or (qvals[j] <= fdr_alpha and raw_mi[j] >= min_mi_bits)
        if not is_sig:
            mi_out[j] = 0.0
            dinuc_out[:, j] = N_j * outer.ravel()
        else:
            if unfiltered:
                p_shrunk = ((raw[:, j] + 0.25 * outer.ravel()) / (N_j + 0.25)).reshape(4, 4)
            else:
                # Mononucleotide-product Dirichlet shrinkage + exact IPF marginal match
                p_raw_shrunk = ((raw[:, j] + prior_alpha * outer.ravel()) / (N_j + prior_alpha)).reshape(4, 4)
                p_shrunk = _sinkhorn_to_marginals(p_raw_shrunk, mono_p[:, j], mono_p[:, j + 1])
            mi_out[j] = _step_mi_bits(p_shrunk)
            dinuc_out[:, j] = N_j * p_shrunk.ravel()

    diag = dict(
        raw_mi_bits=raw_mi.tolist(),
        pvals=pvals.tolist(),
        qvals=qvals.tolist(),
        active_steps=[int(j + 1) for j in range(n_steps) if mi_out[j] > 0.0],
    )
    return Admc2DinucBlock(mi_bits=mi_out, dinuc_table=dinuc_out), diag


def fit_denoised_dinuc_from_energy_residuals(
    mono_probs: np.ndarray,
    dd_energy: np.ndarray,
    dd_se: np.ndarray | None = None,
    beta_scale: float = 5.0,
    z_min: float = 3.5,
    min_mi_bits: float = 0.04,
    min_max_dd: float = 0.08,
    prior_alpha: float = 15.0,
    n_scale: float = 1000.0,
    unfiltered: bool = False,
) -> tuple[Admc2DinucBlock, dict]:
    """Fit denoised ADMC2 dinucleotide block from CNN adjacent 2-bp double-mutant ISM residuals.

    Args:
      mono_probs: (4, W) normalized mononucleotide probabilities.
      dd_energy:  (16, W-1) mean double-mutant epistasis E[f(a,b) - f(a) - f(b) + f(cons)] across backgrounds.
      dd_se:      optional (16, W-1) standard error across independent backgrounds for z-score gating.
      beta_scale: Boltzmann conversion factor from CNN activity epistasis to log-odds coupling.
    """
    mp = _normalize_mono(mono_probs, pseudocount=0.0)
    W = mp.shape[1]
    n_steps = W - 1
    dd = np.asarray(dd_energy, dtype=np.float64)
    if dd.shape != (16, n_steps):
        raise ValueError(f'Expected dd_energy shape (16, {n_steps}), got {dd.shape}')

    mi_out = np.zeros(n_steps, dtype=np.float64)
    dinuc_out = np.zeros((16, n_steps), dtype=np.float64)
    raw_mi = np.zeros(n_steps, dtype=np.float64)
    max_z = np.zeros(n_steps, dtype=np.float64)
    max_abs_dd = np.zeros(n_steps, dtype=np.float64)

    for j in range(n_steps):
        outer = np.outer(mp[:, j], mp[:, j + 1])  # (4, 4)
        e_mat = dd[:, j].reshape(4, 4)
        # Center double-mutant interaction so marginal-preserving Sinkhorn yields exact Boltzmann coupling
        w_mat = outer * np.exp(np.clip(beta_scale * e_mat, -6.0, 6.0))
        p_cand = _sinkhorn_to_marginals(w_mat, mp[:, j], mp[:, j + 1])
        mi_j = _step_mi_bits(p_cand)
        raw_mi[j] = mi_j
        # Weight absolute epistasis by marginal support so impossible zero-prob bases don't dominate noise
        support = outer >= 0.005
        m_dd = float(np.max(np.abs(e_mat[support]))) if np.any(support) else float(np.max(np.abs(e_mat)))
        max_abs_dd[j] = m_dd
        if dd_se is not None:
            se_mat = np.maximum(dd_se[:, j].reshape(4, 4), 1e-4)
            z_mat = np.abs(e_mat) / se_mat
            z_val = float(np.max(z_mat[support])) if np.any(support) else float(np.max(z_mat))
        else:
            z_val = float('inf')
        max_z[j] = z_val

        is_sig = unfiltered or (z_val >= z_min and mi_j >= min_mi_bits and m_dd >= min_max_dd)
        if not is_sig:
            mi_out[j] = 0.0
            dinuc_out[:, j] = n_scale * outer.ravel()
        else:
            if unfiltered:
                p_final = p_cand
            else:
                # Shrink slightly toward mononucleotide product to regularize rare dinucleotides
                lam = n_scale / (n_scale + prior_alpha)
                p_final = _sinkhorn_to_marginals(lam * p_cand + (1.0 - lam) * outer, mp[:, j], mp[:, j + 1])
            mi_out[j] = _step_mi_bits(p_final)
            dinuc_out[:, j] = n_scale * p_final.ravel()

    diag = dict(
        raw_mi_bits=raw_mi.tolist(),
        max_z=max_z.tolist(),
        max_abs_dd=max_abs_dd.tolist(),
        active_steps=[int(j + 1) for j in range(n_steps) if mi_out[j] > 0.0],
    )
    return Admc2DinucBlock(mi_bits=mi_out, dinuc_table=dinuc_out), diag


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-xc))


def fit_denoised_dinuc_from_boltzmann_ism(
    mono_probs: np.ndarray,
    y_2bp_bg: np.ndarray,
    y0: float = 0.0,
    amp: float | None = None,
    beta_scale: float = 1.5,
    l2_mono: float = 1e-3,
    l2_dinuc: float = 1e-2,
    min_occ_resid: float = 0.06,
    z_min: float = 4.0,
    min_mi_bits: float = 0.05,
    prior_alpha: float = 15.0,
    n_scale: float = 1000.0,
    unfiltered: bool = False,
) -> tuple[Admc2DinucBlock, dict]:
    """Fit denoised ADMC2 dinucleotides from 2-bp ISM via ProBound-style free-energy Boltzmann link.

    Following ProBound's additive-plus-dinucleotide free-energy parameterization with L2 regularization
    (Rube et al., Nature Biotechnology 2022, DOI 10.1038/s41587-022-01307-0), models each step's
    4x4 double-mutant activities through a saturating Boltzmann occupancy link:
        y_hat(a, b) = y0 + amp * sigmoid(mu + u_a + v_b + delta_{a,b})
    First fits the strictly additive null (delta = 0) via damped Gauss-Newton; any independent step
    — even near occupancy saturation — has near-zero additive-null occupancy residual. Then fits
    L2-regularized zero-sum dinucleotide free-energy couplings delta_{a,b} (preventing logit blow-up
    at near-zero binding) and applies the ADMC2 dual gate + marginal-preserving Sinkhorn projection.

    Args:
      mono_probs: (4, W) mononucleotide probabilities.
      y_2bp_bg:   (W-1, 4, 4, n_bg) 2-bp double-mutant predictions across neutral backgrounds
                  (or (W-1, 4, 4) mean predictions when background replicates are unavailable).
      y0:         background baseline activity.
      amp:        optional single-site saturation ceiling (estimated automatically if None).
    """
    mp = _normalize_mono(mono_probs, pseudocount=0.0)
    W = mp.shape[1]
    n_steps = W - 1
    arr = np.asarray(y_2bp_bg, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[:, :, :, None]
    if arr.shape[:3] != (n_steps, 4, 4):
        raise ValueError(f'Expected y_2bp_bg shape ({n_steps}, 4, 4, n_bg), got {arr.shape}')

    n_bg = arr.shape[3]
    y_means = arr.mean(axis=3)  # (n_steps, 4, 4)
    if amp is None:
        y_hi = max(float(np.max(y_means)), y0 + 0.15)
        amp_val = max((y_hi - y0) / 0.96, 0.15)
    else:
        amp_val = max(float(amp), 1e-4)

    # Zero-sum basis for 4-vector u, v (4x3) and 9-d double-centered interaction delta (16x9)
    B = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, -1.0, -1.0],
    ], dtype=np.float64)
    X_add = np.zeros((16, 7), dtype=np.float64)
    X_add[:, 0] = 1.0
    for a in range(4):
        for b in range(4):
            idx = a * 4 + b
            X_add[idx, 1:4] = B[a]
            X_add[idx, 4:7] = B[b]
    D_basis = np.kron(B, B)  # (16, 9)
    X_full = np.hstack([X_add, D_basis])  # (16, 16)
    reg_add = np.array([0.0, l2_mono, l2_mono, l2_mono, l2_mono, l2_mono, l2_mono], dtype=np.float64)
    reg_full = np.concatenate([reg_add, np.full(9, l2_dinuc, dtype=np.float64)])

    mi_out = np.zeros(n_steps, dtype=np.float64)
    dinuc_out = np.zeros((16, n_steps), dtype=np.float64)
    raw_mi = np.zeros(n_steps, dtype=np.float64)
    max_resid = np.zeros(n_steps, dtype=np.float64)
    max_z = np.zeros(n_steps, dtype=np.float64)

    for j in range(n_steps):
        y_mat = y_means[j]
        y_vec = (y_mat.ravel() - y0) / amp_val
        p_init = np.clip(y_vec, 1e-4, 1.0 - 1e-4).reshape(4, 4)
        eta0 = np.log(p_init / (1.0 - p_init))
        mu0 = float(np.mean(eta0))
        theta = np.concatenate([[mu0], (eta0.mean(axis=1) - mu0)[:3], (eta0.mean(axis=0) - mu0)[:3]])

        # 1. Fit additive-null free-energy model (7 params)
        for _ in range(15):
            p = _sigmoid_np(X_add @ theta)
            r = p - y_vec
            J = X_add * (p * (1.0 - p))[:, None]
            H = J.T @ J + np.diag(reg_add + 1e-4)
            g = J.T @ r + reg_add * theta
            step = np.linalg.solve(H, g)
            if np.linalg.norm(step) < 1e-6:
                break
            loss0 = 0.5 * float(np.dot(r, r) + np.dot(reg_add * theta, theta))
            alpha = 1.0
            for _ls in range(6):
                th_try = theta - alpha * step
                r_try = _sigmoid_np(X_add @ th_try) - y_vec
                if 0.5 * float(np.dot(r_try, r_try) + np.dot(reg_add * th_try, th_try)) <= loss0 + 1e-12:
                    theta = th_try
                    break
                alpha *= 0.5

        y_add = y0 + amp_val * _sigmoid_np((X_add @ theta).reshape(4, 4))
        occ_resid = y_mat - y_add

        if n_bg >= 2:
            y_bg_c = arr[j] - arr[j].mean(axis=(0, 1), keepdims=True) + y_mat.mean()
            y_se = y_bg_c.std(axis=2, ddof=1) / math.sqrt(n_bg)
            z_mat = np.abs(occ_resid) / np.maximum(y_se, 5e-3)
        else:
            z_mat = np.full((4, 4), float('inf'), dtype=np.float64)

        # 2. Fit L2-regularized zero-sum dinucleotide free-energy coupling delta (9 params)
        params = np.concatenate([theta, np.zeros(9, dtype=np.float64)])
        for _ in range(18):
            p = _sigmoid_np(X_full @ params)
            r = p - y_vec
            J = X_full * (p * (1.0 - p))[:, None]
            H = J.T @ J + np.diag(reg_full + 1e-4)
            g = J.T @ r + reg_full * params
            step = np.linalg.solve(H, g)
            if np.linalg.norm(step) < 1e-6:
                break
            loss0 = 0.5 * float(np.dot(r, r) + np.dot(reg_full * params, params))
            alpha = 1.0
            for _ls in range(6):
                p_try = params - alpha * step
                r_try = _sigmoid_np(X_full @ p_try) - y_vec
                if 0.5 * float(np.dot(r_try, r_try) + np.dot(reg_full * p_try, p_try)) <= loss0 + 1e-12:
                    params = p_try
                    break
                alpha *= 0.5

        delta_e = (D_basis @ params[7:]).reshape(4, 4)
        outer = np.outer(mp[:, j], mp[:, j + 1])
        w_mat = outer * np.exp(np.clip(beta_scale * delta_e, -6.0, 6.0))
        p_cand = _sinkhorn_to_marginals(w_mat, mp[:, j], mp[:, j + 1])
        mi_j = _step_mi_bits(p_cand)
        raw_mi[j] = mi_j

        support = outer >= 0.005
        m_res = float(np.max(np.abs(occ_resid[support]))) if np.any(support) else float(np.max(np.abs(occ_resid)))
        z_val = float(np.max(z_mat[support])) if np.any(support) else float(np.max(z_mat))
        max_resid[j] = m_res
        max_z[j] = z_val

        is_sig = unfiltered or (m_res >= min_occ_resid and z_val >= z_min and mi_j >= min_mi_bits)
        if not is_sig:
            mi_out[j] = 0.0
            dinuc_out[:, j] = n_scale * outer.ravel()
        else:
            if unfiltered:
                p_final = p_cand
            else:
                lam = n_scale / (n_scale + prior_alpha)
                p_final = _sinkhorn_to_marginals(lam * p_cand + (1.0 - lam) * outer, mp[:, j], mp[:, j + 1])
            mi_out[j] = _step_mi_bits(p_final)
            dinuc_out[:, j] = n_scale * p_final.ravel()

    diag = dict(
        raw_mi_bits=raw_mi.tolist(),
        max_occ_resid=max_resid.tolist(),
        max_z=max_z.tolist(),
        active_steps=[int(j + 1) for j in range(n_steps) if mi_out[j] > 0.0],
    )
    return Admc2DinucBlock(mi_bits=mi_out, dinuc_table=dinuc_out), diag


def compute_admc2_pmi_tables(
    mono_counts: np.ndarray,
    dinuc_block: Admc2DinucBlock | None = None,
    pseudocount: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (mono_log_odds (4, W), pmi_log2 (16, W-1)) for exact ADM log-odds scoring.

    For any step where dinuc_block matches the mononucleotide outer product (or is None),
    pmi_log2[:, j] == 0 identically, reducing exactly to mononucleotide PWM scoring.
    """
    mono_raw = np.asarray(mono_counts, dtype=np.float64)
    W = mono_raw.shape[1]
    # Mononucleotide probabilities with standard pseudocount
    mp = (mono_raw + pseudocount) / (mono_raw.sum(axis=0, keepdims=True) + 4.0 * pseudocount)
    mono_lo = np.log2(mp / 0.25)

    pmi = np.zeros((16, W - 1), dtype=np.float64)
    if dinuc_block is None:
        return mono_lo, pmi

    d_probs = dinuc_block.dinuc_probs()
    # Unsmoothed mono marginals matching dinuc_block normalization
    mp_raw = _normalize_mono(mono_raw, pseudocount=0.0)
    for j in range(W - 1):
        if not np.isfinite(dinuc_block.mi_bits[j]) or dinuc_block.mi_bits[j] <= 0.0:
            continue
        p_ab = d_probs[:, j].reshape(4, 4)
        if not np.all(np.isfinite(p_ab)):
            continue
        # Smooth both numerator and denominator consistently with mononucleotide-product prior
        outer = np.outer(mp[:, j], mp[:, j + 1])
        # Match p_ab to smoothed marginals mp so PMI is bounded and finite everywhere
        p_sm = _sinkhorn_to_marginals(0.98 * p_ab + 0.02 * outer, mp[:, j], mp[:, j + 1])
        ratio = np.maximum(p_sm, 1e-12) / np.maximum(outer, 1e-12)
        pmi[:, j] = np.log2(ratio).ravel()
    return mono_lo, pmi


def score_windows_admc2(
    seqs_idx: np.ndarray,
    mono_lo: np.ndarray,
    pmi_lo: np.ndarray,
    reverse_complement: bool = False,
) -> np.ndarray:
    """Score all sliding windows of length W in batch `seqs_idx` (N, L) under exact ADM log-odds."""
    W = mono_lo.shape[1]
    if reverse_complement:
        m_lo = mono_lo[::-1, ::-1]
        # Reverse step order (W-2 .. 0) and apply dinucleotide RC permutation
        p_lo = pmi_lo[DINUC_RC_PERM, ::-1]
    else:
        m_lo = mono_lo
        p_lo = pmi_lo

    N, L = seqs_idx.shape
    L_out = L - W + 1
    win = np.lib.stride_tricks.sliding_window_view(seqs_idx, W, axis=1)  # (N, L_out, W)
    # Mononucleotide sum: m_lo[base, col]
    cols = np.arange(W)[None, None, :]
    score = np.sum(m_lo[win, cols], axis=2)  # (N, L_out)

    # Add adjacent-dinucleotide PMI only on non-zero steps
    active_j = np.where(np.max(np.abs(p_lo), axis=0) > 1e-12)[0]
    if len(active_j) > 0:
        d_idx = win[:, :, active_j] * 4 + win[:, :, active_j + 1]  # (N, L_out, n_act)
        score = score + np.sum(p_lo[d_idx, active_j[None, None, :]], axis=2)
    return score


def sample_admc2_instance(
    mono_probs: np.ndarray,
    dinuc_block: Admc2DinucBlock | None,
    rng: np.random.Generator,
    sharpen: float = 1.0,
) -> np.ndarray:
    """Exact O(W) left-to-right first-order Markov sampler for an ADMC2 motif instance."""
    mp = _normalize_mono(mono_probs, pseudocount=0.0)
    W = mp.shape[1]
    out = np.zeros(W, dtype=np.int64)

    # Column 0
    p0 = mp[:, 0] ** sharpen
    p0 /= p0.sum()
    out[0] = int(rng.choice(4, p=p0))

    d_probs = dinuc_block.dinuc_probs() if dinuc_block is not None else None
    for j in range(W - 1):
        if dinuc_block is not None and np.isfinite(dinuc_block.mi_bits[j]) and dinuc_block.mi_bits[j] > 0.0:
            joint = d_probs[:, j].reshape(4, 4)
            row = joint[out[j], :]
            cond = row / max(float(row.sum()), 1e-12)
        else:
            cond = mp[:, j + 1]
        p_next = np.maximum(cond, 1e-9) ** sharpen
        p_next /= p_next.sum()
        out[j + 1] = int(rng.choice(4, p=p_next))
    return out


def _read_mono_and_dinuc(src_path: str | bytes) -> tuple[np.ndarray, Admc2DinucBlock | None]:
    """Read Rows 1-4 mononucleotide counts and optional Rows 28-44 dinucleotide block from .admc2 or .pfmc2."""
    from pathlib import Path

    lines = [ln.rstrip('\r\n') for ln in Path(src_path).read_text().splitlines() if ln.strip()]
    if len(lines) < 4:
        raise ValueError(f'{src_path}: expected >=4 rows, got {len(lines)}')
    mono = np.array([[float(x) for x in lines[r].split('\t')] for r in range(4)], dtype=np.float64)
    w = mono.shape[1]
    dinuc = Admc2DinucBlock.from_rows28_44(lines[27:44], w) if len(lines) >= 44 else None
    return mono, dinuc


def admc2_to_pfm(
    src_path: str | bytes,
    dst_path: str | bytes | None = None,
    normalize: bool = False,
) -> np.ndarray:
    """Convert an .admc2 (or .pfmc2) file to a standard 4-row tab-separated .pfm matrix.

    Returns the (4, W) array (raw counts by default, or column probabilities if `normalize=True`)
    and writes it to `dst_path` when supplied. Compatible with `tss_motif.read_pfm` and legacy tools.
    """
    from pathlib import Path

    mono, _ = _read_mono_and_dinuc(src_path)
    out = _normalize_mono(mono, pseudocount=0.0) if normalize else mono
    if dst_path is not None:
        fmt = (lambda v: f'{v:.6f}') if normalize else (lambda v: f'{v:g}')
        text = '\n'.join('\t'.join(fmt(float(x)) for x in row) for row in out) + '\n'
        Path(dst_path).write_text(text)
    return out


def admc2_to_adm(
    src_path: str | bytes,
    dst_path: str | bytes | None = None,
    decimals: int = 3,
) -> dict[str, np.ndarray]:
    """Convert an .admc2 (or .pfmc2) file to MODER2 / motifscan `.adm` format (Toivonen et al. 2020).

    Produces `{"mono": (4, W), "trans": (16, W-1)}` where:
      - `mono[:, j]` is the base probability distribution P(X at j),
      - `trans[a*4 + b, j]` is the conditional transition probability P(Y=b at j+1 | X=a at j).
    For gated independent steps (or plain .pfmc2 inputs without Rows 28-44), `P(Y=b | X=a) = P(Y=b at j+1)`.
    When `dst_path` is provided, writes 16 `ADM_DI XY` rows followed by 4 `ADM_MONO_X` rows, directly
    readable by `tss_motif.read_adm`.
    """
    from pathlib import Path

    mono_counts, dinuc = _read_mono_and_dinuc(src_path)
    mono_p = _normalize_mono(mono_counts, pseudocount=0.0)
    W = mono_p.shape[1]
    if W < 2:
        raise ValueError(f'{src_path}: motif width must be >=2 for .adm conversion (got {W})')

    trans = np.zeros((16, W - 1), dtype=np.float64)
    d_probs = dinuc.dinuc_probs() if dinuc is not None else None
    for j in range(W - 1):
        use_dinuc = (
            dinuc is not None
            and np.isfinite(dinuc.mi_bits[j])
            and np.all(np.isfinite(d_probs[:, j]))
            and float(np.sum(d_probs[:, j])) > 0.0
        )
        if use_dinuc:
            joint = d_probs[:, j].reshape(4, 4)
            cond = np.zeros((4, 4), dtype=np.float64)
            for a in range(4):
                row_s = float(np.sum(joint[a, :]))
                if row_s > 1e-12:
                    cond[a, :] = joint[a, :] / row_s
                else:
                    cond[a, :] = mono_p[:, j + 1]
            trans[:, j] = cond.ravel()
        else:
            # Independent step fallback: P(Y=b at j+1 | X=a at j) = P(Y=b at j+1) for all a
            trans[:, j] = np.tile(mono_p[:, j + 1], 4)

    adm = {'mono': mono_p, 'trans': trans}
    if dst_path is not None:
        fmt = f'{{:.{decimals}f}}'
        lines = []
        for idx, pair in enumerate(DINUC_ORDER):
            vals = '\t'.join(fmt.format(float(x)) for x in trans[idx])
            lines.append(f'{vals}\tADM_DI\t{pair}')
        for idx, base in enumerate('ACGT'):
            vals = '\t'.join(fmt.format(float(x)) for x in mono_p[idx])
            lines.append(f'{vals}\tADM_MONO_{base}')
        Path(dst_path).write_text('\n'.join(lines) + '\n')
    return adm


if __name__ == '__main__':
    import argparse
    from pathlib import Path

    ap = argparse.ArgumentParser(description='Convert .admc2 (or .pfmc2) files to .pfm and/or MODER2/motifscan .adm')
    ap.add_argument('inputs', nargs='+', help='Input .admc2 or .pfmc2 file(s)')
    ap.add_argument('--to-pfm', default=None, help='Output .pfm path (single input only)')
    ap.add_argument('--to-adm', default=None, help='Output .adm path (single input only)')
    ap.add_argument('--pfm', action='store_true', help='Write <stem>.pfm next to each input (or in --out-dir)')
    ap.add_argument('--adm', action='store_true', help='Write <stem>.adm next to each input (or in --out-dir)')
    ap.add_argument('--out-dir', default=None, help='Optional output directory for --pfm / --adm')
    ap.add_argument('--normalize-pfm', action='store_true', help='Normalize .pfm columns to probabilities')
    ap.add_argument('--decimals', type=int, default=3, help='Decimal places for .adm output (default: 3, MODER2)')
    args = ap.parse_args()

    if len(args.inputs) > 1 and (args.to_pfm or args.to_adm):
        ap.error('--to-pfm and --to-adm accept only a single input file; use --pfm / --adm for multiple files')
    if not (args.to_pfm or args.to_adm or args.pfm or args.adm):
        args.pfm = True
        args.adm = True

    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    for src in args.inputs:
        p = Path(src)
        if args.to_pfm or args.pfm:
            dst_pfm = Path(args.to_pfm) if args.to_pfm else ((out_dir or p.parent) / f'{p.stem}.pfm')
            admc2_to_pfm(p, dst_pfm, normalize=args.normalize_pfm)
            print(f'Wrote {dst_pfm}')
        if args.to_adm or args.adm:
            dst_adm = Path(args.to_adm) if args.to_adm else ((out_dir or p.parent) / f'{p.stem}.adm')
            admc2_to_adm(p, dst_adm, decimals=args.decimals)
            print(f'Wrote {dst_adm}')

