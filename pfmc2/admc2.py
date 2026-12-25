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
