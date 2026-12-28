#!/usr/bin/env python3
"""Multi-Probe 3D Chromatin Diffusion & Pore-Size Burial Detector for Fiber-seq.

Biophysical Motivation
----------------------
A single high-dose small methyltransferase (e.g., Hia5, hydrodynamic radius R ~ 2.6 nm) cannot
uniquely separate **1D DNA openness / enzymatic dose saturation** from **3D chromatin pore-size
exclusion** (diffusive burial inside dense chromatin microdomains or large chromosomes):

  - Under first-order catalytic survival kinetics (`cloglog` law), the probability that a valid
    A/T base `i` in canonical `k`-mer context `c_i` is methylated by enzyme probe `e` is:

        P(m_i = 1 | c_i, x, e) = 1 - exp( -Lambda_e(x) * kappa_e(c_i) )

    where `kappa_e(c_i)` is probe `e`'s normalized sequence-context catalytic rate (median = 1
    in open DNA), and `Lambda_e(x)` is the k-mer-debiased local methylation hazard:

        Lambda_e(x) = D_e * tau_open(x) * exp( -R_e / xi(x) )

    with global enzyme dose `D_e = k_cat * [E_e] * t_e`, 1D local open-DNA exposure `tau_open(x)`,
    enzyme hydrodynamic radius `R_e` (nm), and local 3D chromatin mesh / pore size `xi(x)` (nm).

  - **Why naive linker waves dampen similarly at lower dose OR larger enzyme size:**
    Lowering `D_e` shifts linkers out of `1 - exp(-Lambda)` saturation and reduces raw `P(m6A | A)`
    everywhere, visually mimicking a larger probe. However, in **k-mer-debiased hazard space**:

    1. **Dose-Linearity Control (Small-Low vs. Small-High, same radius `R_small`):**
       Size-exclusion `exp(-R_small / xi(x))` cancels identically:

           Lambda_SL(x) / Lambda_SH(x) = D_SL / D_SH = const   for all x

       Deviations from unity slope in `log Lambda_SL` vs `log Lambda_SH` isolate saturation or
       reaction-time artifacts cleanly from 3D size exclusion.

    2. **3D Pore-Size Burial Index (Large-MW vs. Dose-Matched Small-Low, `R_large > R_small`):**
       Normalizing each probe to an open reference baseline `Lambda_bar_e`:

           B(x) = -ln[ (Lambda_L(x) / Lambda_bar_L) / (Lambda_SL(x) / Lambda_bar_SL) ]
                = (R_L - R_S) * ( 1/xi(x) - 1/xi_ref )

       - `B(x) == 0`: identical response to large and small probes -> NO 3D size-exclusion burial.
       - `B(x) >  0`: large probe is selectively excluded -> TRUE 3D chromatin burial, yielding
         effective pore contraction `Delta(1/xi) = B(x) / (R_L - R_S)` (nm^-1) and, relative to
         an exposed surface (`xi_ref >> R_L`), absolute pore size `xi(x) ~ (R_L - R_S) / B(x)` (nm).
       - `B(x) <  0`: locus is MORE surface-exposed than the baseline (e.g., microdomain surface).

    3. **2D `(Linker Width, Hazard/Burial)` Decomposition & Single-Molecule Oriented Linker Waves:**
       Separates 1D linker width (bp) from methylation depth `Lambda` and 3D burial `B`, avoiding
       ensemble-averaging wave dampening and linker-length confounding.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from scipy import stats

from fiberseq_hsmm import FiberSeqHSMM
from fiberseq_kmer_bg import EPS_P, FiberSeqKmerBackground, kmer7_parent5_map, kmer_indices_from_seq_u8
from fiberseq_mask_miner import decode_2state_kmer_masks

BASE_MAP = np.full(256, 4, dtype=np.uint8)
BASE_MAP[ord("A")] = BASE_MAP[ord("a")] = 0
BASE_MAP[ord("C")] = BASE_MAP[ord("c")] = 1
BASE_MAP[ord("G")] = BASE_MAP[ord("g")] = 2
BASE_MAP[ord("T")] = BASE_MAP[ord("t")] = 3


def seq_str_to_u8(seq: str) -> np.ndarray:
    """Convert ASCII DNA string to `uint8` (`0=A, 1=C, 2=G, 3=T, 4=N`)."""
    return BASE_MAP[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]


@dataclass
class KmerHazardModel:
    """Enzyme-specific k-mer catalytic rate model `kappa(c)` normalized to median = 1.0."""

    k: int                           # 5 or 7
    p_open: np.ndarray               # [4^(k-1)] open-DNA m6A probability per canonical k-mer
    kappa: np.ndarray                # [4^(k-1)] relative catalytic hazard rate (median == 1.0)
    median_lambda: float             # baseline median catalytic hazard -ln(1 - p_open)
    label: str = "probe_kmer_hazard"

    @classmethod
    def from_p_open(cls, p_open: np.ndarray, *, k: int = 7, label: str = "probe_kmer_hazard") -> "KmerHazardModel":
        p = np.clip(np.asarray(p_open, dtype=np.float64), EPS_P, 1.0 - 1e-4)
        expected = 4 ** (k - 1)
        if len(p) != expected:
            raise ValueError(f"Expected {expected} rates for k={k}, got {len(p)}")
        lam = -np.log1p(-p)
        med = float(np.median(lam))
        if med <= 0.0:
            med = 1e-3
        kappa = np.clip(lam / med, 1e-4, 1e4)
        return cls(k=k, p_open=p, kappa=kappa, median_lambda=med, label=label)

    @classmethod
    def from_hsmm(cls, hsmm: FiberSeqHSMM, *, label: str | None = None) -> "KmerHazardModel":
        if hsmm.p7_open is not None:
            return cls.from_p_open(hsmm.p7_open, k=7, label=label or hsmm.label)
        return cls.from_p_open(hsmm.p5_open, k=5, label=label or hsmm.label)

    @classmethod
    def from_kmer_bg(cls, bg: FiberSeqKmerBackground, *, label: str | None = None) -> "KmerHazardModel":
        if getattr(bg, "p7_open", None) is not None:
            return cls.from_p_open(bg.p7_open, k=7, label=label or "kmer_bg_7")
        return cls.from_p_open(bg.p5_open, k=5, label=label or "kmer_bg_5")

    @classmethod
    def fit_unsupervised(
        cls,
        seq_u8: np.ndarray,
        m6a_u8: np.ndarray,
        *,
        open_mask: np.ndarray | None = None,
        k: int = 7,
        m6a_thresh: int = 200,
        alpha5: float = 10.0,
        alpha7: float = 25.0,
        label: str = "unsup_probe",
    ) -> "KmerHazardModel":
        """Fit enzyme-specific canonical 5-mer or hierarchical EB 7-mer rates directly from reads.

        If `open_mask` is omitted, uses all bases; if provided (recommended: open linkers/NDRs
        from a probe-specific 2-state segmentation), estimates open-DNA rates cleanly.
        """
        sq = np.asarray(seq_u8, dtype=np.uint8)
        m = np.asarray(m6a_u8)
        if sq.ndim == 1 and m.ndim == 2:
            sq_b = np.broadcast_to(sq[None, :], m.shape)
        else:
            sq_b = sq
        y = (m >= int(m6a_thresh)) if m.dtype != np.bool_ else m
        y_f = y.astype(np.float64)

        k5, v5 = kmer_indices_from_seq_u8(sq_b, k=5)
        if open_mask is not None:
            om = np.asarray(open_mask, dtype=bool)
            v5 = v5 & om
        cnt5 = np.bincount(k5[v5], minlength=256).astype(np.float64)
        pos5 = np.bincount(k5[v5], weights=y_f[v5], minlength=256).astype(np.float64)
        p_glob = float(pos5.sum() / max(cnt5.sum(), 1.0))
        p_glob = float(np.clip(p_glob, 1e-4, 0.99))
        p5 = (pos5 + alpha5 * p_glob) / (cnt5 + alpha5)
        p5 = np.clip(p5, EPS_P, 1.0 - 1e-4)

        if k == 5:
            return cls.from_p_open(p5, k=5, label=label)

        k7, v7 = kmer_indices_from_seq_u8(sq_b, k=7)
        if open_mask is not None:
            v7 = v7 & np.asarray(open_mask, dtype=bool)
        cnt7 = np.bincount(k7[v7], minlength=4096).astype(np.float64)
        pos7 = np.bincount(k7[v7], weights=y_f[v7], minlength=4096).astype(np.float64)
        parent5 = kmer7_parent5_map()
        p7 = (pos7 + alpha7 * p5[parent5]) / (cnt7 + alpha7)
        p7 = np.clip(p7, EPS_P, 1.0 - 1e-4)
        return cls.from_p_open(p7, k=7, label=label)

    def kappa_for_seq(self, seq_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(kappa_arr, valid_at)` for `seq_u8`."""
        k_idx, valid = kmer_indices_from_seq_u8(seq_u8, k=self.k)
        out = np.zeros(seq_u8.shape, dtype=np.float64)
        out[valid] = self.kappa[k_idx[valid]]
        return out, valid

    def save_npz(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            k=np.int32(self.k),
            p_open=self.p_open,
            kappa=self.kappa,
            median_lambda=np.float64(self.median_lambda),
            label=np.asarray(self.label),
        )

    @classmethod
    def load_npz(cls, path: str | Path) -> "KmerHazardModel":
        d = np.load(path, allow_pickle=False)
        return cls(
            k=int(d["k"]),
            p_open=np.asarray(d["p_open"], dtype=np.float64),
            kappa=np.asarray(d["kappa"], dtype=np.float64),
            median_lambda=float(d["median_lambda"]),
            label=str(d["label"]),
        )


@dataclass
class HazardEstimate:
    """Exact k-mer-debiased `cloglog` methylation hazard estimate for a locus or linker set."""

    lambda_hat: float          # k-mer-debiased hazard rate Lambda > 0
    log_lambda_hat: float      # ln(Lambda)
    log_lambda_se: float       # Fisher-information standard error on ln(Lambda)
    p_raw: float               # raw unadjusted m6A fraction on valid A/T
    p_expected_at_hat: float   # mean model-predicted P(m6A | c, Lambda_hat)
    n_at: int                  # number of valid A/T observations
    n_m6a: int                 # number of methylated A/T observations
    saturated: bool            # True if p_expected_at_hat > 0.96 or all sites methylated


def estimate_hazard_from_kappa(
    kappa_vals: np.ndarray,
    y_m6a: np.ndarray,
    *,
    prior_log_mean: float = -0.5,
    prior_log_sd: float = 3.5,
    max_iter: int = 25,
    sat_p_thresh: float = 0.96,
) -> HazardEstimate:
    """Solve exact MAP `cloglog` survival likelihood `P(y_i=1) = 1 - exp(-exp(theta) * kappa_i)`.

    Uses damped Newton-Raphson in `theta = ln(Lambda)` with a weak Gaussian prior
    `N(prior_log_mean, prior_log_sd^2)` so even zero-methylation or all-methylated small windows
    yield finite, well-calibrated estimates and exact Fisher-information standard errors.
    """
    kap = np.asarray(kappa_vals, dtype=np.float64).ravel()
    y = np.asarray(y_m6a, dtype=np.float64).ravel()
    n = int(len(kap))
    if n == 0:
        return HazardEstimate(
            lambda_hat=float("nan"),
            log_lambda_hat=float("nan"),
            log_lambda_se=float("inf"),
            p_raw=float("nan"),
            p_expected_at_hat=float("nan"),
            n_at=0,
            n_m6a=0,
            saturated=False,
        )

    n_pos = int(np.round(y.sum()))
    p_raw = float(y.mean())
    kap = np.clip(kap, 1e-6, 1e6)
    inv_v0 = 1.0 / max(prior_log_sd * prior_log_sd, 1e-6)

    # Smart initialization via moment match: sum(1 - exp(-lam*kap)) ~ n_pos
    p_init = float(np.clip((n_pos + 0.5) / (n + 1.0), 1e-4, 0.995))
    mean_kap = float(kap.mean())
    lam0 = max(-math.log1p(-p_init) / max(mean_kap, 1e-6), 1e-5)
    theta = float(np.clip(math.log(lam0), -10.0, 6.0))

    # Log-likelihood:
    #   ll(theta) = sum_i [ y_i * ln(1 - exp(-u_i)) - (1 - y_i) * u_i ] - 0.5 * inv_v0 * (theta - mu0)^2
    # where u_i = exp(theta) * kap_i.
    # Derivative wrt theta:
    #   g_i = y_i * u_i * exp(-u_i) / (1 - exp(-u_i)) - (1 - y_i) * u_i
    #       = u_i * (y_i / p_i - 1)   [exact, since (1-p_i)/p_i * y_i - (1-y_i) = y_i/p_i - 1!]
    # Expected Fisher information (always positive!):
    #   I_i = u_i^2 * (1 - p_i) / p_i
    def _logpost(th: float) -> float:
        u = np.exp(th) * kap
        # stable log(1 - exp(-u))
        expmu = np.exp(-np.minimum(u, 50.0))
        p = np.clip(1.0 - expmu, 1e-12, 1.0 - 1e-12)
        ll = float(np.sum(y * np.log(p) - (1.0 - y) * u))
        return ll - 0.5 * inv_v0 * (th - prior_log_mean) ** 2

    lp_cur = _logpost(theta)
    for _ in range(max_iter):
        u = np.exp(theta) * kap
        expmu = np.exp(-np.minimum(u, 50.0))
        p = np.clip(1.0 - expmu, 1e-12, 1.0 - 1e-12)
        grad = float(np.sum(u * (y / p - 1.0))) - inv_v0 * (theta - prior_log_mean)
        # Fisher scoring information (guaranteed >= inv_v0 > 0)
        info = float(np.sum((u * u) * expmu / p)) + inv_v0
        step = float(np.clip(grad / max(info, 1e-9), -2.0, 2.0))
        if abs(step) < 1e-7:
            break
        # Backtracking line search to ensure monotonic ascent
        alpha = 1.0
        while alpha > 1e-4:
            th_new = float(np.clip(theta + alpha * step, -12.0, 8.0))
            lp_new = _logpost(th_new)
            if lp_new >= lp_cur - 1e-12:
                theta = th_new
                lp_cur = lp_new
                break
            alpha *= 0.5
        else:
            break

    u_fin = np.exp(theta) * kap
    expmu_fin = np.exp(-np.minimum(u_fin, 50.0))
    p_fin = np.clip(1.0 - expmu_fin, 1e-12, 1.0 - 1e-12)
    info_fin = float(np.sum((u_fin * u_fin) * expmu_fin / p_fin)) + inv_v0
    se = float(1.0 / math.sqrt(max(info_fin, 1e-12)))
    p_exp = float(p_fin.mean())
    saturated = bool(p_exp >= sat_p_thresh or (n_pos == n and n >= 8))

    return HazardEstimate(
        lambda_hat=float(math.exp(theta)),
        log_lambda_hat=float(theta),
        log_lambda_se=se,
        p_raw=p_raw,
        p_expected_at_hat=p_exp,
        n_at=n,
        n_m6a=n_pos,
        saturated=saturated,
    )


def estimate_local_hazard(
    seq_u8: np.ndarray,
    m6a_u8: np.ndarray,
    kmer_model: KmerHazardModel,
    *,
    mask: np.ndarray | None = None,
    m6a_thresh: int = 200,
) -> HazardEstimate:
    """Compute exact k-mer-debiased hazard `Lambda` on `seq_u8` (`[L]` or `[N,L]`) and `m6a_u8` (`[N,L]`)."""
    sq = np.asarray(seq_u8, dtype=np.uint8)
    m = np.asarray(m6a_u8)
    if sq.ndim == 1 and m.ndim == 2:
        kap_1d, val_1d = kmer_model.kappa_for_seq(sq)
        kap = np.broadcast_to(kap_1d[None, :], m.shape)
        val = np.broadcast_to(val_1d[None, :], m.shape)
    else:
        kap, val = kmer_model.kappa_for_seq(sq)
    if mask is not None:
        val = val & np.asarray(mask, dtype=bool)
    y = (m >= int(m6a_thresh)) if m.dtype != np.bool_ else m
    return estimate_hazard_from_kappa(kap[val], y[val])


@dataclass
class DoseCalibrationReport:
    """Diagnostic testing whether Low-dose vs High-dose of the SAME small probe obeys linear scaling."""

    n_loci: int
    dose_ratio: float           # median(Lambda_low / Lambda_high)
    dose_ratio_ci95: list[float]
    log_slope_gamma: float      # slope of ln(Lambda_low) vs ln(Lambda_high); == 1.0 under linear kinetics
    log_slope_se: float
    log_slope_p_vs_1: float     # p-value testing H0: gamma == 1.0
    r2: float                   # R^2 in log-hazard space
    rms_log_residual: float     # RMS residual around pure constant dose scaling (nats)
    n_saturated_high: int       # loci flagged saturated in high-dose probe
    saturation_bias_detected: bool


def check_dose_linearity(
    haz_low: Sequence[HazardEstimate],
    haz_high: Sequence[HazardEstimate],
    *,
    min_at: int = 20,
) -> DoseCalibrationReport:
    """Verify whether Low-dose vs High-dose of the SAME small enzyme scales linearly in hazard space.

    Under pure dose reduction (identical hydrodynamic radius `R_small`), size exclusion cancels
    identically and `ln(Lambda_low) = ln(D_ratio) + 1.0 * ln(Lambda_high)`.
    """
    if len(haz_low) != len(haz_high):
        raise ValueError("haz_low and haz_high must have identical length")

    lx, ly, w = [], [], []
    n_sat = 0
    for hl, hh in zip(haz_low, haz_high):
        if hh.saturated:
            n_sat += 1
        if hl.n_at < min_at or hh.n_at < min_at:
            continue
        if not (np.isfinite(hl.log_lambda_hat) and np.isfinite(hh.log_lambda_hat)):
            continue
        lx.append(hh.log_lambda_hat)
        ly.append(hl.log_lambda_hat)
        var = hl.log_lambda_se ** 2 + hh.log_lambda_se ** 2 + 1e-6
        w.append(1.0 / var)

    lx_a = np.asarray(lx, dtype=np.float64)
    ly_a = np.asarray(ly, dtype=np.float64)
    w_a = np.asarray(w, dtype=np.float64)
    n = len(lx_a)
    if n < 3:
        return DoseCalibrationReport(
            n_loci=n,
            dose_ratio=float("nan"),
            dose_ratio_ci95=[float("nan"), float("nan")],
            log_slope_gamma=float("nan"),
            log_slope_se=float("nan"),
            log_slope_p_vs_1=float("nan"),
            r2=float("nan"),
            rms_log_residual=float("nan"),
            n_saturated_high=n_sat,
            saturation_bias_detected=False,
        )

    diff = ly_a - lx_a
    log_d = float(np.sum(w_a * diff) / np.sum(w_a))
    dose_ratio = float(math.exp(log_d))

    # Bootstrap CI for dose_ratio
    rng = np.random.default_rng(42)
    idx_b = rng.integers(0, n, size=(600, n))
    wb = w_a[idx_b]
    db = diff[idx_b]
    boot_d = np.exp(np.sum(wb * db, axis=1) / np.sum(wb, axis=1))
    ci_lo, ci_hi = [float(x) for x in np.percentile(boot_d, [2.5, 97.5])]

    # Weighted least squares: ly = a + gamma * lx
    sw = float(np.sum(w_a))
    mx = float(np.sum(w_a * lx_a) / sw)
    my = float(np.sum(w_a * ly_a) / sw)
    sxx = float(np.sum(w_a * (lx_a - mx) ** 2))
    sxy = float(np.sum(w_a * (lx_a - mx) * (ly_a - my)))
    if sxx <= 1e-12:
        gamma = float("nan")
        gamma_se = float("nan")
        p_vs_1 = float("nan")
        r2 = float("nan")
    else:
        gamma = sxy / sxx
        pred = my + gamma * (lx_a - mx)
        rss = float(np.sum(w_a * (ly_a - pred) ** 2))
        tss = float(np.sum(w_a * (ly_a - my) ** 2))
        r2 = float(max(0.0, 1.0 - rss / max(tss, 1e-12)))
        s2 = rss / max(n - 2, 1)
        gamma_se = float(math.sqrt(max(s2 / sxx, 1e-12)))
        t_stat = (gamma - 1.0) / max(gamma_se, 1e-12)
        p_vs_1 = float(2.0 * stats.t.sf(abs(t_stat), df=max(n - 2, 1)))

    rms_res = float(math.sqrt(np.mean((diff - log_d) ** 2)))
    sat_bias = bool(np.isfinite(p_vs_1) and p_vs_1 < 0.01 and abs(gamma - 1.0) > 0.12)

    return DoseCalibrationReport(
        n_loci=n,
        dose_ratio=dose_ratio,
        dose_ratio_ci95=[ci_lo, ci_hi],
        log_slope_gamma=float(gamma),
        log_slope_se=float(gamma_se),
        log_slope_p_vs_1=float(p_vs_1),
        r2=float(r2),
        rms_log_residual=rms_res,
        n_saturated_high=n_sat,
        saturation_bias_detected=sat_bias,
    )


@dataclass
class PoreBurialResult:
    """Dose-, 1D-openness-, and k-mer-canceled 3D Chromatin Pore-Size Burial output."""

    n_loci: int
    r_small_nm: float
    r_large_nm: float
    delta_r_nm: float
    ref_log_ratio: float            # ln(Lambda_bar_large / Lambda_bar_small) on reference baseline
    burial_B: np.ndarray            # [N] B(x) = -ln(Lambda_tilde_large / Lambda_tilde_small)
    burial_se: np.ndarray           # [N] analytical Fisher-information SE on B(x)
    burial_z: np.ndarray            # [N] z-score against B == 0
    burial_p: np.ndarray            # [N] two-sided p-value against B == 0
    delta_inv_xi_nm: np.ndarray     # [N] B(x) / (R_large - R_small) in nm^-1
    pore_size_xi_nm: np.ndarray     # [N] (R_large - R_small) / B(x) where B(x) > 0.05 else inf
    valid: np.ndarray               # [N] bool mask of well-powered loci


def estimate_pore_burial_index(
    haz_large: Sequence[HazardEstimate],
    haz_small_low: Sequence[HazardEstimate],
    *,
    r_small_nm: float = 2.6,
    r_large_nm: float = 5.5,
    ref_mask: np.ndarray | None = None,
    min_at: int = 20,
    exclude_saturated: bool = True,
) -> PoreBurialResult:
    """Compute exact 3D chromatin pore-size burial index `B(x)` across matched loci/linkers.

    `B(x) = -ln[ (Lambda_L(x) / Lambda_bar_L) / (Lambda_S(x) / Lambda_bar_S) ]`
          `= (R_L - R_S) * (1/xi(x) - 1/xi_ref)`.

    When `ref_mask` specifies open surface reference regions (e.g., accessible active NDRs or
    uncondensed control linkers where `xi_ref -> inf`), `pore_size_xi_nm = (R_L - R_S) / B(x)`
    recovers the absolute local chromatin mesh pore size `xi(x)` in nanometers.
    """
    n = len(haz_large)
    if len(haz_small_low) != n:
        raise ValueError("haz_large and haz_small_low must have identical length")
    delta_r = float(r_large_nm - r_small_nm)
    if delta_r <= 0.0:
        raise ValueError(f"r_large_nm ({r_large_nm}) must exceed r_small_nm ({r_small_nm})")

    ll_l = np.array([h.log_lambda_hat for h in haz_large], dtype=np.float64)
    ll_s = np.array([h.log_lambda_hat for h in haz_small_low], dtype=np.float64)
    se_l = np.array([h.log_lambda_se for h in haz_large], dtype=np.float64)
    se_s = np.array([h.log_lambda_se for h in haz_small_low], dtype=np.float64)
    valid = np.array(
        [
            (hl.n_at >= min_at and hs.n_at >= min_at and np.isfinite(hl.log_lambda_hat) and np.isfinite(hs.log_lambda_hat))
            and (not exclude_saturated or (not hl.saturated and not hs.saturated))
            for hl, hs in zip(haz_large, haz_small_low)
        ],
        dtype=bool,
    )

    raw_log_ratio = ll_l - ll_s
    if ref_mask is not None:
        rm = np.asarray(ref_mask, dtype=bool) & valid
        if not np.any(rm):
            rm = valid
    else:
        rm = valid

    if np.any(rm):
        w_ref = 1.0 / (se_l[rm] ** 2 + se_s[rm] ** 2 + 1e-6)
        ref_log_ratio = float(np.sum(w_ref * raw_log_ratio[rm]) / np.sum(w_ref))
    else:
        ref_log_ratio = 0.0

    burial_B = -(raw_log_ratio - ref_log_ratio)
    burial_se = np.sqrt(se_l ** 2 + se_s ** 2)
    burial_z = np.where(valid & (burial_se > 0), burial_B / np.maximum(burial_se, 1e-9), np.nan)
    burial_p = np.where(valid, 2.0 * stats.norm.sf(np.abs(np.nan_to_num(burial_z, nan=0.0))), np.nan)
    delta_inv_xi = burial_B / delta_r
    pore_xi = np.where(valid & (burial_B > 0.05), delta_r / np.maximum(burial_B, 1e-9), np.inf)

    burial_B = np.where(valid, burial_B, np.nan)
    delta_inv_xi = np.where(valid, delta_inv_xi, np.nan)

    return PoreBurialResult(
        n_loci=n,
        r_small_nm=float(r_small_nm),
        r_large_nm=float(r_large_nm),
        delta_r_nm=delta_r,
        ref_log_ratio=ref_log_ratio,
        burial_B=burial_B,
        burial_se=burial_se,
        burial_z=burial_z,
        burial_p=burial_p,
        delta_inv_xi_nm=delta_inv_xi,
        pore_size_xi_nm=pore_xi,
        valid=valid,
    )


@dataclass
class ChromosomeScalingReport:
    """Raw all-chromosome scaling fit (ZERO outlier exclusion)."""

    n_chromosomes: int
    chromosomes: list[str]
    lengths_mb: list[float]
    values: list[float]
    # Linear fit: value = a + b * log10(L_Mb)
    semilog_slope: float
    semilog_slope_ci95: list[float]
    semilog_r2: float
    semilog_p: float
    # Linear fit: value = a + b * L_Mb
    linear_slope_per_100mb: float
    linear_r2: float
    linear_p: float
    spearman_rho: float
    spearman_p: float
    # Power-law fit (when all values > 0): log(Y) = c + alpha * log(L_Mb)
    powerlaw_exponent_alpha: float | None
    powerlaw_alpha_ci95: list[float] | None
    powerlaw_r2: float | None
    powerlaw_p_vs_0: float | None
    powerlaw_p_vs_1: float | None
    ci95_includes_1: bool | None


def fit_chromosome_burial_scaling(
    chr_names: Sequence[str],
    chr_lengths_bp: Sequence[float],
    chr_values: Sequence[float],
    *,
    n_boot: int = 1000,
) -> ChromosomeScalingReport:
    """Fit chromosome-length scaling on ALL supplied chromosomes (zero outlier exclusion).

    Supports both signed burial indices `B_chr` (semi-log & linear regressions) and strictly
    positive accessibility / surface quantities `Y_chr > 0` (exact power-law exponent `alpha`
    tested against both `H0: alpha = 0` and `H0: alpha = 1`).
    """
    names = [str(c) for c in chr_names]
    L_mb = np.asarray(chr_lengths_bp, dtype=np.float64) / 1e6
    y = np.asarray(chr_values, dtype=np.float64)
    ok = np.isfinite(L_mb) & (L_mb > 0) & np.isfinite(y)
    names = [c for c, f in zip(names, ok) if f]
    L_mb = L_mb[ok]
    y = y[ok]
    n = len(y)
    if n < 3:
        raise ValueError(f"Need at least 3 chromosomes for scaling fit, got {n}")

    x_log10 = np.log10(L_mb)
    lr_semilog = stats.linregress(x_log10, y)
    lr_lin = stats.linregress(L_mb, y)
    rho, sp_p = stats.spearmanr(L_mb, y)

    rng = np.random.default_rng(123)
    idx_b = rng.integers(0, n, size=(n_boot, n))
    boot_sl = []
    for row in idx_b:
        if np.std(x_log10[row]) > 1e-12:
            boot_sl.append(stats.linregress(x_log10[row], y[row]).slope)
    semilog_ci = [float(v) for v in np.percentile(boot_sl, [2.5, 97.5])]

    # Power-law scaling if strictly positive (e.g., total open surface or hazard)
    alpha = None
    alpha_ci = None
    pl_r2 = None
    pl_p0 = None
    pl_p1 = None
    inc_1 = None
    if np.all(y > 0):
        lx = np.log(L_mb)
        ly = np.log(y)
        lr_pl = stats.linregress(lx, ly)
        alpha = float(lr_pl.slope)
        pl_r2 = float(lr_pl.rvalue ** 2)
        pl_p0 = float(lr_pl.pvalue)
        t_vs_1 = (alpha - 1.0) / max(float(lr_pl.stderr), 1e-12)
        pl_p1 = float(2.0 * stats.t.sf(abs(t_vs_1), df=max(n - 2, 1)))
        boot_a = []
        for row in idx_b:
            if np.std(lx[row]) > 1e-12:
                boot_a.append(stats.linregress(lx[row], ly[row]).slope)
        lo, hi = [float(v) for v in np.percentile(boot_a, [2.5, 97.5])]
        alpha_ci = [lo, hi]
        inc_1 = bool(lo <= 1.0 <= hi)

    return ChromosomeScalingReport(
        n_chromosomes=n,
        chromosomes=names,
        lengths_mb=[float(v) for v in L_mb],
        values=[float(v) for v in y],
        semilog_slope=float(lr_semilog.slope),
        semilog_slope_ci95=semilog_ci,
        semilog_r2=float(lr_semilog.rvalue ** 2),
        semilog_p=float(lr_semilog.pvalue),
        linear_slope_per_100mb=float(lr_lin.slope * 100.0),
        linear_r2=float(lr_lin.rvalue ** 2),
        linear_p=float(lr_lin.pvalue),
        spearman_rho=float(rho),
        spearman_p=float(sp_p),
        powerlaw_exponent_alpha=alpha,
        powerlaw_alpha_ci95=alpha_ci,
        powerlaw_r2=pl_r2,
        powerlaw_p_vs_0=pl_p0,
        powerlaw_p_vs_1=pl_p1,
        ci95_includes_1=inc_1,
    )


def decompose_linkers_2d(
    seq_u8: np.ndarray,
    m6a_u8: np.ndarray,
    hsmm: FiberSeqHSMM,
    kmer_model: KmerHazardModel,
    *,
    switch_pen: float = 2.5,
    min_width: int = 12,
    max_width: int = 2000,
    min_at: int = 4,
    m6a_thresh: int = 200,
    threads: int = 1,
) -> dict[str, np.ndarray]:
    """Extract all single-molecule open linkers & NDRs in 2D `(width_bp, Lambda, P_raw)` space.

    Uses zero-length-bias 2-state k-mer Viterbi decoding (`decode_2state_kmer_masks`) so linker
    boundaries are unbiased by sequence composition, then estimates each individual linker's
    exact k-mer-debiased hazard `Lambda` and raw `P(m6A | A)`.
    """
    sq = np.asarray(seq_u8, dtype=np.uint8)
    m = np.asarray(m6a_u8, dtype=np.uint8)
    if sq.ndim == 1:
        sq2 = np.broadcast_to(sq[None, :], m.shape)
        kap_1d, val_1d = kmer_model.kappa_for_seq(sq)
    else:
        sq2 = sq
        kap_1d = None
        val_1d = None

    dec = decode_2state_kmer_masks(sq2, m, hsmm, switch_pen=switch_pen, threads=threads)
    is_open = dec["state"] == 0
    y_all = m >= int(m6a_thresh)

    f_ids, starts, ends, widths, lams, log_ses, p_raws, n_ats = [], [], [], [], [], [], [], []
    N, L = m.shape
    for fi in range(N):
        op = is_open[fi]
        # Find contiguous True runs
        padded = np.empty(L + 2, dtype=np.int8)
        padded[0] = 0
        padded[1:-1] = op.astype(np.int8)
        padded[-1] = 0
        diff = np.diff(padded)
        rs = np.flatnonzero(diff == 1)
        re = np.flatnonzero(diff == -1)
        if len(rs) == 0:
            continue
        if kap_1d is None:
            kap_f, val_f = kmer_model.kappa_for_seq(sq2[fi])
        else:
            kap_f, val_f = kap_1d, val_1d
        yf = y_all[fi]
        for a, b in zip(rs, re):
            # Skip segments truncated at the read boundary
            if a == 0 or b == L:
                continue
            w = int(b - a)
            if w < min_width or w > max_width:
                continue
            vm = val_f[a:b]
            na = int(vm.sum())
            if na < min_at:
                continue
            est = estimate_hazard_from_kappa(kap_f[a:b][vm], yf[a:b][vm])
            f_ids.append(fi)
            starts.append(int(a))
            ends.append(int(b))
            widths.append(w)
            lams.append(est.lambda_hat)
            log_ses.append(est.log_lambda_se)
            p_raws.append(est.p_raw)
            n_ats.append(na)

    return {
        "fiber_idx": np.asarray(f_ids, dtype=np.int32),
        "start": np.asarray(starts, dtype=np.int32),
        "end": np.asarray(ends, dtype=np.int32),
        "width_bp": np.asarray(widths, dtype=np.int32),
        "lambda_hat": np.asarray(lams, dtype=np.float64),
        "log_lambda_se": np.asarray(log_ses, dtype=np.float64),
        "p_raw": np.asarray(p_raws, dtype=np.float64),
        "n_at": np.asarray(n_ats, dtype=np.int32),
    }


def compare_microdomain_burial(
    burial_a: np.ndarray,
    burial_b: np.ndarray,
    *,
    label_a: str = "group_a",
    label_b: str = "group_b",
    width_a: np.ndarray | None = None,
    width_b: np.ndarray | None = None,
    width_bins: Sequence[tuple[int, int]] = ((15, 35), (35, 60), (60, 100), (100, 250), (250, 2000)),
) -> dict:
    """Compare 3D pore burial `B` between two chromatin classes overall AND width-stratified.

    Width stratification guarantees that enhancer-vs-promoter or domain-surface comparisons cannot
    be confounded by differences in 1D linker width.
    """
    ba = np.asarray(burial_a, dtype=np.float64)
    bb = np.asarray(burial_b, dtype=np.float64)
    fa = np.isfinite(ba)
    fb = np.isfinite(bb)
    ba_v = ba[fa]
    bb_v = bb[fb]

    def _pair_stats(xa: np.ndarray, xb: np.ndarray) -> dict:
        if len(xa) < 3 or len(xb) < 3:
            return {
                "n_a": int(len(xa)), "n_b": int(len(xb)),
                "mean_a": float(np.mean(xa)) if len(xa) else float("nan"),
                "mean_b": float(np.mean(xb)) if len(xb) else float("nan"),
                "delta_a_minus_b": float("nan"),
                "mwu_p": float("nan"), "welch_p": float("nan"),
            }
        _, p_mwu = stats.mannwhitneyu(xa, xb, alternative="two-sided")
        _, p_t = stats.ttest_ind(xa, xb, equal_var=False)
        return {
            "n_a": int(len(xa)),
            "n_b": int(len(xb)),
            "mean_a": float(np.mean(xa)),
            "median_a": float(np.median(xa)),
            "mean_b": float(np.mean(xb)),
            "median_b": float(np.median(xb)),
            "delta_a_minus_b": float(np.mean(xa) - np.mean(xb)),
            "mwu_p": float(p_mwu),
            "welch_p": float(p_t),
        }

    out: dict = {
        "label_a": label_a,
        "label_b": label_b,
        "overall": _pair_stats(ba_v, bb_v),
        "by_width_bin": [],
    }
    if width_a is not None and width_b is not None:
        wa = np.asarray(width_a, dtype=np.float64)
        wb = np.asarray(width_b, dtype=np.float64)
        for lo, hi in width_bins:
            ma = fa & (wa >= lo) & (wa < hi)
            mb = fb & (wb >= lo) & (wb < hi)
            st = _pair_stats(ba[ma], bb[mb])
            st["width_bin_bp"] = [int(lo), int(hi)]
            out["by_width_bin"].append(st)
    return out


def compute_oriented_anchor_linker_wave(
    seq_u8: np.ndarray,
    m6a_u8: np.ndarray,
    anchor_pos: int,
    hsmm: FiberSeqHSMM,
    kmer_model: KmerHazardModel,
    *,
    strand: int = +1,
    max_linkers: int = 5,
    switch_pen: float = 2.5,
    min_linker_bp: int = 12,
    max_anchor_open_bp: int = 350,
    m6a_thresh: int = 200,
) -> dict[int, dict[str, list[float]]]:
    """Single-molecule linker-indexed wave (`-K..-1, +1..+K`) around an oriented genomic anchor.

    Avoids ensemble-averaging nucleosome phase dampening by indexing discrete linkers
    (separated by >= 90 bp protected nucleosomes) on each individual molecule!
    If `strand == -1`, upstream/downstream indices are oriented to the anchor's biological `5'->3'`
    direction automatically.
    """
    sq = np.asarray(seq_u8, dtype=np.uint8)
    m = np.asarray(m6a_u8, dtype=np.uint8)
    if sq.ndim == 1:
        sq2 = np.broadcast_to(sq[None, :], m.shape)
        kap_1d, val_1d = kmer_model.kappa_for_seq(sq)
    else:
        sq2 = sq
        kap_1d = None
        val_1d = None

    dec = decode_2state_kmer_masks(sq2, m, hsmm, switch_pen=switch_pen, threads=1)
    is_open = dec["state"] == 0
    y_all = m >= int(m6a_thresh)
    N, L = m.shape

    wave: dict[int, dict[str, list[float]]] = {
        k: {"width_bp": [], "lambda_hat": [], "p_raw": [], "dist_bp": []}
        for k in list(range(-max_linkers, 0)) + list(range(1, max_linkers + 1))
    }

    for fi in range(N):
        op = is_open[fi]
        padded = np.empty(L + 2, dtype=np.int8)
        padded[0] = 0
        padded[1:-1] = op.astype(np.int8)
        padded[-1] = 0
        diff = np.diff(padded)
        rs = np.flatnonzero(diff == 1)
        re = np.flatnonzero(diff == -1)
        # Keep genuine internal open linkers
        segs = [(int(a), int(b)) for a, b in zip(rs, re) if a > 0 and b < L and (b - a) >= min_linker_bp]
        if not segs:
            continue
        if kap_1d is None:
            kap_f, val_f = kmer_model.kappa_for_seq(sq2[fi])
        else:
            kap_f, val_f = kap_1d, val_1d
        yf = y_all[fi]

        # Separate linkers strictly left and strictly right of the anchor core (skipping the anchor NDR itself)
        left_segs = []
        right_segs = []
        for a, b in segs:
            if a <= anchor_pos <= b and (b - a) <= max_anchor_open_bp:
                continue
            mid = 0.5 * (a + b)
            if mid < anchor_pos - 25:
                left_segs.append((a, b))
            elif mid > anchor_pos + 25:
                right_segs.append((a, b))

        # Order outward from anchor: left closest-first, right closest-first
        left_segs.reverse()
        for side_sign, side_list in ((-1, left_segs), (+1, right_segs)):
            bio_sign = side_sign * (1 if strand >= 0 else -1)
            for idx_out, (a, b) in enumerate(side_list[:max_linkers], start=1):
                vm = val_f[a:b]
                if int(vm.sum()) < 4:
                    continue
                est = estimate_hazard_from_kappa(kap_f[a:b][vm], yf[a:b][vm])
                k_slot = bio_sign * idx_out
                wave[k_slot]["width_bp"].append(float(b - a))
                wave[k_slot]["lambda_hat"].append(est.lambda_hat)
                wave[k_slot]["p_raw"].append(est.p_raw)
                wave[k_slot]["dist_bp"].append(abs(0.5 * (a + b) - anchor_pos))

    return wave


# =============================================================================
# Optional CRAM/BAM Streaming CLI for Multi-Probe Datasets
# =============================================================================

def _extract_cram_window_m6a(
    bam,
    fa,
    chrom: str,
    start: int,
    end: int,
    *,
    max_reads: int = 250,
    min_mapq: int = 20,
    min_cov_frac: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract `[L]` `seq_u8` and `[N, L]` `m6a_u8` (`0..255` PacBio MM/ML) from a CRAM/BAM window."""
    ref_str = fa.fetch(chrom, start, end).upper()
    seq_u8 = seq_str_to_u8(ref_str)
    win = end - start
    rows = []

    for r in bam.fetch(chrom, start, end):
        if r.is_unmapped or r.is_secondary or r.is_supplementary or r.mapping_quality < min_mapq:
            continue
        ov = min(r.reference_end or 0, end) - max(r.reference_start, start)
        if ov < int(min_cov_frac * win):
            continue
        mb = r.modified_bases
        if not mb:
            continue
        row = np.zeros(win, dtype=np.uint8)
        # Build query->ref coordinate map
        q2r = r.get_aligned_pairs(matches_only=False)
        qmap: dict[int, int] = {}
        for qp, rp in q2r:
            if qp is not None and rp is not None and start <= rp < end:
                qmap[qp] = rp - start
        if not qmap:
            continue
        for (base, _strand, mod), pairs in mb.items():
            if mod != "a":
                continue
            for qp, prob in pairs:
                off = qmap.get(qp)
                if off is not None and prob > row[off]:
                    row[off] = min(int(prob), 255)
        rows.append(row)
        if len(rows) >= max_reads:
            break

    if not rows:
        return seq_u8, np.empty((0, win), dtype=np.uint8)
    return seq_u8, np.stack(rows, axis=0)


def _load_bed_regions(bed_path: Path) -> list[tuple[str, int, int, str, int]]:
    """Parse 3- to 6-column BED into `(chrom, start, end, group, strand)`."""
    regs = []
    with open(bed_path) as fh:
        for line in fh:
            if not line.strip() or line.startswith("#") or line.startswith("track"):
                continue
            parts = line.rstrip("\n").split("\t")
            chrom = parts[0]
            s, e = int(parts[1]), int(parts[2])
            grp = parts[3] if len(parts) >= 4 else "region"
            st = -1 if (len(parts) >= 6 and parts[5] == "-") else +1
            regs.append((chrom, s, e, grp, st))
    return regs


def _auto_tile_genome(fa, tile_bp: int = 2000, tiles_per_chr: int = 40) -> list[tuple[str, int, int, str, int]]:
    """Generate uniform genome-wide windows across all autosomes (chr1..chr22) when no BED is supplied."""
    regs = []
    for c in [f"chr{i}" for i in range(1, 23)]:
        if c not in fa.references:
            continue
        clen = fa.get_reference_length(c)
        if clen < 200_000:
            continue
        step = max((clen - 100_000) // (tiles_per_chr + 1), tile_bp * 2)
        for k in range(1, tiles_per_chr + 1):
            s = 50_000 + k * step
            if s + tile_bp < clen - 50_000:
                regs.append((c, s, s + tile_bp, c, +1))
    return regs


def run_multi_probe_burial_pipeline(
    *,
    ref_fa: Path,
    cram_small_low: Path | None = None,
    cram_small_high: Path | None = None,
    cram_large: Path | None = None,
    regions_bed: Path | None = None,
    r_small_nm: float = 2.6,
    r_large_nm: float = 5.5,
    kmer_k: int = 7,
    max_reads: int = 200,
    m6a_thresh: int = 200,
    out_json: Path | None = None,
    out_tsv: Path | None = None,
) -> dict:
    """End-to-end multi-probe CRAM/BAM pipeline for dose calibration & 3D chromatin burial."""
    import pysam

    probes: dict[str, Path] = {}
    if cram_small_high is not None:
        probes["small_high"] = cram_small_high
    if cram_small_low is not None:
        probes["small_low"] = cram_small_low
    if cram_large is not None:
        probes["large"] = cram_large
    if len(probes) < 2:
        raise ValueError("Provide at least two probe CRAM/BAM files (e.g., --cram-small-low and --cram-large).")

    with pysam.FastaFile(str(ref_fa)) as fa:
        regs = _load_bed_regions(regions_bed) if regions_bed is not None else _auto_tile_genome(fa)
        chr_lengths = {c: int(fa.get_reference_length(c)) for c in set(r[0] for r in regs) if c in fa.references}

        # Step 1: Extract reads & fit enzyme-specific unsupervised k-mer catalytic models
        probe_models: dict[str, KmerHazardModel] = {}
        probe_hazards: dict[str, list[HazardEstimate]] = {k: [] for k in probes}

        for pname, cpath in probes.items():
            mode = "rc" if str(cpath).endswith(".cram") else "rb"
            with pysam.AlignmentFile(str(cpath), mode, reference_filename=str(ref_fa)) as bam:
                # Fit probe-specific k-mer model on up to 24 calibration windows
                cal_step = max(1, len(regs) // 24)
                cal_seq, cal_mod = [], []
                for chrom, s, e, _, _ in regs[::cal_step][:24]:
                    sq, m = _extract_cram_window_m6a(bam, fa, chrom, s, e, max_reads=min(80, max_reads))
                    if len(m) >= 5:
                        cal_seq.append(np.broadcast_to(sq[None, :], m.shape))
                        cal_mod.append(m)
                if not cal_seq:
                    raise RuntimeError(f"No valid m6A reads extracted from {cpath}")
                # Pad/concat along flattened sequences for k-mer fitting
                L_min = min(x.shape[1] for x in cal_seq)
                sq_cat = np.concatenate([x[:, :L_min] for x in cal_seq], axis=0)
                m_cat = np.concatenate([x[:, :L_min] for x in cal_mod], axis=0)
                kmodel = KmerHazardModel.fit_unsupervised(sq_cat, m_cat, k=kmer_k, m6a_thresh=m6a_thresh, label=pname)
                probe_models[pname] = kmodel

                # Score every locus
                for chrom, s, e, _, _ in regs:
                    sq, m = _extract_cram_window_m6a(bam, fa, chrom, s, e, max_reads=max_reads)
                    if len(m) == 0:
                        probe_hazards[pname].append(estimate_hazard_from_kappa(np.empty(0), np.empty(0)))
                    else:
                        probe_hazards[pname].append(estimate_local_hazard(sq, m, kmodel, m6a_thresh=m6a_thresh))

    report: dict = {
        "n_regions": len(regs),
        "probes": {k: str(v) for k, v in probes.items()},
        "kmer_k": int(kmer_k),
        "r_small_nm": float(r_small_nm),
        "r_large_nm": float(r_large_nm),
        "probe_median_lambda": {k: m.median_lambda for k, m in probe_models.items()},
    }

    if "small_low" in probes and "small_high" in probes:
        dc = check_dose_linearity(probe_hazards["small_low"], probe_hazards["small_high"])
        report["dose_calibration"] = asdict(dc)

    small_ref_key = "small_low" if "small_low" in probes else "small_high"
    burial_res: PoreBurialResult | None = None
    if "large" in probes and small_ref_key in probes:
        burial_res = estimate_pore_burial_index(
            probe_hazards["large"],
            probe_hazards[small_ref_key],
            r_small_nm=r_small_nm,
            r_large_nm=r_large_nm,
        )
        v = burial_res.valid
        report["burial_summary"] = {
            "reference_small_probe": small_ref_key,
            "n_valid_loci": int(v.sum()),
            "ref_log_ratio": burial_res.ref_log_ratio,
            "median_B": float(np.nanmedian(burial_res.burial_B)) if np.any(v) else float("nan"),
            "iqr_B": [
                float(np.nanpercentile(burial_res.burial_B, 25)) if np.any(v) else float("nan"),
                float(np.nanpercentile(burial_res.burial_B, 75)) if np.any(v) else float("nan"),
            ],
            "frac_sig_buried_p01": float(np.mean((burial_res.burial_B[v] > 0) & (burial_res.burial_p[v] < 0.01)))
            if np.any(v) else float("nan"),
        }

        # Per-chromosome burial scaling (zero outlier exclusion!)
        by_chr: dict[str, list[float]] = {}
        for (chrom, _, _, _, _), b_val, is_v in zip(regs, burial_res.burial_B, burial_res.valid):
            if is_v and np.isfinite(b_val):
                by_chr.setdefault(chrom, []).append(float(b_val))
        if len(by_chr) >= 3:
            c_names = sorted(by_chr.keys(), key=lambda c: chr_lengths.get(c, 0))
            c_lens = [chr_lengths[c] for c in c_names]
            c_vals = [float(np.mean(by_chr[c])) for c in c_names]
            report["chromosome_burial_scaling"] = asdict(fit_chromosome_burial_scaling(c_names, c_lens, c_vals))

        # Per-group burial summary (e.g., enhancer vs promoter vs heterochromatin from BED col 4)
        by_grp: dict[str, list[float]] = {}
        for (_, _, _, grp, _), b_val, is_v in zip(regs, burial_res.burial_B, burial_res.valid):
            if is_v and np.isfinite(b_val):
                by_grp.setdefault(grp, []).append(float(b_val))
        report["by_group_burial"] = {
            g: {"n": len(vs), "mean_B": float(np.mean(vs)), "median_B": float(np.median(vs)), "sd_B": float(np.std(vs))}
            for g, vs in sorted(by_grp.items())
        }

    if out_tsv is not None:
        out_tsv.parent.mkdir(parents=True, exist_ok=True)
        pkeys = list(probes.keys())
        header = ["chrom", "start", "end", "group", "strand"]
        for pk in pkeys:
            header += [f"lambda_{pk}", f"log_se_{pk}", f"p_raw_{pk}", f"n_at_{pk}"]
        if burial_res is not None:
            header += ["burial_B", "burial_se", "burial_z", "burial_p", "delta_inv_xi_nm", "pore_xi_nm"]
        with open(out_tsv, "w") as fh:
            fh.write("\t".join(header) + "\n")
            for i, (chrom, s, e, grp, st) in enumerate(regs):
                cols = [chrom, str(s), str(e), grp, "+" if st >= 0 else "-"]
                for pk in pkeys:
                    h = probe_hazards[pk][i]
                    cols += [f"{h.lambda_hat:.5f}", f"{h.log_lambda_se:.5f}", f"{h.p_raw:.5f}", str(h.n_at)]
                if burial_res is not None:
                    cols += [
                        f"{burial_res.burial_B[i]:.5f}",
                        f"{burial_res.burial_se[i]:.5f}",
                        f"{burial_res.burial_z[i]:.3f}",
                        f"{burial_res.burial_p[i]:.3e}",
                        f"{burial_res.delta_inv_xi_nm[i]:.5f}",
                        f"{burial_res.pore_size_xi_nm[i]:.3f}",
                    ]
                fh.write("\t".join(cols) + "\n")

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2))

    return report


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Multi-Probe 3D Chromatin Diffusion & Pore-Size Burial Detector for Fiber-seq."
    )
    p.add_argument("--ref", type=Path, required=True, help="Reference genome FASTA (indexed .fai)")
    p.add_argument("--cram-small-high", type=Path, default=None, help="High-dose small MTase CRAM/BAM (e.g., Hia5)")
    p.add_argument("--cram-small-low", type=Path, default=None, help="Low-dose small MTase CRAM/BAM (dose-matched control)")
    p.add_argument("--cram-large", type=Path, default=None, help="Larger-MW MTase CRAM/BAM (3D size-exclusion probe)")
    p.add_argument("--regions-bed", type=Path, default=None, help="Optional BED regions (col4=group, col6=strand)")
    p.add_argument("--r-small-nm", type=float, default=2.6, help="Hydrodynamic radius of small probe in nm (default 2.6)")
    p.add_argument("--r-large-nm", type=float, default=5.5, help="Hydrodynamic radius of large probe in nm (default 5.5)")
    p.add_argument("--kmer-k", type=int, choices=(5, 7), default=7, help="Canonical k-mer catalytic background width")
    p.add_argument("--max-reads", type=int, default=200, help="Max fibers per locus per probe")
    p.add_argument("--m6a-thresh", type=int, default=200, help="PacBio ML threshold (0..255) for m6A call")
    p.add_argument("--out-json", type=Path, required=True, help="Output summary JSON path")
    p.add_argument("--out-tsv", type=Path, default=None, help="Optional per-locus TSV output path")
    return p


def main() -> None:
    args = _build_argparser().parse_args()
    rep = run_multi_probe_burial_pipeline(
        ref_fa=args.ref,
        cram_small_low=args.cram_small_low,
        cram_small_high=args.cram_small_high,
        cram_large=args.cram_large,
        regions_bed=args.regions_bed,
        r_small_nm=args.r_small_nm,
        r_large_nm=args.r_large_nm,
        kmer_k=args.kmer_k,
        max_reads=args.max_reads,
        m6a_thresh=args.m6a_thresh,
        out_json=args.out_json,
        out_tsv=args.out_tsv,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
