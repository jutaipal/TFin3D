#!/usr/bin/env python3
"""Probabilistic k-mer background model for Fiber-seq m6A methylation (Hia5 / psfHia5 / EcoGII).

Why this module exists
----------------------
Fiber-seq m6A methyltransferases (Hia5, psfHia5) and PacBio HiFi kinetics exhibit a **140x–560x**
sequence-context bias across flanking ±2 bp (`5-mer`: N_-2 N_-1 A N_+1 N_+2, 256 contexts) even
inside uniformly open linker DNA (e.g., `CGAGC` ~65% vs `AAAAA` ~0.1–0.5%, with strong non-additive
epistasis at CpG-flanked 5-mers such as `CGACG`, `GGAGG`, `CGAAG`).

Without modeling this sequence-dependent enzymatic background, raw `m6A/AT` accessibility and neural
models conflate GC/k-mer catalytic bias with genuine chromatin openness (making GC-rich regions look
artificially open and AT-rich / poly(dA:dT) regions look artificially closed).

Biophysical probabilistic formulation
-------------------------------------
Every methylatable base `i` (`+` strand `A`, or `+` strand `T` canonicalized via reverse-complement
flanks to the `-` strand `A` so both strands share the exact same physical enzyme pocket) has a
canonical `k`-mer context `c_i` (`k=5` -> 256 states; hierarchical Empirical-Bayes `k=7 -> 5` ->
4,096 states shrunk toward the parent 5-mer).

1. **First-Order Enzyme Kinetics (`cloglog` survival model):**
     P(m_i = 1 | c_i, a_i) = 1 - exp(-lambda_open(c_i) * a_i)
   where `lambda_open(c) = -log(1 - p_open(c))` is the context-specific catalytic hazard rate in
   open linker DNA, and `a_i >= 0` is the **k-mer-debiased physical accessibility** (`a = 1.0` =
   typical open linker, `a = 0.0` = fully protected nucleosome or TF footprint).
   Maximizing the exact Bernoulli log-likelihood (with weak Gamma prior) via damped Newton-Raphson
   in `log(a)` yields both the MAP accessibility `a_map` AND its exact Fisher-information standard
   error `log_a_se` (cold `AAAAA` runs automatically report high uncertainty rather than false
   footprint calls).

2. **Two-State Open-vs-Nucleosome Log-Likelihood Ratio (LLR):**
     llr_i = q_i * log(p_open(c_i) / p_nuc(c_i)) + (1 - q_i) * log((1 - p_open(c_i)) / (1 - p_nuc(c_i)))
   for binary calls or soft PacBio `ML` probabilities `q_i in [0, 1]`.

3. **GPU-Native RC-Equivariant PyTorch Offset Layer (`FiberSeqKmerBackgroundLayer`):**
   Adds exact centered per-base `[mA, TomA]` enzyme log-odds offsets inside `FiberSeqReadoutHead` /
   `FiberSeq3DModel`, decoupling enzymatic k-mer bias from TF/nucleosome chromatin physics.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

BASES = "ACGT"
RC_LUT = np.array([3, 2, 1, 0], dtype=np.uint8)
EPS_P = 1e-5


def kmer5_name(idx: int) -> str:
    """Decode canonical 5-mer index [0..255] into `N_{-2}N_{-1}AN_{+1}N_{+2}`."""
    return (
        BASES[(idx >> 6) & 3]
        + BASES[(idx >> 4) & 3]
        + "A"
        + BASES[(idx >> 2) & 3]
        + BASES[idx & 3]
    )


def kmer7_name(idx: int) -> str:
    """Decode canonical 7-mer index [0..4095] into `N_{-3}N_{-2}N_{-1}AN_{+1}N_{+2}N_{+3}`."""
    return (
        BASES[(idx >> 10) & 3]
        + BASES[(idx >> 8) & 3]
        + BASES[(idx >> 6) & 3]
        + "A"
        + BASES[(idx >> 4) & 3]
        + BASES[(idx >> 2) & 3]
        + BASES[idx & 3]
    )


def kmer7_parent5_map() -> np.ndarray:
    """Return length-4096 int32 mapping each canonical 7-mer index to its inner canonical 5-mer index."""
    idx7 = np.arange(4096, dtype=np.int32)
    m2 = (idx7 >> 8) & 3
    m1 = (idx7 >> 6) & 3
    p1 = (idx7 >> 4) & 3
    p2 = (idx7 >> 2) & 3
    return (m2 << 6) | (m1 << 4) | (p1 << 2) | p2


def kmer_indices_from_seq_u8(seq_u8: np.ndarray, *, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Compute canonical A-centered k-mer indices for every A (+ strand) and T (- strand, RC flanks).

    Args:
        seq_u8: `[..., L]` uint8 DNA codes (`0=A, 1=C, 2=G, 3=T`, `>=4=N`).
        k: Odd context width in `{3, 5, 7}` (`±1`, `±2`, `±3` bp around central A).

    Returns:
        k_idx: Same shape as `seq_u8`, `int32` in `[0, 4^(k-1)-1]` on valid interior A/T, `-1` elsewhere.
        valid_at: Same shape as `seq_u8`, `bool` mask of valid interior A/T positions with non-N flanks.
    """
    if k not in (3, 5, 7):
        raise ValueError(f"k must be 3, 5, or 7 (got {k})")
    hw = k // 2
    sq = np.asarray(seq_u8, dtype=np.uint8)
    orig_shape = sq.shape
    L = orig_shape[-1]
    sq2 = sq.reshape(-1, L)
    N = sq2.shape[0]

    k_idx = np.full((N, L), -1, dtype=np.int32)
    valid = np.zeros((N, L), dtype=bool)
    if L <= 2 * hw:
        return k_idx.reshape(orig_shape), valid.reshape(orig_shape)

    # Extract flanking slices around center [hw : L-hw]
    center = sq2[:, hw : L - hw]
    flanks_left = [sq2[:, hw - d : L - hw - d] for d in range(hw, 0, -1)]   # [-hw .. -1]
    flanks_right = [sq2[:, hw + d : L - hw + d] for d in range(1, hw + 1)]  # [+1 .. +hw]
    all_flanks = flanks_left + flanks_right

    ok_flank = np.ones_like(center, dtype=bool)
    for fl in all_flanks:
        ok_flank &= fl < 4

    is_a = (center == 0) & ok_flank
    is_t = (center == 3) & ok_flank

    # Forward (+ strand A): concatenate bits of [-hw .. -1, +1 .. +hw]
    idx_f = np.zeros(center.shape, dtype=np.int32)
    for fl in all_flanks:
        idx_f = (idx_f << 2) | (fl.astype(np.int32) & 3)

    # Reverse (- strand A, i.e., + strand T): RC of [+hw .. +1, -1 .. -hw]
    idx_r = np.zeros(center.shape, dtype=np.int32)
    for fl in reversed(all_flanks):
        rc_b = 3 - (fl.astype(np.int32) & 3)
        idx_r = (idx_r << 2) | rc_b

    out_mid = np.where(is_a, idx_f, np.where(is_t, idx_r, -1))
    k_idx[:, hw : L - hw] = out_mid
    valid[:, hw : L - hw] = is_a | is_t
    return k_idx.reshape(orig_shape), valid.reshape(orig_shape)


def _fit_additive_5mer_logistic(cnt: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Fit additive 4-flank-position logistic model on grouped 256 5-mer counts (IRLS)."""
    X = np.zeros((256, 17), dtype=np.float64)
    X[:, 0] = 1.0
    for idx in range(256):
        X[idx, 1 + ((idx >> 6) & 3)] = 1.0
        X[idx, 5 + ((idx >> 4) & 3)] = 1.0
        X[idx, 9 + ((idx >> 2) & 3)] = 1.0
        X[idx, 13 + (idx & 3)] = 1.0
    w = np.zeros(17, dtype=np.float64)
    eye = 1e-4 * np.eye(17, dtype=np.float64)
    for _ in range(18):
        eta = np.clip(X @ w, -15.0, 15.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        W = cnt * p * (1.0 - p)
        g = X.T @ (pos - cnt * p) - 1e-4 * w
        H = (X.T * W) @ X + eye
        w += np.linalg.solve(H, g)
    return 1.0 / (1.0 + np.exp(-np.clip(X @ w, -15.0, 15.0)))


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, EPS_P, 1.0 - EPS_P)
    return np.log(pc / (1.0 - pc))


def _cloglog_rate(p: np.ndarray) -> np.ndarray:
    """First-order enzymatic hazard rate lambda = -log(1 - p) > 0."""
    pc = np.clip(p, EPS_P, 1.0 - EPS_P)
    return -np.log1p(-pc)


@dataclass
class FiberSeqKmerBackground:
    """Empirical-Bayes hierarchical 5-mer (±2 bp) & 7-mer (±3 bp) Fiber-seq m6A background model."""

    # 5-mer (256 canonical contexts) Empirical-Bayes probabilities & counts
    p5_open: np.ndarray
    p5_nuc: np.ndarray
    p5_all: np.ndarray
    p5_additive_open: np.ndarray
    cnt5_open: np.ndarray
    cnt5_nuc: np.ndarray
    # 7-mer (4,096 canonical contexts) hierarchical EB posteriors shrunk toward parent 5-mer
    p7_open: np.ndarray
    p7_nuc: np.ndarray
    p7_all: np.ndarray
    cnt7_open: np.ndarray
    cnt7_nuc: np.ndarray
    # Global summary stats
    mean_open: float
    mean_nuc: float
    mean_all: float
    strand_sym_r: float
    alpha5: float = 10.0
    alpha7: float = 25.0
    m6a_thresh: int = 200
    label: str = "fiberseq_kmer_bg"

    @classmethod
    def fit_from_arrays(
        cls,
        seq_u8: np.ndarray,
        mod_u8: np.ndarray,
        nuc_flags: np.ndarray,
        *,
        m6a_thresh: int = 200,
        use_soft_prob: bool = False,
        alpha5: float = 10.0,
        alpha7: float = 25.0,
        label: str = "fiberseq_kmer_bg",
    ) -> "FiberSeqKmerBackground":
        """Fit hierarchical 5-mer & 7-mer probabilistic background from single-molecule arrays."""
        sq = np.asarray(seq_u8, dtype=np.uint8)
        md = np.asarray(mod_u8, dtype=np.uint8)
        fu = np.asarray(nuc_flags, dtype=np.uint8)
        in_nuc = (fu & 1) != 0
        is_open = ~in_nuc
        y = (md.astype(np.float64) / 255.0) if use_soft_prob else (md >= int(m6a_thresh)).astype(np.float64)

        k5_all, v5 = kmer_indices_from_seq_u8(sq, k=5)
        k7_all, v7 = kmer_indices_from_seq_u8(sq, k=7)

        # Strand symmetry diagnostic (+A vs -A on open DNA)
        m_a = v5 & (sq == 0) & is_open
        m_t = v5 & (sq == 3) & is_open
        ca = np.bincount(k5_all[m_a], minlength=256).astype(np.float64)
        ct = np.bincount(k5_all[m_t], minlength=256).astype(np.float64)
        pa = np.bincount(k5_all[m_a], weights=y[m_a], minlength=256) / np.maximum(ca, 1.0)
        pt = np.bincount(k5_all[m_t], weights=y[m_t], minlength=256) / np.maximum(ct, 1.0)
        ok_sym = (ca >= 5) & (ct >= 5)
        strand_r = float(np.corrcoef(pa[ok_sym], pt[ok_sym])[0, 1]) if ok_sym.sum() >= 10 else 1.0

        # 5-mer sufficient statistics
        m5_op = v5 & is_open
        m5_nc = v5 & in_nuc
        cnt5_op = np.bincount(k5_all[m5_op], minlength=256).astype(np.float64)
        pos5_op = np.bincount(k5_all[m5_op], weights=y[m5_op], minlength=256).astype(np.float64)
        cnt5_nc = np.bincount(k5_all[m5_nc], minlength=256).astype(np.float64)
        pos5_nc = np.bincount(k5_all[m5_nc], weights=y[m5_nc], minlength=256).astype(np.float64)
        cnt5_al = cnt5_op + cnt5_nc
        pos5_al = pos5_op + pos5_nc

        mean_op = float(pos5_op.sum() / max(cnt5_op.sum(), 1.0))
        mean_nc = float(pos5_nc.sum() / max(cnt5_nc.sum(), 1.0))
        mean_al = float(pos5_al.sum() / max(cnt5_al.sum(), 1.0))

        p5_op = np.clip((pos5_op + alpha5 * mean_op) / (cnt5_op + alpha5), EPS_P, 1.0 - EPS_P)
        p5_nc = np.clip((pos5_nc + alpha5 * mean_nc) / (cnt5_nc + alpha5), EPS_P, 1.0 - EPS_P)
        p5_al = np.clip((pos5_al + alpha5 * mean_al) / (cnt5_al + alpha5), EPS_P, 1.0 - EPS_P)
        # Ensure physical ordering p_open >= p_nuc (with tiny floor margin)
        p5_nc = np.minimum(p5_nc, p5_op * 0.95)
        p5_add_op = _fit_additive_5mer_logistic(cnt5_op, pos5_op)

        # 7-mer hierarchical Empirical Bayes shrunk toward parent 5-mer posterior
        parent5 = kmer7_parent5_map()
        m7_op = v7 & is_open
        m7_nc = v7 & in_nuc
        cnt7_op = np.bincount(k7_all[m7_op], minlength=4096).astype(np.float64)
        pos7_op = np.bincount(k7_all[m7_op], weights=y[m7_op], minlength=4096).astype(np.float64)
        cnt7_nc = np.bincount(k7_all[m7_nc], minlength=4096).astype(np.float64)
        pos7_nc = np.bincount(k7_all[m7_nc], weights=y[m7_nc], minlength=4096).astype(np.float64)
        cnt7_al = cnt7_op + cnt7_nc
        pos7_al = pos7_op + pos7_nc

        p7_op = np.clip((pos7_op + alpha7 * p5_op[parent5]) / (cnt7_op + alpha7), EPS_P, 1.0 - EPS_P)
        p7_nc = np.clip((pos7_nc + alpha7 * p5_nc[parent5]) / (cnt7_nc + alpha7), EPS_P, 1.0 - EPS_P)
        p7_al = np.clip((pos7_al + alpha7 * p5_al[parent5]) / (cnt7_al + alpha7), EPS_P, 1.0 - EPS_P)
        p7_nc = np.minimum(p7_nc, p7_op * 0.95)

        return cls(
            p5_open=p5_op.astype(np.float64),
            p5_nuc=p5_nc.astype(np.float64),
            p5_all=p5_al.astype(np.float64),
            p5_additive_open=p5_add_op.astype(np.float64),
            cnt5_open=cnt5_op.astype(np.int64),
            cnt5_nuc=cnt5_nc.astype(np.int64),
            p7_open=p7_op.astype(np.float64),
            p7_nuc=p7_nc.astype(np.float64),
            p7_all=p7_al.astype(np.float64),
            cnt7_open=cnt7_op.astype(np.int64),
            cnt7_nuc=cnt7_nc.astype(np.int64),
            mean_open=mean_op,
            mean_nuc=mean_nc,
            mean_all=mean_al,
            strand_sym_r=strand_r,
            alpha5=float(alpha5),
            alpha7=float(alpha7),
            m6a_thresh=int(m6a_thresh),
            label=label,
        )

    @classmethod
    def fit_from_fmol(
        cls,
        fmol_path: str | Path,
        *,
        max_reads: int = 30000,
        m6a_thresh: int = 200,
        use_soft_prob: bool = False,
        alpha5: float = 10.0,
        alpha7: float = 25.0,
        label: str | None = None,
    ) -> "FiberSeqKmerBackground":
        """Fit hierarchical k-mer background directly from a `.fmol` single-molecule mmap file."""
        from fiberseq_mmap import FmolMmapFile

        mm = FmolMmapFile(fmol_path)
        n_tot = len(mm)
        step = max(n_tot // int(max_reads), 1) if max_reads > 0 else 1
        sq = np.array(mm.mmap["seq"][::step][:max_reads], copy=True)
        md = np.array(mm.mmap["mod"][::step][:max_reads], copy=True)
        fu = np.array(mm.mmap["nuc_flags"][::step][:max_reads], copy=True)
        return cls.fit_from_arrays(
            sq,
            md,
            fu,
            m6a_thresh=m6a_thresh,
            use_soft_prob=use_soft_prob,
            alpha5=alpha5,
            alpha7=alpha7,
            label=label or Path(fmol_path).stem,
        )

    def _tables(self, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if k == 5:
            return self.p5_open, self.p5_nuc, self.p5_all
        if k == 7:
            return self.p7_open, self.p7_nuc, self.p7_all
        raise ValueError(f"Supported k for tables are 5 and 7 (got {k})")

    def centered_logit_table(self, *, k: int = 5, state: str = "open") -> np.ndarray:
        """Return zero-centered enzyme log-odds offset table (`[256]` or `[4096]`, float32)."""
        p_op, p_nc, p_al = self._tables(k)
        p = {"open": p_op, "nuc": p_nc, "all": p_al}[state]
        w = (self.cnt5_open if k == 5 else self.cnt7_open).astype(np.float64)
        w = np.maximum(w, 1.0)
        eta = _logit(p)
        eta_mean = float(np.average(eta, weights=w))
        return (eta - eta_mean).astype(np.float32)

    def kinetic_hazard_table(self, *, k: int = 5, state: str = "open") -> np.ndarray:
        """Return first-order enzyme hazard rate `lambda(c) = -log(1 - p(c))` (`[256]` or `[4096]`)."""
        p_op, p_nc, p_al = self._tables(k)
        p = {"open": p_op, "nuc": p_nc, "all": p_al}[state]
        return _cloglog_rate(p).astype(np.float64)

    def per_base_expected(self, seq_u8: np.ndarray, *, k: int = 5, state: str = "open") -> tuple[np.ndarray, np.ndarray]:
        """Return `(p_expected, valid_at)` of shape `seq_u8.shape` (`0.0` on C/G/N/boundary)."""
        p_op, p_nc, p_al = self._tables(k)
        tbl = {"open": p_op, "nuc": p_nc, "all": p_al}[state]
        idx, valid = kmer_indices_from_seq_u8(seq_u8, k=k)
        out = np.zeros(idx.shape, dtype=np.float32)
        out[valid] = tbl[idx[valid]].astype(np.float32)
        return out, valid

    def per_base_llr(self, seq_u8: np.ndarray, m6a_obs: np.ndarray, *, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
        """Exact per-base Open-vs-Nucleosome log-likelihood ratio `log P(m|c,open)/P(m|c,nuc)`.

        Args:
            seq_u8: `[..., L]` uint8 DNA (`0..3`).
            m6a_obs: Same shape, binary `{0,1}` or soft probability in `[0,1]`.
        Returns:
            `(llr, valid_at)` where `llr` is float32 (`0.0` on non-A/T bases).
        """
        p_op, p_nc, _ = self._tables(k)
        l_hit = np.log(p_op / p_nc)
        l_miss = np.log((1.0 - p_op) / (1.0 - p_nc))
        idx, valid = kmer_indices_from_seq_u8(seq_u8, k=k)
        q = np.clip(np.asarray(m6a_obs, dtype=np.float64), 0.0, 1.0)
        llr = np.zeros(idx.shape, dtype=np.float32)
        iv = idx[valid]
        qv = q[valid]
        llr[valid] = (qv * l_hit[iv] + (1.0 - qv) * l_miss[iv]).astype(np.float32)
        return llr, valid

    def infer_accessibility_mle(
        self,
        seq_u8: np.ndarray,
        m6a_obs: np.ndarray,
        *,
        n_bins: int = 64,
        k: int = 5,
        prior_alpha: float = 0.5,
        prior_a: float = 1.0,
        n_newton: int = 7,
        aggregate_axis0: bool = False,
    ) -> dict[str, np.ndarray]:
        """Exact k-mer-debiased first-order kinetic accessibility MAP inference via Newton-Raphson.

        Model:
            P(m_i = 1 | c_i, a) = 1 - exp(-lambda_open(c_i) * a)
        with Gamma(alpha, alpha / a_0) prior on `a > 0` (`a=1.0` = typical open linker).

        Args:
            seq_u8: `[N, L]` uint8 DNA (`L` divisible by `n_bins`).
            m6a_obs: `[N, L]` binary `{0,1}` or soft probability in `[0,1]`.
            n_bins: Number of spatial bins across `L` (e.g., `64` for 8-bp bins on `L=512`).
            k: Context width `5` or `7`.
            prior_alpha: Gamma shape pseudocount (`0.5` = weak regularizer preventing 0/inf blow-up).
            prior_a: Prior accessibility mean (`1.0` = open linker; use `0.3` for genome-wide neutral).
            aggregate_axis0: If True, treats axis 0 as `N` molecules covering ONE locus and solves
                the joint multi-molecule kinetic MAP track of shape `[n_bins]`.

        Returns:
            Dict of float32 arrays (`[N, n_bins]` or `[n_bins]` if `aggregate_axis0=True`):
              - `a_map`: k-mer-debiased physical accessibility rate (`1.0` = open linker, `0` = closed)
              - `log_a_se`: exact Laplace / Fisher-information SE of `log(a_map)`
              - `llr_bin`: summed Open-vs-Nucleosome log-likelihood ratio per bin (normalized per fiber if aggregated)
              - `z_score_bin`: Poisson-Binomial z-score vs open k-mer background
              - `obs_m6a`: observed m6A count per bin (mean per fiber if aggregated)
              - `exp_m6a_open`: expected m6A count under open k-mer background (mean per fiber if aggregated)
              - `oe_ratio`: shrunk Observed / Expected ratio `(obs + prior_alpha*prior_a) / (exp + prior_alpha)`
        """
        sq = np.asarray(seq_u8, dtype=np.uint8)
        q = np.clip(np.asarray(m6a_obs, dtype=np.float64), 0.0, 1.0)
        if sq.ndim == 1:
            sq = sq[None, :]
            q = q[None, :]
        N, L = sq.shape
        if L % n_bins != 0:
            raise ValueError(f"L={L} must be divisible by n_bins={n_bins}")
        bin_w = L // n_bins

        p_op, p_nc, _ = self._tables(k)
        lam_tbl = _cloglog_rate(p_op)
        l_hit = np.log(p_op / p_nc)
        l_miss = np.log((1.0 - p_op) / (1.0 - p_nc))

        idx, valid = kmer_indices_from_seq_u8(sq, k=k)
        lam = np.zeros((N, L), dtype=np.float64)
        p_exp = np.zeros((N, L), dtype=np.float64)
        llr = np.zeros((N, L), dtype=np.float64)
        iv = idx[valid]
        qv = q[valid]
        lam[valid] = lam_tbl[iv]
        p_exp[valid] = p_op[iv]
        llr[valid] = qv * l_hit[iv] + (1.0 - qv) * l_miss[iv]
        q_val = np.where(valid, q, 0.0)

        # Reshape into [M, n_bins, S] where S = bin_w (or N*bin_w when aggregating a locus!)
        if aggregate_axis0:
            lam_b = lam.reshape(N, n_bins, bin_w).transpose(1, 0, 2).reshape(1, n_bins, N * bin_w)
            q_b = q_val.reshape(N, n_bins, bin_w).transpose(1, 0, 2).reshape(1, n_bins, N * bin_w)
            v_b = valid.reshape(N, n_bins, bin_w).transpose(1, 0, 2).reshape(1, n_bins, N * bin_w)
            p_b = p_exp.reshape(N, n_bins, bin_w).transpose(1, 0, 2).reshape(1, n_bins, N * bin_w)
            llr_b = llr.reshape(N, n_bins, bin_w).sum(axis=(0, 2))[None, :] / float(N)
            scale_div = float(N)
        else:
            lam_b = lam.reshape(N, n_bins, bin_w)
            q_b = q_val.reshape(N, n_bins, bin_w)
            v_b = valid.reshape(N, n_bins, bin_w)
            p_b = p_exp.reshape(N, n_bins, bin_w)
            llr_b = llr.reshape(N, n_bins, bin_w).sum(axis=2)
            scale_div = 1.0

        # Sufficient aggregates for initialization & diagnostics
        obs_tot = q_b.sum(axis=2)
        exp_tot = p_b.sum(axis=2)
        var_tot = (p_b * (1.0 - p_b)).sum(axis=2)
        z_bin = (obs_tot - exp_tot) / np.sqrt(np.maximum(var_tot, 1e-6))

        # Gamma prior parameters on a: alpha = prior_alpha, beta = prior_alpha / prior_a
        # In log-rate space u = log(a): log p(u) = alpha*u - beta*exp(u)  (strictly concave!)
        alpha = float(prior_alpha)
        beta = float(prior_alpha) / max(float(prior_a), 1e-4)
        lam_sum = lam_b.sum(axis=2)

        # Initialize u from Poisson approximation a_0 = (obs + alpha) / (lam_sum + beta)
        a_init = np.clip((obs_tot + alpha) / np.maximum(lam_sum + beta, 1e-6), 1e-4, 20.0)
        u = np.log(a_init)  # [M, n_bins]

        # Exact damped Newton-Raphson in u = log(a) for Bernoulli-cloglog + Gamma prior:
        #   ell_i(u) = q_i * log(1 - exp(-lam_i * a)) - (1 - q_i) * lam_i * a
        #   d ell_i / du = a * lam_i * (q_i * e^{-x} / (1 - e^{-x}) - (1 - q_i))   where x = lam_i * a
        #   d^2 ell_i / du^2 = a * lam_i * [ q_i * e^{-x}*(1 - e^{-x} - x)/(1 - e^{-x})^2 - (1 - q_i) ]  <= 0!
        mask_f = v_b.astype(np.float64)
        for _ in range(int(n_newton)):
            a = np.exp(np.clip(u, -10.0, 5.0))
            x = np.maximum(lam_b * a[:, :, None], 1e-9) * mask_f
            ex = np.exp(-x)
            omex = np.maximum(-np.expm1(-x), 1e-12)  # 1 - exp(-x), numerically exact for small x!
            ratio = ex / omex  # e^{-x} / (1 - e^{-x})
            # Gradient & negative Hessian (strictly positive!) per site
            g_site = np.where(v_b, x * (q_b * ratio - (1.0 - q_b)), 0.0)
            # Second derivative in u: d/du [x * (q * r - (1-q))]
            #   d(x*r)/du = x * r * (1 - x / (1 - e^{-x})) = x * r * (1 - x / omex) <= 0
            #   d(-x*(1-q))/du = -x*(1-q) <= 0
            h_neg_site = np.where(v_b, x * (q_b * ratio * np.maximum(x / omex - 1.0, 0.0) + (1.0 - q_b)), 0.0)

            grad = g_site.sum(axis=2) + alpha - beta * a
            hess_neg = h_neg_site.sum(axis=2) + beta * a + 1e-8
            step = np.clip(grad / hess_neg, -1.5, 1.5)
            u = np.clip(u + step, -9.0, 4.0)

        a_map = np.exp(u)
        # Final exact curvature for Fisher SE of log(a_map)
        x = np.maximum(lam_b * a_map[:, :, None], 1e-9) * mask_f
        ex = np.exp(-x)
        omex = np.maximum(-np.expm1(-x), 1e-12)
        ratio = ex / omex
        h_neg_tot = np.where(v_b, x * (q_b * ratio * np.maximum(x / omex - 1.0, 0.0) + (1.0 - q_b)), 0.0).sum(axis=2) + beta * a_map
        log_a_se = 1.0 / np.sqrt(np.maximum(h_neg_tot, 1e-6))

        oe_ratio = (obs_tot + alpha * prior_a) / np.maximum(exp_tot + alpha, 1e-6)
        res = {
            "a_map": a_map.astype(np.float32),
            "log_a_se": log_a_se.astype(np.float32),
            "llr_bin": llr_b.astype(np.float32),
            "z_score_bin": z_bin.astype(np.float32),
            "obs_m6a": (obs_tot / scale_div).astype(np.float32),
            "exp_m6a_open": (exp_tot / scale_div).astype(np.float32),
            "oe_ratio": oe_ratio.astype(np.float32),
        }
        if aggregate_axis0:
            res = {key: val[0] for key, val in res.items()}
        return res

    def save_npz(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            p5_open=self.p5_open,
            p5_nuc=self.p5_nuc,
            p5_all=self.p5_all,
            p5_additive_open=self.p5_additive_open,
            cnt5_open=self.cnt5_open,
            cnt5_nuc=self.cnt5_nuc,
            p7_open=self.p7_open,
            p7_nuc=self.p7_nuc,
            p7_all=self.p7_all,
            cnt7_open=self.cnt7_open,
            cnt7_nuc=self.cnt7_nuc,
            meta=np.array(
                [self.mean_open, self.mean_nuc, self.mean_all, self.strand_sym_r, self.alpha5, self.alpha7, float(self.m6a_thresh)],
                dtype=np.float64,
            ),
            label=np.array(self.label),
        )
        return out

    @classmethod
    def load_npz(cls, path: str | Path) -> "FiberSeqKmerBackground":
        d = np.load(path, allow_pickle=False)
        meta = d["meta"]
        return cls(
            p5_open=d["p5_open"],
            p5_nuc=d["p5_nuc"],
            p5_all=d["p5_all"],
            p5_additive_open=d["p5_additive_open"],
            cnt5_open=d["cnt5_open"],
            cnt5_nuc=d["cnt5_nuc"],
            p7_open=d["p7_open"],
            p7_nuc=d["p7_nuc"],
            p7_all=d["p7_all"],
            cnt7_open=d["cnt7_open"],
            cnt7_nuc=d["cnt7_nuc"],
            mean_open=float(meta[0]),
            mean_nuc=float(meta[1]),
            mean_all=float(meta[2]),
            strand_sym_r=float(meta[3]),
            alpha5=float(meta[4]),
            alpha7=float(meta[5]),
            m6a_thresh=int(round(float(meta[6]))),
            label=str(d["label"].item()),
        )


def kmer_indices_from_oh4_torch(oh4: torch.Tensor, *, k: int = 5) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU-native canonical A-centered k-mer indices for `+` strand (`mA`) and `-` strand (`TomA`).

    Args:
        oh4: `[B, 4, L]` one-hot DNA (`0=A, 1=C, 2=G, 3=T`; all-zero positions treated as N).
        k: Odd context width in `{3, 5, 7}`.
    Returns:
        `(idx_fwd, idx_rev, valid_mask)`:
          - `idx_fwd`: `[B, L]` long in `[0, 4^(k-1)-1]` (valid where `A` + valid flanks, `0` elsewhere)
          - `idx_rev`: `[B, L]` long in `[0, 4^(k-1)-1]` (valid where `T` + valid flanks, `0` elsewhere)
          - `valid_mask`: `[B, 2, L]` float mask (`[is_valid_A, is_valid_T]`)
    """
    if k not in (3, 5, 7):
        raise ValueError(f"k must be 3, 5, or 7 (got {k})")
    hw = k // 2
    B, _, L = oh4.shape
    device = oh4.device

    is_base = oh4.sum(dim=1) > 0.5  # [B, L]
    code = oh4.argmax(dim=1)        # [B, L] in 0..3

    idx_f = torch.zeros((B, L), dtype=torch.long, device=device)
    idx_r = torch.zeros((B, L), dtype=torch.long, device=device)
    mask_f = torch.zeros((B, L), dtype=oh4.dtype, device=device)
    mask_r = torch.zeros((B, L), dtype=oh4.dtype, device=device)

    if L <= 2 * hw:
        return idx_f, idx_r, torch.stack([mask_f, mask_r], dim=1)

    c_mid = code[:, hw : L - hw]
    b_mid = is_base[:, hw : L - hw]
    flanks = [code[:, hw - d : L - hw - d] for d in range(hw, 0, -1)] + [
        code[:, hw + d : L - hw + d] for d in range(1, hw + 1)
    ]
    ok_fl = b_mid.clone()
    for d in range(1, hw + 1):
        ok_fl &= is_base[:, hw - d : L - hw - d] & is_base[:, hw + d : L - hw + d]

    cur_f = torch.zeros_like(c_mid)
    for fl in flanks:
        cur_f = (cur_f << 2) | fl

    cur_r = torch.zeros_like(c_mid)
    for fl in reversed(flanks):
        cur_r = (cur_r << 2) | (3 - fl)

    is_a = (c_mid == 0) & ok_fl
    is_t = (c_mid == 3) & ok_fl
    idx_f[:, hw : L - hw] = torch.where(is_a, cur_f, torch.zeros_like(cur_f))
    idx_r[:, hw : L - hw] = torch.where(is_t, cur_r, torch.zeros_like(cur_r))
    mask_f[:, hw : L - hw] = is_a.to(dtype=oh4.dtype)
    mask_r[:, hw : L - hw] = is_t.to(dtype=oh4.dtype)
    return idx_f, idx_r, torch.stack([mask_f, mask_r], dim=1)


class FiberSeqKmerBackgroundLayer(nn.Module):
    """RC-equivariant GPU-native per-base k-mer enzyme log-odds offset for `[mA, TomA]`.

    Plugged into `FiberSeqReadoutHead` / `FiberSeq3DModel`, this separates Hia5/psfHia5's
    `140x–560x` ±2 bp / ±3 bp enzymatic bias from true chromatin accessibility.
    """

    def __init__(
        self,
        init_logit_table: torch.Tensor | np.ndarray,
        *,
        learnable_delta: bool = False,
        scale_init: float = 1.0,
        learnable_scale: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        tbl = torch.as_tensor(init_logit_table, dtype=dtype).view(-1)
        n_states = int(tbl.numel())
        if n_states == 16:
            self.k = 3
        elif n_states == 256:
            self.k = 5
        elif n_states == 4096:
            self.k = 7
        else:
            raise ValueError(f"Expected 16 (3-mer), 256 (5-mer), or 4096 (7-mer) entries; got {n_states}")

        self.register_buffer("base_logits", tbl)
        self.learnable_delta = bool(learnable_delta)
        self.learnable_scale = bool(learnable_scale)
        if self.learnable_scale:
            self.scale = nn.Parameter(torch.tensor(float(scale_init), dtype=dtype))
        else:
            self.register_buffer("scale", torch.tensor(float(scale_init), dtype=dtype))
        if self.learnable_delta:
            self.delta_logits = nn.Parameter(torch.zeros_like(tbl))
        else:
            self.register_parameter("delta_logits", None)

    def effective_table(self) -> torch.Tensor:
        t = self.scale * self.base_logits
        if self.delta_logits is not None:
            t = t + self.delta_logits
        return t

    def delta_l2_penalty(self) -> torch.Tensor:
        if self.delta_logits is None:
            return self.base_logits.new_zeros(())
        return self.delta_logits.pow(2).mean()

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Return `[B, 2, L]` enzyme log-odds offset for `[mA, TomA]`, strictly RC-equivariant."""
        idx_f, idx_r, mask2 = kmer_indices_from_oh4_torch(x_seq, k=self.k)
        tbl = self.effective_table().to(dtype=x_seq.dtype)
        off_f = tbl[idx_f] * mask2[:, 0, :]
        off_r = tbl[idx_r] * mask2[:, 1, :]
        return torch.stack([off_f, off_r], dim=1)
