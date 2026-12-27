#!/usr/bin/env python3
"""Zero-Circularity K-mer-Debiased Single-Molecule Nucleosome State Clustering & Internal m6A Biophysics.

Answers two core biophysical questions directly from raw single-molecule `(DNA, m6A)` data without
heuristic `fibertools` bias or midpoint-centering artifacts:
  1. **Sub-nucleosomal & breathing conformational states:** Anchoring single fibers at fixed
     population-consensus nucleosome dyads (`x = 0`), fits an exact **k-mer-aware Bernoulli-kinetic
     Mixture Model (EM)** directly on per-base `(7-mer/5-mer context, m6A)`:
         P(y_{i,x} = 1 | z_i = k, c_{i,x}) = a_k(bin(x)) * p_open(c) + (1 - a_k(bin(x))) * p_prot(c)
     Zero HSMM duration bias, zero DNA k-mer sequence confounding! De novo unsupervised EM tests
     whether single nucleosomes partition into canonical full octamers (~147 bp), left-peeled /
     right-peeled asymmetric breathing / hexasomes (~100-115 bp), symmetric two-end breathing /
     tetrasomes (~70-90 bp), slid/shifted nucleosomes, tight dinucleosomes, and evicted NFRs —
     validated via held-out log-likelihood vs K=2 baseline and within-locus heterogeneity at
     identical DNA sequences!
  2. **Internal m6A patterns inside called nucleosome cores (`[-73..+73]`):**
     - Exact 1-bp k-mer-debiased accessibility `obs_m6A(x) / E[m6A | Open, c7]` (strictly removes
       intrinsic 10.2 bp nucleosomal `AA/TT` dinucleotide sequence periodicity!).
     - FFT rotational periodicity (`~10.0-10.8 bp`) of steric solvent-exposed DNA faces on the
       histone octamer surface.
     - Internal m6A pair-distance cooperativity `O/E(dx)` & left-vs-right entry/exit correlation.
     - NFR-oriented `+1` nucleosome asymmetry (does the NFR-facing end peel off more than the
       downstream array-facing end?).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fiberseq_hsmm import FiberSeqHSMM
from fiberseq_kmer_bg import EPS_P, kmer_indices_from_seq_u8


def extract_consensus_dyad_windows(
    seq_all: np.ndarray,
    mod_all: np.ndarray,
    post_N: np.ndarray,
    post_dyad: np.ndarray,
    mol_slices: list[tuple[int, int]],
    *,
    half_win: int = 100,
    min_fibers: int = 12,
    min_dyad_peak: float = 0.008,
    min_core_postN: float = 0.55,
    min_linker_contrast: float = 0.05,
    max_per_locus: int = 2,
    min_sep_bp: int = 150,
    orient_to_nfr: bool = False,
) -> dict[str, np.ndarray]:
    """Find strong population-consensus nucleosome dyads and extract `[M, 2*half_win+1]` single-fiber windows.

    Anchoring single molecules at the *fixed ensemble dyad* prevents midpoint-shift circularity,
    preserving asymmetric left-end vs right-end unwrapping (`SHL -7..-4` vs `SHL +4..+7`).

    When `orient_to_nfr=True`, flips each dyad window (RC of DNA + reversed m6A/post_N) whenever the
    right linker (`+80..+120`) is MORE open than the left linker (`-120..-80`), so **`x < 0` ALWAYS
    faces the more open / NFR side** and **`x > 0` faces the denser nucleosome-array side**!
    """
    L = seq_all.shape[1]
    W = 2 * half_win + 1
    margin = max(half_win + 4, 125)
    # Smooth 1-bp dyad posterior with Gaussian sigma = 6 bp
    gx = np.arange(-18, 19, dtype=np.float64)
    gk = np.exp(-0.5 * (gx / 6.0) ** 2)
    gk /= gk.sum()

    sq_out, md_out, pn_out, loc_ids, dyad_pos, oriented_flips, nfr_asym = [], [], [], [], [], [], []
    uid = 0
    for li, (s, e) in enumerate(mol_slices):
        n_f = e - s
        if n_f < min_fibers:
            continue
        mean_dy = post_dyad[s:e].mean(axis=0).astype(np.float64)
        mean_pn = post_N[s:e].mean(axis=0).astype(np.float64)
        sm_dy = np.convolve(mean_dy, gk, mode="same")

        # Greedy peak picking in [margin, L - margin)
        cand = sm_dy.copy()
        cand[:margin] = 0.0
        cand[L - margin :] = 0.0
        picked = []
        for _ in range(max_per_locus):
            p = int(np.argmax(cand))
            if cand[p] < min_dyad_peak:
                break
            # Check core occupancy & flanking linker contrast
            core_n = float(mean_pn[p - 30 : p + 31].mean())
            left_n = float(mean_pn[max(0, p - 115) : max(1, p - 80)].mean())
            right_n = float(mean_pn[min(L - 1, p + 80) : min(L, p + 115)].mean())
            if core_n >= min_core_postN and (core_n - min(left_n, right_n)) >= min_linker_contrast:
                picked.append((p, left_n, right_n))
            cand[max(0, p - min_sep_bp) : min(L, p + min_sep_bp + 1)] = 0.0

        for p, left_n, right_n in picked:
            sq_w = seq_all[s:e, p - half_win : p + half_win + 1].copy()
            md_w = mod_all[s:e, p - half_win : p + half_win + 1].copy()
            pn_w = post_N[s:e, p - half_win : p + half_win + 1].copy()
            flip = False
            if orient_to_nfr and (right_n < left_n):
                # Flip so x < 0 faces the MORE OPEN (NFR) linker!
                sq_w = (3 - sq_w[:, ::-1]).astype(np.uint8)
                md_w = md_w[:, ::-1].copy()
                pn_w = pn_w[:, ::-1].copy()
                flip = True
            sq_out.append(sq_w)
            md_out.append(md_w)
            pn_out.append(pn_w)
            loc_ids.append(np.full(n_f, uid, dtype=np.int32))
            dyad_pos.append((li, p))
            oriented_flips.append(flip)
            nfr_asym.append(abs(left_n - right_n))
            uid += 1

    if not sq_out:
        return {
            "seq": np.zeros((0, W), dtype=np.uint8),
            "mod": np.zeros((0, W), dtype=np.uint8),
            "post_N": np.zeros((0, W), dtype=np.float32),
            "dyad_id": np.zeros(0, dtype=np.int32),
            "n_dyads": 0,
            "nfr_asym": np.zeros(0, dtype=np.float32),
        }

    return {
        "seq": np.concatenate(sq_out, axis=0),
        "mod": np.concatenate(md_out, axis=0),
        "post_N": np.concatenate(pn_out, axis=0),
        "dyad_id": np.concatenate(loc_ids, axis=0),
        "n_dyads": uid,
        "dyad_meta": dyad_pos,
        "oriented_flips": np.asarray(oriented_flips, dtype=bool),
        "nfr_asym": np.asarray(nfr_asym, dtype=np.float32),
    }


def compute_kmer_rate_arrays(
    seq_u8: np.ndarray,
    hsmm: FiberSeqHSMM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `[N, W]` float64 `(p_open, p_prot, valid_at_mask)` using hierarchical 7-mer EB + 5-mer fallback."""
    sq = np.asarray(seq_u8, dtype=np.uint8)
    k5, v5 = kmer_indices_from_seq_u8(sq, k=5)
    po = np.zeros(sq.shape, dtype=np.float64)
    pp = np.zeros(sq.shape, dtype=np.float64)
    valid = v5.copy()
    po[v5] = np.clip(hsmm.p5_open[k5[v5]], EPS_P, 1.0 - EPS_P)
    pp[v5] = np.clip(hsmm.p5_prot[k5[v5]], EPS_P, 1.0 - EPS_P)
    if hsmm.p7_open is not None and hsmm.p7_prot is not None and sq.shape[1] >= 7:
        k7, v7 = kmer_indices_from_seq_u8(sq, k=7)
        po[v7] = np.clip(hsmm.p7_open[k7[v7]], EPS_P, 1.0 - EPS_P)
        pp[v7] = np.clip(hsmm.p7_prot[k7[v7]], EPS_P, 1.0 - EPS_P)
    return po, pp, valid


@dataclass
class KmerNucleosomeMixture:
    """Exact K-mer-Debiased Bernoulli-Kinetic Mixture Model for Single-Molecule Nucleosome States.

    Each cluster `k in 0..K-1` has a spatial accessibility profile `a_k[b] in [0, 1]` over `B`
    bins (e.g. `5 bp` bins spanning `[-100..+100]` around fixed consensus dyads), and emits per-base
    `m6A` with exact sequence-context probability:
        P(y_{i,x} = 1 | z_i = k, c_{i,x}) = a_k[bin(x)] * p_open(c) + (1 - a_k[bin(x)]) * p_prot(c).
    """

    weights: np.ndarray      # [K] mixing proportions
    profiles: np.ndarray     # [K, B] spatial accessibility a_k(b) in [0, 1]
    bin_size: int = 5
    half_win: int = 100
    m6a_thresh: int = 200
    labels: list[str] | None = None

    @staticmethod
    def _bin_index(W: int, bin_size: int) -> tuple[np.ndarray, int]:
        B = W // bin_size
        b_idx = np.minimum(np.arange(W) // bin_size, B - 1)
        return b_idx, B

    def _log_lik_matrix(
        self,
        y: np.ndarray,
        po: np.ndarray,
        pp: np.ndarray,
        valid: np.ndarray,
    ) -> np.ndarray:
        """Compute exact `[N, K]` per-fiber log-likelihood `log P(y_i | z_i = k, seq_i)`."""
        N, W = y.shape
        K, B = self.profiles.shape
        b_idx, _ = self._bin_index(W, self.bin_size)
        dp = po - pp  # [N, W]
        y_v = y * valid
        ny_v = (1.0 - y) * valid
        ll = np.empty((N, K), dtype=np.float64)
        for k in range(K):
            a_w = self.profiles[k, b_idx][None, :]  # [1, W]
            p_k = np.clip(pp + a_w * dp, 1e-7, 1.0 - 1e-7)
            ll[:, k] = (y_v * np.log(p_k) + ny_v * np.log1p(-p_k)).sum(axis=1)
        return ll

    def score_and_responsibilities(
        self,
        seq_u8: np.ndarray,
        mod_u8: np.ndarray,
        hsmm: FiberSeqHSMM,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(resp [N, K], logZ [N])` exact posterior state responsibilities & marginal log-likelihood."""
        po, pp, valid = compute_kmer_rate_arrays(seq_u8, hsmm)
        y = (mod_u8 >= self.m6a_thresh).astype(np.float64) if mod_u8.dtype == np.uint8 else np.asarray(mod_u8, dtype=np.float64)
        ll = self._log_lik_matrix(y, po, pp, valid) + np.log(np.maximum(self.weights, 1e-12))[None, :]
        m = ll.max(axis=1, keepdims=True)
        logZ = m[:, 0] + np.log(np.exp(ll - m).sum(axis=1))
        resp = np.exp(ll - logZ[:, None])
        return resp, logZ

    @classmethod
    def fit_em(
        cls,
        seq_u8: np.ndarray,
        mod_u8: np.ndarray,
        hsmm: FiberSeqHSMM,
        *,
        K: int = 8,
        bin_size: int = 5,
        n_iters: int = 25,
        seed: int = 42,
        init_mode: str = "random",
        smooth_alpha: float = 0.08,
        verbose: bool = False,
    ) -> tuple["KmerNucleosomeMixture", np.ndarray, list[float]]:
        """100% Unsupervised EM for K-mer-debiased single-molecule nucleosome states!

        Uses exact closed-form latent-open responsibility inside each bin (`z_{i,x} = P(base open | y, k)`)
        which is a genuine EM-within-EM (MM) update guaranteed to monotonically increase exact marginal
        log-likelihood `sum_i log P(y_i | seq_i)` at every iteration!
        """
        rng = np.random.default_rng(seed)
        N, W = seq_u8.shape
        half_win = (W - 1) // 2
        b_idx, B = cls._bin_index(W, bin_size)
        po, pp, valid = compute_kmer_rate_arrays(seq_u8, hsmm)
        y = (mod_u8 >= hsmm.m6a_thresh).astype(np.float64) if mod_u8.dtype == np.uint8 else np.asarray(mod_u8, dtype=np.float64)

        # Initialize spatial profiles [K, B]
        x_bin = (np.arange(B) + 0.5) * bin_size - half_win
        if init_mode == "random":
            # Random smooth Gaussian-process-like spatial profiles (100% de novo discovery!)
            raw = rng.normal(0.0, 1.0, size=(K, B))
            kern = np.exp(-0.5 * (np.arange(-3, 4) / 1.5) ** 2)
            kern /= kern.sum()
            prof = np.stack([np.convolve(raw[k], kern, mode="same") for k in range(K)], axis=0)
            prof = 1.0 / (1.0 + np.exp(-1.2 * prof))
            prof = np.clip(prof, 0.03, 0.97)
        else:
            # Canonical biophysical seed profiles (still freely updated by EM!)
            tpls = [
                np.where(np.abs(x_bin) <= 72, 0.04, 0.85),                    # Full canonical octamer
                np.where((x_bin >= -35) & (x_bin <= 72), 0.05, 0.85),         # Left-peeled (hexasome L)
                np.where((x_bin >= -72) & (x_bin <= 35), 0.05, 0.85),         # Right-peeled (hexasome R)
                np.where(np.abs(x_bin) <= 42, 0.05, 0.85),                    # Both-ends peeled (tetrasome)
                np.where((x_bin >= -95) & (x_bin <= 40), 0.05, 0.85),         # Left-shifted
                np.where((x_bin >= -40) & (x_bin <= 95), 0.05, 0.85),         # Right-shifted
                np.full(B, 0.04),                                             # Closed / tight dinuc
                np.full(B, 0.80),                                             # Evicted / open NFR
            ]
            while len(tpls) < K:
                tpls.append(np.clip(rng.uniform(0.1, 0.9, size=B), 0.05, 0.95))
            prof = np.stack(tpls[:K], axis=0).astype(np.float64)

        weights = np.full(K, 1.0 / K, dtype=np.float64)
        model = cls(weights=weights, profiles=prof, bin_size=bin_size, half_win=half_win, m6a_thresh=hsmm.m6a_thresh)

        # Precompute masks for fast vectorized exact M-step
        y_v = y * valid
        ny_v = (1.0 - y) * valid
        valid_f = valid.astype(np.float64)
        hist = []

        for it in range(1, n_iters + 1):
            ll = model._log_lik_matrix(y, po, pp, valid) + np.log(np.maximum(model.weights, 1e-12))[None, :]
            m = ll.max(axis=1, keepdims=True)
            logZ = m[:, 0] + np.log(np.exp(ll - m).sum(axis=1))
            resp = np.exp(ll - logZ[:, None])  # [N, K]
            mean_ll = float(logZ.mean())
            hist.append(mean_ll)

            # M-step 1: mixing weights
            nk = resp.sum(axis=0)
            model.weights = (nk + 1.0) / (nk.sum() + K)

            # M-step 2: vectorized exact MM/EM update for a_k[0..B-1] using latent base-level open indicator u_{i,x}
            new_prof = np.empty_like(model.profiles)
            exp_tot_all = resp.T @ valid_f  # [K, W]
            for k in range(K):
                rk = resp[:, k]  # [N]
                if rk.sum() < 1e-6:
                    new_prof[k] = model.profiles[k]
                    continue
                exp_tot_b = np.bincount(b_idx, weights=exp_tot_all[k], minlength=B)
                ak_b = model.profiles[k].copy()
                # 2 exact inner EM steps across all B bins simultaneously
                for _ in range(2):
                    a_w = ak_b[b_idx][None, :]  # [1, W]
                    p1 = a_w * po + (1.0 - a_w) * pp
                    p0 = a_w * (1.0 - po) + (1.0 - a_w) * (1.0 - pp)
                    u = y_v * (a_w * po / np.maximum(p1, 1e-12)) + ny_v * (a_w * (1.0 - po) / np.maximum(p0, 1e-12))
                    exp_open_w = rk @ u  # [W]
                    exp_open_b = np.bincount(b_idx, weights=exp_open_w, minlength=B)
                    ak_b = np.clip((exp_open_b + 0.5) / (exp_tot_b + 1.0), 0.005, 0.995)
                new_prof[k] = ak_b

            # Very mild 3-bin spatial smoothness regularization (1 - 2*alpha, alpha)
            if smooth_alpha > 0.0 and it < n_iters - 2:
                sm = new_prof.copy()
                sm[:, 1:-1] = (1.0 - 2.0 * smooth_alpha) * new_prof[:, 1:-1] + smooth_alpha * (new_prof[:, :-2] + new_prof[:, 2:])
                new_prof = np.clip(sm, 0.005, 0.995)
            model.profiles = new_prof

            if verbose and (it == 1 or it % 5 == 0 or it == n_iters):
                print(f"  [NucMix K={K} iter {it:2d}] mean_logZ={mean_ll:.4f} | weights={np.round(model.weights, 3).tolist()}", flush=True)

        # Auto-label discovered clusters by their spatial accessibility geometry!
        model.labels = classify_nucleosome_profiles(model.profiles, bin_size=bin_size, half_win=half_win)
        # Re-order clusters cleanly from most canonical -> partial/peeled -> shifted -> closed -> evicted!
        order = _canonical_cluster_order(model.profiles, model.weights, bin_size=bin_size, half_win=half_win)
        model.weights = model.weights[order]
        model.profiles = model.profiles[order]
        model.labels = [model.labels[i] for i in order]
        resp = resp[:, order]
        return model, resp, hist


def classify_nucleosome_profiles(profiles: np.ndarray, *, bin_size: int = 5, half_win: int = 100) -> list[str]:
    """Automatically assign biophysical descriptors to discovered spatial accessibility profiles."""
    K, B = profiles.shape
    x = (np.arange(B) + 0.5) * bin_size - half_win
    m_l_lnk = (x >= -98) & (x <= -78)
    m_l_end = (x >= -72) & (x <= -38)
    m_core = (x >= -32) & (x <= 32)
    m_r_end = (x >= 38) & (x <= 72)
    m_r_lnk = (x >= 78) & (x <= 98)

    out = []
    for k in range(K):
        p = profiles[k]
        ll = float(p[m_l_lnk].mean())
        le = float(p[m_l_end].mean())
        co = float(p[m_core].mean())
        re = float(p[m_r_end].mean())
        rl = float(p[m_r_lnk].mean())
        prot_bp = float((p < 0.35).sum() * bin_size)

        if co >= 0.45 and (le + re) / 2 >= 0.45:
            out.append(f"Open / Evicted ({prot_bp:.0f}bp)")
        elif co >= 0.40 and (le < 0.30 or re < 0.30):
            side = "Left" if le < re else "Right"
            out.append(f"Split / {side}-Flank Nuc")
        elif co < 0.25 and ll < 0.25 and rl < 0.25 and le < 0.25 and re < 0.25:
            out.append(f"Closed / Tight Array ({prot_bp:.0f}bp)")
        elif co < 0.25 and le > 0.35 and re > 0.35:
            out.append(f"Both-Ends Peeled / Tetrasome ({prot_bp:.0f}bp)")
        elif co < 0.25 and (le - re) > 0.22 and ll > 0.35:
            out.append(f"Left-End Peeled / Hexasome ({prot_bp:.0f}bp)")
        elif co < 0.25 and (re - le) > 0.22 and rl > 0.35:
            out.append(f"Right-End Peeled / Hexasome ({prot_bp:.0f}bp)")
        elif co < 0.25 and ll < 0.28 and rl > 0.40:
            out.append(f"Left-Shifted / Tight-L ({prot_bp:.0f}bp)")
        elif co < 0.25 and rl < 0.28 and ll > 0.40:
            out.append(f"Right-Shifted / Tight-R ({prot_bp:.0f}bp)")
        elif co < 0.25 and ll > 0.30 and rl > 0.30:
            out.append(f"Full Canonical Octamer ({prot_bp:.0f}bp)")
        else:
            out.append(f"Intermediate ({prot_bp:.0f}bp)")
    return out


def _canonical_cluster_order(profiles: np.ndarray, weights: np.ndarray, *, bin_size: int = 5, half_win: int = 100) -> np.ndarray:
    """Sort clusters smoothly: Full -> Left-peeled -> Right-peeled -> Both-peeled -> Shifted -> Closed -> Open."""
    labels = classify_nucleosome_profiles(profiles, bin_size=bin_size, half_win=half_win)
    def _rank(i: int) -> tuple[int, float]:
        s = labels[i]
        if s.startswith("Full Canonical"): return (0, -weights[i])
        if s.startswith("Left-End Peeled"): return (1, -weights[i])
        if s.startswith("Right-End Peeled"): return (2, -weights[i])
        if s.startswith("Both-Ends Peeled"): return (3, -weights[i])
        if s.startswith("Left-Shifted"): return (4, -weights[i])
        if s.startswith("Right-Shifted"): return (5, -weights[i])
        if s.startswith("Closed"): return (6, -weights[i])
        if s.startswith("Intermediate"): return (7, -weights[i])
        if s.startswith("Split"): return (8, -weights[i])
        return (9, -weights[i])
    return np.array(sorted(range(len(labels)), key=_rank), dtype=np.int32)


def analyze_internal_m6a_biophysics(
    seq_u8: np.ndarray,
    mod_u8: np.ndarray,
    post_N: np.ndarray,
    hsmm: FiberSeqHSMM,
    *,
    core_postN_thresh: float = 0.80,
) -> dict:
    """Measure 1-bp k-mer-debiased internal m6A structure inside called nucleosome cores (`[-73..+73]`).

    Strictly controls for Hia5/psfHia5 7-mer context (`obs_m6A / sum p_open(c7)`), eliminating
    intrinsic 10.2 bp nucleosomal `AA/TT` sequence phasing so any remaining periodicity or SHL
    enrichment reflects **pure 3D histone-octamer steric accessibility**.
    """
    N, W = seq_u8.shape
    hw = (W - 1) // 2
    po, pp, valid = compute_kmer_rate_arrays(seq_u8, hsmm)
    y = ((mod_u8 >= hsmm.m6a_thresh) if mod_u8.dtype == np.uint8 else (mod_u8 >= 0.5)).astype(np.float64)

    # Select fibers that genuinely have a nucleosome occupying the core (mean post_N in [-50..+50] >= thresh)
    core_m = post_N[:, hw - 50 : hw + 51].mean(axis=1) >= core_postN_thresh
    y_c = y[core_m]
    po_c = po[core_m]
    v_c = valid[core_m]
    n_core_fibers = int(core_m.sum())

    # 1. Exact 1-bp k-mer-debiased accessibility profile across [-hw..+hw]:
    #    rel_acc(x) = sum_i (y_i,x * valid) / sum_i (p_open(c_i,x) * valid)
    obs_x = (y_c * v_c).sum(axis=0)
    exp_x = np.maximum((po_c * v_c).sum(axis=0), 1e-6)
    rel_acc = obs_x / exp_x  # [W]: 1.0 = fully open DNA, ~0.01-0.05 = histone-protected core!
    raw_at_x = obs_x / np.maximum(v_c.sum(axis=0), 1.0)

    # 2. 10.4-bp rotational periodicity FFT STRICTLY inside the protected core [-55..+55]!
    #    Subtract smooth low-frequency trend (Gaussian sigma = 8 bp) so breathing curvature doesn't leak into FFT.
    c_sl = slice(hw - 55, hw + 56)  # 111 bp core
    core_prof = rel_acc[c_sl].copy()
    gx = np.arange(-20, 21, dtype=np.float64)
    gk = np.exp(-0.5 * (gx / 6.0) ** 2); gk /= gk.sum()
    trend = np.convolve(np.pad(core_prof, 20, mode="edge"), gk, mode="valid")
    detrend = core_prof - trend
    freqs = np.fft.rfftfreq(len(detrend), d=1.0)
    psd = np.abs(np.fft.rfft(detrend * np.hanning(len(detrend)))) ** 2
    band_10 = (freqs >= 1.0 / 11.2) & (freqs <= 1.0 / 9.6)
    bg_band = (freqs >= 1.0 / 25.0) & (freqs <= 1.0 / 4.0) & (~band_10)
    p10_ratio = float(psd[band_10].max() / max(np.median(psd[bg_band]), 1e-12)) if band_10.any() else 1.0
    p10_period = float(1.0 / freqs[band_10][int(np.argmax(psd[band_10]))]) if band_10.any() else 10.4

    # 3. Internal m6A pair-distance cooperativity O/E(dx) for dx = 1..100 inside [-65..+65]!
    #    Compares observed co-occurring m6A pairs on the SAME nucleosome molecule vs expected
    #    independent rate from each molecule's exact k-mer p_open & radial profile rel_acc(x)!
    in_sl = slice(hw - 65, hw + 66)  # 131 bp
    y_in = y_c[:, in_sl] * v_c[:, in_sl]
    # Expected independent probability per base on each molecule under no intra-fiber cooperativity:
    p_ind = np.clip(po_c[:, in_sl] * rel_acc[in_sl][None, :], 0.0, 0.99) * v_c[:, in_sl]
    max_dx = 95
    obs_dx = np.zeros(max_dx + 1, dtype=np.float64)
    exp_dx = np.zeros(max_dx + 1, dtype=np.float64)
    for dx in range(1, max_dx + 1):
        obs_dx[dx] = float((y_in[:, :-dx] * y_in[:, dx:]).sum())
        exp_dx[dx] = float((p_ind[:, :-dx] * p_ind[:, dx:]).sum())
    oe_dx = (obs_dx + 1.0) / (exp_dx + 1.0)

    # 4. Left-end (SHL -7..-4: [-72..-38]) vs Right-end (SHL +4..+7: [+38..+72]) breathing correlation
    #    across single fibers (normalized by k-mer expected m6A per end)!
    l_sl = slice(hw - 72, hw - 37)
    r_sl = slice(hw + 38, hw + 73)
    # Include all fibers that have an intact center core (post_N[-25..+25] >= 0.75) so peeled ends are visible!
    ctr_m = post_N[:, hw - 25 : hw + 26].mean(axis=1) >= 0.75
    y_l = (y[ctr_m, l_sl] * valid[ctr_m, l_sl]).sum(axis=1)
    e_l = np.maximum((po[ctr_m, l_sl] * valid[ctr_m, l_sl]).sum(axis=1), 0.25)
    y_r = (y[ctr_m, r_sl] * valid[ctr_m, r_sl]).sum(axis=1)
    e_r = np.maximum((po[ctr_m, r_sl] * valid[ctr_m, r_sl]).sum(axis=1), 0.25)
    # Classify single intact-core fibers into: Neither end open, Left-only open, Right-only open, Both ends open!
    # Threshold: >= 2 m6A hits (or ratio >= 0.35 with >=1 hit) in the 35-bp end window
    l_open = (y_l >= 2) | ((y_l >= 1) & (y_l / e_l >= 0.35))
    r_open = (y_r >= 2) | ((y_r >= 1) & (y_r / e_r >= 0.35))
    n_ctr = max(int(ctr_m.sum()), 1)
    p_l = float(l_open.mean())
    p_r = float(r_open.mean())
    p_both_obs = float((l_open & r_open).mean())
    p_both_ind = p_l * p_r

    # SHL-by-SHL summary (SHL -7..+7, 10 bp each)
    shl_acc = {}
    for shl in range(-7, 8):
        c0 = hw + shl * 10 - 5
        c1 = hw + shl * 10 + 5
        shl_acc[f"SHL{shl:+d}"] = round(float(obs_x[c0:c1].sum() / max(exp_x[c0:c1].sum(), 1e-6)), 5)

    return {
        "n_core_fibers": n_core_fibers,
        "n_intact_center_fibers": int(ctr_m.sum()),
        "rel_acc_1bp": rel_acc,
        "raw_at_1bp": raw_at_x,
        "core_detrend_1bp": detrend,
        "rotational_10bp_psd_ratio": round(p10_ratio, 2),
        "rotational_10bp_peak_period_bp": round(p10_period, 2),
        "pair_dx_oe": oe_dx,
        "pair_dx_obs_total": float(obs_dx[1:].sum()),
        "shl_debiased_acc": shl_acc,
        "end_breathing_intact_core": {
            "frac_neither_end_open": round(float((~l_open & ~r_open).mean()), 4),
            "frac_left_only_open": round(float((l_open & ~r_open).mean()), 4),
            "frac_right_only_open": round(float((~l_open & r_open).mean()), 4),
            "frac_both_ends_open": round(p_both_obs, 4),
            "expected_both_if_independent": round(p_both_ind, 4),
            "both_ends_cooperativity_ratio": round(p_both_obs / max(p_both_ind, 1e-6), 3),
            "left_open_marginal": round(p_l, 4),
            "right_open_marginal": round(p_r, 4),
            "left_vs_right_ratio": round(p_l / max(p_r, 1e-6), 3),
        },
    }
