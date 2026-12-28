"""Biophysical unit tests for `fiberseq_diffusion_detector.py` (3D Chromatin Diffusion & Pore-Size Burial)."""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fiberseq_diffusion_detector import (
    KmerHazardModel,
    check_dose_linearity,
    compare_microdomain_burial,
    compute_oriented_anchor_linker_wave,
    decompose_linkers_2d,
    estimate_local_hazard,
    estimate_pore_burial_index,
    fit_chromosome_burial_scaling,
)
from fiberseq_hsmm import FiberSeqHSMM, _default_duration_probs


def _make_synthetic_kmer_model(rng: np.random.Generator, *, k: int = 5, spread: float = 1.4, label: str = "synth") -> KmerHazardModel:
    """Create a realistic strongly sequence-biased enzyme model (~150x-300x dynamic range)."""
    n_k = 4 ** (k - 1)
    # Build GC-correlated log catalytic rate + epistasis
    gc = np.zeros(n_k, dtype=np.float64)
    for idx in range(n_k):
        tmp = idx
        c = 0
        for _ in range(k - 1):
            b = tmp & 3
            if b in (1, 2):
                c += 1
            tmp >>= 2
        gc[idx] = c / (k - 1)
    log_lam = -1.6 + 2.2 * (gc - 0.5) + rng.normal(0.0, spread * 0.35, size=n_k)
    lam = np.exp(log_lam)
    p_open = np.clip(1.0 - np.exp(-lam), 1e-4, 0.95)
    return KmerHazardModel.from_p_open(p_open, k=k, label=label)


def _sim_m6a_from_hazard(
    rng: np.random.Generator,
    seq_u8: np.ndarray,
    kmodel: KmerHazardModel,
    lam_scalar_or_arr: float | np.ndarray,
    n_fibers: int,
) -> np.ndarray:
    """Simulate binary PacBio m6A uint8 (`0` or `240`) from exact `1 - exp(-Lambda * kappa(c))`."""
    kap, val = kmodel.kappa_for_seq(seq_u8)
    u = np.asarray(lam_scalar_or_arr, dtype=np.float64) * kap
    p = np.where(val, 1.0 - np.exp(-np.clip(u, 0.0, 50.0)), 0.0)
    if p.ndim == 1:
        p = np.broadcast_to(p[None, :], (n_fibers, len(seq_u8)))
    draws = rng.random(p.shape) < p
    return np.where(draws, np.uint8(240), np.uint8(0))


def _rand_seq(rng: np.random.Generator, length: int, gc_prob: float = 0.5) -> np.ndarray:
    p_at = 0.5 * (1.0 - gc_prob)
    p_gc = 0.5 * gc_prob
    return rng.choice(np.array([0, 1, 2, 3], dtype=np.uint8), size=length, p=[p_at, p_gc, p_gc, p_at])


class TestFiberSeqDiffusionDetector(unittest.TestCase):
    def test_kmer_hazard_recovers_true_lambda_under_strong_gc_confounding(self) -> None:
        rng = np.random.default_rng(101)
        km = _make_synthetic_kmer_model(rng, k=5, spread=1.5)

        seq_at = _rand_seq(rng, 600, gc_prob=0.25)
        seq_gc = _rand_seq(rng, 600, gc_prob=0.75)

        for true_lam in (0.12, 0.45, 1.40):
            m_at = _sim_m6a_from_hazard(rng, seq_at, km, true_lam, n_fibers=80)
            m_gc = _sim_m6a_from_hazard(rng, seq_gc, km, true_lam, n_fibers=80)
            est_at = estimate_local_hazard(seq_at, m_at, km)
            est_gc = estimate_local_hazard(seq_gc, m_gc, km)

            # Raw p_m6A is wildly confounded by GC (~2x-3x higher on GC-rich DNA)
            self.assertGreater(est_gc.p_raw, est_at.p_raw * 1.4)
            # Yet k-mer-debiased hazard recovers true_lam accurately on BOTH sequences!
            self.assertAlmostEqual(est_at.lambda_hat, true_lam, delta=true_lam * 0.08)
            self.assertAlmostEqual(est_gc.lambda_hat, true_lam, delta=true_lam * 0.08)
            # Analytical SE is well-calibrated (error within 3.5 SE)
            self.assertLess(abs(est_at.log_lambda_hat - math.log(true_lam)), 3.5 * est_at.log_lambda_se + 0.03)
            self.assertLess(abs(est_gc.log_lambda_hat - math.log(true_lam)), 3.5 * est_gc.log_lambda_se + 0.03)

    def test_pure_dose_reduction_gives_unit_slope_and_zero_burial(self) -> None:
        rng = np.random.default_rng(202)
        km = _make_synthetic_kmer_model(rng, k=5)

        d_high = 1.80
        d_low = 0.36  # exact 0.20x dose reduction, SAME hydrodynamic radius!
        haz_high, haz_low = [], []

        for i in range(40):
            gc = 0.30 + 0.40 * (i / 39.0)
            tau_open = float(np.exp(rng.uniform(-0.9, 0.7)))  # 5x range in 1D openness
            sq = _rand_seq(rng, 400, gc_prob=gc)
            m_hi = _sim_m6a_from_hazard(rng, sq, km, d_high * tau_open, n_fibers=60)
            m_lo = _sim_m6a_from_hazard(rng, sq, km, d_low * tau_open, n_fibers=60)
            haz_high.append(estimate_local_hazard(sq, m_hi, km))
            haz_low.append(estimate_local_hazard(sq, m_lo, km))

        cal = check_dose_linearity(haz_low, haz_high)
        self.assertEqual(cal.n_loci, 40)
        self.assertAlmostEqual(cal.dose_ratio, d_low / d_high, delta=0.015)
        self.assertAlmostEqual(cal.log_slope_gamma, 1.0, delta=0.06)
        self.assertGreater(cal.r2, 0.97)
        self.assertFalse(cal.saturation_bias_detected)

        # Even if passed into burial detector, pure dose change yields B(x) == 0 everywhere!
        bur = estimate_pore_burial_index(haz_low, haz_high, r_small_nm=2.6, r_large_nm=5.6)
        self.assertTrue(np.all(bur.valid))
        self.assertLess(float(np.abs(np.mean(bur.burial_B))), 0.02)
        self.assertLess(float(np.std(bur.burial_B)), 0.08)

    def test_3d_size_exclusion_recovers_exact_pore_size_independent_of_1d_openness_and_enzyme_bias(self) -> None:
        rng = np.random.default_rng(303)
        # Deliberately give small and large probes DIFFERENT k-mer preferences & global doses!
        km_small = _make_synthetic_kmer_model(rng, k=5, spread=1.4, label="small_probe")
        km_large = _make_synthetic_kmer_model(rng, k=5, spread=1.2, label="large_probe")

        r_small = 2.6
        r_large = 5.6
        delta_r = r_large - r_small  # 3.0 nm
        d_small = 0.85
        d_large = 1.35

        # Three chromatin pore regimes: Surface (xi=inf), Euchromatin (xi=9 nm), Buried (xi=4 nm)
        regimes = [
            ("surface", math.inf, 12),
            ("euchrom", 9.0, 12),
            ("buried", 4.0, 12),
        ]
        haz_s, haz_l, labels, ref_flags = [], [], [], []
        for name, xi, count in regimes:
            for _ in range(count):
                sq = _rand_seq(rng, 500, gc_prob=float(rng.uniform(0.32, 0.68)))
                tau_open = float(np.exp(rng.uniform(-0.7, 0.7)))  # strong confounding 1D openness!
                ex_s = 1.0 if math.isinf(xi) else math.exp(-r_small / xi)
                ex_l = 1.0 if math.isinf(xi) else math.exp(-r_large / xi)
                m_s = _sim_m6a_from_hazard(rng, sq, km_small, d_small * tau_open * ex_s, n_fibers=70)
                m_l = _sim_m6a_from_hazard(rng, sq, km_large, d_large * tau_open * ex_l, n_fibers=70)
                haz_s.append(estimate_local_hazard(sq, m_s, km_small))
                haz_l.append(estimate_local_hazard(sq, m_l, km_large))
                labels.append(name)
                ref_flags.append(name == "surface")

        res = estimate_pore_burial_index(
            haz_l, haz_s, r_small_nm=r_small, r_large_nm=r_large, ref_mask=np.asarray(ref_flags, dtype=bool)
        )
        lab_arr = np.asarray(labels)
        b_surf = float(np.mean(res.burial_B[lab_arr == "surface"]))
        b_euch = float(np.mean(res.burial_B[lab_arr == "euchrom"]))
        b_buri = float(np.mean(res.burial_B[lab_arr == "buried"]))

        self.assertAlmostEqual(b_surf, 0.0, delta=0.03)
        self.assertAlmostEqual(b_euch, delta_r / 9.0, delta=0.05)   # exact = 0.333
        self.assertAlmostEqual(b_buri, delta_r / 4.0, delta=0.06)   # exact = 0.750

        xi_euch = float(np.median(res.pore_size_xi_nm[lab_arr == "euchrom"]))
        xi_buri = float(np.median(res.pore_size_xi_nm[lab_arr == "buried"]))
        self.assertAlmostEqual(xi_euch, 9.0, delta=1.2)
        self.assertAlmostEqual(xi_buri, 4.0, delta=0.45)

    def test_unsupervised_kmer_fit_and_npz_roundtrip(self) -> None:
        rng = np.random.default_rng(404)
        km_true = _make_synthetic_kmer_model(rng, k=5, spread=1.2)
        sq = _rand_seq(rng, 2500, gc_prob=0.5)
        m = _sim_m6a_from_hazard(rng, sq, km_true, 0.9, n_fibers=80)
        km_fit = KmerHazardModel.fit_unsupervised(sq, m, k=5, label="roundtrip")

        r = float(np.corrcoef(np.log(km_true.kappa), np.log(km_fit.kappa))[0, 1])
        self.assertGreater(r, 0.96)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "kmer_model.npz"
            km_fit.save_npz(p)
            km_re = KmerHazardModel.load_npz(p)
            self.assertEqual(km_re.k, km_fit.k)
            self.assertEqual(km_re.label, "roundtrip")
            np.testing.assert_allclose(km_re.kappa, km_fit.kappa)

    def test_chromosome_scaling_sublinear_vs_linear_zero_exclusion(self) -> None:
        rng = np.random.default_rng(505)
        names = [f"chr{i}" for i in range(1, 23)]
        lengths_bp = np.linspace(45e6, 248e6, 22)

        # Sublinear scaling: Y ~ L^0.72
        y_sub = 10.0 * (lengths_bp / 1e6) ** 0.72 * np.exp(rng.normal(0.0, 0.04, size=22))
        rep_sub = fit_chromosome_burial_scaling(names, lengths_bp, y_sub, n_boot=400)
        self.assertEqual(rep_sub.n_chromosomes, 22)
        assert rep_sub.powerlaw_exponent_alpha is not None
        assert rep_sub.powerlaw_p_vs_1 is not None
        self.assertAlmostEqual(rep_sub.powerlaw_exponent_alpha, 0.72, delta=0.06)
        self.assertFalse(rep_sub.ci95_includes_1)
        self.assertLess(rep_sub.powerlaw_p_vs_1, 1e-4)

        # Linear null: Y ~ L^1.00
        y_lin = 10.0 * (lengths_bp / 1e6) ** 1.00 * np.exp(rng.normal(0.0, 0.04, size=22))
        rep_lin = fit_chromosome_burial_scaling(names, lengths_bp, y_lin, n_boot=400)
        assert rep_lin.powerlaw_exponent_alpha is not None
        self.assertAlmostEqual(rep_lin.powerlaw_exponent_alpha, 1.00, delta=0.06)
        self.assertTrue(rep_lin.ci95_includes_1)

        # Signed burial scaling B ~ 0.35 * log10(L_Mb), centered around 0 across small..large chroms
        b_chr = -0.75 + 0.35 * np.log10(lengths_bp / 1e6) + rng.normal(0.0, 0.02, size=22)
        rep_b = fit_chromosome_burial_scaling(names, lengths_bp, b_chr, n_boot=400)
        self.assertIsNone(rep_b.powerlaw_exponent_alpha)  # signed values -> semilog/linear only
        self.assertAlmostEqual(rep_b.semilog_slope, 0.35, delta=0.06)
        self.assertGreater(rep_b.semilog_r2, 0.90)

    def test_2d_linker_decomposition_and_oriented_anchor_wave(self) -> None:
        rng = np.random.default_rng(606)
        km = _make_synthetic_kmer_model(rng, k=5, spread=0.7)
        hsmm = FiberSeqHSMM(
            p5_open=km.p_open.copy(),
            p5_prot=np.clip(km.p_open * 0.03, 1e-4, 0.05),
            dur_N=_default_duration_probs(85, 205, 147.0, 12.0),
            dur_F=_default_duration_probs(10, 60, 25.0, 8.0),
        )

        # Build a 1,600 bp fiber with anchor at 800 bp and radially decaying open linkers on + side
        L = 1600
        sq = _rand_seq(rng, L, gc_prob=0.5)
        lam_prof = np.full(L, 0.02, dtype=np.float64)
        # Anchor open bubble [775..825]
        lam_prof[775:825] = 2.0
        # Linkers on + side: +1 [975..1025] (high), +2 [1175..1225] (med), +3 [1375..1425] (low)
        lam_prof[975:1025] = 2.2
        lam_prof[1175:1225] = 1.1
        lam_prof[1375:1425] = 0.55
        # Linkers on - side: -1 [575..625] (high), -2 [375..425] (low)
        lam_prof[575:625] = 1.8
        lam_prof[375:425] = 0.70

        m = _sim_m6a_from_hazard(rng, sq, km, lam_prof, n_fibers=45)

        dec2d = decompose_linkers_2d(sq, m, hsmm, km, switch_pen=2.5, min_width=15)
        self.assertGreater(len(dec2d["width_bp"]), 150)
        self.assertAlmostEqual(float(np.median(dec2d["width_bp"])), 50.0, delta=15.0)

        wave_plus = compute_oriented_anchor_linker_wave(sq, m, 800, hsmm, km, strand=+1, max_linkers=3)
        wave_minus = compute_oriented_anchor_linker_wave(sq, m, 800, hsmm, km, strand=-1, max_linkers=3)
        med_p1 = float(np.median(wave_plus[+1]["lambda_hat"]))
        med_p2 = float(np.median(wave_plus[+2]["lambda_hat"]))
        med_p3 = float(np.median(wave_plus[+3]["lambda_hat"]))
        self.assertGreater(med_p1, med_p2 * 1.4)
        self.assertGreater(med_p2, med_p3 * 1.3)
        # Minus-strand orientation swaps biological +1 and -1 exactly!
        self.assertAlmostEqual(float(np.median(wave_minus[-1]["lambda_hat"])), med_p1, delta=1e-9)

        # Width-stratified microdomain comparison
        w_a = np.concatenate([np.full(40, 25.0), np.full(40, 80.0)])
        w_b = np.concatenate([np.full(40, 25.0), np.full(40, 80.0)])
        b_a = rng.normal(-0.20, 0.08, size=80)  # surface enhancers
        b_b = rng.normal(+0.25, 0.08, size=80)  # buried promoters
        cmp = compare_microdomain_burial(b_a, b_b, label_a="enhancer", label_b="promoter", width_a=w_a, width_b=w_b)
        self.assertLess(cmp["overall"]["delta_a_minus_b"], -0.35)
        self.assertLess(cmp["overall"]["mwu_p"], 1e-10)
        # Confirm both matched width bins ([15,35) and [60,100)) isolate the signal
        bin_25 = cmp["by_width_bin"][0]
        bin_80 = cmp["by_width_bin"][2]
        self.assertEqual(bin_25["n_a"], 40)
        self.assertEqual(bin_80["n_a"], 40)
        self.assertLess(bin_25["delta_a_minus_b"], -0.35)
        self.assertLess(bin_80["delta_a_minus_b"], -0.35)


if __name__ == "__main__":
    unittest.main()
