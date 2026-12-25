"""Unit tests for ADMC2 (PFMC2 v0.4) denoised adjacent-dinucleotide extension."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PFMC2_DIR = Path(__file__).resolve().parent
if str(PFMC2_DIR) not in sys.path:
    sys.path.insert(0, str(PFMC2_DIR))

from admc2 import (  # noqa: E402
    Admc2DinucBlock,
    chi2_sf_df9,
    compute_admc2_pmi_tables,
    fit_denoised_dinuc_from_counts,
    fit_denoised_dinuc_from_energy_residuals,
    sample_admc2_instance,
    score_windows_admc2,
)
from generate_pfmc2 import _write_pfmc2  # noqa: E402
from steric_envelope import StericEnvelope  # noqa: E402
from steric_kernel import parse_pfmc2_file  # noqa: E402


class TestAdmc2(unittest.TestCase):
    def test_chi2_df9_survival_known_quantiles(self):
        # Known exact chi2(df=9) critical values: 16.919 -> p=0.05, 21.666 -> p=0.01, 27.877 -> p=0.001
        self.assertAlmostEqual(chi2_sf_df9(0.0), 1.0, places=6)
        self.assertAlmostEqual(chi2_sf_df9(16.919), 0.05, places=3)
        self.assertAlmostEqual(chi2_sf_df9(21.666), 0.01, places=3)
        self.assertAlmostEqual(chi2_sf_df9(27.877), 0.001, places=4)

    def test_denoising_keeps_true_coupled_step_and_replaces_independent_steps(self):
        rng = np.random.default_rng(42)
        W = 8
        N = 1000
        # Build true synthetic motif: columns 0..7 independent EXCEPT step (3, 4) which strongly couples AA & TT
        mono_p = np.array([
            [0.70, 0.10, 0.10, 0.45, 0.45, 0.10, 0.70, 0.10],
            [0.10, 0.70, 0.10, 0.05, 0.05, 0.70, 0.10, 0.10],
            [0.10, 0.10, 0.70, 0.05, 0.05, 0.10, 0.10, 0.70],
            [0.10, 0.10, 0.10, 0.45, 0.45, 0.10, 0.10, 0.10],
        ], dtype=np.float64)
        # Sample N sequences: cols 0,1,2,3,5,6,7 independent; col 4 coupled to col 3 (if 3==A -> 4==A; if 3==T -> 4==T)
        seqs = np.zeros((N, W), dtype=np.int64)
        for j in range(W):
            if j == 4:
                for i in range(N):
                    if seqs[i, 3] == 0:
                        seqs[i, 4] = rng.choice(4, p=[0.88, 0.04, 0.04, 0.04])
                    elif seqs[i, 3] == 3:
                        seqs[i, 4] = rng.choice(4, p=[0.04, 0.04, 0.04, 0.88])
                    else:
                        seqs[i, 4] = rng.choice(4, p=mono_p[:, 4])
            else:
                seqs[:, j] = rng.choice(4, size=N, p=mono_p[:, j])

        mono_counts = np.zeros((4, W), dtype=np.float64)
        for j in range(W):
            for b in range(4):
                mono_counts[b, j] = np.sum(seqs[:, j] == b)
        raw_dinuc = np.zeros((16, W - 1), dtype=np.float64)
        for j in range(W - 1):
            d_idx = seqs[:, j] * 4 + seqs[:, j + 1]
            for k in range(16):
                raw_dinuc[k, j] = np.sum(d_idx == k)

        block, diag = fit_denoised_dinuc_from_counts(mono_counts, raw_dinuc, fdr_alpha=1e-3, min_mi_bits=0.04)
        # Step 4 (1-based, index 3 -> pair cols 3,4) must be the ONLY active step!
        self.assertEqual(diag['active_steps'], [4])
        self.assertGreater(block.mi_bits[3], 0.30)
        for j in range(W - 1):
            if j != 3:
                self.assertEqual(block.mi_bits[j], 0.0)

        # Verify exact marginal preservation on ALL steps (both gated and active!)
        mp_emp = mono_counts / mono_counts.sum(axis=0, keepdims=True)
        dp = block.dinuc_probs()
        for j in range(W - 1):
            mat = dp[:, j].reshape(4, 4)
            np.testing.assert_allclose(mat.sum(axis=1), mp_emp[:, j], atol=1e-4)
            np.testing.assert_allclose(mat.sum(axis=0), mp_emp[:, j + 1], atol=1e-4)

        # Verify PMI is identically 0 on all independent steps and non-zero on step 3
        mono_lo, pmi = compute_admc2_pmi_tables(mono_counts, block)
        for j in range(W - 1):
            if j != 3:
                np.testing.assert_allclose(pmi[:, j], 0.0, atol=1e-12)
            else:
                # AA (0) and TT (15) should have positive PMI; AT (3) and TA (12) negative PMI
                self.assertGreater(pmi[0, 3], 0.5)
                self.assertGreater(pmi[15, 3], 0.5)
                self.assertLess(pmi[3, 3], -0.5)
                self.assertLess(pmi[12, 3], -0.5)

    def test_rc_scoring_symmetry_and_markov_sampling(self):
        rng = np.random.default_rng(7)
        W = 6
        mono_counts = np.array([
            [800, 100, 450, 450, 100, 100],
            [100, 700, 50,  50,  700, 100],
            [50,  100, 50,  50,  100, 700],
            [50,  100, 450, 450, 100, 100],
        ], dtype=np.float64)
        mp = mono_counts / mono_counts.sum(axis=0, keepdims=True)
        dd = np.zeros((16, W - 1), dtype=np.float64)
        # Couple step 2 (cols 2,3): favor AA (0) & TT (15), disfavor AT (3) & TA (12)
        dd[0, 2] = 0.45
        dd[15, 2] = 0.45
        dd[3, 2] = -0.45
        dd[12, 2] = -0.45
        block, diag = fit_denoised_dinuc_from_energy_residuals(mp, dd, beta_scale=4.0, min_mi_bits=0.04)
        self.assertEqual(diag['active_steps'], [3])

        mono_lo, pmi = compute_admc2_pmi_tables(mono_counts, block)
        seqs = rng.integers(0, 4, size=(20, 24), dtype=np.int64)
        seqs_rc = 3 - seqs[:, ::-1]
        sc_fwd = score_windows_admc2(seqs, mono_lo, pmi, reverse_complement=False)
        sc_rc_on_rc = score_windows_admc2(seqs_rc, mono_lo, pmi, reverse_complement=True)
        np.testing.assert_allclose(sc_fwd, sc_rc_on_rc[:, ::-1], atol=1e-10)

        # Markov sampling reproduces AA+TT enrichment at step 2
        samples = np.array([sample_admc2_instance(mp, block, rng) for _ in range(2000)])
        aa_tt = np.mean(((samples[:, 2] == 0) & (samples[:, 3] == 0)) | ((samples[:, 2] == 3) & (samples[:, 3] == 3)))
        self.assertGreater(aa_tt, 0.70)

    def test_write_and_parse_44row_admc2_roundtrip(self):
        W = 6
        matrix = [[250.0] * W for _ in range(4)]
        matrix[0][0] = 700.0; matrix[1][0] = 100.0; matrix[2][0] = 100.0; matrix[3][0] = 100.0
        rows12 = [['ND'] * W for _ in range(12)]
        geom = dict(pfm_position=3.2, phi=145.0, r=13.5, z=7.48)
        motif = dict(study='Jolma2013', motif_ID='ID-ADMC2')
        env = StericEnvelope(600, 12.5, 17.0, 1.0, 5.5, 7.0, 24.0, 48.0)

        mp = np.array(matrix) / np.sum(matrix, axis=0, keepdims=True)
        dd = np.zeros((16, W - 1), dtype=np.float64)
        dd[6, 1] = 0.6   # CG enrichment at step 1
        dd[9, 1] = -0.6  # GC depletion at step 1
        dinuc, _ = fit_denoised_dinuc_from_energy_residuals(mp, dd, beta_scale=4.0, min_mi_bits=0.04)

        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / 'test.admc2'
            _write_pfmc2(
                fp, matrix, rows12, geom, motif, 'ND', '1ABC', 'DNAproDB\t3.0',
                1, 'A', 'B', 'C', 0, 1, 0, 0,
                steric_envelope=env, groove_occlusion=None, admc2_dinuc=dinuc,
            )
            lines = fp.read_text().splitlines()
            self.assertEqual(len(lines), 44)
            self.assertEqual(lines[20].split('\t')[0], '0.4')
            rec = parse_pfmc2_file(fp)
            self.assertEqual(rec.format_version, '0.4')
            self.assertIsNotNone(rec.envelope)
            self.assertIsNotNone(rec.dinuc)
            self.assertEqual(rec.dinuc.n_steps, W - 1)
            self.assertTrue(rec.dinuc.active_steps[1])
            self.assertFalse(rec.dinuc.active_steps[0])
            np.testing.assert_allclose(rec.dinuc.mi_bits, dinuc.mi_bits, atol=1e-3)


if __name__ == '__main__':
    unittest.main()
