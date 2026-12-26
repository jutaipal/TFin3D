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
    admc2_to_adm,
    admc2_to_pfm,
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

    def test_admc2_to_pfm_and_adm_conversion_and_motifscan_interop(self):
        # Test on a real ENA pilot .admc2 (MAX_rederived.admc2) and a plain v0.2 .pfmc2 fallback
        max_admc2 = PFMC2_DIR / 'selex_admc2_pilot' / 'MAX_rederived.admc2'
        if not max_admc2.exists():
            self.skipTest('MAX_rederived.admc2 not present')
        rec = parse_pfmc2_file(max_admc2)
        W = rec.width

        with tempfile.TemporaryDirectory() as td:
            p_pfm = Path(td) / 'MAX.pfm'
            p_adm = Path(td) / 'MAX.adm'
            pfm_arr = admc2_to_pfm(max_admc2, p_pfm)
            adm_dict = admc2_to_adm(max_admc2, p_adm, decimals=4)

            self.assertEqual(pfm_arr.shape, (4, W))
            self.assertEqual(adm_dict['mono'].shape, (4, W))
            self.assertEqual(adm_dict['trans'].shape, (16, W - 1))

            # Conditional transitions P(Y | X) must sum to 1 for every X in {A, C, G, T} and every step j
            for a in range(4):
                np.testing.assert_allclose(adm_dict['trans'][a * 4:(a + 1) * 4, :].sum(axis=0), 1.0, atol=1e-6)

            # On gated independent interior steps (e.g. step index 4 -> step 5, MI == 0), P(Y | X) == P(Y) for all X
            self.assertEqual(rec.dinuc.mi_bits[4], 0.0)
            for a in range(4):
                np.testing.assert_allclose(adm_dict['trans'][a * 4:(a + 1) * 4, 4], adm_dict['mono'][:, 5], atol=1e-4)

            # Verify direct interoperability with tss_motif.read_pfm and tss_motif.read_adm if installed
            try:
                import tss_motif as tm
            except ImportError:
                tm = None
            if tm is not None:
                pfm_read = tm.read_pfm(str(p_pfm))
                adm_read = tm.read_adm(str(p_adm))
                np.testing.assert_allclose(pfm_read, pfm_arr, atol=1e-4)
                np.testing.assert_allclose(adm_read['mono'], adm_dict['mono'], atol=1e-3)
                np.testing.assert_allclose(adm_read['trans'], adm_dict['trans'], atol=1e-3)

            # Plain v0.2 .pfmc2 fallback -> .adm has exact independent transitions everywhere
            spi1_v02 = PFMC2_DIR / 'catalogue_v4' / 'run' / 'SPI1_ID-0123' / 'SPI1_8E3K.pfmc2'
            if spi1_v02.exists():
                p_adm_v02 = Path(td) / 'SPI1_v02.adm'
                adm_v02 = admc2_to_adm(spi1_v02, p_adm_v02)
                for a in range(4):
                    np.testing.assert_allclose(adm_v02['trans'][a * 4:(a + 1) * 4, :], adm_v02['mono'][:, 1:], atol=1e-6)

    def test_boltzmann_ism_eliminates_saturation_false_positives(self):
        from admc2 import fit_denoised_dinuc_from_boltzmann_ism

        rng = np.random.default_rng(123)
        W = 5
        # Strong saturated motif: cols 0,1,2,3,4 independent except step 2 (cols 2,3) has true AA/TT coupling
        # Cols 0,1 have two substantial bases (0.55/0.35) near Boltzmann floor/ceiling curvature -> raw ISM FP!
        mono_p = np.array([
            [0.55, 0.55, 0.45, 0.45, 0.55],
            [0.35, 0.35, 0.05, 0.05, 0.35],
            [0.05, 0.05, 0.05, 0.05, 0.05],
            [0.05, 0.05, 0.45, 0.45, 0.05],
        ], dtype=np.float64)
        e_mono = np.log(mono_p)
        # Build synthetic 2-bp Boltzmann sigmoid activities y = sigmoid(2.2 + 3.0*(e1+e2) + coupling) across 8 backgrounds
        n_bg = 8
        y_bg = np.zeros((W - 1, 4, 4, n_bg), dtype=np.float64)
        for j in range(W - 1):
            for a in range(4):
                for b in range(4):
                    eta = 2.2 + 3.0 * (e_mono[a, j] - e_mono[:, j].max()) + 3.0 * (e_mono[b, j + 1] - e_mono[:, j + 1].max())
                    if j == 2:
                        if (a == 0 and b == 0) or (a == 3 and b == 3):
                            eta += 2.5
                        elif (a == 0 and b == 3) or (a == 3 and b == 0):
                            eta -= 2.5
                    y_bg[j, a, b, :] = 1.0 / (1.0 + np.exp(-eta)) + rng.normal(0.0, 0.008, size=n_bg)

        # Raw occupancy ISM falsely flags saturated independent steps!
        dd_raw = np.zeros((16, W - 1), dtype=np.float64)
        dd_se = np.zeros((16, W - 1), dtype=np.float64)
        for j in range(W - 1):
            a0, b0 = int(np.argmax(mono_p[:, j])), int(np.argmax(mono_p[:, j + 1]))
            yj = y_bg[j]
            dd = yj - yj[:, b0:b0 + 1, :] - yj[a0:a0 + 1, :, :] + yj[a0:a0 + 1, b0:b0 + 1, :]
            dd_raw[:, j] = dd.mean(axis=2).ravel()
            dd_se[:, j] = (dd.std(axis=2, ddof=1) / np.sqrt(n_bg)).ravel()
        _, diag_raw = fit_denoised_dinuc_from_energy_residuals(mono_p, dd_raw, dd_se=dd_se, beta_scale=5.5, min_mi_bits=0.05)
        self.assertGreater(len(diag_raw['active_steps']), 1)  # raw occupancy suffers saturation FPs

        # ProBound forward Boltzmann free-energy ISM recovers ONLY step 3 (index 2) with zero FPs!
        blk_pb, diag_pb = fit_denoised_dinuc_from_boltzmann_ism(mono_p, y_bg, y0=0.0)
        self.assertEqual(diag_pb['active_steps'], [3])
        self.assertGreater(blk_pb.mi_bits[2], 0.30)
        for j in (0, 1, 3):
            self.assertEqual(blk_pb.mi_bits[j], 0.0)

    def test_select_canonical_selex_motif_guards(self):
        from selex_to_admc2 import select_canonical_selex_motif

        def _mk(cons: str, fold: float, contam: bool = False) -> dict:
            c = np.full((4, len(cons)), 1.0)
            for j, ch in enumerate(cons):
                c['ACGT'.index(ch), j] = 100.0
            return dict(counts=c, fold=fold, best_match=dict(contamination=dict(warning=contam)))

        # 1. Rejects poly-G homopolymer artifact in favor of real ETS motif
        chosen = select_canonical_selex_motif([_mk('GGGGGGGGGG', 5.7), _mk('TTCCGGAA', 42.0)])
        self.assertEqual(chosen['counts'].shape[1], 8)

        # 2. Avoids W=19 fold=inf adapter-extended seed in favor of W=13 canonical SPI1 core
        chosen2 = select_canonical_selex_motif([_mk('AAAAAGAGGAAGTAAGGTC', float('inf')), _mk('AAAAAGCGGAAGT', 2671.9)])
        self.assertEqual(chosen2['counts'].shape[1], 13)

        # 3. Retains genuine wide dimeric box (SRF W=18, fold=6054) when only weak/artifact short motifs exist
        chosen3 = select_canonical_selex_motif([_mk('ATGCCCATATATGGTCAT', 6054.6), _mk('CACCGAACAC', 4.5)])
        self.assertEqual(chosen3['counts'].shape[1], 18)


if __name__ == '__main__':
    unittest.main()
