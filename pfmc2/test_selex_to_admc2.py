"""Unit tests for selex_to_admc2.py (FASTQ prep, existing-c2 B-DNA frame transfer, AF3 CIF ingestion, .admc2 output)."""
from __future__ import annotations

import gzip
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PFMC2_DIR = Path(__file__).resolve().parent
if str(PFMC2_DIR) not in sys.path:
    sys.path.insert(0, str(PFMC2_DIR))

from dna_motif_vector import B_TWIST  # noqa: E402
from selex_to_admc2 import (  # noqa: E402
    prepare_sequence_file,
    transfer_from_existing_c2,
)
from steric_kernel import parse_pfmc2_file  # noqa: E402


class TestSelexToAdmc2(unittest.TestCase):
    def test_prepare_sequence_file_fastq_gz(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fq = tmp / 'reads.fastq.gz'
            with gzip.open(fq, 'wt') as f:
                f.write('@r1\nACGTACGTACGT\n+\nIIIIIIIIIIII\n')
                f.write('@r2\nTTTTGGGGCCCC\n+\nIIIIIIIIIIII\n')
                f.write('@r3\nAAAACCCCGGGG\n+\nIIIIIIIIIIII\n')
            out = prepare_sequence_file(fq, tmp, 'sig', max_reads=2)
            lines = out.read_text().splitlines()
            self.assertEqual(lines, ['ACGTACGTACGT', 'TTTTGGGGCCCC'])

    def test_transfer_from_existing_c2_shift_and_rc_exactness(self):
        spi1_ref = PFMC2_DIR / 'catalogue_v4' / 'run' / 'SPI1_ID-0123' / 'SPI1_8E3K.pfmc2'
        if not spi1_ref.exists():
            self.skipTest('catalogue_v4 SPI1_8E3K.pfmc2 not present')
        ref = parse_pfmc2_file(spi1_ref)

        # 1. Exact identity query -> shift=0, rc=0, exact same Row 17
        res_id = transfer_from_existing_c2('SPI1', ref.counts)
        self.assertIsNotNone(res_id)
        self.assertAlmostEqual(res_id['alignment']['corr'], 1.0, places=3)

        # 2. Shifted sub-window (drop 2 bases on 5' end -> shift = +2, rc = 0)
        sub_fwd = ref.counts[:, 2:]
        res_sh = transfer_from_existing_c2('SPI1', sub_fwd)
        self.assertIsNotNone(res_sh)
        # Check exact delta relative to identity transfer on the same chosen ref file
        ref_chosen = parse_pfmc2_file(res_sh['source_file'])
        expected_pos = ref_chosen.pfm_position - res_sh['alignment']['shift']
        expected_phi = (ref_chosen.phi_deg - res_sh['alignment']['shift'] * B_TWIST) % 360.0
        self.assertAlmostEqual(res_sh['geom']['pfm_position'], expected_pos, places=4)
        self.assertAlmostEqual(res_sh['geom']['phi'], expected_phi, places=2)

        # 3. Reverse-complemented query -> rc = 1, exact B-DNA C2 dyad transform!
        rc_counts = ref.counts[::-1, ::-1]
        res_rc = transfer_from_existing_c2('SPI1', rc_counts)
        self.assertIsNotNone(res_rc)
        self.assertEqual(res_rc['alignment']['rc'], 1)
        ref_rc_chosen = parse_pfmc2_file(res_rc['source_file'])
        W_q = rc_counts.shape[1]
        sh = res_rc['alignment']['shift']
        exp_pos_rc = sh + W_q - ref_rc_chosen.pfm_position + 1.0
        exp_phi_rc = ((sh + W_q - 1.0) * B_TWIST - ref_rc_chosen.phi_deg + 180.0) % 360.0
        self.assertAlmostEqual(res_rc['geom']['pfm_position'], exp_pos_rc, places=4)
        self.assertAlmostEqual(res_rc['geom']['phi'], exp_phi_rc, places=2)

    def test_pilot_admc2_outputs_parse_cleanly(self):
        pilot_dir = PFMC2_DIR / 'selex_admc2_pilot'
        files = sorted(pilot_dir.glob('*.admc2')) if pilot_dir.exists() else []
        if not files:
            self.skipTest('No selex_admc2_pilot outputs yet')
        for fp in files:
            lines = [ln for ln in fp.read_text().splitlines() if ln.strip()]
            self.assertEqual(len(lines), 44, f'{fp.name}: expected 44 rows')
            rec = parse_pfmc2_file(fp)
            self.assertEqual(rec.format_version, '0.4')
            self.assertIsNotNone(rec.dinuc)
            self.assertEqual(rec.dinuc.n_steps, rec.width - 1)

    def test_probound_suffstat_and_fastread_energy_refinement(self):
        from selex_to_admc2 import refine_selex_energy_fastread, refine_selex_energy_suffstat

        rng = np.random.default_rng(7)
        true_eps = np.array([
            [ 0.0, -1.8, -2.2,  0.0,  0.0, -1.5],
            [-1.4, -2.0, -2.5, -2.1, -2.3, -1.7],
            [-1.6,  0.0,  0.0, -1.7, -1.9,  0.0],
            [-1.2, -1.6, -2.1, -2.0, -2.2, -1.4],
        ], dtype=np.float64)  # consensus A G G A A G
        ns = 0.01
        rhos = [(1, 1.0), (2, 1.7), (3, 2.3)]
        counts_by_r = []
        for r, rho in rhos:
            z = ns + np.exp(true_eps)
            q = (z ** rho)
            q /= q.sum(axis=0, keepdims=True)
            counts_by_r.append((r, q * 2000.0))
        res_ss = refine_selex_energy_suffstat(counts_by_r, n_iters=120)
        tc = true_eps - true_eps.mean(axis=0, keepdims=True)
        ec = res_ss['eps_mono'] - res_ss['eps_mono'].mean(axis=0, keepdims=True)
        r_ss = float(np.dot(tc.ravel(), ec.ravel()) / (np.linalg.norm(tc) * np.linalg.norm(ec) + 1e-12))
        self.assertGreater(r_ss, 0.99)
        self.assertGreater(res_ss['rho'][-1], res_ss['rho'][0])

        # FastRead L-BFGS test on planted synthetic 3-round reads (C0, C1, C2) with duplicate reads & sparse dinuc
        c0 = rng.integers(0, 4, size=(800, 14), dtype=np.uint8)
        c1 = rng.integers(0, 4, size=(800, 14), dtype=np.uint8)
        c2 = rng.integers(0, 4, size=(800, 14), dtype=np.uint8)
        cons = np.argmax(true_eps, axis=0)
        for arr_r, frac in ((c1, 450), (c2, 700)):
            for i in range(frac):
                p = int(rng.integers(0, 9))
                site = cons.copy()
                if i % 3 == 0:
                    site[int(rng.integers(0, 6))] = int(rng.integers(0, 4))
                arr_r[i, p:p + 6] = site
        # Inject exact duplicate reads to exercise ProBound count-table deduplication
        c2[700:750] = c2[0:50]
        init_c = np.exp(true_eps * 0.5) * 200.0
        res_fr = refine_selex_energy_fastread(
            [(0, c0), (1, c1), (2, c2)],
            init_c,
            active_dinuc_steps=[0, 4],
            n_iters=18,
            max_reads_per_round=800,
        )
        self.assertEqual(res_fr['pfm_probs'].shape, (4, 6))
        self.assertLess(res_fr['n_unique_reads'], res_fr['n_reads_used'])
        self.assertEqual(res_fr['rho'][0], 0.0)
        self.assertEqual(res_fr['rho'][-1], 1.0)
        self.assertGreater(res_fr['rho'][1], 0.0)
        self.assertLess(res_fr['rho'][1], 1.0)
        self.assertIsNotNone(res_fr['eps_dinuc'])
        # Inactive steps (1, 2, 3) must remain strictly zero
        np.testing.assert_allclose(res_fr['eps_dinuc'][:, [1, 2, 3]], 0.0, atol=1e-12)
        np.testing.assert_allclose(res_fr['pfm_probs'].sum(axis=0), 1.0, atol=1e-6)
        self.assertEqual(''.join('ACGT'[i] for i in np.argmax(res_fr['pfm_probs'], axis=0)), 'AGGAAG')

    def test_probound_fastread_40n_high_ic_palindrome_no_drift(self):
        """Regression test: 40N high-IC palindromic motif (CEBPB-like) must not drift or clip log_ns."""
        from selex_to_admc2 import refine_selex_energy_fastread

        rng = np.random.default_rng(42)
        cons = np.array([0, 3, 3, 2, 1, 2, 1, 0, 0, 3])  # ATTGCGCAAT
        W, L = 10, 40
        true_eps = np.full((4, W), -2.5, dtype=np.float64)
        for j, b in enumerate(cons):
            true_eps[b, j] = 0.0
        c1 = rng.integers(0, 4, size=(2000, L), dtype=np.uint8)
        c4 = rng.integers(0, 4, size=(2000, L), dtype=np.uint8)
        for arr, frac, mut_p in ((c1, 200, 0.15), (c4, 1700, 0.08)):
            for i in range(frac):
                p = int(rng.integers(0, L - W + 1))
                site = cons.copy()
                for j in range(W):
                    if rng.random() < mut_p:
                        site[j] = int(rng.integers(0, 4))
                arr[i, p:p + W] = site
        init_counts = np.exp(true_eps * 0.8) * 1000.0
        res = refine_selex_energy_fastread(
            [(1, c1), (4, c4)], init_counts, active_dinuc_steps=[2, 4, 6],
            n_iters=25, max_reads_per_round=2000,
        )
        em = res['eps_mono']
        learned_cons = ''.join('ACGT'[i] for i in np.argmax(em, axis=0))
        tc = true_eps - true_eps.mean(axis=0, keepdims=True)
        ec = em - em.mean(axis=0, keepdims=True)
        corr = float(np.dot(tc.ravel(), ec.ravel()) / (np.linalg.norm(tc) * np.linalg.norm(ec) + 1e-12))
        self.assertEqual(learned_cons, 'ATTGCGCAAT')
        self.assertGreater(corr, 0.95)
        self.assertGreater(res['alpha_ns'], 1e-5)
        self.assertLess(res['alpha_ns'], 0.2)

    def test_probound_fastread_adapter_overhang_and_homopolymer_guard(self):
        """Regression tests for 5'/3' adapter-overhang padding (ELF1-like) and poly-C artifact filtering (FOXA1-like)."""
        from selex_to_admc2 import refine_selex_energy_fastread

        rng = np.random.default_rng(123)
        # 1. Adapter-junction overhang: core CGGAAGTA (positions 3..10 of ACCCGGAAGTG) starts at read index 0!
        full_cons = np.array(['ACGT'.index(ch) for ch in 'ACCCGGAAGTG'], dtype=np.uint8)
        W, L = 11, 40
        init_c = np.full((4, W), 40.0)
        for j, b in enumerate(full_cons):
            init_c[b, j] = 900.0
        c1 = rng.integers(0, 4, size=(1500, L), dtype=np.uint8)
        c4 = rng.integers(0, 4, size=(1500, L), dtype=np.uint8)
        for i in range(900):
            if i % 2 == 0:
                c4[i, 0:8] = full_cons[3:11]  # overhanging 5' end!
            else:
                p = int(rng.integers(2, L - W))
                c4[i, p:p + W] = full_cons
        res_ov = refine_selex_energy_fastread(
            [(1, c1), (4, c4)], init_c, active_dinuc_steps=[3, 7], n_iters=20, max_reads_per_round=1500
        )
        learned_ov = ''.join('ACGT'[i] for i in np.argmax(res_ov['eps_mono'], axis=0))
        self.assertEqual(learned_ov[3:10], 'CGGAAGT')
        self.assertGreater(res_ov['flank_pad'], 0)

        # 2. Poly-C artifact contamination (15% >60% C junk reads in C4 + modest TGTAAACA signal)
        foxa_cons = np.array(['ACGT'.index(ch) for ch in 'TGTAAACA'], dtype=np.uint8)
        init_f = np.full((4, 8), 50.0)
        for j, b in enumerate(foxa_cons):
            init_f[b, j] = 800.0
        f1 = rng.integers(0, 4, size=(2000, L), dtype=np.uint8)
        f4 = rng.integers(0, 4, size=(2000, L), dtype=np.uint8)
        for i in range(300):
            # 15% poly-C artifact reads (>75% C)
            f4[i] = rng.choice([0, 1, 2, 3], size=L, p=[0.05, 0.80, 0.05, 0.10]).astype(np.uint8)
        for i in range(300, 700):
            p = int(rng.integers(0, L - 8 + 1))
            f4[i, p:p + 8] = foxa_cons
        res_f = refine_selex_energy_fastread(
            [(1, f1), (4, f4)], init_f, active_dinuc_steps=[2, 4], n_iters=20, max_reads_per_round=2000
        )
        learned_f = ''.join('ACGT'[i] for i in np.argmax(res_f['eps_mono'], axis=0))
        self.assertEqual(learned_f, 'TGTAAACA')

    def test_dedup_markov1_kmer_fallback_and_pfm_drift_guard(self):
        from selex_to_admc2 import (
            _markov1_drift_stats,
            _markov1_kmer_fallback,
            _multinomial1_pwm_from_seed,
            _seed_markov1_fold,
            prepare_sequence_file,
            refine_selex_energy_fastread,
        )

        rng = np.random.default_rng(2026)
        L = 40
        # 1. Verify clonal PCR dedup on L=40 removes exact duplicates, while L=12 is untouched
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            f40 = td_p / 'r40.seq'
            dup_read = 'A' * 10 + 'ATGACGTCAT' + 'T' * 20
            uniq_reads = [''.join('ACGT'[i] for i in rng.integers(0, 4, size=L)) for _ in range(50)]
            f40.write_text('\n'.join([dup_read] * 40 + uniq_reads) + '\n')
            out40 = prepare_sequence_file(f40, td_p, 'd40', dedup=True)
            lines40 = [l.strip() for l in out40.read_text().splitlines() if l.strip()]
            self.assertEqual(lines40.count(dup_read), 1)
            self.assertEqual(len(lines40), 51)

            f12 = td_p / 'r12.seq'
            short = 'ACGTACGTACGT'
            f12.write_text('\n'.join([short] * 10) + '\n')
            out12 = prepare_sequence_file(f12, td_p, 'd12', dedup=True)
            lines12 = [l.strip() for l in out12.read_text().splitlines() if l.strip()]
            self.assertEqual(len(lines12), 10)

        # 2. Simulate C1->C4 global CG dinucleotide drift (+25% CG) + modest embedded GTCGTAAA motif
        def _sample_markov_reads(n: int, cg_boost: float) -> list[str]:
            out = []
            for _ in range(n):
                seq = [int(rng.integers(0, 4))]
                for _j in range(L - 1):
                    if seq[-1] == 1:  # C -> boost G (index 2)
                        p = np.array([1.0, 1.0, cg_boost, 1.0])
                        p /= p.sum()
                        seq.append(int(rng.choice(4, p=p)))
                    else:
                        seq.append(int(rng.integers(0, 4)))
                out.append(''.join('ACGT'[b] for b in seq))
            return out

        bg_reads = _sample_markov_reads(4000, cg_boost=1.0)
        sig_reads = _sample_markov_reads(4000, cg_boost=1.35)
        motif = 'GTCGTAAA'
        for i in range(180):
            s = list(sig_reads[i])
            pos = int(rng.integers(2, L - len(motif) - 2))
            s[pos:pos + len(motif)] = list(motif)
            sig_reads[i] = ''.join(s)

        p1_b, p2_b = _markov1_drift_stats(bg_reads)
        p1_s, p2_s = _markov1_drift_stats(sig_reads)
        # Gapped CpG artifact seed gets huge Markov expected fold (> 1.7)
        self.assertGreater(_seed_markov1_fold('ACGTnnnnnnACGT', p1_b, p2_b, p1_s, p2_s), 1.4)
        fb = _markov1_kmer_fallback(sig_reads, bg_reads, p1_b, p2_b, p1_s, p2_s, k=8, min_sig_count=35, min_adj_fold=1.35)
        self.assertIsNotNone(fb)
        fb_kmer, _, fb_adj, _ = fb
        self.assertIn(fb_kmer, ('GTCGTAAA', 'TTTACGAC'))
        self.assertGreater(fb_adj, 1.5)

        counts = _multinomial1_pwm_from_seed(sig_reads, fb_kmer, pad=1)
        self.assertEqual(counts.shape, (4, 10))
        b2i = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
        enc_bg = np.array([[b2i[c] for c in r] for r in bg_reads[:2500]], dtype=np.uint8)
        enc_sig = np.array([[b2i[c] for c in r] for r in sig_reads[:2500]], dtype=np.uint8)
        res = refine_selex_energy_fastread(
            [(1, enc_bg), (4, enc_sig)], counts, active_dinuc_steps=[], n_iters=20, max_reads_per_round=2500
        )
        # Shift-aware PFM drift guard must keep the refined motif aligned to GTCGTAAA (not CG drift)
        self.assertGreaterEqual(res['seed_pfm_corr'], 0.50)
        learned = ''.join('ACGT'[i] for i in np.argmax(res['eps_mono'], axis=0))
        self.assertTrue(('TCGTAA' in learned) or ('TTACGA' in learned), f'Drifted consensus: {learned}')


if __name__ == '__main__':
    unittest.main()
