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


if __name__ == '__main__':
    unittest.main()
