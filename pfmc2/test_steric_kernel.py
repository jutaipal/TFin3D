"""Unit tests for PFMC2 v0.3 steric envelope (Row 24), groove occlusion (Rows 25-27), and steric kernel."""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PFMC2_DIR = Path(__file__).resolve().parent
if str(PFMC2_DIR) not in sys.path:
    sys.path.insert(0, str(PFMC2_DIR))

from generate_pfmc2 import _write_pfmc2  # noqa: E402
from steric_envelope import (  # noqa: E402
    B_RISE,
    B_TWIST,
    GrooveOcclusion,
    StericEnvelope,
    compute_groove_occlusion,
    compute_steric_envelope,
)
from steric_kernel import (  # noqa: E402
    Pfmc2Record,
    build_steric_kernels,
    global_com_xyz,
    global_wedge,
    pairwise_steric_clearance,
    parse_pfmc2_file,
    same_groove_collision,
)


def _make_dummy_record(
    name: str,
    width: int = 10,
    pfm_position: float = 5.5,
    phi_deg: float = 0.0,
    r_A: float = 16.0,
    phi_half_span_deg: float = 40.0,
    major_dist_cols: list[int] | None = None,
    minor_dist_cols: list[int] | None = None,
    with_v03: bool = True,
) -> Pfmc2Record:
    counts = np.full((4, width), 25.0, dtype=np.float64)
    maj_hb = np.zeros(width, dtype=np.float64)
    min_hb = np.zeros(width, dtype=np.float64)
    maj_d = np.full(width, 12.0, dtype=np.float64)
    min_d = np.full(width, 12.0, dtype=np.float64)
    bb_d = np.full(width, 8.0, dtype=np.float64)
    for col in major_dist_cols or []:
        maj_hb[col] = 2.0
        maj_d[col] = 2.8
    for col in minor_dist_cols or []:
        min_hb[col] = 2.0
        min_d[col] = 2.8

    env = (
        StericEnvelope(
            n_heavy_atoms=700,
            rg_A=12.0,
            r90_A=17.0,
            z_min_bp=pfm_position - 2.5,
            z_max_bp=pfm_position + 2.5,
            r_min_A=max(6.0, r_A - 8.0),
            r_max_A=r_A + 10.0,
            phi_half_span_deg=phi_half_span_deg,
        )
        if with_v03
        else None
    )
    occ = (
        GrooveOcclusion(major_min_dist_A=maj_d, minor_min_dist_A=min_d, backbone_min_dist_A=bb_d)
        if with_v03
        else None
    )
    return Pfmc2Record(
        name=name,
        counts=counts,
        width=width,
        pfm_position=pfm_position,
        phi_deg=phi_deg,
        r_A=r_A,
        z_A=(pfm_position - 1.0) * B_RISE,
        major_base_hb=maj_hb,
        minor_base_hb=min_hb,
        format_version='0.3' if with_v03 else '0.2',
        envelope=env,
        occlusion=occ,
        family='Homeodomain',
    )


class TestStericEnvelopeAndOcclusion(unittest.TestCase):
    def test_compute_steric_envelope_and_roundtrip(self):
        rng = np.random.default_rng(42)
        # Cloud centered at (x=15, y=0, z=4*B_RISE) in identity basis -> phi=0 deg, pfm_pos=5.0
        pts = np.column_stack([
            rng.normal(15.0, 2.5, size=500),
            rng.normal(0.0, 2.5, size=500),
            rng.normal(4.0 * B_RISE, 3.0, size=500),
        ])
        origin = np.zeros(3)
        basis = np.eye(3)
        env = compute_steric_envelope(pts, origin, basis, com_phi_deg=0.0)
        self.assertEqual(env.n_heavy_atoms, 500)
        self.assertGreater(env.rg_A, 3.0)
        self.assertGreater(env.r90_A, env.rg_A)
        self.assertLess(env.z_min_bp, 5.0)
        self.assertGreater(env.z_max_bp, 5.0)
        self.assertLess(env.r_min_A, 15.0)
        self.assertGreater(env.r_max_A, 15.0)
        self.assertLess(env.phi_half_span_deg, 35.0)

        row24 = env.to_row24()
        self.assertEqual(len(row24.split('\t')), 8)
        parsed = StericEnvelope.from_row24(row24)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.n_heavy_atoms, env.n_heavy_atoms)
        self.assertAlmostEqual(parsed.rg_A, env.rg_A, places=3)
        self.assertAlmostEqual(parsed.phi_half_span_deg, env.phi_half_span_deg, places=3)
        self.assertIsNone(StericEnvelope.from_row24('\t'.join(['ND'] * 8)))

    def test_compute_groove_occlusion_and_roundtrip(self):
        prot_xyz = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float64)
        col_res = {
            1: [('DG', {'O6': np.array([2.5, 0.0, 0.0]), 'N2': np.array([0.0, 6.0, 0.0]), 'P': np.array([0.0, 0.0, 3.0])})],
            3: [('DA', {'N7': np.array([10.0, 4.0, 0.0]), 'N3': np.array([10.0, 2.0, 0.0]), "C4'": np.array([10.0, 0.0, 5.0])})],
        }
        occ = compute_groove_occlusion(prot_xyz, motif_width=4, column_residues=col_res)
        self.assertAlmostEqual(occ.major_min_dist_A[0], 2.5, places=5)
        self.assertAlmostEqual(occ.minor_min_dist_A[0], 6.0, places=5)
        self.assertAlmostEqual(occ.backbone_min_dist_A[0], 3.0, places=5)
        self.assertTrue(np.isnan(occ.major_min_dist_A[1]))
        self.assertAlmostEqual(occ.minor_min_dist_A[2], 2.0, places=5)
        self.assertTrue(np.isnan(occ.backbone_min_dist_A[3]))

        rows = occ.to_rows25_27()
        self.assertEqual(len(rows), 3)
        parsed = GrooveOcclusion.from_rows25_27(rows, width=4)
        self.assertIsNotNone(parsed)
        self.assertAlmostEqual(parsed.major_min_dist_A[0], 2.5, places=3)
        self.assertTrue(np.isnan(parsed.major_min_dist_A[1]))
        self.assertAlmostEqual(parsed.minor_min_dist_A[2], 2.0, places=3)

    def test_write_pfmc2_v02_default_and_v03_roundtrip(self):
        matrix = [[10.0] * 6 for _ in range(4)]
        rows12 = [['0'] * 6 for _ in range(12)]
        rows12[4] = ['0', '0', '2', '1', '0', '0']  # Row 9 fwd major base H-bonds
        geom = dict(pfm_position=3.5, phi=120.0, r=14.5, z=8.5)
        motif = dict(study='Jolma2013', motif_ID='ID-TEST')

        with tempfile.TemporaryDirectory() as td:
            p_v02 = Path(td) / 'test_v02.pfmc2'
            _write_pfmc2(
                p_v02, matrix, rows12, geom, motif, '12345', '1ABC',
                'DNAproDB\t3.0', 1, 'A', 'B', 'C', 0, 1, 0, 0,
            )
            lines_v02 = p_v02.read_text().splitlines()
            self.assertEqual(len(lines_v02), 23)
            self.assertEqual(lines_v02[20].split('\t')[0], '0.2')
            rec_v02 = parse_pfmc2_file(p_v02)
            self.assertEqual(rec_v02.format_version, '0.2')
            self.assertIsNone(rec_v02.envelope)
            self.assertIsNone(rec_v02.occlusion)

            env = StericEnvelope(640, 13.5, 18.2, 1.2, 6.4, 7.5, 25.0, 52.3)
            occ = GrooveOcclusion(
                major_min_dist_A=np.array([9.0, 5.2, 2.7, 3.1, 7.4, np.nan]),
                minor_min_dist_A=np.array([10.0, 8.1, 6.2, 5.8, 9.0, np.nan]),
                backbone_min_dist_A=np.array([6.0, 3.2, 2.5, 2.9, 4.8, np.nan]),
            )
            p_v03 = Path(td) / 'test_v03.pfmc2'
            _write_pfmc2(
                p_v03, matrix, rows12, geom, motif, '12345', '1ABC',
                'DNAproDB\t3.0', 1, 'A', 'B', 'C', 0, 1, 0, 0,
                steric_envelope=env, groove_occlusion=occ,
            )
            lines_v03 = p_v03.read_text().splitlines()
            self.assertEqual(len(lines_v03), 27)
            self.assertEqual(lines_v03[20].split('\t')[0], '0.3')
            rec_v03 = parse_pfmc2_file(p_v03)
            self.assertEqual(rec_v03.format_version, '0.3')
            self.assertIsNotNone(rec_v03.envelope)
            self.assertIsNotNone(rec_v03.occlusion)
            self.assertEqual(rec_v03.envelope.n_heavy_atoms, 640)
            self.assertAlmostEqual(rec_v03.envelope.phi_half_span_deg, 52.3, places=3)
            self.assertAlmostEqual(rec_v03.occlusion.major_min_dist_A[2], 2.7, places=3)
            self.assertTrue(np.isnan(rec_v03.occlusion.major_min_dist_A[5]))

            # Partial v0.3: envelope provided without groove occlusion -> Rows 25-27 ND
            p_partial = Path(td) / 'test_v03_partial.pfmc2'
            _write_pfmc2(
                p_partial, matrix, rows12, geom, motif, '12345', '1ABC',
                'DNAproDB\t3.0', 1, 'A', 'B', 'C', 0, 1, 0, 0,
                steric_envelope=env,
            )
            lines_p = p_partial.read_text().splitlines()
            self.assertEqual(len(lines_p), 27)
            self.assertEqual(lines_p[24], '\t'.join(['ND'] * 6))
            rec_p = parse_pfmc2_file(p_partial)
            self.assertIsNotNone(rec_p.envelope)
            self.assertIsNotNone(rec_p.occlusion)
            self.assertTrue(np.all(np.isnan(rec_p.occlusion.major_min_dist_A)))


class TestStericKernelGeometry(unittest.TestCase):
    def test_c2_dyad_strand_symmetry(self):
        r1 = _make_dummy_record('TF1', width=10, pfm_position=4.2, phi_deg=35.0, r_A=14.0, major_dist_cols=[3, 4])
        r2 = _make_dummy_record('TF2', width=8, pfm_position=5.1, phi_deg=210.0, r_A=17.5, minor_dist_cols=[4, 5])
        for s1 in (0, 1):
            for s2 in (0, 1):
                for dp in (-6, -2, 0, 3, 7):
                    res_fwd = pairwise_steric_clearance(r1, s1, r2, s2, dp, mode='v03_envelope')
                    # Under exact B-DNA C2 dyad reversal, (r1, s1, 0) & (r2, s2, dp) maps to
                    # (r2, 1-s2, 0) & (r1, 1-s1, dp + r2.width - r1.width).
                    dp_rc = dp + r2.width - r1.width
                    res_rc = pairwise_steric_clearance(r2, 1 - s2, r1, 1 - s1, dp_rc, mode='v03_envelope')
                    self.assertAlmostEqual(res_fwd['com_dist_A'], res_rc['com_dist_A'], places=6)
                    self.assertAlmostEqual(res_fwd['clearance_A'], res_rc['clearance_A'], places=6)
                    self.assertAlmostEqual(res_fwd['clash'], res_rc['clash'], places=6)
                    self.assertAlmostEqual(res_fwd['grazing'], res_rc['grazing'], places=6)

    def test_opposite_face_clears_while_same_face_clashes(self):
        tf_top = _make_dummy_record('TOP', phi_deg=0.0, r_A=16.0, phi_half_span_deg=35.0, major_dist_cols=[4, 5])
        tf_bot = _make_dummy_record('BOT', phi_deg=180.0, r_A=16.0, phi_half_span_deg=35.0, minor_dist_cols=[4, 5])
        tf_same = _make_dummy_record('SAME', phi_deg=10.0, r_A=16.0, phi_half_span_deg=35.0, major_dist_cols=[4, 5])

        res_1d = pairwise_steric_clearance(tf_top, 0, tf_bot, 0, dp=0, mode='naive_1d')
        res_opp = pairwise_steric_clearance(tf_top, 0, tf_bot, 0, dp=0, mode='v03_envelope')
        res_same = pairwise_steric_clearance(tf_top, 0, tf_same, 0, dp=0, mode='v03_envelope')

        self.assertEqual(res_1d['clash'], 1.0)
        self.assertEqual(res_opp['clash'], 0.0)
        self.assertGreater(res_opp['clearance_A'], 5.0)
        self.assertGreaterEqual(res_same['clash'], 0.98)
        self.assertTrue(res_same['groove_clash'])

    def test_build_steric_kernels_shapes_and_symmetry(self):
        recs = [
            _make_dummy_record('M1', width=10, phi_deg=20.0, major_dist_cols=[4, 5]),
            _make_dummy_record('M2', width=10, phi_deg=195.0, minor_dist_cols=[4, 5]),
            _make_dummy_record('M3', width=12, phi_deg=70.0, with_v03=False),
        ]
        max_dp = 8
        out = build_steric_kernels(recs, max_dp=max_dp, mode='v03_envelope')
        C, G, D = out['clash'], out['grazing'], out['clearance_A']
        self.assertEqual(C.shape, (6, 6, 2 * max_dp + 1))
        self.assertEqual(G.shape, (6, 6, 2 * max_dp + 1))
        self.assertEqual(D.shape, (6, 6, 2 * max_dp + 1))
        self.assertTrue(np.all((C >= 0.0) & (C <= 1.0)))
        self.assertTrue(np.all((G >= 0.0) & (G <= 1.0)))
        # Self-diagonal at dp == 0 is explicitly 0
        for c in range(6):
            self.assertEqual(C[c, c, max_dp], 0.0)
            self.assertEqual(G[c, c, max_dp], 0.0)
        # Translation-inversion symmetry: (c1, c2, dp) == (c2, c1, -dp)
        for c1 in range(6):
            for c2 in range(6):
                for dp in range(-max_dp, max_dp + 1):
                    self.assertAlmostEqual(float(C[c1, c2, dp + max_dp]), float(C[c2, c1, -dp + max_dp]), places=5)
                    self.assertAlmostEqual(float(G[c1, c2, dp + max_dp]), float(G[c2, c1, -dp + max_dp]), places=5)

    def test_real_v02_catalogue_backward_compatibility(self):
        # Load up to 5 real v0.2 .pfmc2 files from catalogue_v4 if present in the repo.
        cat_dir = PFMC2_DIR / 'catalogue_v4' / 'run'
        files = sorted(cat_dir.glob('*/*.pfmc2'))[:5] if cat_dir.exists() else []
        if not files:
            self.skipTest('catalogue_v4/run not present')
        recs = []
        for f in files:
            try:
                recs.append(parse_pfmc2_file(f))
            except ValueError:
                continue  # skip ND-geometry records
        self.assertGreater(len(recs), 0)
        out = build_steric_kernels(recs, max_dp=6, mode='v03_envelope')
        self.assertEqual(out['clash'].shape[0], 2 * len(recs))
        self.assertTrue(np.all(np.isfinite(out['clash'])))
        self.assertTrue(np.all(np.isfinite(out['grazing'])))


if __name__ == '__main__':
    unittest.main()
