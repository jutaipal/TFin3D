"""Unit tests for PFMC2 v0.3 dual-shell 3D footprints, strand symmetry, and co-occupancy clash scoring."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from audit_tiered_atlas import validate_pfmc2_file
from dna_motif_vector import B_RISE, B_TWIST
from footprint import (
    _arc_overlap_deg,
    _flip_col_mask,
    _to_genome_arc,
    compute_structural_footprint,
    read_pfmc2_footprint,
    score_pair_cooccupancy,
)
from generate_pfmc2 import _write_pfmc2


def _make_ideal_duplex_and_protein(n_bp=12, prot_bp_range=(4, 8), groove="major", r_prot=11.0):
    """Build an ideal B-DNA duplex (DA-DT pairs) and a synthetic protein cloud in major or minor groove."""
    ez = np.array([0.0, 0.0, 1.0])
    theta = np.deg2rad(np.arange(n_bp) * B_TWIST)
    bp = np.column_stack([np.zeros(n_bp), np.zeros(n_bp), np.arange(n_bp) * B_RISE])
    ex = np.column_stack([np.cos(theta), np.sin(theta), np.zeros(n_bp)])
    ey = np.column_stack([-np.sin(theta), np.cos(theta), np.zeros(n_bp)])
    c1 = bp - 5.2 * ex
    c2 = bp + 5.2 * ex
    t_cols = np.arange(1, n_bp + 1, dtype=float)

    dna_fwd, dna_rev = {}, {}
    for j in range(n_bp):
        # Canonical DA (fwd) + DT (rev) chemical atom positions relative to bp[j]
        dna_fwd[(j + 1, " ")] = (
            "DA",
            {
                "C1'": (c1[j], "C", 1.0, " "),
                "P": (bp[j] - 8.5 * ex[j] + 2.0 * ey[j], "P", 1.0, " "),
                "N7": (bp[j] - 2.0 * ex[j] + 4.5 * ey[j], "N", 1.0, " "),
                "N3": (bp[j] - 2.0 * ex[j] - 4.0 * ey[j], "N", 1.0, " "),
            },
        )
        dna_rev[(j + 1, " ")] = (
            "DT",
            {
                "C1'": (c2[j], "C", 1.0, " "),
                "P": (bp[j] + 8.5 * ex[j] + 2.0 * ey[j], "P", 1.0, " "),
                "O4": (bp[j] + 2.0 * ex[j] + 4.5 * ey[j], "O", 1.0, " "),
                "O2": (bp[j] + 2.0 * ex[j] - 4.0 * ey[j], "O", 1.0, " "),
            },
        )

    # Place a compact rigid globular protein centered at midpoint of prot_bp_range on major (+ey) or minor (-ey) face
    mid_j = 0.5 * (prot_bp_range[0] + prot_bp_range[1]) - 1.0
    mid_ang = np.deg2rad(mid_j * B_TWIST + (90.0 if groove == "major" else 270.0))
    u_rad = np.array([np.cos(mid_ang), np.sin(mid_ang), 0.0])
    u_tan = np.array([-np.sin(mid_ang), np.cos(mid_ang), 0.0])
    prot = {}
    rid = 1
    for j in range(prot_bp_range[0] - 1, prot_bp_range[1]):
        # Contact atom sitting right inside the target groove at bp j (within 3 A of N7/O4 or N3/O2)
        sign = 1.0 if groove == "major" else -1.0
        g_pt = bp[j] + sign * 6.5 * ey[j]
        # Plus globular body atoms at fixed global azimuth around mid_ang
        atoms = {"CA": (g_pt, "C", 1.0, " ")}
        for k, dr in enumerate((0.0, 3.0, 6.0)):
            for m, dt in enumerate((-2.0, 0.0, 2.0)):
                pt = np.array([0.0, 0.0, j * B_RISE]) + (r_prot + dr) * u_rad + dt * u_tan
                atoms[f"C{k}{m}"] = (pt, "C", 1.0, " ")
        prot[(rid, " ")] = ("ALA", atoms)
        rid += 1
    return bp, c1, c2, ez, t_cols, dna_fwd, dna_rev, prot


class FootprintTests(unittest.TestCase):
    def test_opposite_groove_cooccupancy_vs_same_groove_clash(self):
        bp, c1, c2, ez, t_cols, df, dr, prot_maj = _make_ideal_duplex_and_protein(10, (4, 7), "major", r_prot=10.0)
        _, _, _, _, _, _, _, prot_min = _make_ideal_duplex_and_protein(10, (4, 7), "minor", r_prot=10.0)

        fp_maj = compute_structural_footprint(bp, c1, c2, ez, t_cols, df, dr, prot_maj, 10)
        fp_maj["width"] = 10
        fp_min = compute_structural_footprint(bp, c1, c2, ez, t_cols, df, dr, prot_min, 10)
        fp_min["width"] = 10

        # Major-groove bits (1) on cols 4..7; minor-groove bits (2) on cols 4..7
        self.assertTrue(all(fp_maj["col_masks"][c] & 1 for c in range(3, 7)))
        self.assertTrue(all((fp_maj["col_masks"][c] & 2) == 0 for c in range(3, 7)))
        self.assertTrue(all(fp_min["col_masks"][c] & 2 for c in range(3, 7)))
        self.assertTrue(all((fp_min["col_masks"][c] & 1) == 0 for c in range(3, 7)))

        # Major + Minor on exact same genomic position -> opposite-groove co-occupancy (NO clash!)
        sc_opp = score_pair_cooccupancy(fp_maj, 1, "+", fp_min, 1, "+")
        self.assertFalse(sc_opp["is_clash"])
        self.assertEqual(sc_opp["status"], "opposite_groove_cooccupancy")
        self.assertGreaterEqual(sc_opp["opposite_groove_bp"], 4)
        self.assertEqual(sc_opp["groove_clash_bp"], 0)

        # Major + Major on exact same genomic position -> groove clash!
        sc_same = score_pair_cooccupancy(fp_maj, 1, "+", fp_maj, 1, "+")
        self.assertTrue(sc_same["is_clash"])
        self.assertEqual(sc_same["status"], "groove_clash")
        self.assertGreaterEqual(sc_same["groove_clash_bp"], 4)

        # Major + Major shifted by +5 bp (half helical turn = 171.4 deg -> opposite face!) -> compatible!
        sc_half = score_pair_cooccupancy(fp_maj, 1, "+", fp_maj, 6, "+")
        self.assertFalse(sc_half["is_clash"])
        self.assertEqual(sc_half["status"], "compatible")

    def test_reverse_complement_duplex_invariance(self):
        # Flipping the ENTIRE genomic duplex (A at g_a '+' and B at g_b '+'  <==>  A at L-g_a-w+2 '-' and B at L-g_b-w+2 '-')
        # MUST yield identical overlap metrics and clash classification!
        bp, c1, c2, ez, t_cols, df, dr, prot_maj = _make_ideal_duplex_and_protein(10, (3, 7), "major")
        fp = compute_structural_footprint(bp, c1, c2, ez, t_cols, df, dr, prot_maj, 10)
        fp["width"] = 10

        L = 40
        for g_a, s_a, g_b, s_b in [(5, "+", 8, "+"), (5, "+", 10, "-"), (5, "+", 15, "+"), (7, "-", 11, "+")]:
            sc1 = score_pair_cooccupancy(fp, g_a, s_a, fp, g_b, s_b)
            # Reverse complement whole coordinate system of length L: window [g, g+w-1] -> [L-(g+w-1)+1, L-g+1]
            ra = L - (g_a + 10 - 1) + 1
            rb = L - (g_b + 10 - 1) + 1
            sa_r = "-" if s_a == "+" else "+"
            sb_r = "-" if s_b == "+" else "+"
            sc2 = score_pair_cooccupancy(fp, ra, sa_r, fp, rb, sb_r)
            self.assertEqual(sc1["status"], sc2["status"])
            self.assertEqual(sc1["groove_clash_bp"], sc2["groove_clash_bp"])
            self.assertEqual(sc1["backbone_clash_bp"], sc2["backbone_clash_bp"])
            self.assertAlmostEqual(sc1["dna_overlap_bp"], sc2["dna_overlap_bp"], places=2)
            self.assertAlmostEqual(sc1["body_overlap_bp"], sc2["body_overlap_bp"], places=2)
            self.assertAlmostEqual(sc1["phi_overlap_deg"], sc2["phi_overlap_deg"], places=1)

    def test_flanking_overhang_clash_outside_pfm_windows(self):
        # Two 6-bp motifs placed strictly adjacent (1..6 and 7..12 -> 0 bp PFM overlap!),
        # but A overhangs 3' to pos 8.5 and B overhangs 5' to pos -1.5 on the same helical face!
        fp_a = dict(
            width=6,
            envelope=dict(dna_pos_min=2.0, dna_pos_max=8.5, body_pos_min=2.0, body_pos_max=8.5, phi_start=60.0, phi_span=80.0, r_min_A=6.0, r_max_A=20.0),
            col_masks=[0, 1, 1, 1, 1, 1],
        )
        # At g_b = 7, B's genome azimuth shifts by +6 * B_TWIST = 205.7 deg; place B's PFM phi_start so genome arc overlaps A's [60, 140]!
        b_phi = (60.0 - 6.0 * B_TWIST) % 360.0
        fp_b = dict(
            width=6,
            envelope=dict(dna_pos_min=-1.5, dna_pos_max=5.0, body_pos_min=-1.5, body_pos_max=5.0, phi_start=b_phi, phi_span=80.0, r_min_A=6.0, r_max_A=20.0),
            col_masks=[1, 1, 1, 1, 1, 0],
        )
        sc = score_pair_cooccupancy(fp_a, 1, "+", fp_b, 7, "+")
        self.assertTrue(sc["is_clash"])
        self.assertEqual(sc["status"], "contact_clash")
        self.assertAlmostEqual(sc["dna_overlap_bp"], 4.0, places=2)
        self.assertAlmostEqual(sc["phi_overlap_deg"], 80.0, places=1)

    def test_tier3_rc_alignment_flips_masks_and_envelope(self):
        bp, c1, c2, ez, t_cols, df, dr, prot = _make_ideal_duplex_and_protein(10, (2, 5), "major")
        fp_fwd = compute_structural_footprint(bp, c1, c2, ez, t_cols, df, dr, prot, 10)
        fp_rc = compute_structural_footprint(bp, c1, c2, ez, t_cols, df, dr, prot, 10, q_aln=dict(strand="-", offset=0, q_width=10))
        # Col masks on '-' strand over exact full width should be reversed with bits 4<->8 swapped
        exp_masks = [_flip_col_mask(x) for x in fp_fwd["col_masks"][::-1]]
        self.assertEqual(fp_rc["col_masks"], exp_masks)
        # Axial span mirrors around 11 (= W + 1)
        self.assertAlmostEqual(fp_rc["envelope"]["dna_pos_min"], 11.0 - fp_fwd["envelope"]["dna_pos_max"], places=5)
        self.assertAlmostEqual(fp_rc["envelope"]["dna_pos_max"], 11.0 - fp_fwd["envelope"]["dna_pos_min"], places=5)

    def test_pfmc2_v03_write_read_validate_roundtrip(self):
        bp, c1, c2, ez, t_cols, df, dr, prot = _make_ideal_duplex_and_protein(8, (3, 6), "major")
        fp = compute_structural_footprint(bp, c1, c2, ez, t_cols, df, dr, prot, 8)
        pfm = np.full((4, 8), 10.0)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            pf = td / "TEST_1AAA_t3.pfmc2"
            mf = dict(score_bits=0.82, score_gap_bits=0.30, empirical_p=0.005, motif_start=1, overlap_bp=8, min_heavy_dist_A=2.8)
            sf = dict(resolution_A=2.0, n_paired_bp=8, axis_rms_A=0.1, mean_rise_A=3.4, symmetry_flag=0, total_modes=1, symmetry_group_size=1)
            _write_pfmc2(
                pf, pfm, [["ND"] * 8 for _ in range(12)],
                dict(pfm_position=4.5, phi=90.0, r=11.0, z=11.9),
                {"study": "ND", "motif_ID": "ID-FP", "filename": "missing_ok.pfm"},
                "99999", "1AAA", "ND\tND", 1, "B", "A", "C", 0, 3, 0, 1,
                geom_prog_line="homology_transfer\t0.5.0", motif_fit=mf, struct_fit=sf, footprint=fp,
            )
            prov = {
                "motif": {"filename": "missing_ok.pfm"},
                "dbd_seq_id": 0.72, "dbd_aligned_len": 60,
                "pfm_alignment": {"score": 0.82, "top_gap": 0.30},
                "pfm_alignment_emp_p": 0.005,
                "fit_stats": {"motif_fit": mf, "struct_fit": sf},
                "footprint": fp,
            }
            (td / "TEST_1AAA_t3_provenance.json").write_text(json.dumps(prov))
            self.assertEqual(len(pf.read_text().splitlines()), 25)
            self.assertEqual(validate_pfmc2_file(pf, 3, td), [])

            parsed = read_pfmc2_footprint(pf)
            self.assertEqual(parsed["version"], "0.3")
            self.assertEqual(parsed["width"], 8)
            self.assertEqual(parsed["col_masks"], fp["col_masks"])
            self.assertAlmostEqual(parsed["envelope"]["phi_span"], fp["envelope"]["phi_span"], places=1)

            # Corrupt Row 25 bitmask -> validator MUST reject!
            lines = pf.read_text().splitlines()
            lines[24] = "16\t0\t0\t0\t0\t0\t0\t0"
            pf.write_text("\n".join(lines) + "\n")
            errs = validate_pfmc2_file(pf, 3, td)
            self.assertTrue(any("out of [0,15]" in e for e in errs), f"Expected range error, got {errs}")


if __name__ == "__main__":
    unittest.main()
