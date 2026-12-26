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

    def test_diff_footprint_analytical_gradients_and_rc_equivariance(self):
        from diff_footprint import DifferentiableFootprintCooccupancyModel

        rng = np.random.default_rng(13)
        B, K, L = 2, 2, 16
        a_raw = rng.normal(-1.5, 2.0, size=(B, 2 * K, L))
        y_true = rng.normal(0.5, 1.0, size=B)
        model = DifferentiableFootprintCooccupancyModel(K, half_window=3, n_steps=2, seed=5)
        model.w_opp_groove = np.array(0.5)
        model.w_adj_body = np.array(0.2)
        model.w_syn_opp = np.array(0.4)

        def loss_fn():
            yh, _, _ = model.forward(a_raw)
            return 0.5 * float(np.mean((yh - y_true) ** 2))

        yh, p_fin, cache = model.forward(a_raw)
        grads = model.backward((yh - y_true) / B, cache, train_footprints=True)
        eps = 1e-6
        for name, arr in model.param_dict(include_footprints=True).items():
            g_an = grads[name]
            for idx in list(np.ndindex(arr.shape))[:10]:
                orig = float(arr[idx])
                arr[idx] = orig + eps
                lp = loss_fn()
                arr[idx] = orig - eps
                lm = loss_fn()
                arr[idx] = orig
                gn = (lp - lm) / (2.0 * eps)
                ga = float(g_an[idx])
                self.assertLess(abs(ga - gn), 1e-5, f"Gradient mismatch on {name}{idx}: an={ga}, num={gn}")

        # Exact RC equivariance
        a_rc = np.concatenate([a_raw[:, K:, ::-1], a_raw[:, :K, ::-1]], axis=1)
        y_rc, p_rc, _ = model.forward(a_rc)
        np.testing.assert_allclose(yh, y_rc, atol=1e-12)
        p_exp = np.concatenate([p_fin[:, K:, ::-1], p_fin[:, :K, ::-1]], axis=1)
        np.testing.assert_allclose(p_rc, p_exp, atol=1e-12)

    def test_diff_footprint_exact_self_exclusion(self):
        from diff_footprint import DifferentiableFootprintCooccupancyModel, _sigmoid

        # A single isolated TF (even with BOTH Major and Minor bits set) MUST NOT self-clash or self-boost!
        bp, c1, c2, ez, t_cols, df, dr, prot = _make_ideal_duplex_and_protein(8, (3, 6), "major")
        fp = compute_structural_footprint(bp, c1, c2, ez, t_cols, df, dr, prot, 8)
        fp["width"] = 8
        fp["col_masks"] = [0, 0, 3, 3, 3, 3, 0, 0]  # both Major+Minor occupied simultaneously

        model = DifferentiableFootprintCooccupancyModel(1, half_window=5, n_steps=3, init_footprints=[fp])
        model.raw_clash = np.array([3.0, 3.0, 3.0, 3.0])
        model.w_opp_groove = np.array(4.0)
        a = np.full((1, 2, 20), -40.0)
        a[0, 0, 10] = 2.0
        _, p_fin, _ = model.forward(a)
        self.assertAlmostEqual(float(p_fin[0, 0, 10]), float(_sigmoid(2.0)), places=10)

    def test_diff_footprint_gradient_descent_learns_clash_and_opposite_groove_coop(self):
        from diff_footprint import DifferentiableFootprintCooccupancyModel, _softplus
        from pilot_diff_cooccupancy_cnn import adam_train

        bp, c1, c2, ez, t_cols, df, dr, prot_maj = _make_ideal_duplex_and_protein(8, (3, 6), "major")
        _, _, _, _, _, _, _, prot_min = _make_ideal_duplex_and_protein(8, (3, 6), "minor")
        fp_maj = compute_structural_footprint(bp, c1, c2, ez, t_cols, df, dr, prot_maj, 8)
        fp_maj["width"] = 8
        fp_min = compute_structural_footprint(bp, c1, c2, ez, t_cols, df, dr, prot_min, 8)
        fp_min["width"] = 8

        # 3 clean archetypes: (0) Major+Major clash -> y=1.0, (1) Major+Minor coop -> y=2.6, (2) well-separated -> y=2.0
        a = np.full((3, 4, 24), -10.0)
        # 0: Major(+) at 10 & Major(+) at 11 (clash!)
        a[0, 0, 10] = 3.0; a[0, 0, 11] = 3.0
        # 1: Major(+) at 10 & Minor(+) at 10 (opposite-groove coop!)
        a[1, 0, 10] = 3.0; a[1, 1, 10] = 3.0
        # 2: Major(+) at 5 & Minor(+) at 19 (independent!)
        a[2, 0, 5] = 3.0; a[2, 1, 19] = 3.0
        y = np.array([1.0, 2.6, 2.0])

        model = DifferentiableFootprintCooccupancyModel(2, half_window=5, n_steps=2, init_footprints=[fp_maj, fp_min], seed=1)
        adam_train(model, a, y, epochs=120, batch_size=3, lr=0.05, weight_decay=0.0, train_footprints=False, seed=1)
        y_pred, _, _ = model.forward(a)
        # Model must recover clash < independent < opposite-groove coop!
        self.assertLess(y_pred[0], y_pred[2] - 0.3)
        self.assertGreater(y_pred[1], y_pred[2] + 0.1)
        self.assertGreater(float(model.w_opp_groove), 0.1)

    def test_boltzmann_model_gradients_rc_and_partition_conservation(self):
        from diff_footprint import BoltzmannFootprintCooccupancyModel

        rng = np.random.default_rng(29)
        B, K, L = 2, 2, 16
        a_raw = rng.normal(-2.0, 2.0, size=(B, 2 * K, L))
        y_true = rng.normal(1.0, 0.8, size=B)
        m = BoltzmannFootprintCooccupancyModel(K, half_window=3, seed=9)
        m.w_opp_boost = np.array(1.4)
        m.w_syn_opp = np.array(0.75)

        def loss_fn():
            yh, _, _ = m.forward(a_raw)
            return 0.5 * float(np.mean((yh - y_true) ** 2))

        yh, p_fin, cache = m.forward(a_raw)
        grads = m.backward((yh - y_true) / B, cache, train_footprints="all")
        eps = 1e-6
        for name, arr in m.param_dict("all").items():
            g_an = grads[name]
            for idx in list(np.ndindex(arr.shape))[:10]:
                orig = float(arr[idx])
                arr[idx] = orig + eps
                lp = loss_fn()
                arr[idx] = orig - eps
                lm = loss_fn()
                arr[idx] = orig
                gn = (lp - lm) / (2.0 * eps)
                self.assertLess(abs(float(g_an[idx]) - gn), 1e-5, f"Boltzmann grad mismatch on {name}{idx}")

        # Exact RC equivariance
        a_rc = np.concatenate([a_raw[:, K:, ::-1], a_raw[:, :K, ::-1]], axis=1)
        y_rc, p_rc, _ = m.forward(a_rc)
        np.testing.assert_allclose(yh, y_rc, atol=1e-12)
        np.testing.assert_allclose(p_rc, np.concatenate([p_fin[:, K:, ::-1], p_fin[:, :K, ::-1]], axis=1), atol=1e-12)

        # Exact single-TF self-exclusion even when TF occupies both Major and Minor grooves simultaneously
        bp, c1, c2, ez, t_cols, df, dr, prot_maj = _make_ideal_duplex_and_protein(8, (3, 6), "major")
        _, _, _, _, _, _, _, prot_min = _make_ideal_duplex_and_protein(8, (3, 6), "minor")
        fp_maj = compute_structural_footprint(bp, c1, c2, ez, t_cols, df, dr, prot_maj, 8)
        fp_maj["width"] = 8
        fp_min = compute_structural_footprint(bp, c1, c2, ez, t_cols, df, dr, prot_min, 8)
        fp_min["width"] = 8
        fp_both = dict(fp_maj)
        fp_both["col_masks"] = [0, 0, 3, 3, 3, 3, 0, 0]
        m_self = BoltzmannFootprintCooccupancyModel(1, half_window=5, init_footprints=[fp_both])
        m_self.w_opp_boost = np.array(3.0)
        m_self.w_syn_opp = np.array(2.0)
        a_one = np.full((1, 2, 20), -25.0)
        a_one[0, 0, 10] = 2.0
        _, p_one, _ = m_self.forward(a_one)
        self.assertAlmostEqual(float(p_one[0, 0, 10]), float(1.0 / (1.0 + np.exp(-2.0))), places=9)

        # Partition-function conservation: two identical clashing sites (equal OR unequal affinity) sum to ~1.0!
        mb = BoltzmannFootprintCooccupancyModel(2, half_window=5, init_footprints=[fp_maj, fp_maj])
        mb.raw_clash = np.array([-0.43275, -0.43275, -0.43275, -0.43275])  # softplus(-0.43275) ~= 0.50
        mb.w_opp_boost = np.array(2.5)  # must NOT alter same-groove clash!
        a_test = np.full((2, 4, 20), -25.0)
        a_test[0, 0, 10] = 4.0; a_test[0, 1, 10] = 4.0
        a_test[1, 0, 10] = 5.0; a_test[1, 1, 10] = 3.0
        _, p_t, _ = mb.forward(a_test)
        self.assertAlmostEqual(float(p_t[0, 0, 10] + p_t[0, 1, 10]), 1.0, delta=0.05)
        self.assertAlmostEqual(float(p_t[1, 0, 10] + p_t[1, 1, 10]), 1.0, delta=0.05)
        self.assertGreater(float(p_t[1, 0, 10]), 5.0 * float(p_t[1, 1, 10]))

        # Opposite-groove cooperative numerator boost rescues & enhances occupancy of Major + Minor pair
        m_opp = BoltzmannFootprintCooccupancyModel(2, half_window=5, init_footprints=[fp_maj, fp_min])
        m_opp.raw_clash = np.array([1.0, 1.0, 0.0, 1.0])
        a_opp = np.full((1, 4, 20), -25.0)
        a_opp[0, 0, 10] = 1.0; a_opp[0, 1, 10] = 1.0
        m_opp.w_opp_boost = np.array(0.0)
        _, p_no_boost, _ = m_opp.forward(a_opp)
        m_opp.w_opp_boost = np.array(2.5)
        _, p_boost, _ = m_opp.forward(a_opp)
        self.assertGreater(float(p_boost[0, 0, 10]), float(p_no_boost[0, 0, 10]) + 0.1)
        self.assertGreater(float(p_boost[0, 1, 10]), float(p_no_boost[0, 1, 10]) + 0.1)

    def test_dbd_scoping_excludes_distal_domain(self):
        bp, c1, c2, ez, t_cols, df, dr, prot = _make_ideal_duplex_and_protein(10, (3, 6), "major")
        # Add a synthetic distal effector domain 40 A radially away and shifted +8 bp downstream
        prot_with_distal = dict(prot)
        for k in range(30):
            pt = bp[5] + np.array([40.0 + 0.5 * (k % 5), 0.0, 8.0 * 3.38 + 0.5 * (k // 5)])
            prot_with_distal[(1000 + k, " ")] = ("ALA", {"CA": (pt, "C")})
        fp_full = compute_structural_footprint(bp, c1, c2, ez, t_cols, df, dr, prot_with_distal, 10, body_dna_cutoff_A=None)
        fp_dbd = compute_structural_footprint(bp, c1, c2, ez, t_cols, df, dr, prot_with_distal, 10, body_dna_cutoff_A=20.0)
        # Distal effector stretches full-chain body envelope, while 20 A DBD scoping cleanly excises it
        self.assertGreater(fp_full["envelope"]["r_max_A"], 35.0)
        self.assertLess(fp_dbd["envelope"]["r_max_A"], 25.0)
        self.assertGreater(fp_full["envelope"]["body_pos_max"], fp_dbd["envelope"]["body_pos_max"] + 3.0)
        self.assertEqual(fp_full["col_masks"], fp_dbd["col_masks"])

    def test_even_width_motif_no_picket_fence_interpolation(self):
        from diff_footprint import params_from_pfmc2_footprint, _sigmoid

        # Even-width W=10 motif with contiguous Major-groove occupancy across columns 3..8
        fp_even = dict(
            width=10,
            envelope=dict(dna_pos_min=3.0, dna_pos_max=8.0, body_pos_min=2.0, body_pos_max=9.0, phi_start=60.0, phi_span=120.0, r_min_A=4.0, r_max_A=24.0),
            col_masks=[0, 0, 1, 1, 1, 1, 1, 1, 0, 0],
        )
        p = params_from_pfmc2_footprint(fp_even, half_window=8)
        maj = _sigmoid(p["groove_logits"][0])
        # Interior bins j=6,7,8,9,10 (offsets -2,-1,0,+1,+2) must all be solidly occupied (>0.9), zero picket-fence holes!
        for j in range(6, 11):
            self.assertGreater(float(maj[j]), 0.90, f"Picket-fence hole at j={j}: {maj}")
        # Symmetry check around center j=8
        np.testing.assert_allclose(maj, maj[::-1], atol=1e-12)

    def test_pytorch_boltzmann_parity_and_rc(self):
        try:
            import torch
            from torch_footprint import BoltzmannFootprintCooccupancyNet
        except ImportError:
            self.skipTest("PyTorch not installed")
        from diff_footprint import BoltzmannFootprintCooccupancyModel

        rng = np.random.default_rng(7)
        B, K, L = 3, 2, 20
        a_np = rng.normal(-1.5, 2.0, size=(B, 2 * K, L))
        y_np = rng.normal(1.2, 0.7, size=B)

        m_np = BoltzmannFootprintCooccupancyModel(K, half_window=4, seed=13)
        m_np.w_opp_boost = np.array(1.35)
        m_np.w_syn_opp = np.array(0.85)
        yh_np, p_np, cache_np = m_np.forward(a_np)
        g_np = m_np.backward((yh_np - y_np) / B, cache_np, train_footprints="all")

        m_pt = BoltzmannFootprintCooccupancyNet(K, half_window=4, seed=99, dtype=torch.float64)
        m_pt.load_from_numpy_model(m_np)
        a_pt = torch.tensor(a_np, dtype=torch.float64)
        y_pt = torch.tensor(y_np, dtype=torch.float64)
        yh_pt, p_pt = m_pt(a_pt)
        loss = 0.5 * ((yh_pt - y_pt) ** 2).mean()
        loss.backward()

        np.testing.assert_allclose(yh_np, yh_pt.detach().numpy(), atol=1e-12)
        np.testing.assert_allclose(p_np, p_pt.detach().numpy(), atol=1e-12)
        for name, g_a in g_np.items():
            g_p = getattr(m_pt, name).grad.detach().numpy()
            np.testing.assert_allclose(g_a, g_p, atol=1e-11, err_msg=f"PyTorch grad mismatch on {name}")

        # Exact RC equivariance in PyTorch
        a_rc = torch.cat([torch.flip(a_pt[:, K:, :], [2]), torch.flip(a_pt[:, :K, :], [2])], dim=1)
        yh_rc, p_rc = m_pt(a_rc)
        np.testing.assert_allclose(yh_pt.detach().numpy(), yh_rc.detach().numpy(), atol=1e-12)
        p_exp = torch.cat([torch.flip(p_pt[:, K:, :], [2]), torch.flip(p_pt[:, :K, :], [2])], dim=1)
        np.testing.assert_allclose(p_rc.detach().numpy(), p_exp.detach().numpy(), atol=1e-12)

        # Prior anchor loss is zero at init and positive after perturbation
        self.assertGreater(float(m_pt.prior_anchor_loss("all").detach()), 0.0)
        m_pt.set_footprint_grad("body_only")
        self.assertFalse(m_pt.groove_logits.requires_grad)
        self.assertTrue(m_pt.body_d_min.requires_grad)

        # Float32 extreme-affinity stability check (no negative Z_comp blowup at z ~ exp(10))
        m_f32 = BoltzmannFootprintCooccupancyNet(K, half_window=4, seed=99, dtype=torch.float32)
        a_ext = torch.full((2, 2 * K, 30), -12.0, dtype=torch.float32)
        a_ext[:, 0, 15] = 12.0
        a_ext[:, 1, 16] = -1.0
        yh_ext, p_ext = m_f32(a_ext)
        self.assertTrue(torch.all(torch.isfinite(yh_ext)))
        self.assertGreaterEqual(float(p_ext.detach().min()), 0.0)
        self.assertLessEqual(float(p_ext.detach().max()), 1.0)

    def test_tier4_batch_c2h2_extraction_and_gates(self):
        import json
        from batch_tier4_boltz2 import (
            evaluate_tier4_gates,
            extract_c2h2_dbd,
            make_consensus_and_shuffled,
        )

        # Synthetic 3-finger C2H2 array embedded in a longer protein
        zf1 = "CPYCGKRFTRSDELQRHKRTH"
        zf2 = "TGEKPFQCNQCGKAFSRSDHLQRHQRTH"
        zf3 = "TGEKPYACPECGKRFSRSDELQRHQRTH"
        seq = "M" * 40 + zf1 + zf2 + zf3 + "A" * 40
        dbd, n_zf = extract_c2h2_dbd(seq, flank_aa=4)
        self.assertEqual(n_zf, 3)
        self.assertIn(zf1, dbd)
        self.assertIn(zf3, dbd)

        # Consensus + composition-matched shuffled DNA control
        pfm = np.zeros((4, 10), dtype=float)
        for j, b in enumerate("GACCACCCAC"):
            pfm["ACGT".index(b), j] = 100.0
        dna_t, dna_s, cons, shuf, max_m = make_consensus_and_shuffled(pfm, flank="CGA", seed=7)
        self.assertEqual(cons, "GACCACCCAC")
        self.assertEqual(sorted(cons), sorted(shuf))
        self.assertEqual(len(dna_t), 16)
        self.assertEqual(len(dna_s), 16)
        self.assertLess(max_m, len(cons))

        # Verify 4-gate rule on real OSR1 Boltz-2 pilot vs shuffled-DNA control
        pilot_json = Path(__file__).resolve().parent / "tier4_boltz2_pilot" / "tier4_boltz2_pilot.json"
        if pilot_json.exists():
            data = json.loads(pilot_json.read_text())
            osr1 = data["OSR1_ID3720"]
            shuf_c = data["OSR1_ID3720_shuf"]
            g_pass = evaluate_tier4_gates(osr1["confidence"], shuf_c["confidence"], osr1["geometry"], 10)
            g_fail = evaluate_tier4_gates(shuf_c["confidence"], shuf_c["confidence"], shuf_c["geometry"], 10)
            self.assertTrue(g_pass["passed"], f"Expected OSR1 to pass Tier-4 gates: {g_pass}")
            self.assertFalse(g_fail["passed"], f"Expected shuffled control to fail Tier-4 gates: {g_fail}")
            self.assertGreaterEqual(g_pass["conf_delta"], 0.05)

    def test_game_adapter_native_vs_http_and_rc(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")
        from game_adapter import (
            TorchSeq2ExprPredictor,
            evaluate_seq2expr_predictions,
            predict_native,
            rc_dna,
            verify_native_vs_http,
        )
        from pilot_seq2expr_cnn import RawDNABoltzmannFootprintNet, load_dna_panel

        base = Path(__file__).resolve().parent
        _, fps, pfms, _ = load_dna_panel(base)
        # Use 2 even-width TFs (SPI1 W=14 major-groove + SOX4 W=10 minor-groove)
        model = RawDNABoltzmannFootprintNet([pfms[0], pfms[6]], [fps[0], fps[6]], trainable_pwm=False, seed=0)
        pred = TorchSeq2ExprPredictor(model, model_name="test_boltz_2tf")

        rng = np.random.default_rng(123)
        seqs = ["".join("ACGT"[i] for i in rng.integers(0, 4, size=80)) for _ in range(12)]
        res = verify_native_vs_http(pred, seqs, batch_size=5, atol=1e-5)
        self.assertTrue(res["equivalent"], f"Native vs Local HTTP mismatch: {res}")
        self.assertLessEqual(res["max_abs_diff"], 1e-5)

        # Exact raw-DNA reverse-complement invariance (even with even-width motifs W=14, W=10!)
        y_fwd = predict_native(pred, seqs, batch_size=12)
        y_rc = predict_native(pred, [rc_dna(s) for s in seqs], batch_size=12)
        np.testing.assert_allclose(y_fwd, y_rc, atol=1e-5)

        # Shared evaluator sanity check
        yt = np.array([0.0, 1.0, 2.0, 1.0, 2.9])
        yp = np.array([0.1, 1.0, 1.9, 1.1, 2.8])
        regs = ["decoy_only", "single_site", "well_separated", "same_groove_clash", "opp_groove_coop"]
        ev = evaluate_seq2expr_predictions(yt, yp, regs, catastrophic_thresh=0.5)
        self.assertGreater(ev["r2"], 0.95)
        self.assertEqual(ev["catastrophic_rate"], 0.0)
        self.assertGreater(ev["signed_sensitivity"]["signed_recovery_ratio"], 0.85)

    def test_atomic_interface_transform_repack_and_phosphate_rc(self):
        from pilot_atomic_interface import (
            _transform_points_to_bdna,
            repack_interface_sidechains,
            score_phosphate_concordance,
        )
        from dna_motif_vector import B_TWIST

        # 1. Verify SO(3) rigid transform on '-' strand matches footprint.py exact phi_genome formula & det=+1
        pts = np.array([[10.0, 4.0, 3.4], [11.0, 4.0, 3.4], [10.0, 5.0, 3.4], [10.0, 4.0, 4.4]])
        out_m = _transform_points_to_bdna(pts, width=10, g_start=5.0, strand="-")
        # Check proper rotation (det = +1, exact Euclidean distance preservation!)
        d_orig = np.linalg.norm(pts[1] - pts[0])
        d_new = np.linalg.norm(out_m[1] - out_m[0])
        self.assertAlmostEqual(d_orig, d_new, places=10)
        e1, e2, e3 = out_m[1] - out_m[0], out_m[2] - out_m[0], out_m[3] - out_m[0]
        self.assertAlmostEqual(float(np.linalg.det(np.column_stack([e1, e2, e3]))), 1.0, places=10)
        # Check azimuthal formula: phi_genome = (180 - phi_PFM + (g0 + W - 2)*B_TWIST) mod 360
        phi_pfm = np.degrees(np.arctan2(pts[0, 1], pts[0, 0])) % 360.0
        phi_got = np.degrees(np.arctan2(out_m[0, 1], out_m[0, 0])) % 360.0
        phi_exp = (180.0 - phi_pfm + (5.0 + 10.0 - 2.0) * B_TWIST) % 360.0
        self.assertAlmostEqual(((phi_got - phi_exp + 180.0) % 360.0) - 180.0, 0.0, places=9)

        # 2. Verify chi1 side-chain repacking relieves a synthetic grazing side-chain clash (realistic ~110 deg CA-CB-CG)
        c1 = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.1, 1.4, 0.0], [3.2, 2.0, 0.0]])  # CA, CB, CG, CD
        c2 = np.array([[5.5, 4.0, 0.0], [4.5, 3.0, 0.0], [3.5, 2.1, 0.0]])  # CA, CB, CG (clashing with CD!)
        p1 = dict(
            coords=c1, dna=np.array([[0.0, 0.0, -20.0]]), is_bb=np.array([True, False, False, False]),
            elem=["C", "C", "C", "C"], charge=np.zeros(4), res_idx=np.zeros(4, dtype=int),
            residues=[dict(res_idx=0, resname="LEU", ca_idx=0, cb_idx=1, start=0, end=4, sc_indices=[2, 3])],
        )
        p2 = dict(
            coords=c2, dna=np.array([[0.0, 0.0, -20.0]]), is_bb=np.array([True, False, False]),
            elem=["C", "C", "C"], charge=np.zeros(3), res_idx=np.zeros(3, dtype=int),
            residues=[dict(res_idx=0, resname="VAL", ca_idx=0, cb_idx=1, start=0, end=3, sc_indices=[2])],
        )
        d_before = float(np.sqrt(((c1[:, None, :] - c2[None, :, :]) ** 2).sum(-1)).min())
        c1_r, c2_r, n_rep = repack_interface_sidechains(p1, p2)
        d_after = float(np.sqrt(((c1_r[:, None, :] - c2_r[None, :, :]) ** 2).sum(-1)).min())
        self.assertLess(d_before, 1.0)
        self.assertGreater(d_after, 2.5)
        self.assertGreaterEqual(n_rep, 1)

        # 3. Verify exact duplex reverse-complement invariance of DNA phosphate concordance
        m1 = dict(
            width=8,
            dp_fwd={2: np.array([0.5, -0.3, 0.2]), 3: np.array([0.4, 0.2, -0.1])},
            dp_rev={2: np.array([-0.4, 0.1, 0.3]), 3: np.array([0.2, -0.5, 0.1])},
            dw_min={2: -1.1, 3: 0.8}, dw_maj={2: 0.6, 3: -0.4}, dd_pp={2: -0.5, 3: 0.3},
        )
        m2 = dict(
            width=10,
            dp_fwd={4: np.array([0.3, -0.2, 0.4]), 5: np.array([0.1, 0.5, -0.2])},
            dp_rev={4: np.array([-0.2, 0.3, 0.1]), 5: np.array([0.4, -0.3, 0.2])},
            dw_min={4: -0.7, 5: 0.5}, dw_maj={4: 0.4, 5: -0.6}, dd_pp={4: -0.3, 5: 0.4},
        )
        L = 30
        g1, s1, g2, s2 = 10.0, "+", 8.0, "-"
        sc_fwd = score_phosphate_concordance(m1, g1, s1, m2, g2, s2)
        # Reverse-complement the entire 30-bp duplex: g -> L + 1 - (g + W - 1)
        g1_rc = L + 1.0 - (g1 + m1["width"] - 1.0)
        g2_rc = L + 1.0 - (g2 + m2["width"] - 1.0)
        sc_rc = score_phosphate_concordance(m1, g1_rc, "-", m2, g2_rc, "+")
        self.assertEqual(sc_fwd["n_shared_phosphates"], sc_rc["n_shared_phosphates"])
        self.assertAlmostEqual(sc_fwd["s_phos_dot"], sc_rc["s_phos_dot"], places=4)
        self.assertAlmostEqual(sc_fwd["s_groove_dot"], sc_rc["s_groove_dot"], places=4)
        self.assertAlmostEqual(sc_fwd["s_dpp_dot"], sc_rc["s_dpp_dot"], places=4)

    def test_pytorch_boltzmann_opp_bb_and_electrostatics_rc(self):
        try:
            import torch
            from torch_footprint import BoltzmannFootprintCooccupancyNet, charge_kernels_from_atomic_model
        except ImportError:
            self.skipTest("PyTorch not installed")

        rng = np.random.default_rng(19)
        B, K, L, hw = 2, 2, 24, 5
        k_len = 2 * hw + 1
        qp = rng.uniform(0.0, 0.5, size=(K, 6, k_len))
        qn = rng.uniform(0.0, 0.5, size=(K, 6, k_len))

        m = BoltzmannFootprintCooccupancyNet(
            K, half_window=hw, use_opp_bb_clamping=True, init_charge_kernels=(qp, qn),
            use_q_attr=True, seed=5, dtype=torch.float64,
        )
        with torch.no_grad():
            m.w_bb_boost.fill_(0.8)
            m.w_syn_bb.fill_(0.9)
            m.raw_q_rep.copy_(torch.tensor([1.2, 0.9], dtype=torch.float64))
            m.w_q_attr.fill_(0.4)

        a = torch.tensor(rng.normal(-1.0, 2.0, size=(B, 2 * K, L)), dtype=torch.float64)
        yh, p = m(a)
        a_rc = torch.cat([torch.flip(a[:, K:, :], [2]), torch.flip(a[:, :K, :], [2])], dim=1)
        yh_rc, p_rc = m(a_rc)
        p_exp = torch.cat([torch.flip(p[:, K:, :], [2]), torch.flip(p[:, :K, :], [2])], dim=1)

        # 1. Exact RC equivariance to < 1e-12 in float64 with both new mechanisms active!
        np.testing.assert_allclose(yh.detach().numpy(), yh_rc.detach().numpy(), atol=1e-12)
        np.testing.assert_allclose(p_rc.detach().numpy(), p_exp.detach().numpy(), atol=1e-12)

        # 2. Verify autograd flows into every new parameter
        loss = (yh ** 2).mean()
        loss.backward()
        for pname in ("w_bb_boost", "w_syn_bb", "raw_bb_gain", "raw_q_rep", "w_q_attr"):
            g = getattr(m, pname).grad
            self.assertIsNotNone(g, f"Missing gradient on {pname}")
            self.assertTrue(torch.all(torch.isfinite(g)), f"Non-finite gradient on {pname}")

        # 3. Default use_q_attr=False omits w_q_attr and like-charge repulsion lowers occupancy when raw_q_rep increases
        m_low = BoltzmannFootprintCooccupancyNet(K, half_window=hw, init_charge_kernels=(qp, qn), seed=5, dtype=torch.float64)
        self.assertFalse(hasattr(m_low, "w_q_attr"))
        m_hi = BoltzmannFootprintCooccupancyNet(K, half_window=hw, init_charge_kernels=(qp, qn), seed=5, dtype=torch.float64)
        with torch.no_grad():
            m_low.raw_q_rep.fill_(-10.0)
            m_hi.raw_q_rep.fill_(3.0)
        a_pair = torch.full((1, 2 * K, L), -12.0, dtype=torch.float64)
        a_pair[0, 0, 12] = 3.0
        a_pair[0, 1, 13] = 3.0
        _, p_low = m_low(a_pair)
        _, p_hi = m_hi(a_pair)
        self.assertLess(float(p_hi.sum().detach()), float(p_low.sum().detach()))

        # 4. charge_kernels_from_atomic_model filters inner basic patch (r < 12 A) and outputs unit-norm [6, k_len]
        mock_atom = dict(
            coords_local=np.array([[8.0, 0.0, 6.8], [14.0, 2.0, 6.8], [-13.0, 6.0, 10.2]]),
            charge=np.array([1.0, 1.0, -1.0]),
        )
        mock_fp = dict(width=8)
        kp_arr, kn_arr = charge_kernels_from_atomic_model(mock_atom, mock_fp, half_window=hw)
        self.assertEqual(kp_arr.shape, (6, k_len))
        self.assertEqual(kn_arr.shape, (6, k_len))
        self.assertGreaterEqual(float(kp_arr.min()), 0.0)
        self.assertAlmostEqual(float(np.linalg.norm(kp_arr)), 1.0, places=6)
        self.assertAlmostEqual(float(np.linalg.norm(kn_arr)), 1.0, places=6)
        # Inner-only positive atom at r=8 A must differ from r_min_A=0 inclusion
        mock_inner_only = dict(coords_local=np.array([[8.0, 0.0, 6.8], [-13.0, 6.0, 10.2]]), charge=np.array([1.0, -1.0]))
        kp_filt, _ = charge_kernels_from_atomic_model(mock_inner_only, mock_fp, half_window=hw, r_min_A=12.0)
        self.assertAlmostEqual(float(np.linalg.norm(kp_filt)), 0.0, places=6)

    def test_opposite_side_guard_and_bipartite_body_sec6_rc(self):
        from footprint import _flip_body_sec6_mask, compute_body_sec6_from_cylindrical

        # 1. Opposite-side ETS@31CY-like case: groove_clash_bp=4, bb_clash=0, opp_strand_bb=4, phi_ov=0°
        #    Must be allowed in BOTH balanced and strict, with is_opposite_side=True.
        fp_ets = dict(
            width=10,
            envelope=dict(
                dna_pos_min=1.0, dna_pos_max=8.5, body_pos_min=1.0, body_pos_max=8.8,
                phi_start=135.0, phi_span=145.0, r_min_A=1.0, r_max_A=26.0,
            ),
            col_masks=[4, 4, 5, 5, 1, 9, 9, 9, 9, 0],
        )
        r_bal = score_pair_cooccupancy(fp_ets, 3, "+", fp_ets, 7, "-", mode="balanced")
        r_str = score_pair_cooccupancy(fp_ets, 3, "+", fp_ets, 7, "-", mode="strict")
        self.assertFalse(r_bal["is_clash"])
        self.assertFalse(r_str["is_clash"])
        self.assertTrue(r_bal["is_opposite_side"])
        self.assertGreater(r_bal["delta_phi_deg"], 140.0)
        self.assertEqual(r_bal["opposite_strand_bb_bp"], 4)
        self.assertEqual(r_bal["backbone_clash_bp"], 0)

        # Adding a same-strand backbone clash at a shared groove column triggers groove_clash in balanced
        fp_same_bb = dict(fp_ets, col_masks=[4, 4, 5, 5, 1, 13, 9, 9, 9, 0])
        r_cl = score_pair_cooccupancy(fp_same_bb, 3, "+", fp_same_bb, 7, "-", mode="balanced")
        self.assertTrue(r_cl["is_clash"])

        # 2. Bipartite wide-wrapping DBD (phi_span=260° like POU2F1) with two distinct lobes in body_sec6:
        #    Lobe 1 at cols 1..3 in sector 0 (bit 1), Lobe 2 at cols 7..9 in sector 3 (bit 8).
        fp_pou = dict(
            width=10,
            envelope=dict(
                dna_pos_min=1.0, dna_pos_max=9.5, body_pos_min=1.0, body_pos_max=9.5,
                phi_start=20.0, phi_span=260.0, r_min_A=2.0, r_max_A=26.0,
            ),
            col_masks=[5, 5, 5, 0, 0, 0, 9, 9, 9, 0],
            body_sec6=dict(pos_start=1, masks=[1, 1, 1, 0, 0, 0, 8, 8, 8, 0]),
        )
        # Partner sitting opposite Lobe 1 (cols 1..3, sector 3 = bit 8 -> 0 overlapping cells!)
        fp_partner_opp = dict(
            width=6,
            envelope=dict(
                dna_pos_min=1.0, dna_pos_max=5.0, body_pos_min=1.0, body_pos_max=5.0,
                phi_start=170.0, phi_span=110.0, r_min_A=2.0, r_max_A=24.0,
            ),
            col_masks=[9, 9, 9, 0, 0, 0],
            body_sec6=dict(pos_start=1, masks=[8, 8, 8, 0, 0, 0]),
        )
        # Partner colliding with Lobe 1 (cols 1..3, sector 0 = bit 1 -> 3 overlapping cells!)
        fp_partner_hit = dict(fp_partner_opp, body_sec6=dict(pos_start=1, masks=[1, 1, 1, 0, 0, 0]))

        r_ok = score_pair_cooccupancy(fp_pou, 10, "+", fp_partner_opp, 10, "+", mode="balanced")
        r_hit = score_pair_cooccupancy(fp_pou, 10, "+", fp_partner_hit, 10, "+", mode="balanced")
        self.assertFalse(r_ok["is_clash"])
        self.assertEqual(r_ok["body_sec6_overlap_cells"], 0)
        self.assertTrue(r_hit["is_clash"])
        self.assertEqual(r_hit["body_sec6_overlap_cells"], 3)

        # 3. Exact RC invariance of body_sec6 and score_pair_cooccupancy (including opposite-side & sec6 fields)
        r_rc = score_pair_cooccupancy(fp_pou, 90, "-", fp_partner_opp, 94, "-", mode="balanced")
        self.assertEqual(r_ok["status"], r_rc["status"])
        self.assertEqual(r_ok["body_sec6_overlap_cells"], r_rc["body_sec6_overlap_cells"])
        self.assertEqual(r_ok["opposite_strand_bb_bp"], r_rc["opposite_strand_bb_bp"])
        # _flip_body_sec6_mask is an exact involution
        for m in range(64):
            self.assertEqual(_flip_body_sec6_mask(_flip_body_sec6_mask(m)), m)
        # compute_body_sec6_from_cylindrical matches helical twist unwinding
        b6 = compute_body_sec6_from_cylindrical([1.0] * 5 + [2.0] * 5, [0.0] * 5 + [360.0 / 10.5] * 5)
        self.assertEqual(b6, dict(pos_start=1, masks=[1, 1]))

    def test_row26_body_sec6_and_cli_scanner(self):
        import io
        import json
        import tempfile
        from contextlib import redirect_stdout
        from pathlib import Path
        from footprint import format_body_sec6_row
        import scan_cooccupancy

        # 1. Self-contained 26-row PFMC2 roundtrip (no sibling provenance JSON needed!)
        src = Path(__file__).parent / "atlas_v03" / "tier1" / "ERG_ID-3288" / "ERG_5YBD.pfmc2"
        if not src.exists():
            self.skipTest("atlas_v03 ERG_5YBD.pfmc2 not present")
        orig = read_pfmc2_footprint(src)
        self.assertIsNotNone(orig["body_sec6"])
        with tempfile.TemporaryDirectory() as td:
            p26 = Path(td) / "erg_v04.pfmc2"
            lines = src.read_text().splitlines()[:25]
            lines.append(format_body_sec6_row(orig["body_sec6"]))
            p26.write_text("\n".join(lines) + "\n")
            parsed26 = read_pfmc2_footprint(p26)
            self.assertEqual(parsed26["body_sec6"], orig["body_sec6"])

        # 2. CLI pair & seq modes (JSON output) on Morgunova 31CY duplex
        buf = io.StringIO()
        with redirect_stdout(buf):
            scan_cooccupancy.main(["pair", str(src), str(src), "--max-shift", "4", "--json"])
        out_pair = json.loads(buf.getvalue())
        native_rows = [r for r in out_pair["placements"] if r["orient"] == "+-" and r["dg_ctr"] == 0]
        self.assertEqual(len(native_rows), 1)
        self.assertFalse(native_rows[0]["is_clash"])
        self.assertTrue(native_rows[0]["is_opposite_side"])
        self.assertEqual(native_rows[0]["opposite_strand_bb_bp"], 4)

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            scan_cooccupancy.main([
                "seq", "--dna", "AAACCGGAAATCCTGTC", "--tfs", str(src),
                "--p-thresh", "5e-3", "--min-rel-score", "0.5", "--json",
            ])
        out_seq = json.loads(buf2.getvalue())
        self.assertEqual(len(out_seq), 1)
        self.assertEqual(len(out_seq[0]["hits"]), 2)
        self.assertEqual(len(out_seq[0]["interactions"]), 1)
        self.assertTrue(out_seq[0]["interactions"][0]["is_opposite_side"])

    def test_pytorch_boltzmann_pair_coop_rank_rc_and_grad(self):
        try:
            import torch
            from torch_footprint import BoltzmannFootprintCooccupancyNet
        except ImportError:
            self.skipTest("PyTorch not installed")

        rng = np.random.default_rng(31)
        B, K, L, hw = 2, 4, 28, 6
        m = BoltzmannFootprintCooccupancyNet(
            K, half_window=hw, use_opp_bb_clamping=True, pair_coop_rank=3, seed=7, dtype=torch.float64,
        )
        with torch.no_grad():
            m.pair_s_opp.copy_(torch.tensor([0.7, -0.5, 0.3], dtype=torch.float64))
            m.pair_s_bb.copy_(torch.tensor([-0.4, 0.9, 0.2], dtype=torch.float64))
            m.w_opp_boost.fill_(0.3)
            m.w_bb_boost.fill_(0.4)

        a = torch.tensor(rng.normal(-1.0, 1.5, size=(B, 2 * K, L)), dtype=torch.float64, requires_grad=True)
        a_rc = torch.cat([torch.flip(a[:, K:, :], [2]), torch.flip(a[:, :K, :], [2])], dim=1)
        y_f, p_f = m(a)
        y_r, p_r = m(a_rc)
        self.assertLess(float((y_f - y_r).abs().max().detach()), 1e-12)
        p_r_back = torch.cat([torch.flip(p_r[:, K:, :], [2]), torch.flip(p_r[:, :K, :], [2])], dim=1)
        self.assertLess(float((p_f - p_r_back).abs().max().detach()), 1e-12)

        loss = (y_f ** 2).sum() + 0.1 * m.pair_coop_reg()
        loss.backward()
        for pname in ("pair_u_opp", "pair_s_opp", "pair_u_bb", "pair_s_bb"):
            g = getattr(m, pname).grad
            self.assertIsNotNone(g)
            self.assertGreater(float(g.abs().sum()), 1e-8)

        mats = m.pair_interaction_matrices()
        self.assertIn("M_opp", mats)
        self.assertIn("M_bb", mats)
        self.assertLess(float(np.max(np.abs(mats["M_bb"] - mats["M_bb"].T))), 1e-12)

    def test_tier4_emit_26row_and_validate_roundtrip(self):
        import tempfile
        from batch_tier4_boltz2 import emit_tier4_pfmc2
        from audit_tiered_atlas import validate_pfmc2_file

        pfm = np.zeros((4, 8), dtype=float)
        for j, b in enumerate("GACCACCC"):
            pfm["ACGT".index(b), j] = 100.0
        geom = dict(
            pfm_position=4.5,
            phi_deg=120.5,
            r_A=11.25,
            z_A=11.9,
            axis_rms_A=0.42,
            mean_rise_A=3.38,
            score_bits=14.2,
            motif_start=4,
            overlap_bp=8,
            min_heavy_dist_A=2.85,
            n_paired_bp=14,
            envelope=dict(
                dna_pos_min=0.5, dna_pos_max=8.5,
                body_pos_min=0.0, body_pos_max=9.0,
                phi_start=60.0, phi_span=180.0,
                r_min_A=3.2, r_max_A=24.5,
            ),
            col_masks=[5, 5, 13, 9, 9, 5, 5, 1],
            body_sec6=dict(pos_start=1, masks=[3, 7, 14, 28, 56, 48, 33, 3]),
        )
        gate = dict(passed=True, reasons=[], conf_true=0.95, plddt_true=0.94, conf_delta=0.12, plddt_delta=0.09, groove_frac=1.0)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            pfm_p = td / "TEST_ZF.pfm"
            pfm_p.write_text("\n".join("\t".join(str(int(x)) for x in pfm[r]) for r in range(4)) + "\n")
            out_pf = td / "TESTZF_ID-9999_boltz2_t4.pfmc2"
            parsed = emit_tier4_pfmc2(
                out_pf, pfm, "ID-9999", geom,
                motif_meta=dict(motif_ID="ID-9999", filename="TEST_ZF.pfm", study="Jolma2013"),
                job=dict(uniprot="P00000", n_zf=3, dbd_len=90, n_tokens=121, consensus="GACCACCC", shuf_core="CCCAAGCC", shuf_max_match=3),
                true_conf=dict(confidence_score=0.95, complex_plddt=0.94),
                shuf_conf=dict(confidence_score=0.83, complex_plddt=0.85),
                gate=gate,
                cache_dir=td,
            )
            self.assertEqual(len(out_pf.read_text().splitlines()), 26)
            self.assertEqual(parsed["evidence_flag"], 4)
            self.assertEqual(parsed["com_scope_flag"], 1)
            self.assertEqual(parsed["body_sec6"], geom["body_sec6"])
            self.assertEqual(validate_pfmc2_file(out_pf, 4, td), [])

    def test_human_legnet_and_hybrid_boltzmann_rc_invariance(self):
        try:
            import torch
            from benchmark_lentimpra_gpu import HumanLegNet, HybridBoltzmannDeNovoMPRA, encode_dna_uint8
        except ImportError:
            self.skipTest("PyTorch not installed")

        seqs = ["ACGT" * 50, "GACCACCCAC" * 20]
        x = torch.from_numpy(encode_dna_uint8(seqs).astype(np.float32))
        x_rc = torch.flip(x, dims=[-2, -1])

        leg = HumanLegNet(seed=3)
        leg.eval()
        with torch.no_grad():
            self.assertLess(float((leg(x) - leg(x_rc)).abs().max()), 1e-6)

        pfm = np.full((4, 8), 10.0)
        pfm[0, :4] = 100.0
        fp = dict(
            width=8,
            envelope=dict(dna_pos_min=1.0, dna_pos_max=8.0, body_pos_min=1.0, body_pos_max=8.0, phi_start=45.0, phi_span=120.0, r_min_A=3.0, r_max_A=20.0),
            col_masks=[5, 5, 5, 5, 9, 9, 9, 9],
        )
        hyb = HybridBoltzmannDeNovoMPRA([pfm, pfm], [fp, fp], backbone="rescnn", half_window=6, seed=3)
        hyb.eval()
        with torch.no_grad():
            yh = hyb(x)
            yh_rc = hyb(x_rc)
            yb = hyb.boltz_branch(x)
            self.assertLess(float((yh - yh_rc).abs().max()), 1e-6)
            self.assertLess(float((yh - yb).abs().max()), 1e-6)


if __name__ == "__main__":
    unittest.main()



