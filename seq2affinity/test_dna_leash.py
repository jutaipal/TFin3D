#!/usr/bin/env python3
"""Unit tests for dna_leash.py: rigid-body preservation of TF2, correct bend direction (toward vs away),
exact WLC energy scaling with spacer length, and identity at zero deformation."""
from __future__ import annotations

import math
import unittest

import numpy as np

from dna_leash import apply_dna_leash_transform, generate_covariant_leash_poses, wlc_elastic_energy_kcal


class TestDnaLeash(unittest.TestCase):
    def test_wlc_scaling(self):
        # Shorter spacer must cost strictly MORE energy for the same bend/twist angle!
        e_short = wlc_elastic_energy_kcal(math.radians(15.0), math.radians(10.0), spacer_bp=4.0)
        e_long = wlc_elastic_energy_kcal(math.radians(15.0), math.radians(10.0), spacer_bp=12.0)
        self.assertGreater(e_short, 2.5 * e_long)
        self.assertGreater(e_short, 0.5)
        self.assertLess(e_short, 4.0)  # realistic ~1-2 kcal/mol range for 15 deg bend + 10 deg twist

    def test_rigid_preservation_and_bend_direction(self):
        rng = np.random.default_rng(12)
        # TF1 centered around (10, 0, 0), TF2 centered around (10, 0, 20)
        xyz1 = rng.normal(size=(40, 3)) + np.array([10.0, 0.0, 0.0])
        xyz2 = rng.normal(size=(40, 3)) + np.array([10.0, 0.0, 20.0])

        # Internal pairwise distances of TF2 MUST be strictly preserved under any DNA leash transform!
        d_orig = np.linalg.norm(xyz2[:, None, :] - xyz2[None, :, :], axis=2)
        poses, coords = generate_covariant_leash_poses(xyz1, xyz2)
        self.assertEqual(len(poses), 15)
        self.assertTrue(poses[0].is_rigid)
        np.testing.assert_allclose(coords[0], xyz2, atol=1e-9)

        for p, c in zip(poses, coords):
            d_new = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=2)
            np.testing.assert_allclose(d_new, d_orig, atol=1e-6)

        # Same-face proteins at (+10, 0, 0) and (+10, 0, 20): phi_rel=0 must bend concave toward +x,
        # bringing TF2 markedly closer to TF1 (> 4 A!), while phi_rel=180 bends convex (+4 A further away)!
        xyz1_same = np.array([[10.0, 0.0, 0.0], [11.0, 1.0, 0.0], [9.0, -1.0, 0.0]])
        xyz2_same = np.array([[10.0, 0.0, 20.0], [11.0, 1.0, 20.0], [9.0, -1.0, 20.0]])
        poses2, coords2 = generate_covariant_leash_poses(xyz1_same, xyz2_same)
        d_rigid = float(np.linalg.norm(coords2[0].mean(0) - xyz1_same.mean(0)))
        d_toward = float(np.linalg.norm(coords2[2].mean(0) - xyz1_same.mean(0)))  # theta_max, phi_rel=0
        d_away = float(np.linalg.norm(coords2[4].mean(0) - xyz1_same.mean(0)))    # theta_max, phi_rel=180
        self.assertLess(d_toward, d_rigid - 4.0, "phi=0 concave bend must move same-face TF2 >4A closer")
        self.assertGreater(d_away, d_rigid + 3.0, "phi=180 convex bend must move same-face TF2 >3A further")


if __name__ == "__main__":
    unittest.main(verbosity=2)
