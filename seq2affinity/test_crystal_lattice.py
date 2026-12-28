#!/usr/bin/env python3
"""Unit tests for crystal_lattice.py: frame rigid-body invariance, ideal CB placement, and symmetry contacts."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from crystal_lattice import backbone_frame, download_cif, extract_crystal_contacts


class TestCrystalLattice(unittest.TestCase):
    def test_backbone_frame_rigid_invariance(self):
        n = np.array([1.2, 2.3, -0.5])
        ca = np.array([2.5, 2.9, 0.1])
        c = np.array([3.6, 1.9, 0.4])
        o1, R1 = backbone_frame(n, ca, c)

        # Random rigid rotation + translation
        rng = np.random.default_rng(7)
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        t = np.array([17.3, -9.2, 4.1])

        o2, R2 = backbone_frame(n @ Q.T + t, ca @ Q.T + t, c @ Q.T + t)
        p = np.array([2.1, 4.2, 1.5])
        loc1 = (p - o1) @ R1.T
        loc2 = ((p @ Q.T + t) - o2) @ R2.T
        np.testing.assert_allclose(loc1, loc2, atol=1e-6)
        self.assertAlmostEqual(np.linalg.det(R1), 1.0, places=6)

    def test_real_crystal_symmetry_contacts_and_waters(self):
        # 1B2P / 1C5E (high-res X-ray crystal) — verify symmetry mates & explicit HOH extraction
        cache = Path("/home/agy/.gemini/antigravity-cli/brain/1835928d-c749-4ab1-b444-de6dda936e79/scratch/data/cif_cache")
        cif = download_cif("1C5E", cache)
        self.assertIsNotNone(cif)
        recs = extract_crystal_contacts(cif, "1C5E")
        self.assertGreater(len(recs), 5, "Expected clean crystal-packing contacts in 1C5E")
        # Check ideal CB centering: non-GLY target side-chain atoms should sit near the origin (< 4.5 A)
        cb_dists = []
        for r in recs:
            if r["aa"] == "GLY":
                continue
            sc_mask = (r["flags"] & 2) != 0
            if np.any(sc_mask):
                cb_dists.append(float(np.min(np.linalg.norm(r["coords"][sc_mask], axis=1))))
        self.assertGreater(len(cb_dists), 0)
        self.assertLess(float(np.median(cb_dists)), 0.6, "CB should lie near local box origin")
        # Check explicit waters and symmetry-mate inter-chain atoms are present
        self.assertGreater(sum(r["n_waters"] for r in recs), 0)
        self.assertTrue(all(r["patch_image_idx"] != 0 for r in recs))
        self.assertTrue(all(r["n_inter_atoms"] >= 4 for r in recs))


if __name__ == "__main__":
    unittest.main(verbosity=2)
