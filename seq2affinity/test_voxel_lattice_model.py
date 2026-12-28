#!/usr/bin/env python3
"""Unit tests for voxel_lattice_model.py: zero AA leakage in Head B, zero HOH leakage in x_in,
shape checks, and bound-vs-unbound thermodynamic readout sanity."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from voxel_lattice_model import (
    CrystalLatticeVoxelNet,
    compute_thermo_scores,
    voxelize_batch_gpu,
)


class TestVoxelLatticeModel(unittest.TestCase):
    def test_zero_water_and_target_sc_leakage_in_input(self):
        # 1 intra bb atom, 1 target sc atom (flag 2), 1 inter atom (flag 1), 1 water atom (flag 8)
        coords = [np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [-2.0, 0.0, 0.0]], dtype=np.float32)]
        atype = [np.array([0, 2, 3, 5], dtype=np.uint8)]
        flags = [np.array([4, 2, 1, 8], dtype=np.uint8)]

        device = torch.device("cpu")
        x_b, y_sc, y_hoh = voxelize_batch_gpu(coords, atype, flags, device, drop_inter=False)
        x_u, _, _ = voxelize_batch_gpu(coords, atype, flags, device, drop_inter=True)

        # Target side chain (atype=2, intra) must NOT appear in x_in[:, 2]
        self.assertAlmostEqual(float(x_b[0, 2].sum()), 0.0, places=6)
        # Target side chain MUST appear in y_sc[:, 2]
        self.assertGreater(float(y_sc[0, 2].sum()), 0.5)
        # Water MUST appear in y_hoh[:, 0] and NEVER in x_in
        self.assertGreater(float(y_hoh[0, 0].sum()), 0.5)
        self.assertAlmostEqual(float(x_b[0, 4].sum()), 0.0, places=6)
        # Inter atom (atype=3 -> channel 8) present in bound, absent in unbound
        self.assertGreater(float(x_b[0, 8].sum()), 0.5)
        self.assertAlmostEqual(float(x_u[0, 8].sum()), 0.0, places=6)

    def test_headB_strictly_independent_of_aa_idx(self):
        model = CrystalLatticeVoxelNet(base_ch=8)
        model.eval()
        x = torch.randn(2, 10, 24, 24, 24)
        out1 = model(x, torch.tensor([0, 5]))
        out2 = model(x, torch.tensor([19, 12]))
        # Head B (id_logits) MUST be bit-for-bit identical regardless of aa_idx!
        torch.testing.assert_close(out1["id_logits"], out2["id_logits"], atol=0.0, rtol=0.0)
        # Head A (sc_logits) SHOULD depend on aa_idx
        self.assertGreater(float((out1["sc_logits"] - out2["sc_logits"]).abs().max()), 1e-4)

    def test_thermo_readout_shapes(self):
        model = CrystalLatticeVoxelNet(base_ch=8)
        model.eval()
        xb = torch.rand(3, 10, 24, 24, 24) * 0.1
        xu = xb.clone()
        xu[:, 5:] = 0.0
        th = compute_thermo_scores(model, xb, xu, torch.tensor([1, 4, 10]))
        for k in ("d_logp_id", "d_sc_entropy", "d_hoh_displace", "d_hoh_bridge", "decoy_score"):
            self.assertEqual(th[k].shape, (3,))


if __name__ == "__main__":
    unittest.main(verbosity=2)
