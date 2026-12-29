#!/usr/bin/env python3
"""Unit tests for v5 order-agnostic whole-sidechain masking & correlated entropy."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from voxel_lattice_v3 import CrystalLatticeVoxelNetV3
from voxel_lattice_v5 import (
    BIT_OTHER_SC,
    apply_order_agnostic_sc_mask,
    compute_correlated_thermo_v5,
    compute_patch_chain_rule_entropy_v5,
    strip_other_sidechains,
)


class TestVoxelLatticeV5(unittest.TestCase):
    def test_whole_residue_sidechain_masking_invariants(self):
        # 2 neighbor residues (rg=1 and rg=2), each with backbone (bit32=0) + sidechain (bit32=1),
        # plus target sidechain (bit2) and water (bit8)
        c = np.zeros((10, 3), dtype=np.float32)
        a = np.zeros(10, dtype=np.uint8)
        fl = np.array([
            4, 2, 8,                 # target bb, target sc, HOH (rg=0)
            0, BIT_OTHER_SC, BIT_OTHER_SC,     # neighbor 1 bb + 2 sc atoms
            1, 1 | BIT_OTHER_SC, 1 | BIT_OTHER_SC, 1 | BIT_OTHER_SC,  # inter neighbor 2 bb + 3 sc atoms
        ], dtype=np.uint8)
        rg = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2], dtype=np.uint8)

        # bb_only MUST strip ALL bit-32 atoms while preserving target bb, target sc, HOH, and neighbor bb!
        _, _, fl_bb = strip_other_sidechains([c], [a], [fl])
        self.assertEqual(fl_bb[0].tolist(), [4, 2, 8, 0, 1])

        # Partial masking MUST drop entire residue groups atomically (either all 2 atoms of rg=1 or 0!)
        rng = np.random.default_rng(7)
        seen_partial = False
        for _ in range(40):
            _, _, fm = apply_order_agnostic_sc_mask([c], [a], [fl], [rg], rng, mode="train_mixture")
            n_other_sc = int(np.sum((fm[0] & BIT_OTHER_SC) != 0))
            self.assertIn(n_other_sc, (0, 2, 3, 5))  # atomic whole-residue drops only!
            if n_other_sc in (2, 3):
                seen_partial = True
            # Target bb, target sc, HOH, and both neighbor backbones ALWAYS preserved
            self.assertEqual(int(np.sum(fm[0] == 4)), 1)
            self.assertEqual(int(np.sum(fm[0] == 2)), 1)
            self.assertEqual(int(np.sum(fm[0] == 8)), 1)
        self.assertTrue(seen_partial)

    def test_correlated_thermo_and_chain_rule_patch_entropy(self):
        torch.manual_seed(0)
        model = CrystalLatticeVoxelNetV3(base_ch=16).eval()
        device = torch.device("cpu")
        c = np.random.default_rng(1).uniform(-6, 6, size=(20, 3)).astype(np.float32)
        a = np.random.default_rng(2).integers(0, 5, size=20, dtype=np.uint8)
        fl = np.array([4, 2] + [0, BIT_OTHER_SC] * 4 + [1, 1 | BIT_OTHER_SC] * 5, dtype=np.uint8)
        aa = torch.tensor([1, 11], dtype=torch.long)  # ARG, LYS (4 chis each)

        th = compute_correlated_thermo_v5(model, [c, c], [a, a], [fl, fl], aa, device)
        for k in ("s_chi_b_bb", "s_chi_u_bb", "I_sc_bound", "I_sc_unbound", "dI_sc_inter", "d_chi_ent_corr"):
            self.assertEqual(th[k].shape, (2,))
            self.assertTrue(torch.all(torch.isfinite(th[k])))
        # Exact algebraic identity: d_chi_ent_corr == 0.5 * (d_chi_ent_bb + d_chi_entropy)
        torch.testing.assert_close(th["d_chi_ent_corr"], 0.5 * (th["d_chi_ent_bb"] + th["d_chi_entropy"]))

        # Chain-rule patch entropy on a 3-residue coupled patch
        patch = []
        for uid in (10, 11, 12):
            uids = np.array([uid, uid] + [10, 10, 11, 11, 12, 12, 99, 99] + [10, 10, 11, 11, 12, 12, 99, 99, 99, 99])
            patch.append({"coords": c, "atype": a, "flags": fl, "res_uid_per_atom": uids, "self_uid": uid, "aa_idx": 1})
        res = compute_patch_chain_rule_entropy_v5(model, patch, device, n_perms=3)
        self.assertGreater(res["S_indep"], 0.0)
        self.assertGreater(res["S_joint"], 0.0)
        self.assertAlmostEqual(res["I_patch"], res["S_indep"] - res["S_joint"], places=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
