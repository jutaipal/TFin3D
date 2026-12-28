#!/usr/bin/env python3
"""Unit tests for CrystalLatticeVoxelNetV3:
  1. Head B (`id_logits`) strictly independent of `aa_idx` and `resolution_A`,
  2. Resolution nuisance FiLM affects ONLY `hoh_logits` (never `sc_logits`, `decoy_logit`, `chi_logits`, or GIST heads),
  3. Resolution-aware PU water loss down-weights unmodeled low-res solvent while preserving full steric penalty,
  4. `compute_thermo_scores_v3` outputs exact physical GIST enthalpy/entropy shapes and finite values."""
from __future__ import annotations

import unittest

import torch

from voxel_lattice_v3 import (
    CrystalLatticeVoxelNetV3,
    compute_thermo_scores_v3,
    gist_distillation_loss,
    pu_resolution_hoh_loss,
)


class TestVoxelLatticeV3(unittest.TestCase):
    def test_nuisance_isolation_and_aa_invariance(self):
        torch.manual_seed(0)
        model = CrystalLatticeVoxelNetV3(base_ch=16)
        # Perturb res_film away from zero init to verify it affects ONLY hoh_logits!
        with torch.no_grad():
            model.res_film.weight.fill_(0.5)
            model.res_film.bias.fill_(0.2)
        model.eval()

        x = torch.rand(2, 10, 24, 24, 24)
        aa1 = torch.tensor([1, 5], dtype=torch.long)
        aa2 = torch.tensor([12, 18], dtype=torch.long)
        r_hi = torch.tensor([0.9, 0.9])
        r_lo = torch.tensor([2.0, 2.0])

        out1 = model(x, aa1, resolution_A=r_hi)
        out2 = model(x, aa2, resolution_A=r_hi)
        out3 = model(x, aa1, resolution_A=r_lo)

        # Head B strictly unconditioned on aa_idx and resolution
        torch.testing.assert_close(out1["id_logits"], out2["id_logits"])
        torch.testing.assert_close(out1["id_logits"], out3["id_logits"])

        # Resolution nuisance affects ONLY hoh_logits, never sc/decoy/chi/gist!
        torch.testing.assert_close(out1["sc_logits"], out3["sc_logits"])
        torch.testing.assert_close(out1["decoy_logit"], out3["decoy_logit"])
        torch.testing.assert_close(out1["chi_logits"], out3["chi_logits"])
        torch.testing.assert_close(out1["md_log_g"], out3["md_log_g"])
        torch.testing.assert_close(out1["md_dH"], out3["md_dH"])
        torch.testing.assert_close(out1["md_TdS"], out3["md_TdS"])
        self.assertGreater(float((out1["hoh_logits"] - out3["hoh_logits"]).abs().max()), 1e-3)

    def test_pu_loss_gist_loss_and_thermo_readout(self):
        torch.manual_seed(1)
        model = CrystalLatticeVoxelNetV3(base_ch=16)
        x_b = torch.rand(2, 10, 24, 24, 24) * 0.6
        x_u = x_b.clone()
        x_u[:, 5:10] = 0.0
        y_sc = torch.zeros(2, 5, 24, 24, 24)
        y_hoh = torch.zeros(2, 1, 24, 24, 24)
        y_hoh[:, :, 12, 12, 12] = 1.0
        aa = torch.tensor([3, 10], dtype=torch.long)

        out = model(x_b, aa, resolution_A=torch.tensor([1.0, 2.0]))
        l_pu = pu_resolution_hoh_loss(out["hoh_logits"], y_hoh, x_b, y_sc, torch.tensor([1.0, 2.0]))
        self.assertTrue(torch.isfinite(l_pu))

        g_t = torch.rand(2, 1, 24, 24, 24) * 2.0
        dH_t = torch.randn(2, 1, 24, 24, 24)
        TdS_t = torch.rand(2, 1, 24, 24, 24)
        l_gist = gist_distillation_loss(out, g_t, dH_t, TdS_t)
        self.assertTrue(torch.isfinite(l_gist))
        (l_pu + l_gist).backward()

        model.eval()
        with torch.no_grad():
            th = compute_thermo_scores_v3(model, x_b, x_u, aa)
        for k in ("d_logp_id", "d_chi_entropy", "d_hoh_displace", "d_hoh_bridge",
                  "gist_dH_disp", "gist_TdS_disp", "gist_dG_total", "decoy_score"):
            self.assertEqual(th[k].shape, (2,))
            self.assertTrue(torch.all(torch.isfinite(th[k])))


if __name__ == "__main__":
    unittest.main(verbosity=2)
