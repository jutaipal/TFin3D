"""Unit tests for PyTorch C=10 differentiable footprint layer (mean_field parity + Boltzmann physics)."""
import unittest
from pathlib import Path

import numpy as np
import torch

from diff_footprint import DifferentiableFootprintCooccupancyModel
from footprint import read_pfmc2_footprint
from torch_diff_footprint import DiffFootprintCooccupancyLayer, copy_numpy_to_torch_layer

BASE = Path(__file__).resolve().parent


def _load_two_fps():
    fp_maj = read_pfmc2_footprint(BASE / "atlas_v03/tier1/SPI1_ID-0123/SPI1_8E3K.pfmc2")
    fp_min = read_pfmc2_footprint(BASE / "atlas_v03/tier2/SOX4_ID-3423/SOX4_3U2B_t2.pfmc2")
    return [fp_maj, fp_min]


class TorchDiffFootprintTests(unittest.TestCase):
    def test_exact_parity_with_numpy_mean_field(self):
        fps = _load_two_fps()
        np_m = DifferentiableFootprintCooccupancyModel(2, half_window=8, n_steps=2, init_footprints=fps, seed=7)
        np_m.w_opp_groove = np.array(0.35)
        np_m.w_adj_body = np.array(0.12)
        np_m.w_syn_opp = np.array(0.45)

        th_m = DiffFootprintCooccupancyLayer(2, half_window=8, equilibrium="mean_field", n_steps=2, init_footprints=fps, seed=7, dtype=torch.float64)
        copy_numpy_to_torch_layer(np_m, th_m)

        rng = np.random.default_rng(123)
        a_np = rng.normal(-2.0, 2.0, size=(4, 4, 36))
        y_np, p_np, cache = np_m.forward(a_np)
        dy = rng.normal(0.0, 1.0, size=y_np.shape)
        g_np = np_m.backward(dy, cache, train_footprints=True)

        a_th = torch.tensor(a_np, dtype=torch.float64, requires_grad=True)
        y_th, p_th = th_m(a_th)
        loss = (y_th * torch.tensor(dy, dtype=torch.float64)).sum()
        loss.backward()

        self.assertLess(float(np.max(np.abs(y_np - y_th.detach().numpy()))), 1e-10)
        self.assertLess(float(np.max(np.abs(p_np - p_th.detach().numpy()))), 1e-10)
        for name in ("groove_logits", "body_d_min", "body_d_max", "phi_cos", "phi_sin", "logit_h",
                     "raw_clash", "w_opp_groove", "w_adj_body", "aff_scale", "aff_bias"):
            g_th = getattr(th_m, name).grad.detach().numpy()
            self.assertLess(float(np.max(np.abs(g_np[name] - g_th))), 1e-9, f"Grad mismatch for {name}")
        self.assertLess(float(np.max(np.abs(g_np["w_syn_opp"] - th_m.w_syn_opp.grad.detach().numpy()[0]))), 1e-9)
        self.assertLess(float(np.max(np.abs(g_np["readout_w"] - th_m.readout_w.grad.detach().numpy()[:, 0]))), 1e-9)

    def test_boltzmann_rc_equivariance_self_exclusion_and_affinity_invariance(self):
        fps = _load_two_fps()
        layer = DiffFootprintCooccupancyLayer(2, half_window=8, equilibrium="boltzmann", n_steps=2, init_footprints=fps, seed=3)
        with torch.no_grad():
            layer.raw_clash.fill_(np.log(np.e - 1.0))
            layer.raw_kappa.fill_(1.2)
            layer.w_opp_groove.fill_(0.0)
            layer.w_adj_body.fill_(0.0)
            layer.w_syn_opp.fill_(0.0)

        # 1. Exact RC equivariance on random input.
        rng = np.random.default_rng(42)
        a = torch.tensor(rng.normal(-2.0, 2.0, size=(3, 4, 36)), dtype=torch.float32)
        a_rc = torch.cat([a[:, 2:, :], a[:, :2, :]], dim=1).flip(2)
        with torch.no_grad():
            y1, p1 = layer(a)
            y2, p2 = layer(a_rc)
            p1_rc = torch.cat([p1[:, 2:, :], p1[:, :2, :]], dim=1).flip(2)
            self.assertLess(float((y1 - y2).abs().max()), 1e-5)
            self.assertLess(float((p1_rc - p2).abs().max()), 1e-5)

            # 2. Isolated single site follows exact Langmuir sigmoid(a).
            a_iso = torch.full((1, 4, 36), -15.0)
            a_iso[0, 0, 18] = 3.2
            _, p_iso = layer(a_iso)
            expected_iso = float(torch.sigmoid(torch.tensor(3.2)))
            self.assertAlmostEqual(float(p_iso[0, 0, 18]), expected_iso, places=4)

            # 3. Two identical strong clashing sites: affinity-invariant total occupancy ~ 1.0!
            tots = []
            for aff in (2.5, 3.5, 4.5):
                a_cl = torch.full((1, 4, 36), -15.0)
                a_cl[0, 0, 18] = aff
                a_cl[0, 2, 18] = aff
                _, p_cl = layer(a_cl)
                tot = float(p_cl[0, 0, 18] + p_cl[0, 2, 18])
                tots.append(tot)
                self.assertGreater(tot, 0.85, f"Under-occupied clash at aff={aff}: {tot}")
                self.assertLess(tot, 1.15, f"Over-occupied clash at aff={aff}: {tot}")
            # Spread across 2.0 log-affinity units should be tiny (< 0.05) — affinity-invariant!
            self.assertLess(max(tots) - min(tots), 0.05)

        # 4. Asymmetric clash (4.5 vs 2.5): strong site wins cleanly!
        a_as = torch.full((1, 4, 36), -15.0)
        a_as[0, 0, 18] = 4.5
        a_as[0, 2, 18] = 2.5
        _, p_as = layer(a_as)
        self.assertGreater(float(p_as[0, 0, 18]), 0.80)
        self.assertLess(float(p_as[0, 2, 18]), 0.20)

        # 5. Prior anchor loss is 0 at init and strictly positive after perturbation.
        self.assertAlmostEqual(float(layer.prior_anchor_loss()), 0.0, places=7)
        with torch.no_grad():
            layer.groove_logits[0, 0, 8] += 0.5
        self.assertGreater(float(layer.prior_anchor_loss()), 0.0)


if __name__ == "__main__":
    unittest.main()
