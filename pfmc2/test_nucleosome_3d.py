"""Unit tests for the 1KX5 crystal 3D C=10 nucleosome footprint and differentiable competition layer."""
import json
import unittest
from pathlib import Path

import numpy as np
import torch

from diff_footprint import RC_PERM_10
from torch_diff_footprint import (
    DEFAULT_NUCLEOSOME_FOOTPRINT_PATH,
    DiffFootprintCooccupancyLayer,
    load_nucleosome_footprint_json,
)

BASE = Path(__file__).resolve().parent
ATLAS_COMPACT = BASE / "atlas_v03" / "atlas_v03_compact.json"
CLASH_ATLAS_JSON = BASE / "atlas_v03" / "nucleosome_159tf_clash_atlas.json"


def _load_atlas_fps(*tf_names: str) -> list[dict]:
    entries = json.loads(ATLAS_COMPACT.read_text())["entries"]
    by_tf = {}
    for e in entries:
        if e["tf"] not in by_tf:
            by_tf[e["tf"]] = e["footprint"]
    return [by_tf[name] for name in tf_names]


def _random_onehot(batch: int, length: int, seed: int = 0, dtype=torch.float32) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, 4, size=(batch, length))
    oh = np.zeros((batch, 4, length), dtype=np.float64)
    for b in range(batch):
        oh[b, idx[b], np.arange(length)] = 1.0
    return torch.tensor(oh, dtype=dtype)


class Nucleosome3DTests(unittest.TestCase):
    def test_1kx5_footprint_and_159tf_clash_invariants(self):
        nuc = load_nucleosome_footprint_json(DEFAULT_NUCLEOSOME_FOOTPRINT_PATH)
        self.assertEqual(nuc["pdb_id"], "1KX5")
        self.assertEqual(len(nuc["dyad_offsets"]), 147)
        self.assertEqual(nuc["dyad_offsets"][0], -73)
        self.assertEqual(nuc["dyad_offsets"][-1], 73)

        rc = np.asarray(RC_PERM_10, dtype=int)
        for key in ("F_core", "F_arm", "F_gyre"):
            F_arr = np.asarray(nuc[key], dtype=np.float64)
            self.assertEqual(F_arr.shape, (10, 147))
            self.assertLess(float(np.max(np.abs(F_arr - F_arr[rc, ::-1]))), 1e-12)

        summ = nuc["summary"]
        for key in ("core", "arm", "gyre"):
            self.assertGreater(summ["raw_rc_dyad_corr"][key], 0.97)
        self.assertAlmostEqual(summ["histone_minor_groove_dominant_period_bp"], 10.5, delta=0.5)
        self.assertGreater(
            summ["h3h4_core_body_mean_inner36_vs_outer36"][0],
            2.0 * summ["h3h4_core_body_mean_inner36_vs_outer36"][1],
        )
        self.assertGreater(
            summ["h2ah2b_arm_body_mean_inner36_vs_outer36"][1],
            1.5 * summ["h2ah2b_arm_body_mean_inner36_vs_outer36"][0],
        )

        clash = json.loads(CLASH_ATLAS_JSON.read_text())
        self.assertEqual(clash["n_tfs"], 159)
        by_tf = {e["tf"]: e for e in clash["entries"]}
        for pioneer in ("FOXK1", "AR", "EBF1"):
            self.assertLess(by_tf[pioneer]["min_clash_core"], 0.08, pioneer)
            self.assertGreater(by_tf[pioneer]["rot_mod_10p5bp"], 0.40, pioneer)
        for wrapper in ("CTCF", "ZNF410", "ZBTB20"):
            self.assertGreater(by_tf[wrapper]["min_clash_core"], 0.34, wrapper)

    def test_160tf_tier4_compact_and_1kx5_clash_atlas(self):
        compact_160 = BASE / "atlas_v03" / "atlas_v03_compact_160tf.json"
        clash_160 = BASE / "atlas_v03" / "nucleosome_160tf_clash_atlas.json"
        self.assertTrue(compact_160.exists(), f"Missing {compact_160}")
        self.assertTrue(clash_160.exists(), f"Missing {clash_160}")
        c_data = json.loads(compact_160.read_text())
        self.assertEqual(c_data["n_unique_tfs"], 160)
        self.assertGreaterEqual(c_data["n_motifs"], 200)
        self.assertGreaterEqual(c_data["tier_counts"]["4"], 23)
        tfs = {e["tf"] for e in c_data["entries"]}
        for req in ("GATA1", "TAL1", "CTCF", "FOXK1", "ZNF713", "ZSCAN9"):
            self.assertIn(req, tfs, req)

        cl_data = json.loads(clash_160.read_text())
        self.assertEqual(cl_data["n_unique_tfs"], 160)
        self.assertEqual(cl_data["n_tfs"], c_data["n_motifs"])
        by_tf = {}
        for row in cl_data["entries"]:
            self.assertGreaterEqual(row["min_clash_core"], 0.0)
            self.assertLessEqual(row["max_clash_core"], 1.0)
            by_tf.setdefault(row["tf"], row)
        for req in ("GATA1", "TAL1", "ZNF713"):
            self.assertIn(req, by_tf, req)

    def test_alpha_zero_recovers_exact_naked_dna(self):
        fps = _load_atlas_fps("FOXK1", "CTCF")
        a_raw = torch.tensor(np.random.default_rng(7).normal(-2.0, 2.0, size=(3, 4, 180)), dtype=torch.float32)
        x_oh = _random_onehot(3, 180, seed=11)

        naked = DiffFootprintCooccupancyLayer(2, half_window=10, init_footprints=fps, use_nucleosome=False, seed=3)
        with torch.no_grad():
            y_n, p_n = naked(a_raw)

        for mode in ("crystal_3d", "1d_two_zone"):
            nuc_layer = DiffFootprintCooccupancyLayer(
                2,
                half_window=10,
                init_footprints=fps,
                use_nucleosome=True,
                nucleosome_mode=mode,
                seed=3,
            )
            with torch.no_grad():
                nuc_layer.nucleosome.raw_alpha_nuc.fill_(-40.0)
                nuc_layer.w_nuc_basal.fill_(2.5)
                y_c, p_c = nuc_layer(a_raw, x_oh)
            self.assertLess(float((y_n - y_c).abs().max()), 1e-6, mode)
            self.assertLess(float((p_n - p_c).abs().max()), 1e-6, mode)

    def test_exact_rc_equivariance_and_precomputed_feats_parity(self):
        fps = _load_atlas_fps("FOXK1", "CTCF", "SPI1")
        rng = np.random.default_rng(21)
        a = torch.tensor(rng.normal(-1.5, 1.8, size=(2, 6, 180)), dtype=torch.float64)
        x_oh = _random_onehot(2, 180, seed=29, dtype=torch.float64)
        a_rc = torch.cat([a[:, 3:, :], a[:, :3, :]], dim=1).flip(2)
        x_rc = x_oh.flip(1).flip(2)

        for mode in ("crystal_3d", "1d_two_zone"):
            layer = DiffFootprintCooccupancyLayer(
                3,
                half_window=10,
                init_footprints=fps,
                use_nucleosome=True,
                nucleosome_mode=mode,
                init_alpha_nuc=0.8,
                seed=5,
                dtype=torch.float64,
            )
            with torch.no_grad():
                layer.nucleosome.w_polyA_arm.fill_(0.4)
                layer.nucleosome.raw_w_arm_evict.fill_(0.3)
                layer.nucleosome.raw_w_arm_mask.fill_(-0.4)
                layer.w_nuc_basal.fill_(-0.7)
                layer.calibrate_nucleosome_from_affinities(a, x_oh)

                y1, p1, info1 = layer(a, x_oh, return_nuc_info=True)
                y2, p2, info2 = layer(a_rc, x_rc, return_nuc_info=True)
                p1_rc = torch.cat([p1[:, 3:, :], p1[:, :3, :]], dim=1).flip(2)

                self.assertLess(float((y1 - y2).abs().max()), 1e-11, mode)
                self.assertLess(float((p1_rc - p2).abs().max()), 1e-11, mode)
                self.assertLess(float((info1["cov_nuc"].flip(1) - info2["cov_nuc"]).abs().max()), 1e-11, mode)
                self.assertLess(float((info1["p_nuc_dyad"].flip(2) - info2["p_nuc_dyad"]).abs().max()), 1e-11, mode)

                # Precomputed sequence feature parity.
                feats = layer.nucleosome.precompute_sequence_features(x_oh)
                y1_pre, p1_pre = layer(a, nuc_seq_feats=feats)
                self.assertLess(float((y1 - y1_pre).abs().max()), 1e-12, mode)
                self.assertLess(float((p1 - p1_pre).abs().max()), 1e-12, mode)

    def test_3d_rotational_phase_selectivity_pioneer_vs_wrapper(self):
        """Pinned 1KX5 dyad: FOXK1 shows strong ~10.5-bp phase modulation; CTCF stays occluded."""
        fps = _load_atlas_fps("FOXK1", "CTCF")
        layer = DiffFootprintCooccupancyLayer(
            2,
            half_window=10,
            init_footprints=fps,
            use_nucleosome=True,
            nucleosome_mode="crystal_3d",
            init_alpha_nuc=5.0,
            seed=1,
        )
        with torch.no_grad():
            layer.aff_scale.fill_(1.0)
            layer.aff_bias.fill_(0.0)
            layer.nucleosome.raw_nuc_sens.fill_(4.0)  # s ~= 0.982 (equal intrinsic sensitivity; difference is pure 3D!)

        L = 201
        d0 = 100
        # Pin a single nucleosome dyad at d0 (ratio_d = exp(6) / 147 ~= 2.75 at d0, ~0 elsewhere).
        log_w_pin = torch.full((1, 1, L), -25.0)
        log_w_pin[0, 0, d0] = 6.0

        offsets = list(range(-30, 31))
        fox_occ, ctcf_occ = [], []
        fox_clash, ctcf_clash = [], []
        with torch.no_grad():
            for off in offsets:
                pos = d0 + off
                # Probe FOXK1 alone
                a_f = torch.full((1, 4, L), -15.0)
                a_f[0, 0, pos] = 1.5
                _, p_f, inf_f = layer(a_f, log_w_nuc_override=log_w_pin, return_nuc_info=True)
                fox_occ.append(float(p_f[0, 0, pos]))
                fox_clash.append(float(inf_f["c_nuc"][0, 0, pos]))

                # Probe CTCF alone
                a_c = torch.full((1, 4, L), -15.0)
                a_c[0, 1, pos] = 1.5
                _, p_c, inf_c = layer(a_c, log_w_nuc_override=log_w_pin, return_nuc_info=True)
                ctcf_occ.append(float(p_c[0, 1, pos]))
                ctcf_clash.append(float(inf_c["c_nuc"][0, 1, pos]))

        fox_occ = np.array(fox_occ)
        ctcf_occ = np.array(ctcf_occ)
        fox_clash = np.array(fox_clash)
        ctcf_clash = np.array(ctcf_clash)

        # FOXK1 accesses the solvent face periodically (~10.5 bp), with >5x clash contrast!
        self.assertGreater(float(fox_clash.max() / max(fox_clash.min(), 1e-8)), 4.0)
        self.assertGreater(float(fox_occ.max() / max(fox_occ.min(), 1e-8)), 1.8)
        # Verify ~5-bp half-turn shift from the best FOXK1 solvent phase drops occupancy sharply.
        best_idx = int(np.argmax(fox_occ))
        anti_idx = best_idx + 5 if best_idx + 5 < len(fox_occ) else best_idx - 5
        self.assertGreater(fox_occ[best_idx] - fox_occ[anti_idx], 0.25)

        # CTCF (330-deg wrapper) has >3x higher minimum clash than FOXK1 and stays blocked at all phases.
        self.assertGreater(float(ctcf_clash.min()), 3.0 * float(fox_clash.min()))
        self.assertGreater(float(fox_occ.max()), float(ctcf_occ.max()) + 0.20)

    def test_outer_36bp_h2a_h2b_arm_peel_off(self):
        """Lowering w_arm_mask relieves blocking across outer arms (|d| in [45,55]) much more than near dyad (|d|<=10)."""
        fps = _load_atlas_fps("CTCF")
        layer = DiffFootprintCooccupancyLayer(
            1,
            half_window=10,
            init_footprints=fps,
            use_nucleosome=True,
            nucleosome_mode="crystal_3d",
            init_alpha_nuc=5.0,
            seed=2,
        )
        L = 201
        d0 = 100
        log_w_pin = torch.full((1, 1, L), -25.0)
        log_w_pin[0, 0, d0] = 6.0

        def probe(pos: int, raw_arm: float) -> float:
            with torch.no_grad():
                layer.nucleosome.raw_w_arm_mask.fill_(raw_arm)
                a = torch.full((1, 2, L), -15.0)
                a[0, 0, pos] = 1.5
                _, p = layer(a, log_w_nuc_override=log_w_pin)
                return float(p[0, 0, pos])

        relief_arm = float(np.mean([probe(d0 + d, -10.0) - probe(d0 + d, 10.0) for d in (-55, -50, -45, 45, 50, 55)]))
        relief_core = float(np.mean([probe(d0 + d, -10.0) - probe(d0 + d, 10.0) for d in (-10, -5, 0, 5, 10)]))
        self.assertGreater(relief_arm, 0.10)
        self.assertGreater(relief_arm, 1.5 * max(relief_core, 1e-6))

    def test_mirny_collaborative_eviction_and_polyA_preference(self):
        fps = _load_atlas_fps("CTCF", "SPI1")
        layer = DiffFootprintCooccupancyLayer(
            2,
            half_window=10,
            init_footprints=fps,
            use_nucleosome=True,
            nucleosome_mode="crystal_3d",
            init_alpha_nuc=2.0,
            seed=4,
        )
        L = 200
        with torch.no_grad():
            layer.nucleosome.mu_nuc.fill_(2.5)
            # Single probe TF at position 100
            a_alone = torch.full((1, 4, L), -15.0)
            a_alone[0, 0, 100] = 1.2
            _, p_alone, inf_alone = layer(a_alone, return_nuc_info=True)

            # Add 3 helper TFs inside the same 147-bp nucleosome window (non-overlapping with pos 100)
            a_coop = a_alone.clone()
            for pos in (60, 80, 130):
                a_coop[0, 1, pos] = 3.5
            _, p_coop, inf_coop = layer(a_coop, return_nuc_info=True)

            # Helper TFs collaboratively evict the nucleosome and boost probe occupancy at pos 100!
            self.assertLess(float(inf_coop["p_nuc_dyad"][0, 0, 100]), float(inf_alone["p_nuc_dyad"][0, 0, 100]) - 0.1)
            self.assertGreater(float(p_coop[0, 0, 100]), float(p_alone[0, 0, 100]) + 0.02)

            # Sequence specificity: poly(dA:dT) DNA yields lower nucleosome affinity & higher TF occupancy than GC DNA.
            x_polyA = torch.zeros((1, 4, L))
            x_polyA[0, 0, :] = 1.0  # all A
            x_gc = torch.zeros((1, 4, L))
            x_gc[0, 1, 0::2] = 1.0
            x_gc[0, 2, 1::2] = 1.0  # alternating CG

            a_n_polyA = layer.nucleosome.sequence_affinity(x_polyA)
            a_n_gc = layer.nucleosome.sequence_affinity(x_gc)
            self.assertLess(float(a_n_polyA.mean()), float(a_n_gc.mean()) - 2.0)

            _, p_polyA = layer(a_alone, x_polyA)
            _, p_gc = layer(a_alone, x_gc)
            self.assertGreater(float(p_polyA[0, 0, 100]), float(p_gc[0, 0, 100]) + 0.05)

    def test_all_nucleosome_parameters_have_finite_nonzero_gradients(self):
        fps = _load_atlas_fps("FOXK1", "CTCF", "SPI1")
        layer = DiffFootprintCooccupancyLayer(
            3,
            half_window=10,
            init_footprints=fps,
            use_nucleosome=True,
            nucleosome_mode="crystal_3d",
            init_alpha_nuc=0.5,
            seed=9,
        )
        rng = np.random.default_rng(101)
        a = torch.tensor(rng.normal(-1.0, 1.5, size=(4, 6, 180)), dtype=torch.float32)
        x_oh = _random_onehot(4, 180, seed=102)
        layer.calibrate_nucleosome_from_affinities(a, x_oh)
        with torch.no_grad():
            layer.w_nuc_basal.fill_(0.2)

        y_hat, _ = layer(a, x_oh)
        loss = (y_hat - torch.tensor([0.5, -0.3, 1.1, -0.8])).pow(2).mean()
        loss.backward()

        for pname in (
            "raw_alpha_nuc",
            "mu_nuc",
            "w_gc",
            "w_polyA",
            "w_rot",
            "w_polyA_arm",
            "raw_w_arm_evict",
            "raw_w_arm_mask",
            "raw_w_gyre",
            "raw_nuc_sens",
        ):
            p = getattr(layer.nucleosome, pname)
            self.assertIsNotNone(p.grad, f"Missing grad for {pname}")
            self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad for {pname}")
            self.assertGreater(float(p.grad.abs().max()), 1e-10, f"Zero grad for {pname}")
        self.assertIsNotNone(layer.w_nuc_basal.grad)
        self.assertGreater(float(layer.w_nuc_basal.grad.abs().max()), 1e-10)


if __name__ == "__main__":
    unittest.main()
