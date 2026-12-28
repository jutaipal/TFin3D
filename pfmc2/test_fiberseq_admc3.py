"""Unit tests for .pfmc3 / .admc3 numbers-only motif formats and 4-base / 5-base Fiber-seq 3D layers."""
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from admc3 import (
    ADMC3_NUM_ROWS,
    DINUC_ORDER_16,
    PFMC3_NUM_ROWS,
    RC_PERM_8,
    RC_PERM_16,
    compute_empirical_dinuc_matrix,
    pfmc2_to_admc3_record,
    pfmc2_to_pfmc3_record,
    rc_c3_record,
    read_admc3,
    read_pfmc3,
    validate_c3_file,
    write_admc3,
    write_pfmc3,
)
from fiberseq_layer import (
    FiberSeq3DModel,
    fiberseq_allelic_contrast_loss,
    fiberseq_masked_bce_loss,
    pred_m6a_window_acc,
    rc_mod4_tensor,
    rc_x8_tensor,
    split_x8_tensor,
)
from pilot_nucleosome_3d import build_pwm_kernels
from train_fiberseq_allelic import _rc_pair_batch

BASE = Path(__file__).resolve().parent
ATLAS_COMPACT = BASE / "atlas_v03" / "atlas_v03_compact.json"
CTCF_PFMC2 = BASE / "atlas_v03" / "tier1" / "CTCF_ID-0002" / "CTCF_5K5H.pfmc2"


def _load_tfs(*names: str):
    entries = json.loads(ATLAS_COMPACT.read_text())["entries"]
    by_tf = {}
    for e in entries:
        if e["tf"] not in by_tf:
            by_tf[e["tf"]] = (np.asarray(e["pfm"], dtype=np.float64), e["footprint"])
    pfms = [by_tf[n][0] for n in names]
    fps = [by_tf[n][1] for n in names]
    return build_pwm_kernels(pfms, k_len=21), fps


def _random_x8(batch: int, length: int, seed: int = 0, dtype=torch.float64) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, 4, size=(batch, length))
    x8 = np.zeros((batch, 8, length), dtype=np.float64)
    mask = np.zeros((batch, 4, length), dtype=np.float64)
    for b in range(batch):
        x8[b, idx[b], np.arange(length)] = 1.0
        # Additive mA at A, TomA at T, mC at CpG C, GomC at CpG G
        is_a = idx[b] == 0
        is_t = idx[b] == 3
        is_cg = (idx[b, :-1] == 1) & (idx[b, 1:] == 2)
        cpg_c = np.zeros(length, dtype=bool); cpg_c[:-1] = is_cg
        cpg_g = np.zeros(length, dtype=bool); cpg_g[1:] = is_cg
        x8[b, 4, is_a] = rng.uniform(0.0, 0.4, size=int(is_a.sum()))
        x8[b, 5, is_t] = rng.uniform(0.0, 0.4, size=int(is_t.sum()))
        x8[b, 6, cpg_c] = rng.uniform(0.0, 1.0, size=int(cpg_c.sum()))
        x8[b, 7, cpg_g] = rng.uniform(0.0, 1.0, size=int(cpg_g.sum()))
        mask[b, 0] = is_a.astype(np.float64)
        mask[b, 1] = is_t.astype(np.float64)
        mask[b, 2] = cpg_c.astype(np.float64)
        mask[b, 3] = cpg_g.astype(np.float64)
    return torch.tensor(x8, dtype=dtype), torch.tensor(mask, dtype=dtype)


class FiberSeqAndADMC3Tests(unittest.TestCase):
    def test_pfmc3_and_admc3_numbers_only_roundtrip_and_rc_involution(self):
        rng = np.random.default_rng(7)
        W = 17
        mod_rows = np.round(rng.uniform(0.0, 1.0, size=(4, W)), 4)
        dinuc_rows = compute_empirical_dinuc_matrix(
            ["CCACCAGGGGGCGCGCG", "CCACTAGGGGGCGCTAG", "CCGCCAGAGGGCGCTGG"], width=W
        )

        rec_p3 = pfmc2_to_pfmc3_record(CTCF_PFMC2, mod_rows=mod_rows)
        rec_a3 = pfmc2_to_admc3_record(CTCF_PFMC2, mod_rows=mod_rows, dinuc_rows=dinuc_rows)

        with tempfile.TemporaryDirectory() as td:
            p3_path = write_pfmc3(rec_p3, Path(td) / "CTCF.pfmc3")
            a3_path = write_admc3(rec_a3, Path(td) / "CTCF.admc3")

            self.assertEqual(validate_c3_file(p3_path), [])
            self.assertEqual(validate_c3_file(a3_path), [])

            p3_lines = [l for l in p3_path.read_text().splitlines() if l]
            a3_lines = [l for l in a3_path.read_text().splitlines() if l]
            self.assertEqual(len(p3_lines), PFMC3_NUM_ROWS)
            self.assertEqual(len(a3_lines), ADMC3_NUM_ROWS)

            # Verify zero row-header text in rows 1..8 (and dinuc rows 9..24)
            for row_txt in p3_lines[:8] + a3_lines[:24]:
                for tok in row_txt.split("\t"):
                    if tok != "ND":
                        float(tok)  # raises ValueError if any text label leaked in

            p3_read = read_pfmc3(p3_path)
            a3_read = read_admc3(a3_path)
            self.assertEqual(p3_read, rec_p3)
            self.assertEqual(a3_read, rec_a3)

            # Exact RC involution & channel pairing (mA <-> TomA, mC <-> GomC, AA <-> TT, CG <-> CG)
            rc_p3 = rc_c3_record(p3_read)
            self.assertEqual(rc_c3_record(rc_p3), p3_read)
            self.assertEqual(rc_p3["mod_rows"][0], list(reversed(p3_read["mod_rows"][1])))  # mA <- rev(TomA)
            self.assertEqual(rc_p3["mod_rows"][2], list(reversed(p3_read["mod_rows"][3])))  # mC <- rev(GomC)

            rc_a3 = rc_c3_record(a3_read)
            self.assertEqual(rc_c3_record(rc_a3), a3_read)
            cg_idx = DINUC_ORDER_16.index("CG")
            self.assertEqual(RC_PERM_16[cg_idx], cg_idx)
            self.assertEqual(rc_a3["dinuc_rows"][cg_idx], list(reversed(a3_read["dinuc_rows"][cg_idx])))

        # Also test ND-only default (no observed modifications or dinucleotides)
        rec_nd = pfmc2_to_admc3_record(CTCF_PFMC2)
        with tempfile.TemporaryDirectory() as td:
            p = write_admc3(rec_nd, Path(td) / "CTCF_nd.admc3")
            self.assertEqual(validate_c3_file(p), [])
            self.assertTrue(all(t == "ND" for r in read_admc3(p)["mod_rows"] for t in r))
            self.assertTrue(all(t == "ND" for r in read_admc3(p)["dinuc_rows"] for t in r))

    def test_exact_8row_rc_equivariance_4base_and_5base_all_nuc_modes(self):
        W_pwm, fps = _load_tfs("FOXK1", "CTCF", "SPI1")
        x8, _ = _random_x8(2, 240, seed=19, dtype=torch.float64)
        x8_rc = rc_x8_tensor(x8)
        x_seq, _, x_5mc = split_x8_tensor(x8)
        x_seq_rc, _, x_5mc_rc = split_x8_tensor(x8_rc)

        for input_mode in ("4base", "5base"):
            for use_nuc, nuc_mode in ((False, "crystal_3d"), (True, "1d_two_zone"), (True, "crystal_3d")):
                model = FiberSeq3DModel(
                    W_pwm,
                    fps,
                    input_mode=input_mode,
                    use_nucleosome=use_nuc,
                    nucleosome_mode=nuc_mode,
                    decouple_active_eviction=True,
                    init_alpha_nuc=0.5,
                    seed=3,
                    dtype=torch.float64,
                )
                with torch.no_grad():
                    # Perturb all trainable kernels to non-trivial asymmetric values to catch any RC bug!
                    rng = np.random.default_rng(31)
                    if model.W_5mc_fwd is not None:
                        model.W_5mc_fwd.copy_(torch.tensor(rng.normal(0, 0.3, model.W_5mc_fwd.shape), dtype=torch.float64))
                    model.head.W_m6a_seq_fwd.copy_(torch.tensor(rng.normal(0, 0.2, model.head.W_m6a_seq_fwd.shape), dtype=torch.float64))
                    model.head.W_m5c_seq_fwd.copy_(torch.tensor(rng.normal(0, 0.2, model.head.W_m5c_seq_fwd.shape), dtype=torch.float64))
                    model.head.P_m6a_tf_fwd.copy_(torch.tensor(rng.normal(0, 0.2, model.head.P_m6a_tf_fwd.shape), dtype=torch.float64))
                    model.head.P_m5c_tf_fwd.copy_(torch.tensor(rng.normal(0, 0.2, model.head.P_m5c_tf_fwd.shape), dtype=torch.float64))
                    if model.head.P_m6a_nuc_fwd is not None:
                        model.head.P_m6a_nuc_fwd.copy_(torch.tensor(rng.normal(0, 0.2, model.head.P_m6a_nuc_fwd.shape), dtype=torch.float64))
                        model.head.P_m5c_nuc_fwd.copy_(torch.tensor(rng.normal(0, 0.2, model.head.P_m5c_nuc_fwd.shape), dtype=torch.float64))
                    if model.coocc.nucleosome is not None:
                        if model.coocc.nucleosome.w_5mc is not None:
                            model.coocc.nucleosome.w_5mc.fill_(0.45)
                        if model.coocc.nucleosome.raw_pioneer_evict is not None:
                            model.coocc.nucleosome.raw_pioneer_evict.copy_(torch.tensor([1.2, -0.5, 0.3], dtype=torch.float64))
                        model.calibrate_nucleosome(x_seq, x_5mc=x_5mc if input_mode == "5base" else None)

                    in_5mc = x_5mc if input_mode == "5base" else None
                    in_5mc_rc = x_5mc_rc if input_mode == "5base" else None
                    logits1, p1 = model(x_seq, x_5mc=in_5mc)
                    logits2, p2 = model(x_seq_rc, x_5mc=in_5mc_rc)

                    logits1_rc = rc_mod4_tensor(logits1)
                    K = model.K
                    p1_rc = torch.cat([p1[:, K:, :], p1[:, :K, :]], dim=1).flip(2)

                    self.assertLess(float((logits1_rc - logits2).abs().max()), 1e-11, f"{input_mode}/{use_nuc}/{nuc_mode}")
                    self.assertLess(float((p1_rc - p2).abs().max()), 1e-11, f"{input_mode}/{use_nuc}/{nuc_mode}")

    def test_base_masked_bce_and_5base_no_leakage(self):
        x8, mask = _random_x8(2, 120, seed=55, dtype=torch.float32)
        _, targets, _ = split_x8_tensor(x8)
        logits = torch.randn((2, 4, 120))

        l4, _ = fiberseq_masked_bce_loss(logits, targets, mask, input_mode="4base")
        # Perturb logits at unmasked positions -> exact 0 change in loss
        logits_pert = logits.clone()
        logits_pert[mask == 0] += 99.0
        l4_p, _ = fiberseq_masked_bce_loss(logits_pert, targets, mask, input_mode="4base")
        self.assertAlmostEqual(float(l4), float(l4_p), places=6)

        # In 5base mode, perturbing mC/GomC channels (2,3) has exact 0 effect on loss
        l5, info5 = fiberseq_masked_bce_loss(logits, targets, mask, input_mode="5base")
        logits_mc = logits.clone()
        logits_mc[:, 2:4, :] += 50.0
        l5_p, _ = fiberseq_masked_bce_loss(logits_mc, targets, mask, input_mode="5base")
        self.assertEqual(info5["loss_m5c"], 0.0)
        self.assertAlmostEqual(float(l5), float(l5_p), places=6)

    def test_decoupled_pioneer_eviction_and_5mc_methyl_minus_ctcf(self):
        W_pwm, fps = _load_tfs("FOXK1", "CTCF")
        model = FiberSeq3DModel(
            W_pwm,
            fps,
            input_mode="5base",
            use_nucleosome=True,
            nucleosome_mode="crystal_3d",
            decouple_active_eviction=True,
            init_alpha_nuc=2.0,
            seed=7,
        )
        L = 220
        a_base = torch.full((1, 4, L), -15.0)
        # Put a strong FOXK1 site at pos 85 and a probe CTCF site at pos 115 (inside same 147-bp nucleosome)
        a_base[0, 0, 85] = 4.0  # FOXK1
        a_base[0, 1, 115] = 1.5  # CTCF
        x_seq = torch.zeros((1, 4, L)); x_seq[0, 1, 0::2] = 1.0; x_seq[0, 2, 1::2] = 1.0

        with torch.no_grad():
            model.coocc.nucleosome.mu_nuc.fill_(2.5)
            model.coocc.nucleosome.raw_active_evict_scale.fill_(-20.0)  # passive-only eviction
            _, p_passive, inf_p = model.coocc(a_base, x_seq, return_nuc_info=True)

            model.coocc.nucleosome.raw_active_evict_scale.fill_(1.5)  # enable active pioneer eviction!
            model.coocc.nucleosome.raw_pioneer_evict.copy_(torch.tensor([3.0, -3.0]))
            _, p_active, inf_a = model.coocc(a_base, x_seq, return_nuc_info=True)

            self.assertLess(float(inf_a["p_nuc_dyad"][0, 0, 100]), float(inf_p["p_nuc_dyad"][0, 0, 100]) - 0.1)
            self.assertGreater(float(p_active[0, 1, 115]), float(p_passive[0, 1, 115]) + 0.02)

            # Methyl-minus CTCF: setting negative W_5mc_fwd on CTCF drops CTCF affinity/occupancy when methylated!
            a_ctcf = a_base.clone()
            a_ctcf[0, 1, 115] = 3.5
            model.W_5mc_fwd[1, :, 10] = -3.0
            x_5mc_unmeth = torch.zeros((1, 2, L))
            x_5mc_meth = torch.zeros((1, 2, L))
            x_5mc_meth[0, 0, 115] = 1.0
            x_5mc_meth[0, 1, 116] = 1.0
            _, p_un = model(x_seq, x_5mc=x_5mc_unmeth, a_seq_precomp=a_ctcf)
            _, p_me = model(x_seq, x_5mc=x_5mc_meth, a_seq_precomp=a_ctcf)
            self.assertGreater(float(p_un[0, 1, 115]), 0.15)
            self.assertLess(float(p_me[0, 1, 115]), float(p_un[0, 1, 115]) * 0.25)

    def test_finite_nonzero_gradients_4base_and_5base(self):
        W_pwm, fps = _load_tfs("FOXK1", "CTCF", "SPI1")
        x8, mask = _random_x8(3, 220, seed=71, dtype=torch.float32)
        x_seq, targets, x_5mc = split_x8_tensor(x8)

        for input_mode in ("4base", "5base"):
            model = FiberSeq3DModel(
                W_pwm,
                fps,
                input_mode=input_mode,
                use_nucleosome=True,
                nucleosome_mode="crystal_3d",
                decouple_active_eviction=True,
                init_alpha_nuc=0.2,
                seed=5,
            )
            in_5mc = x_5mc if input_mode == "5base" else None
            model.calibrate_nucleosome(x_seq, x_5mc=in_5mc)
            logits, _ = model(x_seq, x_5mc=in_5mc)
            loss, _ = fiberseq_masked_bce_loss(logits, targets, mask, input_mode=input_mode)
            loss.backward()

            check_params = [
                ("head.b_m6a", model.head.b_m6a),
                ("head.P_m6a_tf_fwd", model.head.P_m6a_tf_fwd),
                ("head.P_m6a_nuc_fwd", model.head.P_m6a_nuc_fwd),
                ("nuc.raw_alpha_nuc", model.coocc.nucleosome.raw_alpha_nuc),
                ("nuc.mu_nuc", model.coocc.nucleosome.mu_nuc),
                ("nuc.raw_w_arm_mask", model.coocc.nucleosome.raw_w_arm_mask),
                ("nuc.raw_w_gyre", model.coocc.nucleosome.raw_w_gyre),
                ("nuc.raw_active_evict_scale", model.coocc.nucleosome.raw_active_evict_scale),
                ("nuc.raw_pioneer_evict", model.coocc.nucleosome.raw_pioneer_evict),
            ]
            if input_mode == "5base":
                check_params.extend([
                    ("W_5mc_fwd", model.W_5mc_fwd),
                    ("nuc.w_5mc", model.coocc.nucleosome.w_5mc),
                ])
            else:
                check_params.extend([
                    ("head.b_m5c", model.head.b_m5c),
                    ("head.P_m5c_nuc_fwd", model.head.P_m5c_nuc_fwd),
                ])
            for name, param in check_params:
                self.assertIsNotNone(param.grad, f"No grad for {name} in {input_mode}")
                self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite grad for {name}")
                self.assertGreater(float(param.grad.abs().max()), 1e-10, f"Zero grad for {name} in {input_mode}")

    def test_enforce_nuc_blocking_and_admc3_dinuc_rc_equivariance(self):
        W_pwm, fps = _load_tfs("FOXK1", "CTCF", "SPI1")
        x8, mask = _random_x8(2, 220, seed=91, dtype=torch.float64)
        x8_rc = rc_x8_tensor(x8)
        x_seq, targets, x_5mc = split_x8_tensor(x8)
        x_seq_rc, _, x_5mc_rc = split_x8_tensor(x8_rc)

        model = FiberSeq3DModel(
            W_pwm,
            fps,
            input_mode="5base",
            use_dinuc=True,
            use_nucleosome=True,
            nucleosome_mode="crystal_3d",
            decouple_active_eviction=True,
            enforce_nuc_blocking=True,
            init_alpha_nuc=0.5,
            seed=11,
            dtype=torch.float64,
        )
        rng = np.random.default_rng(92)
        with torch.no_grad():
            model.W_dinuc_fwd.copy_(torch.tensor(rng.normal(0.0, 0.2, model.W_dinuc_fwd.shape), dtype=torch.float64))
            model.W_5mc_fwd.copy_(torch.tensor(rng.normal(0.0, 0.2, model.W_5mc_fwd.shape), dtype=torch.float64))
            # Even with strongly negative raw parameters, enforce_nuc_blocking=True forces softplus >= 0!
            model.head.P_m6a_nuc_fwd.fill_(-5.0)
            model.head.raw_cov_m6a.fill_(-5.0)

            logits1, p1 = model(x_seq, x_5mc=x_5mc)
            logits2, p2 = model(x_seq_rc, x_5mc=x_5mc_rc)
            self.assertLess(float((rc_mod4_tensor(logits1) - logits2).abs().max()), 1e-11)
            K = model.K
            p1_rc = torch.cat([p1[:, K:, :], p1[:, :K, :]], dim=1).flip(2)
            self.assertLess(float((p1_rc - p2).abs().max()), 1e-11)

            # Higher nucleosome occupancy MUST strictly lower m6A logits (no sign-flip possible!)
            model.head.P_m6a_nuc_fwd.fill_(-1.0)
            model.head.raw_cov_m6a.fill_(-1.0)
            O_zero = torch.zeros((1, 10, 100), dtype=torch.float64)
            O_nuc_hi = torch.full((1, 10, 100), 0.5, dtype=torch.float64)
            cov_lo = torch.zeros((1, 100), dtype=torch.float64)
            cov_hi = torch.full((1, 100), 0.8, dtype=torch.float64)
            l_open = model.head(x_seq[:1, :, :100], O_zero, O_nuc=O_zero, cov_nuc=cov_lo)[:, 0:2, :]
            l_closed = model.head(x_seq[:1, :, :100], O_zero, O_nuc=O_nuc_hi, cov_nuc=cov_hi)[:, 0:2, :]
            self.assertTrue(bool((l_closed < l_open).all()))

        # Nonzero gradient on W_dinuc_fwd
        logits, _ = model(x_seq, x_5mc=x_5mc)
        loss, _ = fiberseq_masked_bce_loss(logits, targets, mask, input_mode="5base")
        loss.backward()
        self.assertIsNotNone(model.W_dinuc_fwd.grad)
        self.assertGreater(float(model.W_dinuc_fwd.grad.abs().max()), 1e-10)

    def test_allelic_pair_fused_parity_rc_augmentation_and_contrast_loss(self):
        W_pwm, fps = _load_tfs("FOXK1", "CTCF", "SPI1")
        x8_1, mask_1 = _random_x8(4, 256, seed=101, dtype=torch.float64)
        x8_2, mask_2 = _random_x8(4, 256, seed=102, dtype=torch.float64)
        xs1, y1, x51 = split_x8_tensor(x8_1)
        xs2, y2, x52 = split_x8_tensor(x8_2)

        model = FiberSeq3DModel(
            W_pwm,
            fps,
            input_mode="5base",
            use_dinuc=True,
            use_nucleosome=True,
            nucleosome_mode="crystal_3d",
            decouple_active_eviction=True,
            enforce_nuc_blocking=True,
            init_alpha_nuc=0.4,
            n_steps=1,
            seed=13,
            dtype=torch.float64,
        )
        rng = np.random.default_rng(103)
        with torch.no_grad():
            model.W_dinuc_fwd.copy_(torch.tensor(rng.normal(0.0, 0.15, model.W_dinuc_fwd.shape), dtype=torch.float64))
            model.W_5mc_fwd.copy_(torch.tensor(rng.normal(0.0, 0.15, model.W_5mc_fwd.shape), dtype=torch.float64))

            # 1. Exact parity between fused forward_allelic_pair and separate forward calls
            a1 = model.scan_affinities(xs1)
            a2 = model.scan_affinities(xs2)
            # Note: scan_affinities above includes W_dinuc & W_5mc only when passed; for pure PWM precomp:
            model_pwm_only_a1 = torch.nn.functional.conv1d(xs1, model.W_pwm, padding=model.pwm_pad) - model.pwm_shift
            model_pwm_only_a2 = torch.nn.functional.conv1d(xs2, model.W_pwm, padding=model.pwm_pad) - model.pwm_shift
            nf1 = model.coocc.nucleosome.precompute_sequence_features(xs1)
            nf2 = model.coocc.nucleosome.precompute_sequence_features(xs2)
            f51 = model.coocc.nucleosome.precompute_5mc_feature(x51)
            f52 = model.coocc.nucleosome.precompute_5mc_feature(x52)

            l1_sep, _ = model(xs1, x_5mc=x51, a_seq_precomp=model_pwm_only_a1, nuc_seq_feats=nf1, f_5mc=f51)
            l2_sep, _ = model(xs2, x_5mc=x52, a_seq_precomp=model_pwm_only_a2, nuc_seq_feats=nf2, f_5mc=f52)
            l1_fus, l2_fus = model.forward_allelic_pair(
                xs1, xs2, x_5mc_1=x51, x_5mc_2=x52,
                a_seq_1=model_pwm_only_a1, a_seq_2=model_pwm_only_a2,
                nuc_feats_1=nf1, nuc_feats_2=nf2, f_5mc_1=f51, f_5mc_2=f52,
            )
            self.assertLess(float((l1_sep - l1_fus).abs().max()), 1e-11)
            self.assertLess(float((l2_sep - l2_fus).abs().max()), 1e-11)

            # 2. Exact zero-recompute RC augmentation & RC invariance of delta_acc over symmetric [78:178]
            flip_all = torch.arange(4, dtype=torch.long)
            nf1_cat = torch.cat(nf1, dim=1)
            nf2_cat = torch.cat(nf2, dim=1)
            xs1_rc, y1_rc, m1_rc, x51_rc, a1_rc, nf1_rc, f51_rc = _rc_pair_batch(
                xs1, y1, mask_1, x51, model_pwm_only_a1, nf1_cat, f51, model.K, flip_all
            )
            xs2_rc, y2_rc, m2_rc, x52_rc, a2_rc, nf2_rc, f52_rc = _rc_pair_batch(
                xs2, y2, mask_2, x52, model_pwm_only_a2, nf2_cat, f52, model.K, flip_all
            )
            l1_rc, l2_rc = model.forward_allelic_pair(
                xs1_rc, xs2_rc, x_5mc_1=x51_rc, x_5mc_2=x52_rc,
                a_seq_1=a1_rc, a_seq_2=a2_rc,
                nuc_feats_1=tuple(nf1_rc[:, j : j + 1, :] for j in range(4)),
                nuc_feats_2=tuple(nf2_rc[:, j : j + 1, :] for j in range(4)),
                f_5mc_1=f51_rc, f_5mc_2=f52_rc,
            )
            d_fwd = pred_m6a_window_acc(l2_fus, mask_2, win_start=78, win_end=178) - pred_m6a_window_acc(
                l1_fus, mask_1, win_start=78, win_end=178
            )
            d_rev = pred_m6a_window_acc(l2_rc, m2_rc, win_start=78, win_end=178) - pred_m6a_window_acc(
                l1_rc, m1_rc, win_start=78, win_end=178
            )
            self.assertLess(float((d_fwd - d_rev).abs().max()), 1e-11)

        # 3. Finite nonzero gradients through fiberseq_allelic_contrast_loss (with allelic-only terms!)
        l1, l2 = model.forward_allelic_pair(xs1, xs2, x_5mc_1=x51, x_5mc_2=x52)
        loss, stats = fiberseq_allelic_contrast_loss(
            l1, l2, y1, y2, mask_1, mask_2,
            input_mode="5base",
            lambda_locus=0.0,  # isolate pure allelic-contrast gradient flow!
            lambda_allelic=10.0,
            lambda_base_diff=2.0,
            lambda_corr=0.25,
            win_start=78,
            win_end=178,
            snp_weights=torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64),
        )
        self.assertTrue(np.isfinite(stats["loss_total"]))
        loss.backward()
        for name, param in [
            ("W_dinuc_fwd", model.W_dinuc_fwd),
            ("W_5mc_fwd", model.W_5mc_fwd),
            ("coocc.aff_bias", model.coocc.aff_bias),
            ("coocc.aff_scale", model.coocc.aff_scale),
            ("nuc.raw_alpha_nuc", model.coocc.nucleosome.raw_alpha_nuc),
            ("nuc.raw_pioneer_evict", model.coocc.nucleosome.raw_pioneer_evict),
            ("head.P_m6a_tf_fwd", model.head.P_m6a_tf_fwd),
        ]:
            self.assertIsNotNone(param.grad, f"No allelic grad for {name}")
            self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite allelic grad for {name}")
            self.assertGreater(float(param.grad.abs().max()), 1e-12, f"Zero allelic grad for {name}")

    def test_signed_tf_readout_and_pwm_delta_exact_rc_and_grads(self):
        W_pwm, fps = _load_tfs("FOXK1", "CTCF", "SPI1")
        x8, mask = _random_x8(2, 220, seed=131, dtype=torch.float64)
        x8_rc = rc_x8_tensor(x8)
        xs, targets, x5 = split_x8_tensor(x8)
        xs_rc, _, x5_rc = split_x8_tensor(x8_rc)

        model = FiberSeq3DModel(
            W_pwm,
            fps,
            input_mode="5base",
            use_dinuc=True,
            use_signed_tf_open=True,
            train_pwm_delta=True,
            use_nucleosome=True,
            nucleosome_mode="crystal_3d",
            enforce_nuc_blocking=True,
            n_steps=1,
            seed=19,
            dtype=torch.float64,
        )
        rng = np.random.default_rng(132)
        with torch.no_grad():
            model.head.w_tf_open_m6a.copy_(torch.tensor([1.5, -1.2, 0.8], dtype=torch.float64))
            model.head.w_tf_open_m5c.copy_(torch.tensor([-0.6, 0.4, -0.3], dtype=torch.float64))
            model.W_pwm_delta_fwd.copy_(torch.tensor(rng.normal(0.0, 0.15, model.W_pwm_delta_fwd.shape), dtype=torch.float64))
            model.W_dinuc_fwd.copy_(torch.tensor(rng.normal(0.0, 0.1, model.W_dinuc_fwd.shape), dtype=torch.float64))

            l1, p1 = model(xs, x_5mc=x5)
            l2, p2 = model(xs_rc, x_5mc=x5_rc)
            self.assertLess(float((rc_mod4_tensor(l1) - l2).abs().max()), 1e-11)
            K = model.K
            p1_rc = torch.cat([p1[:, K:, :], p1[:, :K, :]], dim=1).flip(2)
            self.assertLess(float((p1_rc - p2).abs().max()), 1e-11)

            # Activator (TF 0, w=+1.5) strictly increases m6A logits vs Repressor (TF 1, w=-1.2)
            O_zero = torch.zeros((1, 10, 100), dtype=torch.float64)
            p_act = torch.zeros((1, 6, 100), dtype=torch.float64); p_act[0, 0, 50] = 0.8
            p_rep = torch.zeros((1, 6, 100), dtype=torch.float64); p_rep[0, 1, 50] = 0.8
            l_act = model.head(xs[:1, :, :100], O_zero, p_tf=p_act)[:, 0:2, 50].mean()
            l_rep = model.head(xs[:1, :, :100], O_zero, p_tf=p_rep)[:, 0:2, 50].mean()
            self.assertGreater(float(l_act), float(l_rep) + 0.05)

        l, _ = model(xs, x_5mc=x5)
        loss, _ = fiberseq_masked_bce_loss(l, targets, mask, input_mode="5base")
        loss.backward()
        for name, param in [
            ("head.w_tf_open_m6a", model.head.w_tf_open_m6a),
            ("head.raw_signed_patch_m6a", model.head.raw_signed_patch_m6a),
            ("W_pwm_delta_fwd", model.W_pwm_delta_fwd),
        ]:
            self.assertIsNotNone(param.grad, f"No grad for {name}")
            self.assertGreater(float(param.grad.abs().max()), 1e-12, f"Zero grad for {name}")

    def test_fast_mm_c_kernel_fwd_rev_and_vcf_shard_streaming(self):
        from fiberseq_allelic_extract import load_candidate_sites, load_fast_mm_lib
        from fiberseq_shard_loader import build_shard_dataloader

        lib = load_fast_mm_lib(compile_if_missing=True)
        self.assertIsNotNone(lib, "_fast_mm.so failed to compile/load")

        # Synthetic forward read (ref_start=10, tile [0, 30)): seq="AACGTACGTA"
        clen = 30
        base_cnt = np.zeros((4, clen), dtype=np.uint32)
        cov = np.zeros(clen, dtype=np.uint32)
        ma = np.zeros(clen, dtype=np.uint32)
        toma = np.zeros(clen, dtype=np.uint32)
        mc_s = np.zeros(clen, dtype=np.float32)
        mc_o = np.zeros(clen, dtype=np.uint32)
        gm_s = np.zeros(clen, dtype=np.float32)
        gm_o = np.zeros(clen, dtype=np.uint32)
        q_to_r = np.empty(64, dtype=np.int32)
        cig_ops = np.array([0], dtype=np.int32)
        cig_lens = np.array([10], dtype=np.int32)

        # Forward read: A at qp=0,1,5,9; C at qp=2,6; T at qp=4,8.
        # A+a,0,1 -> qp=0 (ml=250 >= 200 -> mA at rp=10) and qp=5 (ml=100 < 200 -> ignored)
        # T-a,1 -> skip 1st T (qp=4), land on qp=8 (ml=240 -> TomA at rp=18)
        # C+mh,0,0 -> qp=2 (m=255 -> mC=1.0 at rp=12, h=0 skipped), qp=6 (m=128 -> mC at rp=16)
        ml_fwd = np.array([250, 100, 240, 255, 0, 128, 0], dtype=np.uint8)
        rc = lib.accumulate_read_c(
            b"AACGTACGTA", 10, 0, 10, 0, clen,
            cig_ops.ctypes.data, cig_lens.ctypes.data, 1,
            b"A+a,0,1;T-a,1;C+mh?,0,0;", ml_fwd.ctypes.data, len(ml_fwd), 200,
            q_to_r.ctypes.data, base_cnt.ctypes.data, cov.ctypes.data,
            ma.ctypes.data, toma.ctypes.data, mc_s.ctypes.data, mc_o.ctypes.data,
            gm_s.ctypes.data, gm_o.ctypes.data,
        )
        self.assertEqual(rc, 7)
        self.assertEqual(int(ma[10]), 1); self.assertEqual(int(ma[15]), 0)
        self.assertEqual(int(toma[18]), 1); self.assertEqual(int(toma[14]), 0)
        self.assertEqual(int(mc_o[12]), 1); self.assertAlmostEqual(float(mc_s[12]), 1.0, places=5)
        self.assertEqual(int(mc_o[16]), 1); self.assertAlmostEqual(float(mc_s[16]), 128.0 / 255.0, places=5)

        # Reverse read on same ref positions: MM walks backward with complemented base!
        # A+a,0 -> target 'T' walking from qp=9 down -> lands on qp=8 (rp=18, TomA!)
        # C+m,0 -> target 'G' walking from qp=9 down -> lands on qp=7 (rp=17, GomC!)
        ml_rev = np.array([255, 200], dtype=np.uint8)
        rc2 = lib.accumulate_read_c(
            b"AACGTACGTA", 10, 1, 10, 0, clen,
            cig_ops.ctypes.data, cig_lens.ctypes.data, 1,
            b"A+a,0;C+m,0;", ml_rev.ctypes.data, len(ml_rev), 200,
            q_to_r.ctypes.data, base_cnt.ctypes.data, cov.ctypes.data,
            ma.ctypes.data, toma.ctypes.data, mc_s.ctypes.data, mc_o.ctypes.data,
            gm_s.ctypes.data, gm_o.ctypes.data,
        )
        self.assertEqual(rc2, 2)
        self.assertEqual(int(toma[18]), 2)
        self.assertEqual(int(gm_o[17]), 1); self.assertAlmostEqual(float(gm_s[17]), 200.0 / 255.0, places=5)

        # VCF candidate loader + streaming shard DataLoader producer-consumer check
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            vcf_p = td_p / "phased.vcf"
            vcf_p.write_text(
                "##fileformat=VCFv4.2\n"
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n"
                "chr20\t1001\t.\tA\tG\t.\tPASS\t.\tGT\t0|1\n"
                "chr20\t2001\t.\tC\tT\t.\tPASS\t.\tGT\t1|1\n"
                "chr20\t3001\t.\tAT\tA\t.\tPASS\t.\tGT\t0|1\n"
                "chr20\t4001\t.\tG\tA\t.\tPASS\t.\tGT\t1|0\n"
            )
            sites = load_candidate_sites(vcf_p, "chr20")
            self.assertEqual(sites.tolist(), [1000, 4000])

            shard_dir = td_p / "shards"
            shard_dir.mkdir()
            for si in range(3):
                x1, _ = _random_x8(10, 64, seed=200 + si, dtype=torch.float32)
                x2, _ = _random_x8(10, 64, seed=300 + si, dtype=torch.float32)
                np.savez(
                    shard_dir / f"chr20_{si}.npz",
                    coords=np.arange(10, dtype=np.int64) + si * 1000,
                    x8_hp1=x1.numpy().astype(np.float16),
                    x8_hp2=x2.numpy().astype(np.float16),
                    cov_hp1=np.full(10, 12.0, dtype=np.float32),
                    cov_hp2=np.full(10, 12.0, dtype=np.float32),
                    acc100_hp1=np.full(10, 0.2, dtype=np.float32),
                    acc100_hp2=np.full(10, 0.25, dtype=np.float32),
                    delta_acc100=np.full(10, 0.05, dtype=np.float32),
                    delta_5mc100=np.zeros(10, dtype=np.float32),
                )
            ds, loader = build_shard_dataloader(
                shard_dir, batch_size=8, num_workers=2, prefetch_factor=2, rc_augment=True, shuffle=True
            )
            ds.set_epoch(1)
            batches = list(loader)
            total_n = sum(len(b[0]) for b in batches)
            self.assertGreaterEqual(total_n, 24)
            self.assertEqual(batches[0][0].shape[1:], (8, 64))

    def test_fseq_mmap_format_uint8_rc_and_htslib_compile(self):
        import struct
        from fiberseq_mmap import (
            FSEQ_HEADER_BYTES,
            FSEQ_MAGIC,
            FseqMmapFile,
            build_fseq_mmap_dataloader,
            fseq_record_dtype,
            load_hts_extractor_lib,
            rc_fseq_u8,
            unpack_fseq_u8_to_x8,
        )

        # Verify pure-C htslib+pthreads shared library compiles and loads cleanly
        lib = load_hts_extractor_lib(compile_if_missing=True)
        self.assertIsNotNone(lib)

        # Exact equivalence of 2-op uint8 RC vs full 8-row RC across all 4 bases & 4 mod channels
        rng = np.random.default_rng(77)
        B, L = 8, 64
        s_u8 = torch.from_numpy(rng.integers(0, 4, size=(B, L), dtype=np.uint8))
        m_u8 = torch.from_numpy(rng.integers(0, 256, size=(B, L), dtype=np.uint8))
        x8 = unpack_fseq_u8_to_x8(s_u8, m_u8, dtype=torch.float64)
        s_rc, m_rc = rc_fseq_u8(s_u8, m_u8)
        x8_from_rc = unpack_fseq_u8_to_x8(s_rc, m_rc, dtype=torch.float64)
        self.assertLess(float((x8_from_rc - rc_x8_tensor(x8)).abs().max()), 1e-12)

        # Write a valid flat .fseq file and verify zero-copy mmap + multi-worker DataLoader
        dt = fseq_record_dtype(L)
        rec = np.zeros(20, dtype=dt)
        rec["coord"] = np.arange(20, dtype=np.int64) * 500 + 1000
        rec["acc100_hp1"] = 0.20
        rec["acc100_hp2"] = 0.35
        rec["cov_hp1"] = 50.0
        rec["cov_hp2"] = 50.0
        rec["seq1"] = rng.integers(0, 4, size=(20, L), dtype=np.uint8)
        rec["mod1"] = rng.integers(0, 256, size=(20, L), dtype=np.uint8)
        rec["seq2"] = rng.integers(0, 4, size=(20, L), dtype=np.uint8)
        rec["mod2"] = rng.integers(0, 256, size=(20, L), dtype=np.uint8)

        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "test.fseq"
            hdr = bytearray(FSEQ_HEADER_BYTES)
            hdr[:8] = FSEQ_MAGIC
            struct.pack_into("<IIIIQ", hdr, 8, 1, L, 32, dt.itemsize, len(rec))
            with open(fp, "wb") as fh:
                fh.write(hdr)
                rec.tofile(fh)

            mm = FseqMmapFile(fp)
            self.assertEqual(len(mm), 20)
            self.assertAlmostEqual(float(mm.delta_acc100[0]), 0.15, places=5)
            ds, loader = build_fseq_mmap_dataloader(fp, batch_size=8, num_workers=2, rc_augment=True)
            ds.set_epoch(1)
            batches = list(loader)
            self.assertGreaterEqual(sum(len(b[4]) for b in batches), 16)
            self.assertEqual(batches[0][0].dtype, torch.uint8)
            self.assertEqual(unpack_fseq_u8_to_x8(batches[0][0], batches[0][1]).shape[1:], (8, L))

    def test_fmol_mmap_uint8_rc_dyad_override_and_dataloader(self):
        import struct
        from fiberseq_mmap import (
            FMOL_MAGIC,
            FSEQ_HEADER_BYTES,
            FmolMmapFile,
            build_fmol_mmap_dataloader,
            fmol_record_dtype,
            rc_fmol_u8,
            unpack_fseq_u8_to_x8,
        )
        from train_fiberseq_single_mol import dyad_override_from_flags

        rng = np.random.default_rng(123)
        B, L = 6, 128
        s_u8 = torch.from_numpy(rng.integers(0, 4, size=(B, L), dtype=np.uint8))
        m_u8 = torch.from_numpy(rng.integers(0, 2, size=(B, L), dtype=np.uint8) * 255)
        f_u8 = torch.from_numpy(rng.integers(0, 8, size=(B, L), dtype=np.uint8))

        sr, mr, fr = rc_fmol_u8(s_u8, m_u8, f_u8)
        x8_rc = rc_x8_tensor(unpack_fseq_u8_to_x8(s_u8, m_u8, dtype=torch.float64))
        self.assertLess(float((unpack_fseq_u8_to_x8(sr, mr, dtype=torch.float64) - x8_rc).abs().max()), 1e-12)
        self.assertTrue(torch.equal(fr, f_u8.flip(-1)))

        ov = dyad_override_from_flags(f_u8)
        self.assertEqual(ov.shape, (B, 1, L))
        is_dyad = ((f_u8 & 2) != 0)
        self.assertTrue(torch.all(ov[:, 0, :][is_dyad] > 7.5))
        self.assertTrue(torch.all(ov[:, 0, :][~is_dyad] < -7.5))

        dt = fmol_record_dtype(L)
        with tempfile.TemporaryDirectory() as td:
            fdir = Path(td)
            for k in range(2):
                rec = np.zeros(12, dtype=dt)
                rec["coord"] = np.arange(12, dtype=np.int64) * 2000 + k * 100_000
                rec["m6a_rate"] = 0.15
                rec["n_m6a"] = 10
                rec["n_dyads"] = 1
                rec["mapq"] = 60
                rec["hp"] = 1
                rec["seq"] = rng.integers(0, 4, size=(12, L), dtype=np.uint8)
                rec["mod"] = rng.integers(0, 2, size=(12, L), dtype=np.uint8) * 255
                rec["nuc_flags"] = rng.integers(0, 8, size=(12, L), dtype=np.uint8)
                fp = fdir / f"chr{k + 1}.fmol"
                hdr = bytearray(FSEQ_HEADER_BYTES)
                hdr[:8] = FMOL_MAGIC
                struct.pack_into("<IIIIQ", hdr, 8, 1, L, dt.itemsize, 0, len(rec))
                with open(fp, "wb") as fh:
                    fh.write(hdr)
                    rec.tofile(fh)

            mm = FmolMmapFile(fdir / "chr1.fmol")
            self.assertEqual(len(mm), 12)
            ds, loader = build_fmol_mmap_dataloader(fdir, batch_size=8, num_workers=2, rc_augment=True)
            ds.set_epoch(1)
            batches = list(loader)
            self.assertGreaterEqual(sum(len(b[0]) for b in batches), 20)
            self.assertEqual(batches[0][2].dtype, torch.uint8)

    def test_wgs_1000x_runner_plan_multichrom_fseq_and_slurm(self):
        import struct
        from fiberseq_mmap import FSEQ_HEADER_BYTES, FSEQ_MAGIC, fseq_record_dtype
        from run_wgs_1000x_fiberseq import build_region_plan, generate_slurm_scripts
        from train_fiberseq_allelic import _slice_fseq_mmaps, compute_uniform_pwm_stats, load_split_from_fseq

        # 1. Full 22-autosome hg38 & non-chr Ensembl naming
        hg38 = {f"chr{i}": (100_000_000, 1000) for i in range(1, 23)}
        tasks = build_region_plan(hg38)
        self.assertEqual(len(tasks), 22)
        self.assertEqual(sum(t.split == "tr" for t in tasks), 18)
        self.assertEqual(sum(t.split == "va" for t in tasks), 2)
        self.assertEqual(sum(t.split == "te" for t in tasks), 2)

        ens = {str(i): (100_000_000, 1000) for i in range(1, 23)}
        tasks_ens = build_region_plan(ens)
        self.assertEqual(len(tasks_ens), 22)
        self.assertEqual([t.chrom for t in tasks_ens if t.split == "te"], ["21", "22"])

        # 2. Single-chromosome coordinate-split fallback (strictly non-overlapping)
        single = {"chr20": (64_000_000, 1000)}
        t_one = build_region_plan(single)
        self.assertEqual([t.split for t in t_one], ["tr", "va", "te"])
        self.assertLess(t_one[0].end, t_one[1].start)
        self.assertLess(t_one[1].end, t_one[2].start)

        # 3. Multi-chromosome .fseq directory loader & SLURM script generation
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td)
            sl = generate_slurm_scripts(
                wd, tasks, [wd / "a.bam", wd / "b.bam"],
                python_exe="/usr/bin/python3", mode="both", vcf=None,
                extract_cpus=64, bgzf_threads=1, gpus=4, train_cpus=20, io_workers=4,
                epochs=12, epoch_pairs=65536, batch_size=64, lr=0.006,
                arms=["ac_signed_5base_3d_pfmc3"],
                partition_cpu="cpu", partition_gpu="gpu", slurm_account=None,
            )
            self.assertEqual(sl["n_array_tasks"], 22)
            ext_txt = Path(sl["extract_sbatch"]).read_text()
            trn_txt = Path(sl["train_sbatch"]).read_text()
            self.assertIn("#SBATCH --array=0-21", ext_txt)
            self.assertIn("--nproc_per_node=4", trn_txt)
            self.assertTrue(os.access(sl["submit_sh"], os.X_OK))

            # Multi-file load_split_from_fseq
            L = 64
            dt = fseq_record_dtype(L)
            sp_dir = wd / "va"
            sp_dir.mkdir()
            for ci, cname in enumerate(("chr19", "chr20")):
                rec = np.zeros(7 + ci * 3, dtype=dt)
                rec["acc100_hp1"] = 0.2
                rec["acc100_hp2"] = 0.3 + 0.05 * ci
                rec["cov_hp1"] = 40.0
                rec["cov_hp2"] = 40.0
                rec["seq1"] = ci % 4
                rec["seq2"] = (ci + 1) % 4
                hdr = bytearray(FSEQ_HEADER_BYTES)
                hdr[:8] = FSEQ_MAGIC
                struct.pack_into("<IIIIQ", hdr, 8, 1, L, 32, dt.itemsize, len(rec))
                with open(sp_dir / f"{cname}.fseq", "wb") as fh:
                    fh.write(hdr)
                    rec.tofile(fh)
            sp = load_split_from_fseq(sp_dir)
            self.assertEqual(len(sp["delta_acc"]), 17)
            s1, m1, s2, m2 = _slice_fseq_mmaps(sp["fseq_mmaps"], sp["fseq_cum"], 5, 11)
            self.assertEqual(s1.shape, (6, L))
            self.assertTrue(np.all(s1[:2] == 0) and np.all(s1[2:] == 1))

        # 4. Analytical uniform PWM stats finite and positive
        W_pwm, _ = _load_tfs("FOXK1", "CTCF")
        pm, ps = compute_uniform_pwm_stats(W_pwm)
        self.assertEqual(pm.shape, (2,))
        self.assertTrue(torch.all(ps > 0.1))

        # 5. Discrete single-molecule dyad_norm=1.0 produces unit-amplitude cov_nuc at positioned dyads
        #    and single-pass fused C99 extractor symbol is exported cleanly.
        from fiberseq_mmap import load_hts_extractor_lib
        lib = load_hts_extractor_lib(compile_if_missing=True)
        self.assertTrue(hasattr(lib, "extract_region_fused_c"))

        W_pwm2, fps2 = _load_tfs("FOXK1", "CTCF")
        m_sm = FiberSeq3DModel(
            W_pwm2, fps2, input_mode="5base", use_dinuc=False,
            use_signed_tf_open=True, use_nucleosome=True, nucleosome_mode="crystal_3d",
            n_steps=1, dtype=torch.float64,
        )
        x8_sm, _ = _random_x8(1, 256, seed=91, dtype=torch.float64)
        xs_sm, _, x5_sm = split_x8_tensor(x8_sm)
        ov = torch.full((1, 1, 256), -12.0, dtype=torch.float64)
        ov[0, 0, 128] = 12.0
        with torch.no_grad():
            _, _, info_unit = m_sm(xs_sm, x_5mc=x5_sm, log_w_nuc_override=ov, dyad_norm=1.0, return_details=True)
            _, _, info_cont = m_sm(xs_sm, x_5mc=x5_sm, log_w_nuc_override=ov, dyad_norm=None, return_details=True)
        self.assertGreater(float(info_unit["cov_nuc"][0, 128]), 0.90)
        self.assertLess(float(info_cont["cov_nuc"][0, 128]), 0.02)
        self.assertAlmostEqual(
            float(info_unit["cov_nuc"][0, 128] / info_cont["cov_nuc"][0, 128]), 147.0, delta=0.5
        )

    def test_linker_edge_exact_rc_init_identity_and_admc3_atlas_export(self):
        from admc3 import c3_record_to_arrays
        from export_admc3_atlas import export_full_admc3_atlas

        W_pwm, fps = _load_tfs("FOXK1", "CTCF", "SPI1")
        x8, mask = _random_x8(2, 240, seed=53, dtype=torch.float64)
        x8_rc = rc_x8_tensor(x8)
        xs, y4, x5 = split_x8_tensor(x8)
        xs_rc, _, x5_rc = split_x8_tensor(x8_rc)

        m_base = FiberSeq3DModel(
            W_pwm, fps, input_mode="5base", use_dinuc=True, use_signed_tf_open=True,
            use_nucleosome=True, nucleosome_mode="crystal_3d", learn_linker_edge=False,
            init_alpha_nuc=0.5, seed=7, dtype=torch.float64,
        )
        m_edge = FiberSeq3DModel(
            W_pwm, fps, input_mode="5base", use_dinuc=True, use_signed_tf_open=True,
            use_nucleosome=True, nucleosome_mode="crystal_3d", learn_linker_edge=True,
            init_alpha_nuc=0.5, seed=7, dtype=torch.float64,
        )
        # 1. At init (raw_edge_gain == 0), learn_linker_edge=True matches baseline identically!
        with torch.no_grad():
            l_base, _ = m_base(xs, x_5mc=x5)
            l_edge0, _ = m_edge(xs, x_5mc=x5)
        self.assertLess(float((l_base - l_edge0).abs().max()), 1e-12)

        # 2. Non-trivial edge gain & position preserve exact 8-row RC equivariance and finite gradients!
        with torch.no_grad():
            m_edge.coocc.nucleosome.raw_edge_gain.fill_(0.85)
            m_edge.coocc.nucleosome.raw_edge_pos.fill_(-0.4)
            l_fwd, _ = m_edge(xs, x_5mc=x5)
            l_rc, _ = m_edge(xs_rc, x_5mc=x5_rc)
        self.assertLess(float((rc_mod4_tensor(l_fwd) - l_rc).abs().max()), 1e-12)

        lg, _ = m_edge(xs, x_5mc=x5)
        loss, _ = fiberseq_masked_bce_loss(lg, y4, mask, input_mode="5base")
        loss.backward()
        self.assertIsNotNone(m_edge.coocc.nucleosome.raw_edge_gain.grad)
        self.assertIsNotNone(m_edge.coocc.nucleosome.raw_edge_pos.grad)
        self.assertTrue(torch.isfinite(m_edge.coocc.nucleosome.raw_edge_gain.grad))
        self.assertGreater(float(m_edge.coocc.nucleosome.raw_edge_gain.grad.abs()), 1e-8)

        # 3. Full-atlas exporter & c3_record_to_arrays round-trip on synthetic locus .npz
        x8_syn, _ = _random_x8(16, 256, seed=77, dtype=torch.float32)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            npz_p = tdp / "syn_locus.npz"
            np.savez(npz_p, tr_x8=x8_syn.numpy())
            out_atlas = tdp / "c3_atlas"
            man = export_full_admc3_atlas(
                atlas_path=ATLAS_COMPACT,
                out_dir=out_atlas,
                locus_npz=npz_p,
                z_thresh=2.0,
                min_obs=1,
                max_hits_per_tf=50,
                device=torch.device("cpu"),
            )
            self.assertEqual(man["n_tfs"], 121)
            self.assertGreater(man["n_tfs_with_dinuc_rows"], 100)
            sample_a3 = out_atlas / "admc3" / "CTCF_5K5H.admc3"
            self.assertTrue(sample_a3.exists())
            arrs = c3_record_to_arrays(sample_a3)
            self.assertEqual(arrs["format"], "admc3")
            self.assertEqual(arrs["rows8"].shape[0], 8)
            self.assertEqual(arrs["dinuc_rows"].shape[0], 16)

    def test_masked_fiber_diffusion_exact_rc_zero_leakage_t1_parity_and_sampler(self):
        from fiberseq_masked_diffusion import (
            MaskedFiberDiffusion3D,
            compute_m6a_autocorrelation,
            masked_diffusion_bce_loss,
            sample_masked_fiber_obs,
        )

        W_pwm, fps = _load_tfs("FOXK1", "CTCF", "SPI1")
        x8, mask4 = _random_x8(2, 256, seed=103, dtype=torch.float64)
        # Binarize m6A labels as on single-molecule fibers
        x8[:, 4:6, :] = (x8[:, 4:6, :] > 0.2).to(dtype=torch.float64) * mask4[:, 0:2, :]
        x8_rc = rc_x8_tensor(x8)
        mask4_rc = rc_mod4_tensor(mask4)
        xs, y4, x5 = split_x8_tensor(x8)
        xs_rc, y4_rc, x5_rc = split_x8_tensor(x8_rc)

        base_m = FiberSeq3DModel(
            W_pwm, fps, input_mode="5base", use_dinuc=True, use_signed_tf_open=True,
            use_nucleosome=True, nucleosome_mode="crystal_3d", learn_linker_edge=True,
            init_alpha_nuc=0.5, seed=11, dtype=torch.float64,
        )
        md = MaskedFiberDiffusion3D(base_m, use_nuc_phasing=True, use_tf_evidence=True, dtype=torch.float64)
        with torch.no_grad():
            rng = np.random.default_rng(109)
            md.W_ev_tf_fwd.copy_(torch.tensor(rng.normal(0, 0.2, md.W_ev_tf_fwd.shape), dtype=torch.float64))
            base_m.coocc.nucleosome.raw_edge_gain.fill_(-1.2)

        gen = torch.Generator()
        gen.manual_seed(17)
        obs_m, tgt_m, t_vec = sample_masked_fiber_obs(y4, mask4, t_fixed=0.5, generator=gen)
        self.assertEqual(float((obs_m * tgt_m).abs().max()), 0.0)
        self.assertEqual(float(((obs_m + tgt_m) - mask4[:, 0:2, :]).abs().max()), 0.0)

        # 1. Exact 8-row RC equivariance WITH partial m6A evidence + nucleosome phasing + TF evidence!
        obs_m_rc = obs_m.flip(1).flip(2)
        with torch.no_grad():
            lg_fwd, _ = md(xs, x_5mc=x5, y_m6a_obs=y4, obs_mask=obs_m)
            lg_rc, _ = md(xs_rc, x_5mc=x5_rc, y_m6a_obs=y4_rc, obs_mask=obs_m_rc)
        self.assertLess(float((rc_mod4_tensor(lg_fwd) - lg_rc).abs().max()), 1e-11)

        # 2. Strict zero-leakage: flipping ALL masked target labels cannot change output logits by even 1e-15!
        y4_flipped = y4.clone()
        y4_flipped[:, 0:2, :] = torch.where(tgt_m > 0.5, 1.0 - y4[:, 0:2, :], y4[:, 0:2, :])
        with torch.no_grad():
            lg_flip, _ = md(xs, x_5mc=x5, y_m6a_obs=y4_flipped, obs_mask=obs_m)
        self.assertEqual(float((lg_fwd - lg_flip).abs().max()), 0.0)

        # 3. Exact t=1.0 parity: all-zero obs_mask matches obs_mask=None identically; and without phasing matches base_m!
        zero_obs = torch.zeros_like(obs_m)
        with torch.no_grad():
            lg_none, _ = md(xs, x_5mc=x5, y_m6a_obs=None, obs_mask=None)
            lg_zobs, _ = md(xs, x_5mc=x5, y_m6a_obs=y4, obs_mask=zero_obs)
        self.assertEqual(float((lg_none - lg_zobs).abs().max()), 0.0)
        md_noph = MaskedFiberDiffusion3D(base_m, use_nuc_phasing=False, use_tf_evidence=True, dtype=torch.float64)
        with torch.no_grad():
            lg_base, _ = base_m(xs, x_5mc=x5)
            lg_noph, _ = md_noph(xs, x_5mc=x5, y_m6a_obs=y4, obs_mask=zero_obs)
        self.assertLess(float((lg_base - lg_noph).abs().max()), 1e-12)

        # 4. Finite non-zero gradients on evidence, phasing, and TF-evidence parameters
        lg_tr, _ = md(xs, x_5mc=x5, y_m6a_obs=y4, obs_mask=obs_m)
        loss = masked_diffusion_bce_loss(lg_tr, y4, tgt_m, t_vec, mdlm_reweight=True)
        loss.backward()
        for p_name, p_val in [
            ("w_ev_open", md.w_ev_open),
            ("w_ev_closed", md.w_ev_closed),
            ("w_phasing", md.w_phasing),
            ("W_ev_tf_fwd", md.W_ev_tf_fwd),
        ]:
            self.assertIsNotNone(p_val.grad, f"Missing grad for {p_name}")
            self.assertTrue(torch.all(torch.isfinite(p_val.grad)), f"Non-finite grad for {p_name}")
            self.assertGreater(float(p_val.grad.abs().max()), 1e-8, f"Zero grad for {p_name}")

        # 5. Iterative sampler produces valid binary {0,1} tracks strictly on valid A/T sites + valid autocorr
        y_samp, cov_samp = md.sample_fibers(xs, x_5mc=x5, n_steps=4, seed=23)
        self.assertEqual(y_samp.shape, (2, 2, 256))
        self.assertEqual(cov_samp.shape, (2, 256))
        self.assertTrue(torch.all((y_samp == 0.0) | (y_samp == 1.0)))
        self.assertEqual(float((y_samp * (1.0 - mask4[:, 0:2, :])).abs().max()), 0.0)
        ac = compute_m6a_autocorrelation(y_samp.numpy(), mask4[:, 0:2, :].numpy(), max_lag=50)
        self.assertEqual(ac.shape, (50,))
        self.assertTrue(np.all(np.isfinite(ac)))

    def test_edit_graph_alignment_rc_equivariant_ctmc_flow_and_gillespie(self):
        from fiberseq_edit_graph_flow import (
            BiophysicalEditGraphFlow,
            MIN_SEP_BINS,
            N_BINS,
            align_dyad_states,
            apply_op_np,
            build_locus_edit_graph,
            dyads_to_vec,
            edit_flow_ctmc_loss,
            expand_edit_path,
            legal_ops_mask_np,
            legal_ops_mask_torch,
            pseudo_likelihood_steady_loss,
        )

        # 1. Exact DP symmetry & collision-free edit-path expansion
        a = [10, 32, 52]
        b = [13, 30, 56]
        ca, sl_a, del_a, ins_a = align_dyad_states(a, b)
        cb, _, _, _ = align_dyad_states(b, a)
        self.assertAlmostEqual(ca, cb, places=10)
        self.assertEqual(len(del_a), 0)
        self.assertEqual(len(ins_a), 0)
        self.assertEqual(len(sl_a), 3)

        # Complex path combining eviction + slide + insertion
        c_src = [10, 28, 48]
        c_dst = [14, 40]
        steps = expand_edit_path(c_src, c_dst)
        self.assertGreater(len(steps), 0)
        curr = dyads_to_vec(c_src)
        for st_b, op, u in steps:
            self.assertTrue(np.array_equal(st_b, curr))
            lm = legal_ops_mask_np(curr)
            self.assertTrue(bool(lm[op, u]), f"Illegal op={op} u={u} on {np.flatnonzero(curr)}")
            # Verify Torch vs NumPy legal mask parity
            lm_t = legal_ops_mask_torch(torch.from_numpy(curr).unsqueeze(0)).squeeze(0).numpy() > 0.5
            self.assertTrue(np.array_equal(lm, lm_t))
            curr = apply_op_np(curr, op, u)
        self.assertTrue(np.array_equal(curr, dyads_to_vec(c_dst)))

        # Connected per-locus edit graph
        g = build_locus_edit_graph([a, b, c_src, c_dst, [20, 45]])
        self.assertEqual(g["n_nodes"], 5)
        self.assertGreaterEqual(len(g["edges"]), 4)

        # 2. Exact RC equivariance of BiophysicalEditGraphFlow rates (< 1e-11 in float64)
        rng = np.random.default_rng(131)
        K = 12
        flow = BiophysicalEditGraphFlow(n_bins=N_BINS, n_tfs=K, feature_mode="full_admc3", dtype=torch.float64)
        with torch.no_grad():
            flow.w_tf_evict.copy_(torch.tensor(rng.normal(0, 0.3, K), dtype=torch.float64))
            flow.w_tf_slide.copy_(torch.tensor(rng.normal(0, 0.3, K), dtype=torch.float64))
            flow.w_slide_nbr.copy_(torch.tensor([0.4, -0.2, 0.15], dtype=torch.float64))

        st_t = torch.tensor(np.stack([dyads_to_vec(a), dyads_to_vec(c_dst)]), dtype=torch.float64)
        qf_t = torch.tensor(rng.normal(0, 1.0, (2, 4, N_BINS)), dtype=torch.float64)
        tf_t = torch.tensor(rng.uniform(0, 0.5, (2, K, N_BINS)), dtype=torch.float64)

        r_fwd, lr_fwd, lm_fwd = flow(st_t, qf_t, tf_t)
        r_rc, _, _ = flow(st_t.flip(1), qf_t.flip(2), tf_t.flip(2))
        perm_op = torch.tensor([0, 1, 3, 2], dtype=torch.long)  # INS, DEL, RIGHT<->LEFT
        r_fwd_rc = r_fwd.index_select(1, perm_op).flip(2)
        self.assertLess(float((r_fwd_rc - r_rc).abs().max()), 1e-11)

        # 3. Finite non-zero gradients on CTMC edit-flow + pseudo-likelihood losses
        op_t = torch.tensor([3, 1], dtype=torch.long)  # legal RIGHT at 10, DEL at 14
        u_t = torch.tensor([10, 14], dtype=torch.long)
        dt_t = torch.tensor([0.25, 0.5], dtype=torch.float64)
        l_ctmc, _ = edit_flow_ctmc_loss(r_fwd, lr_fwd, lm_fwd, op_t, u_t, dt_t)
        l_pl = pseudo_likelihood_steady_loss(flow, st_t, qf_t, tf_t)
        (l_ctmc + l_pl).backward()
        for name, p in [
            ("w_pair_energy", flow.w_pair_energy),
            ("w_slide_nbr", flow.w_slide_nbr),
            ("w_tf_evict", flow.w_tf_evict),
            ("w_tf_slide", flow.w_tf_slide),
        ]:
            self.assertIsNotNone(p.grad, f"Missing grad for {name}")
            self.assertTrue(torch.all(torch.isfinite(p.grad)))
            self.assertGreater(float(p.grad.abs().max()), 1e-8)

        # 4. Gillespie rollout strictly preserves hard steric exclusion |u - v| >= MIN_SEP_BINS
        sim = flow.simulate_gillespie(qf_t, tf_t, batch_size=2, horizon_T=2.0, max_jumps=20, seed=41).numpy()
        for row in sim:
            occ = np.flatnonzero(row > 0.5)
            if len(occ) >= 2:
                self.assertGreaterEqual(int(np.diff(occ).min()), MIN_SEP_BINS)

        # 5. Per-locus probabilistic edit-graph derivation returns normalized pi and jump probabilities
        from fiberseq_edit_graph_flow import derive_probabilistic_locus_edit_graph
        pg = derive_probabilistic_locus_edit_graph(
            [a, a, b, c_src, c_dst, [20, 45]], flow, qf_t[:1], tf_t[:1], merge_tol_bins=0, k_nn=3
        )
        self.assertEqual(pg["n_fibers"], 6)
        self.assertEqual(pg["n_nodes"], 5)
        self.assertAlmostEqual(sum(n["pi"] for n in pg["nodes"]), 1.0, places=4)
        self.assertGreaterEqual(pg["n_edges"], 4)

    def test_empirical_barrier_tracks_and_dna_epigenetic_rc_invariance(self):
        from discover_barrier_features import _compute_dna_epigenetic_features, compute_empirical_barrier_tracks

        # 1. Synthetic multi-fiber locus with a strong physical barrier at bin u=32 (256 bp):
        #    - Flanking nucleosomes pinned near bins 19 (~152 bp) and 45 (~360 bp) (±104 bp from 32)
        #    - Slight mobile flanking jitter (18..20 and 44..46) with ZERO slides crossing u=32!
        #    - Open NFR + high m6A at center bins [29..35]
        dyad_lists = [
            [18, 45], [19, 45], [19, 46], [20, 44], [19, 45], [18, 46], [20, 45], [19, 44],
        ]
        n_f = len(dyad_lists)
        in_nuc = np.zeros((n_f, 512), dtype=np.float32)
        m6a = np.zeros((n_f, 512), dtype=np.float32)
        for k, dl in enumerate(dyad_lists):
            for u in dl:
                c = u * 8 + 4
                in_nuc[k, max(0, c - 73) : min(512, c + 74)] = 1.0
            m6a[k, 232:280] = 0.5  # open accessible barrier center

        tr_bar = compute_empirical_barrier_tracks(in_nuc, dyad_lists, m6a)
        # Center bin 32 must have zero slide crossings and strictly higher barrier_score than flanked nucleosome bins
        self.assertEqual(float(tr_bar["slide_cross"][32]), 0.0)
        self.assertGreater(float(tr_bar["barrier_score"][32]), float(tr_bar["barrier_score"][19]) + 0.5)
        self.assertGreater(float(tr_bar["barrier_wall"][32]), float(tr_bar["barrier_wall"][45]) + 0.5)
        self.assertGreater(float(tr_bar["slide_div"][32]), 0.0)

        # Compare against uniform closed nucleosomal chromatin (no barrier)
        closed_nuc = np.ones((n_f, 512), dtype=np.float32)
        closed_dyads = [[10, 32, 54], [11, 33, 55], [9, 31, 53], [10, 32, 54]] * 2
        tr_closed = compute_empirical_barrier_tracks(closed_nuc, closed_dyads, np.zeros_like(m6a))
        self.assertGreater(float(tr_bar["barrier_score"][32]), float(tr_closed["barrier_score"][32]) + 0.7)

        # 2. Exact RC invariance (< 1e-11 in float64) of all 9 DNA/5mC explanatory feature tracks!
        x8, _ = _random_x8(3, 512, seed=211, dtype=torch.float64)
        x8_rc = rc_x8_tensor(x8)
        f_fwd, f_names = _compute_dna_epigenetic_features(x8)
        f_rc, _ = _compute_dna_epigenetic_features(x8_rc)
        self.assertEqual(len(f_names), 9)
        self.assertEqual(tuple(f_fwd.shape), (3, 9, 64))
        max_err = float((f_fwd.flip(2) - f_rc).abs().max())
        self.assertLess(max_err, 1e-11, f"DNA/5mC barrier features broke RC invariance: max_err={max_err}")

    def test_cram_reference_parity_with_bam_in_c99_hts_extractor(self):
        import pysam
        from fiberseq_mmap import (
            FmolMmapFile,
            extract_single_molecules_hts_fmol,
            load_hts_extractor_lib,
        )

        # Force fresh compile check if _fiberseq_hts.c was updated
        lib = load_hts_extractor_lib(compile_if_missing=True)
        self.assertIsNotNone(lib)

        rng = np.random.default_rng(77)
        bases = np.array(list("ACGT"))
        ref_seq = "".join(bases[rng.integers(0, 4, size=4000)])
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fa_p = td_p / "syn.fa"
            fa_p.write_text(">chrSyn\n" + "\n".join(ref_seq[i : i + 80] for i in range(0, len(ref_seq), 80)) + "\n")
            pysam.faidx(str(fa_p))

            bam_p = td_p / "syn.bam"
            cram_p = td_p / "syn.cram"
            hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chrSyn", "LN": len(ref_seq)}]}
            with pysam.AlignmentFile(str(bam_p), "wb", header=hdr) as out_b:
                for ri in range(4):
                    a = pysam.AlignedSegment()
                    a.query_name = f"read_{ri}"
                    a.flag = 0
                    a.reference_id = 0
                    a.reference_start = 100
                    a.mapping_quality = 60
                    qseq = ref_seq[100:2600]
                    a.query_sequence = qseq
                    a.query_qualities = pysam.qualitystring_to_array("I" * len(qseq))
                    a.cigartuples = [(0, len(qseq))]
                    # Add m6A MM/ML across the full 2,500-bp read (every 2nd A) + fibertools ns/nl + HP tag
                    import array as _arr
                    n_a = qseq.count("A")
                    n_m = min(200, n_a // 2)
                    a.set_tag("MM", "A+a," + ",".join(["1"] * n_m) + ";")
                    a.set_tag("ML", _arr.array("B", [240] * n_m))
                    a.set_tag("ns", _arr.array("i", [150, 450, 750, 1050, 1350, 1650, 1950]))
                    a.set_tag("nl", _arr.array("i", [147] * 7))
                    a.set_tag("HP", 1 if ri < 2 else 2)
                    out_b.write(a)
            pysam.index(str(bam_p))

            # Convert identical BAM -> CRAM + CRAI using reference FASTA
            pysam.view("-C", "-T", str(fa_p), "-o", str(cram_p), str(bam_p), catch_stdout=False)
            pysam.index(str(cram_p))

            fmol_bam = td_p / "from_bam.fmol"
            fmol_cram = td_p / "from_cram.fmol"
            st_b = extract_single_molecules_hts_fmol(
                bam_p, "chrSyn", 0, 4000, fmol_bam, threads=1, win_len=512, stride_bp=500, max_per_locus=8, min_m6a=1, min_dyads=1
            )
            st_c = extract_single_molecules_hts_fmol(
                cram_p, "chrSyn", 0, 4000, fmol_cram, ref_fasta=fa_p, threads=1, win_len=512, stride_bp=500, max_per_locus=8, min_m6a=1, min_dyads=1
            )
            self.assertGreater(st_b["n_molecules"], 0)
            self.assertEqual(st_b["n_molecules"], st_c["n_molecules"])
            mb = FmolMmapFile(fmol_bam)
            mc = FmolMmapFile(fmol_cram)
            self.assertTrue(np.array_equal(np.array(mb.mmap["seq"]), np.array(mc.mmap["seq"])))
            self.assertTrue(np.array_equal(np.array(mb.mmap["mod"]), np.array(mc.mmap["mod"])))
            self.assertTrue(np.array_equal(np.array(mb.mmap["nuc_flags"]), np.array(mc.mmap["nuc_flags"])))

    def test_kmer_background_rc_equivariance_kinetic_mle_and_model_integration(self):
        from fiberseq_kmer_bg import (
            FiberSeqKmerBackground,
            FiberSeqKmerBackgroundLayer,
            kmer5_name,
            kmer_indices_from_seq_u8,
        )

        # 1. Exact RC invariance of canonical 3-mer, 5-mer, and 7-mer indexing on NumPy uint8 sequences
        rng = np.random.default_rng(2026)
        seq = rng.integers(0, 4, size=(4, 128), dtype=np.uint8)
        seq_rc = (3 - seq[:, ::-1]).astype(np.uint8)
        for k in (3, 5, 7):
            i_f, v_f = kmer_indices_from_seq_u8(seq, k=k)
            i_r, v_r = kmer_indices_from_seq_u8(seq_rc, k=k)
            self.assertTrue(np.array_equal(i_f[:, ::-1], i_r))
            self.assertTrue(np.array_equal(v_f[:, ::-1], v_r))

        # 2. Synthetic single-molecule recovery under strong 5-mer enzyme bias:
        #    Fit background on 1,600 random molecules where GC-flanked 5-mers are ~60% open and AT-flanked ~1% open
        n_mol, L = 1600, 128
        sq_syn = rng.integers(0, 4, size=(n_mol, L), dtype=np.uint8)
        k5_syn, v5_syn = kmer_indices_from_seq_u8(sq_syn, k=5)
        # True per-5-mer open probability depending strongly on flank GC (0..4 GC bases -> 0.01 .. 0.65)
        gc_count = np.array(
            [sum(ch in ("C", "G") for ch in (kmer5_name(i)[:2] + kmer5_name(i)[3:])) for i in range(256)],
            dtype=np.float64,
        )
        p_true_open = np.array([0.01, 0.06, 0.18, 0.40, 0.65])[gc_count.astype(int)]
        lam_true = -np.log1p(-p_true_open)
        nuc_fl = np.zeros((n_mol, L), dtype=np.uint8)
        nuc_fl[:, :64] = 1  # left half nucleosome (a=0.04), right half open (a=1.0)
        a_true = np.where(nuc_fl == 1, 0.04, 1.0)
        p_obs = np.where(v5_syn, 1.0 - np.exp(-lam_true[np.maximum(k5_syn, 0)] * a_true), 0.0)
        mod_syn = np.where(rng.random((n_mol, L)) < p_obs, 240, 0).astype(np.uint8)

        bg = FiberSeqKmerBackground.fit_from_arrays(sq_syn, mod_syn, nuc_fl, alpha5=5.0, alpha7=20.0, label="syn")
        self.assertGreater(bg.strand_sym_r, 0.95)
        self.assertGreater(float(np.corrcoef(bg.p5_open, p_true_open)[0, 1]), 0.97)

        # Save/load round-trip parity
        with tempfile.TemporaryDirectory() as td:
            p_npz = bg.save_npz(Path(td) / "bg.npz")
            bg2 = FiberSeqKmerBackground.load_npz(p_npz)
            self.assertTrue(np.allclose(bg.p5_open, bg2.p5_open))
            self.assertTrue(np.allclose(bg.p7_open, bg2.p7_open))
            self.assertEqual(bg.label, bg2.label)

        # Kinetic MAP accessibility recovers true a=1.0 on OPEN AT-rich bin vs a=0.08 on CLOSED GC-rich bin!
        # Construct 200 fibers of a locus: bin 2 (bp 32..48) = CLOSED GC-rich (CGAGC repeats, a=0.06),
        # bin 5 (bp 80..96) = OPEN AT-rich (TAAAT / AAAAT, a=1.0).
        loc_seq = np.tile(np.array([1, 2, 0, 2, 1], dtype=np.uint8), (200, 26))[:, :128]  # CGAGC...
        loc_seq[:, 76:100] = np.tile(np.array([0, 3, 0, 0, 3], dtype=np.uint8), 5)[:24]   # AT-rich cold!
        k5_loc, v5_loc = kmer_indices_from_seq_u8(loc_seq, k=5)
        a_loc = np.full((200, 128), 0.06, dtype=np.float64)
        a_loc[:, 76:100] = 1.0  # AT-rich region is physically OPEN!
        p_loc = np.where(v5_loc, 1.0 - np.exp(-lam_true[np.maximum(k5_loc, 0)] * a_loc), 0.0)
        y_loc = (rng.random((200, 128)) < p_loc).astype(np.float32)

        inf = bg.infer_accessibility_mle(loc_seq, y_loc, n_bins=8, k=5, aggregate_axis0=True)
        # Raw m6A/AT is nearly indistinguishable or inverted because CGAGC*0.06 ~ 0.06 while cold AT*1.0 ~ 0.01..0.06,
        # whereas de-biased kinetic a_map cleanly identifies bin 5 (OPEN) >> bin 2 (CLOSED) AND higher SE on cold AT!
        self.assertGreater(float(inf["a_map"][5]), 4.0 * float(inf["a_map"][2]))
        self.assertGreater(float(inf["llr_bin"][5]), float(inf["llr_bin"][2]))
        self.assertGreater(float(inf["log_a_se"][5]), float(inf["log_a_se"][2]))

        # 3. PyTorch FiberSeqKmerBackgroundLayer & full FiberSeq3DModel exact RC equivariance + gradients
        x8, mask4 = _random_x8(2, 192, seed=88, dtype=torch.float64)
        x8_rc = rc_x8_tensor(x8)
        xs, y4, x5 = split_x8_tensor(x8)
        xs_rc, _, x5_rc = split_x8_tensor(x8_rc)

        for k_tbl in (bg.centered_logit_table(k=5), bg.centered_logit_table(k=7)):
            lay = FiberSeqKmerBackgroundLayer(k_tbl, learnable_delta=True, dtype=torch.float64)
            with torch.no_grad():
                lay.delta_logits.copy_(torch.linspace(-0.2, 0.2, lay.delta_logits.numel(), dtype=torch.float64))
                o_f = lay(xs)
                o_r = lay(xs_rc)
            self.assertLess(float((o_f[:, [1, 0], :].flip(2) - o_r).abs().max()), 1e-12)

        W_pwm, fps = _load_tfs("FOXK1", "CTCF", "SPI1")
        m_kbg = FiberSeq3DModel(
            W_pwm, fps, input_mode="5base", use_dinuc=True, use_signed_tf_open=True,
            use_nucleosome=True, nucleosome_mode="crystal_3d",
            kmer_bg_logits=torch.from_numpy(bg.centered_logit_table(k=5)),
            learn_kmer_bg_delta=True, n_steps=1, seed=11, dtype=torch.float64,
        )
        with torch.no_grad():
            l_f, _ = m_kbg(xs, x_5mc=x5)
            l_r, _ = m_kbg(xs_rc, x_5mc=x5_rc)
        self.assertLess(float((rc_mod4_tensor(l_f) - l_r).abs().max()), 1e-12)

        lg, _ = m_kbg(xs, x_5mc=x5)
        loss, _ = fiberseq_masked_bce_loss(lg, y4, mask4, input_mode="5base")
        (loss + 1e-3 * m_kbg.head.kmer_bg.delta_l2_penalty()).backward()
        self.assertIsNotNone(m_kbg.head.kmer_bg.scale.grad)
        self.assertIsNotNone(m_kbg.head.kmer_bg.delta_logits.grad)
        self.assertTrue(torch.isfinite(m_kbg.head.kmer_bg.scale.grad))
        self.assertGreater(float(m_kbg.head.kmer_bg.delta_logits.grad.abs().max()), 1e-8)

    def test_atac_3d_model_rc_equivariance_tn5_bias_transfer_and_bam_cuts(self):
        from atac_data import (
            Tn5KmerBiasLayer,
            Tn5KmerBiasModel,
            extract_tn5_cutsites_from_bam,
            tn5_kmer_indices_from_seq_u8,
        )
        from atac_layer import ATACSeq3DModel, atac_profile_count_loss

        # 1. Exact RC invariance of Tn5 canonical 5-mer/7-mer indexing & Tn5KmerBiasLayer
        rng = np.random.default_rng(314)
        seq = rng.integers(0, 4, size=(4, 128), dtype=np.uint8)
        seq_rc = (3 - seq[:, ::-1]).astype(np.uint8)
        for k in (5, 7):
            i_f, v_f = tn5_kmer_indices_from_seq_u8(seq, k=k)
            i_r, v_r = tn5_kmer_indices_from_seq_u8(seq_rc, k=k)
            self.assertTrue(np.array_equal(i_f[:, ::-1], i_r))
            self.assertTrue(np.array_equal(v_f[:, ::-1], v_r))

        cuts_syn = rng.poisson(0.3, size=(4, 128)).astype(np.int32)
        tn5_m = Tn5KmerBiasModel.fit_from_cutsites(seq, cuts_syn, k=5, alpha=5.0)
        x8, _ = _random_x8(2, 256, seed=71, dtype=torch.float64)
        x8_rc = rc_x8_tensor(x8)
        xs, _, _ = split_x8_tensor(x8)
        xs_rc, _, _ = split_x8_tensor(x8_rc)

        tn5_lay = Tn5KmerBiasLayer(tn5_m.log_rate_bias, learnable_delta=True, dtype=torch.float64)
        with torch.no_grad():
            tn5_lay.delta_bias.copy_(torch.linspace(-0.3, 0.3, tn5_lay.delta_bias.numel(), dtype=torch.float64))
            b_f = tn5_lay(xs)
            b_r = tn5_lay(xs_rc)
        self.assertLess(float((b_f.flip(2) - b_r).abs().max()), 1e-12)

        # 2. Full ATACSeq3DModel exact RC equivariance (profile, chromatin_drive, log_count, peak_logit) + grads
        W_pwm, fps = _load_tfs("FOXK1", "CTCF", "SPI1")
        m_atac = ATACSeq3DModel(
            W_pwm, fps, use_dinuc=True, use_nucleosome=True, nucleosome_mode="crystal_3d",
            tn5_bias_log_rate=torch.from_numpy(tn5_m.log_rate_bias), learn_tn5_bias_delta=True,
            n_steps=1, seed=19, dtype=torch.float64,
        )
        with torch.no_grad():
            m_atac.head.w_tf_open_narrow.copy_(torch.tensor([0.3, -0.2, 0.5], dtype=torch.float64))
            m_atac.head.w_tf_open_broad.copy_(torch.tensor([0.4, 0.1, -0.1], dtype=torch.float64))
            out_f = m_atac(xs)
            out_r = m_atac(xs_rc)
        self.assertLess(float((out_f["profile_logits"].flip(1) - out_r["profile_logits"]).abs().max()), 1e-12)
        self.assertLess(float((out_f["chromatin_drive"].flip(1) - out_r["chromatin_drive"]).abs().max()), 1e-12)
        self.assertLess(float((out_f["log_count"] - out_r["log_count"]).abs().max()), 1e-12)
        self.assertLess(float((out_f["peak_logit"] - out_r["peak_logit"]).abs().max()), 1e-12)

        # Backprop through BPNet-style profile + count + peak loss
        out = m_atac(xs)
        t_prof = torch.rand((2, 16), dtype=torch.float64) * 5.0
        t_cnt = torch.log1p(t_prof[:, 4:12].sum(dim=1))
        t_pk = torch.tensor([1.0, 0.0], dtype=torch.float64)
        loss, _ = atac_profile_count_loss(
            out["profile_logits"], out["log_count"], out["peak_logit"],
            t_prof, t_cnt, t_pk, bin_bp=16,
        )
        loss.backward()
        self.assertIsNotNone(m_atac.head.w_tf_open_broad.grad)
        self.assertIsNotNone(m_atac.head.tn5_bias.delta_bias.grad)
        self.assertTrue(torch.isfinite(m_atac.head.w_tf_open_broad.grad).all())

        # 3. Core weight transfer FiberSeq3DModel -> ATACSeq3DModel
        m_fs = FiberSeq3DModel(
            W_pwm, fps, input_mode="4base", use_dinuc=True, use_signed_tf_open=True,
            use_nucleosome=True, nucleosome_mode="crystal_3d", n_steps=1, seed=5, dtype=torch.float64,
        )
        with torch.no_grad():
            m_fs.head.w_tf_open_m6a.copy_(torch.tensor([0.7, -0.3, 0.2], dtype=torch.float64))
        copied = m_atac.transfer_core_from_fiberseq(m_fs)
        self.assertIn("W_dinuc_fwd", copied)
        self.assertIn("head.w_tf_open_from_m6a", copied)
        self.assertTrue(torch.allclose(m_atac.head.w_tf_open_narrow, m_fs.head.w_tf_open_m6a))

        # 4. Synthetic paired-end BAM Tn5 +4 / -5 cut-site extraction & NFR/nucleosome fragment split
        import pysam
        with tempfile.TemporaryDirectory() as td:
            bam_p = Path(td) / "syn_atac.bam"
            hdr = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chrSyn", "LN": 2000}]}
            with pysam.AlignmentFile(str(bam_p), "wb", header=hdr) as ob:
                # Forward read (pos=200, tlen=+80 -> NFR cut at 200+4=204)
                r1 = pysam.AlignedSegment()
                r1.query_name = "p1"; r1.flag = 99; r1.reference_id = 0; r1.reference_start = 200
                r1.mapping_quality = 60; r1.query_sequence = "A" * 50; r1.cigartuples = [(0, 50)]; r1.template_length = 80
                ob.write(r1)
                # Reverse read (pos=300..350, tlen=-200 -> mononucleosomal cut at 350-5=345)
                r2 = pysam.AlignedSegment()
                r2.query_name = "p2"; r2.flag = 147; r2.reference_id = 0; r2.reference_start = 300
                r2.mapping_quality = 60; r2.query_sequence = "C" * 50; r2.cigartuples = [(0, 50)]; r2.template_length = -200
                ob.write(r2)
            pysam.index(str(bam_p))
            tr = extract_tn5_cutsites_from_bam(bam_p, "chrSyn", 100, 500)
            self.assertEqual(int(tr["nfr_cuts"][104]), 1)  # 204 - 100
            self.assertEqual(int(tr["nuc_cuts"][245]), 1)  # 345 - 100
            self.assertEqual(int(tr["all_cuts"].sum()), 2)

    def test_atac_to_fiberseq_3d_exact_rc_equivariance_ablations_and_targets(self):
        from atac_to_fiberseq import (
            ATACToFiberSeq3DModel,
            atac_to_fiberseq_loss,
            extract_fiberseq_architecture_targets,
        )
        from fiberseq_kmer_bg import FiberSeqKmerBackground

        W_pwm, fps = _load_tfs("FOXK1", "CTCF", "SPI1")
        x8, _ = _random_x8(2, 256, seed=97, dtype=torch.float64)
        xs, _, _ = split_x8_tensor(x8)
        xs_rc = xs.flip(1).flip(2)
        rng = np.random.default_rng(97)
        x_atac = torch.from_numpy(rng.uniform(0.0, 3.0, size=(2, 1, 256))).to(dtype=torch.float64)
        x_atac_rc = x_atac.flip(2)

        # 1. Exact RC equivariance across ALL 5 outputs + per-TF footprint attribution!
        m = ATACToFiberSeq3DModel(
            W_pwm, fps, use_dna=True, use_atac=True, use_dinuc=True,
            use_nucleosome=True, n_steps=1, nrl_hw=64, seed=11, dtype=torch.float64,
        )
        with torch.no_grad():
            m.nrl_occ.w_rings.normal_(0.0, 0.05)
            m.nrl_dyad.w_rings.normal_(0.0, 0.05)
            m.nrl_dyad.w_cos.fill_(0.15)
            m.w_tf_evict.copy_(torch.tensor([0.3, 0.5, -0.2], dtype=torch.float64))
            m.w_border_tf.copy_(torch.tensor([0.1, 0.4, -0.1], dtype=torch.float64))
            o_f = m(xs, x_atac, return_tf_attr=True)
            o_r = m(xs_rc, x_atac_rc, return_tf_attr=True)
        for key in ("nuc_occ_prob", "open_prob", "border_pred", "dyad_pred", "fp_pred", "acc_pred"):
            self.assertLess(float((o_f[key].flip(1) - o_r[key]).abs().max()), 1e-11, msg=f"RC failed on {key}")
        self.assertLess(float((o_f["tf_fp_attr"].flip(2) - o_r["tf_fp_attr"]).abs().max()), 1e-11)

        # 2. Target extraction (borders, dyads, k-mer-debiased TF footprint) on synthetic single-molecule locus
        sq_m = rng.integers(0, 4, size=(40, 256), dtype=np.uint8)
        nuc_m = np.ones((40, 256), dtype=np.uint8)
        nuc_m[:, 80:176] = 0  # open NFR in center [80..176] with sharp borders at 80 & 176!
        # Left nucleosome [8..79] dyad ~44, right nucleosome [177..248] dyad ~212
        nuc_m[:, :8] = 0; nuc_m[:, 248:] = 0
        mod_m = np.where(nuc_m == 0, 240, 0).astype(np.uint8)
        # Carve a sharp 16-bp TF footprint right at [120..136] inside the open NFR!
        mod_m[:, 120:136] = 0
        bg = FiberSeqKmerBackground.fit_from_arrays(sq_m, mod_m, nuc_m, alpha5=5.0, alpha7=10.0)
        tg = extract_fiberseq_architecture_targets(sq_m, mod_m, nuc_m, bg, n_bins=32, k=5)
        # Border wall peaks near bins 10 (bp 80) and 22 (bp 176)
        self.assertGreater(float(tg["border_wall"][10]), 0.5)
        self.assertGreater(float(tg["border_wall"][22]), 0.5)
        # Dyad density peaks in left & right flanking nucleosomes (bins ~5 and ~26), zero in NFR center (bin 16)
        self.assertGreater(float(tg["dyad_rate"][4:7].sum()), 0.5)
        self.assertLess(float(tg["dyad_rate"][15]), 0.05)
        # Footprint score peaks inside the carved TF footprint (bins 15..16 = bp 120..136) vs open shoulders!
        self.assertGreater(float(tg["fp_score"][15:17].mean()), float(tg["fp_score"][11:13].mean()) + 0.1)

        # 3. Multi-task loss & finite gradients across all heads
        o_tr = m(xs, x_atac)
        t_dict = {
            k: torch.from_numpy(np.stack([tg[k], tg[k]], axis=0)).to(dtype=torch.float64)
            for k in ("nuc_occ", "border_wall", "dyad_rate", "fp_score", "acc_debiased")
        }
        loss, _ = atac_to_fiberseq_loss(o_tr, t_dict, n_bins=32, core_lo=4, core_hi=28)
        loss.backward()
        self.assertTrue(torch.isfinite(m.w_border_grad.grad))
        self.assertTrue(torch.isfinite(m.nrl_dyad.w_rings.grad).all())
        self.assertTrue(torch.isfinite(m.raw_w_tf_fp.grad).all())

    def test_fiberseq_hsmm_exact_posteriors_rc_polyA_footprint_and_unsupervised_em(self):
        from fiberseq_hsmm import FiberSeqHSMM
        from fiberseq_kmer_bg import kmer5_name, kmer_indices_from_seq_u8

        rng = np.random.default_rng(777)
        # Build realistic 256 5-mer Hia5 bias (cold AT-flanked = 0.005 .. hot GC-flanked = 0.65)
        gc_c = np.array(
            [sum(ch in ("C", "G") for ch in (kmer5_name(i)[:2] + kmer5_name(i)[3:])) for i in range(256)],
            dtype=np.float64,
        )
        p_op_true = np.array([0.005, 0.06, 0.20, 0.45, 0.65])[gc_c.astype(int)]
        p_pr_true = p_op_true * 0.015

        hsmm = FiberSeqHSMM(
            p5_open=p_op_true,
            p5_prot=p_pr_true,
            dur_N=np.where((np.arange(206) >= 85) & (np.arange(206) <= 205), np.exp(-0.5 * ((np.arange(206) - 147.0) / 14.0) ** 2), 0.0),
            dur_F=np.where((np.arange(61) >= 10) & (np.arange(61) <= 60), np.exp(-0.5 * ((np.arange(61) - 24.0) / 10.0) ** 2), 0.0),
            dN_min=85, dN_max=205, dF_min=10, dF_max=60,
        )
        hsmm.dur_N /= hsmm.dur_N.sum()
        hsmm.dur_F /= hsmm.dur_F.sum()

        # 1. Exact sum-to-1 posteriors + exact RC equivariance in interior on random fibers
        L = 512
        sq = rng.integers(0, 4, size=(4, L), dtype=np.uint8)
        k5, v5 = kmer_indices_from_seq_u8(sq, k=5)
        # Put a real 147-bp nucleosome [110..257] and a 26-bp TF footprint [340..366], open elsewhere!
        true_state = np.zeros((4, L), dtype=np.uint8)
        true_state[:, 110:257] = 1
        true_state[:, 340:366] = 2
        p_emit = np.where(true_state == 0, p_op_true[np.maximum(k5, 0)], p_pr_true[np.maximum(k5, 0)])
        m6a = np.where(v5 & (rng.random((4, L)) < p_emit), 1.0, 0.0).astype(np.float32)

        res_f = hsmm.infer_batch(sq, m6a, threads=2, compute_viterbi=True)
        tot = res_f["post_O"] + res_f["post_N"] + res_f["post_F"]
        self.assertLess(float(np.max(np.abs(tot - 1.0))), 1e-4)

        # Exact full-window RC equivariance (even at boundaries 0..L-1!) via detailed-balance renewal prior!
        sq_rc = (3 - sq[:, ::-1]).astype(np.uint8)
        m6a_rc = m6a[:, ::-1].copy()
        res_r = hsmm.infer_batch(sq_rc, m6a_rc, threads=2)
        self.assertLess(float(np.max(np.abs(res_f["post_N"][:, ::-1] - res_r["post_N"]))), 1e-5)
        self.assertLess(float(np.max(np.abs(res_f["post_F"][:, ::-1] - res_r["post_F"]))), 1e-5)
        self.assertLess(float(np.max(np.abs(res_f["logZ"] - res_r["logZ"]))), 1e-4)

        # 2. Biophysical separation: 147-bp Nucleosome vs 26-bp TF Footprint vs Cold poly-A Open Linker!
        # Construct deterministic hot-context fiber (CGAGC repeats) with:
        #   - [100..247]: protected nucleosome (0 m6A)
        #   - [340..366]: protected 26-bp TF footprint (0 m6A) flanked by open m6A=1
        #   - [400..445]: cold poly-A open tract (45 bp of AAAAA with 0 m6A!)
        seq_bio = np.tile(np.array([1, 2, 0, 2, 1], dtype=np.uint8), 105)[:L]
        seq_bio[400:445] = 0  # pure AAAAA!
        m6a_bio = np.where(seq_bio == 0, 1.0, 0.0).astype(np.float32)
        m6a_bio[100:247] = 0.0  # nucleosome
        m6a_bio[340:366] = 0.0  # 26-bp TF footprint
        m6a_bio[400:445] = 0.0  # cold AAAAA -> zero m6A purely from enzyme bias!
        rb = hsmm.infer_batch(seq_bio, m6a_bio, threads=1, compute_viterbi=True)
        # Nucleosome recovered cleanly with dyad near 173
        self.assertGreater(float(rb["post_N"][130:220].mean()), 0.95)
        self.assertLess(abs(int(np.argmax(rb["post_dyad"][120:230])) + 120 - 173), 12)
        # 26-bp TF footprint recovered cleanly in State F (NOT State N!)
        self.assertGreater(float(rb["post_F"][345:361].mean()), 0.60)
        self.assertLess(float(rb["post_N"][345:361].mean()), 0.05)
        # Cold AAAAA tract is NOT called a nucleosome OR footprint (stays Open!)
        self.assertGreater(float(rb["post_O"][410:435].mean()), 0.85)
        self.assertLess(float(rb["post_N"][410:435].mean()), 0.05)

        # 3. 100% Unsupervised Baum-Welch EM recovers true 5-mer rates & monotonic logZ + npz round-trip!
        N_em = 300
        sq_em = rng.integers(0, 4, size=(N_em, L), dtype=np.uint8)
        k5_em, v5_em = kmer_indices_from_seq_u8(sq_em, k=5)
        st_em = np.zeros((N_em, L), dtype=np.uint8)
        for i in range(N_em):
            s0 = int(rng.integers(40, 140))
            st_em[i, s0 : s0 + 147] = 1
            s1 = s0 + 147 + int(rng.integers(30, 70))
            if s1 + 147 < L - 20:
                st_em[i, s1 : s1 + 147] = 1
        pe_em = np.where(st_em == 0, p_op_true[np.maximum(k5_em, 0)], p_pr_true[np.maximum(k5_em, 0)])
        mod_em = np.where(v5_em & (rng.random((N_em, L)) < pe_em), 240, 0).astype(np.uint8)

        em_m = FiberSeqHSMM.init_unsupervised(sq_em, mod_em)
        hist = em_m.fit_em(sq_em, mod_em, n_iters=4, threads=4)
        self.assertGreater(hist[-1]["mean_logZ_per_fiber"], hist[0]["mean_logZ_per_fiber"])
        self.assertGreater(float(np.corrcoef(em_m.p5_open, p_op_true)[0, 1]), 0.94)
        self.assertGreater(hist[-1]["mean_nuc_len_bp"], 135.0)
        self.assertLess(hist[-1]["mean_nuc_len_bp"], 160.0)

        with tempfile.TemporaryDirectory() as td:
            p_npz = em_m.save_npz(Path(td) / "hsmm.npz")
            em2 = FiberSeqHSMM.load_npz(p_npz)
            self.assertTrue(np.allclose(em_m.p5_open, em2.p5_open))
            self.assertTrue(np.allclose(em_m.dur_N, em2.dur_N))

    def test_kmer_nucleosome_mixture_recovers_partial_and_breathing_states(self):
        from fiberseq_hsmm import FiberSeqHSMM
        from fiberseq_kmer_bg import kmer5_name, kmer_indices_from_seq_u8
        from fiberseq_nuc_states import KmerNucleosomeMixture, analyze_internal_m6a_biophysics

        rng = np.random.default_rng(909)
        gc_c = np.array(
            [sum(ch in ("C", "G") for ch in (kmer5_name(i)[:2] + kmer5_name(i)[3:])) for i in range(256)],
            dtype=np.float64,
        )
        p_op = np.array([0.006, 0.08, 0.25, 0.50, 0.70])[gc_c.astype(int)]
        p_pr = p_op * 0.015
        hsmm = FiberSeqHSMM(
            p5_open=p_op,
            p5_prot=p_pr,
            dur_N=np.where((np.arange(206) >= 85) & (np.arange(206) <= 205), 1.0 / 121.0, 0.0),
            dur_F=np.where((np.arange(61) >= 10) & (np.arange(61) <= 60), 1.0 / 51.0, 0.0),
        )

        # Simulate 4 distinct single-molecule states around fixed dyad x=0 (W=201, [-100..+100]):
        #   0: Full octamer [-73..+73]
        #   1: Left-peeled hexasome [-30..+73]
        #   2: Right-peeled hexasome [-73..+30]
        #   3: Both-ends peeled tetrasome [-38..+38]
        N, W, hw = 1600, 201, 100
        sq = rng.integers(0, 4, size=(N, W), dtype=np.uint8)
        k5, v5 = kmer_indices_from_seq_u8(sq, k=5)
        x = np.arange(-hw, hw + 1)
        true_open = np.zeros((N, W), dtype=bool)
        z_true = rng.choice(4, size=N, p=[0.40, 0.22, 0.22, 0.16])
        true_open[z_true == 0] = np.abs(x) > 73
        true_open[z_true == 1] = (x < -30) | (x > 73)
        true_open[z_true == 2] = (x < -73) | (x > 30)
        true_open[z_true == 3] = np.abs(x) > 38

        pe = np.where(true_open, p_op[np.maximum(k5, 0)], p_pr[np.maximum(k5, 0)])
        mod = np.where(v5 & (rng.random((N, W)) < pe), 240, 0).astype(np.uint8)

        # De novo random-init EM (K=4 vs K=2 baseline)
        m2, _, h2 = KmerNucleosomeMixture.fit_em(sq[:1200], mod[:1200], hsmm, K=2, bin_size=5, n_iters=15, seed=3, init_mode="random", smooth_alpha=0.05)
        m4, _, h4 = KmerNucleosomeMixture.fit_em(sq[:1200], mod[:1200], hsmm, K=4, bin_size=5, n_iters=20, seed=3, init_mode="random", smooth_alpha=0.05)
        self.assertGreater(h4[-1], h4[0] + 1.0)
        # Held-out log-likelihood must cleanly beat K=2!
        _, ll2_te = m2.score_and_responsibilities(sq[1200:], mod[1200:], hsmm)
        _, ll4_te = m4.score_and_responsibilities(sq[1200:], mod[1200:], hsmm)
        self.assertGreater(float(ll4_te.mean()), float(ll2_te.mean()) + 0.8)

        # Check all 4 structural labels (Full, Left-End Peeled, Right-End Peeled, Both-Ends Peeled) are recovered!
        lbl_txt = " | ".join(m4.labels or [])
        self.assertIn("Left-End Peeled", lbl_txt)
        self.assertIn("Right-End Peeled", lbl_txt)
        self.assertIn("Both-Ends Peeled", lbl_txt)

        # Check internal m6A biophysics returns clean finite outputs
        post_N_fake = (~true_open).astype(np.float32)
        bio = analyze_internal_m6a_biophysics(sq, mod, post_N_fake, hsmm, core_postN_thresh=0.60)
        self.assertGreater(bio["n_intact_center_fibers"], 1000)
        self.assertGreater(bio["end_breathing_intact_core"]["frac_left_only_open"], 0.10)
        self.assertGreater(bio["end_breathing_intact_core"]["frac_right_only_open"], 0.10)

    def test_motif_peeled_end_asymmetry_recovers_planted_arm_peeler(self):
        from fiberseq_hsmm import FiberSeqHSMM
        from fiberseq_kmer_bg import kmer5_name, kmer_indices_from_seq_u8
        from fiberseq_nuc_motifs import compute_dyad_single_molecule_phenotypes, scan_motifs_on_nucleosome_phenotypes

        rng = np.random.default_rng(1234)
        gc_c = np.array(
            [sum(ch in ("C", "G") for ch in (kmer5_name(i)[:2] + kmer5_name(i)[3:])) for i in range(256)],
            dtype=np.float64,
        )
        p_op = np.array([0.008, 0.08, 0.25, 0.50, 0.70])[gc_c.astype(int)]
        p_pr = p_op * 0.015
        hsmm = FiberSeqHSMM(
            p5_open=p_op,
            p5_prot=p_pr,
            dur_N=np.where((np.arange(206) >= 85) & (np.arange(206) <= 205), 1.0 / 121.0, 0.0),
            dur_F=np.where((np.arange(61) >= 10) & (np.arange(61) <= 60), 1.0 / 51.0, 0.0),
        )

        # Plant exact consensus of CTCF's atlas PFM on the LEFT arm (-55 bp) of 50 dyads that peel LEFT,
        # and on the RIGHT arm (+55 bp) of 50 dyads that peel RIGHT (with 100 background dyads)!
        from pilot_fiberseq_121tf_vep_admc3 import DEFAULT_ATLAS, load_all_unique_tfs_panel
        tfs_a, pfms_a, _ = load_all_unique_tfs_panel(DEFAULT_ATLAS)
        pfm_c = np.asarray(pfms_a[tfs_a.index("CTCF")])
        ctcf_seq = np.argmax(pfm_c, axis=0 if pfm_c.shape[0] == 4 else 1).astype(np.uint8)
        D, F_per, W, hw = 200, 8, 221, 110
        x = np.arange(-hw, hw + 1)
        sq_list, md_list, pn_list, did_list = [], [], [], []
        for d in range(D):
            base_sq = rng.integers(0, 4, size=W, dtype=np.uint8)
            mode = 0 if d < 50 else (1 if d < 100 else 2)
            if mode == 0:
                base_sq[hw - 62 : hw - 62 + len(ctcf_seq)] = ctcf_seq
                is_op = (x < -36) | (x > 74)  # Left arm peeled, both linkers open!
            elif mode == 1:
                base_sq[hw + 45 : hw + 45 + len(ctcf_seq)] = ctcf_seq
                is_op = (x < -74) | (x > 36)  # Right arm peeled, both linkers open!
            else:
                is_op = np.abs(x) > 74        # Canonical full octamer
            sq_d = np.tile(base_sq, (F_per, 1))
            k5, v5 = kmer_indices_from_seq_u8(sq_d, k=5)
            pe = np.where(is_op[None, :], p_op[np.maximum(k5, 0)], p_pr[np.maximum(k5, 0)])
            md_d = np.where(v5 & (rng.random((F_per, W)) < pe), 240, 0).astype(np.uint8)
            sq_list.append(sq_d)
            md_list.append(md_d)
            pn_list.append(np.tile((~is_op).astype(np.float32), (F_per, 1)))
            did_list.append(np.full(F_per, d, dtype=np.int32))

        pheno = compute_dyad_single_molecule_phenotypes(
            np.concatenate(sq_list, 0), np.concatenate(md_list, 0), np.concatenate(pn_list, 0), np.concatenate(did_list, 0), hsmm,
        )
        res = scan_motifs_on_nucleosome_phenotypes(pheno, hit_pval=2e-3, min_bracketed=2)
        ctcf_row = next(r for r in res["rows"] if r["tf"] == "CTCF")
        self.assertGreater(ctcf_row["peel_arm_log2"], 1.5)
        self.assertGreater(ctcf_row["r_arm_peel_gc_ctrl"], 0.45)

    def test_2state_kmer_mask_miner_rc_and_static_vs_moving_vs_chromatin_binders(self):
        from fiberseq_hsmm import FiberSeqHSMM
        from fiberseq_kmer_bg import kmer5_name, kmer_indices_from_seq_u8
        from fiberseq_mask_miner import decode_2state_kmer_masks, mine_locus_protection_masks

        rng = np.random.default_rng(2026)
        gc_c = np.array(
            [sum(ch in ("C", "G") for ch in (kmer5_name(i)[:2] + kmer5_name(i)[3:])) for i in range(256)],
            dtype=np.float64,
        )
        p_op = np.array([0.01, 0.12, 0.35, 0.58, 0.78])[gc_c.astype(int)]
        p_pr = p_op * 0.012
        hsmm = FiberSeqHSMM(
            p5_open=p_op,
            p5_prot=p_pr,
            dur_N=np.where((np.arange(206) >= 85) & (np.arange(206) <= 205), 1.0 / 121.0, 0.0),
            dur_F=np.where((np.arange(61) >= 10) & (np.arange(61) <= 60), 1.0 / 51.0, 0.0),
        )

        # 1. Exact [0..L-1] RC equivariance of 2-state zero-length-bias C99 Viterbi
        L = 1024
        sq_r = rng.integers(0, 4, size=(4, L), dtype=np.uint8)
        md_r = (rng.random((4, L)) < 0.25).astype(np.uint8) * 240
        df = decode_2state_kmer_masks(sq_r, md_r, hsmm, switch_pen=3.5, threads=2)
        dr = decode_2state_kmer_masks((3 - sq_r[:, ::-1]).astype(np.uint8), md_r[:, ::-1].copy(), hsmm, switch_pen=3.5, threads=2)
        self.assertTrue(np.array_equal(df["state"][:, ::-1], dr["state"]))

        # 2. Plant 4 distinct physical classes across 3 synthetic loci (M=30 fibers/locus):
        #    Locus 0 (Active Open + Static 32-bp TF at 500..532 on 70% of fibers)
        #    Locus 1 (Expressed Gene Body: open DNA + Moving 40-bp Pol II at RANDOM positions on 50% of fibers!)
        #    Locus 2 (Heterochromatin: 185-bp H1 chromatosome at 150..335 + 340-bp HP1 clamp at 520..860)
        M = 30
        sq_l, md_l, sls = [], [], []
        for li in range(3):
            # Use GC-balanced sequence so k-mer signal is crisp
            base_sq = rng.integers(0, 4, size=L, dtype=np.uint8)
            sq_d = np.tile(base_sq, (M, 1))
            k5, v5 = kmer_indices_from_seq_u8(sq_d, k=5)
            prot = np.zeros((M, L), dtype=bool)
            if li == 0:
                prot[:21, 500:532] = True  # Static 32-bp TF!
            elif li == 1:
                for f in range(15):
                    p0 = int(rng.integers(140, 820))
                    prot[f, p0 : p0 + 40] = True  # Moving 40-bp Pol II!
            else:
                prot[:, 150:335] = True  # 185-bp H1 chromatosome
                prot[:, 520:860] = True  # 340-bp HP1 dinucleosome clamp
            pe = np.where(prot, p_pr[np.maximum(k5, 0)], p_op[np.maximum(k5, 0)])
            md_d = np.where(v5 & (rng.random((M, L)) < pe), 240, 0).astype(np.uint8)
            sq_l.append(sq_d); md_l.append(md_d)
            sls.append((li * M, (li + 1) * M))

        res = mine_locus_protection_masks(
            np.concatenate(sq_l, 0), np.concatenate(md_l, 0), sls, hsmm,
            switch_pen=3.5, min_s_prot=6.5, min_exp_open=2.5, threads=2, simulate_null=True,
        )
        # Locus 0 recovers Static Small TF (~32 bp)
        l0_stat = (res["locus_idx"] == 0) & res["static_small_flag"]
        self.assertGreater(int(l0_stat.sum()), 10)
        self.assertLess(abs(float(np.median(res["width"][l0_stat])) - 32.0), 10.0)
        # Locus 1 recovers Moving 40-bp Pol II with massive excess over dose-matched 7-mer null!
        l1_mov = (res["locus_idx"] == 1) & res["moving_flag"]
        self.assertGreater(int(l1_mov.sum()), 8)
        self.assertLess(abs(float(np.median(res["width"][l1_mov])) - 40.0), 12.0)
        self.assertGreater(int(l1_mov.sum()), 3 * max(int((res["null_moving_widths"] >= 25).sum()), 1))
        # Locus 2 recovers H1 chromatosome (~185 bp) and HP1 clamp (~340 bp)!
        l2_w = res["width"][res["locus_idx"] == 2]
        self.assertGreater(int(((l2_w >= 165) & (l2_w <= 210)).sum()), 15)
        self.assertGreater(int(((l2_w >= 300) & (l2_w <= 380)).sum()), 15)


if __name__ == "__main__":
    unittest.main()

