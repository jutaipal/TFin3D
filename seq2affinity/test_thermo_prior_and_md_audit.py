#!/usr/bin/env python3
"""Unit tests for thermodynamically sign-constrained 3D priors and MD saturation/convergence audit."""
from __future__ import annotations

import unittest

import numpy as np
import torch
from scipy.stats import spearmanr

from md_saturation_and_convergence_audit import (
    build_nested_complex_subsamples,
    diagnose_md_bottleneck,
    evaluate_convergence_horizons,
    split_half_reliability,
    summarize_saturation_curve,
)
from thread1_3d_v4_prior import DEFAULT_PHYS_SIGNS, Hybrid3DPhysicsADM, PHYS_CHANNELS
from thread1_protein_to_adm import pairwise_rank_and_mse_loss


class TestSignConstrainedThermoPriorAndMDAudit(unittest.TestCase):
    def test_sign_constrained_prior_prevents_collinear_sign_flip_on_causal_mutants(self):
        """Reproduces the K50/Q50 collinearity trap where unconstrained w_phys flips gist_TdS
        positive (+w) and inverts causal paralog-swap predictions, while sign-constrained w_phys
        preserves thermodynamic signs and recovers strong positive causal mutant shifts."""
        rng = np.random.default_rng(123)
        n_train_tfs = 30
        n_kmers = 64

        # Synthetic 8-mer mono features (n_kmers, 32)
        X_dna = np.zeros((n_kmers, 32), dtype=np.float32)
        for i in range(n_kmers):
            for pos in range(8):
                X_dna[i, pos * 4 + int(rng.integers(0, 4))] = 1.0
        X_dna_t = torch.from_numpy(X_dna)

        # Build 6-channel 3D prior tensor (n_train_tfs, 32, 6):
        # Channel 0 (d_logp_id) and channel 5 (gist_TdS_total) are strongly positively correlated
        # on the training family (mimicking K50/Q50 collinearity), while true binding energy is
        # +1.2 * d_logp_id + 0.5 * decoy + 0.4 * d_chi - 0.6 * gist_dH - 0.8 * gist_TdS,
        # PLUS a family-level confounder aligned with +gist_TdS in training only!
        P_tr = rng.normal(0.0, 1.0, size=(n_train_tfs, 32, 6)).astype(np.float32)
        # Inject strong collinearity + confounding in training subfamilies
        confounder = rng.normal(0.0, 1.0, size=(n_train_tfs, 32)).astype(np.float32)
        P_tr[:, :, 5] = 0.85 * P_tr[:, :, 0] + 0.50 * confounder  # collinear + confounded gist_TdS!
        P_tr[:, :, 1] = 0.70 * P_tr[:, :, 0] - 0.60 * confounder  # confounded decoy_score!

        # Training targets: strong +confounder creates spurious positive correlation with +gist_TdS
        # and spurious negative correlation with decoy_score on training subfamilies
        true_w = np.array([0.8, 0.5, 0.4, 0.0, -0.5, -0.9], dtype=np.float32)
        Y_tr = []
        for i in range(n_train_tfs):
            tab = (P_tr[i] * true_w[None, :]).sum(axis=-1) + 2.2 * confounder[i]
            y = X_dna @ tab + rng.normal(0.0, 0.1, size=n_kmers).astype(np.float32)
            Y_tr.append(torch.from_numpy(y))

        # Causal paralog-swap test (like BARHL2 swaps): confounder cancels out (zero delta),
        # and causal shift is driven purely by true thermodynamic delta (especially -gist_TdS & +decoy)!
        P_wt = rng.normal(0.0, 1.0, size=(1, 32, 6)).astype(np.float32)
        P_mut = P_wt.copy()
        P_mut[:, :, 5] += rng.normal(0.0, 1.5, size=(1, 32)).astype(np.float32)
        P_mut[:, :, 1] += rng.normal(0.0, 1.2, size=(1, 32)).astype(np.float32)
        true_delta_tab = ((P_mut[0] - P_wt[0]) * true_w[None, :]).sum(axis=-1)
        true_mut_shift = X_dna @ true_delta_tab

        X_dummy = torch.zeros((n_train_tfs, 10), dtype=torch.float32)
        P_tr_t = torch.from_numpy(P_tr)

        def _fit(sign_constrained: bool):
            torch.manual_seed(42)
            m = Hybrid3DPhysicsADM(
                d_in=10,
                use_adm=False,
                use_3d_prior=True,
                pure_prior_only=True,
                sign_constrained_phys=sign_constrained,
            )
            opt = torch.optim.AdamW(m.parameters(), lr=5e-2, weight_decay=1e-3)
            for _ in range(120):
                opt.zero_grad()
                tabs = m.predict_tables(X_dummy, P_tr_t)
                loss = sum(pairwise_rank_and_mse_loss(X_dna_t @ tabs[i], Y_tr[i]) for i in range(n_train_tfs)) / n_train_tfs
                loss.backward()
                opt.step()
            with torch.no_grad():
                w_eff = m.effective_w_phys().numpy()
                t_wt = m.predict_tables(torch.zeros((1, 10)), torch.from_numpy(P_wt))[0]
                t_mut = m.predict_tables(torch.zeros((1, 10)), torch.from_numpy(P_mut))[0]
                pred_shift = (X_dna_t @ (t_mut - t_wt)).numpy()
            rho = float(spearmanr(pred_shift, true_mut_shift).statistic)
            return w_eff, rho

        w_free, rho_free = _fit(False)
        w_signed, rho_signed = _fit(True)

        # Unconstrained model falls into the collinearity trap (flips gist_TdS positive -> negative mutant rho)
        self.assertGreater(w_free[5], 0.0, f"Expected unconstrained gist_TdS sign flip: {w_free}")
        self.assertLess(rho_free, 0.0, f"Expected unconstrained causal mutant flip, got rho={rho_free}")

        # Sign-constrained model strictly enforces all physical signs and recovers positive causal mutant shifts!
        for idx, (sgn, cname) in enumerate(zip(DEFAULT_PHYS_SIGNS, PHYS_CHANNELS)):
            if sgn > 0:
                self.assertGreaterEqual(w_signed[idx], 0.0, f"{cname} violated >=0: {w_signed[idx]}")
            elif sgn < 0:
                self.assertLessEqual(w_signed[idx], 0.0, f"{cname} violated <=0: {w_signed[idx]}")
        self.assertGreater(rho_signed, 0.70, f"Expected strong positive causal mutant rho, got {rho_signed}")

    def test_split_half_reliability_and_bottleneck_diagnosis(self):
        rng = np.random.default_rng(7)
        true_field = rng.normal(0.0, 1.0, size=(24, 24, 24))
        mask = rng.random(size=(24, 24, 24)) > 0.3

        # Noisy 120 ps halves vs well-converged 5 ns halves
        h1_120 = true_field + rng.normal(0.0, 1.9, size=true_field.shape)
        h2_120 = true_field + rng.normal(0.0, 1.9, size=true_field.shape)
        h1_5ns = true_field + rng.normal(0.0, 0.25, size=true_field.shape)
        h2_5ns = true_field + rng.normal(0.0, 0.25, size=true_field.shape)

        res_noisy = evaluate_convergence_horizons(
            {"120ps": (h1_120, h2_120, mask), "5ns": (h1_5ns, h2_5ns, mask)},
            student_r_ref=0.58,
            short_horizon_key="120ps",
        )
        self.assertLess(res_noisy["horizons"]["120ps"]["r_split_half"], 0.35)
        self.assertGreater(res_noisy["horizons"]["5ns"]["r_split_half"], 0.90)
        self.assertEqual(res_noisy["diagnosis"]["verdict"], "TRAJECTORY_LENGTH_LIMITED")

        # When 120 ps is already clean (ceiling > 0.95) but student is at 0.46 -> representation-limited
        diag_repr = diagnose_md_bottleneck(
            split_half_reliability(h1_5ns, h2_5ns, mask)["student_noise_ceiling"],
            student_r=0.46,
        )
        self.assertEqual(diag_repr["verdict"], "REPRESENTATION_OR_DIVERSITY_LIMITED")

    def test_nested_complex_subsamples_zero_leakage_and_saturation_summary(self):
        # 100 complexes x 30 boxes each (bound + unbound)
        cids = [f"C{i:03d}" for i in range(100) for _ in range(30)]
        val_set = {f"C{i:03d}" for i in range(85, 100)}
        subs = build_nested_complex_subsamples(cids, val_complex_ids=val_set, seed=42)

        prev_tr = set()
        for frac in (0.25, 0.50, 0.75, 1.00):
            tr_c = {cids[i] for i in subs[frac]["train_idx"]}
            va_c = {cids[i] for i in subs[frac]["val_idx"]}
            self.assertEqual(len(tr_c & va_c), 0)
            self.assertEqual(va_c, val_set)
            self.assertTrue(prev_tr.issubset(tr_c))
            prev_tr = tr_c

        sat = summarize_saturation_curve(
            [
                {"fraction": 0.25, "r_log_g": 0.840},
                {"fraction": 0.50, "r_log_g": 0.875},
                {"fraction": 0.75, "r_log_g": 0.884},
                {"fraction": 1.00, "r_log_g": 0.886},
            ],
            metric_key="r_log_g",
        )
        self.assertTrue(sat["saturated"])
        self.assertAlmostEqual(sat["last_step_gain"], 0.002, places=4)


if __name__ == "__main__":
    unittest.main()
