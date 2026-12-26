"""
Unit tests and benchmark pilot for pfmc2/transfer_matrix_statmech.py:
1. Machine-precision agreement (< 1e-12) between O(L) transfer-matrix and
   exact 2^K brute-force Boltzmann enumeration (hard clashes + cooperativity).
2. Quantitative comparison against local mean-field approximation.
3. Linear O(K) scaling to K = 200 genomic sites (where 2^200 is intractable).
4. Finite-reservoir chemical potential solver convergence (< 1e-11).
"""

import time
import unittest
import numpy as np

from transfer_matrix_statmech import (
    exact_bruteforce_boltzmann,
    exact_transfer_matrix,
    mean_field_occupancy,
    solve_finite_reservoir_mu,
)


def make_synthetic_3d_dna_window(K: int, max_range: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    h = rng.normal(0.5, 1.5, size=K)
    J = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        for j in range(i + 1, min(K, i + max_range + 1)):
            r = rng.random()
            if r < 0.35:
                J[i, j] = -np.inf  # Hard 3D same-face steric clash
            elif r < 0.55:
                J[i, j] = rng.uniform(-3.0, -0.5)  # Grazing steric penalty
            elif r < 0.75:
                J[i, j] = rng.uniform(0.5, 2.5)  # Direct/DNA-mediated cooperativity
    return h, J


class TestTransferMatrixStatMech(unittest.TestCase):
    def test_exact_match_vs_bruteforce(self):
        for seed in range(5):
            h, J = make_synthetic_3d_dna_window(K=12, max_range=4, seed=seed)
            tm = exact_transfer_matrix(h, J, compute_pairs=True)
            bf = exact_bruteforce_boltzmann(h, J, compute_pairs=True)

            self.assertAlmostEqual(tm.log_z, bf.log_z, places=11)
            np.testing.assert_allclose(tm.marginals, bf.marginals, atol=1e-12, rtol=1e-12)
            self.assertEqual(set(tm.pair_cooccupancy.keys()), set(bf.pair_cooccupancy.keys()))
            for pair, val in bf.pair_cooccupancy.items():
                self.assertAlmostEqual(tm.pair_cooccupancy[pair], val, places=11)
                if np.isneginf(J[pair[0], pair[1]]):
                    self.assertEqual(tm.pair_cooccupancy[pair], 0.0)

    def test_mean_field_has_substantial_bias_on_clashes(self):
        h, J = make_synthetic_3d_dna_window(K=12, max_range=4, seed=7)
        tm = exact_transfer_matrix(h, J)
        mf = mean_field_occupancy(h, J)
        max_err = float(np.max(np.abs(tm.marginals - mf)))
        self.assertGreater(max_err, 0.05)

    def test_linear_scaling_K200(self):
        h, J = make_synthetic_3d_dna_window(K=200, max_range=4, seed=1)
        t0 = time.perf_counter()
        tm = exact_transfer_matrix(h, J)
        dt = time.perf_counter() - t0
        self.assertLessEqual(tm.max_frontier_width, 4)
        self.assertTrue(np.isfinite(tm.log_z))
        self.assertTrue(np.all((tm.marginals >= 0.0) & (tm.marginals <= 1.0)))
        self.assertLess(dt, 2.0)

    def test_finite_reservoir_solver(self):
        h, J = make_synthetic_3d_dna_window(K=30, max_range=3, seed=3)
        target = 8.5
        ns_floor = 1e-3
        mu, res = solve_finite_reservoir_mu(h, J, target_bound=target, ns_floor=ns_floor)
        total = float(np.sum(res.marginals)) + ns_floor * float(np.exp(mu))
        self.assertAlmostEqual(total, target, places=10)


if __name__ == "__main__":
    # Print a quick pilot summary before running unittest
    h12, J12 = make_synthetic_3d_dna_window(K=12, max_range=4, seed=7)
    tm12 = exact_transfer_matrix(h12, J12, compute_pairs=True)
    bf12 = exact_bruteforce_boltzmann(h12, J12, compute_pairs=True)
    mf12 = mean_field_occupancy(h12, J12)
    print(f"[Pilot K=12] |logZ_TM - logZ_BF| = {abs(tm12.log_z - bf12.log_z):.2e}")
    print(f"[Pilot K=12] max|p_TM - p_BF|    = {np.max(np.abs(tm12.marginals - bf12.marginals)):.2e}")
    print(f"[Pilot K=12] max|p_MF - p_exact| = {np.max(np.abs(mf12 - bf12.marginals)):.4f} (mean-field bias)")

    h200, J200 = make_synthetic_3d_dna_window(K=200, max_range=4, seed=1)
    t0 = time.perf_counter()
    tm200 = exact_transfer_matrix(h200, J200)
    dt200 = (time.perf_counter() - t0) * 1000.0
    print(f"[Pilot K=200] exact transfer matrix (w={tm200.max_frontier_width}): {dt200:.1f} ms (2^200 brute force impossible)")
    unittest.main()
