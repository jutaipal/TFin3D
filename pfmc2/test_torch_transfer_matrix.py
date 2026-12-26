"""
Autograd gradcheck and exactness tests for pfmc2/torch_transfer_matrix.py.
Verifies:
  1. Exact match (< 1e-12) between PyTorch transfer-matrix and NumPy brute-force 2^K.
  2. `torch.autograd.gradcheck` on `torch_exact_transfer_matrix(h, J)` w.r.t. BOTH `h` and `J`
     (including windows with hard `-inf` 3D steric clashes).
  3. `torch.autograd.gradcheck` on `torch_finite_reservoir_occupancy(base_h, J, target_bound)`
     verifying the 1-step Implicit Function Theorem adjoint w.r.t. `base_h`, `J`, and `target_bound`.
"""

import unittest
import numpy as np
import torch

from transfer_matrix_statmech import exact_bruteforce_boltzmann
from torch_transfer_matrix import (
    TransferMatrixOccupancyLayer,
    torch_exact_transfer_matrix,
    torch_finite_reservoir_occupancy,
)


def _make_soft_and_clash_J(K: int, seed: int = 0, include_hard_clash: bool = True):
    rng = np.random.default_rng(seed)
    h = rng.normal(0.3, 1.0, size=K)
    J = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        for j in range(i + 1, min(K, i + 4)):
            r = rng.random()
            if include_hard_clash and r < 0.25:
                J[i, j] = -np.inf
            elif r < 0.6:
                J[i, j] = rng.uniform(-2.0, -0.3)
            elif r < 0.9:
                J[i, j] = rng.uniform(0.3, 1.8)
    return h, J


class TestTorchTransferMatrix(unittest.TestCase):
    def test_exact_match_vs_bruteforce_with_clashes(self):
        h_np, J_np = _make_soft_and_clash_J(K=10, seed=42, include_hard_clash=True)
        bf = exact_bruteforce_boltzmann(h_np, J_np)
        h_t = torch.tensor(h_np, dtype=torch.float64, requires_grad=True)
        J_t = torch.tensor(J_np, dtype=torch.float64)
        log_z, p = torch_exact_transfer_matrix(h_t, J_t)

        self.assertAlmostEqual(float(log_z.item()), bf.log_z, places=11)
        np.testing.assert_allclose(p.detach().numpy(), bf.marginals, atol=1e-12, rtol=1e-12)

        # Also check first derivative d(log Z)/dh == marginals
        (grad_h,) = torch.autograd.grad(log_z, (h_t,))
        np.testing.assert_allclose(grad_h.detach().numpy(), bf.marginals, atol=1e-12, rtol=1e-12)

    def test_gradcheck_grand_canonical_h_and_J(self):
        # Soft interactions (all finite) for full gradcheck w.r.t. both h and J
        h_np, J_np = _make_soft_and_clash_J(K=6, seed=1, include_hard_clash=False)
        h_t = torch.tensor(h_np, dtype=torch.float64, requires_grad=True)
        # Parameterise only the nonzero upper-triangular entries so zero-sparsity pattern stays fixed
        nz_i, nz_j = np.where(np.triu(J_np, k=1) != 0.0)
        j_vals = torch.tensor(J_np[nz_i, nz_j], dtype=torch.float64, requires_grad=True)

        def fn(h_in, j_in):
            J_full = torch.zeros((6, 6), dtype=torch.float64)
            J_full[nz_i, nz_j] = j_in
            log_z, p = torch_exact_transfer_matrix(h_in, J_full)
            return torch.cat([log_z.unsqueeze(0), p])

        self.assertTrue(torch.autograd.gradcheck(fn, (h_t, j_vals), eps=1e-6, atol=1e-5))

    def test_gradcheck_with_hard_clashes_w_r_t_h(self):
        h_np, J_np = _make_soft_and_clash_J(K=7, seed=3, include_hard_clash=True)
        h_t = torch.tensor(h_np, dtype=torch.float64, requires_grad=True)
        J_t = torch.tensor(J_np, dtype=torch.float64)

        def fn(h_in):
            _, p = torch_exact_transfer_matrix(h_in, J_t)
            return p

        self.assertTrue(torch.autograd.gradcheck(fn, (h_t,), eps=1e-6, atol=1e-5))

    def test_gradcheck_implicit_finite_reservoir(self):
        h_np, J_np = _make_soft_and_clash_J(K=6, seed=2, include_hard_clash=False)
        h_t = torch.tensor(h_np, dtype=torch.float64, requires_grad=True)
        nz_i, nz_j = np.where(np.triu(J_np, k=1) != 0.0)
        j_vals = torch.tensor(J_np[nz_i, nz_j], dtype=torch.float64, requires_grad=True)
        target = torch.tensor(2.3, dtype=torch.float64, requires_grad=True)

        def fn(h_in, j_in, tgt_in):
            J_full = torch.zeros((6, 6), dtype=torch.float64)
            J_full[nz_i, nz_j] = j_in
            p, mu = torch_finite_reservoir_occupancy(h_in, J_full, tgt_in, ns_floor=1e-2)
            return torch.cat([p, mu.unsqueeze(0)])

        self.assertTrue(torch.autograd.gradcheck(fn, (h_t, j_vals, target), eps=1e-6, atol=1e-5))

    def test_module_wrapper(self):
        h_np, J_np = _make_soft_and_clash_J(K=6, seed=5, include_hard_clash=True)
        layer = TransferMatrixOccupancyLayer(finite_reservoir=True, ns_floor=1e-2)
        h_t = torch.tensor(h_np, dtype=torch.float64, requires_grad=True)
        J_t = torch.tensor(J_np, dtype=torch.float64)
        tgt = torch.tensor(1.8, dtype=torch.float64, requires_grad=True)
        p, mu = layer(h_t, J_t, target_bound=tgt)
        loss = (p ** 2).sum() + 0.1 * mu
        loss.backward()
        self.assertIsNotNone(h_t.grad)
        self.assertIsNotNone(tgt.grad)
        self.assertTrue(torch.all(torch.isfinite(h_t.grad)))


if __name__ == "__main__":
    unittest.main()
