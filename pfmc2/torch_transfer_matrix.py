"""
Differentiable PyTorch O(L) 1D Transfer-Matrix Statistical Mechanics Layer
with Exact Implicit Differentiation through the Finite-Reservoir Solver.

Provides:
  1. `torch_exact_transfer_matrix(h, J)`:
     Exact bounded-frontier 1D forward-backward log-sum-exp partition function
     and marginal occupancies P(s_i = 1), 100% differentiable w.r.t. both
     site affinities `h` and pairwise 3D steric/cooperative energies `J`.
  2. `torch_finite_reservoir_occupancy(base_h, J, target_bound, ns_floor)`:
     Exact finite-reservoir chemical-potential solver (bisection in forward,
     exact 1-step Implicit Function Theorem adjoint in backward — zero unrolling)
     differentiable w.r.t. `base_h`, `J`, and `target_bound`.
  3. `TransferMatrixOccupancyLayer(nn.Module)`:
     Drop-in differentiable PyTorch module for TFin3D / self-abstracting-networks.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


def _safe_logsumexp(a: torch.Tensor, dim: int) -> torch.Tensor:
    """Autograd-safe logsumexp that handles all-(-inf) slices without NaN gradients."""
    m, _ = torch.max(a, dim=dim, keepdim=True)
    finite = torch.isfinite(m)
    m_safe = torch.where(finite, m, torch.zeros_like(m))
    # Replace -inf entries with 0 contribution cleanly
    shifted = torch.where(torch.isfinite(a), a - m_safe, torch.full_like(a, -1e9))
    exp_a = torch.where(torch.isfinite(a), torch.exp(shifted), torch.zeros_like(a))
    s = torch.sum(exp_a, dim=dim, keepdim=True)
    s_safe = torch.where(s > 0.0, s, torch.ones_like(s))
    out = torch.where(finite & (s > 0.0), m_safe + torch.log(s_safe), torch.full_like(m, -float("inf")))
    return out.squeeze(dim)


def _safe_logaddexp(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _safe_logsumexp(torch.stack([a, b], dim=0), dim=0)


def _build_frontiers_np(K: int, J_np: np.ndarray) -> List[List[int]]:
    frontiers: List[List[int]] = [[] for _ in range(K + 1)]
    for i in range(1, K):
        active = [j for j in range(i) if np.any(J_np[j, i:] != 0.0)]
        frontiers[i] = active
    return frontiers


def _project_mask_np(src_vars: Sequence[int], dst_vars: Sequence[int]) -> np.ndarray:
    n_src = len(src_vars)
    src_pos = {v: b for b, v in enumerate(src_vars)}
    states = np.arange(1 << n_src, dtype=np.int64)
    proj = np.zeros(1 << n_src, dtype=np.int64)
    for dst_b, v in enumerate(dst_vars):
        proj |= ((states >> src_pos[v]) & 1) << dst_b
    return proj


def torch_exact_transfer_matrix(
    h: torch.Tensor,
    J: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact differentiable 1D transfer-matrix statistical mechanics.

    Args:
        h: [K] tensor of site log-affinities (-Delta G_i / RT + mu).
        J: [K, K] tensor of pairwise energies (strictly upper triangular part used;
           0.0 means non-interacting, -inf or <= -1e9 means hard 3D steric clash).

    Returns:
        log_z: scalar tensor log(Z)
        marginals: [K] tensor of exact marginal occupancies P(s_i = 1)
    """
    K = h.shape[0]
    device = h.device
    dtype = h.dtype
    if K == 0:
        return torch.zeros((), device=device, dtype=dtype), torch.zeros(0, device=device, dtype=dtype)

    J_np = np.triu(J.detach().cpu().numpy(), k=1)
    frontiers = _build_frontiers_np(K, J_np)

    # Precompute topology masks (non-differentiable graph structure)
    step_phi: List[torch.Tensor] = []
    step_proj_groups: List[List[torch.Tensor]] = []
    step_proj_idx: List[torch.Tensor] = []
    alpha: List[torch.Tensor] = [None] * (K + 1)  # type: ignore[list-item]
    alpha[0] = torch.zeros(1, device=device, dtype=dtype)

    for i in range(K):
        A_i = frontiers[i]
        A_next = frontiers[i + 1]
        n_ai = len(A_i)
        n_states_ai = 1 << n_ai
        states_ai = np.arange(n_states_ai, dtype=np.int64)

        phi_1 = h[i].expand(n_states_ai).clone()
        for b, j in enumerate(A_i):
            w_val = J_np[j, i]
            if w_val != 0.0:
                bit_mask = torch.from_numpy(((states_ai >> b) & 1) == 1).to(device)
                if np.isneginf(w_val) or w_val <= -1e9:
                    phi_1 = torch.where(bit_mask, torch.full_like(phi_1, -float("inf")), phi_1)
                else:
                    phi_1 = phi_1 + J[j, i] * bit_mask.to(dtype)

        phi_joint = torch.cat([torch.zeros(n_states_ai, device=device, dtype=dtype), phi_1], dim=0)
        step_phi.append(phi_joint)

        U_i = A_i + [i]
        proj_np = _project_mask_np(U_i, A_next)
        proj_t = torch.from_numpy(proj_np).to(device)
        step_proj_idx.append(proj_t)

        n_next = 1 << len(A_next)
        msg_in = torch.cat([alpha[i], alpha[i]], dim=0) + phi_joint
        groups: List[torch.Tensor] = []
        out_elems: List[torch.Tensor] = []
        for dst in range(n_next):
            idx_dst = torch.from_numpy(np.where(proj_np == dst)[0]).to(device)
            groups.append(idx_dst)
            if idx_dst.numel() > 0:
                out_elems.append(_safe_logsumexp(msg_in.index_select(0, idx_dst), dim=0))
            else:
                out_elems.append(torch.tensor(-float("inf"), device=device, dtype=dtype))
        step_proj_groups.append(groups)
        alpha[i + 1] = torch.stack(out_elems, dim=0)

    log_z = alpha[K][0]

    # Backward pass (autograd-clean, no in-place writes on differentiated tensors)
    beta: List[torch.Tensor] = [None] * (K + 1)  # type: ignore[list-item]
    beta[K] = torch.zeros(1, device=device, dtype=dtype)
    marg_list: List[torch.Tensor] = [None] * K  # type: ignore[list-item]

    for i in range(K - 1, -1, -1):
        n_states_ai = 1 << len(frontiers[i])
        phi_joint = step_phi[i]
        proj_t = step_proj_idx[i]

        beta_next_exp = beta[i + 1].index_select(0, proj_t)
        log_joint = torch.cat([alpha[i], alpha[i]], dim=0) + phi_joint + beta_next_exp - log_z

        log_p1 = _safe_logsumexp(log_joint[n_states_ai:], dim=0)
        marg_list[i] = torch.where(torch.isfinite(log_p1), torch.exp(log_p1), torch.zeros_like(log_p1))

        b0 = phi_joint[:n_states_ai] + beta_next_exp[:n_states_ai]
        b1 = phi_joint[n_states_ai:] + beta_next_exp[n_states_ai:]
        beta[i] = _safe_logaddexp(b0, b1)

    marginals = torch.stack(marg_list, dim=0)
    return log_z, marginals


class _FiniteReservoirFn(torch.autograd.Function):
    """
    Exact finite-reservoir solver with 1-step Implicit Function Theorem adjoint:
        F(mu; base_h, J, target) = sum_i p_i(base_h + mu, J) + ns_floor * exp(mu) - target = 0
    """

    @staticmethod
    def forward(ctx, base_h: torch.Tensor, J: torch.Tensor, target_bound: torch.Tensor, ns_floor: float):
        # Solve F(mu) = 0 with bisection in no-grad mode to machine precision
        lo, hi = -40.0, 40.0
        target_val = float(target_bound.item())
        with torch.no_grad():
            for _ in range(90):
                mid = 0.5 * (lo + hi)
                _, p = torch_exact_transfer_matrix(base_h + mid, J)
                total = float(p.sum().item()) + ns_floor * math.exp(mid)
                if abs(total - target_val) < 1e-13:
                    break
                if total < target_val:
                    lo = mid
                else:
                    hi = mid
            mu_star = torch.tensor(0.5 * (lo + hi), device=base_h.device, dtype=base_h.dtype)
            _, p_star = torch_exact_transfer_matrix(base_h + mu_star, J)

        ctx.save_for_backward(base_h, J, mu_star)
        ctx.ns_floor = ns_floor
        return p_star, mu_star

    @staticmethod
    def backward(ctx, grad_p: torch.Tensor, grad_mu: torch.Tensor):
        base_h, J, mu_star = ctx.saved_tensors
        ns_floor: float = ctx.ns_floor

        # Single differentiable evaluation at the converged fixed point mu_star
        with torch.enable_grad():
            h_req = base_h.detach().requires_grad_(True)
            J_req = J.detach().requires_grad_(True)
            mu_req = mu_star.detach().requires_grad_(True)
            _, p = torch_exact_transfer_matrix(h_req + mu_req, J_req)
            F = p.sum() + ns_floor * torch.exp(mu_req)

            # dF/dmu > 0 (strictly positive by convexity of log Z + ns_floor * exp(mu))
            (dF_dmu,) = torch.autograd.grad(F, (mu_req,), retain_graph=True)
            # Upstream sensitivity w.r.t. mu: v = grad_p^T (dp/dmu) + grad_mu
            (dp_dmu_dot_gp,) = torch.autograd.grad(p, (mu_req,), grad_outputs=grad_p, retain_graph=True)
            v = dp_dmu_dot_gp + grad_mu

            # Implicit Function Theorem:
            # dL/dtheta = grad_p^T (dp/dtheta) - (v / dF_dmu) * (dF/dtheta)
            #           = (grad_p - (v / dF_dmu) * 1)^T (dp/dtheta)
            # dL/dtarget = + v / dF_dmu
            lam = v / dF_dmu
            g_eff = grad_p - lam
            grad_h, grad_J = torch.autograd.grad(p, (h_req, J_req), grad_outputs=g_eff)

        return grad_h, grad_J, lam, None


def torch_finite_reservoir_occupancy(
    base_h: torch.Tensor,
    J: torch.Tensor,
    target_bound: torch.Tensor,
    ns_floor: float = 1e-3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable finite-reservoir occupancy (returns `(marginals, mu_star)`)."""
    return _FiniteReservoirFn.apply(base_h, J, target_bound, ns_floor)


class TransferMatrixOccupancyLayer(nn.Module):
    """
    Drop-in differentiable 1D transfer-matrix occupancy layer for TFin3D and
    self-abstracting-networks. Supports both grand-canonical (fixed mu) and
    finite-reservoir (exact implicit-diff mu) modes.
    """

    def __init__(self, finite_reservoir: bool = False, ns_floor: float = 1e-3):
        super().__init__()
        self.finite_reservoir = finite_reservoir
        self.ns_floor = ns_floor

    def forward(
        self,
        h: torch.Tensor,
        J: torch.Tensor,
        target_bound: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.finite_reservoir:
            if target_bound is None:
                raise ValueError("target_bound is required when finite_reservoir=True")
            return torch_finite_reservoir_occupancy(h, J, target_bound, self.ns_floor)
        log_z, p = torch_exact_transfer_matrix(h, J)
        return p, log_z
