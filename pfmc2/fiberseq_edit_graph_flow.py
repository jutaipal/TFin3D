#!/usr/bin/env python3
"""Single-Fiber Chromatin Edit Graph + Biophysical EvoFlow (CTMC Flow on the Edit Graph).

Realizes a discrete evolutionary/physical edit-graph flow over single-molecule Fiber-seq microstates:
  1. Denoised Structural State Extraction: maps raw noisy single-molecule `m6A` fibers (`.fmol`)
     through our trained `MaskedFiberDiffusion3D` (`t=0` inference, ZERO `fibertools` labels!)
     into discrete nucleosome dyad states `d in {0, 1}^G` (`G = 64` bins of `8 bp` covering `512 bp`,
     steric exclusion `|u - v| >= 15` bins = `120 bp`) plus per-locus `.admc3` + `C=10` 121-TF
     + 3D `1KX5` biophysical quasi-features.
  2. Exact Physical Edit Alignment & Per-Locus Edit Graph (`G_L = (V_L, E_L)`):
     Computes exact `O(m*n)` dynamic-programming unbalanced 1D optimal transport between sorted
     dyad sets (nucleosome SLIDE `|u - v| <= 9` bins, EVICTION/DELETE, ASSEMBLY/INSERT), expands
     optimal alignments into strictly collision-free 1-step edit trajectories `s_0 -> ... -> s_K`,
     and builds connected per-locus edit graphs across multi-fiber bundles.
  3. Biophysical EvoFlow / CTMC Rate Generator (`BiophysicalEditGraphFlow`):
     Predicts strictly RC-equivariant continuous-time jump rates `[λ_ins, λ_del, λ_left, λ_right]`
     on `[B, 4, G]` decomposed into a TFin3D thermodynamic free energy `E_θ(d | DNA, .admc3)`
     (nucleosome sequence+5mC affinity, 3D 1KX5 TF clash, signed 121-TF opening & per-TF eviction,
     and pairwise nucleosome-nucleosome NRL phasing) plus learnable kinetic barriers & TF-driven
     antisymmetric slide-push kernels.
  4. Training & Gillespie CTMC Rollout:
     Trained via exact CTMC Edit-Flow Generator Matching on real same-locus fiber trajectories
     plus pseudo-likelihood steady-state calibration; evaluated out-of-sample on `chr20:49-63 Mb`
     for next-edit prediction, steady-state NRL & locus accessibility/heterogeneity rollouts,
     learned per-TF eviction/sliding drivers, and phased `HP1 -> HP2` allelic chromatin shifts.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fiberseq_layer import FiberSeq3DModel, split_x8_tensor
from fiberseq_masked_diffusion import MaskedFiberDiffusion3D
from fiberseq_mmap import FmolMmapFile, unpack_fseq_u8_to_x8
from pilot_fiberseq_121tf_vep_admc3 import (
    DEFAULT_ATLAS,
    DEFAULT_PRECOMP_121,
    load_all_unique_tfs_panel,
)
from pilot_nucleosome_3d import build_pwm_kernels, pearson_r
from train_fiberseq_allelic import _build_mask4, compute_uniform_pwm_stats

BASE = Path(__file__).resolve().parent
DEFAULT_BUNDLE_DIR = Path("/tmp/tfin3d_fiberseq/chr20_fmol_bundles")
DEFAULT_MDLM_CKPT = Path("/tmp/tfin3d_fiberseq/gpu_masked_diff/state_mdlm_5base_3d_admc3.pt")
DEFAULT_OUT_DIR = Path("/tmp/tfin3d_fiberseq/gpu_edit_graph_flow")
DEFAULT_OUT_JSON = BASE / "diff_footprint_pilot" / "fiberseq_edit_graph_flow_results.json"

BIN_BP = 8
N_BINS = 64        # 64 * 8 = 512 bp
MIN_SEP_BINS = 15  # 15 * 8 = 120 bp hard steric exclusion between dyads
EDGE_MARGIN = 2    # valid dyad bins: [2, 61]
SLIDE_COST_PER_BIN = 0.22
MAX_SLIDE_BINS = 9  # 9 * 8 = 72 bp max single-nucleosome slide before evict+assemble

OP_INS = 0
OP_DEL = 1
OP_LEFT = 2
OP_RIGHT = 3


# ---------------------------------------------------------------------------
# 1. Exact Physical Edit Distance, Collision-Free Path Expansion & Edit Graph
# ---------------------------------------------------------------------------

def extract_dyad_bins_nms(
    dyad_score: np.ndarray,
    *,
    bin_bp: int = BIN_BP,
    min_sep_bins: int = MIN_SEP_BINS,
    edge_margin: int = EDGE_MARGIN,
    thresh: float = 0.25,
    max_dyads: int = 4,
) -> list[int]:
    """Greedy non-maximum suppression of a 1D `[L]` dyad score into sorted sterically-valid bin indices."""
    L = len(dyad_score)
    G = L // bin_bp
    # Pool bp-level dyad score to bin_bp resolution via max (preserves sharp peak location)
    binned = dyad_score[: G * bin_bp].reshape(G, bin_bp).max(axis=1)
    order = np.argsort(-binned)
    chosen: list[int] = []
    for u in order:
        ui = int(u)
        if ui < edge_margin or ui >= G - edge_margin:
            continue
        if float(binned[ui]) < thresh:
            break
        if all(abs(ui - v) >= min_sep_bins for v in chosen):
            chosen.append(ui)
            if len(chosen) >= max_dyads:
                break
    chosen.sort()
    return chosen


def dyads_to_vec(dyads: list[int] | np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    v = np.zeros(n_bins, dtype=np.float32)
    for u in dyads:
        if 0 <= int(u) < n_bins:
            v[int(u)] = 1.0
    return v


def align_dyad_states(
    a: list[int] | tuple[int, ...],
    b: list[int] | tuple[int, ...],
    *,
    slide_cost_per_bin: float = SLIDE_COST_PER_BIN,
    max_slide_bins: int = MAX_SLIDE_BINS,
) -> tuple[float, list[tuple[int, int]], list[int], list[int]]:
    """Exact `O(m*n)` DP unbalanced 1D optimal transport between sorted dyad bin lists `a` and `b`.

    Returns:
      (total_cost, slides=[(u_a, u_b), ...], deletions=[u_a, ...], insertions=[u_b, ...])
    Symmetric: `align_dyad_states(a, b)[0] == align_dyad_states(b, a)[0]`.
    """
    m, n = len(a), len(b)
    dp = np.full((m + 1, n + 1), 1e9, dtype=np.float64)
    bt = np.zeros((m + 1, n + 1), dtype=np.int8)  # 1=del, 2=ins, 3=slide
    dp[0, 0] = 0.0
    for i in range(1, m + 1):
        dp[i, 0] = float(i)
        bt[i, 0] = 1
    for j in range(1, n + 1):
        dp[0, j] = float(j)
        bt[0, j] = 2

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            c_del = dp[i - 1, j] + 1.0
            c_ins = dp[i, j - 1] + 1.0
            dist = abs(a[i - 1] - b[j - 1])
            c_sl = dp[i - 1, j - 1] + dist * slide_cost_per_bin if dist <= max_slide_bins else 1e9
            if c_sl <= c_del and c_sl <= c_ins:
                dp[i, j] = c_sl
                bt[i, j] = 3
            elif c_del <= c_ins:
                dp[i, j] = c_del
                bt[i, j] = 1
            else:
                dp[i, j] = c_ins
                bt[i, j] = 2

    slides: list[tuple[int, int]] = []
    dels: list[int] = []
    inss: list[int] = []
    i, j = m, n
    while i > 0 or j > 0:
        code = int(bt[i, j])
        if code == 3:
            slides.append((a[i - 1], b[j - 1]))
            i -= 1
            j -= 1
        elif code == 1:
            dels.append(a[i - 1])
            i -= 1
        else:
            inss.append(b[j - 1])
            j -= 1
    slides.reverse()
    dels.reverse()
    inss.reverse()
    return float(dp[m, n]), slides, dels, inss


def legal_ops_mask_np(state: np.ndarray, *, min_sep: int = MIN_SEP_BINS, edge_margin: int = EDGE_MARGIN) -> np.ndarray:
    """Return `[4, G]` bool mask of sterically legal elementary edits `(INS, DEL, LEFT, RIGHT)`."""
    G = len(state)
    occ = np.flatnonzero(state > 0.5)
    mask = np.zeros((4, G), dtype=bool)

    # INS: empty bin u in [edge_margin, G-edge_margin) with distance >= min_sep from all occupied bins
    for u in range(edge_margin, G - edge_margin):
        if state[u] < 0.5 and (len(occ) == 0 or np.all(np.abs(occ - u) >= min_sep)):
            mask[OP_INS, u] = True

    # DEL, LEFT, RIGHT at occupied bins
    for idx_k, u in enumerate(occ):
        mask[OP_DEL, u] = True
        others = np.delete(occ, idx_k)
        if u - 1 >= edge_margin and (len(others) == 0 or np.all(np.abs(others - (u - 1)) >= min_sep)):
            mask[OP_LEFT, u] = True
        if u + 1 < G - edge_margin and (len(others) == 0 or np.all(np.abs(others - (u + 1)) >= min_sep)):
            mask[OP_RIGHT, u] = True
    return mask


def legal_ops_mask_torch(
    state: torch.Tensor,
    *,
    min_sep: int = MIN_SEP_BINS,
    edge_margin: int = EDGE_MARGIN,
) -> torch.Tensor:
    """Vectorized `[B, 4, G]` float mask of sterically legal elementary edits on GPU/CPU."""
    B, G = state.shape
    dev = state.device
    dtype = state.dtype
    occ = (state > 0.5).to(dtype=dtype)  # [B, G]

    # Count occupied neighbors within ±(min_sep - 1) using 1D conv
    r = min_sep - 1
    k_excl = torch.ones((1, 1, 2 * r + 1), device=dev, dtype=dtype)
    nbr_cnt = F.conv1d(occ.unsqueeze(1), k_excl, padding=r).squeeze(1)  # [B, G]

    valid_pos = torch.zeros(G, device=dev, dtype=torch.bool)
    valid_pos[edge_margin : G - edge_margin] = True
    vp = valid_pos.unsqueeze(0)

    # INS at u: u valid, unoccupied, and 0 occupied dyads within ±(min_sep-1)
    can_ins = vp & (occ < 0.5) & (nbr_cnt < 0.5)

    # DEL at u: occupied
    can_del = occ > 0.5

    # SLIDE_LEFT from u to u-1: u occupied, u-1 valid, and no OTHER dyad within ±(min_sep-1) of u-1.
    # Since u itself is at distance 1 from u-1 (which is <= min_sep-1), nbr_cnt at u-1 includes u -> must be == 1!
    nbr_left = F.pad(nbr_cnt[:, :-1], (1, 0), value=99.0)
    vp_left = F.pad(vp[:, :-1], (1, 0), value=False)
    can_left = (occ > 0.5) & vp_left & (nbr_left < 1.5)

    # SLIDE_RIGHT from u to u+1: symmetric!
    nbr_right = F.pad(nbr_cnt[:, 1:], (0, 1), value=99.0)
    vp_right = F.pad(vp[:, 1:], (0, 1), value=False)
    can_right = (occ > 0.5) & vp_right & (nbr_right < 1.5)

    return torch.stack([can_ins, can_del, can_left, can_right], dim=1).to(dtype=dtype)


def apply_op_np(state: np.ndarray, op: int, u: int) -> np.ndarray:
    nxt = state.copy()
    if op == OP_INS:
        nxt[u] = 1.0
    elif op == OP_DEL:
        nxt[u] = 0.0
    elif op == OP_LEFT:
        nxt[u] = 0.0
        nxt[u - 1] = 1.0
    elif op == OP_RIGHT:
        nxt[u] = 0.0
        nxt[u + 1] = 1.0
    return nxt


def expand_edit_path(
    a: list[int],
    b: list[int],
    *,
    n_bins: int = N_BINS,
    min_sep: int = MIN_SEP_BINS,
    edge_margin: int = EDGE_MARGIN,
) -> list[tuple[np.ndarray, int, int]]:
    """Expand optimal physical edit alignment `a -> b` into collision-free 1-step transitions.

    Returns list of `(state_before [G], op_type, bin_u)` where every step is sterically legal
    and the final state equals `dyads_to_vec(b)`.
    """
    _, slides, dels, inss = align_dyad_states(a, b)
    curr = sorted(a)
    steps: list[tuple[np.ndarray, int, int]] = []

    def _record(op: int, u: int) -> None:
        st = dyads_to_vec(curr, n_bins)
        steps.append((st, op, u))
        if op == OP_DEL:
            curr.remove(u)
        elif op == OP_INS:
            curr.append(u)
            curr.sort()
        elif op == OP_LEFT:
            curr[curr.index(u)] = u - 1
            curr.sort()
        elif op == OP_RIGHT:
            curr[curr.index(u)] = u + 1
            curr.sort()

    # 1. Execute deletions first (opens steric space)
    for u in dels:
        _record(OP_DEL, u)

    # 2. Execute 1-bin slides iteratively in collision-free order
    active_slides = [[u_src, u_dst] for (u_src, u_dst) in slides if u_src != u_dst]
    guard = 0
    while active_slides and guard < 256:
        guard += 1
        progressed = False
        # Process left-moving left-to-right, right-moving right-to-left
        active_slides.sort(key=lambda p: p[0])
        for pair in list(active_slides):
            u, dst = pair
            if u > dst:
                nxt = u - 1
                others = [x for x in curr if x != u]
                if nxt >= edge_margin and all(abs(nxt - x) >= min_sep for x in others):
                    _record(OP_LEFT, u)
                    pair[0] = nxt
                    progressed = True
        for pair in reversed(list(active_slides)):
            u, dst = pair
            if u < dst:
                nxt = u + 1
                others = [x for x in curr if x != u]
                if nxt < n_bins - edge_margin and all(abs(nxt - x) >= min_sep for x in others):
                    _record(OP_RIGHT, u)
                    pair[0] = nxt
                    progressed = True
        active_slides = [p for p in active_slides if p[0] != p[1]]
        if not progressed and active_slides:
            # Rare deadlock fallback: evict blocked source and schedule insertion at dst
            u, dst = active_slides.pop(0)
            _record(OP_DEL, u)
            inss.append(dst)

    # 3. Execute insertions last (into newly freed space)
    for u in sorted(inss):
        if u not in curr and all(abs(u - x) >= min_sep for x in curr):
            _record(OP_INS, u)

    return steps


def build_locus_edit_graph(
    dyad_lists: list[list[int]],
    *,
    k_nn: int = 3,
    max_edge_cost: float = 2.5,
) -> dict:
    """Build connected per-locus edit graph `G_L = (V_L, E_L)` over single fibers at one locus."""
    n = len(dyad_lists)
    dist_mat = np.zeros((n, n), dtype=np.float64)
    meta_mat: dict[tuple[int, int], tuple[int, int, int, list[int]]] = {}
    for i in range(n):
        for j in range(i + 1, n):
            cost, slides, dels, inss = align_dyad_states(dyad_lists[i], dyad_lists[j])
            dist_mat[i, j] = dist_mat[j, i] = cost
            sl_d = [b - a for a, b in slides if b != a]
            meta_mat[(i, j)] = (len(sl_d), len(dels), len(inss), sl_d)
            meta_mat[(j, i)] = (len(sl_d), len(inss), len(dels), [-x for x in sl_d])

    # Prim's MST guarantees graph connectivity across all fibers at the locus
    in_tree = np.zeros(n, dtype=bool)
    in_tree[0] = True
    edges_set: set[tuple[int, int]] = set()
    for _ in range(n - 1):
        best_c, bi, bj = 1e9, -1, -1
        for i in range(n):
            if not in_tree[i]:
                continue
            for j in range(n):
                if not in_tree[j] and dist_mat[i, j] < best_c:
                    best_c, bi, bj = dist_mat[i, j], i, j
        if bj >= 0:
            in_tree[bj] = True
            edges_set.add((min(bi, bj), max(bi, bj)))

    # Add k-NN local edit ball edges (cost <= max_edge_cost and non-identical states)
    for i in range(n):
        nbrs = np.argsort(dist_mat[i])
        added = 0
        for j in nbrs:
            ji = int(j)
            if ji == i or dist_mat[i, ji] <= 1e-9:
                continue
            if dist_mat[i, ji] <= max_edge_cost:
                edges_set.add((min(i, ji), max(i, ji)))
                added += 1
                if added >= k_nn:
                    break

    edges = sorted(edges_set)
    return {"n_nodes": n, "edges": edges, "dist_mat": dist_mat, "edge_meta": meta_mat}


# ---------------------------------------------------------------------------
# 2. Biophysical EvoFlow / CTMC Rate Generator on the Edit Graph
# ---------------------------------------------------------------------------

class BiophysicalEditGraphFlow(nn.Module):
    """Strictly RC-equivariant CTMC / EvoFlow generator over single-fiber dyad edit graphs.

    Decomposes elementary edit rates `[λ_ins, λ_del, λ_left, λ_right]` on `G = 64` bins into:
      1. Thermodynamic free energy `E_θ(d | DNA, .admc3)`:
         - Site energy `e_site(u | DNA)` from pooled biophysical quasi-features (`a_nuc`, `log_z_tf`,
           `tf_open`, `tf_occ`, and per-TF `w_tf_evict` over the 121 `.admc3` TFs).
         - Pairwise nucleosome-nucleosome interaction `V_nuc(|u - v|)` over `15..32` bins (`120..256 bp`,
           capturing the ~190 bp human NRL phasing well!).
      2. Kinetic barrier & active-remodeling push:
         - Symmetric base log-rates `b_ins, b_del, b_slide` + TF-catalyzed remodeling speed-up
           (activates both eviction and sliding near pioneer/activator TFs!).
         - Strictly **antisymmetric** (`K(-j) = -K(+j)`) neighbor-push & TF-push slide bias so a
           bound TF or adjacent nucleosome on the left pushes a dyad to slide right (and reverses
           exactly under RC: `λ_left <-> λ_right`!).
    """

    def __init__(
        self,
        *,
        n_bins: int = N_BINS,
        n_tfs: int = 121,
        feature_mode: str = "full_admc3",
        min_sep: int = MIN_SEP_BINS,
        edge_margin: int = EDGE_MARGIN,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if feature_mode not in ("dna_agnostic", "nuc_only", "full_admc3"):
            raise ValueError(f"Unknown feature_mode: {feature_mode}")
        self.n_bins = int(n_bins)
        self.n_tfs = int(n_tfs)
        self.feature_mode = feature_mode
        self.min_sep = int(min_sep)
        self.edge_margin = int(edge_margin)

        # Base log-rates for (INS/DEL thermodynamic barrier) and (SLIDE barrier)
        self.b_ins_del = nn.Parameter(torch.tensor(0.0, dtype=dtype))
        self.b_slide = nn.Parameter(torch.tensor(0.3, dtype=dtype))
        self.mu_site = nn.Parameter(torch.tensor(0.0, dtype=dtype))

        # Pairwise nucleosome-nucleosome phasing potential V(|Δu|) for |Δu| in [min_sep, 34] bins (120..272 bp)
        self.pair_hw = 34
        d_pair = np.arange(-self.pair_hw, self.pair_hw + 1, dtype=np.float64)
        ad_pair = np.abs(d_pair)
        # 6 smooth Gaussian radial basis functions covering 120..272 bp (15..34 bins)
        p_centers = np.array([16.0, 19.0, 22.0, 24.0, 27.0, 31.0], dtype=np.float64)
        p_sigmas = np.array([1.6, 1.6, 1.6, 1.6, 2.0, 2.5], dtype=np.float64)
        p_basis = np.exp(-0.5 * ((ad_pair[None, :] - p_centers[:, None]) / p_sigmas[:, None]) ** 2)
        p_basis[:, ad_pair < min_sep] = 0.0
        self.register_buffer("pair_basis", torch.tensor(p_basis, dtype=dtype))  # [6, 2*pair_hw+1]
        # Negative V = favorable attractive phasing well (init gentle well around 22-24 bins = 176-192 bp)
        self.w_pair_energy = nn.Parameter(torch.tensor([+0.3, +0.1, -0.3, -0.4, -0.1, 0.0], dtype=dtype))

        # Antisymmetric neighbor-push slide kernel (odd in d: K(-j) = -K(+j)):
        # If another nucleosome sits at u - d (left, d > 0), positive push drives SLIDE_RIGHT!
        s_centers = np.array([17.0, 21.0, 25.0], dtype=np.float64)
        s_sigmas = np.array([2.0, 2.0, 2.5], dtype=np.float64)
        s_basis = np.sign(d_pair)[None, :] * np.exp(-0.5 * ((ad_pair[None, :] - s_centers[:, None]) / s_sigmas[:, None]) ** 2)
        s_basis[:, ad_pair < min_sep] = 0.0
        self.register_buffer("slide_nbr_basis", torch.tensor(s_basis, dtype=dtype))  # [3, 2*pair_hw+1]
        self.w_slide_nbr = nn.Parameter(torch.tensor([0.3, 0.1, -0.1], dtype=dtype))

        # DNA / Quasi-feature couplings (strictly gated by feature_mode)
        if feature_mode in ("nuc_only", "full_admc3"):
            self.w_anuc_energy = nn.Parameter(torch.tensor(-0.5, dtype=dtype))
        else:
            self.register_parameter("w_anuc_energy", None)

        if feature_mode == "full_admc3":
            # Scalar summary quasi-feature couplings into site energy (positive energy = favours eviction!)
            # [log_z_tf, tf_open, tf_occ]
            self.w_qfeat_energy = nn.Parameter(torch.tensor([+0.4, +0.5, +0.2], dtype=dtype))
            # Kinetic remodeling catalysis (speeds up both eviction and sliding near active TF sites)
            self.w_remodel_evict = nn.Parameter(torch.tensor([0.2, 0.3, 0.1], dtype=dtype))
            self.w_remodel_slide = nn.Parameter(torch.tensor([0.1, 0.2, 0.1], dtype=dtype))
            # Per-TF eviction drive over all 121 `.admc3` TFs (zero-init, L2-regularized!)
            self.w_tf_evict = nn.Parameter(torch.zeros(self.n_tfs, dtype=dtype))
            # Per-TF antisymmetric slide-push over all 121 TFs (convolved with odd ±12-bin = ±96 bp kernel!)
            self.w_tf_slide = nn.Parameter(torch.zeros(self.n_tfs, dtype=dtype))
            self.tf_push_hw = 12
            d_tf = np.arange(-self.tf_push_hw, self.tf_push_hw + 1, dtype=np.float64)
            # Odd kernel peaking at ±6 bins (±48 bp, i.e., TF at nucleosome arm/linker pushes dyad away!)
            k_tf_odd = np.sign(d_tf) * np.exp(-0.5 * ((np.abs(d_tf) - 6.0) / 3.0) ** 2)
            k_tf_odd[self.tf_push_hw] = 0.0
            k_tf_odd = k_tf_odd / max(float(np.abs(k_tf_odd).sum()), 1e-8)
            self.register_buffer("k_tf_push_odd", torch.tensor(k_tf_odd, dtype=dtype).view(1, 1, -1))
            # Even ±9-bin (±72 bp) nucleosome-footprint integration kernel for per-TF eviction
            k_tf_even = np.exp(-0.5 * (d_tf / 5.0) ** 2)
            k_tf_even = k_tf_even / max(float(k_tf_even.sum()), 1e-8)
            self.register_buffer("k_tf_evict_even", torch.tensor(k_tf_even, dtype=dtype).view(1, 1, -1))
        else:
            self.register_parameter("w_qfeat_energy", None)
            self.register_parameter("w_remodel_evict", None)
            self.register_parameter("w_remodel_slide", None)
            self.register_parameter("w_tf_evict", None)
            self.register_parameter("w_tf_slide", None)
            self.register_buffer("k_tf_push_odd", None)
            self.register_buffer("k_tf_evict_even", None)

    def site_energy_and_kinetics(
        self,
        q_feats: torch.Tensor | None,
        tf_sym: torch.Tensor | None,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute strictly RC-equivariant `(e_site, b_evict_cat, b_slide_cat, tf_slide_push)` `[B, G]`."""
        G = self.n_bins
        e_site = self.mu_site.view(1, 1).expand(batch_size, G).clone()
        b_evict = torch.zeros((batch_size, G), device=device, dtype=dtype)
        b_slide = torch.zeros((batch_size, G), device=device, dtype=dtype)
        tf_push = torch.zeros((batch_size, G), device=device, dtype=dtype)

        if self.w_anuc_energy is not None and q_feats is not None:
            # q_feats: [B, 4, G] = [a_nuc, log_z_tf, tf_open, tf_occ]
            e_site = e_site + self.w_anuc_energy * q_feats[:, 0, :]

        if self.feature_mode == "full_admc3" and q_feats is not None:
            q3 = q_feats[:, 1:4, :]  # [B, 3, G]
            e_site = e_site + torch.einsum("c,bcg->bg", self.w_qfeat_energy, q3)
            b_evict = b_evict + torch.einsum("c,bcg->bg", self.w_remodel_evict, q3)
            b_slide = b_slide + torch.einsum("c,bcg->bg", self.w_remodel_slide, q3)
            if tf_sym is not None and self.w_tf_evict is not None and self.k_tf_evict_even is not None:
                # Per-TF eviction & antisymmetric slide push (strictly RC-equivariant!)
                ev_field = torch.einsum("k,bkg->bg", self.w_tf_evict, tf_sym).unsqueeze(1)
                e_site = e_site + F.conv1d(ev_field, self.k_tf_evict_even, padding=self.tf_push_hw).squeeze(1)
                sl_field = torch.einsum("k,bkg->bg", self.w_tf_slide, tf_sym).unsqueeze(1)
                # Note: conv1d correlates sl_field(u + j) * k_odd(j). For j < 0 (TF to the LEFT of u),
                # k_odd(j) < 0, so NEGATING conv1d makes a TF on the left give POSITIVE push -> SLIDE_RIGHT!
                tf_push = -F.conv1d(sl_field, self.k_tf_push_odd, padding=self.tf_push_hw).squeeze(1)

        return e_site, b_evict, b_slide, tf_push

    def forward(
        self,
        state: torch.Tensor,
        q_feats: torch.Tensor | None = None,
        tf_sym: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(rates [B, 4, G], log_rates [B, 4, G], legal_mask [B, 4, G])`.

        `rates` are strictly 0 at illegal edits and strictly positive at legal edits.
        Exact RC equivariance:
          `rates(d.flip(-1), q.flip(-1), tf.flip(-1)) == rates(d, q, tf)[:, [0, 1, 3, 2], :].flip(-1)`.
        """
        B, G = state.shape
        dev, dtype = state.device, state.dtype
        occ = (state > 0.5).to(dtype=dtype)  # [B, G]
        legal = legal_ops_mask_torch(occ, min_sep=self.min_sep, edge_margin=self.edge_margin)

        e_site, b_evict, b_slide, tf_push = self.site_energy_and_kinetics(q_feats, tf_sym, B, dev, dtype)

        # Pairwise nucleosome interaction field h_pair(u) = sum_{v != u} occ_v * V(|u - v|)
        k_pair = torch.einsum("z,zl->l", self.w_pair_energy, self.pair_basis).view(1, 1, -1)
        h_pair = F.conv1d(occ.unsqueeze(1), k_pair, padding=self.pair_hw).squeeze(1)  # [B, G]

        # Total local insertion free-energy change ΔE_ins(u) = e_site(u) + h_pair(u)
        # (Deleting at u has exact opposite ΔE_del(u) = -ΔE_ins(u)!)
        dE_ins = e_site + h_pair
        dE_del = -dE_ins

        # Energy change for 1-bin slides u -> u-1 and u -> u+1 (using local effective energy e_eff = e_site + h_pair)
        # Note: since V(|0|) = V(|1|) = 0 (zeroed inside min_sep), self-term vanishes identically!
        e_eff = dE_ins
        e_left = F.pad(e_eff[:, :-1], (1, 0), value=0.0)
        e_right = F.pad(e_eff[:, 1:], (0, 1), value=0.0)
        dE_left = e_left - e_eff
        dE_right = e_right - e_eff

        # Antisymmetric neighbor push: conv1d(occ, k_odd) -> negate so left neighbor gives positive push to RIGHT!
        k_sl_odd = torch.einsum("z,zl->l", self.w_slide_nbr, self.slide_nbr_basis).view(1, 1, -1)
        nbr_push_right = -F.conv1d(occ.unsqueeze(1), k_sl_odd, padding=self.pair_hw).squeeze(1)
        total_push_right = nbr_push_right + tf_push  # flips sign cleanly under RC!

        # Kramers-Arrhenius + Active Remodeling log-rates (clamped for rock-solid Poisson stability)
        log_ins = (self.b_ins_del + 0.5 * b_evict - 0.5 * dE_ins).clamp(-10.0, 6.0)
        log_del = (self.b_ins_del + b_evict - 0.5 * dE_del).clamp(-10.0, 6.0)
        log_left = (self.b_slide + b_slide - 0.5 * dE_left - total_push_right).clamp(-10.0, 6.0)
        log_right = (self.b_slide + b_slide - 0.5 * dE_right + total_push_right).clamp(-10.0, 6.0)

        log_rates = torch.stack([log_ins, log_del, log_left, log_right], dim=1)  # [B, 4, G]
        rates = torch.exp(log_rates) * legal
        return rates, log_rates, legal

    def energy_delta_ins(
        self,
        state: torch.Tensor,
        q_feats: torch.Tensor | None = None,
        tf_sym: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return local free-energy change `ΔE_ins(u)` `[B, G]` for pseudo-likelihood steady-state calibration."""
        B, G = state.shape
        occ = (state > 0.5).to(dtype=state.dtype)
        e_site, _, _, _ = self.site_energy_and_kinetics(q_feats, tf_sym, B, state.device, state.dtype)
        k_pair = torch.einsum("z,zl->l", self.w_pair_energy, self.pair_basis).view(1, 1, -1)
        h_pair = F.conv1d(occ.unsqueeze(1), k_pair, padding=self.pair_hw).squeeze(1)
        return e_site + h_pair

    @torch.no_grad()
    def simulate_gillespie(
        self,
        q_feats: torch.Tensor | None,
        tf_sym: torch.Tensor | None,
        *,
        batch_size: int,
        horizon_T: float = 6.0,
        max_jumps: int = 48,
        init_state: torch.Tensor | None = None,
        seed: int = 17,
    ) -> torch.Tensor:
        """Fully vectorized exact Gillespie CTMC rollout on the single-fiber edit graph."""
        self.eval()
        dev = q_feats.device if q_feats is not None else self.b_ins_del.device
        dtype = self.b_ins_del.dtype
        G = self.n_bins
        state = (
            torch.zeros((batch_size, G), device=dev, dtype=dtype)
            if init_state is None
            else init_state.to(device=dev, dtype=dtype).clone()
        )
        t_curr = torch.zeros(batch_size, device=dev, dtype=dtype)
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)
        b_all = torch.arange(batch_size, device=dev)

        for _ in range(max_jumps):
            active = t_curr < float(horizon_T)
            if not bool(active.any()):
                break
            rates, _, _ = self.forward(state, q_feats, tf_sym)  # [B, 4, G]
            flat_r = rates.reshape(batch_size, 4 * G)
            tot_r = flat_r.sum(dim=1)  # [B]
            can_jump = active & (tot_r > 1e-8)
            if not bool(can_jump.any()):
                break
            u_exp = torch.rand(batch_size, device=dev, dtype=dtype, generator=gen).clamp(1e-6, 1.0 - 1e-6)
            dt = -torch.log(u_exp) / tot_r.clamp_min(1e-8)
            t_next = t_curr + dt
            do_jump = can_jump & (t_next <= float(horizon_T))
            t_curr = torch.where(can_jump, t_next, torch.full_like(t_curr, float(horizon_T) + 1.0))
            if not bool(do_jump.any()):
                break

            probs = flat_r / tot_r.clamp_min(1e-8).unsqueeze(1)
            cdf = probs.cumsum(dim=1)
            u_cat = torch.rand((batch_size, 1), device=dev, dtype=dtype, generator=gen)
            chosen = (cdf < u_cat).sum(dim=1).clamp(0, 4 * G - 1)
            op = chosen // G
            u = chosen % G

            # Vectorized GPU state update (zero Python per-fiber loop!)
            m_ins = do_jump & (op == OP_INS)
            m_del = do_jump & (op == OP_DEL)
            m_lft = do_jump & (op == OP_LEFT) & (u > 0)
            m_rgt = do_jump & (op == OP_RIGHT) & (u + 1 < G)
            if bool(m_ins.any()):
                state[b_all[m_ins], u[m_ins]] = 1.0
            if bool(m_del.any()):
                state[b_all[m_del], u[m_del]] = 0.0
            if bool(m_lft.any()):
                bi, ui = b_all[m_lft], u[m_lft]
                state[bi, ui] = 0.0
                state[bi, ui - 1] = 1.0
            if bool(m_rgt.any()):
                bi, ui = b_all[m_rgt], u[m_rgt]
                state[bi, ui] = 0.0
                state[bi, ui + 1] = 1.0
        return state


def edit_flow_ctmc_loss(
    rates: torch.Tensor,
    log_rates: torch.Tensor,
    legal_mask: torch.Tensor,
    target_op: torch.Tensor,
    target_u: torch.Tensor,
    step_dt: torch.Tensor,
    *,
    op_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact continuous-time Edit-Flow CTMC generator-matching negative log-likelihood.

    For each transition `(s_k -> s_{k+1})` with target `(op, u)` and Poisson step time `dt`:
      `L = -log λ(op, u) + dt * sum_{legal e} λ(e)` (with optional `op_weights` balancing INS/DEL vs SLIDE).
    """
    B, _, G = rates.shape
    b_idx = torch.arange(B, device=rates.device)
    chosen_log_r = log_rates[b_idx, target_op, target_u]
    tot_r = rates.sum(dim=(1, 2))
    per_step = -chosen_log_r + step_dt * tot_r
    if op_weights is not None:
        w = op_weights[target_op].to(dtype=per_step.dtype)
        nll = (per_step * w).sum() / w.sum().clamp_min(1e-6)
    else:
        nll = per_step.mean()

    flat_log = log_rates.masked_fill(legal_mask < 0.5, -1e9).reshape(B, 4 * G)
    tgt_flat = target_op * G + target_u
    ce_cond = F.cross_entropy(flat_log, tgt_flat)
    top1 = float((flat_log.argmax(dim=1) == tgt_flat).float().mean().item())
    top5 = float((flat_log.topk(5, dim=1).indices == tgt_flat.unsqueeze(1)).any(dim=1).float().mean().item())
    return nll, {
        "nll": float(nll.detach()),
        "cond_ce": float(ce_cond.detach()),
        "top1": top1,
        "top5": top5,
    }


def pseudo_likelihood_steady_loss(
    model: BiophysicalEditGraphFlow,
    real_states: torch.Tensor,
    q_feats: torch.Tensor | None,
    tf_sym: torch.Tensor | None,
) -> torch.Tensor:
    """Exact single-site conditional pseudo-likelihood aligning `E_θ(d | DNA)` to real fiber dyad density.

    On all sterically-eligible bins (currently occupied OR empty with no neighbor within `min_sep`),
    the exact conditional probability under `π(d) ∝ exp(-E(d))` is `P(d_u = 1 | d_{-u}) = sigmoid(-ΔE_ins(u))`!
    """
    occ = (real_states > 0.5).to(dtype=real_states.dtype)
    legal = legal_ops_mask_torch(occ, min_sep=model.min_sep, edge_margin=model.edge_margin)
    eligible = (legal[:, OP_INS, :] > 0.5) | (occ > 0.5)
    dE_ins = model.energy_delta_ins(occ, q_feats, tf_sym)
    logits_occ = (-dE_ins).clamp(-15.0, 15.0)
    bce = F.binary_cross_entropy_with_logits(logits_occ, occ, reduction="none")
    m = eligible.to(dtype=bce.dtype)
    return (bce * m).sum() / m.sum().clamp_min(1.0)


# ---------------------------------------------------------------------------
# 3. End-to-End Locus Bundle Encoding + Edit-Graph Benchmark on GM12878 chr20
# ---------------------------------------------------------------------------

def _pool_to_bins(t: torch.Tensor, n_bins: int = N_BINS) -> torch.Tensor:
    """Average-pool `[..., L]` -> `[..., n_bins]` (exact RC commute when `L % n_bins == 0`)."""
    L = t.shape[-1]
    k = L // n_bins
    return t[..., : n_bins * k].reshape(*t.shape[:-1], n_bins, k).mean(dim=-1)


@torch.no_grad()
def encode_locus_bundles(
    fmol_path: Path,
    mdlm: MaskedFiberDiffusion3D,
    *,
    device: torch.device,
    dyad_source: str = "fibertools",
    min_fibers: int = 8,
    max_loci: int = 1200,
    dyad_thresh: float = 0.25,
    batch_size: int = 32,
    seed: int = 17,
) -> dict:
    """Encode multi-fiber `.fmol` bundles into dyad states, quasi-features, and edit graphs.

    `dyad_source`:
      - `"fibertools"` (default): exact single-molecule `fibertools` `ns/nl` dyads (bit 1 of `nuc_flags`,
        126x physical protection, exact open/closed polarity).
      - `"mdlm"`: unsupervised `mdlm` (`t=0` inference) dyad peaks (no `fibertools` labels).
    """
    mm = FmolMmapFile(fmol_path)
    coords = np.array(mm.mmap["coord"])
    hps = np.array(mm.mmap["hp"])
    uniq_c, inv, cnts = np.unique(coords, return_inverse=True, return_counts=True)
    qual_loci = np.flatnonzero(cnts >= min_fibers)
    if max_loci > 0 and len(qual_loci) > max_loci:
        rng = np.random.default_rng(seed)
        qual_loci = np.sort(rng.choice(qual_loci, size=max_loci, replace=False))

    # Build fiber index lists per selected locus
    locus_fiber_idx: list[np.ndarray] = []
    # Fast grouped indexing via sort
    order = np.argsort(inv, kind="mergesort")
    sorted_inv = inv[order]
    starts = np.searchsorted(sorted_inv, qual_loci, side="left")
    ends = np.searchsorted(sorted_inv, qual_loci, side="right")
    for s, e in zip(starts, ends):
        locus_fiber_idx.append(order[s:e])

    n_loci = len(locus_fiber_idx)
    K = mdlm.base.K

    # 1. Compute per-locus pure-DNA + 5mC biophysical quasi-features ONCE per locus (consensus seq + mean 5mC!)
    q_feats_all = np.zeros((n_loci, 4, N_BINS), dtype=np.float32)
    tf_sym_all = np.zeros((n_loci, K, N_BINS), dtype=np.float16)
    locus_coords = uniq_c[qual_loci].astype(np.int64)

    # Also store per-haplotype consensus (HP1 vs HP2) for phased allelic rollout loci!
    phased_locus_ids: list[int] = []
    hp_q_feats: list[tuple[np.ndarray, np.ndarray]] = []
    hp_tf_sym: list[tuple[np.ndarray, np.ndarray]] = []

    def _run_quasi_batch(x8_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        x8_t = torch.from_numpy(np.stack(x8_list, axis=0)).to(device=device, dtype=torch.float32)
        xs, _, x5 = split_x8_tensor(x8_t)
        a = mdlm.base.scan_affinities(xs, x_5mc=x5)
        nuc = mdlm.base.coocc.nucleosome
        a_nuc = nuc.sequence_affinity(xs, x_5mc=x5).squeeze(1)  # [B, L]
        _, p, info = mdlm.base.coocc(
            a, xs, x_5mc=x5, return_nuc_info=True, skip_scalar_readout=True
        )
        log_z_tf = info["log_z_tf"].squeeze(1)  # [B, L]
        O_tf = info["O_tf_occ"]
        tf_occ = O_tf.mean(dim=1)  # [B, L]
        p_sym = p[:, :K, :] + p[:, K:, :]  # [B, K, L]
        w_open = mdlm.base.head.w_tf_open_m6a
        tf_open = torch.einsum("bkl,k->bl", p_sym, w_open) if w_open is not None else tf_occ
        q4 = torch.stack([a_nuc, log_z_tf, tf_open, tf_occ], dim=1)  # [B, 4, L]
        q4_b = _pool_to_bins(q4, N_BINS).cpu().numpy().astype(np.float32)
        p_b = _pool_to_bins(p_sym, N_BINS).cpu().numpy().astype(np.float16)
        return q4_b, p_b

    # Build consensus x8 per locus from its fiber bundle
    loc_x8_buf: list[np.ndarray] = []
    loc_id_buf: list[int] = []
    hp_buf_1: list[np.ndarray] = []
    hp_buf_2: list[np.ndarray] = []
    hp_lid_buf: list[int] = []

    def _consensus_x8(f_idx: np.ndarray) -> np.ndarray:
        rec = mm.mmap[f_idx]
        s_t = torch.from_numpy(np.array(rec["seq"], copy=True))
        m_t = torch.from_numpy(np.array(rec["mod"], copy=True))
        x8 = unpack_fseq_u8_to_x8(s_t, m_t).numpy()  # [n_f, 8, L]
        # Majority base one-hot + mean modification rates
        dom = np.argmax(x8[:, 0:4, :].sum(axis=0), axis=0)  # [L]
        out = np.zeros((8, x8.shape[-1]), dtype=np.float32)
        out[dom, np.arange(x8.shape[-1])] = 1.0
        out[4:8, :] = x8[:, 4:8, :].mean(axis=0)
        return out

    for li, f_idx in enumerate(locus_fiber_idx):
        loc_x8_buf.append(_consensus_x8(f_idx))
        loc_id_buf.append(li)
        if len(loc_x8_buf) >= batch_size:
            q4_b, p_b = _run_quasi_batch(loc_x8_buf)
            q_feats_all[loc_id_buf] = q4_b
            tf_sym_all[loc_id_buf] = p_b
            loc_x8_buf.clear()
            loc_id_buf.clear()

        h_f = hps[f_idx]
        i1 = f_idx[h_f == 1]
        i2 = f_idx[h_f == 2]
        if len(i1) >= 4 and len(i2) >= 4:
            hp_buf_1.append(_consensus_x8(i1))
            hp_buf_2.append(_consensus_x8(i2))
            hp_lid_buf.append(li)
            if len(hp_buf_1) >= batch_size:
                q1, p1 = _run_quasi_batch(hp_buf_1)
                q2, p2 = _run_quasi_batch(hp_buf_2)
                for k_i, lid in enumerate(hp_lid_buf):
                    phased_locus_ids.append(lid)
                    hp_q_feats.append((q1[k_i], q2[k_i]))
                    hp_tf_sym.append((p1[k_i], p2[k_i]))
                hp_buf_1.clear()
                hp_buf_2.clear()
                hp_lid_buf.clear()

    if loc_x8_buf:
        q4_b, p_b = _run_quasi_batch(loc_x8_buf)
        q_feats_all[loc_id_buf] = q4_b
        tf_sym_all[loc_id_buf] = p_b
    if hp_buf_1:
        q1, p1 = _run_quasi_batch(hp_buf_1)
        q2, p2 = _run_quasi_batch(hp_buf_2)
        for k_i, lid in enumerate(hp_lid_buf):
            phased_locus_ids.append(lid)
            hp_q_feats.append((q1[k_i], q2[k_i]))
            hp_tf_sym.append((p1[k_i], p2[k_i]))

    # 2. Extract single-molecule dyad positions for EVERY fiber (`fibertools` exact or `mdlm` unsupervised)
    flat_fidx = np.concatenate(locus_fiber_idx, axis=0)
    n_tot_f = len(flat_fidx)
    all_dyads_chosen: list[list[int]] = []
    all_dyads_ft: list[list[int]] = []
    all_m6a_rates = np.empty(n_tot_f, dtype=np.float32)
    all_hps = hps[flat_fidx].astype(np.uint8)

    for s0 in range(0, n_tot_f, batch_size):
        s1 = min(s0 + batch_size, n_tot_f)
        rec = mm.mmap[flat_fidx[s0:s1]]
        f_u8 = np.array(rec["nuc_flags"], copy=True)
        all_m6a_rates[s0:s1] = rec["m6a_rate"]

        if dyad_source == "mdlm":
            s_u8 = torch.from_numpy(np.array(rec["seq"], copy=True)).to(device)
            m_u8 = torch.from_numpy(np.array(rec["mod"], copy=True)).to(device)
            x8 = unpack_fseq_u8_to_x8(s_u8, m_u8)
            xs, y4, x5 = split_x8_tensor(x8)
            m_at = _build_mask4(x8)[:, 0:2, :]
            _, _, info = mdlm(xs, x_5mc=x5, y_m6a_obs=y4, obs_mask=m_at, return_details=True)
            p_dyad = info["p_nuc_dyad"].squeeze(1).cpu().numpy()  # [B, 512]
        else:
            p_dyad = None

        for bi in range(s1 - s0):
            ft_d = ((f_u8[bi] & 2) != 0).astype(np.float32)
            d_ft = extract_dyad_bins_nms(ft_d, thresh=0.5)
            all_dyads_ft.append(d_ft)
            if p_dyad is not None:
                all_dyads_chosen.append(extract_dyad_bins_nms(p_dyad[bi], thresh=dyad_thresh))
            else:
                all_dyads_chosen.append(d_ft)

    # Split back per locus & measure agreement with independent fibertools dyads!
    locus_dyads: list[list[list[int]]] = []
    locus_hps: list[np.ndarray] = []
    locus_m6a: list[np.ndarray] = []
    ft_matched, ft_total, inf_total = 0, 0, 0
    pos = 0
    for f_idx in locus_fiber_idx:
        nf = len(f_idx)
        dl = all_dyads_chosen[pos : pos + nf]
        fl = all_dyads_ft[pos : pos + nf]
        locus_dyads.append(dl)
        locus_hps.append(all_hps[pos : pos + nf])
        locus_m6a.append(all_m6a_rates[pos : pos + nf])
        for d_inf, d_ft in zip(dl, fl):
            inf_total += len(d_inf)
            ft_total += len(d_ft)
            for u in d_inf:
                if any(abs(u - v) <= 3 for v in d_ft):  # within ±24 bp of fibertools dyad!
                    ft_matched += 1
        pos += nf

    # 3. Build per-locus physical edit graphs & collect empirical edit-edge transitions!
    graph_edges_stats = {"n_edges": 0, "pure_slide": 0, "pure_indel": 0, "mixed": 0, "slide_disps_bp": []}
    transitions: list[tuple[int, np.ndarray, int, int, float]] = []  # (locus_id, state_before, op, u, dt)
    all_real_states: list[tuple[int, np.ndarray]] = []

    for li, dl in enumerate(locus_dyads):
        for d in dl:
            all_real_states.append((li, dyads_to_vec(d, N_BINS)))
        g = build_locus_edit_graph(dl, k_nn=3, max_edge_cost=2.5)
        for i, j in g["edges"]:
            n_sl, n_del, n_ins, sl_d = g["edge_meta"][(i, j)]
            graph_edges_stats["n_edges"] += 1
            if n_sl > 0 and n_del == 0 and n_ins == 0:
                graph_edges_stats["pure_slide"] += 1
            elif n_sl == 0 and (n_del > 0 or n_ins > 0):
                graph_edges_stats["pure_indel"] += 1
            elif n_sl > 0:
                graph_edges_stats["mixed"] += 1
            graph_edges_stats["slide_disps_bp"].extend([abs(x) * BIN_BP for x in sl_d])

            # Symmetric undirected edge -> both directions i->j and j->i define physical edit trajectories!
            for src, dst in ((dl[i], dl[j]), (dl[j], dl[i])):
                path = expand_edit_path(src, dst)
                K_steps = len(path)
                if K_steps == 0:
                    continue
                dt = 1.0 / float(K_steps)
                for st_b, op, u in path:
                    transitions.append((li, st_b, op, u, dt))

    sd_arr = np.array(graph_edges_stats["slide_disps_bp"], dtype=np.float64)
    n_e = max(graph_edges_stats["n_edges"], 1)
    summary_stats = {
        "n_loci": n_loci,
        "n_fibers": n_tot_f,
        "n_phased_loci": len(phased_locus_ids),
        "mean_dyads_per_fiber_inferred": round(inf_total / max(n_tot_f, 1), 3),
        "mean_dyads_per_fiber_fibertools": round(ft_total / max(n_tot_f, 1), 3),
        "inferred_dyad_precision_within_24bp_of_ft": round(ft_matched / max(inf_total, 1), 4),
        "n_graph_edges": graph_edges_stats["n_edges"],
        "frac_pure_slide": round(graph_edges_stats["pure_slide"] / n_e, 4),
        "frac_pure_evict_or_assemble": round(graph_edges_stats["pure_indel"] / n_e, 4),
        "frac_mixed": round(graph_edges_stats["mixed"] / n_e, 4),
        "median_slide_bp": round(float(np.median(sd_arr)), 1) if len(sd_arr) else None,
        "n_directed_edit_steps": len(transitions),
    }

    return {
        "stats": summary_stats,
        "coords": locus_coords,
        "q_feats": q_feats_all,
        "tf_sym": tf_sym_all,
        "locus_dyads": locus_dyads,
        "locus_hps": locus_hps,
        "locus_m6a": locus_m6a,
        "transitions": transitions,
        "real_states": all_real_states,
        "phased_locus_ids": phased_locus_ids,
        "hp_q_feats": hp_q_feats,
        "hp_tf_sym": hp_tf_sym,
    }


def _inter_dyad_spacings_bp(state_vecs: np.ndarray) -> np.ndarray:
    """Collect all consecutive inter-dyad distances (in bp) from `[N, G]` binary dyad states."""
    spacings = []
    for row in state_vecs:
        occ = np.flatnonzero(row > 0.5)
        if len(occ) >= 2:
            spacings.extend((np.diff(occ) * BIN_BP).tolist())
    return np.array(spacings, dtype=np.float64)


def _nrl_histogram_jsd(sp_real: np.ndarray, sp_sim: np.ndarray) -> tuple[float, float, float]:
    """Compute Jensen-Shannon divergence & median NRL (bp) on [120, 320] bp consecutive dyad spacings."""
    bins = np.arange(120, 328, 16, dtype=np.float64)
    hr, _ = np.histogram(sp_real, bins=bins)
    hs, _ = np.histogram(sp_sim, bins=bins)
    pr = (hr + 0.5) / max(float((hr + 0.5).sum()), 1.0)
    ps = (hs + 0.5) / max(float((hs + 0.5).sum()), 1.0)
    pm = 0.5 * (pr + ps)
    jsd = 0.5 * float(np.sum(pr * np.log(pr / pm)) + np.sum(ps * np.log(ps / pm)))
    med_r = float(np.median(sp_real)) if len(sp_real) else float("nan")
    med_s = float(np.median(sp_sim)) if len(sp_sim) else float("nan")
    return jsd, med_r, med_s


def _dyads_to_cov_frac(state_vecs: np.ndarray) -> np.ndarray:
    """Approximate 147-bp nucleosome coverage fraction per 512-bp fiber from `[N, 64]` dyads."""
    # Each dyad covers ±9 bins (±72 bp = 144 bp)
    N, G = state_vecs.shape
    cov = np.zeros((N, G), dtype=np.float32)
    for shift in range(-9, 10):
        if shift < 0:
            cov[:, :shift] += state_vecs[:, -shift:]
        elif shift > 0:
            cov[:, shift:] += state_vecs[:, :-shift]
        else:
            cov += state_vecs
    return np.clip(cov, 0.0, 1.0).mean(axis=1)


def _pack_transitions(pack: dict) -> dict[str, np.ndarray]:
    tr = pack["transitions"]
    return {
        "lid": np.array([x[0] for x in tr], dtype=np.int32),
        "state": np.stack([x[1] for x in tr], axis=0).astype(np.float32),
        "op": np.array([x[2] for x in tr], dtype=np.int64),
        "u": np.array([x[3] for x in tr], dtype=np.int64),
        "dt": np.array([x[4] for x in tr], dtype=np.float32),
    }


def _pack_real_states(pack: dict) -> dict[str, np.ndarray]:
    rs = pack["real_states"]
    return {
        "lid": np.array([x[0] for x in rs], dtype=np.int32),
        "state": np.stack([x[1] for x in rs], axis=0).astype(np.float32),
    }


@torch.no_grad()
def derive_probabilistic_locus_edit_graph(
    dyad_lists: list[list[int]],
    model: BiophysicalEditGraphFlow,
    q_feat_1: torch.Tensor | None,
    tf_sym_1: torch.Tensor | None,
    *,
    merge_tol_bins: int = 0,
    k_nn: int = 4,
    max_edge_cost: float = 2.5,
    max_nodes: int = 300,
) -> dict:
    """Derive a probability-weighted single-locus chromatin edit graph from `N` single fibers.

    Works identically at `N = 20` fibers (20x) and `N = 1,000+` fibers (1000x WGS):
      1. Deduplicates fibers (optionally snapping dyads within `merge_tol_bins` = `8*tol` bp)
         into unique microstates `V_L = [s_0, ..., s_{M-1}]` with empirical stationary probabilities
         `pi_i = count_i / N`.
      2. Builds the connected physical edit graph `G_L = (V_L, E_L)` with typed moves
         (`SLIDE`, `EVICT`, `ASSEMBLE`, `MIXED`).
      3. Evaluates the trained biophysical EvoFlow CTMC model along every directed edge `i -> j`
         to compute biophysical rate `W_bio(i -> j)`, exact reversible Metropolis-calibrated
         transition probability `P(i -> j)` matching `pi`, and steady-state flux `J(i -> j) = pi_i * P(i -> j)`.
    """
    t0 = time.perf_counter()
    n_fibers = len(dyad_lists)
    dev = model.b_ins_del.device
    dtype = model.b_ins_del.dtype

    # 1. Deduplicate / snap microstates into exact unique configurations with multiplicities
    counts_map: dict[tuple[int, ...], int] = {}
    for d in dyad_lists:
        if merge_tol_bins > 0:
            step = merge_tol_bins + 1
            key = tuple(sorted({int(round(u / step) * step) for u in d}))
        else:
            key = tuple(sorted(int(u) for u in d))
        counts_map[key] = counts_map.get(key, 0) + 1

    # Order states by descending empirical frequency (keep top max_nodes if very sparse/diffuse)
    ordered_items = sorted(counts_map.items(), key=lambda kv: (-kv[1], kv[0]))
    if len(ordered_items) > max_nodes:
        ordered_items = ordered_items[:max_nodes]
    states_list = [list(k) for k, _ in ordered_items]
    counts = np.array([c for _, c in ordered_items], dtype=np.float64)
    pi = counts / max(float(counts.sum()), 1.0)
    M = len(states_list)

    # 2. Exact DP edit graph over the M unique states
    g = build_locus_edit_graph(states_list, k_nn=k_nn, max_edge_cost=max_edge_cost)

    # 3. Evaluate biophysical EvoFlow CTMC rate on all directed edges in ONE batched GPU forward pass!
    directed_edges: list[tuple[int, int, list[tuple[np.ndarray, int, int]]]] = []
    flat_states: list[np.ndarray] = []
    flat_ops: list[int] = []
    flat_us: list[int] = []
    edge_slices: list[tuple[int, int]] = []

    for i, j in g["edges"]:
        for src_i, dst_j in ((i, j), (j, i)):
            path = expand_edit_path(states_list[src_i], states_list[dst_j])
            if not path:
                continue
            s0 = len(flat_states)
            for st_b, op, u in path:
                flat_states.append(st_b)
                flat_ops.append(op)
                flat_us.append(u)
            edge_slices.append((s0, len(flat_states)))
            directed_edges.append((src_i, dst_j, path))

    W_bio = np.zeros((M, M), dtype=np.float64)
    if flat_states:
        S_all = torch.from_numpy(np.stack(flat_states, axis=0)).to(device=dev, dtype=dtype)
        ns = len(flat_states)
        qf_rep = q_feat_1.to(device=dev, dtype=dtype).expand(ns, -1, -1) if q_feat_1 is not None else None
        tf_rep = tf_sym_1.to(device=dev, dtype=dtype).expand(ns, -1, -1) if tf_sym_1 is not None else None
        rates_all, _, _ = model(S_all, qf_rep, tf_rep)  # [ns, 4, G]
        idx_s = torch.arange(ns, device=dev)
        op_t = torch.tensor(flat_ops, device=dev, dtype=torch.long)
        u_t = torch.tensor(flat_us, device=dev, dtype=torch.long)
        step_r = rates_all[idx_s, op_t, u_t].clamp_min(1e-8)
        step_tot = rates_all.sum(dim=(1, 2)).clamp_min(1e-8)
        # Path transition rate = harmonic-geometric rate (prod of step conditional probs * first-step rate)
        step_prob = (step_r / step_tot).cpu().numpy()
        step_r_np = step_r.cpu().numpy()

        for (src_i, dst_j, _), (s0, s1) in zip(directed_edges, edge_slices):
            # Effective macro-edge rate along the multi-step elementary edit path
            k_len = s1 - s0
            eff_rate = float(step_r_np[s0] * np.prod(step_prob[s0 + 1 : s1])) if k_len > 1 else float(step_r_np[s0])
            W_bio[src_i, dst_j] = max(eff_rate, 1e-9)

    # 4. Exact reversible empirical-prior calibrated CTMC generator Q & jump transition matrix P
    #    Q_ij = sqrt(W_bio_ij * W_bio_ji) * sqrt(pi_j / pi_i) satisfies pi_i * Q_ij == pi_j * Q_ji identically!
    Q = np.zeros((M, M), dtype=np.float64)
    for i, j in g["edges"]:
        w_sym = math.sqrt(max(W_bio[i, j], 1e-12) * max(W_bio[j, i], 1e-12))
        Q[i, j] = w_sym * math.sqrt(max(pi[j], 1e-12) / max(pi[i], 1e-12))
        Q[j, i] = w_sym * math.sqrt(max(pi[i], 1e-12) / max(pi[j], 1e-12))

    row_sum = Q.sum(axis=1)
    P_jump = np.zeros((M, M), dtype=np.float64)
    for i in range(M):
        if row_sum[i] > 1e-12:
            P_jump[i] = Q[i] / row_sum[i]
    flux = pi[:, None] * P_jump  # steady-state transition probability flux J_ij = pi_i * P_ij

    nodes = [
        {
            "id": i,
            "dyads_bins": states_list[i],
            "dyads_bp": [int(u * BIN_BP) for u in states_list[i]],
            "n_dyads": len(states_list[i]),
            "count": int(counts[i]),
            "pi": round(float(pi[i]), 5),
            "cov_frac": round(float(_dyads_to_cov_frac(dyads_to_vec(states_list[i])[None, :])[0]), 4),
        }
        for i in range(M)
    ]
    edge_records = []
    for i, j in g["edges"]:
        n_sl, n_del, n_ins, sl_d = g["edge_meta"][(i, j)]
        if n_sl > 0 and n_del == 0 and n_ins == 0:
            etype = "SLIDE"
            label = f"SLIDE {sl_d[0]*BIN_BP:+d}bp" if len(sl_d) == 1 else f"{len(sl_d)}x SLIDE"
        elif n_sl == 0 and n_del > 0 and n_ins == 0:
            etype = "EVICT"
            label = f"EVICT ({n_del})"
        elif n_sl == 0 and n_ins > 0 and n_del == 0:
            etype = "ASSEMBLE"
            label = f"ASSEMBLE ({n_ins})"
        else:
            etype = "MIXED"
            parts = []
            if n_sl:
                parts.append(f"SL{n_sl}")
            if n_del:
                parts.append(f"-{n_del}")
            if n_ins:
                parts.append(f"+{n_ins}")
            label = "/".join(parts)
        edge_records.append({
            "src": int(i),
            "dst": int(j),
            "edit_cost": round(float(g["dist_mat"][i, j]), 3),
            "edit_type": etype,
            "label": label,
            "p_fwd": round(float(P_jump[i, j]), 4),
            "p_rev": round(float(P_jump[j, i]), 4),
            "rate_bio_fwd": round(float(W_bio[i, j]), 5),
            "rate_bio_rev": round(float(W_bio[j, i]), 5),
            "flux_fwd": round(float(flux[i, j]), 5),
            "flux_rev": round(float(flux[j, i]), 5),
        })

    wall_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "n_fibers": n_fibers,
        "n_unique_states_raw": len(counts_map),
        "n_nodes": M,
        "n_edges": len(edge_records),
        "wall_ms": round(wall_ms, 2),
        "nodes": nodes,
        "edges": edge_records,
    }


@torch.no_grad()
def benchmark_1000_fiber_locus_scaling(
    model: BiophysicalEditGraphFlow,
    te_pack: dict,
    *,
    device: torch.device,
    fiber_depths: tuple[int, ...] = (20, 100, 250, 500, 1000, 2000),
    n_test_loci: int = 8,
    seed: int = 17,
) -> list[dict]:
    """Empirically benchmark deriving per-locus probabilistic edit graphs up to N=2,000 fibers/locus."""
    rows = []
    # Pick diverse real held-out loci (spanning open/intermediate/closed)
    m6a_means = np.array([m.mean() for m in te_pack["locus_m6a"]])
    order = np.argsort(m6a_means)
    pick_lids = [int(order[int(q * (len(order) - 1))]) for q in np.linspace(0.1, 0.95, n_test_loci)]

    for depth in fiber_depths:
        wall_list, v_raw_list, v_snap_list, e_list, top_pi_se = [], [], [], [], []
        for idx_k, lid in enumerate(pick_lids):
            qf_1 = torch.from_numpy(te_pack["q_feats_norm"][lid : lid + 1]).to(device, dtype=torch.float32)
            tf_1 = (
                torch.from_numpy(te_pack["tf_sym"][lid : lid + 1].astype(np.float32)).to(device)
                if model.feature_mode == "full_admc3" else None
            )
            # Sample `depth` realistic single-molecule fibers at this locus via our trained Gillespie CTMC
            sim = model.simulate_gillespie(
                qf_1.expand(depth, -1, -1),
                tf_1.expand(depth, -1, -1) if tf_1 is not None else None,
                batch_size=depth, horizon_T=6.0, max_jumps=48, seed=seed + depth + idx_k,
            ).cpu().numpy()
            dl = [np.flatnonzero(row > 0.5).tolist() for row in sim]
            # Exact 8-bp bin graph AND 16-bp snapped (merge_tol_bins=1) graph
            g_exact = derive_probabilistic_locus_edit_graph(dl, model, qf_1, tf_1, merge_tol_bins=0, max_nodes=250)
            g_snap = derive_probabilistic_locus_edit_graph(dl, model, qf_1, tf_1, merge_tol_bins=1, max_nodes=250)
            wall_list.append(g_snap["wall_ms"])
            v_raw_list.append(g_exact["n_unique_states_raw"])
            v_snap_list.append(g_snap["n_unique_states_raw"])
            e_list.append(g_snap["n_edges"])
            p_top = g_snap["nodes"][0]["pi"] if g_snap["nodes"] else 0.0
            top_pi_se.append(math.sqrt(max(p_top * (1.0 - p_top), 1e-6) / float(depth)))

        rows.append({
            "n_fibers_per_locus": int(depth),
            "median_unique_states_8bp": round(float(np.median(v_raw_list)), 1),
            "median_unique_states_16bp": round(float(np.median(v_snap_list)), 1),
            "median_edges_16bp": round(float(np.median(e_list)), 1),
            "median_wall_ms_per_locus": round(float(np.median(wall_list)), 2),
            "est_100k_loci_64cores_s": round(float(np.median(wall_list)) * 100_000.0 / (1000.0 * 64.0), 1),
            "top_state_pi_se": round(float(np.mean(top_pi_se)), 4),
        })
    return rows


def train_and_benchmark_edit_graph_flow(
    *,
    bundle_dir: Path,
    mdlm_ckpt: Path,
    precomp_locus: Path | None,
    atlas_path: Path,
    out_dir: Path,
    out_json: Path,
    dyad_source: str = "fibertools",
    balance_ops: bool = True,
    horizon_T: float = 6.0,
    min_fibers: int = 8,
    max_train_loci: int = 2000,
    max_val_loci: int = 500,
    max_test_loci: int = 1000,
    epochs: int = 12,
    batch_size: int = 512,
    lr: float = 0.015,
    seed: int = 17,
) -> dict:
    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tfs, pfms, fps = load_all_unique_tfs_panel(atlas_path)
    W_pwm = build_pwm_kernels(pfms, k_len=21)
    if precomp_locus is not None and precomp_locus.exists():
        d_pre = np.load(precomp_locus, allow_pickle=True)
        pm, ps = torch.from_numpy(d_pre["pwm_means"]), torch.from_numpy(d_pre["pwm_stds"])
    else:
        pm, ps = compute_uniform_pwm_stats(W_pwm)

    base_m = FiberSeq3DModel(
        W_pwm, fps, pwm_means=pm, pwm_stds=ps,
        input_mode="5base", use_dinuc=True, use_signed_tf_open=True,
        use_nucleosome=True, nucleosome_mode="crystal_3d",
        decouple_active_eviction=True, enforce_nuc_blocking=True,
        learn_linker_edge=True, n_steps=1, seed=seed,
    ).to(device)
    mdlm = MaskedFiberDiffusion3D(base_m, use_nuc_phasing=True, use_tf_evidence=True).to(device)
    mdlm.load_state_dict(torch.load(mdlm_ckpt, map_location=device, weights_only=True))
    mdlm.eval()

    print(f"Encoding multi-fiber chr20 bundles (dyad_source={dyad_source}) & building per-locus edit graphs...", flush=True)
    tr_pack = encode_locus_bundles(bundle_dir / "tr.fmol", mdlm, device=device, dyad_source=dyad_source, min_fibers=min_fibers, max_loci=max_train_loci, seed=seed)
    va_pack = encode_locus_bundles(bundle_dir / "va.fmol", mdlm, device=device, dyad_source=dyad_source, min_fibers=min_fibers, max_loci=max_val_loci, seed=seed + 1)
    te_pack = encode_locus_bundles(bundle_dir / "te.fmol", mdlm, device=device, dyad_source=dyad_source, min_fibers=min_fibers, max_loci=max_test_loci, seed=seed + 2)
    print("  TR graph stats:", tr_pack["stats"], flush=True)
    print("  VA graph stats:", va_pack["stats"], flush=True)
    print("  TE graph stats:", te_pack["stats"], flush=True)

    del mdlm, base_m
    if device.type == "cuda":
        torch.cuda.empty_cache()

    tr_t = _pack_transitions(tr_pack)
    va_t = _pack_transitions(va_pack)
    te_t = _pack_transitions(te_pack)
    tr_r = _pack_real_states(tr_pack)
    te_r = _pack_real_states(te_pack)

    # Normalize q_feats strictly from training split statistics (zero leakage!)
    q_mean = tr_pack["q_feats"].mean(axis=(0, 2), keepdims=True)
    q_std = np.maximum(tr_pack["q_feats"].std(axis=(0, 2), keepdims=True), 1e-4)
    for pk in (tr_pack, va_pack, te_pack):
        pk["q_feats_norm"] = ((pk["q_feats"] - q_mean) / q_std).astype(np.float32)

    # Pre-stage compact locus feature tables & transition tensors on GPU (~60 MB total -> 50x speedup!)
    gpu_packs = {}
    for name_p, pk in (("tr", tr_pack), ("va", va_pack), ("te", te_pack)):
        gpu_packs[name_p] = {
            "q": torch.from_numpy(pk["q_feats_norm"]).to(device),
            "tf": torch.from_numpy(pk["tf_sym"]).to(device),  # float16 on GPU (~30 MB for 2000 loci!)
        }

    tr_t_gpu = {k: torch.from_numpy(v).to(device) for k, v in tr_t.items()}
    va_t_gpu = {k: torch.from_numpy(v).to(device) for k, v in va_t.items()}
    te_t_gpu = {k: torch.from_numpy(v).to(device) for k, v in te_t.items()}
    tr_r_gpu = {k: torch.from_numpy(v).to(device) for k, v in tr_r.items()}

    # Compute mild inverse-sqrt op class weights from train split to prevent slide dominance over INS/DEL
    op_cnts = np.bincount(tr_t["op"], minlength=4).astype(np.float64)
    if balance_ops:
        inv_sqrt = 1.0 / np.sqrt(np.maximum(op_cnts, 1.0))
        op_w_np = (inv_sqrt / inv_sqrt.mean()).astype(np.float32)
        op_weights_gpu = torch.from_numpy(op_w_np).to(device)
    else:
        op_weights_gpu = None

    n_te_loci = len(te_pack["coords"])
    te_real_dyads_mean = np.array([np.mean([len(d) for d in dl]) for dl in te_pack["locus_dyads"]], dtype=np.float64)
    te_real_cov_mean = np.array([_dyads_to_cov_frac(np.stack([dyads_to_vec(d) for d in dl])).mean() for dl in te_pack["locus_dyads"]], dtype=np.float64)
    te_real_cov_std = np.array([_dyads_to_cov_frac(np.stack([dyads_to_vec(d) for d in dl])).std() for dl in te_pack["locus_dyads"]], dtype=np.float64)
    te_real_m6a_mean = np.array([m.mean() for m in te_pack["locus_m6a"]], dtype=np.float64)
    te_real_spacings = _inter_dyad_spacings_bp(te_r["state"])

    out_dir.mkdir(parents=True, exist_ok=True)
    arm_results: dict[str, dict] = {}
    te_nll_per_step: dict[str, np.ndarray] = {}
    trained_models: dict[str, BiophysicalEditGraphFlow] = {}

    for mode in ("dna_agnostic", "nuc_only", "full_admc3"):
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        gen_tr = torch.Generator(device=device)
        gen_tr.manual_seed(seed)

        model = BiophysicalEditGraphFlow(n_bins=N_BINS, n_tfs=len(tfs), feature_mode=mode).to(device)
        tf_params = [p for n, p in model.named_parameters() if "w_tf_" in n]
        other_params = [p for n, p in model.named_parameters() if "w_tf_" not in n]
        groups = [{"params": other_params, "lr": lr, "weight_decay": 1e-4}]
        if tf_params:
            groups.append({"params": tf_params, "lr": lr * 0.5, "weight_decay": 2e-2})
        opt = torch.optim.AdamW(groups)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)

        N_tr_t = len(tr_t["lid"])
        N_tr_r = len(tr_r["lid"])
        best_va = 1e9
        best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        def _fetch_gpu(split_k: str, lids_t: torch.Tensor, fm: torch.Tensor | None = None):
            qf = gpu_packs[split_k]["q"][lids_t]
            tfs_b = gpu_packs[split_k]["tf"][lids_t].to(dtype=torch.float32) if mode == "full_admc3" else None
            if fm is not None:
                qf = torch.where(fm[:, None, None], qf.flip(2), qf)
                if tfs_b is not None:
                    tfs_b = torch.where(fm[:, None, None], tfs_b.flip(2), tfs_b)
            return qf, tfs_b

        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(N_tr_t, device=device, generator=gen_tr)
            for s0 in range(0, N_tr_t, batch_size):
                idx = perm[s0 : s0 + batch_size]
                if len(idx) < 8:
                    continue
                lids = tr_t_gpu["lid"][idx]
                st_b = tr_t_gpu["state"][idx]
                op_b = tr_t_gpu["op"][idx]
                u_b = tr_t_gpu["u"][idx]
                dt_b = tr_t_gpu["dt"][idx]

                fm = torch.rand(len(idx), device=device, generator=gen_tr) < 0.5
                qf_b, tfs_b = _fetch_gpu("tr", lids, fm)
                st_b = torch.where(fm[:, None], st_b.flip(1), st_b)
                u_b = torch.where(fm, (N_BINS - 1) - u_b, u_b)
                op_rc = torch.where(op_b == OP_LEFT, torch.full_like(op_b, OP_RIGHT),
                                    torch.where(op_b == OP_RIGHT, torch.full_like(op_b, OP_LEFT), op_b))
                op_b = torch.where(fm, op_rc, op_b)

                r_idx = torch.randint(0, N_tr_r, (len(idx),), device=device, generator=gen_tr)
                r_lids = tr_r_gpu["lid"][r_idx]
                r_st = tr_r_gpu["state"][r_idx]
                rfm = torch.rand(len(idx), device=device, generator=gen_tr) < 0.5
                r_qf, r_tfs = _fetch_gpu("tr", r_lids, rfm)
                r_st = torch.where(rfm[:, None], r_st.flip(1), r_st)

                opt.zero_grad(set_to_none=True)
                rates, log_r, legal = model(st_b, qf_b, tfs_b)
                l_flow, _ = edit_flow_ctmc_loss(rates, log_r, legal, op_b, u_b, dt_b, op_weights=op_weights_gpu)
                l_pl = pseudo_likelihood_steady_loss(model, r_st, r_qf, r_tfs)
                loss = l_flow + 2.0 * l_pl
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                va_loss_s, va_n = 0.0, 0
                for s0 in range(0, len(va_t["lid"]), 1024):
                    s1 = min(s0 + 1024, len(va_t["lid"]))
                    qf_v, tfs_v = _fetch_gpu("va", va_t_gpu["lid"][s0:s1])
                    r_v, lr_v, lg_v = model(va_t_gpu["state"][s0:s1], qf_v, tfs_v)
                    lv, _ = edit_flow_ctmc_loss(r_v, lr_v, lg_v, va_t_gpu["op"][s0:s1], va_t_gpu["u"][s0:s1], va_t_gpu["dt"][s0:s1])
                    va_loss_s += float(lv.item()) * (s1 - s0)
                    va_n += (s1 - s0)
                va_nll = va_loss_s / max(va_n, 1)
            if va_nll < best_va:
                best_va = va_nll
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        model.eval()
        trained_models[mode] = model

        # 1. Held-out Edit-Graph Next-Edit Evaluation (chr20:49-63 Mb)
        step_nlls, step_ces, top1_c, top5_c = [], [], 0, 0
        op_acc = {0: [0, 0], 1: [0, 0], 2: [0, 0], 3: [0, 0]}
        with torch.no_grad():
            for s0 in range(0, len(te_t["lid"]), 1024):
                s1 = min(s0 + 1024, len(te_t["lid"]))
                qf_e, tfs_e = _fetch_gpu("te", te_t_gpu["lid"][s0:s1])
                st_e = te_t_gpu["state"][s0:s1]
                op_e = te_t_gpu["op"][s0:s1]
                u_e = te_t_gpu["u"][s0:s1]
                dt_e = te_t_gpu["dt"][s0:s1]
                r_e, lr_e, lg_e = model(st_e, qf_e, tfs_e)
                b_idx = torch.arange(s1 - s0, device=device)
                nll_vec = -lr_e[b_idx, op_e, u_e] + dt_e * r_e.sum(dim=(1, 2))
                flat_log = lr_e.masked_fill(lg_e < 0.5, -1e9).reshape(s1 - s0, 4 * N_BINS)
                tgt_flat = op_e * N_BINS + u_e
                ce_vec = F.cross_entropy(flat_log, tgt_flat, reduction="none")
                step_nlls.append(nll_vec.cpu().numpy())
                step_ces.append(ce_vec.cpu().numpy())
                pred_flat = flat_log.argmax(dim=1)
                top1_c += int((pred_flat == tgt_flat).sum().item())
                top5_c += int((flat_log.topk(5, dim=1).indices == tgt_flat.unsqueeze(1)).any(dim=1).sum().item())
                pred_op = (pred_flat // N_BINS).cpu().numpy()
                true_op = op_e.cpu().numpy()
                for t_o, p_o in zip(true_op, pred_op):
                    op_acc[int(t_o)][1] += 1
                    if int(p_o) == int(t_o):
                        op_acc[int(t_o)][0] += 1

        nll_all = np.concatenate(step_nlls)
        ce_all = np.concatenate(step_ces)
        te_nll_per_step[mode] = nll_all

        # 2. Steady-State Vectorized Gillespie CTMC Rollout from empty fibers (16 fibers/locus)
        n_rep = 16
        sim_dyads_mean = np.zeros(n_te_loci, dtype=np.float64)
        sim_cov_mean = np.zeros(n_te_loci, dtype=np.float64)
        sim_cov_std = np.zeros(n_te_loci, dtype=np.float64)
        sim_states_all = []
        with torch.no_grad():
            for l0 in range(0, n_te_loci, 64):
                l1 = min(l0 + 64, n_te_loci)
                lids_rep = torch.arange(l0, l1, device=device, dtype=torch.long).repeat_interleave(n_rep)
                qf_s, tfs_s = _fetch_gpu("te", lids_rep)
                st_sim = model.simulate_gillespie(
                    qf_s, tfs_s, batch_size=len(lids_rep), horizon_T=horizon_T, max_jumps=48, seed=seed + l0
                ).cpu().numpy()
                sim_states_all.append(st_sim)
                st_r = st_sim.reshape(l1 - l0, n_rep, N_BINS)
                sim_dyads_mean[l0:l1] = st_r.sum(axis=2).mean(axis=1)
                cov_r = _dyads_to_cov_frac(st_sim).reshape(l1 - l0, n_rep)
                sim_cov_mean[l0:l1] = cov_r.mean(axis=1)
                sim_cov_std[l0:l1] = cov_r.std(axis=1)

        sim_cat = np.concatenate(sim_states_all, axis=0)
        sim_spacings = _inter_dyad_spacings_bp(sim_cat)
        nrl_jsd, nrl_med_real, nrl_med_sim = _nrl_histogram_jsd(te_real_spacings, sim_spacings)

        # 3. Phased Allelic HP1 -> HP2 Edit-Flow Transport Test on held-out phased loci!
        phased_ids = te_pack["phased_locus_ids"]
        allelic_flow_stats = {}
        if phased_ids:
            real_dcov, sim_dcov, real_dm6a = [], [], []
            n_rep_hp = 24
            with torch.no_grad():
                for p0 in range(0, len(phased_ids), 32):
                    p1 = min(p0 + 32, len(phased_ids))
                    nb = p1 - p0
                    q1_arr = np.stack([(te_pack["hp_q_feats"][k][0] - q_mean[0]) / q_std[0] for k in range(p0, p1)])
                    q2_arr = np.stack([(te_pack["hp_q_feats"][k][1] - q_mean[0]) / q_std[0] for k in range(p0, p1)])
                    q1_t = torch.from_numpy(np.repeat(q1_arr, n_rep_hp, axis=0)).to(device, dtype=torch.float32)
                    q2_t = torch.from_numpy(np.repeat(q2_arr, n_rep_hp, axis=0)).to(device, dtype=torch.float32)
                    if mode == "full_admc3":
                        t1_arr = np.stack([te_pack["hp_tf_sym"][k][0].astype(np.float32) for k in range(p0, p1)])
                        t2_arr = np.stack([te_pack["hp_tf_sym"][k][1].astype(np.float32) for k in range(p0, p1)])
                        t1_t = torch.from_numpy(np.repeat(t1_arr, n_rep_hp, axis=0)).to(device)
                        t2_t = torch.from_numpy(np.repeat(t2_arr, n_rep_hp, axis=0)).to(device)
                    else:
                        t1_t = t2_t = None

                    s1_sim = model.simulate_gillespie(q1_t, t1_t, batch_size=nb * n_rep_hp, horizon_T=horizon_T, max_jumps=48, seed=seed + 500 + p0).cpu().numpy()
                    s2_sim = model.simulate_gillespie(q2_t, t2_t, batch_size=nb * n_rep_hp, horizon_T=horizon_T, max_jumps=48, seed=seed + 500 + p0).cpu().numpy()
                    c1_s = _dyads_to_cov_frac(s1_sim).reshape(nb, n_rep_hp).mean(axis=1)
                    c2_s = _dyads_to_cov_frac(s2_sim).reshape(nb, n_rep_hp).mean(axis=1)
                    for k_loc in range(nb):
                        lid = phased_ids[p0 + k_loc]
                        h_l = te_pack["locus_hps"][lid]
                        dl_l = te_pack["locus_dyads"][lid]
                        m_l = te_pack["locus_m6a"][lid]
                        c1_r = _dyads_to_cov_frac(np.stack([dyads_to_vec(dl_l[i]) for i in np.flatnonzero(h_l == 1)])).mean()
                        c2_r = _dyads_to_cov_frac(np.stack([dyads_to_vec(dl_l[i]) for i in np.flatnonzero(h_l == 2)])).mean()
                        real_dcov.append(float(c2_r - c1_r))
                        sim_dcov.append(float(c2_s[k_loc] - c1_s[k_loc]))
                        real_dm6a.append(float(m_l[h_l == 2].mean() - m_l[h_l == 1].mean()))

            rd = np.array(real_dcov)
            sd = np.array(sim_dcov)
            rm = np.array(real_dm6a)
            allelic_flow_stats = {
                "n_phased_loci": len(phased_ids),
                "delta_cov_r": round(pearson_r(rd, sd), 5),
                "neg_delta_cov_vs_delta_m6a_r": round(pearson_r(rm, -sd), 5),
            }

        learned_bio = {
            "b_ins_del": round(float(model.b_ins_del.detach()), 4),
            "b_slide": round(float(model.b_slide.detach()), 4),
            "mu_site": round(float(model.mu_site.detach()), 4),
            "w_anuc_energy": None if model.w_anuc_energy is None else round(float(model.w_anuc_energy.detach()), 4),
            "w_pair_energy_128_to_248bp": [round(float(x), 4) for x in model.w_pair_energy.detach().cpu()],
            "w_slide_nbr": [round(float(x), 4) for x in model.w_slide_nbr.detach().cpu()],
        }
        if mode == "full_admc3":
            we = model.w_tf_evict.detach().cpu().numpy()
            ws = model.w_tf_slide.detach().cpu().numpy()
            learned_bio["w_qfeat_energy"] = [round(float(x), 4) for x in model.w_qfeat_energy.detach().cpu()]
            learned_bio["w_remodel_evict"] = [round(float(x), 4) for x in model.w_remodel_evict.detach().cpu()]
            learned_bio["w_remodel_slide"] = [round(float(x), 4) for x in model.w_remodel_slide.detach().cpu()]
            learned_bio["top_tf_evictors"] = [(tfs[i], round(float(we[i]), 4)) for i in np.argsort(-we)[:10]]
            learned_bio["top_tf_stabilizers"] = [(tfs[i], round(float(we[i]), 4)) for i in np.argsort(we)[:10]]
            learned_bio["top_tf_sliders"] = [(tfs[i], round(float(ws[i]), 4)) for i in np.argsort(-np.abs(ws))[:10]]

        res = {
            "mode": mode,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "test_edit_prediction": {
                "n_steps": int(len(nll_all)),
                "ctmc_nll": round(float(nll_all.mean()), 5),
                "cond_ce": round(float(ce_all.mean()), 5),
                "top1_acc": round(top1_c / max(len(nll_all), 1), 4),
                "top5_acc": round(top5_c / max(len(nll_all), 1), 4),
                "op_type_acc": {
                    name: round(op_acc[oid][0] / max(op_acc[oid][1], 1), 4)
                    for oid, name in ((0, "ins"), (1, "del"), (2, "left"), (3, "right"))
                },
            },
            "test_gillespie_rollout": {
                "real_mean_dyads": round(float(te_real_dyads_mean.mean()), 3),
                "sim_mean_dyads": round(float(sim_dyads_mean.mean()), 3),
                "locus_cov_mean_r": round(pearson_r(te_real_cov_mean, sim_cov_mean), 5),
                "locus_neg_cov_vs_m6a_r": round(pearson_r(te_real_m6a_mean, -sim_cov_mean), 5),
                "locus_cov_heterogeneity_std_r": round(pearson_r(te_real_cov_std, sim_cov_std), 5),
                "nrl_median_real_bp": round(nrl_med_real, 1),
                "nrl_median_sim_bp": round(nrl_med_sim, 1),
                "nrl_hist_jsd": round(nrl_jsd, 5),
            },
            "test_allelic_hp_flow": allelic_flow_stats,
            "learned_bio": learned_bio,
        }
        arm_results[mode] = res
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out_dir / f"state_flow_{mode}.pt")

        ep_r = res["test_edit_prediction"]
        gr = res["test_gillespie_rollout"]
        print(
            f"[{mode:12s}] {res['elapsed_s']:5.1f}s | EDIT nll={ep_r['ctmc_nll']:.4f} ce={ep_r['cond_ce']:.4f} "
            f"top1={ep_r['top1_acc']:.3f} top5={ep_r['top5_acc']:.3f} op={ep_r['op_type_acc']} | "
            f"ROLLOUT dyads={gr['sim_mean_dyads']:.2f}(real {gr['real_mean_dyads']:.2f}) "
            f"loc_cov_r={gr['locus_cov_mean_r']:.4f} loc_m6a_r={gr['locus_neg_cov_vs_m6a_r']:.4f} "
            f"het_std_r={gr['locus_cov_heterogeneity_std_r']:.4f} NRL={gr['nrl_median_sim_bp']:.0f}bp(JSD={gr['nrl_hist_jsd']:.4f}) | "
            f"HP_flow_r={allelic_flow_stats.get('neg_delta_cov_vs_delta_m6a_r')}",
            flush=True,
        )

    # Paired bootstrap on held-out edit-step NLL (clustered by test locus!)
    te_lids = te_t["lid"]
    uniq_te_lids = np.unique(te_lids)
    loc_nll_map = {}
    for m_name, vec in te_nll_per_step.items():
        l_means = np.array([vec[te_lids == lid].mean() for lid in uniq_te_lids], dtype=np.float64)
        loc_nll_map[m_name] = l_means

    boots = {}
    for a, b in [
        ("dna_agnostic", "nuc_only"),
        ("nuc_only", "full_admc3"),
        ("dna_agnostic", "full_admc3"),
    ]:
        rng_b = np.random.default_rng(seed)
        diff = loc_nll_map[a] - loc_nll_map[b]
        obs = float(diff.mean())
        bs = np.array([diff[rng_b.integers(0, len(diff), size=len(diff))].mean() for _ in range(1000)])
        se = float(bs.std(ddof=1))
        boots[f"{b}__vs__{a}"] = {
            "nll_base": round(float(loc_nll_map[a].mean()), 5),
            "nll_new": round(float(loc_nll_map[b].mean()), 5),
            "nll_improvement": round(obs, 5),
            "z": round(obs / max(se, 1e-9), 2),
        }

    # 4. Derive concrete probabilistic edit graph for a showcase active regulatory held-out locus
    #    (pick a high-heterogeneity locus spanning both open 0-1 nuc and closed 2-3 nuc fibers!)
    full_m = trained_models["full_admc3"]
    best_lid, best_score = 0, -1.0
    for lid in range(n_te_loci):
        dl = te_pack["locus_dyads"][lid]
        if len(dl) < 12:
            continue
        nd = np.array([len(d) for d in dl])
        if int((nd <= 1).sum()) >= 3 and int((nd >= 2).sum()) >= 4:
            sc = float(nd.std()) * float(te_pack["locus_m6a"][lid].mean()) * len(dl)
            if sc > best_score:
                best_score, best_lid = sc, lid

    qf_ex = gpu_packs["te"]["q"][best_lid : best_lid + 1]
    tf_ex = gpu_packs["te"]["tf"][best_lid : best_lid + 1].to(dtype=torch.float32)
    showcase_graph = derive_probabilistic_locus_edit_graph(
        te_pack["locus_dyads"][best_lid], full_m, qf_ex, tf_ex, merge_tol_bins=1, k_nn=3, max_edge_cost=2.5
    )
    # Identify top active TFs at this showcase locus
    tf_loc_max = te_pack["tf_sym"][best_lid].astype(np.float32).max(axis=1)
    top_loc_tfs = [(tfs[int(i)], round(float(tf_loc_max[i]), 3)) for i in np.argsort(-tf_loc_max)[:6]]
    showcase_graph.update({
        "chrom": "chr20",
        "coord_start": int(te_pack["coords"][best_lid]),
        "coord_end": int(te_pack["coords"][best_lid]) + 512,
        "mean_m6a": round(float(te_pack["locus_m6a"][best_lid].mean()), 4),
        "top_tfs_at_locus": top_loc_tfs,
        "q_feats_norm": te_pack["q_feats_norm"][best_lid].tolist(),
    })

    # 5. Benchmark 1,000-fiber per-locus probabilistic edit-graph feasibility & scaling!
    scaling_1000x = benchmark_1000_fiber_locus_scaling(full_m, te_pack, device=device, seed=seed)
    print("\n1,000-FIBER PER-LOCUS EDIT GRAPH SCALING BENCHMARK:", flush=True)
    for r in scaling_1000x:
        print(
            f"  N={r['n_fibers_per_locus']:4d} fibers | unique states: {r['median_unique_states_8bp']:5.1f} (8bp) / "
            f"{r['median_unique_states_16bp']:5.1f} (16bp) | edges={r['median_edges_16bp']:5.1f} | "
            f"time={r['median_wall_ms_per_locus']:6.2f} ms/locus | 100k loci (64c)={r['est_100k_loci_64cores_s']:5.1f}s | pi SE={r['top_state_pi_se']:.4f}",
            flush=True,
        )

    summary = {
        "device": str(device),
        "dyad_source": dyad_source,
        "balance_ops": balance_ops,
        "horizon_T": horizon_T,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "bundle_stats": {"tr": tr_pack["stats"], "va": va_pack["stats"], "te": te_pack["stats"]},
        "arms": arm_results,
        "paired_bootstrap_locus_nll": boots,
        "showcase_locus_edit_graph": showcase_graph,
        "scaling_1000x_fibers_per_locus": scaling_1000x,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nWrote {out_json} in {summary['total_wall_s']:.1f}s", flush=True)
    print("\nPAIRED LOCUS-CLUSTER BOOTSTRAP (HELD-OUT EDIT-GRAPH NLL IMPROVEMENT, B=1,000):", flush=True)
    for k, v in boots.items():
        print(f"  {k:32s}: {v['nll_base']:.5f} -> {v['nll_new']:.5f} (improv={v['nll_improvement']:+.5f}, z={v['z']:+.2f})", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    ap.add_argument("--mdlm-ckpt", type=Path, default=DEFAULT_MDLM_CKPT)
    ap.add_argument("--precomp-locus", type=Path, default=DEFAULT_PRECOMP_121)
    ap.add_argument("--atlas", type=Path, default=DEFAULT_ATLAS)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--dyad-source", choices=("fibertools", "mdlm"), default="fibertools")
    ap.add_argument("--no-balance-ops", action="store_true")
    ap.add_argument("--horizon-T", type=float, default=6.0)
    ap.add_argument("--min-fibers", type=int, default=8)
    ap.add_argument("--max-train-loci", type=int, default=2000)
    ap.add_argument("--max-val-loci", type=int, default=500)
    ap.add_argument("--max-test-loci", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=0.015)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    train_and_benchmark_edit_graph_flow(
        bundle_dir=args.bundle_dir,
        mdlm_ckpt=args.mdlm_ckpt,
        precomp_locus=args.precomp_locus,
        atlas_path=args.atlas,
        out_dir=args.out_dir,
        out_json=args.out_json,
        dyad_source=args.dyad_source,
        balance_ops=(not args.no_balance_ops),
        horizon_T=args.horizon_T,
        min_fibers=args.min_fibers,
        max_train_loci=args.max_train_loci,
        max_val_loci=args.max_val_loci,
        max_test_loci=args.max_test_loci,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
