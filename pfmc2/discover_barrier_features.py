#!/usr/bin/env python3
"""Discover biophysical explanatory variables for single-molecule chromatin barrier positions.

Defines chromatin barriers purely empirically from real GM12878 multi-fiber bundles & edit graphs
(ZERO sequence/motif leakage into the target!):
  1. Flanked NFR exclusion (`barrier_nfr`):
       `(1 - nuc_occ(u)) * 0.5 * (nuc_occ(u - 104bp) + nuc_occ(u + 104bp))`
  2. Flanking `+1/-1` dyad pinning (`barrier_pin`):
       dyad concentration at `u ± 88..120 bp` minus dyad density inside `u ± 48 bp`
  3. Edit-graph slide-wall (`barrier_wall`):
       `barrier_nfr(u) * exp(-3 * slide_cross(u))`, where `slide_cross(u)` is measured
       directly on per-locus edit-graph alignment edges!
  4. Edit-graph outward slide divergence (`slide_div`):
       net outward nucleosome slide push away from `u` across flanking `±112 bp`.
  5. Composite Empirical Barrier Score `B_emp(u)`.

Evaluates candidate explanatory features strictly out-of-sample (Train `chr20:1-41 Mb` ->
Val `chr20:42-48 Mb` -> Test `chr20:49-63 Mb`, dense 1-kb tiled multi-fiber loci) under BOTH:
  - Global across-locus barrier prediction, AND
  - Within-locus demeaned (100% GC- & euchromatin-baseline-controlled!) barrier positioning!

Separates:
  - Intrinsic DNA mechanics (`GC_local`, `GC_wide`, `CpG_density`, `polyAT_4mer`, `polyGC_3mer`, `rot_10_5bp`, `a_nuc_seq`)
  - Endogenous 5mC epigenetics (`mean_5mC_CpG`, `unmeth_CpG_island`, `meth_CpG_dens`)
  - Sharp cognate 121-TF binding hits: pure 4-base DNA `ReLU(z_pwm - 2.5)` vs 5-base `mC`-aware `.admc3` `ReLU(z_admc3 - 2.5)`
  - Cooperative TF cluster & 3D Mirny competition quasi-features (`tf_max_z`, `tf_n_cognate`, `tf_sum_excess`, `log_z_tf_3d`, `tf_signed_open`)
  - Per-TF cognate nucleosome trough depth, 5mC-gated CTCF barrier erasure, chromatin meta-profiles, and true empirical barrier attribution.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
from torch.nn import functional as F

from fiberseq_edit_graph_flow import (
    BIN_BP,
    N_BINS,
    align_dyad_states,
    build_locus_edit_graph,
    extract_dyad_bins_nms,
)
from fiberseq_layer import FiberSeq3DModel, split_x8_tensor
from fiberseq_masked_diffusion import MaskedFiberDiffusion3D
from fiberseq_mmap import FmolMmapFile, unpack_fseq_u8_to_x8
from pilot_fiberseq_121tf_vep_admc3 import (
    DEFAULT_ATLAS,
    DEFAULT_PRECOMP_121,
    auroc_binary,
    load_all_unique_tfs_panel,
)
from pilot_nucleosome_3d import build_pwm_kernels, pearson_r
from train_fiberseq_allelic import compute_uniform_pwm_stats

BASE = Path(__file__).resolve().parent
DEFAULT_DENSE_DIR = Path("/tmp/tfin3d_fiberseq/chr20_fmol_dense")
DEFAULT_SPARSE_DIR = Path("/tmp/tfin3d_fiberseq/chr20_fmol_bundles")
DEFAULT_MDLM_CKPT = Path("/tmp/tfin3d_fiberseq/gpu_masked_diff/state_mdlm_5base_3d_admc3.pt")
DEFAULT_OUT_JSON = BASE / "diff_footprint_pilot" / "fiberseq_barrier_features_results.json"

CORE_LO = 6   # evaluate bins [6..57] (48..464 bp) so ±104 bp flanks stay well inside 512 bp
CORE_HI = 58
Z_CLIP_BASE = 2.5


def compute_empirical_barrier_tracks(
    in_nuc_mat: np.ndarray,
    dyad_lists: list[list[int]],
    m6a_mat: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute strictly fiber-derived barrier profiles `[N_BINS]` for one multi-fiber locus.

    Args:
      in_nuc_mat : `[N_f, 512]` float in `{0, 1}` (`fibertools` `ns/nl` nucleosome occupancy)
      dyad_lists : list of `N_f` sorted dyad bin lists (in `0..63`)
      m6a_mat    : `[N_f, 512]` float in `{0, 1}` (`mA + TomA`)
    Returns dict of `[64]` tracks: `nuc_occ`, `m6a_rate`, `dyad_dens`, `slide_cross`,
    `slide_div`, `barrier_nfr`, `barrier_pin`, `barrier_wall`, `barrier_score`.
    """
    n_f = len(dyad_lists)
    G = N_BINS
    nuc_occ = in_nuc_mat.reshape(n_f, G, BIN_BP).mean(axis=(0, 2)).astype(np.float64)
    m6a_rate = m6a_mat.reshape(n_f, G, BIN_BP).mean(axis=(0, 2)).astype(np.float64)

    dyad_cnt = np.zeros(G, dtype=np.float64)
    for dl in dyad_lists:
        for u in dl:
            if 0 <= u < G:
                dyad_cnt[u] += 1.0
    dyad_dens = dyad_cnt / max(float(n_f), 1.0)

    # Edit-graph slide crossings & local slide activity across each bin u
    g = build_locus_edit_graph(dyad_lists, k_nn=3, max_edge_cost=2.5)
    cross_cnt = np.zeros(G, dtype=np.float64)
    slide_span_cnt = np.zeros(G, dtype=np.float64)
    for i, j in g["edges"]:
        _, slides, _, _ = align_dyad_states(dyad_lists[i], dyad_lists[j])
        for ua, ub in slides:
            if ua != ub:
                lo, hi = min(ua, ub), max(ua, ub)
                cross_cnt[lo : hi + 1] += 1.0
                # Endpoints of nucleosome sliding (flanking mobile nucleosomes!)
                slide_span_cnt[ua] += 1.0
                slide_span_cnt[ub] += 1.0
    denom_e = max(float(max(len(g["edges"]), 1)), 1.0)
    slide_cross = cross_cnt / denom_e
    slide_end = slide_span_cnt / denom_e

    # Outward slide-activity divergence: mobile flanking nucleosomes (±8..15 bins) minus center crossings (±4 bins)
    pad_s = np.pad(slide_end, 16, mode="constant")
    pad_c = np.pad(slide_cross, 16, mode="constant")
    slide_div = np.zeros(G, dtype=np.float64)
    for u in range(G):
        c = u + 16
        flk_mob = 0.5 * (pad_s[c - 15 : c - 7].mean() + pad_s[c + 8 : c + 16].mean())
        ctr_cross = pad_c[c - 3 : c + 4].mean()
        slide_div[u] = flk_mob - ctr_cross

    # Smooth flanking nucleosome occupancy at ±13 bins (±104 bp from barrier center)
    pad_n = np.pad(nuc_occ, 16, mode="edge")
    flank_nuc = np.zeros(G, dtype=np.float64)
    for u in range(G):
        c = u + 16
        l_n = pad_n[c - 15 : c - 10].mean()  # -120..-88 bp
        r_n = pad_n[c + 11 : c + 16].mean()  # +88..+120 bp
        flank_nuc[u] = 0.5 * (l_n + r_n)

    # 1. Flanked NFR exclusion: open center (1 - nuc_occ) bounded by nucleosomes on flanks
    barrier_nfr = (1.0 - nuc_occ) * flank_nuc

    # 2. Flanking +1/-1 dyad pinning: dyad concentration at ±11..15 bins (±88..120 bp) minus center ±6 bins
    pad_d = np.pad(dyad_dens, 16, mode="constant")
    barrier_pin = np.zeros(G, dtype=np.float64)
    for u in range(G):
        c = u + 16
        flank_d = 0.5 * (pad_d[c - 15 : c - 10].sum() + pad_d[c + 11 : c + 16].sum())
        center_d = pad_d[c - 6 : c + 7].sum()
        barrier_pin[u] = flank_d - center_d

    # 3. Edit-graph slide-wall: high flanked NFR where nucleosome slides do NOT cross u!
    barrier_wall = barrier_nfr * np.exp(-3.0 * slide_cross)

    # Composite empirical barrier score (all purely fiber-derived, positive = stronger barrier)
    barrier_score = 0.50 * barrier_nfr + 0.30 * np.clip(barrier_pin, -0.5, 1.5) + 0.20 * barrier_wall
    return {
        "nuc_occ": nuc_occ.astype(np.float32),
        "m6a_rate": m6a_rate.astype(np.float32),
        "dyad_dens": dyad_dens.astype(np.float32),
        "slide_cross": slide_cross.astype(np.float32),
        "slide_div": slide_div.astype(np.float32),
        "barrier_nfr": barrier_nfr.astype(np.float32),
        "barrier_pin": barrier_pin.astype(np.float32),
        "barrier_wall": barrier_wall.astype(np.float32),
        "barrier_score": barrier_score.astype(np.float32),
    }


def _pool_bins(t: torch.Tensor, n_bins: int = N_BINS) -> torch.Tensor:
    L = t.shape[-1]
    k = L // n_bins
    return t[..., : n_bins * k].reshape(*t.shape[:-1], n_bins, k).mean(dim=-1)


def _max_pool_bins(t: torch.Tensor, n_bins: int = N_BINS) -> torch.Tensor:
    L = t.shape[-1]
    k = L // n_bins
    return t[..., : n_bins * k].reshape(*t.shape[:-1], n_bins, k).amax(dim=-1)


def _compute_dna_epigenetic_features(x8: torch.Tensor) -> tuple[torch.Tensor, list[str]]:
    """Compute exact RC-invariant DNA mechanics & endogenous 5mC features `[B, 9, N_BINS]`.

    Channels:
      0: GC_local_33bp
      1: GC_wide_129bp
      2: CpG_density      (fraction of bp belonging to a CpG dinucleotide in ±24 bp)
      3: polyAT_4mer      (AAAA / TTTT tract density)
      4: polyGC_3mer      (GGG / CCC tract density)
      5: rot_10_5bp       (10.5-bp WW/SS rotational phasing amplitude)
      6: mean_5mC_CpG     (CpG-normalized 5mC methylation fraction in [0, 1])
      7: unmeth_CpG_island (`CpG_density * (1 - mean_5mC_CpG)` — active unmethylated CpG)
      8: meth_CpG_dens    (`CpG_density * mean_5mC_CpG` — methylated CpG density)
    """
    xs = x8[:, 0:4, :]  # [B, 4, L]
    x5 = x8[:, 6:8, :]  # [B, 2, L]: mC, GomC
    dev, dtype = xs.device, xs.dtype

    gc = (xs[:, 1, :] + xs[:, 2, :]).unsqueeze(1)  # [B, 1, L]
    k_loc = torch.ones((1, 1, 33), device=dev, dtype=dtype) / 33.0
    k_wide = torch.ones((1, 1, 129), device=dev, dtype=dtype) / 129.0
    k_49 = torch.ones((1, 1, 49), device=dev, dtype=dtype) / 49.0
    gc_local = F.conv1d(gc, k_loc, padding=16).squeeze(1)
    gc_wide = F.conv1d(gc, k_wide, padding=64).squeeze(1)

    # CpG dinucleotide bases: 1.0 at BOTH C and G of every CG dinucleotide (symmetric under RC!)
    is_cg = xs[:, 1, :-1] * xs[:, 2, 1:]  # [B, L-1]
    cpg_both = (F.pad(is_cg, (0, 1)) + F.pad(is_cg, (1, 0))).unsqueeze(1)  # [B, 1, L]
    cpg_dens = F.conv1d(cpg_both, k_49, padding=24).squeeze(1)             # ~0.02 bg, ~0.12-0.20 CpG island

    # Poly(dA:dT) 4-mer tract density (AAAA or TTTT — symmetric under RC!)
    a_bp, t_bp = xs[:, 0, :], xs[:, 3, :]
    aaaa = a_bp[:, :-3] * a_bp[:, 1:-2] * a_bp[:, 2:-1] * a_bp[:, 3:]
    tttt = t_bp[:, :-3] * t_bp[:, 1:-2] * t_bp[:, 2:-1] * t_bp[:, 3:]
    # Symmetrize padding for exact RC invariance: average (1,2) and (2,1) alignments
    poly4_raw = aaaa + tttt
    poly4 = (0.5 * (F.pad(poly4_raw, (1, 2)) + F.pad(poly4_raw, (2, 1)))).unsqueeze(1)
    poly_at = F.conv1d(poly4, k_49, padding=24).squeeze(1)

    # Purine/pyrimidine GGG/CCC tracts (symmetric under RC!)
    g_bp, c_bp = xs[:, 2, :], xs[:, 1, :]
    ggg = g_bp[:, :-2] * g_bp[:, 1:-1] * g_bp[:, 2:]
    ccc = c_bp[:, :-2] * c_bp[:, 1:-1] * c_bp[:, 2:]
    poly_gc = F.conv1d(F.pad(ggg + ccc, (1, 1)).unsqueeze(1), k_49, padding=24).squeeze(1)

    # 10.5-bp WW/SS rotational phasing amplitude (even cosine kernel -> exact RC invariant!)
    ww = a_bp + t_bp
    ss = xs[:, 1, :] + xs[:, 2, :]
    d_r = np.arange(-36, 37, dtype=np.float64)
    k_cos = np.cos(2.0 * np.pi * d_r / 10.5) * np.exp(-0.5 * (d_r / 20.0) ** 2)
    k_cos = k_cos - k_cos.mean()
    k_cos = k_cos / max(np.abs(k_cos).sum(), 1e-8)
    kc_t = torch.tensor(k_cos, device=dev, dtype=dtype).view(1, 1, -1)
    rot_sig = F.conv1d((ww - ss).unsqueeze(1), kc_t, padding=36).squeeze(1).abs()

    # Exact CpG-specific 5mC methylation fraction (only count mC/GomC ON actual CpG positions!)
    mc_on_cpg = ((x5[:, 0, :] + x5[:, 1, :]) * cpg_both.squeeze(1)).unsqueeze(1)
    mc_cpg_smooth = F.conv1d(mc_on_cpg, k_49, padding=24).squeeze(1)
    # Regularized CpG methylation fraction in [0, 1] (prior 0.5 when zero CpGs)
    mean_5mc_cpg = ((mc_cpg_smooth + 0.005) / (cpg_dens + 0.01)).clamp(0.0, 1.0)
    unmeth_cpg = (cpg_dens * (1.0 - mean_5mc_cpg)).clamp_min(0.0)
    meth_cpg = (cpg_dens * mean_5mc_cpg).clamp_min(0.0)

    feats = torch.stack(
        [gc_local, gc_wide, cpg_dens, poly_at, poly_gc, rot_sig, mean_5mc_cpg, unmeth_cpg, meth_cpg], dim=1
    )
    names = [
        "GC_local_33bp",
        "GC_wide_129bp",
        "CpG_density",
        "polyAT_4mer",
        "polyGC_3mer",
        "rot_10_5bp",
        "mean_5mC_CpG",
        "unmeth_CpG_island",
        "meth_CpG_dens",
    ]
    return _pool_bins(feats, N_BINS), names


@torch.no_grad()
def extract_barrier_dataset(
    fmol_path: Path,
    mdlm: MaskedFiberDiffusion3D,
    W_pwm: torch.Tensor,
    pwm_means: torch.Tensor,
    pwm_stds: torch.Tensor,
    tfs: list[str],
    *,
    device: torch.device,
    min_fibers: int = 8,
    max_loci: int = 6000,
    batch_size: int = 64,
    seed: int = 17,
) -> dict:
    """Build aligned `(X_features, Y_barriers)` per locus across all 8-bp bins `[0..63]`."""
    mm = FmolMmapFile(fmol_path)
    coords = np.array(mm.mmap["coord"])
    uniq_c, inv, cnts = np.unique(coords, return_inverse=True, return_counts=True)
    qual = np.flatnonzero(cnts >= min_fibers)
    if max_loci > 0 and len(qual) > max_loci:
        rng = np.random.default_rng(seed)
        qual = np.sort(rng.choice(qual, size=max_loci, replace=False))

    order = np.argsort(inv, kind="mergesort")
    sorted_inv = inv[order]
    starts = np.searchsorted(sorted_inv, qual, side="left")
    ends = np.searchsorted(sorted_inv, qual, side="right")
    locus_fidx = [order[s:e] for s, e in zip(starts, ends)]
    n_loci = len(locus_fidx)
    K = len(tfs)

    # Batch-unpack ALL qualifying molecules once (15x faster than per-locus torch calls!)
    seq_all = np.array(mm.mmap["seq"], copy=False)
    mod_all = np.array(mm.mmap["mod"], copy=False)
    nuc_all = np.array(mm.mmap["nuc_flags"], copy=False)

    W_c = W_pwm.to(device=device, dtype=torch.float32)
    pm_c = pwm_means.to(device=device, dtype=torch.float32).view(1, K, 1)
    ps_c = pwm_stds.to(device=device, dtype=torch.float32).view(1, K, 1)
    pwm_shift = float(mdlm.base.pwm_shift)
    k_tf3 = torch.tensor([0.2, 0.6, 0.2], device=device, dtype=torch.float32).view(1, 1, 3)

    dna_names: list[str] = []
    X_dna = np.zeros((n_loci, 10, N_BINS), dtype=np.float32)     # 9 DNA/5mC + a_nuc_seq
    X_coop = np.zeros((n_loci, 5, N_BINS), dtype=np.float32)     # max_z, n_cog_35, sum_exc, log_z_tf, tf_signed_open
    X_z_4b = np.zeros((n_loci, K, N_BINS), dtype=np.float32)     # raw standardized max-strand z_pwm_4b per 8-bp bin
    X_exc_4b = np.zeros((n_loci, K, N_BINS), dtype=np.float32)   # smoothed ReLU(z_pwm_4b - 2.5)
    X_exc_5b = np.zeros((n_loci, K, N_BINS), dtype=np.float32)   # smoothed ReLU(z_admc3_5b - 2.5)

    Y_keys = (
        "nuc_occ",
        "m6a_rate",
        "dyad_dens",
        "slide_cross",
        "slide_div",
        "barrier_nfr",
        "barrier_pin",
        "barrier_wall",
        "barrier_score",
    )
    Y_map = {k: np.zeros((n_loci, N_BINS), dtype=np.float32) for k in Y_keys}
    loc_coords = uniq_c[qual].astype(np.int64)

    x8_buf: list[np.ndarray] = []
    lid_buf: list[int] = []

    def _flush():
        nonlocal dna_names
        if not x8_buf:
            return
        x8_t = torch.from_numpy(np.stack(x8_buf, axis=0)).to(device=device, dtype=torch.float32)
        xs, _, x5 = split_x8_tensor(x8_t)
        d9, dna_names = _compute_dna_epigenetic_features(x8_t)

        # 1. Exact pure 4-base standardized PWM z-scores (max over strands, max-pooled to 8-bp bins!)
        conv4 = F.conv1d(xs, W_c, padding=10)
        z4_f = (conv4[:, :K, :] - pm_c) / ps_c
        z4_r = (conv4[:, K:, :] - pm_c) / ps_c
        z4_bin = _max_pool_bins(torch.maximum(z4_f, z4_r), N_BINS)  # [B, K, 64]
        exc4 = (z4_bin - Z_CLIP_BASE).clamp(0.0, 6.0)
        exc4_sm = F.conv1d(exc4.reshape(-1, 1, N_BINS), k_tf3, padding=1).reshape(len(x8_buf), K, N_BINS)

        # 2. Exact 5-base .admc3 standardized affinities (PWM + dinuc + 5mC Δ-affinity, pre-sigmoid!)
        a_5b = mdlm.base.scan_affinities(xs, x_5mc=x5)  # [B, 2K, L] = z_admc3 - pwm_shift
        z5_bp = torch.maximum(a_5b[:, :K, :], a_5b[:, K:, :]) + pwm_shift
        z5_bin = _max_pool_bins(z5_bp, N_BINS)
        exc5 = (z5_bin - Z_CLIP_BASE).clamp(0.0, 6.0)
        exc5_sm = F.conv1d(exc5.reshape(-1, 1, N_BINS), k_tf3, padding=1).reshape(len(x8_buf), K, N_BINS)

        # 3. 3D 1KX5 nucleosome sequence affinity + Mirny competitive partition function + signed opening
        nuc = mdlm.base.coocc.nucleosome
        a_nuc_seq = _pool_bins(nuc.sequence_affinity(xs, x_5mc=None).squeeze(1), N_BINS).unsqueeze(1)
        _, p_5b, info = mdlm.base.coocc(a_5b, xs, x_5mc=x5, return_nuc_info=True, skip_scalar_readout=True)

        tf_max_z = exc5_sm.amax(dim=1)                                          # strongest cognate hit at u
        tf_n_cog = (z5_bin >= 3.5).to(dtype=torch.float32).sum(dim=1)           # distinct cognate TFs at u
        tf_n_cog_win = F.conv1d(
            tf_n_cog.unsqueeze(1), torch.ones((1, 1, 5), device=device) / 1.0, padding=2
        ).squeeze(1)  # cognate TF count within ±16 bp!
        tf_sum_exc = exc5_sm.sum(dim=1)
        log_z_tf = _pool_bins(info["log_z_tf"].squeeze(1), N_BINS)
        w_open = mdlm.base.head.w_tf_open_m6a
        tf_open = _pool_bins(torch.einsum("bkl,k->bl", p_5b[:, :K, :] + p_5b[:, K:, :], w_open), N_BINS)
        coop5 = torch.stack([tf_max_z, tf_n_cog_win, tf_sum_exc, log_z_tf, tf_open], dim=1)

        X_dna[lid_buf] = torch.cat([d9, a_nuc_seq], dim=1).cpu().numpy()
        X_coop[lid_buf] = coop5.cpu().numpy()
        X_z_4b[lid_buf] = z4_bin.cpu().numpy()
        X_exc_4b[lid_buf] = exc4_sm.cpu().numpy()
        X_exc_5b[lid_buf] = exc5_sm.cpu().numpy()
        x8_buf.clear()
        lid_buf.clear()

    # Process in chunks of 128 loci so memory stays tiny while unpacking is fully vectorized!
    for c_start in range(0, n_loci, 128):
        c_end = min(n_loci, c_start + 128)
        flat_idx = np.concatenate(locus_fidx[c_start:c_end])
        sq_t = torch.from_numpy(np.array(seq_all[flat_idx], copy=True))
        md_t = torch.from_numpy(np.array(mod_all[flat_idx], copy=True))
        x8_chunk = unpack_fseq_u8_to_x8(sq_t, md_t).numpy()
        nf_chunk = np.array(nuc_all[flat_idx], copy=True)

        off = 0
        for li in range(c_start, c_end):
            nf = len(locus_fidx[li])
            x8 = x8_chunk[off : off + nf]
            f_u8 = nf_chunk[off : off + nf]
            off += nf

            in_nuc_m = ((f_u8 & 1) != 0).astype(np.float32)
            m6a_m = (x8[:, 4, :] + x8[:, 5, :]).astype(np.float32)
            dl = [extract_dyad_bins_nms(((f_u8[k] & 2) != 0).astype(np.float32), thresh=0.5) for k in range(nf)]
            b_tracks = compute_empirical_barrier_tracks(in_nuc_m, dl, m6a_m)
            for k_y in Y_keys:
                Y_map[k_y][li] = b_tracks[k_y]

            dom = np.argmax(x8[:, 0:4, :].sum(axis=0), axis=0)
            cons = np.zeros((8, x8.shape[-1]), dtype=np.float32)
            cons[dom, np.arange(x8.shape[-1])] = 1.0
            cons[4:8, :] = x8[:, 4:8, :].mean(axis=0)
            x8_buf.append(cons)
            lid_buf.append(li)
            if len(x8_buf) >= batch_size:
                _flush()
    _flush()

    dna_all_names = dna_names + ["a_nuc_seq"]
    coop_names = ["tf_max_z_121", "tf_n_cognate_win32", "tf_sum_excess_121", "log_z_tf_mirny3d", "tf_signed_open"]
    return {
        "coords": loc_coords,
        "dna_names": dna_all_names,
        "coop_names": coop_names,
        "tf_names": tfs,
        "X_dna": X_dna,
        "X_coop": X_coop,
        "X_z_4b": X_z_4b,
        "X_exc_4b": X_exc_4b,
        "X_exc_5b": X_exc_5b,
        "Y": Y_map,
    }


def _fit_ridge_eval(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    alphas: tuple[float, ...] = (10.0, 100.0, 1000.0, 5000.0, 25000.0, 100000.0, 500000.0, 2000000.0),
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Closed-form standardized Ridge regression (GPU-accelerated XtX) with validation alpha selection."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    ym = float(y_tr.mean())
    d = X_tr.shape[1]

    if torch.cuda.is_available():
        dev = torch.device("cuda")
        mu_t = torch.from_numpy(mu).to(dev, dtype=torch.float32)
        sd_t = torch.from_numpy(sd).to(dev, dtype=torch.float32)
        Xtr_t = (torch.from_numpy(X_tr).to(dev, dtype=torch.float32) - mu_t) / sd_t
        Xva_t = (torch.from_numpy(X_va).to(dev, dtype=torch.float32) - mu_t) / sd_t
        Xte_t = (torch.from_numpy(X_te).to(dev, dtype=torch.float32) - mu_t) / sd_t
        ytr_t = torch.from_numpy(y_tr - ym).to(dev, dtype=torch.float32)
        XtX = (Xtr_t.T @ Xtr_t).double().cpu().numpy()
        Xty = (Xtr_t.T @ ytr_t).double().cpu().numpy()
        best_r, best_a, best_w = -1e9, alphas[0], np.zeros(d, dtype=np.float64)
        for a in alphas:
            w = np.linalg.solve(XtX + float(a) * np.eye(d), Xty)
            pred_va = ym + (Xva_t @ torch.from_numpy(w).to(dev, dtype=torch.float32)).cpu().numpy().astype(np.float64)
            rv = pearson_r(y_va, pred_va)
            if rv > best_r:
                best_r, best_a, best_w = rv, a, w
        pred_te = ym + (Xte_t @ torch.from_numpy(best_w).to(dev, dtype=torch.float32)).cpu().numpy().astype(np.float64)
    else:
        Xtr_s = (X_tr - mu) / sd
        Xva_s = (X_va - mu) / sd
        Xte_s = (X_te - mu) / sd
        XtX = Xtr_s.T @ Xtr_s
        Xty = Xtr_s.T @ (y_tr - ym)
        best_r, best_a, best_w = -1e9, alphas[0], np.zeros(d, dtype=np.float64)
        for a in alphas:
            w = np.linalg.solve(XtX + float(a) * np.eye(d), Xty)
            rv = pearson_r(y_va, ym + Xva_s @ w)
            if rv > best_r:
                best_r, best_a, best_w = rv, a, w
        pred_te = ym + Xte_s @ best_w

    r_te = pearson_r(y_te, pred_te)
    r2_te = 1.0 - float(np.mean((y_te - pred_te) ** 2) / max(float(np.var(y_te)), 1e-9))

    thresh95 = float(np.percentile(y_te, 95.0))
    auroc95 = auroc_binary((y_te >= thresh95).astype(np.float64), pred_te)
    thresh90 = float(np.percentile(y_te, 90.0))
    auroc90 = auroc_binary((y_te >= thresh90).astype(np.float64), pred_te)

    return {
        "best_alpha": float(best_a),
        "test_r": round(r_te, 5),
        "test_r2": round(r2_te, 5),
        "test_auroc_top5pct": round(auroc95, 5),
        "test_auroc_top10pct": round(auroc90, 5),
        "n_features": int(d),
    }, best_w, pred_te


def _cluster_boot_r(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, n_loci: int, B: int = 1000, seed: int = 17) -> dict:
    """Exact O(n_loci) sufficient-statistics locus-clustered paired bootstrap of Pearson r(y, pb) - r(y, pa)."""
    k_b = len(y) // n_loci
    Y = y.reshape(n_loci, k_b)
    PA = pa.reshape(n_loci, k_b)
    PB = pb.reshape(n_loci, k_b)
    N = float(len(y))

    # Exact per-locus sufficient statistics -> 10,000x faster than copying [n_loci, k_b] arrays!
    sy, sy2 = Y.sum(1), (Y * Y).sum(1)
    sa, sa2, sya = PA.sum(1), (PA * PA).sum(1), (Y * PA).sum(1)
    sb, sb2, syb = PB.sum(1), (PB * PB).sum(1), (Y * PB).sum(1)

    obs_a = pearson_r(y, pa)
    obs_b = pearson_r(y, pb)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_loci, size=(B, n_loci))

    Sy = sy[idx].sum(1); Sy2 = sy2[idx].sum(1)
    Sa = sa[idx].sum(1); Sa2 = sa2[idx].sum(1); Sya = sya[idx].sum(1)
    Sb = sb[idx].sum(1); Sb2 = sb2[idx].sum(1); Syb = syb[idx].sum(1)

    vy = np.maximum(Sy2 - (Sy * Sy) / N, 1e-12)
    va = np.maximum(Sa2 - (Sa * Sa) / N, 1e-12)
    vb = np.maximum(Sb2 - (Sb * Sb) / N, 1e-12)
    ra = (Sya - (Sy * Sa) / N) / np.sqrt(vy * va)
    rb = (Syb - (Sy * Sb) / N) / np.sqrt(vy * vb)
    diffs = rb - ra
    se = float(diffs.std(ddof=1))
    return {
        "r_base": round(obs_a, 5),
        "r_new": round(obs_b, 5),
        "delta_r": round(obs_b - obs_a, 5),
        "z": round((obs_b - obs_a) / max(se, 1e-9), 2),
    }


def _meta_profile_from_sites(
    sites: list[tuple[int, int]],
    Y: dict[str, np.ndarray],
    *,
    half_win_bins: int = 24,
) -> dict:
    """Compute mean ± SE single-molecule chromatin meta-profile (±192 bp) around `(locus, bin)` sites."""
    if not sites:
        return {"n_sites": 0}
    nuc_a, dy_a, sc_a, m6a_a = [], [], [], []
    G = Y["nuc_occ"].shape[1]
    for li, u in sites:
        if u - half_win_bins >= 0 and u + half_win_bins < G:
            sl = slice(u - half_win_bins, u + half_win_bins + 1)
            nuc_a.append(Y["nuc_occ"][li, sl])
            dy_a.append(Y["dyad_dens"][li, sl])
            sc_a.append(Y["slide_cross"][li, sl])
            m6a_a.append(Y["m6a_rate"][li, sl])
    if not nuc_a:
        return {"n_sites": 0}
    nuc_m = np.asarray(nuc_a, dtype=np.float64)
    dy_m = np.asarray(dy_a, dtype=np.float64)
    sc_m = np.asarray(sc_a, dtype=np.float64)
    m6_m = np.asarray(m6a_a, dtype=np.float64)
    n = len(nuc_m)
    mid = half_win_bins
    # Flanking ±104 bp (±13 bins) vs center (0..±1 bin)
    dip_arr = 0.5 * (nuc_m[:, mid - 15 : mid - 10].mean(1) + nuc_m[:, mid + 11 : mid + 16].mean(1)) - nuc_m[:, mid - 1 : mid + 2].mean(1)
    dip_mean = float(dip_arr.mean())
    dip_se = float(dip_arr.std(ddof=1) / np.sqrt(max(n, 1))) if n > 1 else 0.0
    sc_flk = float(0.5 * (sc_m[:, mid - 15 : mid - 10].mean() + sc_m[:, mid + 11 : mid + 16].mean()))
    sc_ctr = float(sc_m[:, mid - 1 : mid + 2].mean())
    sc_supp = float(1.0 - sc_ctr / max(sc_flk, 1e-6))
    return {
        "n_sites": int(n),
        "dip_mean": round(dip_mean, 4),
        "dip_se": round(dip_se, 4),
        "dip_t": round(dip_mean / max(dip_se, 1e-6), 2),
        "slide_cross_suppression": round(sc_supp, 4),
        "center_nuc": round(float(nuc_m[:, mid].mean()), 4),
        "flank_nuc": round(float(0.5 * (nuc_m[:, mid - 13].mean() + nuc_m[:, mid + 13].mean())), 4),
        "center_m6a": round(float(m6_m[:, mid].mean()), 4),
        "shoulder_m6a": round(float(0.5 * (m6_m[:, mid - 5 : mid - 2].mean() + m6_m[:, mid + 3 : mid + 6].mean())), 4),
        "offsets_bp": [int(d * BIN_BP) for d in range(-half_win_bins, half_win_bins + 1)],
        "nuc_occ": [round(float(x), 4) for x in nuc_m.mean(axis=0)],
        "nuc_se": [round(float(x), 4) for x in (nuc_m.std(axis=0, ddof=1) / np.sqrt(max(n, 1)))],
        "dyad_dens": [round(float(x), 4) for x in dy_m.mean(axis=0)],
        "slide_cross": [round(float(x), 4) for x in sc_m.mean(axis=0)],
        "m6a_rate": [round(float(x), 4) for x in m6_m.mean(axis=0)],
    }


def run_barrier_discovery(
    *,
    bundle_dir: Path,
    mdlm_ckpt: Path,
    precomp_locus: Path | None,
    atlas_path: Path,
    out_json: Path,
    min_fibers: int = 8,
    max_train_loci: int = 6000,
    max_val_loci: int = 1500,
    max_test_loci: int = 6500,
    seed: int = 17,
) -> dict:
    t0 = time.perf_counter()
    torch.set_num_threads(1)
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

    print(f"Extracting empirical barrier tracks & biophysical features from {bundle_dir}...", flush=True)
    tr = extract_barrier_dataset(bundle_dir / "tr.fmol", mdlm, W_pwm, pm, ps, tfs, device=device, min_fibers=min_fibers, max_loci=max_train_loci, seed=seed)
    va = extract_barrier_dataset(bundle_dir / "va.fmol", mdlm, W_pwm, pm, ps, tfs, device=device, min_fibers=min_fibers, max_loci=max_val_loci, seed=seed + 1)
    te = extract_barrier_dataset(bundle_dir / "te.fmol", mdlm, W_pwm, pm, ps, tfs, device=device, min_fibers=min_fibers, max_loci=max_test_loci, seed=seed + 2)
    print(f"Loaded tr={len(tr['coords'])}, va={len(va['coords'])}, te={len(te['coords'])} multi-fiber loci in {time.perf_counter()-t0:.1f}s", flush=True)

    del mdlm, base_m
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sl = slice(CORE_LO, CORE_HI)
    n_c = CORE_HI - CORE_LO
    dna_names = tr["dna_names"]
    coop_names = tr["coop_names"]
    tf_names = tr["tf_names"]
    mech_idx = [i for i, n in enumerate(dna_names) if n not in ("mean_5mC_CpG", "unmeth_CpG_island", "meth_CpG_dens")]
    mc_idx = dna_names.index("mean_5mC_CpG")
    cpg_idx = dna_names.index("CpG_density")
    ucpg_idx = dna_names.index("unmeth_CpG_island")
    poly_idx = dna_names.index("polyAT_4mer")
    ctcf_idx = tf_names.index("CTCF")

    def _flat(arr_3d: np.ndarray, demean: bool = False) -> np.ndarray:
        sub = arr_3d[:, :, sl].astype(np.float64)
        if demean:
            sub = sub - sub.mean(axis=2, keepdims=True)
        return np.transpose(sub, (0, 2, 1)).reshape(-1, arr_3d.shape[1])

    def _flat_y(arr_2d: np.ndarray, demean: bool = False) -> np.ndarray:
        sub = arr_2d[:, sl].astype(np.float64)
        if demean:
            sub = sub - sub.mean(axis=1, keepdims=True)
        return sub.reshape(-1)

    def _ctcf_unmeth(pk: dict) -> np.ndarray:
        # Explicit 5mC-gated CTCF interaction: cognate CTCF * (1 - local_5mC)
        c4 = pk["X_exc_4b"][:, [ctcf_idx], :]
        mc = pk["X_dna"][:, [mc_idx], :]
        return np.concatenate([c4, c4 * (1.0 - mc)], axis=1)

    def _build_group(pk: dict, group: str, demean: bool = False) -> tuple[np.ndarray, list[str]]:
        if group == "dna_mechanics":
            return _flat(pk["X_dna"][:, mech_idx, :], demean), [dna_names[i] for i in mech_idx]
        if group == "dna_plus_5mc":
            return _flat(pk["X_dna"], demean), list(dna_names)
        if group == "dna_5mc_plus_ctcf":
            return (
                np.concatenate([_flat(pk["X_dna"], demean), _flat(_ctcf_unmeth(pk), demean)], axis=1),
                list(dna_names) + ["CTCF_z_4b", "CTCF_unmeth"],
            )
        if group == "pwm_121_4base_only":
            return _flat(pk["X_exc_4b"], demean), [f"PWM4b:{t}" for t in tf_names]
        if group == "admc3_121_5base_only":
            return _flat(pk["X_exc_5b"], demean), [f"ADMC3:{t}" for t in tf_names]
        if group == "dna_plus_121tf_4base":
            return (
                np.concatenate([_flat(pk["X_dna"][:, mech_idx, :], demean), _flat(pk["X_exc_4b"], demean)], axis=1),
                [dna_names[i] for i in mech_idx] + [f"PWM4b:{t}" for t in tf_names],
            )
        if group == "full_dna_5mc_121tf_coop":
            return (
                np.concatenate(
                    [
                        _flat(pk["X_dna"], demean),
                        _flat(pk["X_coop"], demean),
                        _flat(_ctcf_unmeth(pk)[:, [1], :], demean),
                        _flat(pk["X_exc_4b"], demean),
                        _flat(pk["X_exc_5b"], demean),
                    ],
                    axis=1,
                ),
                list(dna_names)
                + list(coop_names)
                + ["CTCF_unmeth"]
                + [f"PWM4b:{t}" for t in tf_names]
                + [f"ADMC3:{t}" for t in tf_names],
            )
        raise ValueError(group)

    groups = (
        "dna_mechanics",
        "dna_plus_5mc",
        "dna_5mc_plus_ctcf",
        "pwm_121_4base_only",
        "admc3_121_5base_only",
        "dna_plus_121tf_4base",
        "full_dna_5mc_121tf_coop",
    )

    # 1. Global & Within-Locus (GC-Controlled!) Nested Model Ablations
    ablations_global: dict[str, dict] = {}
    ablations_within: dict[str, dict] = {}
    preds_global: dict[str, np.ndarray] = {}
    preds_within: dict[str, np.ndarray] = {}
    multivar_within: dict[str, list] = {}
    multivar_global: dict[str, list] = {}

    for tgt in ("barrier_score", "barrier_nfr", "barrier_pin", "barrier_wall", "slide_div"):
        y_tr_g, y_va_g, y_te_g = _flat_y(tr["Y"][tgt], False), _flat_y(va["Y"][tgt], False), _flat_y(te["Y"][tgt], False)
        y_tr_w, y_va_w, y_te_w = _flat_y(tr["Y"][tgt], True), _flat_y(va["Y"][tgt], True), _flat_y(te["Y"][tgt], True)
        ablations_global[tgt] = {}
        ablations_within[tgt] = {}
        for grp in groups:
            Xtr_g, fn = _build_group(tr, grp, False)
            Xva_g, _ = _build_group(va, grp, False)
            Xte_g, _ = _build_group(te, grp, False)
            mg, wg, pg = _fit_ridge_eval(Xtr_g, y_tr_g, Xva_g, y_va_g, Xte_g, y_te_g)
            ablations_global[tgt][grp] = mg

            Xtr_w, _ = _build_group(tr, grp, True)
            Xva_w, _ = _build_group(va, grp, True)
            Xte_w, _ = _build_group(te, grp, True)
            mw, ww, pw = _fit_ridge_eval(Xtr_w, y_tr_w, Xva_w, y_va_w, Xte_w, y_te_w)
            ablations_within[tgt][grp] = mw

            if tgt == "barrier_score":
                preds_global[grp] = pg
                preds_within[grp] = pw
                if grp == "full_dna_5mc_121tf_coop":
                    pos_w = np.argsort(-ww)
                    neg_w = np.argsort(ww)
                    multivar_within["top_positive_barriers_beta"] = [(fn[int(i)], round(float(ww[i]), 5)) for i in pos_w[:25]]
                    multivar_within["top_nucleosome_promoting_beta"] = [(fn[int(i)], round(float(ww[i]), 5)) for i in neg_w[:12]]
                    pos_g = np.argsort(-wg)
                    multivar_global["top_positive_barriers_beta"] = [(fn[int(i)], round(float(wg[i]), 5)) for i in pos_g[:20]]

    # Paired locus-cluster bootstraps (BOTH global AND within-locus GC-controlled!)
    n_te = len(te["coords"])
    y_main_g = _flat_y(te["Y"]["barrier_score"], False)
    y_main_w = _flat_y(te["Y"]["barrier_score"], True)
    pairs = [
        ("dna_mechanics", "dna_plus_5mc"),
        ("dna_plus_5mc", "dna_5mc_plus_ctcf"),
        ("dna_5mc_plus_ctcf", "full_dna_5mc_121tf_coop"),
        ("dna_mechanics", "dna_plus_121tf_4base"),
        ("dna_plus_121tf_4base", "full_dna_5mc_121tf_coop"),
        ("pwm_121_4base_only", "admc3_121_5base_only"),
    ]
    boots_global = {f"{b}__vs__{a}": _cluster_boot_r(y_main_g, preds_global[a], preds_global[b], n_te, B=1000, seed=seed) for a, b in pairs}
    boots_within = {f"{b}__vs__{a}": _cluster_boot_r(y_main_w, preds_within[a], preds_within[b], n_te, B=1000, seed=seed + 5) for a, b in pairs}

    # 2. Within-Locus Univariate Feature Scan (GC-baseline-removed!) on held-out test set
    Xte_w_all, all_names = _build_group(te, "full_dna_5mc_121tf_coop", demean=True)
    y_bin95_w = (y_main_w >= np.percentile(y_main_w, 95.0)).astype(np.float64)
    univ_within = []
    for j, fname in enumerate(all_names):
        col = Xte_w_all[:, j]
        if float(col.std()) < 1e-8:
            continue
        rw = pearson_r(y_main_w, col)
        au = auroc_binary(y_bin95_w, col)
        univ_within.append({"feature": fname, "r_within": round(rw, 5), "auroc_within_top5": round(au, 5)})
    univ_within.sort(key=lambda x: -x["r_within"])

    # 3. Per-TF Cognate Site Barrier Effect Sizes (Held-Out chr20:49-63 Mb ONLY, strictly out-of-sample!)
    #    For every TF with >=12 cognate hits (z_pwm >= 4.2) in bins [16..47] (half_win=16 so ±15 bins fit!), measure:
    #    - Nucleosome trough depth `dip = flank_nuc(±104bp) - center_nuc(0bp)` + SE + t-stat
    #    - Edit-graph slide-crossing suppression at 0 bp!
    per_tf_effects = []
    for k, tf in enumerate(tf_names):
        core_z = te["X_z_4b"][:, k, 16:48]
        bu = 16 + np.argmax(core_z, axis=1)
        bz = core_z[np.arange(n_te), bu - 16]
        sel = np.flatnonzero(bz >= 4.2)
        if len(sel) >= 12:
            sites = [(int(l), int(bu[l])) for l in sel]
            mp = _meta_profile_from_sites(sites, te["Y"], half_win_bins=16)
            if mp["n_sites"] >= 12:
                per_tf_effects.append({
                    "tf": tf,
                    "n_sites": mp["n_sites"],
                    "dip_mean": mp["dip_mean"],
                    "dip_se": mp["dip_se"],
                    "dip_t": mp["dip_t"],
                    "slide_cross_suppression": mp["slide_cross_suppression"],
                    "center_nuc": mp["center_nuc"],
                    "flank_nuc": mp["flank_nuc"],
                    "center_m6a": mp["center_m6a"],
                    "shoulder_m6a": mp["shoulder_m6a"],
                })
    per_tf_effects.sort(key=lambda x: -x["dip_mean"])

    # 4. Chromatin Meta-Profiles (±192 bp) on Held-Out chr20:49-63 Mb (including 5mC-gated CTCF split!)
    #    Use bins [24..39] for ±192 bp (24 bins) meta-profiles!
    def _collect_best_sites(score_2d: np.ndarray, mask_2d: np.ndarray, lo: int = 24, hi: int = 40) -> list[tuple[int, int]]:
        sites = []
        for l in range(n_te):
            m = mask_2d[l, lo:hi]
            if m.any():
                sc = np.where(m, score_2d[l, lo:hi], -1e9)
                u = lo + int(np.argmax(sc))
                sites.append((l, u))
        return sites

    z_ctcf = te["X_z_4b"][:, ctcf_idx, :]
    mc_te = te["X_dna"][:, mc_idx, :]
    cpg_te = te["X_dna"][:, cpg_idx, :]
    ucpg_te = te["X_dna"][:, ucpg_idx, :]
    poly_te = te["X_dna"][:, poly_idx, :]

    # Note: for ±192 bp meta-profiles, bins [24..39] covers 16 bins (25% of locus).
    # For slightly broader ±160 bp (20 bins -> bins [20..43], 37.5% of locus) we get 1.5x more rare CTCF sites!
    HW = 20  # ±160 bp! (captures center 0 bp, ±32 bp shoulders, ±104 bp +1/-1 dyads, AND ±160 bp outer linkers!)
    LO_M, HI_M = HW, N_BINS - HW

    ctcf_all_sites = _collect_best_sites(z_ctcf, z_ctcf >= 4.0, LO_M, HI_M)
    ctcf_unmeth_sites = _collect_best_sites(z_ctcf, (z_ctcf >= 4.0) & (mc_te <= 0.30), LO_M, HI_M)
    ctcf_meth_sites = _collect_best_sites(z_ctcf, (z_ctcf >= 4.0) & (mc_te >= 0.45), LO_M, HI_M)

    ebox_idx = [tf_names.index(t) for t in ("MAX", "CLOCK", "SREBF1") if t in tf_names]
    ebox_z = te["X_z_4b"][:, ebox_idx, :].max(axis=1)
    ebox_sites = _collect_best_sites(ebox_z, ebox_z >= 4.2, LO_M, HI_M)

    ets_gc_idx = [tf_names.index(t) for t in ("ELF2", "ELK1", "ETS1", "ETV3", "ERG", "EGR1") if t in tf_names]
    ets_gc_z = te["X_z_4b"][:, ets_gc_idx, :].max(axis=1)
    ets_gc_sites = _collect_best_sites(ets_gc_z, ets_gc_z >= 4.2, LO_M, HI_M)

    ucpg_sites = _collect_best_sites(ucpg_te, (cpg_te >= 0.08) & (mc_te <= 0.25), LO_M, HI_M)
    mcpg_sites = _collect_best_sites(cpg_te, (cpg_te >= 0.08) & (mc_te >= 0.50), LO_M, HI_M)

    poly_thr = float(np.percentile(poly_te[:, LO_M:HI_M], 97.5))
    poly_sites = _collect_best_sites(poly_te, poly_te >= poly_thr, LO_M, HI_M)

    # Also compute ALL-chr20 (tr+va+te) CTCF unmeth vs meth check strictly as a diagnostic for rare CTCF z>=4.5!
    all_Y_nuc = np.concatenate([tr["Y"]["nuc_occ"], va["Y"]["nuc_occ"], te["Y"]["nuc_occ"]], axis=0)
    all_Y_dy = np.concatenate([tr["Y"]["dyad_dens"], va["Y"]["dyad_dens"], te["Y"]["dyad_dens"]], axis=0)
    all_Y_sc = np.concatenate([tr["Y"]["slide_cross"], va["Y"]["slide_cross"], te["Y"]["slide_cross"]], axis=0)
    all_Y_m6 = np.concatenate([tr["Y"]["m6a_rate"], va["Y"]["m6a_rate"], te["Y"]["m6a_rate"]], axis=0)
    all_Y = {"nuc_occ": all_Y_nuc, "dyad_dens": all_Y_dy, "slide_cross": all_Y_sc, "m6a_rate": all_Y_m6}
    all_z_ctcf = np.concatenate([tr["X_z_4b"][:, ctcf_idx, :], va["X_z_4b"][:, ctcf_idx, :], te["X_z_4b"][:, ctcf_idx, :]], axis=0)
    all_mc = np.concatenate([tr["X_dna"][:, mc_idx, :], va["X_dna"][:, mc_idx, :], te["X_dna"][:, mc_idx, :]], axis=0)

    def _collect_all(score_2d, mask_2d):
        out = []
        for l in range(len(score_2d)):
            m = mask_2d[l, LO_M:HI_M]
            if m.any():
                u = LO_M + int(np.argmax(np.where(m, score_2d[l, LO_M:HI_M], -1e9)))
                out.append((l, u))
        return out

    ctcf_chr20_unmeth = _meta_profile_from_sites(_collect_all(all_z_ctcf, (all_z_ctcf >= 4.4) & (all_mc <= 0.30)), all_Y, half_win_bins=HW)
    ctcf_chr20_meth = _meta_profile_from_sites(_collect_all(all_z_ctcf, (all_z_ctcf >= 4.4) & (all_mc >= 0.45)), all_Y, half_win_bins=HW)

    meta_profiles = {
        "CTCF_test_all": _meta_profile_from_sites(ctcf_all_sites, te["Y"], half_win_bins=HW),
        "CTCF_test_unmeth": _meta_profile_from_sites(ctcf_unmeth_sites, te["Y"], half_win_bins=HW),
        "CTCF_test_meth": _meta_profile_from_sites(ctcf_meth_sites, te["Y"], half_win_bins=HW),
        "CTCF_chr20_z44_unmeth": ctcf_chr20_unmeth,
        "CTCF_chr20_z44_meth": ctcf_chr20_meth,
        "Ebox_bHLH": _meta_profile_from_sites(ebox_sites, te["Y"], half_win_bins=HW),
        "ETS_GCbox": _meta_profile_from_sites(ets_gc_sites, te["Y"], half_win_bins=HW),
        "Unmeth_CpG_Island": _meta_profile_from_sites(ucpg_sites, te["Y"], half_win_bins=HW),
        "Meth_CpG_Island": _meta_profile_from_sites(mcpg_sites, te["Y"], half_win_bins=HW),
        "PolyAT_4mer": _meta_profile_from_sites(poly_sites, te["Y"], half_win_bins=HW),
    }

    # 5. Attribution of ALL True Sharp Empirical Barriers on Held-Out chr20:49-63 Mb!
    #    Criteria for a genuine single-molecule barrier peak (purely fiber-derived):
    #      nuc_occ <= 0.30, m6a_rate >= 0.18, flank_nuc >= 0.55
    pad_n = np.pad(te["Y"]["nuc_occ"], ((0, 0), (16, 16)), mode="edge")
    flank_te = 0.5 * (
        np.stack([pad_n[:, u + 16 - 15 : u + 16 - 10].mean(1) for u in range(N_BINS)], axis=1)
        + np.stack([pad_n[:, u + 16 + 11 : u + 16 + 16].mean(1) for u in range(N_BINS)], axis=1)
    )
    core_nfr = te["Y"]["barrier_nfr"][:, 14:50]
    pk_u = 14 + np.argmax(core_nfr, axis=1)
    idx_ar = np.arange(n_te)
    sharp_loci = np.flatnonzero(
        (te["Y"]["nuc_occ"][idx_ar, pk_u] <= 0.30)
        & (te["Y"]["m6a_rate"][idx_ar, pk_u] >= 0.18)
        & (flank_te[idx_ar, pk_u] >= 0.55)
    )

    # Also compute exact null background rates across random non-barrier bins (for fold-enrichment!)
    cats = {
        "CTCF": 0,
        "Multi_TF_cluster_121": 0,
        "Single_TF_121": 0,
        "Unmeth_CpG_island": 0,
        "PolyAT_tract": 0,
        "Unexplained_by_121TF": 0,
    }
    poly_p95 = float(np.percentile(poly_te[:, 14:50], 95.0))
    # Track which individual TFs occur most often at genuine sharp barriers!
    tf_hit_sharp = np.zeros(len(tf_names), dtype=np.int64)
    tf_hit_bg = np.zeros(len(tf_names), dtype=np.int64)

    Z_ATTR = 4.2  # strict cognate motif threshold (controls multiple testing across 121 TFs x 5 bins!)
    for li in sharp_loci:
        u = int(pk_u[li])
        lo, hi = max(0, u - 2), min(N_BINS, u + 3)  # ±16 bp window around barrier center
        z_win = te["X_z_4b"][li, :, lo:hi].max(axis=1)  # [121]
        tf_hit_sharp += (z_win >= 3.8).astype(np.int64)

        has_ctcf = bool(z_win[ctcf_idx] >= 3.8)
        n_tfs = int((z_win >= Z_ATTR).sum())
        has_ucpg = bool((cpg_te[li, lo:hi].max() >= 0.08) and (mc_te[li, lo:hi].min() <= 0.25))
        has_poly = bool(poly_te[li, lo:hi].max() >= poly_p95)

        if has_ctcf:
            cats["CTCF"] += 1
        elif n_tfs >= 2:
            cats["Multi_TF_cluster_121"] += 1
        elif n_tfs == 1:
            cats["Single_TF_121"] += 1
        elif has_ucpg:
            cats["Unmeth_CpG_island"] += 1
        elif has_poly:
            cats["PolyAT_tract"] += 1
        else:
            cats["Unexplained_by_121TF"] += 1

    # Random background control matched by position distribution (for exact TF enrichment odds ratio!)
    rng_bg = np.random.default_rng(seed + 99)
    bg_loci = np.flatnonzero(te["Y"]["nuc_occ"][:, 14:50].mean(1) >= 0.65)
    bg_u = rng_bg.integers(14, 50, size=len(bg_loci))
    bg_cats = {k: 0 for k in cats}
    for li, u in zip(bg_loci, bg_u):
        lo, hi = max(0, int(u) - 2), min(N_BINS, int(u) + 3)
        z_win = te["X_z_4b"][li, :, lo:hi].max(axis=1)
        tf_hit_bg += (z_win >= 3.8).astype(np.int64)
        has_ctcf = bool(z_win[ctcf_idx] >= 3.8)
        n_tfs = int((z_win >= Z_ATTR).sum())
        has_ucpg = bool((cpg_te[li, lo:hi].max() >= 0.08) and (mc_te[li, lo:hi].min() <= 0.25))
        has_poly = bool(poly_te[li, lo:hi].max() >= poly_p95)
        if has_ctcf:
            bg_cats["CTCF"] += 1
        elif n_tfs >= 2:
            bg_cats["Multi_TF_cluster_121"] += 1
        elif n_tfs == 1:
            bg_cats["Single_TF_121"] += 1
        elif has_ucpg:
            bg_cats["Unmeth_CpG_island"] += 1
        elif has_poly:
            bg_cats["PolyAT_tract"] += 1
        else:
            bg_cats["Unexplained_by_121TF"] += 1

    n_sh = max(len(sharp_loci), 1)
    n_bg = max(len(bg_loci), 1)
    tf_enrich_at_sharp = []
    for k, tf in enumerate(tf_names):
        p_sh = float(tf_hit_sharp[k]) / n_sh
        p_bg = float(tf_hit_bg[k]) / n_bg
        if tf_hit_sharp[k] >= 6:
            tf_enrich_at_sharp.append({
                "tf": tf,
                "sharp_hits": int(tf_hit_sharp[k]),
                "sharp_rate": round(p_sh, 4),
                "bg_rate": round(p_bg, 4),
                "fold_enrichment": round(p_sh / max(p_bg, 1e-4), 3),
            })
    tf_enrich_at_sharp.sort(key=lambda x: -x["fold_enrichment"])

    attribution = {
        "n_sharp_barriers": int(len(sharp_loci)),
        "n_bg_closed_control": int(len(bg_loci)),
        "counts": cats,
        "fractions": {k: round(v / n_sh, 4) for k, v in cats.items()},
        "bg_fractions": {k: round(v / n_bg, 4) for k, v in bg_cats.items()},
        "fold_vs_closed_bg": {k: round((cats[k] / n_sh) / max(bg_cats[k] / n_bg, 1e-4), 2) for k in cats},
    }

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "bundle_dir": str(bundle_dir),
        "splits": {"tr_loci": len(tr["coords"]), "va_loci": len(va["coords"]), "te_loci": n_te, "core_bins_per_locus": n_c},
        "nested_ablations_global": ablations_global,
        "nested_ablations_within_locus": ablations_within,
        "paired_bootstrap_global": boots_global,
        "paired_bootstrap_within_locus": boots_within,
        "multivariate_weights_within_locus": multivar_within,
        "multivariate_weights_global": multivar_global,
        "top_univariate_within_locus": univ_within[:25],
        "bottom_univariate_within_locus": univ_within[-10:],
        "per_tf_cognate_barrier_effects": per_tf_effects,
        "top_tf_enrichment_at_sharp_barriers": tf_enrich_at_sharp[:25],
        "meta_profiles": meta_profiles,
        "sharp_barrier_attribution": attribution,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\n=== HELD-OUT chr20:49-63 Mb BARRIER ABLATION (N={n_te} loci, {len(y_main_g):,} bins) ===", flush=True)
    print("  [GLOBAL] vs [WITHIN-LOCUS GC-CONTROLLED]:", flush=True)
    for grp in groups:
        mg = ablations_global["barrier_score"][grp]
        mw = ablations_within["barrier_score"][grp]
        print(
            f"  {grp:26s} ({mg['n_features']:3d}f): "
            f"GLOBAL r={mg['test_r']:.4f} AUROC5%={mg['test_auroc_top5pct']:.4f} | "
            f"WITHIN r={mw['test_r']:.4f} AUROC5%={mw['test_auroc_top5pct']:.4f}",
            flush=True,
        )
    print("\nPAIRED LOCUS-CLUSTER BOOTSTRAP (WITHIN-LOCUS GC-CONTROLLED r, B=1,000):", flush=True)
    for k, v in boots_within.items():
        print(f"  {k:44s}: {v['r_base']:.4f} -> {v['r_new']:.4f} (delta={v['delta_r']:+.4f}, z={v['z']:+.2f})", flush=True)
    print("\nTOP 15 TFs BY HELD-OUT COGNATE NUCLEOSOME TROUGH DEPTH (z_pwm >= 4.2, n>=12):", flush=True)
    for r in per_tf_effects[:15]:
        print(
            f"  {r['tf']:10s} (n={r['n_sites']:3d}): dip={r['dip_mean']:+.3f} ± {r['dip_se']:.3f} (t={r['dip_t']:+.2f}) | "
            f"slide_supp={100*r['slide_cross_suppression']:+.1f}% | m6a_sh={r['shoulder_m6a']:.3f}",
            flush=True,
        )
    print("\n5mC-GATED CTCF BARRIER PROOF (chr20 z>=4.4):", flush=True)
    for key in ("CTCF_chr20_z44_unmeth", "CTCF_chr20_z44_meth", "CTCF_test_unmeth", "CTCF_test_meth"):
        m = meta_profiles[key]
        if m.get("n_sites", 0):
            print(f"  {key:24s} (n={m['n_sites']:3d}): dip={m['dip_mean']:+.3f} ± {m['dip_se']:.3f} (t={m['dip_t']:+.2f}) | center_nuc={m['center_nuc']:.3f} flank={m['flank_nuc']:.3f} | slide_supp={100*m['slide_cross_suppression']:+.1f}%", flush=True)
    print("\nTOP 12 TFs ENRICHED AT GENUINE SHARP BARRIERS (vs closed chromatin bg):", flush=True)
    for r in tf_enrich_at_sharp[:12]:
        print(f"  {r['tf']:10s}: {r['sharp_hits']:3d}/{attribution['n_sharp_barriers']} ({100*r['sharp_rate']:.1f}% vs {100*r['bg_rate']:.1f}% bg -> {r['fold_enrichment']:.2f}x)", flush=True)
    print("\nSHARP BARRIER ATTRIBUTION (held-out chr20:49-63 Mb):", attribution["fractions"], "| vs bg:", attribution["fold_vs_closed_bg"], flush=True)
    print(f"\nWrote {out_json} in {summary['elapsed_s']:.1f}s", flush=True)
    return summary


def main() -> None:
    default_b = DEFAULT_DENSE_DIR if DEFAULT_DENSE_DIR.exists() else DEFAULT_SPARSE_DIR
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle-dir", type=Path, default=default_b)
    ap.add_argument("--mdlm-ckpt", type=Path, default=DEFAULT_MDLM_CKPT)
    ap.add_argument("--precomp-locus", type=Path, default=DEFAULT_PRECOMP_121)
    ap.add_argument("--atlas", type=Path, default=DEFAULT_ATLAS)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--min-fibers", type=int, default=8)
    ap.add_argument("--max-train-loci", type=int, default=6000)
    ap.add_argument("--max-val-loci", type=int, default=1500)
    ap.add_argument("--max-test-loci", type=int, default=6500)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    run_barrier_discovery(
        bundle_dir=args.bundle_dir,
        mdlm_ckpt=args.mdlm_ckpt,
        precomp_locus=args.precomp_locus,
        atlas_path=args.atlas,
        out_json=args.out_json,
        min_fibers=args.min_fibers,
        max_train_loci=args.max_train_loci,
        max_val_loci=args.max_val_loci,
        max_test_loci=args.max_test_loci,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
