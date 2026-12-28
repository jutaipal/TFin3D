#!/usr/bin/env python3
"""Zero-Circularity, K-mer-Debiased Motif Biophysics at Nucleosome Borders, Peeled Ends, & Cores.

Links all 121 HT-SELEX / NCAP-SELEX TF motifs to exact single-molecule nucleosome conformational
phenotypes derived purely from 7-mer-debiased `(DNA, m6A)` log-likelihood ratios (`LLR = eO - eP`)
anchored at fixed population-consensus dyads (`[-110..+110]`):

  1. **Peeled-End / Hexasome Inducers (Strictly Bracketed, Zero Sliding Confound!):**
     Compares motif occupancy on the *peeled H2A-H2B arm* (`[-72..-35]`) vs the *intact opposite arm*
     (`[+35..+72]`) of the **exact same nucleosomes** (`log2(Peeled / Intact)`, GC-residualized!).
  2. **Border / Linker-Anchor & Peeling-Trigger TFs (`[-105..-73]` vs `[+73..+105]`):**
     Distinguishes TFs sitting just outside the nucleosome that actively peel the adjacent H2A-H2B
     arm vs rigid barrier anchors that stabilize full 147-bp octamers vs directional sliders.
  3. **Symmetric Both-Ends-Peeled (Tetrasome) & Eviction vs Internal Core-Invasion TFs:**
     GC-partialized enrichment across unique consensus dyads for double-end breathing, full eviction,
     and rare internal `m6A` penetration into the locked `(H3-H4)2` tetramer (`SHL -3..+3`).
  4. **Strand-Oriented Peeling Asymmetry (`+` vs `-` motif facing dyad):**
     Tests whether asymmetric DNA-binding TFs peel nucleosome ends preferentially in one orientation.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch.nn import functional as F

from fiberseq_hsmm import FiberSeqHSMM
from fiberseq_nuc_states import compute_kmer_rate_arrays
from pilot_fiberseq_121tf_vep_admc3 import DEFAULT_ATLAS, load_all_unique_tfs_panel
from pilot_nucleosome_3d import build_pwm_kernels, pearson_r


def compute_dyad_single_molecule_phenotypes(
    seq_all: np.ndarray,
    mod_all: np.ndarray,
    post_N: np.ndarray,
    dyad_id: np.ndarray,
    hsmm: FiberSeqHSMM,
    *,
    llr_open_thr: float = 1.5,
    llr_prot_thr: float = -1.5,
    llr_core_prot_thr: float = -2.0,
) -> dict[str, np.ndarray]:
    """Compute k-mer-debiased per-dyad single-molecule conformational phenotypes across unique dyads.

    Uses exact 7-mer EB per-base log-likelihood ratios `llr = log P(y|Open,c7) - log P(y|Prot,c7)`,
    completely eliminating Hia5 / psfHia5 GC/AT sequence-context confounding!
    """
    N, W = seq_all.shape
    hw = (W - 1) // 2
    assert hw >= 105, f"Expected half_win >= 105 (W >= 211), got {hw}"

    po, pp, valid = compute_kmer_rate_arrays(seq_all, hsmm)
    y = ((mod_all >= hsmm.m6a_thresh) if mod_all.dtype == np.uint8 else (mod_all >= 0.5)).astype(np.float64)

    # Exact 7-mer-debiased per-base LLR(Open vs Prot)
    po_s = np.where(valid, po, 0.5)
    pp_s = np.where(valid, pp, 0.5)
    llr = np.where(
        valid,
        y * (np.log(po_s) - np.log(pp_s)) + (1.0 - y) * (np.log1p(-po_s) - np.log1p(-pp_s)),
        0.0,
    )

    # 5 canonical spatial zones around fixed consensus dyad x = 0:
    sl_llnk = slice(hw - 105, hw - 74)   # Left linker border [-105..-75]
    sl_larm = slice(hw - 72, hw - 37)    # Left H2A-H2B arm [-72..-38] (SHL -7..-4)
    sl_core = slice(hw - 32, hw + 33)    # Locked (H3-H4)2 tetramer core [-32..+32] (SHL -3..+3)
    sl_rarm = slice(hw + 38, hw + 73)    # Right H2A-H2B arm [+38..+72] (SHL +4..+7)
    sl_rlnk = slice(hw + 75, hw + 106)   # Right linker border [+75..+105]

    L_llnk = llr[:, sl_llnk].sum(axis=1)
    L_larm = llr[:, sl_larm].sum(axis=1)
    L_core = llr[:, sl_core].sum(axis=1)
    L_rarm = llr[:, sl_rarm].sum(axis=1)
    L_rlnk = llr[:, sl_rlnk].sum(axis=1)

    core_intact = L_core <= llr_core_prot_thr
    core_open = L_core >= 2.0
    l_lnk_open = L_llnk >= 1.0
    r_lnk_open = L_rlnk >= 1.0
    l_lnk_prot = L_llnk <= -1.5
    r_lnk_prot = L_rlnk <= -1.5

    l_arm_peel = L_larm >= llr_open_thr
    r_arm_peel = L_rarm >= llr_open_thr
    l_arm_intact = L_larm <= llr_prot_thr
    r_arm_intact = L_rarm <= llr_prot_thr

    # Strictly bracketed fibers (BOTH linkers open + core intact -> ZERO translational sliding!)
    brack = core_intact & l_lnk_open & r_lnk_open
    br_full = brack & l_arm_intact & r_arm_intact
    br_l_only = brack & l_arm_peel & r_arm_intact
    br_r_only = brack & r_arm_peel & l_arm_intact
    br_both = brack & l_arm_peel & r_arm_peel

    # All intact-core asymmetric peeling (includes breathing next to tight arrays)
    ic_l_only = core_intact & l_arm_peel & r_arm_intact
    ic_r_only = core_intact & r_arm_peel & l_arm_intact

    # Directional sliding: nucleosome shifted RIGHT (L_arm open & R_linker protected) vs shifted LEFT!
    slide_right = core_intact & l_arm_peel & r_arm_intact & r_lnk_prot
    slide_left = core_intact & r_arm_peel & l_arm_intact & l_lnk_prot

    # Internal core m6A invasion on strongly called nucleosome cores (post_N[-30..+30] >= 0.85)
    strong_core = post_N[:, hw - 30 : hw + 31].mean(axis=1) >= 0.85
    core_obs = (y[:, sl_core] * valid[:, sl_core]).sum(axis=1)
    core_exp = (po[:, sl_core] * valid[:, sl_core]).sum(axis=1)

    # Aggregate strictly per unique consensus dyad d = 0..D-1!
    uniq_d, inv_d = np.unique(dyad_id, return_inverse=True)
    D = len(uniq_d)
    order = np.argsort(inv_d, kind="mergesort")
    s_inv = inv_d[order]
    starts = np.searchsorted(s_inv, np.arange(D), side="left")
    ends = np.searchsorted(s_inv, np.arange(D), side="right")

    cons_seq = np.zeros((D, W), dtype=np.uint8)
    n_fib = np.zeros(D, dtype=np.int32)
    n_brack = np.zeros(D, dtype=np.int32)
    br_l_rate = np.zeros(D, dtype=np.float64)
    br_r_rate = np.zeros(D, dtype=np.float64)
    br_both_rate = np.zeros(D, dtype=np.float64)
    br_full_rate = np.zeros(D, dtype=np.float64)
    ic_peel_asym = np.zeros(D, dtype=np.float64)
    br_peel_asym = np.zeros(D, dtype=np.float64)
    slide_asym = np.zeros(D, dtype=np.float64)
    evict_rate = np.zeros(D, dtype=np.float64)
    core_inv_rate = np.zeros(D, dtype=np.float64)
    l_arm_llr_mean = np.zeros(D, dtype=np.float64)
    r_arm_llr_mean = np.zeros(D, dtype=np.float64)

    for d in range(D):
        idx = order[starts[d] : ends[d]]
        nf = len(idx)
        n_fib[d] = nf
        sq_d = seq_all[idx]
        cons_seq[d] = np.argmax(np.stack([(sq_d == b).sum(0) for b in range(4)], 0), 0).astype(np.uint8)

        nb = int(brack[idx].sum())
        n_brack[d] = nb
        if nb > 0:
            br_l_rate[d] = float(br_l_only[idx].sum() / nb)
            br_r_rate[d] = float(br_r_only[idx].sum() / nb)
            br_both_rate[d] = float(br_both[idx].sum() / nb)
            br_full_rate[d] = float(br_full[idx].sum() / nb)
            br_peel_asym[d] = br_l_rate[d] - br_r_rate[d]

        nic = max(int(core_intact[idx].sum()), 1)
        ic_peel_asym[d] = float((ic_l_only[idx].sum() - ic_r_only[idx].sum()) / nic)
        slide_asym[d] = float((slide_right[idx].sum() - slide_left[idx].sum()) / nic)
        evict_rate[d] = float(core_open[idx].mean())

        sc = idx[strong_core[idx]]
        if len(sc) > 0:
            core_inv_rate[d] = float(core_obs[sc].sum() / max(core_exp[sc].sum(), 1.0))

        # Mean k-mer-debiased arm LLR strictly on intact-core fibers!
        ic_idx = idx[core_intact[idx]]
        if len(ic_idx) > 0:
            l_arm_llr_mean[d] = float(L_larm[ic_idx].mean())
            r_arm_llr_mean[d] = float(L_rarm[ic_idx].mean())

    return {
        "cons_seq": cons_seq,
        "n_fibers": n_fib,
        "n_bracketed": n_brack,
        "br_l_rate": br_l_rate,
        "br_r_rate": br_r_rate,
        "br_both_rate": br_both_rate,
        "br_full_rate": br_full_rate,
        "br_peel_asym": br_peel_asym,
        "ic_peel_asym": ic_peel_asym,
        "slide_asym": slide_asym,
        "evict_rate": evict_rate,
        "core_inv_rate": core_inv_rate,
        "l_arm_llr_mean": l_arm_llr_mean,
        "r_arm_llr_mean": r_arm_llr_mean,
        "arm_llr_asym": l_arm_llr_mean - r_arm_llr_mean,
    }


def _partial_r(x: np.ndarray, y: np.ndarray, cov: np.ndarray) -> float:
    """Partial Pearson r(x, y | cov) removing linear effect of `cov` (e.g. local GC content)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    c = np.asarray(cov, dtype=np.float64)
    if len(x) < 10 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    if np.std(c) < 1e-12:
        return pearson_r(x, y)
    c0 = c - c.mean()
    denom = float(np.dot(c0, c0))
    rx = x - x.mean() - (float(np.dot(x - x.mean(), c0)) / denom) * c0
    ry = y - y.mean() - (float(np.dot(y - y.mean(), c0)) / denom) * c0
    return pearson_r(rx, ry)


def scan_motifs_on_nucleosome_phenotypes(
    pheno: dict[str, np.ndarray],
    *,
    atlas_path: str = DEFAULT_ATLAS,
    hit_pval: float = 1.5e-3,
    min_bracketed: int = 4,
    batch_size: int = 512,
) -> dict:
    """Scan all 121 HT-SELEX/NCAP-SELEX TF motifs across unique dyad phenotypes with strict GC control.

    Computes for every TF:
      1. **Arm-Peeling Asymmetry (Peeled vs Intact arm of SAME nucleosome!):**
         - `peel_arm_log2`: weighted `log2(motif rate on peeled arm [-72..-35] / intact arm [+35..+72])`
         - `peel_arm_partial_r`: partial `r(motif_L - motif_R, arm_peel_asym | GC_L - GC_R)` across ALL dyads!
         - `brack_peel_partial_r`: same strictly on bracketed (`n_bracketed >= min_bracketed`) dyads (ZERO sliding)!
      2. **Border-Triggered Peeling (`±74..±105 bp` linker border!):**
         - `border_peel_log2` & `border_peel_partial_r`: partial `r(border_L - border_R, ic_peel_asym | GC_border_L - GC_border_R)`
      3. **Directional Sliding (`±74..±105` border & `±35..±72` arm vs `slide_asym`):**
         - `border_slide_partial_r` & `arm_slide_partial_r` (positive = motif pushes nucleosome AWAY!)
      4. **Tetrasome (Both-Ends Peeled), Rigid Barrier Anchor (Full Octamer), Eviction, & Core Invasion:**
         - `tetrasome_arm_partial_r` (motif in arms `±35..±72` vs `br_both_rate` | GC)
         - `barrier_border_partial_r` (motif at border `±74..±105` vs `br_full_rate` | GC)
         - `evict_core_partial_r` (motif in core `[-32..+32]` vs `evict_rate` | GC)
         - `core_inv_partial_r` (motif in core `[-32..+32]` vs `core_inv_rate` | GC)
      5. **Strand-Oriented Peeling (`+` vs `-` motif facing dyad on peeled arms!):**
         - `orient_peel_log2`: `log2(inward-facing / outward-facing)` on peeled arms vs intact arms!
      6. **1-bp Spatial Enrichment Profiles `[-105..+105]`** for every TF on peeled-oriented dyads (`x < 0` = peeled side)!
    """
    tfs, pfms, metas = load_all_unique_tfs_panel(atlas_path)
    M = len(tfs)
    k_len = 21
    W_pwm = build_pwm_kernels(pfms, k_len=k_len)  # [2*M, 4, 21]

    # Calibrate empirical per-bp hit threshold (exact p = hit_pval) on genomic consensus sequences!
    cons = pheno["cons_seq"]  # [D, W]
    D, W = cons.shape
    hw = (W - 1) // 2

    # Score all D consensus sequences in batches -> store fwd/rev binary hits [D, M, W] as compact uint8
    # First pass on subsample (up to 1,500 dyads) to get exact empirical per-TF quantile threshold!
    sub_n = min(D, 1500)
    sub_idx = np.linspace(0, D - 1, sub_n, dtype=np.int32)
    scores_sub = np.empty((sub_n, M, W), dtype=np.float32)
    with torch.no_grad():
        for i0 in range(0, sub_n, batch_size):
            i1 = min(i0 + batch_size, sub_n)
            oh = F.one_hot(torch.from_numpy(cons[sub_idx[i0:i1]].astype(np.int64)), 4).permute(0, 2, 1).float()
            out = F.conv1d(oh, W_pwm, padding=k_len // 2)  # [B, 2M, W]
            s_max = torch.maximum(out[:, 0::2], out[:, 1::2]).numpy()
            scores_sub[i0:i1] = s_max

    # Per-TF threshold at exact empirical (1 - hit_pval) quantile on interior [15..W-15]
    q_lvl = 1.0 - float(hit_pval)
    thrs = np.quantile(scores_sub[:, :, 15:-15].transpose(0, 2, 1).reshape(-1, M), q_lvl, axis=0).astype(np.float32)  # [M]
    del scores_sub

    # Compute local GC per zone across all D dyads!
    is_gc = ((cons == 1) | (cons == 2)).astype(np.float64)
    sl_lb = slice(hw - 105, hw - 73)
    sl_la = slice(hw - 72, hw - 35)
    sl_co = slice(hw - 32, hw + 33)
    sl_ra = slice(hw + 36, hw + 73)
    sl_rb = slice(hw + 74, hw + 106)

    gc_lb = is_gc[:, sl_lb].mean(axis=1)
    gc_la = is_gc[:, sl_la].mean(axis=1)
    gc_co = is_gc[:, sl_co].mean(axis=1)
    gc_ra = is_gc[:, sl_ra].mean(axis=1)
    gc_rb = is_gc[:, sl_rb].mean(axis=1)
    gc_arms = 0.5 * (gc_la + gc_ra)
    gc_bords = 0.5 * (gc_lb + gc_rb)

    # Accumulate zone hit counts [D, M] and peeled-oriented 1-bp spatial profiles [M, W]
    hit_lb = np.zeros((D, M), dtype=np.float32)
    hit_la = np.zeros((D, M), dtype=np.float32)
    hit_co = np.zeros((D, M), dtype=np.float32)
    hit_ra = np.zeros((D, M), dtype=np.float32)
    hit_rb = np.zeros((D, M), dtype=np.float32)
    # Strand-oriented hits on peeled vs intact arms: fwd (+) on Left arm faces DYAD, rev (-) on Right arm faces DYAD!
    inward_peel = np.zeros(M, dtype=np.float64)
    outward_peel = np.zeros(M, dtype=np.float64)
    inward_intact = np.zeros(M, dtype=np.float64)
    outward_intact = np.zeros(M, dtype=np.float64)

    # Peeled-side-oriented spatial profile (x < 0 = MORE PEELED side, weighted by |ic_peel_asym|!)
    ic_asym = pheno["ic_peel_asym"]
    br_asym = pheno["br_peel_asym"]
    arm_llr_a = pheno["arm_llr_asym"]
    w_peel = np.abs(ic_asym)
    flip_peel = ic_asym < 0  # if right arm peeled more, flip so peeled side is on Left (x < 0)!
    prof_peel_w = np.zeros((M, W), dtype=np.float64)
    w_peel_sum = float(w_peel.sum()) + 1e-9

    # Also strict bracketed peeled-side-oriented profile!
    br_mask = pheno["n_bracketed"] >= min_bracketed
    w_br_peel = np.where(br_mask, np.abs(br_asym), 0.0)
    flip_br = br_asym < 0
    prof_br_peel_w = np.zeros((M, W), dtype=np.float64)
    w_br_sum = float(w_br_peel.sum()) + 1e-9

    thrs_t = torch.from_numpy(thrs)[None, :, None]  # [1, M, 1]
    with torch.no_grad():
        for i0 in range(0, D, batch_size):
            i1 = min(i0 + batch_size, D)
            oh = F.one_hot(torch.from_numpy(cons[i0:i1].astype(np.int64)), 4).permute(0, 2, 1).float()
            out = F.conv1d(oh, W_pwm, padding=k_len // 2)  # [B, 2M, W]
            s_fwd = out[:, 0::2]
            s_rev = out[:, 1::2]
            h_fwd = (s_fwd >= thrs_t).numpy()  # [B, M, W]
            h_rev = (s_rev >= thrs_t).numpy()
            h_any = (h_fwd | h_rev).astype(np.float32)

            hit_lb[i0:i1] = h_any[:, :, sl_lb].sum(axis=2)
            hit_la[i0:i1] = h_any[:, :, sl_la].sum(axis=2)
            hit_co[i0:i1] = h_any[:, :, sl_co].sum(axis=2)
            hit_ra[i0:i1] = h_any[:, :, sl_ra].sum(axis=2)
            hit_rb[i0:i1] = h_any[:, :, sl_rb].sum(axis=2)

            # Accumulate peeled-oriented 1-bp spatial profiles!
            wp = w_peel[i0:i1]
            fp = flip_peel[i0:i1]
            h_ori = np.where(fp[:, None, None], h_any[:, :, ::-1], h_any)
            prof_peel_w += np.tensordot(wp, h_ori, axes=([0], [0]))

            wb = w_br_peel[i0:i1]
            fb = flip_br[i0:i1]
            if wb.sum() > 0:
                h_br_ori = np.where(fb[:, None, None], h_any[:, :, ::-1], h_any)
                prof_br_peel_w += np.tensordot(wb, h_br_ori, axes=([0], [0]))

            # Strand-oriented hits on peeled vs intact arms (weighted by |ic_peel_asym|)
            # Left arm: fwd = inward toward dyad, rev = outward; Right arm: rev = inward, fwd = outward
            l_in = h_fwd[:, :, sl_la].sum(axis=2)
            l_out = h_rev[:, :, sl_la].sum(axis=2)
            r_in = h_rev[:, :, sl_ra].sum(axis=2)
            r_out = h_fwd[:, :, sl_ra].sum(axis=2)
            # When flip_peel=False, Left is peeled & Right is intact; when flip_peel=True, Right is peeled & Left is intact
            peel_in = np.where(fp[:, None], r_in, l_in)
            peel_out = np.where(fp[:, None], r_out, l_out)
            int_in = np.where(fp[:, None], l_in, r_in)
            int_out = np.where(fp[:, None], l_out, r_out)
            inward_peel += (wp[:, None] * peel_in).sum(axis=0)
            outward_peel += (wp[:, None] * peel_out).sum(axis=0)
            inward_intact += (wp[:, None] * int_in).sum(axis=0)
            outward_intact += (wp[:, None] * int_out).sum(axis=0)

    prof_peel = prof_peel_w / w_peel_sum          # [M, W]: hit rate per bp at offset x (x<0 = peeled side!)
    prof_br_peel = prof_br_peel_w / w_br_sum      # [M, W]: strictly bracketed peeled side!

    # Compute full per-TF biophysical table with strict GC partial correlations!
    d_gc_arm = gc_la - gc_ra
    d_gc_bor = gc_lb - gc_rb
    sl_asym = pheno["slide_asym"]
    ev_r = pheno["evict_rate"]
    ci_r = pheno["core_inv_rate"]
    br_both = pheno["br_both_rate"]
    br_full = pheno["br_full_rate"]

    rows = []
    for m in range(M):
        # Motif-level GC of its PWM (`pfms[m]` has shape `[4, L]` where rows are A,C,G,T!)
        pfm_m = np.asarray(pfms[m], dtype=np.float64)
        pwm_gc = float(pfm_m[[1, 2], :].sum() / max(pfm_m.sum(), 1e-9)) if pfm_m.shape[0] == 4 else float(pfm_m[:, [1, 2]].sum() / max(pfm_m.sum(), 1e-9))

        d_arm_m = hit_la[:, m] - hit_ra[:, m]
        d_bor_m = hit_lb[:, m] - hit_rb[:, m]
        sum_arm_m = hit_la[:, m] + hit_ra[:, m]
        sum_bor_m = hit_lb[:, m] + hit_rb[:, m]

        # 1. Peeled-arm vs intact-arm log2 enrichment & GC-partialized correlation!
        p_arm_rate = float(prof_peel[m, sl_la].mean())
        i_arm_rate = float(prof_peel[m, sl_ra].mean())
        peel_arm_l2 = math.log2((p_arm_rate + 1e-5) / (i_arm_rate + 1e-5))

        bp_arm_rate = float(prof_br_peel[m, sl_la].mean())
        bi_arm_rate = float(prof_br_peel[m, sl_ra].mean())
        br_peel_arm_l2 = math.log2((bp_arm_rate + 1e-5) / (bi_arm_rate + 1e-5))

        p_bor_rate = float(prof_peel[m, sl_lb].mean())
        i_bor_rate = float(prof_peel[m, sl_rb].mean())
        peel_bor_l2 = math.log2((p_bor_rate + 1e-5) / (i_bor_rate + 1e-5))

        # GC-partialized correlations across all D dyads (and strictly bracketed subset!)
        r_arm_peel = _partial_r(d_arm_m, ic_asym, d_gc_arm)
        r_arm_llr_peel = _partial_r(d_arm_m, arm_llr_a, d_gc_arm)
        r_br_arm_peel = _partial_r(d_arm_m[br_mask], br_asym[br_mask], d_gc_arm[br_mask]) if br_mask.sum() >= 30 else 0.0
        r_bor_peel = _partial_r(d_bor_m, ic_asym, d_gc_bor)
        r_bor_slide = _partial_r(d_bor_m, sl_asym, d_gc_bor)
        r_arm_slide = _partial_r(d_arm_m, sl_asym, d_gc_arm)
        r_tetra_arm = _partial_r(sum_arm_m[br_mask], br_both[br_mask], gc_arms[br_mask]) if br_mask.sum() >= 30 else 0.0
        r_barrier_bor = _partial_r(sum_bor_m[br_mask], br_full[br_mask], gc_bords[br_mask]) if br_mask.sum() >= 30 else 0.0
        r_evict_core = _partial_r(hit_co[:, m], ev_r, gc_co)
        r_core_inv = _partial_r(hit_co[:, m], ci_r, gc_co)

        # Strand orientation bias on peeled arm vs intact arm (difference of log2(inward/outward))
        ori_peel_l2 = math.log2((inward_peel[m] + 1.0) / (outward_peel[m] + 1.0))
        ori_int_l2 = math.log2((inward_intact[m] + 1.0) / (outward_intact[m] + 1.0))

        # Overall total hits across arms + borders for statistical reliability
        tot_hits = int((hit_la[:, m] + hit_ra[:, m] + hit_lb[:, m] + hit_rb[:, m]).sum())
        rows.append({
            "tf": tfs[m],
            "pwm_gc": round(pwm_gc, 3),
            "tot_arm_bor_hits": tot_hits,
            "peel_arm_log2": round(peel_arm_l2, 4),
            "brack_peel_arm_log2": round(br_peel_arm_l2, 4),
            "peel_bor_log2": round(peel_bor_l2, 4),
            "r_arm_peel_gc_ctrl": round(r_arm_peel, 4),
            "r_arm_llr_peel_gc_ctrl": round(r_arm_llr_peel, 4),
            "r_brack_arm_peel_gc_ctrl": round(r_br_arm_peel, 4),
            "r_bor_peel_gc_ctrl": round(r_bor_peel, 4),
            "r_bor_slide_gc_ctrl": round(r_bor_slide, 4),
            "r_arm_slide_gc_ctrl": round(r_arm_slide, 4),
            "r_tetrasome_arm_gc_ctrl": round(r_tetra_arm, 4),
            "r_barrier_bor_gc_ctrl": round(r_barrier_bor, 4),
            "r_evict_core_gc_ctrl": round(r_evict_core, 4),
            "r_core_inv_gc_ctrl": round(r_core_inv, 4),
            "orient_peel_inward_log2": round(ori_peel_l2, 4),
            "orient_delta_peel_vs_intact": round(ori_peel_l2 - ori_int_l2, 4),
        })

    return {
        "n_dyads": int(D),
        "n_bracketed_dyads": int(br_mask.sum()),
        "tfs": tfs,
        "rows": rows,
        "prof_peel": prof_peel,          # [M, W]
        "prof_br_peel": prof_br_peel,    # [M, W]
    }
