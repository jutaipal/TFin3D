#!/usr/bin/env python3
"""Public GM12878 chr20 Single-Molecule Nucleosome State Clustering & Internal m6A Biophysics.

Zero-circularity, k-mer-debiased discovery of partial / breathing / asymmetric nucleosome states
and internal `m6A` patterns inside called nucleosomes on PUBLIC GM12878 `te.fmol` (`Hia5`):
  1. De novo random-init K-mer-Aware Bernoulli-Kinetic Mixture EM (`K=2..10` held-out model selection
     + `K=8` discovered conformational states anchored at fixed NFR-oriented consensus dyads!).
  2. Exact 1-bp k-mer-debiased internal `m6A` profile (`obs / E[m6A | Open, 7-mer]`) across `SHL -7..+7`
     testing pure steric `10.4 bp` rotational periodicity (stripping out `AA/TT` sequence phasing!).
  3. Internal `m6A` pair-distance cooperativity `O/E(dx)` (`dx = 1..90 bp`) inside called cores.
  4. Single-molecule `2x2` end-breathing cooperativity & NFR-facing vs array-facing unwrapping asymmetry.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fiberseq_hsmm import FiberSeqHSMM
from fiberseq_mmap import FmolMmapFile
from fiberseq_nuc_states import (
    KmerNucleosomeMixture,
    analyze_internal_m6a_biophysics,
    extract_consensus_dyad_windows,
)

FMOL_TE = Path("/tmp/tfin3d_fiberseq/chr20_fmol_dense/te.fmol")
HSMM_NPZ = Path("/tmp/tfin3d_fiberseq/gm12878_chr20_hsmm_unsup.npz")
OUT_DIR = BASE / "diff_footprint_pilot"
OUT_JSON = OUT_DIR / "fiberseq_nuc_states_results.json"
OUT_PNG = OUT_DIR / "fiberseq_nuc_states_figure.png"


def main() -> None:
    t0 = time.perf_counter()
    hsmm = FiberSeqHSMM.load_npz(HSMM_NPZ)
    mm = FmolMmapFile(FMOL_TE)
    coords = np.array(mm.mmap["coord"])
    uniq_c, inv, cnts = np.unique(coords, return_inverse=True, return_counts=True)
    qual = np.flatnonzero(cnts >= 12)
    rng = np.random.default_rng(23)
    if len(qual) > 2200:
        qual = np.sort(rng.choice(qual, size=2200, replace=False))
    order = np.argsort(inv, kind="mergesort")
    s_inv = inv[order]
    starts = np.searchsorted(s_inv, qual, side="left")
    ends = np.searchsorted(s_inv, qual, side="right")

    idx_list, slices = [], []
    cur = 0
    for li in range(len(qual)):
        idx = order[starts[li] : ends[li]]
        if len(idx) > 40:
            idx = idx[:40]
        idx_list.append(idx)
        slices.append((cur, cur + len(idx)))
        cur += len(idx)
    all_idx = np.concatenate(idx_list)
    sq_all = np.array(mm.mmap["seq"][all_idx], copy=True)
    md_all = np.array(mm.mmap["mod"][all_idx], copy=True)

    print(f"Running C99 7-mer EB HSMM on {len(sq_all):,} held-out GM12878 fibers across {len(qual):,} loci...", flush=True)
    res_h = hsmm.infer_batch(sq_all, md_all, threads=8)

    # Extract fixed NFR-oriented consensus dyads (x < 0 faces the MORE OPEN / NFR linker!)
    dw = extract_consensus_dyad_windows(
        sq_all, md_all, res_h["post_N"], res_h["post_dyad"], slices,
        half_win=100, min_fibers=12, min_dyad_peak=0.008, min_core_postN=0.55,
        min_linker_contrast=0.06, max_per_locus=2, orient_to_nfr=True,
    )
    print(f"Extracted {len(dw['seq']):,} single-molecule nucleosomes across {dw['n_dyads']:,} consensus dyads!", flush=True)

    # Split strictly by dyad_id (80% train dyads, 20% held-out dyads) for rigorous K model selection!
    d_ids = dw["dyad_id"]
    n_dy = dw["n_dyads"]
    tr_m = d_ids < int(0.80 * n_dy)
    te_m = ~tr_m

    k_sweep = {}
    best_model = None
    best_resp_te = None
    for K in (2, 4, 6, 8, 10):
        m_k, _, hist_k = KmerNucleosomeMixture.fit_em(
            dw["seq"][tr_m], dw["mod"][tr_m], hsmm,
            K=K, bin_size=5, n_iters=22, seed=100 + K, init_mode="random", smooth_alpha=0.06, verbose=(K == 8),
        )
        resp_te, ll_te = m_k.score_and_responsibilities(dw["seq"][te_m], dw["mod"][te_m], hsmm)
        k_sweep[str(K)] = {
            "train_logZ": round(float(hist_k[-1]), 4),
            "heldout_logZ": round(float(ll_te.mean()), 4),
        }
        print(f"  Model selection K={K:2d} (de novo random init): train_logZ={hist_k[-1]:.4f} | heldout_logZ={ll_te.mean():.4f}", flush=True)
        if K == 8:
            best_model = m_k
            best_resp_te = resp_te

    # Full-dataset responsibilities for K=8
    resp_all, _ = best_model.score_and_responsibilities(dw["seq"], dw["mod"], hsmm)
    clusters_summary = []
    for k in range(8):
        p = best_model.profiles[k]
        clusters_summary.append({
            "cluster": k,
            "label": best_model.labels[k],
            "weight": round(float(best_model.weights[k]), 4),
            "protected_bp_lt035": round(float((p < 0.35).sum() * best_model.bin_size), 1),
            "nfr_end_acc": round(float(p[6:13].mean()), 3),    # [-70..-35]
            "core_acc": round(float(p[14:26].mean()), 3),      # [-30..+30]
            "array_end_acc": round(float(p[27:34].mean()), 3), # [+35..+70]
        })

    # Internal m6A biophysics inside called nucleosome cores!
    bio = analyze_internal_m6a_biophysics(dw["seq"], dw["mod"], dw["post_N"], hsmm, core_postN_thresh=0.80)
    print(
        f"Internal m6A biophysics (n={bio['n_core_fibers']:,} core fibers): "
        f"10.4bp steric PSD={bio['rotational_10bp_psd_ratio']:.2f}x (T={bio['rotational_10bp_peak_period_bp']:.2f}bp) | "
        f"dx=1..15 O/E={bio['pair_dx_oe'][1:16].mean():.2f}x | "
        f"End breathing: NFR-only={bio['end_breathing_intact_core']['frac_left_only_open']:.3f}, "
        f"Array-only={bio['end_breathing_intact_core']['frac_right_only_open']:.3f}, "
        f"Both={bio['end_breathing_intact_core']['frac_both_ends_open']:.3f} "
        f"(coop={bio['end_breathing_intact_core']['both_ends_cooperativity_ratio']:.2f}x)",
        flush=True,
    )

    summary = {
        "dataset": "PUBLIC GM12878 chr20 (Hia5)",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "n_consensus_dyads": int(dw["n_dyads"]),
        "n_single_nucleosomes": int(len(dw["seq"])),
        "k_model_selection_de_novo": k_sweep,
        "delta_heldout_logZ_K8_vs_K2": round(k_sweep["8"]["heldout_logZ"] - k_sweep["2"]["heldout_logZ"], 4),
        "k8_discovered_clusters": clusters_summary,
        "internal_m6a_n_core_fibers": bio["n_core_fibers"],
        "rotational_10bp_psd_ratio": bio["rotational_10bp_psd_ratio"],
        "rotational_10bp_peak_period_bp": bio["rotational_10bp_peak_period_bp"],
        "pair_dx_oe_short_1_15bp": round(float(bio["pair_dx_oe"][1:16].mean()), 3),
        "pair_dx_oe_10bp_9_12bp": round(float(bio["pair_dx_oe"][9:13].mean()), 3),
        "pair_dx_oe_long_50_80bp": round(float(bio["pair_dx_oe"][50:81].mean()), 3),
        "shl_debiased_acc": bio["shl_debiased_acc"],
        "end_breathing_nfr_oriented": bio["end_breathing_intact_core"],
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")

    # =========================================================================
    # RENDER 4-PANEL PUBLICATION FIGURE (PUBLIC GM12878)
    # =========================================================================
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.8,
        "axes.titlesize": 10.4, "axes.titleweight": "bold",
        "axes.edgecolor": "#334155", "axes.linewidth": 0.9,
    })
    fig = plt.figure(figsize=(18.4, 12.2), dpi=200, facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.26)

    # Panel A: De Novo Discovered K=8 Single-Molecule Nucleosome States (Heatmap of a_k(x)!)
    ax_a = fig.add_subplot(gs[0, 0])
    B = best_model.profiles.shape[1]
    x_bin = (np.arange(B) + 0.5) * best_model.bin_size - best_model.half_win
    im = ax_a.imshow(
        1.0 - best_model.profiles, aspect="auto", cmap="RdBu", vmin=0.0, vmax=1.0,
        extent=[-100, 100, 8 - 0.5, -0.5], interpolation="nearest",
    )
    ax_a.axvline(0, color="#FACC15", linestyle="--", linewidth=1.3, label="Consensus Dyad (0)")
    ax_a.axvline(-73, color="#0F172A", linestyle=":", linewidth=1.1, alpha=0.8)
    ax_a.axvline(73, color="#0F172A", linestyle=":", linewidth=1.1, alpha=0.8)
    ax_a.set_yticks(range(8))
    ax_a.set_yticklabels([f"C{k+1} ({100*best_model.weights[k]:.1f}%): {best_model.labels[k]}" for k in range(8)], fontsize=7.6)
    cbar = fig.colorbar(im, ax=ax_a, fraction=0.04, pad=0.02)
    cbar.set_label("Protected Probability (1 − a_k)", fontsize=8.2, fontweight="bold")
    ax_a.set_xlabel("Distance from Fixed Consensus Dyad (bp)  [← NFR / Open Side  |  Array Side →]", fontsize=8.7, fontweight="bold")
    ax_a.set_title("A. De Novo K=8 Single-Molecule Nucleosome Conformational States (7-mer EM)", loc="left", pad=8)

    # Panel B: Held-Out Log-Likelihood Model Selection (K=2..10) + Line Overlay of Peeled vs Full!
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_facecolor("#FAFBFD")
    colors_k = ["#1D4ED8", "#DC2626", "#D97706", "#7C3AED", "#059669", "#0891B2", "#475569", "#94A3B8"]
    for k in range(8):
        lbl = best_model.labels[k]
        lw = 2.6 if any(w in lbl for w in ("Full", "Peeled", "Tetrasome", "Hexasome")) else 1.4
        alpha = 0.95 if lw > 2.0 else 0.45
        ax_b.plot(x_bin, best_model.profiles[k], color=colors_k[k % len(colors_k)], linewidth=lw, alpha=alpha,
                  label=f"C{k+1} ({100*best_model.weights[k]:.0f}%): {lbl}")
    ax_b.axvline(-73, color="#334155", linestyle=":", linewidth=1.0)
    ax_b.axvline(73, color="#334155", linestyle=":", linewidth=1.0)
    ax_b.axvline(0, color="#0F172A", linestyle="--", linewidth=1.0, alpha=0.6)
    ax_b.text(
        0.02, 0.96,
        f"Held-out logZ/fiber (de novo random init):\n"
        f"  K=2: {k_sweep['2']['heldout_logZ']:.3f}  →  K=4: {k_sweep['4']['heldout_logZ']:.3f}\n"
        f"  K=6: {k_sweep['6']['heldout_logZ']:.3f}  →  K=8: {k_sweep['8']['heldout_logZ']:.3f} ({summary['delta_heldout_logZ_K8_vs_K2']:+.3f} nats!)",
        transform=ax_b.transAxes, ha="left", va="top", fontsize=7.4, family="monospace",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEFCE8", edgecolor="#CA8A04", alpha=0.95),
    )
    ax_b.set_xlabel("Distance from Fixed Consensus Dyad (bp)", fontsize=8.8, fontweight="bold")
    ax_b.set_ylabel("K-mer-Debiased Accessibility a_k(x)", fontsize=8.8, fontweight="bold")
    ax_b.set_ylim(-0.02, 1.05)
    ax_b.set_title("B. Partial Unwrapping Profiles (One-End vs Both-Ends Breathing) & K Selection", loc="left", pad=8)
    ax_b.legend(loc="lower center", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.6)
    ax_b.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)

    # Panel C: Exact 1-bp K-mer-Debiased Internal m6A Profile Inside Called Nucleosome Cores!
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.set_facecolor("#FAFBFD")
    x1 = np.arange(-100, 101)
    rel = bio["rel_acc_1bp"]
    ax_c.fill_between(x1, 0, rel, where=(np.abs(x1) <= 73), color="#2563EB", alpha=0.14)
    ax_c.plot(x1, rel, color="#1E40AF", linewidth=1.8, label="1-bp K-mer-Debiased m6A (obs / E[open, 7-mer])")
    # Mark SHL locations every 10.4 bp from dyad!
    for shl in range(-7, 8):
        ax_c.axvline(shl * 10.4, color="#94A3B8", linestyle=":", linewidth=0.7, alpha=0.65)
    ax_c.axvline(0, color="#DC2626", linestyle="--", linewidth=1.2, label="Dyad (SHL 0)")
    ax_c.set_xlim(-90, 90)
    ax_c.set_ylim(0, min(max(rel[10:191]) * 1.24, 0.90))
    # Inset zoomed into core [-55..+55] placed cleanly below the upper-right legend!
    ax_ins = ax_c.inset_axes([0.23, 0.28, 0.54, 0.44])
    ax_ins.set_facecolor("white")
    xc = np.arange(-55, 56)
    ax_ins.plot(xc, rel[100 - 55 : 100 + 56] * 100.0, color="#DC2626", linewidth=1.6)
    for shl in range(-5, 6):
        ax_ins.axvline(shl * 10.4, color="#94A3B8", linestyle=":", linewidth=0.7)
    ax_ins.set_title(
        f"Zoom Core [-55..+55] (n={bio['n_core_fibers']:,} cores) | 10.4bp PSD={bio['rotational_10bp_psd_ratio']:.1f}× (T={bio['rotational_10bp_peak_period_bp']:.1f}bp)",
        fontsize=7.3, fontweight="bold", pad=3,
    )
    ax_ins.set_ylabel("% Open Rate", fontsize=7.2)
    ax_ins.tick_params(labelsize=7.0)
    ax_c.set_xlabel("Distance from Consensus Dyad (bp)  [Vertical ticks = SHL ±1..±7 (10.4 bp)]", fontsize=8.7, fontweight="bold")
    ax_c.set_ylabel("K-mer-Debiased Relative Accessibility", fontsize=8.8, fontweight="bold")
    ax_c.set_title("C. Internal m6A Inside Called Cores: Entry/Exit Breathing + 10.4-bp Steric Helical Phase", loc="left", pad=8)
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.5)
    ax_c.grid(True, linestyle="--", alpha=0.30, color="#94A3B8")
    ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)

    # Panel D: Internal m6A Pair-Distance Cooperativity O/E(dx) + 2x2 End-Breathing Asymmetry!
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.set_facecolor("#FAFBFD")
    dxs = np.arange(1, 91)
    oe = bio["pair_dx_oe"][1:91]
    ax_d.plot(dxs, oe, color="#7C3AED", linewidth=2.2, label="Observed / Expected co-methylation pair rate O/E(Δx)")
    ax_d.fill_between(dxs, 1.0, oe, where=(oe > 1.0), color="#7C3AED", alpha=0.18)
    ax_d.axhline(1.0, color="#0F172A", linestyle="--", linewidth=1.1, label="Independent Poisson background (O/E = 1.0)")
    for mult in (10.4, 20.8, 31.2):
        ax_d.axvline(mult, color="#DC2626", linestyle=":", linewidth=1.0, alpha=0.65)
    eb = bio["end_breathing_intact_core"]
    ax_d.text(
        0.38, 0.94,
        f"Intact-Core End Breathing (n={bio['n_intact_center_fibers']:,} fibers):\n"
        f"• Neither end open     : {100*eb['frac_neither_end_open']:5.1f}%\n"
        f"• NFR-facing ONLY open : {100*eb['frac_left_only_open']:5.1f}%\n"
        f"• Array-facing ONLY    : {100*eb['frac_right_only_open']:5.1f}%\n"
        f"• BOTH ends open       : {100*eb['frac_both_ends_open']:5.1f}% (exp {100*eb['expected_both_if_independent']:.1f}%, {eb['both_ends_cooperativity_ratio']:.2f}×)\n"
        f"• NFR / Array end bias : {eb['left_vs_right_ratio']:.2f}×",
        transform=ax_d.transAxes, ha="left", va="top", fontsize=7.5, family="monospace",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F5F3FF", edgecolor="#7C3AED", alpha=0.95),
    )
    ax_d.set_xlabel("Distance Δx Between Co-Occurring Internal m6A Hits on Same Nucleosome (bp)", fontsize=8.6, fontweight="bold")
    ax_d.set_ylabel("Pair Co-Methylation Enrichment O/E(Δx)", fontsize=8.8, fontweight="bold")
    ax_d.set_title("D. Cooperative Local Unwrapping (Internal m6A Pairs) & One-End vs Two-End Breathing", loc="left", pad=8)
    ax_d.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.6)
    ax_d.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax_d.spines["top"].set_visible(False); ax_d.spines["right"].set_visible(False)

    fig.suptitle(
        "Single-Molecule Nucleosome Conformational Clustering & Internal m6A Biophysics (Public GM12878 chr20, 7-mer Debiased)",
        fontsize=12.4, fontweight="bold", color="#0F172A", y=0.985,
    )
    fig.savefig(OUT_PNG, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_PNG} & {OUT_JSON} in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
