#!/usr/bin/env python3
"""Public GM12878 chr20: K-mer-Debiased 121-TF Motif Biophysics at Nucleosome Borders, Peeled Ends, & Cores.

Scans all 121 HT-SELEX/NCAP-SELEX TFs across unique held-out GM12878 consensus dyads (`[-110..+110]`),
strictly controlling for both Hia5 7-mer bias (via exact `LLR = eO - eP`) and DNA GC content (via
within-nucleosome peeled-vs-intact comparison + GC-partialized correlations):
  - Panel A: Peeled-Arm (`SHL ±4..±7`) vs Border-Triggered Peeling (`±74..±105`) 2D TF Landscape!
  - Panel B: Functional Taxonomy of Top TFs across 5 Modes (Arm Peeling, Border Peeling, Sliding,
             Both-Ends Tetrasome Breathing, & Full Eviction — all GC-controlled!).
  - Panel C: 1-bp Spatial Motif Profiles across `[-105..+105]` on Peeled-Side-Oriented Dyads
             (`x < 0` = Peeled H2A-H2B Arm, `x > 0` = Intact Opposite Arm of the SAME nucleosome!).
  - Panel D: Strand-Oriented Peeling Asymmetry & NCAP-SELEX Structural Family Summary.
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
from fiberseq_nuc_motifs import compute_dyad_single_molecule_phenotypes, scan_motifs_on_nucleosome_phenotypes
from fiberseq_nuc_states import extract_consensus_dyad_windows

FMOL_TE = Path("/tmp/tfin3d_fiberseq/chr20_fmol_dense/te.fmol")
HSMM_NPZ = Path("/tmp/tfin3d_fiberseq/gm12878_chr20_hsmm_unsup.npz")
OUT_DIR = BASE / "diff_footprint_pilot"
OUT_JSON = OUT_DIR / "fiberseq_nuc_motifs_results.json"
OUT_PNG = OUT_DIR / "fiberseq_nuc_motifs_figure.png"


def _smooth1d(v: np.ndarray, sigma: float = 4.0) -> np.ndarray:
    gx = np.arange(-12, 13, dtype=np.float64)
    gk = np.exp(-0.5 * (gx / sigma) ** 2); gk /= gk.sum()
    return np.convolve(np.pad(v, 12, mode="edge"), gk, mode="valid")


def main() -> None:
    t0 = time.perf_counter()
    hsmm = FiberSeqHSMM.load_npz(HSMM_NPZ)
    mm = FmolMmapFile(FMOL_TE)
    coords = np.array(mm.mmap["coord"])
    uniq_c, inv, cnts = np.unique(coords, return_inverse=True, return_counts=True)
    qual = np.flatnonzero(cnts >= 10)
    rng = np.random.default_rng(31)
    if len(qual) > 3500:
        qual = np.sort(rng.choice(qual, size=3500, replace=False))
    order = np.argsort(inv, kind="mergesort")
    s_inv = inv[order]
    starts = np.searchsorted(s_inv, qual, side="left")
    ends = np.searchsorted(s_inv, qual, side="right")

    idx_list, slices = [], []
    cur = 0
    for li in range(len(qual)):
        idx = order[starts[li] : ends[li]][:32]
        idx_list.append(idx)
        slices.append((cur, cur + len(idx)))
        cur += len(idx)
    all_idx = np.concatenate(idx_list)
    sq_all = np.array(mm.mmap["seq"][all_idx], copy=True)
    md_all = np.array(mm.mmap["mod"][all_idx], copy=True)

    print(f"Running C99 7-mer EB HSMM on {len(sq_all):,} held-out GM12878 fibers across {len(qual):,} loci...", flush=True)
    res_h = hsmm.infer_batch(sq_all, md_all, threads=8)

    # Extract fixed consensus dyads with half_win=110 ([-110..+110] covers full +/-105 bp border!)
    dw = extract_consensus_dyad_windows(
        sq_all, md_all, res_h["post_N"], res_h["post_dyad"], slices,
        half_win=110, min_fibers=10, min_dyad_peak=0.007, min_core_postN=0.52,
        min_linker_contrast=0.04, max_per_locus=2, orient_to_nfr=False,
    )
    print(f"Extracted {len(dw['seq']):,} single nucleosomes across {dw['n_dyads']:,} unique consensus dyads!", flush=True)

    pheno = compute_dyad_single_molecule_phenotypes(dw["seq"], dw["mod"], dw["post_N"], dw["dyad_id"], hsmm)
    scan = scan_motifs_on_nucleosome_phenotypes(pheno, hit_pval=1.5e-3, min_bracketed=3)
    rows = scan["rows"]

    top_arm_peel = sorted(rows, key=lambda r: -r["r_arm_peel_gc_ctrl"])[:15]
    top_bor_peel = sorted(rows, key=lambda r: -r["r_bor_peel_gc_ctrl"])[:15]
    top_slide = sorted(rows, key=lambda r: -r["r_bor_slide_gc_ctrl"])[:15]
    top_tetra = sorted(rows, key=lambda r: -r["r_tetrasome_arm_gc_ctrl"])[:15]
    top_evict = sorted(rows, key=lambda r: -r["r_evict_core_gc_ctrl"])[:15]
    top_core_inv = sorted(rows, key=lambda r: -r["r_core_inv_gc_ctrl"])[:15]
    top_orient = sorted(rows, key=lambda r: -abs(r["orient_delta_peel_vs_intact"]))[:12]

    # Diagnostic check: confirm GC bias was genuinely controlled!
    gc_v = np.array([r["pwm_gc"] for r in rows])
    r_gc_arm = float(np.corrcoef(gc_v, [r["r_arm_peel_gc_ctrl"] for r in rows])[0, 1])
    r_gc_bor = float(np.corrcoef(gc_v, [r["r_bor_peel_gc_ctrl"] for r in rows])[0, 1])
    print(f"GC-control audit: r(PWM_GC, r_arm_peel_gc_ctrl)={r_gc_arm:+.3f}, r(PWM_GC, r_bor_peel_gc_ctrl)={r_gc_bor:+.3f}", flush=True)
    print("Top Arm Peelers (SHL +/-4..7, GC-ctrl):", [(r["tf"], r["r_arm_peel_gc_ctrl"], r["peel_arm_log2"]) for r in top_arm_peel[:10]], flush=True)
    print("Top Border Peelers (+/-74..105, GC-ctrl):", [(r["tf"], r["r_bor_peel_gc_ctrl"], r["peel_bor_log2"]) for r in top_bor_peel[:10]], flush=True)
    print("Top Border Sliders (push away):", [(r["tf"], r["r_bor_slide_gc_ctrl"]) for r in top_slide[:8]], flush=True)
    print("Top Tetrasome (Both-Ends Peeled):", [(r["tf"], r["r_tetrasome_arm_gc_ctrl"]) for r in top_tetra[:8]], flush=True)
    print("Top Evictors (Core):", [(r["tf"], r["r_evict_core_gc_ctrl"]) for r in top_evict[:8]], flush=True)
    print("Top Internal Core Invaders:", [(r["tf"], r["r_core_inv_gc_ctrl"]) for r in top_core_inv[:8]], flush=True)

    summary = {
        "dataset": "PUBLIC GM12878 chr20 (Hia5)",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "n_unique_dyads": scan["n_dyads"],
        "n_bracketed_dyads": scan["n_bracketed_dyads"],
        "n_single_nucleosomes": int(len(dw["seq"])),
        "gc_control_audit_r_arm": round(r_gc_arm, 4),
        "gc_control_audit_r_bor": round(r_gc_bor, 4),
        "top_arm_peelers": top_arm_peel,
        "top_border_peelers": top_bor_peel,
        "top_border_sliders": top_slide,
        "top_tetrasome_inducers": top_tetra,
        "top_evictors": top_evict,
        "top_core_invaders": top_core_inv,
        "top_strand_oriented_peelers": top_orient,
        "all_121_rows": rows,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")

    # =========================================================================
    # RENDER 4-PANEL PUBLICATION FIGURE (PUBLIC GM12878)
    # =========================================================================
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.6,
        "axes.titlesize": 10.3, "axes.titleweight": "bold",
        "axes.edgecolor": "#334155", "axes.linewidth": 0.9,
    })
    fig = plt.figure(figsize=(18.6, 12.4), dpi=200, facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.27)

    # Panel A: 2D Landscape — Arm Peeling (SHL ±4..±7) vs Border-Triggered Peeling (±74..±105)!
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_facecolor("#FAFBFD")
    x_arm = np.array([r["r_arm_peel_gc_ctrl"] for r in rows])
    y_bor = np.array([r["r_bor_peel_gc_ctrl"] for r in rows])
    c_ev = np.array([r["r_evict_core_gc_ctrl"] for r in rows])
    sc = ax_a.scatter(x_arm, y_bor, c=c_ev, cmap="coolwarm", vmin=-0.06, vmax=0.10, s=42, edgecolors="#1E293B", linewidths=0.5, alpha=0.88)
    ax_a.axhline(0, color="#64748B", linestyle="--", linewidth=0.9)
    ax_a.axvline(0, color="#64748B", linestyle="--", linewidth=0.9)
    # Annotate top peelers & notable landmarks with simple non-overlapping offsets!
    to_label = [r for r in rows if r["tf"] in set([r["tf"] for r in top_arm_peel[:6]] + [r["tf"] for r in top_bor_peel[:5]] + ["CTCF", "SPI1", "IRF4", "FOXA1", "POU2F2", "NRF1"])]
    placed = []
    for r in sorted(to_label, key=lambda z: -(abs(z["r_arm_peel_gc_ctrl"]) + abs(z["r_bor_peel_gc_ctrl"]))):
        px, py = r["r_arm_peel_gc_ctrl"], r["r_bor_peel_gc_ctrl"]
        ox, oy = 4, 3
        for qx, qy in placed:
            if abs(px - qx) < 0.009 and abs(py - qy) < 0.006:
                oy = -10 if oy > 0 else 10
        placed.append((px, py))
        ax_a.annotate(
            r["tf"], (px, py),
            xytext=(ox, oy), textcoords="offset points", fontsize=7.4, fontweight="bold", color="#0F172A",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.5) if abs(oy) >= 9 else None,
        )
    cb = fig.colorbar(sc, ax=ax_a, fraction=0.04, pad=0.02)
    cb.set_label("Core Eviction partial r (|GC)", fontsize=8.0, fontweight="bold")
    ax_a.set_xlabel("Peeled H2A-H2B Arm Enrichment (SHL ±4..±7, GC-controlled partial r)", fontsize=8.5, fontweight="bold")
    ax_a.set_ylabel("Border-Triggered Peeling (±74..±105 Linker, GC-controlled partial r)", fontsize=8.5, fontweight="bold")
    ax_a.set_title(f"A. 121-TF Landscape: End-Peelers vs Border Anchors (GM12878, n={scan['n_dyads']:,} dyads)", loc="left", pad=8)
    ax_a.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax_a.spines["top"].set_visible(False); ax_a.spines["right"].set_visible(False)

    # Panel B: 5-Mode Mechanistic Heatmap for Top 20 Discovered TFs!
    ax_b = fig.add_subplot(gs[0, 1])
    # Select union of top TFs across modes
    pick_tfs = []
    for lst in (top_arm_peel[:7], top_bor_peel[:5], top_slide[:4], top_tetra[:4], top_evict[:4], top_core_inv[:3]):
        for r in lst:
            if r["tf"] not in pick_tfs:
                pick_tfs.append(r["tf"])
    pick_tfs = pick_tfs[:20]
    rmap = {r["tf"]: r for r in rows}
    cols = ["r_arm_peel_gc_ctrl", "r_bor_peel_gc_ctrl", "r_bor_slide_gc_ctrl", "r_tetrasome_arm_gc_ctrl", "r_evict_core_gc_ctrl", "r_core_inv_gc_ctrl"]
    col_lbls = ["Arm Peel\n(SHL±4-7)", "Border Peel\n(±74-105)", "Push Slide\n(Border)", "Tetrasome\n(Both Ends)", "Core\nEviction", "Internal\nCore m6A"]
    mat = np.array([[rmap[t][c] for c in cols] for t in pick_tfs], dtype=np.float64)
    vmax = max(float(np.abs(mat).max()), 0.08)
    im = ax_b.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    for i in range(len(pick_tfs)):
        for j in range(len(cols)):
            v = mat[i, j]
            if abs(v) >= 0.03:
                ax_b.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.6, fontweight="bold",
                          color="white" if abs(v) > 0.55 * vmax else "#0F172A")
    ax_b.set_xticks(range(len(cols))); ax_b.set_xticklabels(col_lbls, fontsize=7.6, fontweight="bold")
    ax_b.set_yticks(range(len(pick_tfs))); ax_b.set_yticklabels(pick_tfs, fontsize=7.8, fontweight="bold")
    cb2 = fig.colorbar(im, ax=ax_b, fraction=0.04, pad=0.02)
    cb2.set_label("GC-Controlled Partial r", fontsize=8.0, fontweight="bold")
    ax_b.set_title("B. Mechanistic Modes Across Top 20 TFs (All GC-Controlled Partial r)", loc="left", pad=8)

    # Panel C: 1-bp Spatial Motif Profile on Peeled-Oriented Dyads (x < 0 = Peeled Side, x > 0 = Intact Side!)
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.set_facecolor("#FAFBFD")
    x1 = np.arange(-110, 111)
    tfs = scan["tfs"]
    prof = scan["prof_peel"]  # [M, 221]
    show_spatial = []
    for cand in [r["tf"] for r in top_arm_peel[:4]] + [r["tf"] for r in top_bor_peel[:2]] + ["CTCF", "SPI1", "IRF4"]:
        if cand in tfs and cand not in show_spatial:
            show_spatial.append(cand)
    show_spatial = show_spatial[:6]
    pal = ["#DC2626", "#2563EB", "#059669", "#7C3AED", "#D97706", "#0F172A"]
    for idx_s, tf in enumerate(show_spatial):
        mi = tfs.index(tf)
        p_sm = _smooth1d(prof[mi], sigma=4.0)
        bg_m = float(p_sm[10:-10].mean())
        ax_c.plot(x1, p_sm / max(bg_m, 1e-6), color=pal[idx_s], linewidth=2.1, label=f"{tf} (arm log2={rmap[tf]['peel_arm_log2']:+.2f})")
    ax_c.axvspan(-73, -35, color="#FEE2E2", alpha=0.55, label="Peeled H2A-H2B Arm (-73..-35)")
    ax_c.axvspan(35, 73, color="#DBEAFE", alpha=0.45, label="Intact Opposite Arm (+35..+73)")
    ax_c.axvline(0, color="#0F172A", linestyle="--", linewidth=1.2)
    ax_c.axhline(1.0, color="#64748B", linestyle=":", linewidth=1.0)
    ax_c.set_xlim(-105, 105)
    ax_c.set_xlabel("Distance from Consensus Dyad (bp)  [← PEELED ARM & BORDER  |  INTACT ARM & BORDER →]", fontsize=8.4, fontweight="bold")
    ax_c.set_ylabel("Relative Motif Density (Fold over Dyad Mean)", fontsize=8.6, fontweight="bold")
    ax_c.set_title("C. Spatial Motif Enrichment: Peeled Side vs Opposite Intact Side of SAME Nucleosomes", loc="left", pad=8)
    ax_c.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.9)
    ax_c.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)

    # Panel D: Within-Nucleosome Peeled-Arm Log2 Fold Enrichment (Top 14 Peelers vs Bottom 6 Stabilizers!)
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.set_facecolor("#FAFBFD")
    by_l2 = sorted(rows, key=lambda r: -r["peel_arm_log2"])
    bar_rows = by_l2[:12] + by_l2[-6:]
    bar_lbls = [f"{r['tf']} (GC={r['pwm_gc']:.2f})" for r in bar_rows]
    bar_vals = [r["peel_arm_log2"] for r in bar_rows]
    bar_cols = ["#DC2626" if v > 0 else "#2563EB" for v in bar_vals]
    yb = np.arange(len(bar_rows))
    ax_d.barh(yb, bar_vals, color=bar_cols, alpha=0.86, edgecolor="#1E293B", linewidth=0.5)
    ax_d.axvline(0, color="#0F172A", linewidth=1.0)
    ax_d.set_yticks(yb); ax_d.set_yticklabels(bar_lbls, fontsize=7.6)
    ax_d.invert_yaxis()
    ax_d.set_xlabel("Within-Nucleosome log2(Motif on Peeled Arm / Motif on Intact Opposite Arm)", fontsize=8.3, fontweight="bold")
    ax_d.set_title("D. Strongest Asymmetric End-Peeling vs End-Stabilizing TFs (Public GM12878)", loc="left", pad=8)
    ax_d.grid(True, axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax_d.spines["top"].set_visible(False); ax_d.spines["right"].set_visible(False)

    fig.suptitle(
        "K-mer-Debiased 121-TF Motif Biophysics at Nucleosome Borders, Peeled Ends & Cores (Public GM12878 chr20)",
        fontsize=12.4, fontweight="bold", color="#0F172A", y=0.985,
    )
    fig.savefig(OUT_PNG, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_PNG} & {OUT_JSON} in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
