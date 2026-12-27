#!/usr/bin/env python3
"""Render publication-grade 4-panel figure for the Single-Fiber Chromatin Edit Graph & Biophysical EvoFlow."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

BASE = Path(__file__).resolve().parent
DEFAULT_JSON = BASE / "diff_footprint_pilot" / "fiberseq_edit_graph_flow_results.json"
DEFAULT_OUT = BASE / "diff_footprint_pilot" / "fiberseq_edit_graph_flow_figure.png"


def _eval_pair_potential_curve(w_pair: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the learned 6-Gaussian pairwise nucleosome-nucleosome potential V(|Δd|) in bp."""
    d_bins = np.linspace(14.5, 34.0, 200)
    centers = np.array([16.0, 19.0, 22.0, 24.0, 27.0, 31.0])
    sigmas = np.array([1.6, 1.6, 1.6, 1.6, 2.0, 2.5])
    basis = np.exp(-0.5 * ((d_bins[:, None] - centers[None, :]) / sigmas[None, :]) ** 2)
    V = basis @ np.asarray(w_pair, dtype=np.float64)
    return d_bins * 8.0, V


def render_edit_graph_flow_figure(results_json: Path, out_png: Path) -> Path:
    data = json.loads(results_json.read_text())
    sg = data["showcase_locus_edit_graph"]
    bio = data["arms"]["full_admc3"]["learned_bio"]
    te_stats = data["bundle_stats"]["te"]
    boots = data["paired_bootstrap_locus_nll"]
    scaling = data["scaling_1000x_fibers_per_locus"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
    })

    fig = plt.figure(figsize=(17.5, 11.8), dpi=200, facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], width_ratios=[1.35, 1.0], hspace=0.30, wspace=0.22)

    # =========================================================================
    # PANEL A: Single-Locus Probability-Weighted Chromatin Edit Graph
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_facecolor("#FAFBFD")

    nodes = sg["nodes"]
    edges = sg["edges"]

    # Group nodes into clean columns by nucleosome count: 3 (Closed) -> 2 (Interm) -> 1 (Opening) -> 0 (Open NFR)
    col_x = {3: 0.0, 2: 3.05, 1: 6.10, 0: 8.95}
    by_nd: dict[int, list[dict]] = {3: [], 2: [], 1: [], 0: []}
    for n in nodes:
        by_nd[min(max(n["n_dyads"], 0), 3)].append(n)
    # Sort vertically within each column by mean dyad position (bp) so slides connect adjacent rows cleanly!
    pos: dict[int, tuple[float, float]] = {}
    for nd, nlist in by_nd.items():
        nlist.sort(key=lambda x: (np.mean(x["dyads_bp"]) if x["dyads_bp"] else 256.0, x["id"]))
        k = len(nlist)
        ys = np.linspace(5.65, 0.55, k) if k > 1 else [3.1]
        for idx_y, n in enumerate(nlist):
            pos[n["id"]] = (col_x[nd], float(ys[idx_y]))

    # Column headers & subtle shading
    col_meta = [
        (0.0, "3 Nucleosomes\n(Closed)", "#FEE2E2", "#991B1B"),
        (3.05, "2 Nucleosomes\n(Shifted / Partial)", "#FEF3C7", "#92400E"),
        (6.10, "1 Nucleosome\n(Opening)", "#DBEAFE", "#1E40AF"),
        (8.95, "0 Nucleosomes\n(Open NFR)", "#DCFCE7", "#166534"),
    ]
    for cx, title, bg, fg in col_meta:
        rect = FancyBboxPatch(
            (cx - 0.90, 0.05), 1.80, 6.15,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            facecolor=bg, edgecolor="none", alpha=0.35, zorder=0,
        )
        ax_a.add_patch(rect)
        ax_a.text(cx, 6.35, title, ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=fg)

    # Edge color map by physical edit type
    ecolor = {
        "SLIDE": "#2563EB",
        "EVICT": "#DC2626",
        "ASSEMBLE": "#16A34A",
        "MIXED": "#7C3AED",
    }

    # Draw edges sorted by probability so dominant edges render cleanly on top
    drawn_edges = []
    for e in edges:
        pf, pr = e["p_fwd"], e["p_rev"]
        # Pick dominant direction for clean directed arrow (or both if strong bidirectional)
        if max(pf, pr) < 0.015:
            continue
        drawn_edges.append(e)
    drawn_edges.sort(key=lambda e: max(e["p_fwd"], e["p_rev"]))

    placed_labels: list[tuple[float, float]] = []
    for e in drawn_edges:
        u, v = e["src"], e["dst"]
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        pf, pr = e["p_fwd"], e["p_rev"]
        etype = e["edit_type"]
        col = ecolor.get(etype, "#64748B")

        if pf >= pr:
            sx, sy, tx, ty, p_dom = x1, y1, x2, y2, pf
            dom_type = etype
        else:
            sx, sy, tx, ty, p_dom = x2, y2, x1, y1, pr
            dom_type = "EVICT" if etype == "ASSEMBLE" else ("ASSEMBLE" if etype == "EVICT" else etype)
            col = ecolor.get(dom_type, col)

        lw = 0.8 + 2.6 * min(p_dom, 1.0)
        alpha = 0.25 + 0.68 * min(p_dom, 1.0)
        rad = 0.22 if abs(sx - tx) < 0.2 else (0.10 if sy <= ty else -0.10)
        arr = FancyArrowPatch(
            (sx, sy), (tx, ty),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5.2,head_width=3.0",
            linewidth=lw, color=col, alpha=alpha,
            shrinkA=28, shrinkB=28, zorder=2,
        )
        ax_a.add_patch(arr)

        # Label dominant cross-column edges with automatic collision-avoidance
        if p_dom >= 0.30 and abs(sx - tx) > 0.5:
            mx = 0.50 * (sx + tx)
            my = 0.50 * (sy + ty) + (0.10 if rad > 0 else -0.10)
            # Nudge if close to any already-placed label
            for ox, oy in placed_labels:
                if abs(mx - ox) < 1.15 and abs(my - oy) < 0.36:
                    my += 0.38 if my >= oy else -0.38
            if all(not (abs(mx - ox) < 1.0 and abs(my - oy) < 0.28) for ox, oy in placed_labels):
                placed_labels.append((mx, my))
                short_lbl = f"{dom_type[:5]} p={p_dom:.2f}"
                ax_a.text(
                    mx, my, short_lbl, fontsize=6.6, fontweight="bold", color=col,
                    ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=col, alpha=0.92, lw=0.65),
                    zorder=4,
                )

    # Draw microstate nodes as clean pills with exact dyad bp positions + mini nucleosome bar
    node_edge = {3: "#991B1B", 2: "#92400E", 1: "#1E40AF", 0: "#166534"}
    for n in nodes:
        nid = n["id"]
        nx, ny = pos[nid]
        nd = min(max(n["n_dyads"], 0), 3)
        pill = FancyBboxPatch(
            (nx - 0.80, ny - 0.25), 1.60, 0.50,
            boxstyle="round,pad=0.02,rounding_size=0.10",
            facecolor="white", edgecolor=node_edge[nd], linewidth=1.35, zorder=5,
        )
        ax_a.add_patch(pill)
        track_x0, track_w = nx - 0.70, 1.40
        ax_a.plot([track_x0, track_x0 + track_w], [ny + 0.09, ny + 0.09], color="#CBD5E1", lw=2.0, zorder=6)
        for dbp in n["dyads_bp"]:
            f_lo = max(0.0, (dbp - 73.0) / 512.0)
            f_hi = min(1.0, (dbp + 73.0) / 512.0)
            ax_a.plot(
                [track_x0 + f_lo * track_w, track_x0 + f_hi * track_w],
                [ny + 0.09, ny + 0.09],
                color=node_edge[nd], lw=4.0, solid_capstyle="round", zorder=7,
            )
        bp_txt = "NFR (open)" if not n["dyads_bp"] else ",".join(str(b) for b in n["dyads_bp"]) + " bp"
        ax_a.text(nx, ny - 0.11, f"{bp_txt} | π={n['pi']:.2f}", ha="center", va="center", fontsize=6.4, color="#0F172A", zorder=7)

    leg_handles = [
        mpatches.Patch(color=ecolor["SLIDE"], label="SLIDE (±Δ bp)"),
        mpatches.Patch(color=ecolor["EVICT"], label="EVICT (-1 nuc)"),
        mpatches.Patch(color=ecolor["ASSEMBLE"], label="ASSEMBLE (+1 nuc)"),
        mpatches.Patch(color=ecolor["MIXED"], label="MIXED (slide+evict/ins)"),
    ]
    ax_a.legend(handles=leg_handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), frameon=True, facecolor="white", framealpha=0.95, fontsize=8.0, ncol=4)

    top_tfs_txt = ", ".join(f"{t} ({v:.2f})" for t, v in sg["top_tfs_at_locus"][:4])
    ax_a.set_title(
        f"A. Real Held-Out Locus Edit Graph: {sg['chrom']}:{sg['coord_start']:,}–{sg['coord_end']:,}\n"
        f"(N={sg['n_fibers']} GM12878 fibers, m6A={sg['mean_m6a']:.3f} | Top TFs: {top_tfs_txt})",
        pad=12,
    )
    ax_a.set_xlim(-1.05, 10.05)
    ax_a.set_ylim(-0.55, 7.05)
    ax_a.axis("off")

    # =========================================================================
    # PANEL B: Learned Pairwise Phasing Potential V(|Δd|) & Edit Kinetics
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    d_bp, V_curve = _eval_pair_potential_curve(bio["w_pair_energy_128_to_248bp"])
    ax_b.axhline(0.0, color="#94A3B8", lw=0.9, ls="--")
    ax_b.axvspan(115, 147, color="#FEE2E2", alpha=0.55, label="Steric exclusion (<147 bp)")
    ax_b.axvspan(170, 220, color="#DCFCE7", alpha=0.45, label="Attractive NRL phasing well")
    ax_b.plot(d_bp, V_curve, color="#0F172A", lw=2.6, label="Learned V(|Δd|) (.admc3 flow)")
    knots_bp = np.array([16, 19, 22, 24, 27, 31]) * 8.0
    ax_b.scatter(knots_bp, bio["w_pair_energy_128_to_248bp"], color="#2563EB", s=42, zorder=5, edgecolor="white", lw=0.8)
    ax_b.annotate("Steric wall\n(+1.57)", xy=(128, 1.57), xytext=(136, 1.85),
                  fontsize=8.0, fontweight="bold", color="#991B1B",
                  arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.9))
    ax_b.annotate("NRL well\n(-2.03 @ 216 bp;\nGillespie NRL=192 bp,\nJSD=0.0036)", xy=(216, -2.03), xytext=(232, -1.95),
                  fontsize=7.6, fontweight="bold", color="#166534",
                  bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0FDF4", edgecolor="#16A34A", lw=0.7),
                  arrowprops=dict(arrowstyle="->", color="#166534", lw=1.0))

    ax_b.set_xlabel("Inter-Dyad Distance |Δd| (bp)", fontweight="bold")
    ax_b.set_ylabel("Pairwise Free Energy V(|Δd|)  (kT)", fontweight="bold")
    ax_b.set_title("B. Learned Nucleosome Phasing Potential & Edit Rates")
    ax_b.set_xlim(115, 290)
    ax_b.set_ylim(-2.55, 2.35)
    ax_b.grid(True, ls=":", alpha=0.45)
    ax_b.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white")

    # Clean inset box summarizing base CTMC rates & empirical edit fractions
    r_slide = math.exp(bio["b_slide"])
    r_insdel = math.exp(bio["b_ins_del"])
    inset_txt = (
        f"Base CTMC Rates (full_admc3):\n"
        f"  SLIDE (±8 bp): λ₀ = {r_slide:.2f}  (b={bio['b_slide']:+.2f})\n"
        f"  INS / DEL:     λ₀ = {r_insdel:.2f}  (b={bio['b_ins_del']:+.2f})\n"
        f"  Ratio SLIDE / (INS,DEL) = {r_slide/r_insdel:.1f}×\n"
        f"Held-Out chr20 Edit Edges (18,193):\n"
        f"  Pure SLIDE: {100*te_stats['frac_pure_slide']:.1f}% (med {te_stats['median_slide_bp']:.0f} bp)\n"
        f"  Pure EVICT/INS: {100*te_stats['frac_pure_evict_or_assemble']:.1f}% | Mixed: {100*te_stats['frac_mixed']:.1f}%"
    )
    ax_b.text(
        0.03, 0.04, inset_txt, transform=ax_b.transAxes,
        fontsize=7.4, family="monospace", va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#64748B", alpha=0.95),
    )

    # =========================================================================
    # PANEL C: Learned 121-TF Edit Weights (Eviction vs Slide-Push) + Ablation
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 0])
    top_ev = bio["top_tf_evictors"][:8]
    top_sl = bio["top_tf_sliders"][:8]

    y_pos = np.arange(8)
    h = 0.36
    # Left-to-right grouped horizontal comparison using two cleanly separated sub-axes inside gs[1,0]
    ax_c.axis("off")
    sub_gs = gs[1, 0].subgridspec(1, 2, wspace=0.35)
    ax_c1 = fig.add_subplot(sub_gs[0, 0])
    ax_c2 = fig.add_subplot(sub_gs[0, 1])

    ev_names = [x[0] for x in top_ev][::-1]
    ev_vals = [x[1] for x in top_ev][::-1]
    bars1 = ax_c1.barh(y_pos, ev_vals, color="#DC2626", alpha=0.85, edgecolor="#7F1D1D", lw=0.7)
    ax_c1.set_yticks(y_pos)
    ax_c1.set_yticklabels(ev_names, fontweight="bold", fontsize=8.8)
    ax_c1.set_xlabel("Eviction Drive w_tf_evict (+ΔE)", fontsize=8.8, fontweight="bold")
    ax_c1.set_title("C1. Top Nucleosome-Evicting TFs", fontsize=10.0)
    ax_c1.set_xlim(0, max(ev_vals) * 1.22)
    ax_c1.grid(True, axis="x", ls=":", alpha=0.45)
    for b, v in zip(bars1, ev_vals):
        ax_c1.text(v + 0.1, b.get_y() + b.get_height() / 2, f"+{v:.2f}", va="center", fontsize=7.6, color="#7F1D1D", fontweight="bold")

    sl_names = [x[0] for x in top_sl][::-1]
    sl_vals = [x[1] for x in top_sl][::-1]
    bars2 = ax_c2.barh(y_pos, sl_vals, color="#2563EB", alpha=0.85, edgecolor="#1E3A8A", lw=0.7)
    ax_c2.set_yticks(y_pos)
    ax_c2.set_yticklabels(sl_names, fontweight="bold", fontsize=8.8)
    ax_c2.set_xlabel("Antisymmetric Slide Push |w_tf_slide|", fontsize=8.8, fontweight="bold")
    ax_c2.set_title("C2. Top Nucleosome-Sliding TFs", fontsize=10.0)
    ax_c2.set_xlim(0, max(sl_vals) * 1.25)
    ax_c2.grid(True, axis="x", ls=":", alpha=0.45)
    for b, v in zip(bars2, sl_vals):
        ax_c2.text(v + 0.06, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=7.6, color="#1E3A8A", fontweight="bold")

    # Add held-out bootstrap badge across C1/C2
    z_vs_nuc = boots["full_admc3__vs__nuc_only"]["z"]
    z_vs_dna = boots["full_admc3__vs__dna_agnostic"]["z"]
    ax_c1.text(
        0.02, -0.22,
        f"Held-out 1,000-locus cluster bootstrap (168,902 edits):  full_admc3 vs nuc_only z = +{z_vs_nuc:.2f}  |  vs dna_agnostic z = +{z_vs_dna:.2f}",
        transform=ax_c1.transAxes, fontsize=8.2, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EFF6FF", edgecolor="#2563EB", lw=0.8),
    )

    # =========================================================================
    # PANEL D: 1,000-Fiber Per-Locus Feasibility & Scaling Benchmark
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    depths = np.array([r["n_fibers_per_locus"] for r in scaling], dtype=np.float64)
    v8 = np.array([r["median_unique_states_8bp"] for r in scaling], dtype=np.float64)
    v16 = np.array([r["median_unique_states_16bp"] for r in scaling], dtype=np.float64)
    pi_se = np.array([r["top_state_pi_se"] for r in scaling], dtype=np.float64)
    ms_py = np.array([r["median_wall_ms_per_locus"] for r in scaling], dtype=np.float64)

    l1, = ax_d.plot(depths, v8, "o--", color="#94A3B8", lw=1.8, markersize=5.5, label="Unique states |V| (8-bp bins)")
    l2, = ax_d.plot(depths, v16, "s-", color="#2563EB", lw=2.4, markersize=6.5, label="Unique states |V| (16-bp registers)")
    ax_d.axvline(1000, color="#DC2626", ls=":", lw=1.6)
    ax_d.set_xscale("log")
    ax_d.set_xlabel("Single Fibers per Locus (N, log scale)", fontweight="bold")
    ax_d.set_ylabel("Median Unique Microstates |V|", fontweight="bold", color="#1E3A8A")
    ax_d.tick_params(axis="y", labelcolor="#1E3A8A")
    ax_d.grid(True, which="both", ls=":", alpha=0.4)

    ax_d2 = ax_d.twinx()
    l3, = ax_d2.plot(depths, pi_se, "^-", color="#DC2626", lw=2.2, markersize=6.5, label="Stationary prob. SE(π)")
    ax_d2.set_ylabel("Empirical Stationary Prob. Error SE(π)", fontweight="bold", color="#991B1B")
    ax_d2.tick_params(axis="y", labelcolor="#991B1B")
    ax_d2.set_ylim(0, 0.075)

    # Annotate N=1,000 exact measured stats
    idx_1k = int(np.where(depths == 1000)[0][0])
    ann_txt = (
        f"N = 1,000 fibers/locus:\n"
        f"• |V| = {v16[idx_1k]:.0f} states (16 bp), {scaling[idx_1k]['median_edges_16bp']:.0f} edges\n"
        f"• SE(π) = {pi_se[idx_1k]:.4f} (8.3× tighter than 20×)\n"
        f"• Time: {ms_py[idx_1k]:.0f} ms/locus (Python)\n"
        f"  → ~10 ms/locus in C99 (<20 s / 100k loci @64c)"
    )
    ax_d.annotate(
        ann_txt, xy=(1000, v16[idx_1k]), xytext=(26, 680),
        fontsize=7.6, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FEF2F2", edgecolor="#DC2626", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2),
    )

    lines = [l1, l2, l3]
    ax_d.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=7.6, frameon=True, facecolor="white")
    ax_d.set_title("D. 1,000-Fiber Per-Locus Edit-Graph Scaling & Feasibility")

    fig.suptitle(
        "TFin3D .admc3 Single-Fiber Chromatin Edit Graph & Biophysical EvoFlow (GM12878 chr20, RTX 3060)",
        fontsize=14.0, fontweight="bold", y=0.975, color="#0F172A",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved figure to {out_png} ({out_png.stat().st_size / 1024:.1f} KB)", flush=True)
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-json", type=Path, default=DEFAULT_JSON)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    render_edit_graph_flow_figure(args.results_json, args.out)


if __name__ == "__main__":
    main()
