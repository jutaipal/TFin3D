#!/usr/bin/env python3
"""Render a visual Fiber-to-Fiber Chromatin Edit Graph showing REAL single-molecule PacBio HiFi
Fiber-seq reads (m6A ticks, 5mC CpGs, nucleosome ovals) edited directly into other fibers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import torch

from fiberseq_edit_graph_flow import BIN_BP, extract_dyad_bins_nms
from fiberseq_mmap import FmolMmapFile, unpack_fseq_u8_to_x8

BASE = Path(__file__).resolve().parent
DEFAULT_FMOL = Path("/tmp/tfin3d_fiberseq/chr20_fmol_bundles/te.fmol")
DEFAULT_JSON = BASE / "diff_footprint_pilot" / "fiberseq_edit_graph_flow_results.json"
DEFAULT_OUT = BASE / "diff_footprint_pilot" / "fiberseq_fiber_to_fiber_edit_graph.png"


def _extract_real_fibers_at_locus(fmol_path: Path, coord_target: int) -> list[dict]:
    mm = FmolMmapFile(fmol_path)
    coords = np.array(mm.mmap["coord"])
    idx = np.flatnonzero(coords == coord_target)
    rec = mm.mmap[idx]
    s_t = torch.from_numpy(np.array(rec["seq"], copy=True))
    m_t = torch.from_numpy(np.array(rec["mod"], copy=True))
    x8 = unpack_fseq_u8_to_x8(s_t, m_t).numpy()  # [N, 8, 512]

    fibers = []
    for k in range(len(idx)):
        f_u8 = rec["nuc_flags"][k]
        in_nuc = (f_u8 & 1) != 0
        ft_d = ((f_u8 & 2) != 0).astype(np.float32)
        in_msp = (f_u8 & 4) != 0
        dyad_bins = extract_dyad_bins_nms(ft_d, thresh=0.5)
        # Snap to 16-bp key matching showcase_locus_edit_graph (merge_tol_bins=1 -> step=2)
        snap_key = tuple(sorted({int(round(u / 2.0) * 2) for u in dyad_bins}))
        # Real base-resolution m6A (mA + TomA > 0.5) and 5mC (mC + GomC > 0.5) positions
        m6a_pos = np.flatnonzero((x8[k, 4] + x8[k, 5]) > 0.5)
        m5c_pos = np.flatnonzero((x8[k, 6] + x8[k, 7]) > 0.5)
        # Extract contiguous fibertools nucleosome intervals (start, end)
        nuc_spans = []
        in_run = False
        r0 = 0
        for p_i, val in enumerate(in_nuc):
            if val and not in_run:
                r0 = p_i
                in_run = True
            elif not val and in_run:
                if p_i - r0 >= 25:
                    nuc_spans.append((r0, p_i))
                in_run = False
        if in_run and (len(in_nuc) - r0) >= 25:
            nuc_spans.append((r0, len(in_nuc)))

        fibers.append({
            "f_idx": k,
            "hp": int(rec["hp"][k]),
            "m6a_rate": float(rec["m6a_rate"][k]),
            "n_m6a": int(rec["n_m6a"][k]),
            "dyad_bins": dyad_bins,
            "dyads_bp": [int(u * BIN_BP) for u in dyad_bins],
            "snap_key": snap_key,
            "nuc_spans": nuc_spans,
            "m6a_pos": m6a_pos,
            "m5c_pos": m5c_pos,
            "in_msp": in_msp,
        })
    return fibers


def _draw_mini_fiber_card(
    ax,
    cx: float,
    cy: float,
    w: float,
    h: float,
    fib: dict,
    border_col: str,
    highlight: bool = False,
) -> None:
    """Draw a real 512-bp single-molecule Fiber-seq read inside a clean rounded card."""
    card = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor="#FFFBEB" if highlight else "white",
        edgecolor="#EA580C" if highlight else border_col,
        linewidth=2.2 if highlight else 1.25,
        zorder=5,
    )
    ax.add_patch(card)

    # Fiber backbone inside top 62% of card
    x0 = cx - w * 0.45
    fw = w * 0.90
    fy = cy + h * 0.13
    ax.plot([x0, x0 + fw], [fy, fy], color="#94A3B8", lw=1.6, zorder=6)

    # Real fibertools nucleosome ovals
    for s_bp, e_bp in fib["nuc_spans"]:
        nx0 = x0 + (s_bp / 512.0) * fw
        nw = max(((e_bp - s_bp) / 512.0) * fw, 0.04)
        oval = FancyBboxPatch(
            (nx0, fy - h * 0.18), nw, h * 0.36,
            boxstyle="round,pad=0.0,rounding_size=0.06",
            facecolor="#CBD5E1", edgecolor="#475569", lw=0.85, alpha=0.92, zorder=7,
        )
        ax.add_patch(oval)

    # Real single-molecule m6A methylation ticks (emerald green)
    if len(fib["m6a_pos"]) > 0:
        mx = x0 + (fib["m6a_pos"] / 512.0) * fw
        ax.vlines(mx, fy - h * 0.19, fy + h * 0.19, color="#059669", lw=0.95, alpha=0.92, zorder=8)

    # Real 5mC CpG marks (orange dots on top edge)
    if len(fib["m5c_pos"]) > 0:
        cx5 = x0 + (fib["m5c_pos"] / 512.0) * fw
        ax.scatter(cx5, np.full_like(cx5, fy + h * 0.21), s=7.0, color="#F97316", marker="D", zorder=9, lw=0)

    # Bottom caption line
    dy_s = "Open NFR" if not fib["dyads_bp"] else ",".join(str(b) for b in fib["dyads_bp"]) + "bp"
    lbl = f"F{fib['f_idx']} (HP{fib['hp']}) | {dy_s} | {fib['n_m6a']} m6A"
    ax.text(cx, cy - h * 0.27, lbl, ha="center", va="center", fontsize=6.1, fontweight="bold" if highlight else "normal", color="#0F172A", zorder=10)


def render_fiber_to_fiber_figure(fmol_path: Path, results_json: Path, out_png: Path) -> Path:
    data = json.loads(results_json.read_text())
    sg = data["showcase_locus_edit_graph"]
    coord = int(sg["coord_start"])
    fibers = _extract_real_fibers_at_locus(fmol_path, coord)

    # Map showcase graph node IDs -> real fibers via snap_key
    fib_by_key: dict[tuple[int, ...], list[dict]] = {}
    for f in fibers:
        fib_by_key.setdefault(f["snap_key"], []).append(f)

    node_to_fiber: dict[int, dict] = {}
    for n in sg["nodes"]:
        key = tuple(n["dyads_bins"])
        flist = fib_by_key.get(key)
        if flist:
            node_to_fiber[n["id"]] = flist[0]

    # Highlighted real closed -> open 5-fiber trajectory:
    #   node 8 (F13: [128, 304, 488]) -> node 15 (F5: [296, 488]) -> node 16 (F12: [320, 488])
    #   -> node 18 (F11: [480]) -> node 0 (F10: [] Open NFR)
    traj_nodes = [8, 15, 16, 18, 0]
    traj_edges_set = {(8, 15), (15, 16), (16, 18), (18, 0), (0, 18)}
    traj_nodes_set = set(traj_nodes)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
    })

    fig = plt.figure(figsize=(17.5, 13.8), dpi=200, facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1.05], hspace=0.22)

    # =========================================================================
    # PANEL A: Full Fiber-to-Fiber Chromatin Edit Graph (All 19 Real Fibers!)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_facecolor("#FAFBFD")

    col_x = {3: 0.0, 2: 3.45, 1: 6.90, 0: 10.15}
    by_nd: dict[int, list[dict]] = {3: [], 2: [], 1: [], 0: []}
    for n in sg["nodes"]:
        by_nd[min(max(n["n_dyads"], 0), 3)].append(n)

    pos: dict[int, tuple[float, float]] = {}
    for nd, nlist in by_nd.items():
        nlist.sort(key=lambda x: (np.mean(x["dyads_bp"]) if x["dyads_bp"] else 256.0, x["id"]))
        k = len(nlist)
        ys = np.linspace(6.4, 0.6, k) if k > 1 else [3.5]
        for idx_y, n in enumerate(nlist):
            pos[n["id"]] = (col_x[nd], float(ys[idx_y]))

    col_meta = [
        (0.0, "3 Nucleosomes (Closed)", "#FEE2E2", "#991B1B"),
        (3.45, "2 Nucleosomes (Intermediate / Shifted)", "#FEF3C7", "#92400E"),
        (6.90, "1 Nucleosome (Opening)", "#DBEAFE", "#1E40AF"),
        (10.15, "0 Nucleosomes (Open NFR)", "#DCFCE7", "#166534"),
    ]
    for cx, title, bg, fg in col_meta:
        rect = FancyBboxPatch(
            (cx - 1.15, 0.02), 2.30, 6.95,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor=bg, edgecolor="none", alpha=0.33, zorder=0,
        )
        ax_a.add_patch(rect)
        ax_a.text(cx, 7.12, title, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=fg)

    ecolor = {"SLIDE": "#2563EB", "EVICT": "#DC2626", "ASSEMBLE": "#16A34A", "MIXED": "#7C3AED"}
    node_edge = {3: "#991B1B", 2: "#92400E", 1: "#1E40AF", 0: "#166534"}

    drawn_edges = [e for e in sg["edges"] if max(e["p_fwd"], e["p_rev"]) >= 0.015]
    drawn_edges.sort(key=lambda e: ((e["src"], e["dst"]) in traj_edges_set, max(e["p_fwd"], e["p_rev"])))

    placed_lbls: list[tuple[float, float]] = []
    for e in drawn_edges:
        u, v = e["src"], e["dst"]
        is_traj = (u, v) in traj_edges_set or (v, u) in traj_edges_set
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        pf, pr = e["p_fwd"], e["p_rev"]
        etype = e["edit_type"]

        # For highlighted trajectory, orient explicitly along 8 -> 15 -> 16 -> 18 -> 0
        if is_traj:
            i_u = traj_nodes.index(u) if u in traj_nodes else 99
            i_v = traj_nodes.index(v) if v in traj_nodes else 99
            if i_u < i_v:
                sx, sy, tx, ty, p_dom = x1, y1, x2, y2, pf
                dom_type = etype
            else:
                sx, sy, tx, ty, p_dom = x2, y2, x1, y1, pr
                dom_type = "EVICT" if etype == "ASSEMBLE" else ("ASSEMBLE" if etype == "EVICT" else etype)
            col = "#EA580C" if dom_type != "SLIDE" else "#1D4ED8"
            lw = 3.2
            alpha = 0.96
            zord = 4
        else:
            if pf >= pr:
                sx, sy, tx, ty, p_dom = x1, y1, x2, y2, pf
                dom_type = etype
            else:
                sx, sy, tx, ty, p_dom = x2, y2, x1, y1, pr
                dom_type = "EVICT" if etype == "ASSEMBLE" else ("ASSEMBLE" if etype == "EVICT" else etype)
            col = ecolor.get(dom_type, "#64748B")
            lw = 0.7 + 1.8 * min(p_dom, 1.0)
            alpha = 0.24 + 0.42 * min(p_dom, 1.0)
            zord = 2

        rad = 0.28 if abs(sx - tx) < 0.2 else (0.12 if sy <= ty else -0.12)
        arr = FancyArrowPatch(
            (sx, sy), (tx, ty),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6.0,head_width=3.5",
            linewidth=lw, color=col, alpha=alpha,
            shrinkA=46, shrinkB=46, zorder=zord,
        )
        ax_a.add_patch(arr)

        if is_traj or (p_dom >= 0.45 and abs(sx - tx) > 0.5):
            mx = 0.50 * (sx + tx) + (0.45 if abs(sx - tx) < 0.2 else 0.0)
            my = 0.50 * (sy + ty) + (0.0 if abs(sx - tx) < 0.2 else (0.14 if rad > 0 else -0.14))
            for ox, oy in placed_lbls:
                if abs(mx - ox) < 1.15 and abs(my - oy) < 0.36:
                    my += 0.38 if my >= oy else -0.38
            if is_traj or all(not (abs(mx - ox) < 1.0 and abs(my - oy) < 0.28) for ox, oy in placed_lbls):
                placed_lbls.append((mx, my))
                if is_traj:
                    lbl_dir = (
                        e["label"].replace("ASSEMBLE", "EVICT")
                        if (dom_type == "EVICT" and "ASSEMBLE" in e["label"])
                        else e["label"]
                    )
                    txt = f"{lbl_dir} (p={p_dom:.2f})"
                else:
                    txt = f"{dom_type[:5]} p={p_dom:.2f}"
                ax_a.text(
                    mx, my, txt, fontsize=6.8 if is_traj else 6.2,
                    fontweight="bold", color=col, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFF7ED" if is_traj else "white", edgecolor=col, alpha=0.95, lw=0.9 if is_traj else 0.6),
                    zorder=9,
                )

    for n in sg["nodes"]:
        nid = n["id"]
        nx, ny = pos[nid]
        nd = min(max(n["n_dyads"], 0), 3)
        fib = node_to_fiber[nid]
        _draw_mini_fiber_card(
            ax_a, nx, ny, w=2.08, h=0.66, fib=fib,
            border_col=node_edge[nd], highlight=(nid in traj_nodes_set),
        )

    leg_a = [
        mpatches.Patch(facecolor="#CBD5E1", edgecolor="#475569", label="Nucleosome footprint (fibertools ns/nl)"),
        mpatches.Patch(color="#059669", label="Real single-molecule m6A ticks"),
        mpatches.Patch(color="#F97316", label="Endogenous 5mC (CpG)"),
        mpatches.Patch(color="#EA580C", label="Highlighted Closed→Open path (Panel B)"),
        mpatches.Patch(color="#2563EB", label="SLIDE"),
        mpatches.Patch(color="#DC2626", label="EVICT"),
        mpatches.Patch(color="#7C3AED", label="MIXED"),
    ]
    ax_a.legend(handles=leg_a, loc="lower center", bbox_to_anchor=(0.5, -0.045), frameon=True, facecolor="white", fontsize=7.8, ncol=4)
    ax_a.set_title(
        f"A. Fiber-to-Fiber Chromatin Edit Graph — 19 Real GM12878 PacBio HiFi Fibers at chr20:{coord:,}–{coord+512:,}\n"
        f"(Each node is a real 512-bp single molecule; directed arrows show physical edits with learned CTMC probabilities)",
        pad=14,
    )
    ax_a.set_xlim(-1.35, 11.50)
    ax_a.set_ylim(-0.50, 7.65)
    ax_a.axis("off")

    # =========================================================================
    # PANEL B: Zoomed Base-Pair Aligned Step-by-Step Fiber Edit Trajectory
    # =========================================================================
    ax_b = fig.add_subplot(gs[1, 0])
    ax_b.set_facecolor("#FFFFFF")

    # Top track: locus .admc3 biophysical TF-open & nucleosome affinity profiles along 0..512 bp
    qf = np.asarray(sg["q_feats_norm"], dtype=np.float64)  # [4, 64]: [a_nuc, log_z_tf, tf_open, tf_occ]
    x_bp_bins = (np.arange(64) + 0.5) * 8.0
    tf_open_s = qf[2]
    tf_open_norm = (tf_open_s - tf_open_s.min()) / max(tf_open_s.max() - tf_open_s.min(), 1e-6)
    y_track = 5.45
    ax_b.fill_between(x_bp_bins, y_track, y_track + 0.55 * tf_open_norm, color="#DBEAFE", edgecolor="#2563EB", lw=1.2, alpha=0.85, zorder=2)
    ax_b.text(-8, y_track + 0.25, "TFin3D .admc3\nTF Opening\nQuasi-Feature", ha="right", va="center", fontsize=8.0, fontweight="bold", color="#1E40AF")

    # Mark top TF peaks along 0..512 bp
    top_tfs_lbl = "Top TFs at locus: " + ", ".join(f"{t} ({v:.2f})" for t, v in sg["top_tfs_at_locus"][:5])
    ax_b.text(256, y_track + 0.68, top_tfs_lbl, ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1E3A8A")

    # Lookup edge descriptions between consecutive trajectory nodes
    edge_lookup = {}
    for e in sg["edges"]:
        edge_lookup[(e["src"], e["dst"])] = (e["edit_type"], e["label"], e["p_fwd"], e["rate_bio_fwd"])
        edge_lookup[(e["dst"], e["src"])] = (
            "EVICT" if e["edit_type"] == "ASSEMBLE" else ("ASSEMBLE" if e["edit_type"] == "EVICT" else e["edit_type"]),
            e["label"], e["p_rev"], e["rate_bio_rev"],
        )

    step_annotations = [
        ("EVICT nucleosome @ 128 bp  (p = 0.33, λ = 0.013)", "evict", 55, 201),
        ("SLIDE nucleosome 296 → 320 bp  (+24 bp, p = 0.06)", "slide", 296, 320),
        ("EVICT nucleosome @ 320 bp  (p = 0.90, λ = 0.238)", "evict", 247, 393),
        ("EVICT nucleosome @ 480 bp  (p = 0.37, λ = 0.747)  →  Fully Open NFR!", "evict", 407, 512),
    ]

    ys_traj = [4.45, 3.40, 2.35, 1.30, 0.25]
    state_titles = [
        "Step 0: Closed\n(3 nucs)",
        "Step 1: Left opens\n(2 nucs)",
        "Step 2: Nuc slides\n(2 nucs)",
        "Step 3: Center opens\n(1 nuc)",
        "Step 4: Open NFR\n(0 nucs)",
    ]

    for si, (nid, y_row) in enumerate(zip(traj_nodes, ys_traj)):
        fib = node_to_fiber[nid]
        # DNA backbone bar
        ax_b.plot([0, 512], [y_row, y_row], color="#64748B", lw=2.6, zorder=3)
        # Accessible MSP shading (soft mint background)
        in_msp = fib["in_msp"]
        if np.any(in_msp):
            ax_b.fill_between(np.arange(512), y_row - 0.24, y_row + 0.24, where=in_msp, color="#DCFCE7", alpha=0.65, zorder=1)
        # Real nucleosome footprints (Rectangle avoids FancyBboxPatch aspect-ratio distortion on 512:6 axes)
        for s_bp, e_bp in fib["nuc_spans"]:
            box = mpatches.Rectangle(
                (s_bp, y_row - 0.20), e_bp - s_bp, 0.40,
                facecolor="#CBD5E1", edgecolor="#334155", lw=1.35, alpha=0.92, zorder=4,
            )
            ax_b.add_patch(box)
        # Dyad vertical markers + bp labels inside nucleosomes
        for dbp in fib["dyads_bp"]:
            ax_b.plot([dbp, dbp], [y_row - 0.21, y_row + 0.21], color="#0F172A", lw=1.4, ls="--", zorder=6)
            ax_b.text(dbp, y_row + 0.24, f"{dbp} bp", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#334155", zorder=7)
        # Real single-molecule m6A ticks
        if len(fib["m6a_pos"]) > 0:
            ax_b.vlines(fib["m6a_pos"], y_row - 0.21, y_row + 0.21, color="#059669", lw=1.35, alpha=0.92, zorder=5)
        # Real 5mC CpGs
        if len(fib["m5c_pos"]) > 0:
            ax_b.scatter(fib["m5c_pos"], np.full_like(fib["m5c_pos"], y_row - 0.25), s=18, color="#F97316", marker="D", zorder=7, lw=0)

        # Left label (fiber metadata)
        ax_b.text(
            -8, y_row,
            f"{state_titles[si]}\nF{fib['f_idx']} (HP{fib['hp']}) • {fib['n_m6a']} m6A ({100*fib['m6a_rate']:.1f}%)",
            ha="right", va="center", fontsize=8.0, fontweight="bold", color="#0F172A",
        )

        # Draw explicit visual edit indicator between Step si and Step si+1
        if si < len(traj_nodes) - 1:
            txt_e, kind_e, x_lo, x_hi = step_annotations[si]
            y_mid = 0.5 * (y_row + ys_traj[si + 1])
            if kind_e == "evict":
                # Red dashed highlight box around the evicted nucleosome on Step si + downward arrow to newly methylated open DNA on Step si+1
                hl = mpatches.Rectangle(
                    (x_lo, y_row - 0.23), x_hi - x_lo, 0.46,
                    facecolor="none", edgecolor="#DC2626", lw=2.1, ls="--", zorder=8,
                )
                ax_b.add_patch(hl)
                xm = 0.5 * (x_lo + x_hi)
                ax_b.annotate(
                    "", xy=(xm, ys_traj[si + 1] + 0.25), xytext=(xm, y_row - 0.25),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", color="#DC2626", lw=2.2),
                    zorder=9,
                )
                tx_lbl = xm + 12 if xm < 350 else xm - 12
                ha_lbl = "left" if xm < 350 else "right"
                ax_b.text(
                    tx_lbl, y_mid, txt_e, ha=ha_lbl, va="center", fontsize=8.0, fontweight="bold", color="#991B1B",
                    bbox=dict(boxstyle="round,pad=0.20", facecolor="#FEF2F2", edgecolor="#DC2626", lw=0.8),
                    zorder=10,
                )
            else:
                # Blue curved slide arrow from x_lo on row si to x_hi on row si+1
                arr_s = FancyArrowPatch(
                    (x_lo, y_row - 0.23), (x_hi, ys_traj[si + 1] + 0.25),
                    connectionstyle="arc3,rad=-0.18",
                    arrowstyle="-|>,head_length=6.5,head_width=3.8",
                    color="#2563EB", lw=2.4, zorder=9,
                )
                ax_b.add_patch(arr_s)
                ax_b.text(
                    x_hi + 16, y_mid, txt_e, ha="left", va="center", fontsize=8.0, fontweight="bold", color="#1E40AF",
                    bbox=dict(boxstyle="round,pad=0.20", facecolor="#EFF6FF", edgecolor="#2563EB", lw=0.8),
                    zorder=10,
                )

    ax_b.set_xlim(-105, 522)
    ax_b.set_ylim(-0.35, 6.40)
    ax_b.set_xticks([0, 64, 128, 192, 256, 320, 384, 448, 512])
    ax_b.set_xlabel(f"Position along Locus Window chr20:{coord:,}–{coord+512:,} (bp)", fontweight="bold", fontsize=10.0)
    ax_b.set_yticks([])
    for sp_name in ("top", "right", "left"):
        ax_b.spines[sp_name].set_visible(False)
    ax_b.grid(True, axis="x", ls=":", alpha=0.45)
    ax_b.set_title(
        "B. Base-Pair Aligned Fiber-to-Fiber Edit Movie Along Highlighted Closed → Open Path (Real PacBio HiFi Reads)",
        pad=10,
    )

    fig.suptitle(
        "Single-Molecule Fiber-to-Fiber Chromatin Edit Graph: Real GM12878 Fibers Edited Into Other Fibers",
        fontsize=14.2, fontweight="bold", y=0.975, color="#0F172A",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved fiber-to-fiber edit graph to {out_png} ({out_png.stat().st_size / 1024:.1f} KB)", flush=True)
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fmol", type=Path, default=DEFAULT_FMOL)
    ap.add_argument("--results-json", type=Path, default=DEFAULT_JSON)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    render_fiber_to_fiber_figure(args.fmol, args.results_json, args.out)


if __name__ == "__main__":
    main()
