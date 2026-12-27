#!/usr/bin/env python3
"""Render publication-grade 4-panel figure for Single-Molecule Chromatin Barrier Feature Discovery."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

BASE = Path(__file__).resolve().parent
DEFAULT_JSON = BASE / "diff_footprint_pilot" / "fiberseq_barrier_features_results.json"
DEFAULT_OUT = BASE / "diff_footprint_pilot" / "fiberseq_barrier_features_figure.png"

# Family color mapping for top individual TFs
_TF_FAM_COLOR = {
    "CTCF": ("#DC2626", "Insulator (CTCF)"),
    "MAX": ("#2563EB", "E-box bHLH"),
    "CLOCK": ("#2563EB", "E-box bHLH"),
    "SREBF1": ("#2563EB", "E-box bHLH"),
    "ELF2": ("#059669", "ETS / GC-box"),
    "ELK1": ("#059669", "ETS / GC-box"),
    "ETS1": ("#059669", "ETS / GC-box"),
    "ETV3": ("#059669", "ETS / GC-box"),
    "ETV6": ("#059669", "ETS / GC-box"),
    "ETV7": ("#059669", "ETS / GC-box"),
    "ERG": ("#059669", "ETS / GC-box"),
    "EHF": ("#059669", "ETS / GC-box"),
    "SPI1": ("#059669", "ETS / GC-box"),
    "EGR1": ("#059669", "ETS / GC-box"),
    "NRF1": ("#059669", "ETS / GC-box"),
    "CREB1": ("#7C3AED", "bZIP / AP-1 / Maf"),
    "ATF6B": ("#7C3AED", "bZIP / AP-1 / Maf"),
    "MAFF": ("#7C3AED", "bZIP / AP-1 / Maf"),
    "MAFG": ("#7C3AED", "bZIP / AP-1 / Maf"),
}


def render_barrier_features_figure(results_json: Path, out_png: Path) -> Path:
    d = json.loads(results_json.read_text())
    sp = d["splits"]
    ab_g = d["nested_ablations_global"]["barrier_score"]
    ab_w = d["nested_ablations_within_locus"]["barrier_score"]
    bg = d["paired_bootstrap_global"]
    bw = d["paired_bootstrap_within_locus"]
    tf_eff = d["per_tf_cognate_barrier_effects"]
    mp = d["meta_profiles"]
    attr = d["sharp_barrier_attribution"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
    })

    fig = plt.figure(figsize=(17.6, 12.2), dpi=200, facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.12], width_ratios=[1.05, 1.05], hspace=0.33, wspace=0.25)

    # =========================================================================
    # PANEL A: Nested Out-of-Sample Ablation (Global vs Within-Locus GC-Controlled)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_facecolor("#FAFBFD")

    arm_order = [
        ("dna_mechanics", "DNA Mechanics (7f)"),
        ("dna_plus_5mc", "+ 5mC Epigenetics (10f)"),
        ("dna_5mc_plus_ctcf", "+ CTCF 5mC-Gated (12f)"),
        ("pwm_121_4base_only", "121-TF Pure 4-Base PWM"),
        ("admc3_121_5base_only", "121-TF 5-Base .admc3"),
        ("dna_plus_121tf_4base", "DNA + 121-TF 4-Base"),
        ("full_dna_5mc_121tf_coop", "Full: DNA + 5mC + 121-TF\n+ 3D Coop (258f)"),
    ]
    labels_a = [lbl for _, lbl in arm_order]
    r_glob = [ab_g[k]["test_r"] for k, _ in arm_order]
    r_with = [ab_w[k]["test_r"] for k, _ in arm_order]

    y = np.arange(len(arm_order))
    h = 0.36
    bars_g = ax_a.barh(y - h / 2, r_glob, height=h, color="#1D4ED8", alpha=0.88, edgecolor="#1E3A8A", linewidth=0.7, label="Global across loci (r)")
    bars_w = ax_a.barh(y + h / 2, r_with, height=h, color="#059669", alpha=0.88, edgecolor="#065F46", linewidth=0.7, label="Within-locus GC-controlled (r)")

    xmax_a = 0.44
    ax_a.set_xlim(0, xmax_a)
    for rect, val in zip(bars_g, r_glob):
        ax_a.text(val + 0.004, rect.get_y() + rect.get_height() / 2, f"{val:.4f}", va="center", ha="left", fontsize=8.2, color="#1E3A8A", fontweight="bold")
    for rect, val in zip(bars_w, r_with):
        ax_a.text(val + 0.004, rect.get_y() + rect.get_height() / 2, f"{val:.4f}", va="center", ha="left", fontsize=8.2, color="#065F46", fontweight="bold")

    ax_a.set_yticks(y)
    ax_a.set_yticklabels(labels_a, fontsize=8.8)
    ax_a.invert_yaxis()
    ax_a.set_xlabel("Held-out Pearson r on Composite Empirical Barrier Score B_emp(u)", fontsize=9.5, fontweight="bold")
    ax_a.set_title(
        f"A. Out-of-Sample Barrier Feature Ablation (Held-out chr20:49-63 Mb, N={sp['te_loci']:,} loci)",
        loc="left", pad=8, color="#0F172A",
    )
    ax_a.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.3)

    # Compact bootstrap significance callout box placed cleanly in right whitespace (no bar overlap!)
    b_5mc_w = bw["dna_plus_5mc__vs__dna_mechanics"]
    b_dna_tf_w = bw["dna_plus_121tf_4base__vs__dna_mechanics"]
    b_full_ctcf_w = bw["full_dna_5mc_121tf_coop__vs__dna_5mc_plus_ctcf"]
    b_admc_pwm_w = bw["admc3_121_5base_only__vs__pwm_121_4base_only"]
    au_dna = ab_w["dna_mechanics"]["test_auroc_top5pct"]
    au_full = ab_w["full_dna_5mc_121tf_coop"]["test_auroc_top5pct"]
    boot_txt = (
        "Within-Locus Bootstrap (B=1,000):\n"
        f"• .admc3 5b vs PWM 4b:  z = {b_admc_pwm_w['z']:+.1f}\n"
        f"• DNA+121-TF vs DNA:    z = {b_dna_tf_w['z']:+.1f}\n"
        f"• +5mC vs DNA mech:     z = {b_5mc_w['z']:+.1f}\n"
        f"• Full vs DNA+5mC+CTCF: z = {b_full_ctcf_w['z']:+.1f}\n"
        f"• Top-5% AUROC: {au_dna:.4f} → {au_full:.4f}"
    )
    ax_a.text(
        0.985, 0.04, boot_txt, transform=ax_a.transAxes, ha="right", va="bottom",
        fontsize=7.3, family="monospace", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#FEFCE8", edgecolor="#CA8A04", linewidth=0.9, alpha=0.96),
    )

    # =========================================================================
    # PANEL B: Top Individual TFs by Cognate Nucleosome Trough Depth (Held-Out!)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_facecolor("#FAFBFD")

    # Prefer statistically solid positive barriers (top 14 by dip_mean; ensure CTCF included if present)
    top_tfs = [r for r in tf_eff if r["dip_mean"] > 0][:14]
    if not any(r["tf"] == "CTCF" for r in top_tfs):
        ctcf_row = next((r for r in tf_eff if r["tf"] == "CTCF"), None)
        if ctcf_row is not None:
            top_tfs = [ctcf_row] + top_tfs[:13]

    yb = np.arange(len(top_tfs))
    dips = [r["dip_mean"] for r in top_tfs]
    ses = [r["dip_se"] for r in top_tfs]
    cols_b = [_TF_FAM_COLOR.get(r["tf"], ("#D97706", "Nuclear Receptor / Other"))[0] for r in top_tfs]

    ax_b.barh(yb, dips, height=0.66, color=cols_b, alpha=0.84, edgecolor="#1E293B", linewidth=0.6)
    ax_b.errorbar(dips, yb, xerr=ses, fmt="none", ecolor="#0F172A", elinewidth=1.2, capsize=2.8, zorder=5)
    ax_b.axvline(0.0, color="#334155", linewidth=0.9)

    xmax_b = max(d + s for d, s in zip(dips, ses)) * 1.44 if dips else 0.25
    ax_b.set_xlim(0, xmax_b)
    for i, r in enumerate(top_tfs):
        supp_pct = 100.0 * r["slide_cross_suppression"]
        txt = f"{r['dip_mean']:+.3f} (n={r['n_sites']}, wall {supp_pct:+.0f}%)"
        ax_b.text(r["dip_mean"] + r["dip_se"] + xmax_b * 0.015, i, txt, va="center", ha="left", fontsize=8.0, color="#1E293B")

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r["tf"] for r in top_tfs], fontsize=9.0, fontweight="bold")
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Nucleosome Trough Depth: flank_nuc(±104 bp) − center_nuc(0 bp)  [±1 SE]", fontsize=9.3, fontweight="bold")
    ax_b.set_title(
        "B. Top Individual Barrier TFs at Cognate Sites (Held-out z_pwm ≥ 4.2, n ≥ 12)",
        loc="left", pad=8, color="#0F172A",
    )
    ax_b.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    leg_b = [
        mpatches.Patch(color="#DC2626", label="CTCF Insulator"),
        mpatches.Patch(color="#2563EB", label="E-box bHLH"),
        mpatches.Patch(color="#059669", label="ETS / GC-box"),
        mpatches.Patch(color="#7C3AED", label="bZIP / Maf"),
        mpatches.Patch(color="#D97706", label="NR / Homeodomain / T-box"),
    ]
    ax_b.legend(handles=leg_b, loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)

    # =========================================================================
    # PANEL C: Single-Molecule Chromatin Meta-Profiles (±160 bp) & 5mC-Gated CTCF
    # =========================================================================
    gs_c = gs[1, 0].subgridspec(2, 1, height_ratios=[1.55, 1.0], hspace=0.14)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[1, 0], sharex=ax_c1)
    ax_c1.set_facecolor("#FAFBFD")
    ax_c2.set_facecolor("#FAFBFD")

    # Use chr20 z>=4.4 unmeth/meth CTCF if test-only CTCF has <15 sites, otherwise test-only
    ctcf_u_key = "CTCF_test_unmeth" if mp.get("CTCF_test_unmeth", {}).get("n_sites", 0) >= 15 else "CTCF_chr20_z44_unmeth"
    ctcf_m_key = "CTCF_test_meth" if mp.get("CTCF_test_meth", {}).get("n_sites", 0) >= 15 else "CTCF_chr20_z44_meth"
    ctcf_scope = "te" if "test" in ctcf_u_key else "chr20 z≥4.4"

    curves = [
        (ctcf_u_key, f"CTCF Unmethylated (5mC≤0.3, {ctcf_scope})", "#DC2626", "-", 2.3),
        (ctcf_m_key, f"CTCF Methylated (5mC≥0.45, {ctcf_scope})", "#9CA3AF", "--", 1.9),
        ("Ebox_bHLH", "E-box bHLH (MAX/CLOCK/SREBF1, te)", "#2563EB", "-", 2.0),
        ("ETS_GCbox", "ETS / GC-box (ELF2/ELK1/EGR1, te)", "#059669", "-", 1.9),
        ("Unmeth_CpG_Island", "Unmethylated CpG Island (te)", "#D97706", "-.", 1.8),
    ]

    for key, lbl, col, ls, lw in curves:
        m = mp.get(key, {})
        if m.get("n_sites", 0) < 5:
            continue
        x_bp = np.asarray(m["offsets_bp"], dtype=np.float64)
        nuc_y = np.asarray(m["nuc_occ"], dtype=np.float64)
        nuc_se = np.asarray(m["nuc_se"], dtype=np.float64)
        sc_y = np.asarray(m["slide_cross"], dtype=np.float64)
        full_lbl = f"{lbl} (n={m['n_sites']}, dip={m['dip_mean']:+.2f})"
        ax_c1.plot(x_bp, nuc_y, color=col, linestyle=ls, linewidth=lw, label=full_lbl)
        if key in (ctcf_u_key, "Ebox_bHLH"):
            ax_c1.fill_between(x_bp, nuc_y - nuc_se, nuc_y + nuc_se, color=col, alpha=0.14)
        ax_c2.plot(x_bp, sc_y, color=col, linestyle=ls, linewidth=lw * 0.9)

    for ax in (ax_c1, ax_c2):
        ax.axvline(0, color="#0F172A", linestyle=":", linewidth=1.0, alpha=0.65)
        ax.axvline(-104, color="#64748B", linestyle=":", linewidth=0.8, alpha=0.45)
        ax.axvline(104, color="#64748B", linestyle=":", linewidth=0.8, alpha=0.45)
        ax.grid(True, linestyle="--", alpha=0.3, color="#94A3B8")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ylo_c1, yhi_c1 = ax_c1.get_ylim()
    ax_c1.set_ylim(ylo_c1, yhi_c1 + 0.045)
    ax_c1.text(-104, yhi_c1 + 0.038, "−1 dyad\n(−104 bp)", ha="center", va="top", fontsize=7.6, color="#475569")
    ax_c1.text(104, yhi_c1 + 0.038, "+1 dyad\n(+104 bp)", ha="center", va="top", fontsize=7.6, color="#475569")
    ax_c1.set_ylabel("Single-Mol Nucleosome\nOccupancy", fontsize=9.0, fontweight="bold")
    ax_c1.set_title("C. Real Single-Molecule Barrier Meta-Profiles (±160 bp) & 5mC-Gated CTCF Erasure", loc="left", pad=8, color="#0F172A")
    ax_c1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.6, ncol=1)
    plt.setp(ax_c1.get_xticklabels(), visible=False)

    ax_c2.set_ylabel("Edit-Graph Slide\nCrossings / Edge", fontsize=9.0, fontweight="bold")
    ax_c2.set_xlabel("Distance from Motif / Feature Center (bp)", fontsize=9.5, fontweight="bold")

    # =========================================================================
    # PANEL D: Attribution of All Genuine Sharp Empirical Barriers (vs Closed BG)
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.set_facecolor("#FAFBFD")

    cat_spec = [
        ("CTCF", "CTCF Insulator\n(z ≥ 3.8)", "#DC2626"),
        ("Multi_TF_cluster_121", "Multi-TF Cluster\n(≥2 of 121 TFs)", "#2563EB"),
        ("Single_TF_121", "Single Cognate TF\n(1 of 121 TFs)", "#059669"),
        ("Unmeth_CpG_island", "Unmethylated CpG\n(no 121-TF hit)", "#D97706"),
        ("PolyAT_tract", "Poly(dA:dT) Tract\n(no TF / CpG)", "#7C3AED"),
        ("Unexplained_by_121TF", "Unexplained by\n121-TF Atlas", "#64748B"),
    ]
    yd = np.arange(len(cat_spec))
    sh_pct = [100.0 * attr["fractions"][k] for k, _, _ in cat_spec]
    bg_pct = [100.0 * attr["bg_fractions"][k] for k, _, _ in cat_spec]
    folds = [attr["fold_vs_closed_bg"][k] for k, _, _ in cat_spec]
    cols_d = [c for _, _, c in cat_spec]

    hd = 0.37
    ax_d.barh(yd - hd / 2, sh_pct, height=hd, color=cols_d, alpha=0.90, edgecolor="#1E293B", linewidth=0.7, label=f"Sharp Empirical Barriers (n={attr['n_sharp_barriers']})")
    ax_d.barh(yd + hd / 2, bg_pct, height=hd, color="#CBD5E1", alpha=0.85, edgecolor="#64748B", linewidth=0.7, hatch="//", label=f"Closed Chromatin Control (n={attr['n_bg_closed_control']:,})")

    xmax_d = 118.0
    ax_d.set_xlim(0, xmax_d)
    for i, (sp_v, bg_v, fld) in enumerate(zip(sh_pct, bg_pct, folds)):
        k_name = cat_spec[i][0]
        cnt = attr["counts"][k_name]
        badge_col = "#065F46" if fld >= 1.20 else ("#991B1B" if fld <= 0.85 else "#334155")
        ax_d.text(
            max(sp_v, bg_v) + 1.5, i,
            f"{sp_v:.1f}% vs {bg_v:.1f}% ({fld:.2f}×, n={cnt})",
            va="center", ha="left", fontsize=8.2, color=badge_col, fontweight="bold",
        )

    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([lbl for _, lbl, _ in cat_spec], fontsize=8.7)
    ax_d.invert_yaxis()
    ax_d.set_xlabel("% of Loci in Category (Mutually Exclusive Hierarchy, ±16 bp Window)", fontsize=9.3, fontweight="bold")
    ax_d.set_title(
        f"D. Physical Attribution of Genuine Sharp Barriers (nuc≤0.30, m6A≥0.18, flank≥0.55)",
        loc="left", pad=8, color="#0F172A",
    )
    ax_d.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.2)

    expl_pct = 100.0 * (1.0 - attr["fractions"]["Unexplained_by_121TF"])
    unex_pct = 100.0 * attr["fractions"]["Unexplained_by_121TF"]
    top_enr = d.get("top_tf_enrichment_at_sharp_barriers", [])[:4]
    enr_str = ", ".join(f"{r['tf']} {r['fold_enrichment']:.1f}×" for r in top_enr)
    note_d = (
        f"Summary (chr20:49-63 Mb):\n"
        f"• {expl_pct:.1f}% matched (CTCF/121-TF/\n"
        f"  unmeth CpG/polyAT)\n"
        f"• Top enriched:\n"
        f"  {enr_str}\n"
        f"• {unex_pct:.1f}% unmodeled factors\n"
        "  (SP1/KLF, YY1, AP-1,\n"
        "   Tier-4 ZFs, Pol II)"
    )
    ax_d.text(
        0.985, 0.56, note_d, transform=ax_d.transAxes, ha="right", va="center",
        fontsize=7.4, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#F1F5F9", edgecolor="#64748B", linewidth=0.9, alpha=0.96),
    )

    fig.suptitle(
        "Biophysical Explanatory Variables of Single-Molecule Chromatin Barriers on GM12878 chr20 (Dense 1-kb Fiber-seq)",
        fontsize=13.5, fontweight="bold", color="#0F172A", y=0.985,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved barrier features figure to {out_png}", flush=True)
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-json", type=Path, default=DEFAULT_JSON)
    ap.add_argument("--out-png", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    render_barrier_features_figure(args.results_json, args.out_png)


if __name__ == "__main__":
    main()
