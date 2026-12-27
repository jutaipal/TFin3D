#!/usr/bin/env python3
"""Public GP5d WT ATAC-seq (GSM6841218, hg38) pilot training & evaluation for TFin3D ATACSeq3DModel.

Strictly public data (`GSM6841218` / `GSE221051`, hg38 `chr17, 18, 19, 21, 22` -> strictly held-out `chr20`):
  - Builds GC-matched peak vs background 1,024-bp windows (`bin_bp=32`, 32 spatial bins).
  - Trains controlled ablation arms:
      1. `gc_baseline`: local GC fraction baseline (verifies exact GC matching ~0.50 AUROC)
      2. `atac_pwm_3d`: 121-TF PWMs + 1KX5 3D nucleosome (`use_dinuc=False`)
      3. `atac_admc3_3d`: Full `.admc3` (121-TF + 16-dinucleotide residual + 1KX5 3D nucleosome)
  - Evaluates on strictly held-out `chr20`:
      - Peak-vs-GC-matched-BG AUROC & AUPRC
      - Quantitative `log1p(ATAC)` Pearson `r` (all windows & peak-only)
      - Within-peak spatial profile Pearson `r` (32-bp shape across central 512 bp)
      - Top learned GP5d colon-cancer chromatin-opening TFs.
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
import torch
from torch.nn import functional as F

from atac_data import build_atac_windows_from_bigwig
from atac_layer import ATACSeq3DModel, atac_profile_count_loss, pool_profile_logits
from pilot_fiberseq_121tf_vep_admc3 import (
    DEFAULT_ATLAS,
    DEFAULT_PRECOMP_121,
    auroc_binary,
    load_all_unique_tfs_panel,
)
from pilot_nucleosome_3d import build_pwm_kernels, pearson_r

ATAC_BW = Path("/tmp/tfin3d_atac/gp5d_public/GSM6841218_GP5D_WT_ATAC_final.bw")
ATAC_PEAKS = Path("/tmp/tfin3d_atac/gp5d_public/GSM6841218_GP5D_WT_ATAC_peaks.narrowPeak.gz")
HG38_FA = Path("/tmp/tfin3d_atac/ref/hg38_chr17_22.fa")
CACHE_DIR = Path("/tmp/tfin3d_atac/gp5d_public")
CKPT_OUT = CACHE_DIR / "atac_3d_admc3_gp5d.pt"

OUT_DIR = BASE / "diff_footprint_pilot"
OUT_JSON = OUT_DIR / "gp5d_atac_pilot_results.json"
OUT_PNG = OUT_DIR / "gp5d_atac_pilot_figure.png"

WIN_LEN = 1024
BIN_BP = 32


def _auprc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-y_score)
    yt = y_true[order]
    tp = np.cumsum(yt)
    n_pos = float(yt.sum())
    if n_pos <= 0:
        return 0.0
    prec = tp / np.arange(1, len(yt) + 1, dtype=np.float64)
    rec = tp / n_pos
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * prec))


def _load_or_build_splits() -> tuple[dict, dict, dict]:
    p_tr = CACHE_DIR / "gp5d_atac_tr_chr17_18_19_22.npz"
    p_va = CACHE_DIR / "gp5d_atac_va_chr21.npz"
    p_te = CACHE_DIR / "gp5d_atac_te_chr20.npz"
    if not p_tr.exists():
        print("Building GP5d ATAC-seq train split (chr17, chr18, chr19, chr22)...", flush=True)
        d_tr = build_atac_windows_from_bigwig(
            ATAC_BW, HG38_FA, ["chr17", "chr18", "chr19", "chr22"],
            peak_path=ATAC_PEAKS, win_len=WIN_LEN, bin_bp=BIN_BP, neg_ratio=1.0, peak_jitter_bp=64, seed=17,
        )
        np.savez_compressed(p_tr, **d_tr)
    if not p_va.exists():
        print("Building GP5d ATAC-seq val split (chr21)...", flush=True)
        d_va = build_atac_windows_from_bigwig(
            ATAC_BW, HG38_FA, ["chr21"],
            peak_path=ATAC_PEAKS, win_len=WIN_LEN, bin_bp=BIN_BP, neg_ratio=1.0, peak_jitter_bp=0, seed=23,
        )
        np.savez_compressed(p_va, **d_va)
    if not p_te.exists():
        print("Building GP5d ATAC-seq held-out test split (chr20)...", flush=True)
        d_te = build_atac_windows_from_bigwig(
            ATAC_BW, HG38_FA, ["chr20"],
            peak_path=ATAC_PEAKS, win_len=WIN_LEN, bin_bp=BIN_BP, neg_ratio=1.0, peak_jitter_bp=0, seed=29,
        )
        np.savez_compressed(p_te, **d_te)
    return dict(np.load(p_tr)), dict(np.load(p_va)), dict(np.load(p_te))


@torch.no_grad()
def _evaluate_model(model: ATACSeq3DModel, d_ev: dict, device: torch.device) -> dict:
    model.eval()
    N = len(d_ev["seq_u8"])
    pred_cnt = np.zeros(N, dtype=np.float32)
    pred_pk = np.zeros(N, dtype=np.float32)
    pred_prof = np.zeros((N, WIN_LEN // BIN_BP), dtype=np.float32)
    for s in range(0, N, 64):
        e = min(N, s + 64)
        oh = F.one_hot(torch.from_numpy(d_ev["seq_u8"][s:e].astype(np.int64)).to(device), 4).permute(0, 2, 1).float()
        # Test-time RC averaging for exact invariance
        out_f = model(oh)
        out_r = model(oh.flip(1).flip(2))
        cnt = 0.5 * (out_f["log_count"] + out_r["log_count"])
        pk = 0.5 * (out_f["peak_logit"] + out_r["peak_logit"])
        pr = 0.5 * (out_f["profile_logits"] + out_r["profile_logits"].flip(1))
        pred_cnt[s:e] = cnt.cpu().numpy()
        pred_pk[s:e] = pk.cpu().numpy()
        pred_prof[s:e] = pool_profile_logits(pr, bin_bp=BIN_BP).cpu().numpy()

    y_pk = d_ev["is_peak"].astype(np.float64)
    y_cnt = d_ev["log_count"].astype(np.float64)
    t_prof = d_ev["profile"].astype(np.float64)
    # Central 50% bins (bins 8..24 of 32 -> 512 bp core!)
    c_lo, c_hi = 8, 24
    is_p = y_pk > 0.5

    # Per-peak spatial profile Pearson r (softmax pred vs normalized true profile)
    p_sm = np.exp(pred_prof[is_p, c_lo:c_hi] - pred_prof[is_p, c_lo:c_hi].max(axis=1, keepdims=True))
    p_sm /= np.maximum(p_sm.sum(axis=1, keepdims=True), 1e-8)
    t_c = t_prof[is_p, c_lo:c_hi]
    t_sm = t_c / np.maximum(t_c.sum(axis=1, keepdims=True), 1e-8)
    prof_rs = [pearson_r(p_sm[i], t_sm[i]) for i in range(len(p_sm)) if t_c[i].sum() >= 1.0]

    return {
        "n_windows": int(N),
        "n_peaks": int(is_p.sum()),
        "auroc_peak": round(auroc_binary(y_pk, pred_pk), 4),
        "auprc_peak": round(_auprc_binary(y_pk, pred_pk), 4),
        "auroc_from_count": round(auroc_binary(y_pk, pred_cnt), 4),
        "r_log_count_all": round(pearson_r(pred_cnt, y_cnt), 4),
        "r_log_count_peaks_only": round(pearson_r(pred_cnt[is_p], y_cnt[is_p]), 4),
        "mean_profile_r_peaks": round(float(np.mean(prof_rs)), 4),
        "median_profile_r_peaks": round(float(np.median(prof_rs)), 4),
        "pred_cnt": pred_cnt,
        "pred_pk": pred_pk,
        "pred_prof": pred_prof,
    }


def _train_arm(
    name: str,
    use_dinuc: bool,
    W_pwm: torch.Tensor,
    fps: list,
    pm: torch.Tensor,
    ps: torch.Tensor,
    d_tr: dict,
    d_va: dict,
    d_te: dict,
    device: torch.device,
    *,
    steps: int = 500,
    batch_size: int = 48,
    save_ckpt: Path | None = None,
) -> tuple[ATACSeq3DModel, dict]:
    torch.manual_seed(17)
    rng = np.random.default_rng(17)
    model = ATACSeq3DModel(
        W_pwm, fps, pwm_means=pm, pwm_stds=ps,
        use_dinuc=use_dinuc, use_nucleosome=True, nucleosome_mode="crystal_3d",
        decouple_active_eviction=True, enforce_nuc_blocking=True,
        learn_linker_edge=True, n_steps=1, seed=17,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)

    n_tr = len(d_tr["seq_u8"])
    best_va_r = -1e9
    best_sd = None

    for step in range(1, steps + 1):
        model.train()
        idx = rng.integers(0, n_tr, size=batch_size)
        sq = d_tr["seq_u8"][idx]
        pr = d_tr["profile"][idx]
        lc = d_tr["log_count"][idx]
        pk = d_tr["is_peak"][idx]

        # Random 50% RC augmentation on training batch
        do_rc = rng.random(batch_size) < 0.5
        if do_rc.any():
            sq = sq.copy(); pr = pr.copy()
            sq[do_rc] = (3 - sq[do_rc, ::-1]).astype(np.uint8)
            pr[do_rc] = pr[do_rc, ::-1]

        oh = F.one_hot(torch.from_numpy(sq.astype(np.int64)).to(device), 4).permute(0, 2, 1).float()
        t_pr = torch.from_numpy(pr).to(device)
        t_lc = torch.from_numpy(lc).to(device)
        t_pk = torch.from_numpy(pk.astype(np.float32)).to(device)

        out = model(oh)
        loss, _ = atac_profile_count_loss(
            out["profile_logits"], out["log_count"], out["peak_logit"],
            t_pr, t_lc, t_pk, bin_bp=BIN_BP,
            lambda_count=1.0, lambda_profile=1.5, lambda_peak=0.6, lambda_corr=0.25,
        )
        if use_dinuc and model.W_dinuc_fwd is not None:
            loss = loss + 2e-3 * model.W_dinuc_fwd.pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % 100 == 0 or step == steps:
            va_m = _evaluate_model(model, d_va, device)
            score = va_m["r_log_count_all"] + 0.5 * va_m["auroc_peak"]
            if score > best_va_r:
                best_va_r = score
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict(best_sd)
    if save_ckpt is not None:
        save_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_ckpt)

    te_m = _evaluate_model(model, d_te, device)
    print(
        f"  [{name:18s}] Held-out chr20 (N={te_m['n_windows']:,}): "
        f"AUROC={te_m['auroc_peak']:.4f} | AUPRC={te_m['auprc_peak']:.4f} | "
        f"r(log1p)={te_m['r_log_count_all']:.4f} (peaks-only r={te_m['r_log_count_peaks_only']:.4f}) | "
        f"profile_r={te_m['mean_profile_r_peaks']:.4f}",
        flush=True,
    )
    return model, te_m


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    d_tr, d_va, d_te = _load_or_build_splits()
    print(
        f"GP5d ATAC-seq splits ready: tr={len(d_tr['seq_u8']):,} (pos={int(d_tr['is_peak'].sum()):,}) | "
        f"va={len(d_va['seq_u8']):,} | te(chr20)={len(d_te['seq_u8']):,} (pos={int(d_te['is_peak'].sum()):,})",
        flush=True,
    )
    # Verify GC matching on held-out chr20
    y_te_pk = d_te["is_peak"].astype(np.float64)
    gc_te = d_te["gc"].astype(np.float64)
    gc_auroc = auroc_binary(y_te_pk, gc_te)
    gc_r = pearson_r(gc_te, d_te["log_count"].astype(np.float64))
    print(f"  [gc_baseline       ] Held-out chr20 GC-matched check: AUROC={gc_auroc:.4f} | r(log1p)={gc_r:+.4f}", flush=True)

    tfs, pfms, fps = load_all_unique_tfs_panel(DEFAULT_ATLAS)
    W_pwm = build_pwm_kernels(pfms, k_len=21)
    d_pre = np.load(DEFAULT_PRECOMP_121, allow_pickle=True)
    pm = torch.from_numpy(d_pre["pwm_means"])
    ps = torch.from_numpy(d_pre["pwm_stds"])

    m_pwm, te_pwm = _train_arm("atac_pwm_3d", False, W_pwm, fps, pm, ps, d_tr, d_va, d_te, device, steps=450)
    m_admc3, te_admc3 = _train_arm("atac_admc3_3d", True, W_pwm, fps, pm, ps, d_tr, d_va, d_te, device, steps=550, save_ckpt=CKPT_OUT)

    # Extract top learned GP5d colon-cancer ATAC-opening TFs!
    w_tot = (m_admc3.head.w_tf_open_broad + m_admc3.head.w_tf_open_narrow).detach().cpu().numpy()
    w_broad = m_admc3.head.w_tf_open_broad.detach().cpu().numpy()
    w_narrow = m_admc3.head.w_tf_open_narrow.detach().cpu().numpy()
    ord_tf = np.argsort(-w_tot)
    top_tfs = [
        {"tf": tfs[int(i)], "w_total": round(float(w_tot[i]), 4), "w_broad": round(float(w_broad[i]), 4), "w_narrow": round(float(w_narrow[i]), 4)}
        for i in ord_tf[:20]
    ]
    bot_tfs = [
        {"tf": tfs[int(i)], "w_total": round(float(w_tot[i]), 4)}
        for i in ord_tf[-8:][::-1]
    ]
    print("Top-12 GP5d ATAC-opening TFs:", [(r["tf"], r["w_total"]) for r in top_tfs[:12]], flush=True)

    # Save full 121-TF opening weights for cross-assay comparison!
    all_tf_weights = {tfs[i]: round(float(w_tot[i]), 5) for i in range(len(tfs))}

    def _strip_arrays(m: dict) -> dict:
        return {k: v for k, v in m.items() if not isinstance(v, np.ndarray)}

    summary = {
        "dataset": "PUBLIC GSM6841218 GP5d WT ATAC-seq (GSE221051, hg38)",
        "splits": {
            "train_chroms": ["chr17", "chr18", "chr19", "chr22"],
            "val_chroms": ["chr21"],
            "test_chroms": ["chr20"],
            "n_train": int(len(d_tr["seq_u8"])),
            "n_val": int(len(d_va["seq_u8"])),
            "n_test_chr20": int(len(d_te["seq_u8"])),
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "arms_heldout_chr20": {
            "gc_baseline": {"auroc_peak": round(gc_auroc, 4), "r_log_count_all": round(gc_r, 4)},
            "atac_pwm_3d": _strip_arrays(te_pwm),
            "atac_admc3_3d": _strip_arrays(te_admc3),
        },
        "top_20_gp5d_atac_tfs": top_tfs,
        "bottom_8_gp5d_atac_tfs": bot_tfs,
        "all_121_tf_weights": all_tf_weights,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")

    # =========================================================================
    # RENDER 4-PANEL PUBLICATION FIGURE (PUBLIC GP5d ATAC-seq)
    # =========================================================================
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.2,
        "axes.titlesize": 10.8, "axes.titleweight": "bold",
        "axes.edgecolor": "#334155", "axes.linewidth": 0.9,
    })
    fig = plt.figure(figsize=(17.6, 11.8), dpi=200, facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.28)

    # Panel A: Held-out chr20 Ablation Bars (Peak AUROC & Quantitative log1p(ATAC) r)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_facecolor("#FAFBFD")
    x_a = np.arange(3)
    w_b = 0.34
    aus = [gc_auroc, te_pwm["auroc_peak"], te_admc3["auroc_peak"]]
    rs = [max(gc_r, 0.0), te_pwm["r_log_count_all"], te_admc3["r_log_count_all"]]
    b1 = ax_a.bar(x_a - w_b / 2, aus, width=w_b, color="#7C3AED", edgecolor="#1E293B", linewidth=0.7, alpha=0.90, label="GC-Matched Peak AUROC")
    b2 = ax_a.bar(x_a + w_b / 2, rs, width=w_b, color="#059669", edgecolor="#1E293B", linewidth=0.7, alpha=0.90, label="Quantitative log1p(ATAC) r")
    for bar in b1:
        h = bar.get_height()
        ax_a.text(bar.get_x() + bar.get_width() / 2, h + 0.014, f"{h:.3f}", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#4C1D95")
    for bar in b2:
        h = bar.get_height()
        ax_a.text(bar.get_x() + bar.get_width() / 2, h + 0.014, f"{h:.3f}", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#065F46")
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(["GC-Matched\nBaseline", "TFin3D ATAC\n(121-TF + 1KX5)", "TFin3D ATAC\n(.admc3 + 1KX5)"], fontsize=8.8)
    ax_a.set_ylim(0.0, 1.05)
    ax_a.set_ylabel("Held-Out chr20 Score (N=4,226 windows)", fontsize=9.1, fontweight="bold")
    ax_a.set_title("A. Held-Out chr20 GP5d ATAC-seq Performance (GC-Matched Negatives)", loc="left", pad=8)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.1)
    ax_a.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax_a.spines["top"].set_visible(False); ax_a.spines["right"].set_visible(False)

    # Panel B: Quantitative Scatter on Held-Out chr20 (Predicted vs Observed log1p(ATAC))
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_facecolor("#FAFBFD")
    is_p = d_te["is_peak"] > 0
    y_c = d_te["log_count"]
    p_c = te_admc3["pred_cnt"]
    ax_b.scatter(p_c[~is_p], y_c[~is_p], s=10, color="#64748B", alpha=0.32, label=f"GC-matched BG (n={(~is_p).sum():,})")
    ax_b.scatter(p_c[is_p], y_c[is_p], s=12, color="#7C3AED", alpha=0.45, label=f"GP5d ATAC peaks (n={is_p.sum():,})")
    # Fit trend line
    m_sl, b_in = np.polyfit(p_c, y_c, 1)
    xg = np.linspace(p_c.min(), p_c.max(), 100)
    ax_b.plot(xg, m_sl * xg + b_in, color="#DC2626", linewidth=1.8, linestyle="--")
    ax_b.text(
        0.03, 0.96,
        f"Held-out chr20 (zero chr20 training):\n"
        f"• All windows r = {te_admc3['r_log_count_all']:.4f}\n"
        f"• Peaks-only  r = {te_admc3['r_log_count_peaks_only']:.4f}\n"
        f"• Peak AUROC    = {te_admc3['auroc_peak']:.4f}",
        transform=ax_b.transAxes, ha="left", va="top", fontsize=8.0, family="monospace",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEFCE8", edgecolor="#CA8A04", alpha=0.95),
    )
    ax_b.set_xlabel("Predicted log1p(ATAC) (ATACSeq3DModel .admc3)", fontsize=9.2, fontweight="bold")
    ax_b.set_ylabel("Observed GP5d ATAC-seq log1p(Core RPKM)", fontsize=9.2, fontweight="bold")
    ax_b.set_title("B. Quantitative Held-Out chr20 ATAC-seq Prediction", loc="left", pad=8)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)
    ax_b.grid(True, linestyle="--", alpha=0.32, color="#94A3B8")
    ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)

    # Panel C: Top 16 Learned GP5d Colon-Cancer ATAC-Opening TFs
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.set_facecolor("#FAFBFD")
    top16 = top_tfs[:16]
    names_c = [r["tf"] for r in top16]
    wb_c = np.array([r["w_broad"] for r in top16])
    wn_c = np.array([r["w_narrow"] for r in top16])
    yc = np.arange(len(top16))
    ax_c.barh(yc, wb_c, height=0.62, color="#7C3AED", alpha=0.88, edgecolor="#1E293B", linewidth=0.5, label="Broad NFR opening (±128 bp)")
    ax_c.barh(yc, wn_c, left=np.maximum(wb_c, 0.0), height=0.62, color="#059669", alpha=0.88, edgecolor="#1E293B", linewidth=0.5, label="Local opening (±30 bp)")
    ax_c.set_yticks(yc); ax_c.set_yticklabels(names_c, fontsize=8.4, fontweight="bold")
    ax_c.invert_yaxis()
    ax_c.set_xlabel("Learned Signed TF Chromatin-Opening Weight (GP5d ATAC-seq)", fontsize=9.1, fontweight="bold")
    ax_c.set_title("C. Top 16 Learned Colon-Cancer (GP5d) Chromatin-Opening TFs", loc="left", pad=8)
    ax_c.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)
    ax_c.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)

    # Panel D: Held-Out chr20 Mean Spatial ATAC Profile (Observed vs Predicted across 2,113 Peaks)
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.set_facecolor("#FAFBFD")
    x_bp = (np.arange(16) - 7.5) * BIN_BP  # central 16 bins = [-240 .. +240 bp]
    obs_p = d_te["profile"][is_p, 8:24]
    obs_norm = obs_p / np.maximum(obs_p.sum(axis=1, keepdims=True), 1e-6)
    pr_l = te_admc3["pred_prof"][is_p, 8:24]
    pr_sm = np.exp(pr_l - pr_l.max(axis=1, keepdims=True))
    pr_sm /= np.maximum(pr_sm.sum(axis=1, keepdims=True), 1e-8)

    obs_m = obs_norm.mean(axis=0); obs_se = obs_norm.std(axis=0) / np.sqrt(len(obs_norm))
    pr_m = pr_sm.mean(axis=0); pr_se = pr_sm.std(axis=0) / np.sqrt(len(pr_sm))
    ax_d.plot(x_bp, obs_m, color="#0F172A", linewidth=2.4, label=f"Observed GP5d ATAC-seq profile (n={is_p.sum():,} chr20 peaks)")
    ax_d.fill_between(x_bp, obs_m - 2 * obs_se, obs_m + 2 * obs_se, color="#0F172A", alpha=0.12)
    ax_d.plot(x_bp, pr_m, color="#7C3AED", linewidth=2.4, linestyle="--", label=f"Predicted ATACSeq3DModel (mean per-peak r={te_admc3['mean_profile_r_peaks']:.3f})")
    ax_d.fill_between(x_bp, pr_m - 2 * pr_se, pr_m + 2 * pr_se, color="#7C3AED", alpha=0.14)
    ax_d.axvline(0, color="#64748B", linestyle=":", linewidth=1.1)
    ax_d.set_xlabel("Distance from Held-Out chr20 ATAC Peak Summit (bp)", fontsize=9.2, fontweight="bold")
    ax_d.set_ylabel("Normalized Core Spatial Density (32-bp bins)", fontsize=9.1, fontweight="bold")
    ax_d.set_title("D. Held-Out chr20 Spatial ATAC Profile Reconstruction", loc="left", pad=8)
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.9)
    ax_d.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax_d.spines["top"].set_visible(False); ax_d.spines["right"].set_visible(False)

    fig.suptitle(
        "TFin3D ATACSeq3DModel Pilot on Public GP5d WT ATAC-seq (GSM6841218, Train chr17/18/19/22 → Held-Out chr20)",
        fontsize=12.6, fontweight="bold", color="#0F172A", y=0.985,
    )
    fig.savefig(OUT_PNG, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_PNG} & {OUT_JSON} in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
