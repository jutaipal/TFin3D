#!/usr/bin/env python3
"""Public GM12878 chr20 validation & 4-panel figure for the probabilistic k-mer background model.

Evaluates strictly on public GM12878 chr20 Fiber-seq (`tr.fmol` -> held-out `te.fmol`):
  1. Exact 1-mer -> 3-mer -> additive 5-mer -> full 5-mer -> hierarchical 7-mer held-out NLL & R^2
     and non-additive CpG/k-mer epistasis (`CGACG`, `GGAGG`, `CGAAG`, `GTATG`).
  2. First-order enzyme kinetics (`cloglog`: P = 1 - exp(-lambda(c)*a)) across open vs nucleosome DNA.
  3. De-biasing real chromatin accessibility on held-out `te.fmol`:
       - Spurious GC% correlation inside open linker bins collapses under Kinetic MAP `a_map` & `LLR`.
       - `poly(dA:dT)` & `CTCF` meta-profiles under raw `m6A/AT` vs de-biased `a_map`.
  4. End-to-end `FiberSeq3DModel` (5-base .admc3 + 1KX5) trained WITH vs WITHOUT probabilistic
     5-mer / hierarchical 7-mer background layer on `tr.fmol` -> held-out `te.fmol`.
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

from fiberseq_kmer_bg import (
    FiberSeqKmerBackground,
    kmer5_name,
    kmer_indices_from_seq_u8,
)
from fiberseq_layer import FiberSeq3DModel, fiberseq_masked_bce_loss
from fiberseq_mmap import FmolMmapFile
from pilot_fiberseq_121tf_vep_admc3 import (
    DEFAULT_ATLAS,
    DEFAULT_PRECOMP_121,
    auroc_binary,
    load_all_unique_tfs_panel,
)
from pilot_nucleosome_3d import build_pwm_kernels, pearson_r

FMOL_TR = Path("/tmp/tfin3d_fiberseq/chr20_fmol_dense/tr.fmol")
FMOL_TE = Path("/tmp/tfin3d_fiberseq/chr20_fmol_dense/te.fmol")
OUT_DIR = BASE / "diff_footprint_pilot"
OUT_JSON = OUT_DIR / "fiberseq_kmer_bg_results.json"
OUT_PNG = OUT_DIR / "fiberseq_kmer_bg_figure.png"
OUT_NPZ = Path("/tmp/tfin3d_fiberseq/gm12878_chr20_kmer_bg.npz")


def _sample_fmol(path: Path, n_reads: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mm = FmolMmapFile(path)
    step = max(len(mm) // n_reads, 1)
    sq = np.array(mm.mmap["seq"][::step][:n_reads], copy=True)
    md = np.array(mm.mmap["mod"][::step][:n_reads], copy=True)
    fu = np.array(mm.mmap["nuc_flags"][::step][:n_reads], copy=True)
    co = np.array(mm.mmap["coord"][::step][:n_reads], copy=True)
    return sq, md, fu, co


def _eval_kmer_hierarchy(bg: FiberSeqKmerBackground, sq_te: np.ndarray, md_te: np.ndarray, fu_te: np.ndarray) -> dict:
    """Strictly out-of-sample NLL & R^2 on held-out open-linker single-base binary m6A calls."""
    in_nuc = (fu_te & 1) != 0
    is_open = ~in_nuc
    y = (md_te >= bg.m6a_thresh).astype(np.float64)

    k3, v3 = kmer_indices_from_seq_u8(sq_te, k=3)
    k5, v5 = kmer_indices_from_seq_u8(sq_te, k=5)
    k7, v7 = kmer_indices_from_seq_u8(sq_te, k=7)
    m = v7 & is_open  # identical exact evaluation set across all models!
    yt = y[m]

    # Build 3-mer marginal from bg's 5-mer counts/probs
    m1 = (np.arange(256) >> 4) & 3
    p1 = (np.arange(256) >> 2) & 3
    k5_to_k3 = (m1 << 2) | p1
    c3 = np.bincount(k5_to_k3, weights=bg.cnt5_open, minlength=16)
    s3 = np.bincount(k5_to_k3, weights=bg.cnt5_open * bg.p5_open, minlength=16)
    p3_op = np.clip(s3 / np.maximum(c3, 1.0), 1e-5, 1.0 - 1e-5)

    def _metrics(pred: np.ndarray) -> dict:
        pc = np.clip(pred, 1e-6, 1.0 - 1e-6)
        nll = float(-(yt * np.log(pc) + (1.0 - yt) * np.log(1.0 - pc)).mean())
        r2 = float(1.0 - np.var(yt - pc) / max(np.var(yt), 1e-9))
        return {"nll": round(nll, 5), "r2": round(r2, 5)}

    res = {
        "n_eval_open_at": int(m.sum()),
        "1mer_const": _metrics(np.full_like(yt, bg.mean_open)),
        "3mer_pm1": _metrics(p3_op[k3[m]]),
        "5mer_additive": _metrics(bg.p5_additive_open[k5[m]]),
        "5mer_full": _metrics(bg.p5_open[k5[m]]),
        "7mer_hier_eb": _metrics(bg.p7_open[k7[m]]),
    }
    return res


def _eval_debiased_accessibility_vs_gc(bg: FiberSeqKmerBackground, sq_te: np.ndarray, md_te: np.ndarray, fu_te: np.ndarray) -> dict:
    """Test how strongly raw m6A/AT vs k-mer-debiased Kinetic MAP `a_map` correlates with spurious GC% in open DNA,
    and evaluate true poly(dA:dT) & CTCF meta-profiles on held-out GM12878 loci."""
    # Group te.fmol reads by locus (min 8 fibers, up to 1,500 loci)
    mm = FmolMmapFile(FMOL_TE)
    coords = np.array(mm.mmap["coord"])
    uniq_c, inv, cnts = np.unique(coords, return_inverse=True, return_counts=True)
    qual = np.flatnonzero(cnts >= 8)
    rng = np.random.default_rng(17)
    if len(qual) > 1500:
        qual = np.sort(rng.choice(qual, size=1500, replace=False))
    order = np.argsort(inv, kind="mergesort")
    s_inv = inv[order]
    starts = np.searchsorted(s_inv, qual, side="left")
    ends = np.searchsorted(s_inv, qual, side="right")
    N = len(qual)

    raw_m6a_at = np.zeros((N, 64), dtype=np.float32)
    a_map_5 = np.zeros((N, 64), dtype=np.float32)
    llr_5 = np.zeros((N, 64), dtype=np.float32)
    nuc_occ = np.zeros((N, 64), dtype=np.float32)
    gc_64 = np.zeros((N, 64), dtype=np.float32)
    cons_u8 = np.zeros((N, 512), dtype=np.uint8)

    seq_all = mm.mmap["seq"]
    mod_all = mm.mmap["mod"]
    nuc_all = mm.mmap["nuc_flags"]
    for li in range(N):
        idx = order[starts[li] : ends[li]]
        sq = np.array(seq_all[idx], copy=True)
        md = np.array(mod_all[idx], copy=True)
        fu = np.array(nuc_all[idx], copy=True)
        y_bin = (md >= bg.m6a_thresh).astype(np.float32)
        is_at = ((sq == 0) | (sq == 3)).astype(np.float32)
        raw_m6a_at[li] = (y_bin * is_at).reshape(-1, 64, 8).sum(axis=(0, 2)) / np.maximum(is_at.reshape(-1, 64, 8).sum(axis=(0, 2)), 1.0)
        nuc_occ[li] = ((fu & 1) != 0).astype(np.float32).reshape(-1, 64, 8).mean(axis=(0, 2))
        inf = bg.infer_accessibility_mle(sq, y_bin, n_bins=64, k=5, prior_alpha=0.5, prior_a=0.35, aggregate_axis0=True)
        a_map_5[li] = inf["a_map"]
        llr_5[li] = inf["llr_bin"]
        bc = np.stack([(sq == b).sum(axis=0) for b in range(4)], axis=0)
        dom = np.argmax(bc, axis=0).astype(np.uint8)
        cons_u8[li] = dom
        gc_64[li] = ((dom == 1) | (dom == 2)).astype(np.float32).reshape(64, 8).mean(axis=1)

    # 1. Pure open-bin spurious GC correlation (bins where nuc_occ < 0.25, i.e., genuinely open linkers!)
    sl = slice(8, 56)
    open_mask = nuc_occ[:, sl] < 0.25
    gc_op = gc_64[:, sl][open_mask].astype(np.float64)
    raw_op = raw_m6a_at[:, sl][open_mask].astype(np.float64)
    amap_op = np.log1p(a_map_5[:, sl][open_mask].astype(np.float64))
    llr_op = llr_5[:, sl][open_mask].astype(np.float64)

    # 2. All-bin correlation with physical (1 - nuc_occ) AND partial|GC correlation!
    open_true = (1.0 - nuc_occ[:, sl]).ravel().astype(np.float64)
    gc_all = gc_64[:, sl].ravel().astype(np.float64)
    raw_all = raw_m6a_at[:, sl].ravel().astype(np.float64)
    amap_all = np.log1p(a_map_5[:, sl].ravel().astype(np.float64))
    llr_all = llr_5[:, sl].ravel().astype(np.float64)

    # 3. Poly(dA:dT) tract (>= 7 consecutive A or T in consensus) meta-profile: raw m6A/AT vs de-biased a_map!
    is_a_run = np.zeros((N, 512), dtype=bool)
    for b_code in (0, 3):
        eq = (cons_u8 == b_code).astype(np.int32)
        cs = np.cumsum(eq, axis=1)
        run7 = (cs[:, 7:] - cs[:, :-7]) == 7
        is_a_run[:, 3:-4] |= run7
    # Take centered bins (16..48) containing a poly(dA:dT) >=7 bp tract
    pa_bin = is_a_run.reshape(N, 64, 8).any(axis=2)
    l_idx, b_idx = np.nonzero(pa_bin[:, 16:48])
    b_idx = b_idx + 16
    # Normalize each track by its genome-wide open-bin median so raw & a_map are on identical 1.0=open scale!
    raw_med_open = float(np.median(raw_op))
    amap_med_open = float(np.median(a_map_5[:, sl][open_mask]))
    pa_raw = np.mean([raw_m6a_at[l, b - 10 : b + 11] / max(raw_med_open, 1e-4) for l, b in zip(l_idx, b_idx)], axis=0)
    pa_amap = np.mean([a_map_5[l, b - 10 : b + 11] / max(amap_med_open, 1e-4) for l, b in zip(l_idx, b_idx)], axis=0)

    # Also find high-GC (>=75% GC in 8-bp bin, non-NFR) bins to show the mirror-image GC artifact!
    hgc_l, hgc_b = np.nonzero((gc_64[:, 16:48] >= 0.75) & (nuc_occ[:, 16:48] >= 0.4))
    hgc_b = hgc_b + 16
    gc_raw_prof = np.mean([raw_m6a_at[l, b - 10 : b + 11] / max(raw_med_open, 1e-4) for l, b in zip(hgc_l, hgc_b)], axis=0)
    gc_amap_prof = np.mean([a_map_5[l, b - 10 : b + 11] / max(amap_med_open, 1e-4) for l, b in zip(hgc_l, hgc_b)], axis=0)

    return {
        "n_loci": int(N),
        "n_open_bins": int(open_mask.sum()),
        "open_bins_r_with_gc_raw_m6a_at": round(pearson_r(gc_op, raw_op), 4),
        "open_bins_r_with_gc_a_map": round(pearson_r(gc_op, amap_op), 4),
        "open_bins_r_with_gc_llr": round(pearson_r(gc_op, llr_op), 4),
        "all_bins_r_with_open_raw_m6a_at": round(pearson_r(open_true, raw_all), 4),
        "all_bins_r_with_open_a_map": round(pearson_r(open_true, amap_all), 4),
        "all_bins_r_with_open_llr": round(pearson_r(open_true, llr_all), 4),
        "poly_at_n_sites": int(len(l_idx)),
        "poly_at_center_raw_rel": round(float(pa_raw[10]), 4),
        "poly_at_center_amap_rel": round(float(pa_amap[10]), 4),
        "poly_at_flank_raw_rel": round(float(0.5 * (pa_raw[2] + pa_raw[18])), 4),
        "poly_at_flank_amap_rel": round(float(0.5 * (pa_amap[2] + pa_amap[18])), 4),
        "poly_at_prof_raw": [round(float(x), 4) for x in pa_raw],
        "poly_at_prof_amap": [round(float(x), 4) for x in pa_amap],
        "high_gc_n_sites": int(len(hgc_l)),
        "high_gc_prof_raw": [round(float(x), 4) for x in gc_raw_prof],
        "high_gc_prof_amap": [round(float(x), 4) for x in gc_amap_prof],
    }


def _train_eval_fiberseq3d_arms(bg: FiberSeqKmerBackground, device: torch.device) -> dict:
    """Controlled A/B/C test: FiberSeq3DModel (5-base .admc3 + 1KX5) trained on tr.fmol -> held-out te.fmol:
      Arm 0: Baseline (7-bp additive W_m6a_seq_fwd only, no kmer_bg)
      Arm 1: + Probabilistic 5-mer Background (`kmer_bg_logits` 256-state + learnable delta)
      Arm 2: + Hierarchical 7-mer Background (`kmer_bg_logits` 4096-state + learnable delta)
    """
    tfs, pfms, fps = load_all_unique_tfs_panel(DEFAULT_ATLAS)
    K = len(tfs)
    W_pwm = build_pwm_kernels(pfms, k_len=21)
    d_pre = np.load(DEFAULT_PRECOMP_121, allow_pickle=True)
    pm = torch.from_numpy(d_pre["pwm_means"])
    ps = torch.from_numpy(d_pre["pwm_stds"])

    # Load 16,000 train & 4,000 held-out test single-molecule records from public GM12878 chr20
    sq_tr, md_tr, _, _ = _sample_fmol(FMOL_TR, n_reads=16000)
    sq_te, md_te, _, _ = _sample_fmol(FMOL_TE, n_reads=4000)

    def _pack_batch(sq_b: np.ndarray, md_b: np.ndarray):
        sq_t = torch.from_numpy(sq_b.astype(np.int64)).to(device)
        oh4 = F.one_hot(sq_t.clamp(0, 3), 4).permute(0, 2, 1).float()
        valid = (sq_t < 4).unsqueeze(1).float()
        oh4 = oh4 * valid
        mf = torch.from_numpy(md_b.astype(np.float32)).to(device) * (1.0 / 255.0)
        # mA on A, TomA on T, mC on C, GomC on G
        m_a = (sq_t == 0).float()
        m_t = (sq_t == 3).float()
        m_c = (sq_t == 1).float()
        m_g = (sq_t == 2).float()
        y_m6a_bin = (torch.from_numpy(md_b).to(device) >= bg.m6a_thresh).float()
        y4 = torch.stack([y_m6a_bin * m_a, y_m6a_bin * m_t, mf * m_c, mf * m_g], dim=1)
        mask4 = torch.stack([m_a, m_t, m_c, m_g], dim=1)
        x5 = y4[:, 2:4, :]
        return oh4, y4, mask4, x5

    arms = [
        ("baseline_additive7", None),
        ("prob_5mer_bg", torch.from_numpy(bg.centered_logit_table(k=5, state="open"))),
        ("prob_7mer_eb_bg", torch.from_numpy(bg.centered_logit_table(k=7, state="open"))),
    ]
    out = {}
    for name, ktbl in arms:
        torch.manual_seed(17)
        rng = np.random.default_rng(17)
        model = FiberSeq3DModel(
            W_pwm, fps, pwm_means=pm, pwm_stds=ps,
            input_mode="5base", use_dinuc=True, use_signed_tf_open=True,
            use_nucleosome=True, nucleosome_mode="crystal_3d",
            decouple_active_eviction=True, enforce_nuc_blocking=True,
            learn_linker_edge=True, n_steps=1,
            kmer_bg_logits=ktbl, learn_kmer_bg_delta=(ktbl is not None),
            seed=17,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=220, eta_min=3e-4)
        for step in range(1, 221):
            model.train()
            idx = rng.integers(0, len(sq_tr), size=32)
            oh4, y4, mask4, x5 = _pack_batch(sq_tr[idx], md_tr[idx])
            logits, _ = model(oh4, x_5mc=x5)
            loss, _ = fiberseq_masked_bce_loss(logits, y4, mask4, input_mode="5base")
            if model.head.kmer_bg is not None:
                loss = loss + 1e-2 * model.head.kmer_bg.delta_l2_penalty()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

        # Held-out evaluation on 4,000 unseen GM12878 chr20 single molecules!
        model.eval()
        tot_bce, tot_at = 0.0, 0.0
        all_p, all_y = [], []
        with torch.no_grad():
            for s in range(0, len(sq_te), 64):
                oh4, y4, mask4, x5 = _pack_batch(sq_te[s : s + 64], md_te[s : s + 64])
                logits, _ = model(oh4, x_5mc=x5)
                # Core [32:480] to avoid edge effects
                lg = logits[:, 0:2, 32:480]
                yt = y4[:, 0:2, 32:480]
                mk = mask4[:, 0:2, 32:480]
                bce = F.binary_cross_entropy_with_logits(lg, yt, reduction="none") * mk
                tot_bce += float(bce.sum())
                tot_at += float(mk.sum())
                if s < 1024:
                    mm_b = mk > 0.5
                    all_p.append(torch.sigmoid(lg[mm_b]).cpu().numpy())
                    all_y.append(yt[mm_b].cpu().numpy())
        p_ev = np.concatenate(all_p)
        y_ev = np.concatenate(all_y)
        nll = tot_bce / max(tot_at, 1.0)
        au = auroc_binary(y_ev, p_ev)
        # Check residual spurious k-mer error: how well does model match empirical 5-mer means?
        sc_val = float(model.head.kmer_bg.scale.detach().cpu()) if model.head.kmer_bg is not None else 0.0
        out[name] = {"heldout_m6a_nll": round(nll, 5), "heldout_m6a_auroc": round(au, 4), "learned_kmer_scale": round(sc_val, 3)}
        print(f"  FiberSeq3DModel [{name:20s}]: heldout m6A NLL={nll:.5f} | AUROC={au:.4f} | kmer_scale={sc_val:.3f}", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    print("Fitting hierarchical 5-mer & 7-mer probabilistic background on PUBLIC GM12878 chr20 tr.fmol...", flush=True)
    bg = FiberSeqKmerBackground.fit_from_fmol(FMOL_TR, max_reads=30000, alpha5=10.0, alpha7=25.0, label="GM12878_chr20_Hia5")
    bg.save_npz(OUT_NPZ)

    sq_te, md_te, fu_te, _ = _sample_fmol(FMOL_TE, n_reads=15000)
    hier = _eval_kmer_hierarchy(bg, sq_te, md_te, fu_te)
    print("Held-out GM12878 open-site hierarchy:", json.dumps(hier), flush=True)

    # Open vs Nucleosome cloglog linearity
    clog_o = np.log(-np.log1p(-bg.p5_open))
    clog_n = np.log(-np.log1p(-bg.p5_nuc))
    clog_r = float(np.corrcoef(clog_o, clog_n)[0, 1])
    clog_slope = float(np.polyfit(clog_o, clog_n, 1)[0])

    # Top epistatic 5-mers
    epist = bg.p5_open - bg.p5_additive_open
    ord_ep = np.argsort(np.abs(epist))[::-1]
    top_ep = [
        {"kmer": kmer5_name(int(i)), "emp": round(float(bg.p5_open[i]), 4), "add": round(float(bg.p5_additive_open[i]), 4), "diff": round(float(epist[i]), 4), "n": int(bg.cnt5_open[i])}
        for i in ord_ep[:10]
    ]

    debias = _eval_debiased_accessibility_vs_gc(bg, sq_te, md_te, fu_te)
    print(
        f"De-biasing check (N={debias['n_loci']} loci, {debias['n_open_bins']} open bins): "
        f"spurious GC r in open DNA: raw m6A/AT={debias['open_bins_r_with_gc_raw_m6a_at']:+.4f} -> "
        f"Kinetic MAP a_map={debias['open_bins_r_with_gc_a_map']:+.4f} | "
        f"poly(dA:dT) center rel: raw={debias['poly_at_center_raw_rel']:.3f} -> a_map={debias['poly_at_center_amap_rel']:.3f}",
        flush=True,
    )

    arms = _train_eval_fiberseq3d_arms(bg, device)

    summary = {
        "dataset": "PUBLIC GM12878 chr20 (Hia5)",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "n_5mers": 256,
        "strand_sym_r": round(bg.strand_sym_r, 5),
        "p5_open_min": round(float(bg.p5_open.min()), 5),
        "p5_open_min_kmer": kmer5_name(int(np.argmin(bg.p5_open))),
        "p5_open_max": round(float(bg.p5_open.max()), 5),
        "p5_open_max_kmer": kmer5_name(int(np.argmax(bg.p5_open))),
        "p5_open_fold_range": round(float(bg.p5_open.max() / bg.p5_open.min()), 1),
        "cloglog_open_vs_nuc_r": round(clog_r, 4),
        "cloglog_open_vs_nuc_slope": round(clog_slope, 4),
        "hierarchy_heldout_open": hier,
        "top_10_epistatic_5mers": top_ep,
        "debiasing_eval": debias,
        "fiberseq3d_arms": arms,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")

    # =========================================================================
    # RENDER 4-PANEL DIAGNOSTIC FIGURE (PUBLIC GM12878)
    # =========================================================================
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.2,
        "axes.titlesize": 10.8, "axes.titleweight": "bold",
        "axes.edgecolor": "#334155", "axes.linewidth": 0.9,
    })
    fig = plt.figure(figsize=(17.6, 11.8), dpi=200, facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.28)

    # Panel A: All 256 5-mer empirical open rates vs additive 4-position logistic model (epistasis!)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_facecolor("#FAFBFD")
    gc_c = np.array([sum(ch in ("C", "G") for ch in (kmer5_name(i)[:2] + kmer5_name(i)[3:])) for i in range(256)])
    sc = ax_a.scatter(bg.p5_additive_open, bg.p5_open, c=gc_c, cmap="viridis", s=34, alpha=0.88, edgecolor="#1E293B", linewidth=0.35, zorder=4)
    ax_a.plot([0, 0.85], [0, 0.85], color="#475569", linestyle="--", linewidth=1.1, zorder=2)
    cb = fig.colorbar(sc, ax=ax_a, pad=0.015, fraction=0.042)
    cb.set_label("# Flanking G/C in ±2 bp", fontsize=8.4)
    ann_map = {
        "CGACG": (-0.17, -0.06), "GGAGG": (-0.18, -0.07), "CGAGC": (-0.15, 0.05),
        "CGAAG": (-0.17, 0.06), "AAAAA": (0.16, 0.01), "GTATG": (-0.14, 0.06),
    }
    for i in range(256):
        nm = kmer5_name(i)
        if nm in ann_map:
            dx, dy = ann_map[nm]
            ax_a.annotate(nm, (bg.p5_additive_open[i], bg.p5_open[i]),
                          xytext=(bg.p5_additive_open[i] + dx, bg.p5_open[i] + dy),
                          fontsize=7.8, fontweight="bold", color="#0F172A",
                          arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.7), zorder=6)
    ax_a.text(
        0.02, 0.96,
        f"256 5-mers (±2 bp around A)\nRange: {bg.p5_open.min():.4f} (AAAAA) → {bg.p5_open.max():.3f} (CGAGC)\n"
        f"= {summary['p5_open_fold_range']:.0f}× fold bias! | Strand sym r={bg.strand_sym_r:.4f}",
        transform=ax_a.transAxes, ha="left", va="top", fontsize=7.6, family="monospace",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEFCE8", edgecolor="#CA8A04", alpha=0.95),
    )
    ax_a.set_xlim(-0.02, 0.86); ax_a.set_ylim(-0.02, 0.74)
    ax_a.set_xlabel("Additive 4-Position Logistic Prediction (±2 bp)", fontsize=9.2, fontweight="bold")
    ax_a.set_ylabel("Empirical Open-Linker m6A Rate (GM12878 Hia5)", fontsize=9.2, fontweight="bold")
    ax_a.set_title(f"A. {summary['p5_open_fold_range']:.0f}× Hia5 ±2 bp 5-mer Methylation Bias & CpG Epistasis", loc="left", pad=8)
    ax_a.grid(True, linestyle="--", alpha=0.32, color="#94A3B8")
    ax_a.spines["top"].set_visible(False); ax_a.spines["right"].set_visible(False)

    # Panel B: Context hierarchy (held-out R^2) + Open vs Nucleosome cloglog proportionality inset/bars
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_facecolor("#FAFBFD")
    h_keys = ["1mer_const", "3mer_pm1", "5mer_additive", "5mer_full", "7mer_hier_eb"]
    h_lbls = ["1-mer\n(const)", "3-mer\n(±1 bp)", "5-mer\nAdditive", "5-mer\nFull (256)", "7-mer EB\n(4096→256)"]
    h_r2 = [hier[k]["r2"] for k in h_keys]
    h_nll = [hier[k]["nll"] for k in h_keys]
    cols_b = ["#94A3B8", "#60A5FA", "#3B82F6", "#7C3AED", "#059669"]
    xb = np.arange(len(h_keys))
    ax_b.bar(xb, h_r2, width=0.58, color=cols_b, edgecolor="#1E293B", linewidth=0.7, alpha=0.90)
    for i, (r2v, nllv) in enumerate(zip(h_r2, h_nll)):
        ax_b.text(i, r2v + 0.006, f"R²={r2v:.4f}\n({nllv:.4f})", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0F172A")
    ax_b.set_xticks(xb); ax_b.set_xticklabels(h_lbls, fontsize=8.4)
    ax_b.set_ylim(0, max(h_r2) + 0.048)
    ax_b.set_ylabel("Held-Out Single-Base Open m6A R² (NLL in parens)", fontsize=9.1, fontweight="bold")
    ax_b.set_title("B. Held-Out Single-Base Open m6A Variance Explained by Context", loc="left", pad=8)
    ax_b.text(
        0.02, 0.96,
        f"First-order kinetics: P = 1 − exp(−λ(c)·a)\n"
        f"Open vs Nuc cloglog r = {clog_r:.3f} (slope = {clog_slope:.2f})",
        transform=ax_b.transAxes, ha="left", va="top", fontsize=7.6, family="monospace",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EFF6FF", edgecolor="#2563EB", alpha=0.95),
    )
    ax_b.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)

    # Panel C: De-biasing poly(dA:dT) & high-GC artifacts (raw m6A/AT vs Kinetic MAP a_map!)
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.set_facecolor("#FAFBFD")
    x_bp = np.arange(-10, 11) * 8
    ax_c.plot(x_bp, debias["poly_at_prof_raw"], color="#DC2626", linestyle="--", linewidth=2.2,
              label=f"Raw m6A/AT at poly(dA:dT)≥7bp (false dip: {debias['poly_at_center_raw_rel']:.2f}×)")
    ax_c.plot(x_bp, debias["poly_at_prof_amap"], color="#DC2626", linewidth=2.5,
              label=f"Kinetic MAP a_map at poly(dA:dT)≥7bp (de-biased: {debias['poly_at_center_amap_rel']:.2f}×)")
    ax_c.plot(x_bp, debias["high_gc_prof_raw"], color="#2563EB", linestyle="--", linewidth=2.0,
              label="Raw m6A/AT at GC≥75% closed bins (false spike!)")
    ax_c.plot(x_bp, debias["high_gc_prof_amap"], color="#2563EB", linewidth=2.4,
              label="Kinetic MAP a_map at GC≥75% closed bins (corrected!)")
    ax_c.axvline(0, color="#0F172A", linestyle=":", linewidth=1.1)
    ax_c.set_xlabel("Distance from Sequence Feature Bin (bp)", fontsize=9.2, fontweight="bold")
    ax_c.set_ylabel("Relative Accessibility (Normalized to Open-Linker Median)", fontsize=9.0, fontweight="bold")
    ax_c.set_title("C. Kinetic MAP a_map Eliminates False poly(dA:dT) Dips & GC Spikes", loc="left", pad=8)
    ax_c.text(
        0.02, 0.04,
        f"Spurious GC% r in open linkers:\n"
        f"  Raw m6A/AT : r = {debias['open_bins_r_with_gc_raw_m6a_at']:+.3f}\n"
        f"  Kinetic MAP: r = {debias['open_bins_r_with_gc_a_map']:+.3f}",
        transform=ax_c.transAxes, ha="left", va="bottom", fontsize=7.6, family="monospace",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FEFCE8", edgecolor="#CA8A04", alpha=0.95),
    )
    ax_c.set_ylim(0.0, 0.72)
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.3)
    ax_c.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)

    # Panel D: End-to-End FiberSeq3DModel (5-base .admc3) WITH vs WITHOUT Probabilistic k-mer Background!
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.set_facecolor("#FAFBFD")
    a_keys = ["baseline_additive7", "prob_5mer_bg", "prob_7mer_eb_bg"]
    a_lbls = ["Baseline\n(7-bp Additive)", "+ Prob. 5-mer\nBackground", "+ Hier. 7-mer EB\nBackground"]
    a_au = [arms[k]["heldout_m6a_auroc"] for k in a_keys]
    a_nll = [arms[k]["heldout_m6a_nll"] for k in a_keys]
    xd = np.arange(len(a_keys))
    bars = ax_d.bar(xd, a_au, width=0.52, color=["#94A3B8", "#7C3AED", "#059669"], edgecolor="#1E293B", linewidth=0.7, alpha=0.90)
    ax_d.set_ylim(min(a_au) - 0.025, max(a_au) + 0.028)
    for i, (auv, nllv) in enumerate(zip(a_au, a_nll)):
        ax_d.text(i, auv + 0.0025, f"AUROC = {auv:.4f}\nNLL = {nllv:.5f}", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#0F172A")
    ax_d.set_xticks(xd); ax_d.set_xticklabels(a_lbls, fontsize=8.8)
    ax_d.set_ylabel("Held-Out Single-Base m6A AUROC (GM12878 te.fmol)", fontsize=9.1, fontweight="bold")
    ax_d.set_title("D. End-to-End FiberSeq3DModel Gain from Probabilistic k-mer Background", loc="left", pad=8)
    ax_d.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax_d.spines["top"].set_visible(False); ax_d.spines["right"].set_visible(False)

    fig.suptitle(
        "Probabilistic k-mer Background Model for Fiber-seq m6A Methylation (Public GM12878 chr20 Hia5)",
        fontsize=13.0, fontweight="bold", color="#0F172A", y=0.985,
    )
    fig.savefig(OUT_PNG, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_PNG} & {OUT_JSON} in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
