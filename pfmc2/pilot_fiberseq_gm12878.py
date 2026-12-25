#!/usr/bin/env python3
"""Real human GM12878 chr20 Fiber-seq pilot for TFin3D (4-base DNA & 5-base DNA + mC/GomC).

Trains and evaluates 6 strictly matched arms on real HPRC v2 / Stergachis Lab GM12878 chr20
PacBio HiFi Fiber-seq (1,000-bp windows, non-overlapping genomic-coordinate splits:
  Train: chr20:1-41 Mb | Val: chr20:42-48 Mb | Test: chr20:49-63 Mb):

  4-base DNA ([A, C, G, T] -> predicts [mA, TomA, mC, GomC]):
    - 4base_no_nuc
    - 4base_1d_two_zone
    - 4base_3d_1kx5_c10

  5-base DNA ([A, C, G, T, mC, GomC] -> predicts [mA, TomA], zero leakage):
    - 5base_no_nuc
    - 5base_1d_two_zone
    - 5base_3d_1kx5_c10

Also validates internal nucleosome coverage against independent fibertools ns/nl calls and exports
validated numbers-only .pfmc3 (29-row) and .admc3 (45-row) motif files populated from chr20 Fiber-seq.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from admc3 import (
    compute_empirical_dinuc_matrix,
    pfmc2_to_admc3_record,
    pfmc2_to_pfmc3_record,
    validate_c3_file,
    write_admc3,
    write_pfmc3,
)
from fiberseq_layer import FiberSeq3DModel, fiberseq_masked_bce_loss, split_x8_tensor
from pilot_nucleosome_3d import build_pwm_kernels, load_tier1_panel, pearson_r
from torch_diff_footprint import DEFAULT_NUCLEOSOME_FOOTPRINT_PATH, Nucleosome3DCompetitionField

BASE = Path(__file__).resolve().parent
DEFAULT_ATLAS = BASE / "atlas_v03" / "atlas_v03_compact.json"
DEFAULT_DATA = Path("/tmp/tfin3d_fiberseq/gm12878_chr20_1kb.npz")
DEFAULT_PRECOMP = Path("/tmp/tfin3d_fiberseq/gm12878_precomp_48tf.npz")
DEFAULT_ARM_DIR = Path("/tmp/tfin3d_fiberseq/pilot_arms")
DEFAULT_OUT_JSON = BASE / "diff_footprint_pilot" / "fiberseq_gm12878_pilot_results.json"
DEFAULT_EXPORT_DIR = BASE / "atlas_v03" / "fiberseq_c3_examples"

ALL_ARMS = (
    "4base_no_nuc",
    "4base_1d_two_zone",
    "4base_3d_1kx5_c10",
    "5base_no_nuc",
    "5base_1d_two_zone",
    "5base_3d_1kx5_c10",
)


def parse_arm(arm: str) -> tuple[str, bool, str]:
    input_mode = "5base" if arm.startswith("5base_") else "4base"
    if arm.endswith("no_nuc"):
        return input_mode, False, "crystal_3d"
    if arm.endswith("1d_two_zone"):
        return input_mode, True, "1d_two_zone"
    return input_mode, True, "crystal_3d"


def precompute_maps(
    data_path: Path,
    atlas_path: Path,
    out_path: Path,
    *,
    n_train: int = 1200,
    max_k: int = 48,
    seed: int = 17,
) -> None:
    t0 = time.monotonic()
    torch.set_num_threads(1)
    d = np.load(data_path, allow_pickle=True)

    # Subsample n_train windows deterministically from train split (all val & test kept in full).
    rng = np.random.default_rng(seed)
    n_tr_full = len(d["tr_x8"])
    if n_tr_full > n_train:
        tr_idx = np.sort(rng.choice(n_tr_full, size=n_train, replace=False))
    else:
        tr_idx = np.arange(n_tr_full)

    tr_x8 = d["tr_x8"][tr_idx].astype(np.float32)
    tr_mask = d["tr_mask"][tr_idx].astype(np.float32)
    tr_nuc = d["tr_nuc"][tr_idx].astype(np.float32)
    va_x8 = d["va_x8"].astype(np.float32)
    va_mask = d["va_mask"].astype(np.float32)
    va_nuc = d["va_nuc"].astype(np.float32)
    te_x8 = d["te_x8"].astype(np.float32)
    te_mask = d["te_mask"].astype(np.float32)
    te_nuc = d["te_nuc"].astype(np.float32)

    tfs, pfms, _ = load_tier1_panel(atlas_path, max_k=max_k)
    W_pwm = build_pwm_kernels(pfms, k_len=21)  # [2K, 4, 21]
    K = len(tfs)
    nuc_helper = Nucleosome3DCompetitionField(
        K, mode="crystal_3d", footprint_path=DEFAULT_NUCLEOSOME_FOOTPRINT_PATH, use_5mc_input=True
    )

    def encode(x8_np: np.ndarray):
        a_list, f_lists, f5_list = [], [[], [], [], []], []
        with torch.no_grad():
            for s0 in range(0, len(x8_np), 64):
                xb = torch.from_numpy(x8_np[s0 : s0 + 64])
                x_seq, _, x_5mc = split_x8_tensor(xb)
                a_list.append(F.conv1d(x_seq, W_pwm, padding=10).numpy())
                feats = nuc_helper.precompute_sequence_features(x_seq)
                for j in range(4):
                    f_lists[j].append(feats[j].squeeze(1).numpy())
                f5_list.append(nuc_helper.precompute_5mc_feature(x_5mc).squeeze(1).numpy())
        a_arr = np.concatenate(a_list, axis=0).astype(np.float32)
        f_arr = np.stack([np.concatenate(fl, axis=0) for fl in f_lists], axis=1).astype(np.float32)  # [N, 4, L]
        f5_arr = np.concatenate(f5_list, axis=0)[:, None, :].astype(np.float32)  # [N, 1, L]
        return a_arr, f_arr, f5_arr

    a_tr, f_tr, f5_tr = encode(tr_x8)
    a_va, f_va, f5_va = encode(va_x8)
    a_te, f_te, f5_te = encode(te_x8)

    # RC-symmetric per-TF z-score standardization on training split
    means = np.zeros(K, dtype=np.float32)
    stds = np.ones(K, dtype=np.float32)
    for k in range(K):
        vals = np.concatenate([a_tr[:, k, :], a_tr[:, K + k, :]], axis=0)
        means[k] = float(vals.mean())
        stds[k] = max(float(vals.std()), 1e-4)
    for arr in (a_tr, a_va, a_te):
        for k in range(K):
            arr[:, k, :] = (arr[:, k, :] - means[k]) / stds[k] - 2.5
            arr[:, K + k, :] = (arr[:, K + k, :] - means[k]) / stds[k] - 2.5

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        tfs=np.array(tfs),
        pwm_means=means,
        pwm_stds=stds,
        tr_x8=tr_x8, tr_mask=tr_mask, tr_nuc=tr_nuc, tr_a=a_tr, tr_f=f_tr, tr_f5=f5_tr,
        va_x8=va_x8, va_mask=va_mask, va_nuc=va_nuc, va_a=a_va, va_f=f_va, va_f5=f5_va,
        te_x8=te_x8, te_mask=te_mask, te_nuc=te_nuc, te_a=a_te, te_f=f_te, te_f5=f5_te,
        qc_stats_json=d["stats_json"],
    )
    print(
        f"Precomputed {out_path} in {time.monotonic() - t0:.1f}s | "
        f"K={K}, train={len(tr_x8)}, val={len(va_x8)}, test={len(te_x8)}",
        flush=True,
    )


def _split_feats(f_b: torch.Tensor):
    return (f_b[:, 0:1, :], f_b[:, 1:2, :], f_b[:, 2:3, :], f_b[:, 3:4, :])


def _smooth_50bp(arr: np.ndarray) -> np.ndarray:
    """50-bp boxcar moving average along axis=-1 for regulatory-patch / nucleosome-scale correlation."""
    k = 50
    cs = np.cumsum(np.pad(arr, ((0, 0), (1, 0)), mode="constant"), axis=1)
    return (cs[:, k:] - cs[:, :-k]) / float(k)


def _eval_predictions(
    logits: np.ndarray,
    x8: np.ndarray,
    mask: np.ndarray,
    nuc_true: np.ndarray,
    cov_pred: np.ndarray | None,
    input_mode: str,
) -> dict:
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
    targets = x8[:, 4:8, :]

    # Exact base-masked m6A (mA + TomA) metrics
    m_m6a = mask[:, 0:2, :] > 0.5
    y_m6a = targets[:, 0:2, :][m_m6a]
    p_m6a = probs[:, 0:2, :][m_m6a]
    l_m6a = logits[:, 0:2, :][m_m6a]
    bce_m6a = float(np.mean(np.maximum(l_m6a, 0.0) - l_m6a * y_m6a + np.log1p(np.exp(-np.abs(l_m6a)))))
    r_m6a_bp = pearson_r(y_m6a, p_m6a)

    # 50-bp smoothed accessibility track (combines mA + TomA normalized by A+T count per 50-bp bin)
    at_cnt = np.maximum(_smooth_50bp(mask[:, 0, :] + mask[:, 1, :]), 1e-4)
    y_acc50 = _smooth_50bp(targets[:, 0, :] * mask[:, 0, :] + targets[:, 1, :] * mask[:, 1, :]) / at_cnt
    p_acc50 = _smooth_50bp(probs[:, 0, :] * mask[:, 0, :] + probs[:, 1, :] * mask[:, 1, :]) / at_cnt
    r_acc50_pooled = pearson_r(y_acc50.ravel(), p_acc50.ravel())
    per_win_r50 = np.array([pearson_r(y_acc50[i], p_acc50[i]) for i in range(len(x8))], dtype=np.float64)

    # 4-base mode 5mC (mC + GomC) metrics
    m_m5c = mask[:, 2:4, :] > 0.5
    if input_mode == "4base" and int(m_m5c.sum()) > 50:
        y_5mc = targets[:, 2:4, :][m_m5c]
        p_5mc = probs[:, 2:4, :][m_m5c]
        l_5mc = logits[:, 2:4, :][m_m5c]
        bce_5mc = float(np.mean(np.maximum(l_5mc, 0.0) - l_5mc * y_5mc + np.log1p(np.exp(-np.abs(l_5mc)))))
        r_5mc_bp = pearson_r(y_5mc, p_5mc)
    else:
        bce_5mc = None
        r_5mc_bp = None

    # Independent validation vs fibertools ns/nl nucleosome occupancy (unsupervised by ns/nl!)
    if cov_pred is not None:
        r_cov_vs_ft_nuc = pearson_r(nuc_true.ravel(), cov_pred.ravel())
    else:
        r_cov_vs_ft_nuc = None
    # Also check anti-correlation between predicted 50-bp accessibility and true fibertools nucleosome occupancy
    r_neg_acc50_vs_ft_nuc = pearson_r(nuc_true[:, 25:-25].ravel(), -p_acc50[:, :-1].ravel())

    return {
        "m6a_bce": round(bce_m6a, 5),
        "m6a_bp_r": round(r_m6a_bp, 5),
        "acc50_pooled_r": round(r_acc50_pooled, 5),
        "acc50_per_win_mean_r": round(float(np.nanmean(per_win_r50)), 5),
        "m5c_bce": None if bce_5mc is None else round(bce_5mc, 5),
        "m5c_bp_r": None if r_5mc_bp is None else round(r_5mc_bp, 5),
        "internal_cov_nuc_vs_fibertools_r": None if r_cov_vs_ft_nuc is None else round(r_cov_vs_ft_nuc, 5),
        "neg_pred_acc50_vs_fibertools_nuc_r": round(r_neg_acc50_vs_ft_nuc, 5),
    }


def run_arm(
    arm: str,
    precomp_path: Path,
    atlas_path: Path,
    arm_dir: Path,
    *,
    epochs: int = 8,
    batch_size: int = 32,
    lr: float = 0.025,
    weight_decay: float = 1e-4,
    init_alpha_nuc: float = 0.05,
    seed: int = 17,
) -> dict:
    t0 = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    input_mode, use_nuc, nuc_mode = parse_arm(arm)
    d = np.load(precomp_path, allow_pickle=True)
    tfs = d["tfs"].tolist()
    K = len(tfs)
    _, pfms, fps = load_tier1_panel(atlas_path, max_k=K)
    W_pwm = build_pwm_kernels(pfms, k_len=21)

    tr_x8 = torch.from_numpy(d["tr_x8"])
    tr_mask = torch.from_numpy(d["tr_mask"])
    tr_a = torch.from_numpy(d["tr_a"])
    tr_f = torch.from_numpy(d["tr_f"])
    tr_f5 = torch.from_numpy(d["tr_f5"])

    va_x8 = torch.from_numpy(d["va_x8"])
    va_mask = torch.from_numpy(d["va_mask"])
    va_a = torch.from_numpy(d["va_a"])
    va_f = torch.from_numpy(d["va_f"])
    va_f5 = torch.from_numpy(d["va_f5"])

    te_x8 = torch.from_numpy(d["te_x8"])
    te_mask = torch.from_numpy(d["te_mask"])
    te_a = torch.from_numpy(d["te_a"])
    te_f = torch.from_numpy(d["te_f"])
    te_f5 = torch.from_numpy(d["te_f5"])

    model = FiberSeq3DModel(
        W_pwm,
        fps,
        pwm_means=torch.from_numpy(d["pwm_means"]),
        pwm_stds=torch.from_numpy(d["pwm_stds"]),
        input_mode=input_mode,
        use_nucleosome=use_nuc,
        nucleosome_mode=nuc_mode,
        decouple_active_eviction=True,
        init_alpha_nuc=init_alpha_nuc,
        train_footprints=False,
        seed=seed,
    )
    with torch.no_grad():
        if use_nuc:
            xs0, _, x50 = split_x8_tensor(tr_x8[:64])
            mu0 = model.calibrate_nucleosome(
                xs0,
                x_5mc=x50 if input_mode == "5base" else None,
                a_seq_precomp=tr_a[:64],
                nuc_seq_feats=_split_feats(tr_f[:64]),
                f_5mc=tr_f5[:64] if input_mode == "5base" else None,
            )
            print(f"[{arm}] calibrated mu_nuc = {mu0:.3f}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)

    @torch.no_grad()
    def predict_split(x8_t, a_t, f_t, f5_t):
        model.eval()
        log_list, cov_list = [], []
        for s0 in range(0, len(x8_t), 64):
            xb = x8_t[s0 : s0 + 64]
            x_seq, _, x_5mc = split_x8_tensor(xb)
            lg, _, info = model(
                x_seq,
                x_5mc=x_5mc if input_mode == "5base" else None,
                a_seq_precomp=a_t[s0 : s0 + 64],
                nuc_seq_feats=_split_feats(f_t[s0 : s0 + 64]),
                f_5mc=f5_t[s0 : s0 + 64] if input_mode == "5base" else None,
                return_details=True,
            )
            log_list.append(lg.numpy())
            if "cov_nuc" in info:
                cov_list.append(info["cov_nuc"].numpy())
        cov_np = np.concatenate(cov_list, axis=0) if cov_list else None
        return np.concatenate(log_list, axis=0), cov_np

    best_val_bce = 1e9
    best_state = None
    history = []
    N_tr = len(tr_x8)

    for ep in range(1, epochs + 1):
        ep_t0 = time.monotonic()
        model.train()
        perm = rng.permutation(N_tr)
        loss_sum = 0.0
        n_b = 0
        for s0 in range(0, N_tr, batch_size):
            idx = perm[s0 : s0 + batch_size]
            opt.zero_grad(set_to_none=True)
            xb = tr_x8[idx]
            x_seq, targets, x_5mc = split_x8_tensor(xb)
            logits, _ = model(
                x_seq,
                x_5mc=x_5mc if input_mode == "5base" else None,
                a_seq_precomp=tr_a[idx],
                nuc_seq_feats=_split_feats(tr_f[idx]),
                f_5mc=tr_f5[idx] if input_mode == "5base" else None,
            )
            loss, _ = fiberseq_masked_bce_loss(logits, targets, tr_mask[idx], input_mode=input_mode)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            loss_sum += float(loss.item())
            n_b += 1
        sched.step()

        va_lg, va_cov = predict_split(va_x8, va_a, va_f, va_f5)
        va_m = _eval_predictions(va_lg, d["va_x8"], d["va_mask"], d["va_nuc"], va_cov, input_mode)
        if va_m["m6a_bce"] < best_val_bce:
            best_val_bce = va_m["m6a_bce"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        extra = ""
        if use_nuc and model.coocc.nucleosome is not None:
            nuc = model.coocc.nucleosome
            extra = (
                f" | alpha={float(nuc.alpha_nuc().detach()):.3f} mu={float(nuc.mu_nuc.detach()):.2f} "
                f"arm_mk={float(nuc.w_arm_mask().detach()):.2f}"
            )
            if nuc.w_5mc is not None:
                extra += f" w5mc={float(nuc.w_5mc.detach()):+.2f}"
        print(
            f"[{arm}] ep {ep:2d}/{epochs} | tr_loss={loss_sum / n_b:.4f} | "
            f"val m6a_bce={va_m['m6a_bce']:.4f} bp_r={va_m['m6a_bp_r']:.4f} acc50_r={va_m['acc50_pooled_r']:.4f} "
            f"nuc_r={va_m['internal_cov_nuc_vs_fibertools_r']} | {time.monotonic() - ep_t0:.1f}s{extra}",
            flush=True,
        )
        history.append({"epoch": ep, "train_loss": round(loss_sum / n_b, 5), "val": va_m})

    assert best_state is not None
    model.load_state_dict(best_state)
    te_lg, te_cov = predict_split(te_x8, te_a, te_f, te_f5)
    te_m = _eval_predictions(te_lg, d["te_x8"], d["te_mask"], d["te_nuc"], te_cov, input_mode)

    learned = {
        "n_trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "b_m6a": round(float(model.head.b_m6a.detach()), 4),
        "b_m5c": round(float(model.head.b_m5c.detach()), 4),
    }
    if use_nuc and model.coocc.nucleosome is not None:
        nuc = model.coocc.nucleosome
        learned["nucleosome"] = {
            "alpha_nuc": round(float(nuc.alpha_nuc().detach()), 4),
            "mu_nuc": round(float(nuc.mu_nuc.detach()), 4),
            "w_gc": round(float(nuc.w_gc.detach()), 4),
            "w_polyA": round(float(nuc.w_polyA.detach()), 4),
            "w_rot": round(float(nuc.w_rot.detach()), 4),
            "w_polyA_arm": round(float(nuc.w_polyA_arm.detach()), 4),
            "w_5mc": None if nuc.w_5mc is None else round(float(nuc.w_5mc.detach()), 4),
            "w_arm_evict": round(float(nuc.w_arm_evict().detach()), 4),
            "w_arm_mask": round(float(nuc.w_arm_mask().detach()), 4),
            "w_gyre": None if nuc.w_gyre() is None else round(float(nuc.w_gyre().detach()), 4),
            "active_evict_scale": (
                None
                if nuc.raw_active_evict_scale is None
                else round(float(F.softplus(nuc.raw_active_evict_scale).detach()), 4)
            ),
        }
    if model.W_5mc_fwd is not None:
        w5 = model.W_5mc_fwd.detach().numpy()  # [K, 2, 21]
        # Summed methyl delta per TF across central 15 bp (negative = methyl-minus, positive = methyl-plus)
        w5_sum = w5[:, :, 3:18].sum(axis=(1, 2))
        learned["tf_5mc_delta_sum"] = {tfs[k]: round(float(w5_sum[k]), 4) for k in range(K)}

    arm_dir.mkdir(parents=True, exist_ok=True)
    np.save(arm_dir / f"logits_{arm}.npy", te_lg.astype(np.float32))
    if te_cov is not None:
        np.save(arm_dir / f"cov_{arm}.npy", te_cov.astype(np.float32))
    torch.save(best_state, arm_dir / f"state_{arm}.pt")

    res = {
        "arm": arm,
        "input_mode": input_mode,
        "use_nucleosome": use_nuc,
        "nucleosome_mode": nuc_mode if use_nuc else None,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "test": te_m,
        "learned": learned,
        "history": history,
    }
    (arm_dir / f"arm_{arm}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[{arm}] DONE in {res['elapsed_s']}s | TEST {te_m}", flush=True)
    return res


def export_c3_examples(precomp_path: Path, atlas_path: Path, export_dir: Path) -> list[dict]:
    """Export validated numbers-only .pfmc3 and .admc3 examples populated from GM12878 chr20 Fiber-seq."""
    d = np.load(precomp_path, allow_pickle=True)
    tfs_all = d["tfs"].tolist()
    x8 = np.concatenate([d["tr_x8"], d["va_x8"], d["te_x8"]], axis=0)  # [N, 8, 1000]
    a_all = np.concatenate([d["tr_a"], d["va_a"], d["te_a"]], axis=0)  # [N, 2K, 1000]
    K = len(tfs_all)

    atlas = json.loads(atlas_path.read_text())
    entry_by_tf = {}
    for e in atlas["entries"]:
        if e["tier"] == 1 and e["tf"] not in entry_by_tf:
            entry_by_tf[e["tf"]] = e

    bases = np.array(["A", "C", "G", "T"])
    export_dir.mkdir(parents=True, exist_ok=True)
    exported = []

    for tf_name in ("CTCF", "SPI1", "FOXK1", "CREB1"):
        if tf_name not in tfs_all or tf_name not in entry_by_tf:
            continue
        k = tfs_all.index(tf_name)
        e = entry_by_tf[tf_name]
        W = int(e["width"])
        pfmc2_path = BASE / e["source_file"]
        half_l = W // 2
        half_r = W - half_l

        # Collect top strong motif matches across chr20 (both strands, aligned to motif + orientation)
        fwd_scores = a_all[:, k, :]
        rev_scores = a_all[:, K + k, :]
        thresh = float(np.percentile(np.concatenate([fwd_scores, rev_scores], axis=0), 99.8))

        mod_sum = np.zeros((4, W), dtype=np.float64)
        mod_cnt = np.zeros((4, W), dtype=np.float64)
        hit_seqs = []

        for strand, scores in ((0, fwd_scores), (1, rev_scores)):
            wins, cols = np.where(scores >= thresh)
            for wi, ci in zip(wins, cols):
                if ci - half_l < 0 or ci + half_r > x8.shape[2]:
                    continue
                sl = x8[wi, :, ci - half_l : ci + half_r]  # [8, W]
                if strand == 1:
                    # RC-flip [8, W] to motif (+) orientation
                    sl = sl[[3, 2, 1, 0, 5, 4, 7, 6], ::-1]
                seq_idx = np.argmax(sl[0:4], axis=0)
                hit_seqs.append("".join(bases[seq_idx].tolist()))
                # Accumulate base-conditioned mA (at A), TomA (at T), mC (at C), GomC (at G)
                base_rows = (0, 3, 1, 2)
                for m_i, b_i in enumerate(base_rows):
                    bm = sl[b_i] > 0.5
                    mod_sum[m_i, bm] += sl[4 + m_i, bm]
                    mod_cnt[m_i, bm] += 1.0

        mod_rates = np.where(mod_cnt >= 5, np.round(mod_sum / np.maximum(mod_cnt, 1.0), 4), np.nan)
        dinuc = compute_empirical_dinuc_matrix(hit_seqs, width=W)

        stem = f"{tf_name}_{e['pdb_id']}"
        rec_p3 = pfmc2_to_pfmc3_record(pfmc2_path, mod_rows=mod_rates)
        rec_a3 = pfmc2_to_admc3_record(pfmc2_path, mod_rows=mod_rates, dinuc_rows=dinuc)
        p3_out = write_pfmc3(rec_p3, export_dir / f"{stem}.pfmc3")
        a3_out = write_admc3(rec_a3, export_dir / f"{stem}.admc3")

        err_p3 = validate_c3_file(p3_out)
        err_a3 = validate_c3_file(a3_out)
        assert not err_p3 and not err_a3, f"Validation failed for {stem}: {err_p3} {err_a3}"

        exported.append({
            "tf": tf_name,
            "pdb_id": e["pdb_id"],
            "width": W,
            "n_chr20_hits": len(hit_seqs),
            "pfmc3": str(p3_out.relative_to(BASE)),
            "admc3": str(a3_out.relative_to(BASE)),
            "mean_mA_hit": round(float(np.nanmean(mod_rates[0])), 4) if np.any(~np.isnan(mod_rates[0])) else None,
            "mean_TomA_hit": round(float(np.nanmean(mod_rates[1])), 4) if np.any(~np.isnan(mod_rates[1])) else None,
            "mean_mC_hit": round(float(np.nanmean(mod_rates[2])), 4) if np.any(~np.isnan(mod_rates[2])) else None,
            "mean_GomC_hit": round(float(np.nanmean(mod_rates[3])), 4) if np.any(~np.isnan(mod_rates[3])) else None,
        })
    return exported


def summarize_pilot(precomp_path: Path, atlas_path: Path, arm_dir: Path, out_json: Path, export_dir: Path) -> None:
    d = np.load(precomp_path, allow_pickle=True)
    te_x8 = d["te_x8"]
    te_mask = d["te_mask"]
    te_a = d["te_a"]
    tfs = d["tfs"].tolist()
    K = len(tfs)

    arms_res = {}
    acc50_preds = {}
    logits_all = {}
    at_cnt = np.maximum(_smooth_50bp(te_mask[:, 0, :] + te_mask[:, 1, :]), 1e-4)
    y_acc50 = _smooth_50bp(te_x8[:, 4, :] * te_mask[:, 0, :] + te_x8[:, 5, :] * te_mask[:, 1, :]) / at_cnt

    for arm in ALL_ARMS:
        arms_res[arm] = json.loads((arm_dir / f"arm_{arm}.json").read_text())
        lg = np.load(arm_dir / f"logits_{arm}.npy")
        logits_all[arm] = lg
        pr = 1.0 / (1.0 + np.exp(-np.clip(lg, -20.0, 20.0)))
        acc50_preds[arm] = _smooth_50bp(pr[:, 0, :] * te_mask[:, 0, :] + pr[:, 1, :] * te_mask[:, 1, :]) / at_cnt

    # Paired bootstrap over the N_test=800 held-out 1-kb windows for acc50_pooled_r
    rng = np.random.default_rng(42)
    N = len(te_x8)
    n_boot = 1000
    boot_idx = rng.integers(0, N, size=(n_boot, N))

    def paired_boot(arm_a: str, arm_b: str) -> dict:
        pa, pb = acc50_preds[arm_a], acc50_preds[arm_b]
        obs = pearson_r(y_acc50.ravel(), pb.ravel()) - pearson_r(y_acc50.ravel(), pa.ravel())
        deltas = np.zeros(n_boot, dtype=np.float64)
        for b in range(n_boot):
            idx = boot_idx[b]
            yt = y_acc50[idx].ravel()
            deltas[b] = pearson_r(yt, pb[idx].ravel()) - pearson_r(yt, pa[idx].ravel())
        se = float(deltas.std(ddof=1))
        ci = [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))]
        return {
            "comparison": f"{arm_b} - {arm_a}",
            "delta_acc50_r": round(obs, 5),
            "se": round(se, 5),
            "z": round(obs / max(se, 1e-12), 2),
            "ci95": [round(ci[0], 5), round(ci[1], 5)],
        }

    comparisons = [
        paired_boot("4base_no_nuc", "4base_1d_two_zone"),
        paired_boot("4base_no_nuc", "4base_3d_1kx5_c10"),
        paired_boot("4base_1d_two_zone", "4base_3d_1kx5_c10"),
        paired_boot("5base_no_nuc", "5base_1d_two_zone"),
        paired_boot("5base_no_nuc", "5base_3d_1kx5_c10"),
        paired_boot("5base_1d_two_zone", "5base_3d_1kx5_c10"),
        paired_boot("4base_3d_1kx5_c10", "5base_3d_1kx5_c10"),
        paired_boot("4base_1d_two_zone", "5base_1d_two_zone"),
    ]

    # Targeted CTCF CpG-methylation test: 5base vs 4base m6A accuracy in 100-bp windows around top CTCF hits!
    ctcf_analysis = {}
    if "CTCF" in tfs:
        k_ctcf = tfs.index("CTCF")
        ctcf_score = np.maximum(te_a[:, k_ctcf, :], te_a[:, K + k_ctcf, :])
        ctcf_max = ctcf_score.max(axis=1)
        ctcf_wins = np.where(ctcf_max >= np.percentile(ctcf_max, 90))[0]
        if len(ctcf_wins) >= 10:
            ctcf_analysis["n_top10pct_ctcf_windows"] = int(len(ctcf_wins))
            for arm in ("4base_3d_1kx5_c10", "5base_3d_1kx5_c10", "4base_1d_two_zone", "5base_1d_two_zone"):
                ctcf_analysis[f"acc50_r_{arm}"] = round(
                    pearson_r(y_acc50[ctcf_wins].ravel(), acc50_preds[arm][ctcf_wins].ravel()), 5
                )

    exported = export_c3_examples(precomp_path, atlas_path, export_dir)

    summary = {
        "dataset": "GM12878 chr20 ~20x PacBio HiFi Fiber-seq (Zenodo 23596422, HPRC v2 / Stergachis Lab)",
        "qc_stats": json.loads(str(d["qc_stats_json"])),
        "split_windows_1kb": {"train": int(len(d["tr_x8"])), "val": int(len(d["va_x8"])), "test": int(N)},
        "n_tfs": K,
        "arms": arms_res,
        "paired_bootstrap_acc50": comparisons,
        "ctcf_top10pct_windows": ctcf_analysis,
        "exported_c3_motifs": exported,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== TFin3D GM12878 chr20 Fiber-seq Pilot Summary (N_test=800 1-kb windows = 800,000 bp) ===")
    for arm in ALL_ARMS:
        t = arms_res[arm]["test"]
        print(
            f"  {arm:20s}: m6a_bce={t['m6a_bce']:.5f} bp_r={t['m6a_bp_r']:.4f} "
            f"acc50_r={t['acc50_pooled_r']:.4f} | m5c_r={t['m5c_bp_r']} | "
            f"cov_vs_ft_nuc_r={t['internal_cov_nuc_vs_fibertools_r']}"
        )
    print("\nPaired Bootstrap (50-bp accessibility r, B=1,000):")
    for c in comparisons:
        print(f"  {c['comparison']:42s}: delta_r={c['delta_acc50_r']:+.5f} (SE={c['se']:.5f}, z={c['z']:+.2f}, CI95 [{c['ci95'][0]:+.5f}, {c['ci95'][1]:+.5f}])")
    print("\nTop 10% CTCF windows (4-base vs 5-base):", ctcf_analysis)
    print("\nExported validated .pfmc3 / .admc3 examples:")
    for ex in exported:
        print(" ", ex)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, choices=["precompute", "summarize", *ALL_ARMS])
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--atlas", type=Path, default=DEFAULT_ATLAS)
    ap.add_argument("--precomp", type=Path, default=DEFAULT_PRECOMP)
    ap.add_argument("--arm-dir", type=Path, default=DEFAULT_ARM_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    if args.arm == "precompute":
        precompute_maps(args.data, args.atlas, args.precomp, seed=args.seed)
    elif args.arm == "summarize":
        summarize_pilot(args.precomp, args.atlas, args.arm_dir, args.out, args.export_dir)
    else:
        run_arm(args.arm, args.precomp, args.atlas, args.arm_dir, epochs=args.epochs, seed=args.seed)


if __name__ == "__main__":
    main()
