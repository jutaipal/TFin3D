#!/usr/bin/env python3
"""Real-data 200-bp human chromatin pilot for TFin3D 1KX5 C=10 3D nucleosome competition.

Compares three matched arms on Agarwal et al. 2025 (Nature, 200-bp human lentiMPRA across
HepG2, K562, and WTC11, held-out chromosomes folds 9-10, N_test = 4,000) using 48 Tier-1 human
TF PFMs + crystal 3D footprints from pfmc2/atlas_v03/atlas_v03_compact.json (frozen crystal
footprints so 3D-vs-1D differences isolate pure nucleosome geometry):

  1. no_nuc              : naked-DNA Boltzmann C=10 3D TF-TF co-occupancy layer
  2. 1d_two_zone_36bp    : + isotropic 1D two-zone 36-bp nucleosome competition
  3. 3d_crystal_1kx5_c10 : + PDB 1KX5 [10, 147] 3D C=10 nucleosome competition (H3/H4 + H2A/H2B + 2nd gyre)

Supports per-arm parallel execution via `--arm {precompute,no_nuc,1d_two_zone_36bp,3d_crystal_1kx5_c10,summarize}`.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from torch_diff_footprint import (
    DEFAULT_NUCLEOSOME_FOOTPRINT_PATH,
    DiffFootprintCooccupancyLayer,
    Nucleosome3DCompetitionField,
)

BASE = Path(__file__).resolve().parent
DEFAULT_ATLAS = BASE / "atlas_v03" / "atlas_v03_compact.json"
DEFAULT_NPZ = Path("/tmp/lit_pilot/agarwal_lenti/joint_55k.npz")
DEFAULT_CACHE = Path("/tmp/tfin3d_nuc_cache/agarwal_precomp_48tf.npz")
DEFAULT_OUT = BASE / "diff_footprint_pilot" / "nucleosome_3d_pilot_results.json"

CELL_TYPES = ("HepG2", "K562", "WTC11")


def seqs_to_onehot_np(seqs: np.ndarray) -> np.ndarray:
    """Convert array of uppercase ACGT strings of length L to [N, 4, L] float32 one-hot."""
    N = len(seqs)
    L = len(seqs[0])
    out = np.zeros((N, 4, L), dtype=np.float32)
    lut = np.full(128, -1, dtype=np.int8)
    lut[ord("A")] = 0
    lut[ord("C")] = 1
    lut[ord("G")] = 2
    lut[ord("T")] = 3
    lut[ord("a")] = 0
    lut[ord("c")] = 1
    lut[ord("g")] = 2
    lut[ord("t")] = 3
    # Vectorized ASCII decoding
    raw = np.frombuffer("".join(seqs.tolist()).encode("ascii"), dtype=np.uint8).reshape(N, L)
    idx = lut[np.minimum(raw, 127)]
    for b_idx in range(4):
        out[:, b_idx, :] = (idx == b_idx).astype(np.float32)
    return out


def load_tier1_panel(atlas_path: Path, max_k: int = 48) -> tuple[list[str], list[np.ndarray], list[dict]]:
    atlas = json.loads(atlas_path.read_text())
    entries = [e for e in atlas["entries"] if e["tier"] == 1]
    entries.sort(key=lambda e: (e["motif_id"], e["tf"]))
    tfs, pfms, fps = [], [], []
    seen = set()
    for e in entries:
        if e["tf"] in seen:
            continue
        seen.add(e["tf"])
        tfs.append(e["tf"])
        pfms.append(np.asarray(e["pfm"], dtype=np.float64))
        fps.append(e["footprint"])
        if len(tfs) >= max_k:
            break
    return tfs, pfms, fps


def build_pwm_kernels(pfms: list[np.ndarray], k_len: int = 21) -> torch.Tensor:
    """Build [2K, 4, k_len] exact RC-paired log-odds PWM conv1d kernels centered in k_len."""
    K = len(pfms)
    W_fwd = np.zeros((K, 4, k_len), dtype=np.float32)
    for k, pfm in enumerate(pfms):
        w = pfm.shape[1]
        col_sum = np.maximum(pfm.sum(axis=0, keepdims=True), 1.0)
        probs = (pfm + 0.02 * col_sum) / (col_sum * 1.08)
        lo = np.log(probs / 0.25)
        if w <= k_len:
            left = (k_len - w) // 2
            W_fwd[k, :, left : left + w] = lo.astype(np.float32)
        else:
            start = (w - k_len) // 2
            W_fwd[k, :, :] = lo[:, start : start + k_len].astype(np.float32)
    W_rev = W_fwd[:, ::-1, ::-1].copy()
    return torch.tensor(np.concatenate([W_fwd, W_rev], axis=0), dtype=torch.float32)


def pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = y_true - y_true.mean()
    yp = y_pred - y_pred.mean()
    denom = float(np.sqrt((yt * yt).sum() * (yp * yp).sum()))
    return float((yt * yp).sum() / max(denom, 1e-12))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def precompute_dataset(
    npz_path: Path,
    atlas_path: Path,
    cache_path: Path,
    *,
    n_train: int = 4000,
    n_val: int = 1500,
    n_test: int = 4000,
    max_k: int = 48,
    seed: int = 17,
) -> None:
    t0 = time.monotonic()
    torch.set_num_threads(1)
    d = np.load(npz_path, allow_pickle=True)
    seqs = d["seqs"]
    folds = d["folds"]
    Y = np.stack([d["y_hep"], d["y_k562"], d["y_wtc"]], axis=1).astype(np.float32)

    rng = np.random.default_rng(seed)
    idx_tr_pool = np.where((folds >= 1) & (folds <= 7))[0]
    idx_va_pool = np.where(folds == 8)[0]
    idx_te_pool = np.where((folds == 9) | (folds == 10))[0]

    idx_tr = rng.choice(idx_tr_pool, size=min(n_train, len(idx_tr_pool)), replace=False)
    idx_va = rng.choice(idx_va_pool, size=min(n_val, len(idx_va_pool)), replace=False)
    idx_te = rng.choice(idx_te_pool, size=min(n_test, len(idx_te_pool)), replace=False)

    tfs, pfms, _ = load_tier1_panel(atlas_path, max_k=max_k)
    W_pwm = build_pwm_kernels(pfms, k_len=21)  # [2K, 4, 21]
    K = len(tfs)

    nuc_helper = Nucleosome3DCompetitionField(K, mode="crystal_3d", footprint_path=DEFAULT_NUCLEOSOME_FOOTPRINT_PATH)

    def encode_split(indices: np.ndarray):
        x_oh_np = seqs_to_onehot_np(seqs[indices])
        a_list = []
        f_lists = [[], [], [], []]
        with torch.no_grad():
            for s0 in range(0, len(indices), 256):
                xb = torch.from_numpy(x_oh_np[s0 : s0 + 256])
                ab = F.conv1d(xb, W_pwm, padding=10)  # [B, 2K, 200]
                a_list.append(ab.numpy())
                feats = nuc_helper.precompute_sequence_features(xb)
                for j in range(4):
                    f_lists[j].append(feats[j].squeeze(1).numpy())
        a_arr = np.concatenate(a_list, axis=0).astype(np.float32)
        f_arr = np.stack([np.concatenate(fl, axis=0) for fl in f_lists], axis=1).astype(np.float32)  # [N, 4, L]
        return a_arr, f_arr, Y[indices]

    a_tr, f_tr, y_tr = encode_split(idx_tr)
    a_va, f_va, y_va = encode_split(idx_va)
    a_te, f_te, y_te = encode_split(idx_te)

    # RC-symmetric per-TF z-score standardization (using both strands pooled on training set)
    # so strong binding sites sit cleanly above 0 while background sits around -3.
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

    # Exact parity check on 4 sequences comparing precomputed seq_feats vs on-the-fly x_oh.
    x_chk = torch.from_numpy(seqs_to_onehot_np(seqs[idx_tr[:4]]))
    with torch.no_grad():
        f_on = nuc_helper.precompute_sequence_features(x_chk)
        f_on_stack = torch.cat(f_on, dim=1).numpy()
        max_diff = float(np.max(np.abs(f_on_stack - f_tr[:4])))
    assert max_diff < 1e-6, f"Precompute parity mismatch: {max_diff}"

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        tfs=np.array(tfs),
        a_tr=a_tr,
        f_tr=f_tr,
        y_tr=y_tr,
        a_va=a_va,
        f_va=f_va,
        y_va=y_va,
        a_te=a_te,
        f_te=f_te,
        y_te=y_te,
    )
    print(
        f"Precomputed {cache_path} in {time.monotonic() - t0:.1f}s | "
        f"K={K}, train={len(y_tr)}, val={len(y_va)}, test={len(y_te)} | parity_diff={max_diff:.2e}"
    )


def _split_feats(f_batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        f_batch[:, 0:1, :],
        f_batch[:, 1:2, :],
        f_batch[:, 2:3, :],
        f_batch[:, 3:4, :],
    )


def run_arm(
    arm: str,
    cache_path: Path,
    atlas_path: Path,
    out_dir: Path,
    *,
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 0.02,
    weight_decay: float = 1e-4,
    init_alpha_nuc: float = 0.05,
    seed: int = 17,
) -> dict:
    t0 = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    data = np.load(cache_path, allow_pickle=True)
    tfs = data["tfs"].tolist()
    K = len(tfs)
    _, _, fps = load_tier1_panel(atlas_path, max_k=K)

    a_tr = torch.from_numpy(data["a_tr"])
    f_tr = torch.from_numpy(data["f_tr"])
    y_tr = torch.from_numpy(data["y_tr"])
    a_va = torch.from_numpy(data["a_va"])
    f_va = torch.from_numpy(data["f_va"])
    y_va = data["y_va"]
    a_te = torch.from_numpy(data["a_te"])
    f_te = torch.from_numpy(data["f_te"])
    y_te = data["y_te"]

    use_nuc = arm != "no_nuc"
    nuc_mode = "crystal_3d" if arm == "3d_crystal_1kx5_c10" else "1d_two_zone"

    model = DiffFootprintCooccupancyLayer(
        K,
        out_dim=3,
        half_window=10,
        equilibrium="boltzmann",
        n_steps=2,
        init_footprints=fps,
        train_footprints=False,  # Freeze crystal footprints to isolate pure nucleosome geometry!
        use_nucleosome=use_nuc,
        nucleosome_mode=nuc_mode,
        init_alpha_nuc=init_alpha_nuc,
        seed=seed,
    )
    with torch.no_grad():
        # Identical epoch-0 ridge warm-start on naked Boltzmann occupancy so all 3 arms start
        # from the exact same well-conditioned basin (val_r ~= 0.342) without a dead plateau.
        F_kern = model.render_kernels()
        x_tr_feats = []
        for s0 in range(0, len(a_tr), 256):
            p_nak, _, _ = model._compute_naked_odds(a_tr[s0 : s0 + 256], F_kern)
            x_tr_feats.append((p_nak[:, :K, :].sum(2) + p_nak[:, K:, :].sum(2)).numpy())
        X_tr_np = np.concatenate(x_tr_feats, axis=0)
        X1 = np.hstack([X_tr_np, np.ones((len(X_tr_np), 1), dtype=np.float32)])
        reg = np.eye(K + 1, dtype=np.float64) * 10.0
        reg[-1, -1] = 0.0
        W_ridge = np.linalg.solve(X1.astype(np.float64).T @ X1.astype(np.float64) + reg, X1.astype(np.float64).T @ y_tr.numpy().astype(np.float64))
        model.readout_w.copy_(torch.tensor(W_ridge[:K], dtype=torch.float32))
        model.readout_b.copy_(torch.tensor(W_ridge[K], dtype=torch.float32))
        if use_nuc:
            mu0 = model.calibrate_nucleosome_from_affinities(a_tr[:256], nuc_seq_feats=_split_feats(f_tr[:256]))
            print(f"[{arm}] ridge warm-start done | calibrated mu_nuc = {mu0:.3f}", flush=True)
        else:
            print(f"[{arm}] ridge warm-start done", flush=True)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)

    @torch.no_grad()
    def predict(a_t: torch.Tensor, f_t: torch.Tensor) -> np.ndarray:
        model.eval()
        preds = []
        for s0 in range(0, len(a_t), 128):
            ab = a_t[s0 : s0 + 128]
            if use_nuc:
                yh, _ = model(ab, nuc_seq_feats=_split_feats(f_t[s0 : s0 + 128]))
            else:
                yh, _ = model(ab)
            preds.append(yh.numpy())
        return np.concatenate(preds, axis=0)

    best_val_r = -1e9
    best_state = None
    history = []

    N_tr = len(y_tr)
    for ep in range(1, epochs + 1):
        ep_t0 = time.monotonic()
        model.train()
        perm = rng.permutation(N_tr)
        tr_loss_sum = 0.0
        n_batches = 0
        for s0 in range(0, N_tr, batch_size):
            idx = perm[s0 : s0 + batch_size]
            opt.zero_grad(set_to_none=True)
            if use_nuc:
                yh, _ = model(a_tr[idx], nuc_seq_feats=_split_feats(f_tr[idx]))
            else:
                yh, _ = model(a_tr[idx])
            loss = F.mse_loss(yh, y_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            n_batches += 1
        sched.step()

        va_pred = predict(a_va, f_va)
        va_rs = [pearson_r(y_va[:, j], va_pred[:, j]) for j in range(3)]
        va_mean_r = float(np.mean(va_rs))
        if va_mean_r > best_val_r:
            best_val_r = va_mean_r
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        extra = ""
        if use_nuc and model.nucleosome is not None:
            nuc = model.nucleosome
            extra = (
                f" | alpha={float(nuc.alpha_nuc().detach()):.3f} mu={float(nuc.mu_nuc.detach()):.2f} "
                f"arm_ev={float(nuc.w_arm_evict().detach()):.2f} arm_mk={float(nuc.w_arm_mask().detach()):.2f}"
            )
            if nuc.w_gyre() is not None:
                extra += f" gyre={float(nuc.w_gyre().detach()):.2f}"
        print(
            f"[{arm}] ep {ep:2d}/{epochs} | tr_mse={tr_loss_sum / n_batches:.4f} | "
            f"val_r={va_mean_r:.4f} ({va_rs[0]:.3f}/{va_rs[1]:.3f}/{va_rs[2]:.3f}) | "
            f"{time.monotonic() - ep_t0:.1f}s{extra}",
            flush=True,
        )
        history.append({"epoch": ep, "train_mse": tr_loss_sum / n_batches, "val_mean_r": va_mean_r, "val_rs": va_rs})

    assert best_state is not None
    model.load_state_dict(best_state)
    te_pred = predict(a_te, f_te)
    te_rs = {CELL_TYPES[j]: round(pearson_r(y_te[:, j], te_pred[:, j]), 5) for j in range(3)}
    te_r2s = {CELL_TYPES[j]: round(r2_score(y_te[:, j], te_pred[:, j]), 5) for j in range(3)}
    te_mean_r = float(np.mean(list(te_rs.values())))
    te_mean_r2 = float(np.mean(list(te_r2s.values())))

    learned = {
        "n_trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "kappa": round(float(F.softplus(model.raw_kappa).detach()), 4),
        "w_opp_groove": round(float(model.w_opp_groove.detach()), 4),
        "w_adj_body": round(float(model.w_adj_body.detach()), 4),
    }
    if use_nuc and model.nucleosome is not None:
        nuc = model.nucleosome
        sens = torch.sigmoid(nuc.raw_nuc_sens).detach().numpy()
        learned["nucleosome"] = {
            "alpha_nuc": round(float(nuc.alpha_nuc().detach()), 4),
            "mu_nuc": round(float(nuc.mu_nuc.detach()), 4),
            "w_gc": round(float(nuc.w_gc.detach()), 4),
            "w_polyA": round(float(nuc.w_polyA.detach()), 4),
            "w_rot": round(float(nuc.w_rot.detach()), 4),
            "w_polyA_arm": round(float(nuc.w_polyA_arm.detach()), 4),
            "w_arm_evict": round(float(nuc.w_arm_evict().detach()), 4),
            "w_arm_mask": round(float(nuc.w_arm_mask().detach()), 4),
            "w_gyre": None if nuc.w_gyre() is None else round(float(nuc.w_gyre().detach()), 4),
            "w_nuc_basal": [round(float(v), 4) for v in model.w_nuc_basal.detach().tolist()],
            "sens_mean": round(float(sens.mean()), 4),
            "sens_min_max": [round(float(sens.min()), 4), round(float(sens.max()), 4)],
            "per_tf_sens": {tfs[k]: round(float(sens[k]), 4) for k in range(K)},
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"pred_{arm}.npy", te_pred.astype(np.float32))
    res = {
        "arm": arm,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "best_val_mean_r": round(best_val_r, 5),
        "test_mean_r": round(te_mean_r, 5),
        "test_r_per_cell": te_rs,
        "test_mean_r2": round(te_mean_r2, 5),
        "test_r2_per_cell": te_r2s,
        "learned": learned,
        "history": history,
    }
    (out_dir / f"arm_{arm}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[{arm}] DONE in {res['elapsed_s']}s | TEST mean_r={te_mean_r:.4f} {te_rs} | R2={te_mean_r2:.4f}", flush=True)
    return res


def summarize_arms(cache_path: Path, arm_dir: Path, out_json: Path, n_boot: int = 2000, seed: int = 42) -> None:
    data = np.load(cache_path, allow_pickle=True)
    y_te = data["y_te"]
    arms = ["no_nuc", "1d_two_zone_36bp", "3d_crystal_1kx5_c10"]
    results = {}
    preds = {}
    for arm in arms:
        results[arm] = json.loads((arm_dir / f"arm_{arm}.json").read_text())
        preds[arm] = np.load(arm_dir / f"pred_{arm}.npy")

    rng = np.random.default_rng(seed)
    N = len(y_te)
    boot_idx = rng.integers(0, N, size=(n_boot, N))

    def paired_boot(arm_a: str, arm_b: str) -> dict:
        pa, pb = preds[arm_a], preds[arm_b]
        # Vectorized paired bootstrap of mean 3-cell-type Pearson r (arm_b - arm_a)
        deltas = np.zeros(n_boot, dtype=np.float64)
        for j in range(3):
            yt = y_te[:, j]
            ya = pa[:, j]
            yb = pb[:, j]
            for b in range(n_boot):
                idx = boot_idx[b]
                deltas[b] += (pearson_r(yt[idx], yb[idx]) - pearson_r(yt[idx], ya[idx])) / 3.0
        obs = float(results[arm_b]["test_mean_r"] - results[arm_a]["test_mean_r"])
        se = float(deltas.std(ddof=1))
        ci = [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))]
        z = obs / max(se, 1e-12)
        p_win = float(np.mean(deltas > 0.0))
        return {
            "comparison": f"{arm_b} - {arm_a}",
            "delta_mean_r": round(obs, 5),
            "se": round(se, 5),
            "z": round(z, 2),
            "ci95": [round(ci[0], 5), round(ci[1], 5)],
            "p_boot_gt_0": round(p_win, 4),
        }

    comparisons = [
        paired_boot("no_nuc", "1d_two_zone_36bp"),
        paired_boot("no_nuc", "3d_crystal_1kx5_c10"),
        paired_boot("1d_two_zone_36bp", "3d_crystal_1kx5_c10"),
    ]

    summary = {
        "dataset": "Agarwal et al. 2025 Nature human 200-bp lentiMPRA (HepG2, K562, WTC11)",
        "split": {"train": int(len(data["y_tr"])), "val": int(len(data["y_va"])), "test_heldout_chr": int(N)},
        "n_tfs": int(len(data["tfs"])),
        "arms": results,
        "paired_bootstrap": comparisons,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== TFin3D Nucleosome 3D Pilot Summary (Agarwal 2025 held-out chr, N=4,000) ===")
    for arm in arms:
        r = results[arm]
        print(f"  {arm:22s}: mean_r={r['test_mean_r']:.5f} | {r['test_r_per_cell']} | R2={r['test_mean_r2']:.5f}")
    print("\nPaired Bootstrap (B=2,000):")
    for c in comparisons:
        print(f"  {c['comparison']:42s}: delta_r={c['delta_mean_r']:+.5f} (SE={c['se']:.5f}, z={c['z']:+.2f}, 95% CI [{c['ci95'][0]:+.5f}, {c['ci95'][1]:+.5f}])")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, choices=["precompute", "no_nuc", "1d_two_zone_36bp", "3d_crystal_1kx5_c10", "summarize"])
    ap.add_argument("--npz", type=Path, default=DEFAULT_NPZ)
    ap.add_argument("--atlas", type=Path, default=DEFAULT_ATLAS)
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--arm-dir", type=Path, default=Path("/tmp/tfin3d_nuc_cache/pilot_arms"))
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    if args.arm == "precompute":
        precompute_dataset(args.npz, args.atlas, args.cache, seed=args.seed)
    elif args.arm == "summarize":
        summarize_arms(args.cache, args.arm_dir, args.out)
    else:
        run_arm(args.arm, args.cache, args.atlas, args.arm_dir, epochs=args.epochs, seed=args.seed)


if __name__ == "__main__":
    main()
