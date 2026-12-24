#!/usr/bin/env python3
"""Head-to-head 8-TF unseen-pair pilot: Boltzmann partition vs Mean-Field + Prior-Anchored Fine-Tuning.

Reuses the exact 8-TF panel, 18 train / 10 unseen pairs, and seeds from pilot_diff_cooccupancy_cnn.py
so results are directly comparable to commit 277b988.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

from pilot_diff_cooccupancy_cnn import (
    UnconstrainedConvCNN,
    adam_train,
    load_panel,
    r2_and_rmse,
    simulate_dataset,
)
from diff_footprint import _sigmoid
from torch_diff_footprint import DiffFootprintCooccupancyLayer


def train_torch_model(
    model: DiffFootprintCooccupancyLayer,
    a_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    epochs: int = 120,
    batch_size: int = 64,
    lr: float = 0.05,
    weight_decay: float = 1e-4,
    anchor_weight: float = 0.0,
    warmup_frozen_epochs: int = 0,
    seed: int = 0,
) -> None:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    X_all = torch.tensor(a_tr, dtype=torch.float32)
    Y_all = torch.tensor(y_tr, dtype=torch.float32)

    if warmup_frozen_epochs > 0 and model.train_footprints:
        model.set_footprints_trainable(False)

    # Separate footprint params (no zero-centered weight decay when anchored!) from rule/readout params.
    fp_names = {"groove_logits", "body_d_min", "body_d_max", "phi_cos", "phi_sin", "logit_h"}
    fp_params = [p for n, p in model.named_parameters() if n in fp_names]
    rule_params = [p for n, p in model.named_parameters() if n not in fp_names]
    opt = torch.optim.AdamW([
        {"params": rule_params, "lr": lr, "weight_decay": weight_decay},
        {"params": fp_params, "lr": lr * 0.2, "weight_decay": 0.0 if anchor_weight > 0 else weight_decay},
    ])

    N = len(y_tr)
    for ep in range(epochs):
        if warmup_frozen_epochs > 0 and ep == warmup_frozen_epochs:
            model.set_footprints_trainable(True)
        perm = rng.permutation(N)
        for s0 in range(0, N, batch_size):
            idx = perm[s0 : s0 + batch_size]
            opt.zero_grad(set_to_none=True)
            yh, _ = model(X_all[idx])
            loss = 0.5 * torch.mean((yh - Y_all[idx]) ** 2)
            if anchor_weight > 0.0 and model.train_footprints:
                loss = loss + anchor_weight * model.prior_anchor_loss()
            loss.backward()
            opt.step()


@torch.no_grad()
def predict_torch(model: DiffFootprintCooccupancyLayer, a_np: np.ndarray) -> np.ndarray:
    model.eval()
    yh, _ = model(torch.tensor(a_np, dtype=torch.float32))
    return yh.cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("diff_footprint_pilot/boltzmann_pilot"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    torch.set_num_threads(1)
    tfs, fps = load_panel(args.base)
    K = len(tfs)
    all_pairs = list(itertools.combinations(range(K), 2))
    unseen_names = {
        ("SPI1", "SOX4"), ("POU2F2", "SOX4"), ("FOXK1", "SRF"), ("ELK1", "SRF"),
        ("SPI1", "ELK1"), ("CREB1", "HNF4A"), ("FOXK1", "POU2F2"), ("CREB1", "POU2F2"),
        ("ELK1", "HNF4A"), ("HNF4A", "SOX4"),
    }
    train_pairs = [p for p in all_pairs if (tfs[p[0]], tfs[p[1]]) not in unseen_names and (tfs[p[1]], tfs[p[0]]) not in unseen_names]
    unseen_pairs = [p for p in all_pairs if p not in train_pairs]

    a_seen, y_seen, lab_seen = simulate_dataset(fps, train_pairs, 300, seed=9001)
    a_unseen, y_unseen, lab_unseen = simulate_dataset(fps, unseen_pairs, 300, seed=9002)

    model_names = (
        "additive_baseline",
        "unconstrained_cnn",
        "mean_field_prior_frozen",
        "boltzmann_prior_frozen",
        "boltzmann_prior_anchored",
        "boltzmann_denovo",
    )
    summary = []

    for n_tr in (100, 300, 600):
        per_model = {m: [] for m in model_names}
        for seed in (11, 22, 33):
            a_tr, y_tr, _ = simulate_dataset(fps, train_pairs, n_tr, seed=100 * n_tr + seed)

            def eval_preds(yp_seen, yp_unseen):
                r2_s, rm_s = r2_and_rmse(y_seen, yp_seen)
                r2_u, rm_u = r2_and_rmse(y_unseen, yp_unseen)
                rm_cl = float(np.sqrt(np.mean([(y_unseen[i] - yp_unseen[i]) ** 2 for i, l in enumerate(lab_unseen) if l == "clash"])))
                rm_op = float(np.sqrt(np.mean([(y_unseen[i] - yp_unseen[i]) ** 2 for i, l in enumerate(lab_unseen) if l == "opp_coop"])))
                rm_cm = float(np.sqrt(np.mean([(y_unseen[i] - yp_unseen[i]) ** 2 for i, l in enumerate(lab_unseen) if l == "compatible"])))
                return (r2_s, rm_s, r2_u, rm_u, rm_cl, rm_op, rm_cm)

            # 1. Additive baseline
            def feat_add(a):
                p = _sigmoid(a)
                return np.column_stack([p[:, :K, :].sum(axis=2) + p[:, K:, :].sum(axis=2), np.ones(len(a))])
            w_add = np.linalg.lstsq(feat_add(a_tr), y_tr, rcond=None)[0]
            per_model["additive_baseline"].append(eval_preds(feat_add(a_seen) @ w_add, feat_add(a_unseen) @ w_add))

            # 2. Unconstrained 2-layer 1D CNN
            cnn = UnconstrainedConvCNN(K, hidden=24, k_len=15, seed=seed)
            adam_train(cnn, a_tr, y_tr, epochs=80, batch_size=64, lr=0.02, weight_decay=5e-4, is_cnn=True, seed=seed)
            per_model["unconstrained_cnn"].append(eval_preds(cnn.forward(a_seen)[0], cnn.forward(a_unseen)[0]))

            # 3. Mean-field frozen (277b988 reference in PyTorch)
            m_mf = DiffFootprintCooccupancyLayer(K, half_window=8, equilibrium="mean_field", n_steps=2, init_footprints=fps, train_footprints=False, seed=seed)
            train_torch_model(m_mf, a_tr, y_tr, epochs=90, lr=0.05, weight_decay=1e-4, seed=seed)
            per_model["mean_field_prior_frozen"].append(eval_preds(predict_torch(m_mf, a_seen), predict_torch(m_mf, a_unseen)))

            # 4. Boltzmann partition frozen
            m_bf = DiffFootprintCooccupancyLayer(K, half_window=8, equilibrium="boltzmann", n_steps=2, init_footprints=fps, train_footprints=False, seed=seed)
            train_torch_model(m_bf, a_tr, y_tr, epochs=90, lr=0.05, weight_decay=1e-4, seed=seed)
            per_model["boltzmann_prior_frozen"].append(eval_preds(predict_torch(m_bf, a_seen), predict_torch(m_bf, a_unseen)))

            # 5. Boltzmann partition + warmup + prior-anchored fine-tuning (||theta - theta_PFMC2||^2)
            m_ba = DiffFootprintCooccupancyLayer(K, half_window=8, equilibrium="boltzmann", n_steps=2, init_footprints=fps, train_footprints=True, seed=seed)
            train_torch_model(m_ba, a_tr, y_tr, epochs=110, lr=0.04, weight_decay=1e-4, anchor_weight=0.5, warmup_frozen_epochs=50, seed=seed)
            per_model["boltzmann_prior_anchored"].append(eval_preds(predict_torch(m_ba, a_seen), predict_torch(m_ba, a_unseen)))

            # 6. Boltzmann de-novo (no structural priors)
            m_bd = DiffFootprintCooccupancyLayer(K, half_window=8, equilibrium="boltzmann", n_steps=2, init_footprints=None, train_footprints=True, seed=seed)
            train_torch_model(m_bd, a_tr, y_tr, epochs=110, lr=0.04, weight_decay=5e-4, seed=seed)
            per_model["boltzmann_denovo"].append(eval_preds(predict_torch(m_bd, a_seen), predict_torch(m_bd, a_unseen)))

        print(f"\n=== N_train = {n_tr} (mean over 3 seeds) ===", flush=True)
        for mname in model_names:
            arr = np.array(per_model[mname])
            row = dict(
                n_train=n_tr, model=mname,
                seen_r2=round(float(arr[:, 0].mean()), 4), seen_rmse=round(float(arr[:, 1].mean()), 4),
                unseen_r2=round(float(arr[:, 2].mean()), 4), unseen_rmse=round(float(arr[:, 3].mean()), 4),
                unseen_r2_std=round(float(arr[:, 2].std()), 4),
                unseen_clash_rmse=round(float(arr[:, 4].mean()), 4),
                unseen_opp_coop_rmse=round(float(arr[:, 5].mean()), 4),
                unseen_compat_rmse=round(float(arr[:, 6].mean()), 4),
            )
            summary.append(row)
            print(
                f"  {mname:26s} | Seen R2={row['seen_r2']:6.3f} | UNSEEN R2={row['unseen_r2']:6.3f}±{row['unseen_r2_std']:.3f} "
                f"(RMSE={row['unseen_rmse']:.3f}; clash={row['unseen_clash_rmse']:.3f}, opp={row['unseen_opp_coop_rmse']:.3f}, compat={row['unseen_compat_rmse']:.3f})",
                flush=True,
            )

    (args.out / "boltzmann_pilot.json").write_text(json.dumps(dict(elapsed_s=round(time.monotonic() - t0, 1), panel=tfs, results=summary), indent=2) + "\n")
    print(f"\nCompleted Boltzmann pilot in {time.monotonic() - t0:.1f}s.")


if __name__ == "__main__":
    main()
