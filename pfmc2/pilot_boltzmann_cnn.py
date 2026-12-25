#!/usr/bin/env python3
"""Benchmark 1-step BoltzmannFootprintCooccupancyModel (partition-function clash competition +
saturating opposite-groove synergy + prior-anchored fine-tuning) against Mean-Field,
Unconstrained 2-layer 1D CNN, and Additive baselines on the exact same 8-TF, 10-unseen-pair task.
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from diff_footprint import (
    BoltzmannFootprintCooccupancyModel,
    DifferentiableFootprintCooccupancyModel,
    _sigmoid,
)
from pilot_diff_cooccupancy_cnn import (
    UnconstrainedConvCNN,
    adam_train,
    load_panel,
    r2_and_rmse,
    simulate_dataset,
)

FP_KEYS = frozenset({"groove_logits", "body_d_min", "body_d_max", "phi_cos", "phi_sin", "logit_h"})


def adam_train_boltzmann(
    model,
    a_tr,
    y_tr,
    *,
    warmup_epochs=30,
    epochs=75,
    batch_size=64,
    lr=0.05,
    ft_lr=0.015,
    weight_decay=1e-4,
    prior_anchor=0.05,
    train_footprints=False,
    seed=0,
):
    """Adam trainer with frozen-footprint warmup and prior-anchored L2 regularization alpha*(theta - theta_prior)."""
    rng = np.random.default_rng(seed)
    N = len(y_tr)

    def run_phase(n_ep, tf_mode, phase_lr, anchor_w):
        params = model.param_dict(include_footprints=tf_mode)
        m = {k: np.zeros_like(v) for k, v in params.items()}
        v = {k: np.zeros_like(v) for k, v in params.items()}
        t = 0
        for _ in range(n_ep):
            perm = rng.permutation(N)
            for s0 in range(0, N, batch_size):
                idx = perm[s0 : s0 + batch_size]
                xb, yb = a_tr[idx], y_tr[idx]
                yh, _, cache = model.forward(xb)
                grads = model.backward((yh - yb) / len(idx), cache, train_footprints=tf_mode)
                t += 1
                for k, arr in params.items():
                    if k in FP_KEYS and anchor_w > 0.0:
                        g = grads[k] + anchor_w * (arr - model.prior_init[k])
                    elif k in FP_KEYS:
                        g = grads[k] + weight_decay * arr
                    else:
                        g = grads[k] + weight_decay * arr
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * (g * g)
                    mh = m[k] / (1.0 - 0.9 ** t)
                    vh = v[k] / (1.0 - 0.999 ** t)
                    arr -= phase_lr * mh / (np.sqrt(vh) + 1e-8)

    if not train_footprints:
        run_phase(epochs, False, lr, 0.0)
    elif prior_anchor > 0.0:
        # Warmup interaction rules with frozen structural prior, then prior-anchored fine-tune!
        run_phase(warmup_epochs, False, lr, 0.0)
        run_phase(epochs - warmup_epochs, train_footprints, ft_lr, prior_anchor)
    else:
        # De-novo learning from scratch (no structural prior to anchor to)
        run_phase(epochs, train_footprints, lr, 0.0)


from concurrent.futures import ProcessPoolExecutor


def _run_one_seed(args_tuple):
    n_tr, seed, fps, train_pairs, a_seen, y_seen, a_unseen, y_unseen, lab_unseen = args_tuple
    K = len(fps)
    a_tr, y_tr, _ = simulate_dataset(fps, train_pairs, n_tr, seed=100 * n_tr + seed)

    def eval_preds(yp_seen, yp_unseen):
        r2_s, rm_s = r2_and_rmse(y_seen, yp_seen)
        r2_u, rm_u = r2_and_rmse(y_unseen, yp_unseen)
        rm_cl = float(np.sqrt(np.mean([(y_unseen[i] - yp_unseen[i]) ** 2 for i, l in enumerate(lab_unseen) if l == "clash"])))
        rm_op = float(np.sqrt(np.mean([(y_unseen[i] - yp_unseen[i]) ** 2 for i, l in enumerate(lab_unseen) if l == "opp_coop"])))
        rm_cm = float(np.sqrt(np.mean([(y_unseen[i] - yp_unseen[i]) ** 2 for i, l in enumerate(lab_unseen) if l == "compatible"])))
        return (r2_s, rm_s, r2_u, rm_u, rm_cl, rm_op, rm_cm)

    out = {}
    # 1. Additive baseline
    def feat_add(a):
        p = _sigmoid(a)
        return np.column_stack([p[:, :K, :].sum(axis=2) + p[:, K:, :].sum(axis=2), np.ones(len(a))])
    w_add = np.linalg.lstsq(feat_add(a_tr), y_tr, rcond=None)[0]
    out["additive_baseline"] = eval_preds(feat_add(a_seen) @ w_add, feat_add(a_unseen) @ w_add)

    # 2. Unconstrained 2-layer 1D CNN
    cnn = UnconstrainedConvCNN(K, hidden=24, k_len=15, seed=seed)
    adam_train(cnn, a_tr, y_tr, epochs=80, batch_size=64, lr=0.02, weight_decay=5e-4, is_cnn=True, seed=seed)
    out["unconstrained_cnn"] = eval_preds(cnn.forward(a_seen)[0], cnn.forward(a_unseen)[0])

    # 3. Previous Mean-Field frozen prior (reference)
    mf = DifferentiableFootprintCooccupancyModel(K, half_window=8, n_steps=2, init_footprints=fps, seed=seed)
    adam_train(mf, a_tr, y_tr, epochs=75, batch_size=64, lr=0.05, weight_decay=1e-4, train_footprints=False, seed=seed)
    out["meanfield_prior_frozen"] = eval_preds(mf.forward(a_seen)[0], mf.forward(a_unseen)[0])

    # 4. 1-step Boltzmann prior frozen
    bf = BoltzmannFootprintCooccupancyModel(K, half_window=8, init_footprints=fps, seed=seed)
    adam_train_boltzmann(bf, a_tr, y_tr, epochs=75, batch_size=64, lr=0.06, train_footprints=False, seed=seed)
    out["boltzmann_prior_frozen"] = eval_preds(bf.forward(a_seen)[0], bf.forward(a_unseen)[0])

    # 5. 1-step Boltzmann prior-anchored body6 fine-tune (warmup 30 + anchored fine-tune 45)
    bb = BoltzmannFootprintCooccupancyModel(K, half_window=8, init_footprints=fps, seed=seed)
    adam_train_boltzmann(bb, a_tr, y_tr, warmup_epochs=30, epochs=75, batch_size=64, lr=0.06, ft_lr=0.02, prior_anchor=0.05, train_footprints="body_only", seed=seed)
    out["boltzmann_anchored_body6"] = eval_preds(bb.forward(a_seen)[0], bb.forward(a_unseen)[0])

    # 6. 1-step Boltzmann prior-anchored full fine-tune (warmup 30 + anchored fine-tune 45)
    ba = BoltzmannFootprintCooccupancyModel(K, half_window=8, init_footprints=fps, seed=seed)
    adam_train_boltzmann(ba, a_tr, y_tr, warmup_epochs=30, epochs=75, batch_size=64, lr=0.06, ft_lr=0.015, prior_anchor=0.10, train_footprints="all", seed=seed)
    out["boltzmann_anchored_all"] = eval_preds(ba.forward(a_seen)[0], ba.forward(a_unseen)[0])

    # 7. 1-step Boltzmann de-novo random init (0 structural priors)
    bd = BoltzmannFootprintCooccupancyModel(K, half_window=8, init_footprints=None, seed=seed)
    adam_train_boltzmann(bd, a_tr, y_tr, epochs=90, batch_size=64, lr=0.05, prior_anchor=0.0, train_footprints="all", seed=seed)
    out["boltzmann_denovo"] = eval_preds(bd.forward(a_seen)[0], bd.forward(a_unseen)[0])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("diff_footprint_pilot"))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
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

    # Exact same test sets as pilot_diff_cooccupancy_cnn.py!
    a_seen, y_seen, lab_seen = simulate_dataset(fps, train_pairs, 300, seed=9001)
    a_unseen, y_unseen, lab_unseen = simulate_dataset(fps, unseen_pairs, 300, seed=9002)
    print(f"Panel ({K} TFs): {tfs}; train_pairs={len(train_pairs)}, unseen_pairs={len(unseen_pairs)}", flush=True)

    models_order = (
        "additive_baseline",
        "unconstrained_cnn",
        "meanfield_prior_frozen",
        "boltzmann_prior_frozen",
        "boltzmann_anchored_body6",
        "boltzmann_anchored_all",
        "boltzmann_denovo",
    )
    summary = []
    for n_tr in (100, 300, 600):
        per_model = {m: [] for m in models_order}
        jobs = [(n_tr, seed, fps, train_pairs, a_seen, y_seen, a_unseen, y_unseen, lab_unseen) for seed in (11, 22, 33)]
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
                seed_results = list(ex.map(_run_one_seed, jobs))
        else:
            seed_results = [_run_one_seed(j) for j in jobs]
        for sr in seed_results:
            for mname in models_order:
                per_model[mname].append(sr[mname])

        print(f"\n=== N_train = {n_tr} (mean over 3 seeds) ===", flush=True)
        for mname in models_order:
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
            print(f"  {mname:26s} | Seen R2={row['seen_r2']:6.3f} | UNSEEN R2={row['unseen_r2']:6.3f}±{row['unseen_r2_std']:.3f} (RMSE={row['unseen_rmse']:.3f}; clash={row['unseen_clash_rmse']:.3f}, opp={row['unseen_opp_coop_rmse']:.3f}, compat={row['unseen_compat_rmse']:.3f})", flush=True)

    (args.out / "boltzmann_cnn_pilot.json").write_text(json.dumps(dict(elapsed_s=round(time.monotonic() - t0, 1), panel=tfs, results=summary), indent=2) + "\n")
    print(f"\nCompleted Boltzmann pilot in {time.monotonic()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
