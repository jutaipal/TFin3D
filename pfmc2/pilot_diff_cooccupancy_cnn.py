#!/usr/bin/env python3
"""End-to-end differentiable 3D footprint CNN pilot: sample efficiency and zero-shot
unseen-pair generalization for steric clashes and opposite-groove co-occupancy rules.

Ground-truth simulator uses discrete 3D PFMC2 v0.3 rules (score_pair_cooccupancy on real
crystal footprints from atlas_v03 — no inverse crime!) across 8 structurally diverse TFs
(6 major-groove + 2 minor-groove), strictly holding out 12 TF pairs for zero-shot testing.
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from diff_footprint import DifferentiableFootprintCooccupancyModel, _sigmoid
from footprint import read_pfmc2_footprint, score_pair_cooccupancy


PANEL_FILES = [
    ("SPI1", "atlas_v03/tier1/SPI1_ID-0123/SPI1_8E3K.pfmc2"),
    ("CREB1", "atlas_v03/tier1/CREB1_ID-3172/CREB1_5ZKO_mode01.pfmc2"),
    ("FOXK1", "atlas_v03/tier1/FOXK1_ID-0426/FOXK1_8BZM_mode01.pfmc2"),
    ("ELK1", "atlas_v03/tier1/ELK1_ID-0083/ELK1_1DUX.pfmc2"),
    ("HNF4A", "atlas_v03/tier1/HNF4A_ID-0666/HNF4A_3CBB_mode01.pfmc2"),
    ("POU2F2", "atlas_v03/tier1/POU2F2_ID-0208/POU2F2_9DZM_mode01.pfmc2"),
    ("SOX4", "atlas_v03/tier2/SOX4_ID-3423/SOX4_3U2B_t2.pfmc2"),
    ("SRF", "atlas_v03/tier1/SRF_ID-0190/SRF_1SRS_mode01.pfmc2"),
]


def load_panel(base_dir):
    tfs, fps = [], []
    for name, rel in PANEL_FILES:
        p = Path(base_dir) / rel
        if not p.exists():
            # Fallback glob inside atlas_v03
            hits = sorted((Path(base_dir) / "atlas_v03").glob(f"tier*/{name}_*/{name}_*.pfmc2"))
            if not hits:
                raise FileNotFoundError(f"Could not find v0.3 PFMC2 for {name}")
            p = hits[0]
        tfs.append(name)
        fps.append(read_pfmc2_footprint(p))
    return tfs, fps


def simulate_dataset(fps, pair_list, n_samples, *, seq_len=48, noise_std=0.08, seed=0):
    """Simulate enhancer binding maps a_raw [N, 2K, L] and ground-truth activity y [N].

    Ground truth (discrete 3D physics via score_pair_cooccupancy on real PFMC2 v0.3 files):
      - Isolated bound site: +1.0
      - Steric clash (is_clash == True): stronger site excludes weaker site -> total +1.0 (-1.0 suppression)
      - Opposite-groove co-occupancy (status == 'opposite_groove_cooccupancy'): +0.8 cooperative synergy -> +2.8
      - Compatible non-clashing pair: additive +2.0
    """
    rng = np.random.default_rng(seed)
    K = len(fps)
    a_raw = np.full((n_samples, 2 * K, seq_len), -6.0, dtype=float)
    y = np.zeros(n_samples, dtype=float)
    labels = []  # 'single', 'clash', 'opp_coop', 'compatible'

    for i in range(n_samples):
        if rng.random() < 0.15:
            # Single TF control sequence
            k1 = int(rng.integers(0, K))
            s1 = "+" if rng.random() < 0.5 else "-"
            c1 = int(rng.integers(12, seq_len - 12))
            aff1 = float(rng.uniform(2.5, 4.5))
            u1 = k1 if s1 == "+" else K + k1
            a_raw[i, u1, c1] = aff1
            y[i] = float(_sigmoid(aff1)) + float(rng.normal(0.0, noise_std))
            labels.append("single")
            continue

        k1, k2 = pair_list[int(rng.integers(0, len(pair_list)))]
        if rng.random() < 0.5:
            k1, k2 = k2, k1
        s1 = "+" if rng.random() < 0.5 else "-"
        s2 = "+" if rng.random() < 0.5 else "-"
        c1 = int(rng.integers(14, seq_len - 14))
        # Sample spacing biased toward interesting interaction regime [-12, +12] bp
        delta = int(rng.integers(-12, 13))
        c2 = int(np.clip(c1 + delta, 10, seq_len - 10))
        if k1 == k2 and s1 == s2 and c1 == c2:
            c2 = min(seq_len - 10, c1 + 1)

        aff1 = float(rng.uniform(2.5, 4.5))
        aff2 = float(rng.uniform(2.5, 4.5))
        u1 = k1 if s1 == "+" else K + k1
        u2 = k2 if s2 == "+" else K + k2
        a_raw[i, u1, c1] = aff1
        a_raw[i, u2, c2] = aff2

        # Convert center positions c1, c2 -> 1-based motif window start g_start on '+' strand
        g1 = float(c1) - 0.5 * (fps[k1]["width"] - 1.0)
        g2 = float(c2) - 0.5 * (fps[k2]["width"] - 1.0)
        sc = score_pair_cooccupancy(fps[k1], g1, s1, fps[k2], g2, s2, mode="balanced")
        p1, p2 = float(_sigmoid(aff1)), float(_sigmoid(aff2))
        if sc["is_clash"]:
            act = max(p1, p2)  # competitive steric exclusion
            lab = "clash"
        elif sc["status"] == "opposite_groove_cooccupancy":
            act = p1 + p2 + 0.8 * p1 * p2
            lab = "opp_coop"
        else:
            act = p1 + p2
            lab = "compatible"
        y[i] = act + float(rng.normal(0.0, noise_std))
        labels.append(lab)
    return a_raw, y, labels


class UnconstrainedConvCNN:
    """Baseline 2-layer 1D CNN over [B, 2K, L] binding occupancy maps (O(K*H*W_conv) parameters)."""

    def __init__(self, K, hidden=24, k_len=15, seed=0):
        rng = np.random.default_rng(seed)
        self.K = K
        self.H = hidden
        self.k_len = k_len
        self.hw = k_len // 2
        self.W1 = rng.normal(0.0, 0.15 / np.sqrt(2 * K), size=(hidden, 2 * K, k_len))
        self.b1 = np.zeros(hidden, dtype=float)
        self.w2 = rng.normal(0.0, 0.2 / np.sqrt(hidden), size=hidden)
        self.b2 = np.array(0.0, dtype=float)

    def forward(self, a_raw):
        p = _sigmoid(a_raw)  # [B, 2K, L]
        B, U, L = p.shape
        p_pad = np.pad(p, ((0, 0), (0, 0), (self.hw, self.hw)), mode="constant")
        win = np.lib.stride_tricks.sliding_window_view(p_pad, self.k_len, axis=2)  # [B, U, L, k_len]
        X = np.ascontiguousarray(win.transpose(0, 2, 1, 3)).reshape(B * L, U * self.k_len)
        W = np.ascontiguousarray(self.W1.reshape(self.H, U * self.k_len).T)
        pre = (X @ W).reshape(B, L, self.H).transpose(0, 2, 1) + self.b1[None, :, None]
        h = np.maximum(0.0, pre)  # ReLU
        h_sum = h.sum(axis=2)  # [B, H]
        y_hat = h_sum @ self.w2 + float(self.b2)
        return y_hat, (X, pre, h_sum)

    def backward(self, dy, cache):
        X, pre, h_sum = cache
        B, H, L = pre.shape
        dw2 = dy @ h_sum
        db2 = np.array(np.sum(dy), dtype=float)
        dh = dy[:, None, None] * self.w2[None, :, None] * (pre > 0.0)  # [B, H, L]
        db1 = np.sum(dh, axis=(0, 2))
        Y = np.ascontiguousarray(dh.transpose(0, 2, 1)).reshape(B * L, H)
        dW1 = (Y.T @ X).reshape(H, 2 * self.K, self.k_len)
        return dict(W1=dW1, b1=db1, w2=dw2, b2=db2)

    def param_dict(self):
        return dict(W1=self.W1, b1=self.b1, w2=self.w2, b2=self.b2)


def adam_train(model, a_tr, y_tr, *, epochs=120, batch_size=32, lr=0.03, weight_decay=1e-4, train_footprints=True, is_cnn=False, seed=0):
    rng = np.random.default_rng(seed)
    params = model.param_dict() if is_cnn else model.param_dict(include_footprints=train_footprints)
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    t = 0
    N = len(y_tr)
    for ep in range(epochs):
        perm = rng.permutation(N)
        for s0 in range(0, N, batch_size):
            idx = perm[s0 : s0 + batch_size]
            xb, yb = a_tr[idx], y_tr[idx]
            if is_cnn:
                yh, cache = model.forward(xb)
                grads = model.backward((yh - yb) / len(idx), cache)
            else:
                yh, _, cache = model.forward(xb)
                grads = model.backward((yh - yb) / len(idx), cache, train_footprints=train_footprints)
            t += 1
            for k, arr in params.items():
                g = grads[k] + weight_decay * arr
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * (g * g)
                mh = m[k] / (1.0 - 0.9 ** t)
                vh = v[k] / (1.0 - 0.999 ** t)
                arr -= lr * mh / (np.sqrt(vh) + 1e-8)


def r2_and_rmse(y_true, y_pred):
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / max(1e-12, ss_tot)
    return r2, rmse


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("diff_footprint_pilot"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    tfs, fps = load_panel(args.base)
    K = len(tfs)
    all_pairs = list(itertools.combinations(range(K), 2))  # 28 distinct TF pairs
    # Strictly hold out 10 unseen TF pairs (including 4 Major+Minor pairs like SOX4+POU2F2, SOX4+SPI1, SRF+FOXK1, SRF+ELK1!)
    unseen_names = {
        ("SPI1", "SOX4"), ("POU2F2", "SOX4"), ("FOXK1", "SRF"), ("ELK1", "SRF"),
        ("SPI1", "ELK1"), ("CREB1", "HNF4A"), ("FOXK1", "POU2F2"), ("CREB1", "POU2F2"),
        ("ELK1", "HNF4A"), ("HNF4A", "SOX4"),
    }
    train_pairs = [p for p in all_pairs if (tfs[p[0]], tfs[p[1]]) not in unseen_names and (tfs[p[1]], tfs[p[0]]) not in unseen_names]
    unseen_pairs = [p for p in all_pairs if p not in train_pairs]
    print(f"Panel ({K} TFs): {tfs}; train_pairs={len(train_pairs)}, heldout_unseen_pairs={len(unseen_pairs)}")

    # Fixed held-out test sets (seen pairs & completely unseen pairs!)
    a_seen, y_seen, lab_seen = simulate_dataset(fps, train_pairs, 300, seed=9001)
    a_unseen, y_unseen, lab_unseen = simulate_dataset(fps, unseen_pairs, 300, seed=9002)
    print("  Test composition (seen):  ", {c: lab_seen.count(c) for c in ("single", "clash", "opp_coop", "compatible")})
    print("  Test composition (unseen):", {c: lab_unseen.count(c) for c in ("single", "clash", "opp_coop", "compatible")})

    summary = []
    for n_tr in (100, 300, 600):
        per_model = {m: [] for m in ("additive_baseline", "unconstrained_cnn", "diff_fp_prior_frozen", "diff_fp_prior_finetuned", "diff_fp_denovo")}
        for seed in (11, 22, 33):
            a_tr, y_tr, _ = simulate_dataset(fps, train_pairs, n_tr, seed=100 * n_tr + seed)

            def eval_preds(yp_seen, yp_unseen):
                r2_s, rm_s = r2_and_rmse(y_seen, yp_seen)
                r2_u, rm_u = r2_and_rmse(y_unseen, yp_unseen)
                rm_cl = float(np.sqrt(np.mean([(y_unseen[i] - yp_unseen[i]) ** 2 for i, l in enumerate(lab_unseen) if l == "clash"])))
                rm_op = float(np.sqrt(np.mean([(y_unseen[i] - yp_unseen[i]) ** 2 for i, l in enumerate(lab_unseen) if l == "opp_coop"])))
                rm_cm = float(np.sqrt(np.mean([(y_unseen[i] - yp_unseen[i]) ** 2 for i, l in enumerate(lab_unseen) if l == "compatible"])))
                return (r2_s, rm_s, r2_u, rm_u, rm_cl, rm_op, rm_cm)

            # 1. Additive baseline (ridge regression on per-TF total occupancy)
            def feat_add(a):
                p = _sigmoid(a)
                return np.column_stack([p[:, :K, :].sum(axis=2) + p[:, K:, :].sum(axis=2), np.ones(len(a))])
            Xtr = feat_add(a_tr)
            w_add = np.linalg.lstsq(Xtr, y_tr, rcond=None)[0]
            per_model["additive_baseline"].append(eval_preds(feat_add(a_seen) @ w_add, feat_add(a_unseen) @ w_add))

            # 2. Unconstrained 2-layer 1D CNN baseline
            cnn = UnconstrainedConvCNN(K, hidden=24, k_len=15, seed=seed)
            adam_train(cnn, a_tr, y_tr, epochs=80, batch_size=64, lr=0.02, weight_decay=5e-4, is_cnn=True, seed=seed)
            per_model["unconstrained_cnn"].append(eval_preds(cnn.forward(a_seen)[0], cnn.forward(a_unseen)[0]))

            # 3a. Differentiable 3D Footprint CNN (PFMC2 v0.3 prior init, learn clash/coop/synergy rules only)
            m_pf = DifferentiableFootprintCooccupancyModel(K, half_window=8, n_steps=2, init_footprints=fps, seed=seed)
            adam_train(m_pf, a_tr, y_tr, epochs=75, batch_size=64, lr=0.05, weight_decay=1e-4, train_footprints=False, seed=seed)
            per_model["diff_fp_prior_frozen"].append(eval_preds(m_pf.forward(a_seen)[0], m_pf.forward(a_unseen)[0]))

            # 3b. Differentiable 3D Footprint CNN (PFMC2 v0.3 prior init + gentle end-to-end fine-tuning!)
            m_ft = DifferentiableFootprintCooccupancyModel(K, half_window=8, n_steps=2, init_footprints=fps, seed=seed)
            adam_train(m_ft, a_tr, y_tr, epochs=75, batch_size=64, lr=0.015, weight_decay=5e-4, train_footprints=True, seed=seed)
            per_model["diff_fp_prior_finetuned"].append(eval_preds(m_ft.forward(a_seen)[0], m_ft.forward(a_unseen)[0]))

            # 3c. Differentiable 3D Footprint CNN (De-novo random init — 0 structural priors!)
            m_dn = DifferentiableFootprintCooccupancyModel(K, half_window=8, n_steps=2, init_footprints=None, seed=seed)
            adam_train(m_dn, a_tr, y_tr, epochs=90, batch_size=64, lr=0.04, weight_decay=5e-4, train_footprints=True, seed=seed)
            per_model["diff_fp_denovo"].append(eval_preds(m_dn.forward(a_seen)[0], m_dn.forward(a_unseen)[0]))

        print(f"\n=== N_train = {n_tr} (mean over 3 seeds) ===", flush=True)
        for mname, vals in per_model.items():
            arr = np.array(vals)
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

    (args.out / "cnn_cooccupancy_pilot.json").write_text(json.dumps(dict(elapsed_s=round(time.monotonic() - t0, 1), panel=tfs, results=summary), indent=2) + "\n")
    print(f"\nCompleted pilot in {time.monotonic()-t0:.1f}s.")


if __name__ == "__main__":
    main()
