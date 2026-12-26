#!/usr/bin/env python3
"""Controlled ablation trial on Agarwal et al. (Nature 2025) HepG2 & K562 lentiMPRA.

Isolates three mechanistic components on the exact same chromosome-disjoint splits (`fold 10`,
`N_test = 4,000`) and `K = 36` TF panel as `benchmark_lentimpra.py`:
  1. `pwm_additive_anchored`: prior-anchored PWM fine-tuning WITHOUT Boltzmann 3D competition.
  2. `pwm_boltz_shuffled_3d_anchored`: prior-anchored PWM + body fine-tuning with PERMUTED 3D footprints.
  3. `pwm_boltz_v03_paircoop_anchored`: true `.pfmc2` v0.3 + rank-4 bilinear pair-conditioned
     opposite-groove & opposite-strand phosphate clamping cooperativity (`pair_coop_rank=4`).
"""
import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn

from benchmark_lentimpra import (
    AdditiveOccHead,
    EndToEndBoltzmannMPRA,
    _predict_batched,
    compute_metrics,
    count_trainable_params,
    load_lentimpra_splits,
    load_panel_36,
    train_with_val_early_stop,
)
from pilot_seq2expr_cnn import RawDNAPWMScanner, encode_dna_onehot
from torch_footprint import BoltzmannFootprintCooccupancyNet


class EndToEndAdditiveMPRA(nn.Module):
    """Raw DNA [B, 4, L] -> RawDNAPWMScanner -> AdditiveOccHead (zero 3D interaction)."""

    def __init__(self, pfms, *, trainable_pwm=True):
        super().__init__()
        self.scanner = RawDNAPWMScanner(pfms, trainable=trainable_pwm)
        self.head = AdditiveOccHead(len(pfms))

    def forward(self, x):
        return self.head(self.scanner(x))


class EndToEndPairCoopBoltzmannMPRA(nn.Module):
    """Raw DNA [B, 4, L] -> RawDNAPWMScanner -> BoltzmannFootprintCooccupancyNet (pair_coop_rank=R)."""

    def __init__(self, pfms, fps, *, half_window=8, pair_coop_rank=4, trainable_pwm=True, seed=0):
        super().__init__()
        self.scanner = RawDNAPWMScanner(pfms, trainable=trainable_pwm)
        self.boltz = BoltzmannFootprintCooccupancyNet(
            len(pfms),
            half_window=half_window,
            init_footprints=fps,
            use_opp_bb_clamping=True,
            pair_coop_rank=pair_coop_rank,
            seed=seed,
        )
        with torch.no_grad():
            self.boltz.readout_w.zero_()

    def forward(self, x):
        yh, _ = self.boltz(self.scanner(x))
        return yh


def _top_pairs(mat, tfs, k=5):
    pairs = []
    K = len(tfs)
    for i in range(K):
        for j in range(i, K):
            pairs.append((float(mat[i, j]), f"{tfs[i]}+{tfs[j]}"))
    pos = sorted(pairs, key=lambda z: -z[0])[:k]
    neg = sorted(pairs, key=lambda z: z[0])[:k]
    return dict(
        top_pos=[(name, round(val, 4)) for val, name in pos],
        top_neg=[(name, round(val, 4)) for val, name in neg],
    )


def run_cell_ablation(
    cell_name,
    tsv_path,
    tfs,
    fps,
    pfms,
    *,
    n_train,
    seeds,
    base_cache_dir,
    ablation_cache_dir,
    pair_rank=4,
    device="cpu",
):
    device = torch.device(device)
    print(f"\n================ {cell_name} Anchored Ablation Trial (N={n_train}, device={device}) ================", flush=True)
    (tr_seqs, tr_y), (va_seqs, va_y), (te_seqs, te_y), split_info = load_lentimpra_splits(
        tsv_path, max_train_pool=max(20000, n_train + 4000), n_val=2000, n_test=4000, seed=42,
    )
    print(f"Loaded {cell_name}: y_test mean={te_y.mean():.3f}, std={te_y.std():.3f}", flush=True)

    X_tr_dna = torch.from_numpy(encode_dna_onehot(tr_seqs).astype(np.float32))
    X_va_dna = torch.from_numpy(encode_dna_onehot(va_seqs).astype(np.float32))
    X_te_dna = torch.from_numpy(encode_dna_onehot(te_seqs).astype(np.float32))
    y_tr_all = torch.from_numpy(tr_y)
    y_va_t = torch.from_numpy(va_y)

    scanner_frozen = RawDNAPWMScanner(pfms, trainable=False).to(device)
    with torch.no_grad():
        A_tr_all = torch.cat([scanner_frozen(X_tr_dna[i : i + 512].to(device)).cpu() for i in range(0, len(X_tr_dna), 512)], dim=0)
        A_va = torch.cat([scanner_frozen(X_va_dna[i : i + 512].to(device)).cpu() for i in range(0, len(X_va_dna), 512)], dim=0)
        A_te = torch.cat([scanner_frozen(X_te_dna[i : i + 512].to(device)).cpu() for i in range(0, len(X_te_dna), 512)], dim=0)

    K = len(pfms)
    hw = 8
    y_va_mean = float(va_y.mean())
    grid = defaultdict(list)
    param_counts = {}
    pair_summaries = []

    for sd in seeds:
        bfile = base_cache_dir / f"{cell_name}_N{n_train}_s{sd}.json"
        if not bfile.exists():
            raise FileNotFoundError(f"Base cache missing: {bfile}")
        base_models = json.loads(bfile.read_text())["models"]
        for mname in (
            "pwm_additive",
            "pwm_boltz_v03_frozen",
            "pwm_boltz_shuffled_3d",
            "pwm_boltz_v03_anchored",
            "denovo_res_cnn",
        ):
            grid[mname].append(base_models[mname])
            param_counts[mname] = base_models[mname]["params"]

        afile = ablation_cache_dir / f"{cell_name}_N{n_train}_s{sd}_abl.json"
        if afile.exists():
            cached = json.loads(afile.read_text())
            for mname, rec in cached["models"].items():
                grid[mname].append(rec)
                param_counts[mname] = rec["params"]
            if cached.get("pair_coop_top"):
                pair_summaries.append(cached["pair_coop_top"])
            print(f"  [cache] {cell_name} N={n_train} seed={sd} loaded", flush=True)
            continue

        rng_sub = np.random.default_rng(1000 * sd + n_train)
        sub_idx = rng_sub.choice(len(tr_seqs), size=n_train, replace=False)
        A_tr = A_tr_all[sub_idx]
        X_tr = X_tr_dna[sub_idx]
        y_tr = y_tr_all[sub_idx]

        abl_recs = {}

        # A. pwm_additive_anchored (frozen AdditiveOccHead warmup -> anchored PWM fine-tune, zero 3D layer)
        m_add0 = AdditiveOccHead(K).to(device)
        with torch.no_grad():
            m_add0.readout_b.fill_(y_va_mean)
        dt0 = train_with_val_early_stop(m_add0, A_tr, y_tr, A_va, y_va_t, epochs=32, batch_size=256, lr=0.05, seed=sd, device=device)
        m_add_e2e = EndToEndAdditiveMPRA(pfms, trainable_pwm=True).to(device)
        m_add_e2e.head.load_state_dict(m_add0.state_dict())
        dt1 = train_with_val_early_stop(
            m_add_e2e, X_tr, y_tr, X_va_dna, y_va_t,
            epochs=10, batch_size=256, lr=8e-3, weight_decay=1e-4,
            anchor_fn=lambda: 0.5 * m_add_e2e.scanner.pwm_anchor_loss(),
            seed=sd, device=device,
        )
        pr = _predict_batched(m_add_e2e, X_te_dna, device=device)
        abl_recs["pwm_additive_anchored"] = dict(
            params=count_trainable_params(m_add_e2e), train_s=round(dt0 + dt1, 2), **compute_metrics(te_y, pr),
        )

        # B. pwm_boltz_shuffled_3d_anchored (exact same permuted footprints + anchored PWM & body6 fine-tune)
        perm_fp = np.random.default_rng(777 + sd).permutation(K)
        while np.any(perm_fp == np.arange(K)):
            perm_fp = np.roll(perm_fp, 1)
        fps_shuf = [fps[i] for i in perm_fp]
        m_bs0 = BoltzmannFootprintCooccupancyNet(K, half_window=hw, init_footprints=fps_shuf, use_opp_bb_clamping=True, seed=sd).to(device)
        m_bs0.set_footprint_grad(False)
        with torch.no_grad():
            m_bs0.readout_w.zero_()
            m_bs0.readout_b.fill_(y_va_mean)
        dt0 = train_with_val_early_stop(
            m_bs0, A_tr, y_tr, A_va, y_va_t, epochs=26, batch_size=256, lr=0.04, returns_tuple=True, seed=sd, device=device,
        )
        m_bs_e2e = EndToEndBoltzmannMPRA(pfms, fps_shuf, half_window=hw, use_opp_bb=True, trainable_pwm=True, seed=sd).to(device)
        m_bs_e2e.boltz.load_state_dict(m_bs0.state_dict())
        m_bs_e2e.boltz.set_footprint_grad("body_only")
        dt1 = train_with_val_early_stop(
            m_bs_e2e, X_tr, y_tr, X_va_dna, y_va_t,
            epochs=10, batch_size=256, lr=8e-3, weight_decay=1e-4,
            anchor_fn=lambda: 2.0 * m_bs_e2e.boltz.prior_anchor_loss("body_only") + 0.5 * m_bs_e2e.scanner.pwm_anchor_loss(),
            seed=sd, device=device,
        )
        pr = _predict_batched(m_bs_e2e, X_te_dna, device=device)
        abl_recs["pwm_boltz_shuffled_3d_anchored"] = dict(
            params=count_trainable_params(m_bs_e2e), train_s=round(dt0 + dt1, 2), **compute_metrics(te_y, pr),
        )

        # C. pwm_boltz_v03_paircoop_anchored (true PFMC2 v0.3 + rank-R bilinear pair-conditioned 3D coop)
        m_pc0 = BoltzmannFootprintCooccupancyNet(
            K, half_window=hw, init_footprints=fps, use_opp_bb_clamping=True, pair_coop_rank=pair_rank, seed=sd,
        ).to(device)
        m_pc0.set_footprint_grad(False)
        with torch.no_grad():
            m_pc0.readout_w.zero_()
            m_pc0.readout_b.fill_(y_va_mean)
        dt0 = train_with_val_early_stop(
            m_pc0, A_tr, y_tr, A_va, y_va_t, epochs=26, batch_size=256, lr=0.04,
            returns_tuple=True, anchor_fn=lambda: 0.05 * m_pc0.pair_coop_reg(), seed=sd, device=device,
        )
        m_pc_e2e = EndToEndPairCoopBoltzmannMPRA(
            pfms, fps, half_window=hw, pair_coop_rank=pair_rank, trainable_pwm=True, seed=sd,
        ).to(device)
        m_pc_e2e.boltz.load_state_dict(m_pc0.state_dict())
        m_pc_e2e.boltz.set_footprint_grad("body_only")
        dt1 = train_with_val_early_stop(
            m_pc_e2e, X_tr, y_tr, X_va_dna, y_va_t,
            epochs=10, batch_size=256, lr=8e-3, weight_decay=1e-4,
            anchor_fn=lambda: (
                2.0 * m_pc_e2e.boltz.prior_anchor_loss("body_only")
                + 0.5 * m_pc_e2e.scanner.pwm_anchor_loss()
                + 0.05 * m_pc_e2e.boltz.pair_coop_reg()
            ),
            seed=sd, device=device,
        )
        pr = _predict_batched(m_pc_e2e, X_te_dna, device=device)
        abl_recs["pwm_boltz_v03_paircoop_anchored"] = dict(
            params=count_trainable_params(m_pc_e2e), train_s=round(dt0 + dt1, 2), **compute_metrics(te_y, pr),
        )

        mats = m_pc_e2e.boltz.pair_interaction_matrices()
        pair_top = dict(
            seed=sd,
            M_bb=_top_pairs(mats["M_bb"], tfs, k=5),
            M_opp=_top_pairs(mats["M_opp"], tfs, k=5),
        )
        pair_summaries.append(pair_top)

        afile.parent.mkdir(parents=True, exist_ok=True)
        afile.write_text(json.dumps(dict(models=abl_recs, pair_coop_top=pair_top), indent=2))

        for mname, rec in abl_recs.items():
            grid[mname].append(rec)
            param_counts[mname] = rec["params"]

        print(
            f"  {cell_name} N={n_train} seed={sd}: "
            f"add_anc={abl_recs['pwm_additive_anchored']['pearson_r']:.4f} | "
            f"shuf3d_anc={abl_recs['pwm_boltz_shuffled_3d_anchored']['pearson_r']:.4f} | "
            f"v03_anc={base_models['pwm_boltz_v03_anchored']['pearson_r']:.4f} | "
            f"paircoop_anc={abl_recs['pwm_boltz_v03_paircoop_anchored']['pearson_r']:.4f}",
            flush=True,
        )

    order = [
        "pwm_additive",
        "pwm_boltz_v03_frozen",
        "pwm_boltz_shuffled_3d",
        "pwm_additive_anchored",
        "pwm_boltz_shuffled_3d_anchored",
        "pwm_boltz_v03_anchored",
        "pwm_boltz_v03_paircoop_anchored",
        "denovo_res_cnn",
    ]
    summary = {}
    for mname in order:
        sub = grid[mname]
        summary[mname] = dict(
            params=param_counts[mname],
            pearson_mean=round(float(np.mean([x["pearson_r"] for x in sub])), 4),
            pearson_std=round(float(np.std([x["pearson_r"] for x in sub])), 4),
            spearman_mean=round(float(np.mean([x["spearman_rho"] for x in sub])), 4),
            r2_mean=round(float(np.mean([x["r2"] for x in sub])), 4),
            r2_std=round(float(np.std([x["r2"] for x in sub])), 4),
            rmse_mean=round(float(np.mean([x["rmse"] for x in sub])), 4),
            top5_rmse_mean=round(float(np.mean([x["top5_rmse"] for x in sub])), 4),
            cat_gt1_mean=round(float(np.mean([x["catastrophic_gt1_rate"] for x in sub])), 4),
            train_s_mean=round(float(np.mean([x["train_s"] for x in sub])), 2),
            per_seed_r=[x["pearson_r"] for x in sub],
        )
    return dict(cell=cell_name, n_train=n_train, summary=summary, pair_coop_top=pair_summaries)


def write_ablation_report(out_dir, payload):
    lines = [
        "# Controlled End-to-End Ablation Trial: PWM Adaptation vs Generic Boltzmann vs True 3D vs Rank-4 Pair Cooperativity",
        "",
        f"- **Exact split parity with [results.md](results.md):** `HepG2` & `K562` (`Agarwal et al. 2025`, `rev == 0`, `200 bp` stripped CREs, chromosome-disjoint `fold 10` `N_test = 4,000`, `N_train = {payload['n_train']}`, seeds `{payload['seeds']}`, `K = {payload['n_tfs']}` TFs).",
        "- **What each new control isolates:**",
        "  - `pwm_additive_anchored` (`3,179` params): prior-anchored PWM fine-tuning **with zero 3D layer**.",
        "  - `pwm_boltz_shuffled_3d_anchored` (`3,359` params): prior-anchored PWM + body fine-tuning with **permuted 3D footprints** (generic spatial competition only).",
        "  - `pwm_boltz_v03_anchored` (`3,359` params): true `.pfmc2` v0.3 3D footprints + global synergy scalars.",
        f"  - `pwm_boltz_v03_paircoop_anchored` (`rank = {payload['pair_rank']}`): true `.pfmc2` v0.3 + `O(R·L)` RC-invariant symmetric rank-`{payload['pair_rank']}` bilinear pair-conditioned cooperativity (`M_opp`, `M_bb`).",
        "",
    ]
    for cres in payload["cells"]:
        cname = cres["cell"]
        lines.append(f"## {cname} (`N_train = {cres['n_train']}`, `fold 10` `N_test = 4,000`, 3-seed mean ± std)")
        lines.append("")
        lines.append("| Model | Params | Pearson `r` | Per-seed `r` | Spearman `ρ` | `R²` | Top-5% RMSE | CatErr `>1` |")
        lines.append("|---|---:|---:|---|---:|---:|---:|---:|")
        for mname, s in cres["summary"].items():
            psr = ", ".join(f"`{v:.3f}`" for v in s["per_seed_r"])
            lines.append(
                f"| `{mname}` | `{s['params']:,}` | **`{s['pearson_mean']:.4f} ± {s['pearson_std']:.4f}`** | {psr} | "
                f"`{s['spearman_mean']:.4f}` | `{s['r2_mean']:+.4f} ± {s['r2_std']:.4f}` | "
                f"`{s['top5_rmse_mean']:.3f}` | `{100.0*s['cat_gt1_mean']:.1f}%` |"
            )
        lines.append("")
        s = cres["summary"]
        d_pwm = s["pwm_additive_anchored"]["pearson_mean"] - s["pwm_additive"]["pearson_mean"]
        d_boltz = s["pwm_boltz_shuffled_3d_anchored"]["pearson_mean"] - s["pwm_additive_anchored"]["pearson_mean"]
        d_true3d = s["pwm_boltz_v03_anchored"]["pearson_mean"] - s["pwm_boltz_shuffled_3d_anchored"]["pearson_mean"]
        d_pair = s["pwm_boltz_v03_paircoop_anchored"]["pearson_mean"] - s["pwm_boltz_v03_anchored"]["pearson_mean"]
        lines.extend([
            f"**Incremental Pearson `r` decomposition on {cname} (`N = {cres['n_train']}`):**",
            f"- Prior-anchored PWM fine-tuning alone (`pwm_additive_anchored - pwm_additive`): **`{d_pwm:+.4f}`**",
            f"- Generic Boltzmann competition (`shuffled_3d_anchored - additive_anchored`): **`{d_boltz:+.4f}`**",
            f"- True TF-specific `.pfmc2` v0.3 geometry (`v03_anchored - shuffled_3d_anchored`): **`{d_true3d:+.4f}`**",
            f"- Rank-`{payload['pair_rank']}` pair-conditioned cooperativity (`paircoop_anchored - v03_anchored`): **`{d_pair:+.4f}`**",
            "",
        ])
        if cres["pair_coop_top"]:
            lines.append(f"### Top Learned Opposite-Strand BB & Opposite-Groove TF Pairs (`{cname}`, `rank = {payload['pair_rank']}`)")
            lines.append("")
            for pt in cres["pair_coop_top"]:
                bb_p = ", ".join(f"`{n} ({v:+.3f})`" for n, v in pt["M_bb"]["top_pos"][:3])
                bb_n = ", ".join(f"`{n} ({v:+.3f})`" for n, v in pt["M_bb"]["top_neg"][:3])
                op_p = ", ".join(f"`{n} ({v:+.3f})`" for n, v in pt["M_opp"]["top_pos"][:3])
                lines.append(f"- **Seed {pt['seed']}:** `M_bb (+)` {bb_p} | `M_bb (-)` {bb_n} | `M_opp (+)` {op_p}")
            lines.append("")

    (out_dir / "ablation_results.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--atlas", type=Path, default=Path("atlas_v03"))
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--base-cache", type=Path, required=True)
    ap.add_argument("--ablation-cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("lentimpra_pilot"))
    ap.add_argument("--cells", nargs="+", default=["HepG2", "K562"])
    ap.add_argument("--n-train", type=int, default=5000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    ap.add_argument("--pair-rank", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="auto", help="Torch device: auto | cuda | cpu")
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.set_num_threads(args.threads)
    t0 = time.monotonic()
    tfs, fps, pfms, _ = load_panel_36(args.atlas)
    cell_results = []
    for cell in args.cells:
        res = run_cell_ablation(
            cell,
            args.data_dir / f"{cell}_averaged.tsv",
            tfs, fps, pfms,
            n_train=args.n_train,
            seeds=args.seeds,
            base_cache_dir=args.base_cache,
            ablation_cache_dir=args.ablation_cache,
            pair_rank=args.pair_rank,
            device=device,
        )
        cell_results.append(res)

    payload = dict(
        elapsed_s=round(time.monotonic() - t0, 2),
        n_tfs=len(tfs),
        n_train=args.n_train,
        seeds=list(args.seeds),
        pair_rank=args.pair_rank,
        cells=cell_results,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ablation_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    write_ablation_report(args.out, payload)
    print(f"\nSaved ablation results to {args.out}/ablation_results.md in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
