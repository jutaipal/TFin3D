#!/usr/bin/env python3
"""Real human enhancer quantitative expression benchmark (Agarwal et al. 2025 Nature lentiMPRA).

Tests our core scientific hypothesis on real cell-based quantitative measurements (HepG2 & K562
200-bp genomic CREs, chromosome-disjoint folds, zero RC duplication):
  Does combining *in vitro* priors (HT-SELEX PWMs + 3D PFMC2 v0.3 structural footprints with
  opposite-groove & opposite-strand phosphate clamping) with end-to-end cell-based learning
  improve prediction, rare high-activity enhancer accuracy, and sample efficiency over additive
  PWM, shuffled-3D, unconstrained hybrid CNN, and end-to-end de novo ResCNN baselines?

Data source:
  Agarwal et al., Nature 2025 (via https://github.com/autosome-ru/human_legnet):
  - HepG2_averaged.tsv & K562_averaged.tsv (rev == 0 unique genomic loci only)
  - Constant 15-bp 5'/3' vector adaptors stripped -> exact 200-bp genomic CRE (`seq[15:215]`)
  - Strict chromosome-disjoint splits: train pool = folds 1..8, val = fold 9, test = fold 10.
"""
import argparse
import csv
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
import torch.nn.functional as F

from game_adapter import TorchSeq2ExprPredictor, verify_native_vs_http
from pilot_seq2expr_cnn import RawDNAPWMScanner, _read_pfmc2_pfm, encode_dna_onehot
from scan_cooccupancy import discover_atlas_entries
from torch_footprint import BoltzmannFootprintCooccupancyNet
from footprint import read_pfmc2_footprint

# 36 structurally & functionally diverse human TFs spanning major families in atlas_v03
# (chosen purely by family coverage / availability prior to touching any lentiMPRA labels)
HUMAN_PANEL_36 = [
    "HNF4A", "HNF1A", "FOXK1", "FOXO1", "CEBPB", "RXRA", "NR3C1", "VDR", "ESR2", "RARA",
    "JUN", "CREB1", "ATF2", "MAFG", "ELK1", "ERG", "FLI1", "ETS1", "SPI1", "ELF3", "EHF",
    "GATA2", "KLF4", "EGR1", "YY1", "CTCF", "IRF4", "NFATC3", "PBX1", "POU2F1", "POU5F1",
    "SOX4", "MAX", "ARNT", "TBX3", "EBF1",
]


def load_panel_36(atlas_dir):
    atlas_map = discover_atlas_entries(atlas_dir)
    tfs, fps, pfms, paths = [], [], [], []
    for tf in HUMAN_PANEL_36:
        if tf not in atlas_map:
            raise FileNotFoundError(f"Panel TF {tf} missing from {atlas_dir}")
        p = atlas_map[tf]
        tfs.append(tf)
        fps.append(read_pfmc2_footprint(p))
        pfms.append(_read_pfmc2_pfm(p))
        paths.append(p)
    return tfs, fps, pfms, paths


def load_lentimpra_splits(tsv_path, *, max_train_pool=20000, n_val=2000, n_test=4000, seed=0):
    """Load unique `rev==0` 200-bp genomic CREs (adaptors stripped) with strict chromosome-disjoint folds."""
    tr_seqs, tr_ys = [], []
    va_seqs, va_ys = [], []
    te_seqs, te_ys = [], []
    valid_bases = set("ACGT")

    with open(tsv_path) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if str(row.get("rev", "0")).strip() != "0":
                continue
            seq_full = row["seq"].strip().upper()
            if len(seq_full) != 230:
                continue
            core = seq_full[15:215]
            if any(c not in valid_bases for c in core):
                continue
            y = float(row["mean_value"])
            fold = int(row["fold"])
            if fold == 10:
                te_seqs.append(core); te_ys.append(y)
            elif fold == 9:
                va_seqs.append(core); va_ys.append(y)
            else:
                tr_seqs.append(core); tr_ys.append(y)

    rng = np.random.default_rng(seed)

    def _sub(seqs, ys, n_cap):
        idx = np.arange(len(seqs))
        if len(idx) > n_cap:
            idx = rng.choice(idx, size=n_cap, replace=False)
            idx.sort()
        return [seqs[i] for i in idx], np.asarray([ys[i] for i in idx], dtype=np.float32)

    tr_s, tr_y = _sub(tr_seqs, tr_ys, max_train_pool)
    va_s, va_y = _sub(va_seqs, va_ys, n_val)
    te_s, te_y = _sub(te_seqs, te_ys, n_test)
    return (tr_s, tr_y), (va_s, va_y), (te_s, te_y), dict(
        total_unique_rev0=len(tr_seqs) + len(va_seqs) + len(te_seqs),
        train_pool_total=len(tr_seqs),
        val_fold9_total=len(va_seqs),
        test_fold10_total=len(te_seqs),
    )


class AdditiveOccHead(nn.Module):
    """Additive PWM occupancy readout from precomputed `a_raw` [B, 2K, L] (zero 3D interactions)."""

    def __init__(self, K):
        super().__init__()
        self.K = int(K)
        self.aff_scale = nn.Parameter(torch.ones(K))
        self.aff_bias = nn.Parameter(torch.zeros(K))
        self.readout_w = nn.Parameter(torch.zeros(K))
        self.readout_b = nn.Parameter(torch.tensor(0.0))

    def forward(self, a_raw):
        K = self.K
        sc = torch.cat([self.aff_scale, self.aff_scale])[None, :, None]
        bi = torch.cat([self.aff_bias, self.aff_bias])[None, :, None]
        occ = torch.sigmoid(sc * a_raw + bi)
        occ_tf = occ[:, :K, :].sum(dim=-1) + occ[:, K:, :].sum(dim=-1)
        return occ_tf @ self.readout_w + self.readout_b


class UnconstrainedPWMHead(nn.Module):
    """RC-averaged unconstrained 2-layer 1D ConvNet on PWM occupancies `a_raw` [B, 2K, L]."""

    def __init__(self, K, hidden=32, k_len=15, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.K = int(K)
        self.aff_scale = nn.Parameter(torch.ones(K))
        self.aff_bias = nn.Parameter(torch.zeros(K))
        self.conv1 = nn.Conv1d(2 * K, hidden, kernel_size=k_len, padding=k_len // 2)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=7, padding=3)
        self.head = nn.Linear(2 * hidden, 1)

    def _run(self, occ):
        h = F.gelu(self.conv1(occ))
        h = F.gelu(self.conv2(h))
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return self.head(pooled).squeeze(-1)

    def forward(self, a_raw):
        K = self.K
        sc = torch.cat([self.aff_scale, self.aff_scale])[None, :, None]
        bi = torch.cat([self.aff_bias, self.aff_bias])[None, :, None]
        occ = torch.sigmoid(sc * a_raw + bi)
        occ_rc = torch.cat([torch.flip(occ[:, K:, :], [2]), torch.flip(occ[:, :K, :], [2])], dim=1)
        return 0.5 * (self._run(occ) + self._run(occ_rc))


class DeNovoResCNN(nn.Module):
    """Compact LegNet-style RC-invariant multi-scale residual 1D CNN on raw DNA [B, 4, L]."""

    def __init__(self, channels=48, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.stem = nn.Sequential(
            nn.Conv1d(4, channels, kernel_size=11, padding=5),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.b1 = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=9, padding=4),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Conv1d(channels, channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(channels),
        )
        self.b2 = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=7, padding=3),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * channels, channels),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(channels, 1),
        )

    def _run(self, x):
        h = self.stem(x)
        h = F.silu(h + self.b1(h))
        h = F.silu(h + self.b2(h))
        p = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return self.head(p).squeeze(-1)

    def forward(self, x):
        x_rc = torch.flip(x, dims=[-2, -1])
        return 0.5 * (self._run(x) + self._run(x_rc))


class EndToEndBoltzmannMPRA(nn.Module):
    """Raw DNA [B, 4, L] -> RawDNAPWMScanner -> BoltzmannFootprintCooccupancyNet -> activity."""

    def __init__(self, pfms, fps, *, half_window=8, use_opp_bb=True, trainable_pwm=True, seed=0):
        super().__init__()
        self.scanner = RawDNAPWMScanner(pfms, trainable=trainable_pwm)
        self.boltz = BoltzmannFootprintCooccupancyNet(
            len(pfms),
            half_window=half_window,
            init_footprints=fps,
            use_opp_bb_clamping=use_opp_bb,
            seed=seed,
        )
        with torch.no_grad():
            self.boltz.readout_w.zero_()

    def forward(self, x):
        a_raw = self.scanner(x)
        yh, _ = self.boltz(a_raw)
        return yh


def count_trainable_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def compute_metrics(y_true, y_pred):
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    err = yp - yt
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1.0 - ss_res / max(1e-12, ss_tot)
    if np.std(yp) < 1e-12:
        pearson_r = 0.0
        spearman_r = 0.0
    else:
        pearson_r = float(np.corrcoef(yt, yp)[0, 1])
        rt = np.argsort(np.argsort(yt)).astype(np.float64)
        rp = np.argsort(np.argsort(yp)).astype(np.float64)
        spearman_r = float(np.corrcoef(rt, rp)[0, 1])
    # Top 5% high-activity enhancers & catastrophic error rate (|err| > 1.0 log2 unit)
    q95 = float(np.quantile(yt, 0.95))
    top5 = yt >= q95
    top5_rmse = float(np.sqrt(np.mean((yp[top5] - yt[top5]) ** 2)))
    cat_rate = float(np.mean(np.abs(err) > 1.0))
    return dict(
        pearson_r=round(pearson_r, 4),
        spearman_rho=round(spearman_r, 4),
        r2=round(r2, 4),
        rmse=round(rmse, 4),
        top5_rmse=round(top5_rmse, 4),
        catastrophic_gt1_rate=round(cat_rate, 4),
    )


def _predict_batched(model, X_t, *, batch_size=512, returns_tuple=False, device=None):
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_t), batch_size):
            xb = X_t[i : i + batch_size].to(device=device, dtype=torch.float32)
            out = model(xb)
            if returns_tuple:
                out = out[0]
            preds.append(out.detach().cpu().numpy())
    return np.concatenate(preds, axis=0)


def train_with_val_early_stop(
    model,
    X_tr,
    y_tr,
    X_va,
    y_va,
    *,
    epochs=28,
    batch_size=256,
    lr=2e-2,
    weight_decay=1e-4,
    returns_tuple=False,
    anchor_fn=None,
    seed=0,
    device=None,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if device is None:
        device = next(model.parameters()).device
    else:
        device = torch.device(device)
        model.to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    N = len(X_tr)
    best_va = float("inf")
    best_state = None
    y_va_np = y_va.detach().cpu().numpy()
    t0 = time.monotonic()

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(N)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            xb = X_tr[idx].to(device=device, dtype=torch.float32)
            yb = y_tr[idx].to(device=device, dtype=torch.float32)
            opt.zero_grad()
            out = model(xb)
            yh = out[0] if returns_tuple else out
            loss = F.mse_loss(yh, yb)
            if anchor_fn is not None:
                loss = loss + anchor_fn() / max(1, N)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            va_pred = _predict_batched(model, X_va, returns_tuple=returns_tuple, device=device)
            va_mse = float(np.mean((va_pred - y_va_np) ** 2))
            if va_mse < best_va:
                best_va = va_mse
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return round(time.monotonic() - t0, 2)


def run_cell_type(cell_name, tsv_path, tfs, fps, pfms, *, n_trains, seeds, fold_cache_dir, device="cpu"):
    device = torch.device(device)
    print(f"\n================ {cell_name} lentiMPRA (Agarwal et al. 2025) [device={device}] ================", flush=True)
    (tr_seqs, tr_y), (va_seqs, va_y), (te_seqs, te_y), split_info = load_lentimpra_splits(
        tsv_path, max_train_pool=max(20000, max(n_trains) + 4000), n_val=2000, n_test=4000, seed=42,
    )
    print(f"Loaded {cell_name}: {split_info} | y_test mean={te_y.mean():.3f}, std={te_y.std():.3f}", flush=True)

    # Encode raw 200-bp DNA once
    X_tr_dna = torch.from_numpy(encode_dna_onehot(tr_seqs).astype(np.float32))
    X_va_dna = torch.from_numpy(encode_dna_onehot(va_seqs).astype(np.float32))
    X_te_dna = torch.from_numpy(encode_dna_onehot(te_seqs).astype(np.float32))
    y_tr_all = torch.from_numpy(tr_y)
    y_va_t = torch.from_numpy(va_y)

    # Precompute frozen HT-SELEX PWM scans once for fast head training
    scanner_frozen = RawDNAPWMScanner(pfms, trainable=False).to(device)
    t_sc = time.monotonic()
    with torch.no_grad():
        A_tr_all = torch.cat([scanner_frozen(X_tr_dna[i : i + 512].to(device)).cpu() for i in range(0, len(X_tr_dna), 512)], dim=0)
        A_va = torch.cat([scanner_frozen(X_va_dna[i : i + 512].to(device)).cpu() for i in range(0, len(X_va_dna), 512)], dim=0)
        A_te = torch.cat([scanner_frozen(X_te_dna[i : i + 512].to(device)).cpu() for i in range(0, len(X_te_dna), 512)], dim=0)
    print(f"Precomputed frozen 36-TF HT-SELEX PWM scans in {time.monotonic()-t_sc:.1f}s (shape={tuple(A_te.shape)})", flush=True)

    K = len(pfms)
    hw = 8
    y_va_mean = float(va_y.mean())
    results_grid = defaultdict(lambda: defaultdict(list))
    learned_physics_log = []
    game_check = None
    param_counts = {}

    for n_tr in n_trains:
        for sd in seeds:
            cfile = (fold_cache_dir / f"{cell_name}_N{n_tr}_s{sd}.json") if fold_cache_dir is not None else None
            if cfile is not None and cfile.exists():
                cached = json.loads(cfile.read_text())
                for mname, rec in cached["models"].items():
                    results_grid[n_tr][mname].append(rec)
                    param_counts[mname] = rec["params"]
                if cached.get("learned_physics") and cached["learned_physics"].get("n_train") == max(n_trains):
                    learned_physics_log.append(cached["learned_physics"])
                if cached.get("game_check"):
                    game_check = cached["game_check"]
                print(f"  [cache] {cell_name} N={n_tr} seed={sd} loaded", flush=True)
                continue

            rng_sub = np.random.default_rng(1000 * sd + n_tr)
            sub_idx = rng_sub.choice(len(tr_seqs), size=n_tr, replace=False)
            A_tr = A_tr_all[sub_idx]
            X_tr = X_tr_dna[sub_idx]
            y_tr = y_tr_all[sub_idx]

            run_recs = {}
            lphys = None
            gchk_local = None

            # 1. pwm_additive (in vitro PWMs only, zero 3D interaction)
            m_add = AdditiveOccHead(K).to(device)
            with torch.no_grad():
                m_add.readout_b.fill_(y_va_mean)
            dt = train_with_val_early_stop(m_add, A_tr, y_tr, A_va, y_va_t, epochs=32, batch_size=256, lr=0.05, seed=sd, device=device)
            pr = _predict_batched(m_add, A_te, device=device)
            run_recs["pwm_additive"] = dict(params=count_trainable_params(m_add), train_s=dt, **compute_metrics(te_y, pr))

            # 2. pwm_boltz_v03_frozen (in vitro PWMs + frozen PFMC2 v0.3 3D + opp-BB clamping)
            m_bf = BoltzmannFootprintCooccupancyNet(K, half_window=hw, init_footprints=fps, use_opp_bb_clamping=True, seed=sd).to(device)
            m_bf.set_footprint_grad(False)
            with torch.no_grad():
                m_bf.readout_w.zero_()
                m_bf.readout_b.fill_(y_va_mean)
            dt = train_with_val_early_stop(
                m_bf, A_tr, y_tr, A_va, y_va_t, epochs=26, batch_size=256, lr=0.04, returns_tuple=True, seed=sd, device=device,
            )
            pr = _predict_batched(m_bf, A_te, returns_tuple=True, device=device)
            run_recs["pwm_boltz_v03_frozen"] = dict(params=count_trainable_params(m_bf), train_s=dt, **compute_metrics(te_y, pr))
            lc = F.softplus(m_bf.raw_clash).detach().cpu().numpy()
            top_w = sorted(zip(tfs, m_bf.readout_w.detach().cpu().numpy().tolist()), key=lambda z: -abs(z[1]))[:6]
            lphys = dict(
                cell=cell_name, n_train=n_tr, seed=sd,
                lam_maj=round(float(lc[0]), 3), lam_min=round(float(lc[1]), 3),
                lam_bb=round(float(lc[2]), 3), lam_body=round(float(lc[3]), 3),
                w_opp_boost=round(float(m_bf.w_opp_boost.detach().cpu()), 3),
                w_syn_opp=round(float(m_bf.w_syn_opp.detach().cpu()), 3),
                w_bb_boost=round(float(m_bf.w_bb_boost.detach().cpu()), 3),
                w_syn_bb=round(float(m_bf.w_syn_bb.detach().cpu()), 3),
                top_tf_weights=[(t, round(w, 3)) for t, w in top_w],
            )

            # 3. pwm_boltz_shuffled_3d (negative control: permuted 3D footprints across TFs)
            perm_fp = np.random.default_rng(777 + sd).permutation(K)
            while np.any(perm_fp == np.arange(K)):
                perm_fp = np.roll(perm_fp, 1)
            fps_shuf = [fps[i] for i in perm_fp]
            m_bs = BoltzmannFootprintCooccupancyNet(K, half_window=hw, init_footprints=fps_shuf, use_opp_bb_clamping=True, seed=sd).to(device)
            m_bs.set_footprint_grad(False)
            with torch.no_grad():
                m_bs.readout_w.zero_()
                m_bs.readout_b.fill_(y_va_mean)
            dt = train_with_val_early_stop(
                m_bs, A_tr, y_tr, A_va, y_va_t, epochs=26, batch_size=256, lr=0.04, returns_tuple=True, seed=sd, device=device,
            )
            pr = _predict_batched(m_bs, A_te, returns_tuple=True, device=device)
            run_recs["pwm_boltz_shuffled_3d"] = dict(params=count_trainable_params(m_bs), train_s=dt, **compute_metrics(te_y, pr))

            # 4. pwm_boltz_v03_anchored (end-to-end joint PWM + body6 prior-anchored fine-tuning!)
            m_e2e = EndToEndBoltzmannMPRA(pfms, fps, half_window=hw, use_opp_bb=True, trainable_pwm=True, seed=sd).to(device)
            m_e2e.boltz.load_state_dict(m_bf.state_dict())
            m_e2e.boltz.set_footprint_grad("body_only")
            m_e2e.scanner.W_pwm.requires_grad_(True)
            m_e2e.scanner.b_pwm.requires_grad_(True)
            dt_ft = train_with_val_early_stop(
                m_e2e, X_tr, y_tr, X_va_dna, y_va_t,
                epochs=10, batch_size=256, lr=8e-3, weight_decay=1e-4,
                anchor_fn=lambda: 2.0 * m_e2e.boltz.prior_anchor_loss("body_only") + 0.5 * m_e2e.scanner.pwm_anchor_loss(),
                seed=sd, device=device,
            )
            pr = _predict_batched(m_e2e, X_te_dna, device=device)
            run_recs["pwm_boltz_v03_anchored"] = dict(
                params=count_trainable_params(m_e2e), train_s=round(run_recs["pwm_boltz_v03_frozen"]["train_s"] + dt_ft, 2),
                **compute_metrics(te_y, pr),
            )

            # GAME Native vs Local HTTP equivalence check on the real HepG2 test set (once, seed 11, max N)
            if cell_name == "HepG2" and n_tr == max(n_trains) and sd == seeds[0]:
                pred_wrap = TorchSeq2ExprPredictor(m_e2e, model_name="tfin3d_boltz_hepg2_anchored", device=device)
                te_400 = te_seqs[:400]
                gc_out = verify_native_vs_http(pred_wrap, te_400, batch_size=64, atol=1e-5)
                gchk_local = dict(
                    cell="HepG2", n_seqs=400, seq_len=200, batch_size=64,
                    max_abs_diff=float(gc_out["max_abs_diff"]),
                    native_ms=round(float(gc_out["native_ms"]), 2),
                    native_seqs_per_s=round(float(gc_out["native_seqs_per_s"]), 1),
                    http_ms=round(float(gc_out["http_ms"]), 2),
                    http_seqs_per_s=round(float(gc_out["http_seqs_per_s"]), 1),
                    http_overhead_ratio=round(float(gc_out["http_overhead_ratio"]), 2),
                )
                game_check = gchk_local

            # 5. pwm_unconstrained_cnn (in vitro PWMs + unconstrained RC-averaged ConvNet)
            m_ucnn = UnconstrainedPWMHead(K, hidden=32, k_len=15, seed=sd).to(device)
            dt = train_with_val_early_stop(m_ucnn, A_tr, y_tr, A_va, y_va_t, epochs=22, batch_size=256, lr=3e-3, weight_decay=5e-4, seed=sd, device=device)
            pr = _predict_batched(m_ucnn, A_te, device=device)
            run_recs["pwm_unconstrained_cnn"] = dict(params=count_trainable_params(m_ucnn), train_s=dt, **compute_metrics(te_y, pr))

            # 6. denovo_res_cnn (end-to-end RC-invariant ResCNN from scratch on raw 200-bp DNA)
            m_dn = DeNovoResCNN(channels=48, seed=sd).to(device)
            dt = train_with_val_early_stop(m_dn, X_tr, y_tr, X_va_dna, y_va_t, epochs=22, batch_size=256, lr=2e-3, weight_decay=5e-4, seed=sd, device=device)
            pr = _predict_batched(m_dn, X_te_dna, device=device)
            run_recs["denovo_res_cnn"] = dict(params=count_trainable_params(m_dn), train_s=dt, **compute_metrics(te_y, pr))

            if cfile is not None:
                cfile.parent.mkdir(parents=True, exist_ok=True)
                cfile.write_text(json.dumps(dict(models=run_recs, learned_physics=lphys, game_check=gchk_local), indent=2))

            for mname, rec in run_recs.items():
                results_grid[n_tr][mname].append(rec)
                param_counts[mname] = rec["params"]
            if lphys is not None and n_tr == max(n_trains):
                learned_physics_log.append(lphys)
            print(
                f"  {cell_name} N={n_tr:4d} seed={sd}: "
                + " | ".join(f"{k}={run_recs[k]['pearson_r']:.3f}" for k in (
                    "pwm_additive", "pwm_boltz_v03_frozen", "pwm_boltz_shuffled_3d",
                    "pwm_boltz_v03_anchored", "pwm_unconstrained_cnn", "denovo_res_cnn",
                )),
                flush=True,
            )

    # Aggregate mean ± std across seeds
    summary = {}
    for n_tr in n_trains:
        summary[str(n_tr)] = {}
        for mname in (
            "pwm_additive", "pwm_boltz_v03_frozen", "pwm_boltz_shuffled_3d",
            "pwm_boltz_v03_anchored", "pwm_unconstrained_cnn", "denovo_res_cnn",
        ):
            sub = results_grid[n_tr][mname]
            summary[str(n_tr)][mname] = dict(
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
            )
    return dict(
        cell=cell_name,
        split_info=split_info,
        summary=summary,
        learned_physics=learned_physics_log,
        game_check=game_check,
    )


def write_report(out_dir, payload):
    lines = [
        "# Real Human Enhancer lentiMPRA Benchmark (Agarwal et al., Nature 2025)",
        "",
        "## Protocol & Leakage Controls",
        "- **Datasets:** Real human HepG2 and K562 lentiMPRA (`Agarwal et al. 2025`, `autosome-ru/human_legnet` `*_averaged.tsv`), filtered strictly to `rev == 0` (unique genomic loci, zero reverse-complement leakage) with constant 15-bp 5'/3' vector adaptors stripped (`200 bp` genomic CREs).",
        "- **Splits:** Exact pre-assigned **chromosome-disjoint folds** (`Train ⊆ folds 1..8`, `Val = fold 9` `N = 2,000` for early stopping, `Test = fold 10` `N = 4,000` fixed unseen-chromosome test set).",
        f"- **TF panel (`K = {payload['n_tfs']}` real human `.pfmc2` v0.3 TFs):** `{', '.join(payload['tfs'])}` (selected purely by family coverage prior to inspecting MPRA labels).",
        f"- **Sample-efficiency curve:** `N_train ∈ {payload['n_trains']}`, `{len(payload['seeds'])}` random subsampling seeds (`{payload['seeds']}`).",
        "",
    ]
    for cell_res in payload["cells"]:
        cname = cell_res["cell"]
        lines.append(f"## {cname} Unseen-Chromosome Test Results (`fold 10`, `N_test = 4,000`, mean ± std across {len(payload['seeds'])} seeds)")
        lines.append("")
        lines.append("| `N_train` | Model | Params | Pearson `r` | Spearman `ρ` | `R²` | Top-5% RMSE | CatErr `>1` | Train (s) |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for n_str, models in cell_res["summary"].items():
            for mname, s in models.items():
                lines.append(
                    f"| `{n_str}` | `{mname}` | `{s['params']:,}` | "
                    f"**`{s['pearson_mean']:.4f} ± {s['pearson_std']:.4f}`** | `{s['spearman_mean']:.4f}` | "
                    f"`{s['r2_mean']:+.4f} ± {s['r2_std']:.4f}` | `{s['top5_rmse_mean']:.3f}` | "
                    f"`{100.0*s['cat_gt1_mean']:.1f}%` | `{s['train_s_mean']:.1f}` |"
                )
        lines.append("")
        if cell_res["learned_physics"]:
            lines.append(f"### Learned 3D Physical Parameters on Real {cname} Activity (`pwm_boltz_v03_frozen`, `N = {max(payload['n_trains'])}`)")
            lines.append("")
            lines.append("| Seed | `λ_maj` | `λ_min` | `λ_bb` | `λ_body` | `w_opp_boost` | `w_syn_opp` | `w_bb_boost` | `w_syn_bb` | Top TF weights |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
            for lp in cell_res["learned_physics"]:
                tw = ", ".join(f"`{t}:{w:+.2f}`" for t, w in lp["top_tf_weights"])
                lines.append(
                    f"| {lp['seed']} | `{lp['lam_maj']:.3f}` | `{lp['lam_min']:.3f}` | `{lp['lam_bb']:.3f}` | `{lp['lam_body']:.3f}` | "
                    f"`{lp['w_opp_boost']:+.3f}` | `{lp['w_syn_opp']:+.3f}` | `{lp['w_bb_boost']:+.3f}` | `{lp['w_syn_bb']:+.3f}` | {tw} |"
                )
            lines.append("")

    gc = payload.get("game_check")
    if gc:
        lines.extend([
            "## GAME-Style Native vs Local HTTP Equivalence (`HepG2` unseen-chromosome test, `pwm_boltz_v03_anchored`)",
            f"- Evaluated on `N = {gc['n_seqs']}` real `200 bp` HepG2 CREs (`batch_size = {gc['batch_size']}`):",
            f"  - **`max |Native - Local HTTP| = {gc['max_abs_diff']:.2e}`**",
            f"  - Native in-process: **`{gc['native_ms']:.1f} ms`** (`{gc['native_seqs_per_s']:.1f} seqs/s`)",
            f"  - Local HTTP JSON API: **`{gc['http_ms']:.1f} ms`** (`{gc['http_seqs_per_s']:.1f} seqs/s`, `{gc['http_overhead_ratio']:.2f}×`)",
            "- *Scope note:* Verifies numerical equivalence across Native and localhost GAME-style HTTP transport adapters; does not claim external Apptainer GAME compliance.",
            "",
        ])
    (out_dir / "results.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--atlas", type=Path, default=Path("atlas_v03"))
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("lentimpra_pilot"))
    ap.add_argument("--fold-cache", type=Path, default=None)
    ap.add_argument("--cells", nargs="+", default=["HepG2", "K562"])
    ap.add_argument("--n-trains", type=int, nargs="+", default=[500, 2000, 8000])
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="auto", help="Torch device: auto | cuda | cpu")
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.set_num_threads(args.threads)
    t0 = time.monotonic()
    tfs, fps, pfms, _ = load_panel_36(args.atlas)

    cell_results = []
    game_check = None
    for cell in args.cells:
        tsv = args.data_dir / f"{cell}_averaged.tsv"
        res = run_cell_type(
            cell, tsv, tfs, fps, pfms,
            n_trains=args.n_trains, seeds=args.seeds, fold_cache_dir=args.fold_cache,
            device=device,
        )
        if res.get("game_check") is not None:
            game_check = res["game_check"]
        cell_results.append(res)

    payload = dict(
        elapsed_s=round(time.monotonic() - t0, 2),
        n_tfs=len(tfs),
        tfs=tfs,
        n_trains=list(args.n_trains),
        seeds=list(args.seeds),
        cells=cell_results,
        game_check=game_check,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "lentimpra_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    write_report(args.out, payload)
    print(f"\nSaved lentiMPRA results to {args.out}/results.md in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
