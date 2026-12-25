#!/usr/bin/env python3
"""End-to-end raw-DNA (`[B, 4, L]`) sequence-to-expression CNN pilot integrating
`BoltzmannFootprintCooccupancyNet` with real HT-SELEX PWMs and `.pfmc2` v0.3 footprints,
plus Native vs Local HTTP GAME-style predictor/evaluator equivalence verification.

Models compared (explicitly separating what each method sees):
  1. `denovo_dna_cnn`        : Raw DNA `[B, 4, L]` only (0 PWM priors, 0 3D footprint priors).
  2. `pwm_additive`          : Real HT-SELEX PWM scanner + additive linear readout (0 interaction priors).
  3. `pwm_unconstrained_cnn` : Real HT-SELEX PWM scanner + unconstrained 2-layer interaction CNN (0 3D priors).
  4. `pwm_boltzmann_frozen`  : Real HT-SELEX PWM scanner + frozen PFMC2 v0.3 `BoltzmannFootprintCooccupancyNet`.
  5. `pwm_boltzmann_anchored`: Real HT-SELEX PWM scanner + prior-anchored end-to-end fine-tuning of BOTH
                               3D footprint body geometry and PWM base weights from expression loss.

All models take the exact same raw 100-bp DNA sequences and are evaluated via the shared
`evaluate_seq2expr_predictions` evaluator on held-out UNSEEN TF pairs (zero TF-pair leakage).
"""
import argparse
import itertools
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from footprint import read_pfmc2_footprint, score_pair_cooccupancy
from game_adapter import (
    TorchSeq2ExprPredictor,
    encode_dna_onehot,
    evaluate_seq2expr_predictions,
    pfm_to_log_odds_kernel,
    predict_native,
    rc_dna,
    verify_native_vs_http,
)
from torch_footprint import BoltzmannFootprintCooccupancyNet

BASES = "ACGT"


DNA_PANEL_FILES = [
    ("SPI1",   "atlas_v03/tier1/SPI1_ID-0123/SPI1_8E3K.pfmc2"),
    ("CREB1",  "atlas_v03/tier1/CREB1_ID-3183/CREB1_5ZKO_mode01.pfmc2"),
    ("FOXK1",  "atlas_v03/tier1/FOXK1_ID-3396/FOXK1_8BZM_mode01.pfmc2"),
    ("ELK1",   "atlas_v03/tier1/ELK1_ID-0088/ELK1_1DUX_mode01.pfmc2"),
    ("HNF4A",  "atlas_v03/tier1/HNF4A_ID-0673/HNF4A_3CBB_mode01.pfmc2"),
    ("POU2F2", "atlas_v03/tier1/POU2F2_ID-3610/POU2F2_9DZM_mode02.pfmc2"),
    ("SOX18",  "atlas_v03/tier2/SOX18_ID-3415/SOX18_4Y60_t2.pfmc2"),
    ("TBX3",   "atlas_v03/tier1/TBX3_ID-1411/TBX3_1H6F_mode01.pfmc2"),
]


def _read_pfmc2_pfm(path):
    lines = Path(path).read_text().splitlines()[:4]
    return np.array([[float(x) for x in ln.split()] for ln in lines], dtype=np.float64)


def load_dna_panel(base_dir):
    """Load the 8 structurally diverse human TFs with both `.pfmc2` v0.3 footprints and real PFMs."""
    tfs, fps, pfms, paths = [], [], [], []
    for name, rel in DNA_PANEL_FILES:
        p = Path(base_dir) / rel
        if not p.exists():
            hits = sorted((Path(base_dir) / "atlas_v03").glob(f"tier*/{name}_*/{name}_*.pfmc2"))
            if not hits:
                raise FileNotFoundError(f"Could not find v0.3 PFMC2 for {name}")
            p = hits[0]
        tfs.append(name)
        fps.append(read_pfmc2_footprint(p))
        pfms.append(_read_pfmc2_pfm(p))
        paths.append(p)
    return tfs, fps, pfms, paths


def _pfm_probs(pfm, bg_floor=0.02):
    mat = np.asarray(pfm, dtype=np.float64)
    cs = np.maximum(mat.sum(axis=0, keepdims=True), 1e-9)
    return (1.0 - 4.0 * bg_floor) * (mat / cs) + bg_floor


def _oriented_probs(probs, strand):
    if strand == "+":
        return probs
    return probs[::-1, ::-1]


def _g_start(center, width, strand):
    """Exact 0-based DNA start matching `RawDNAPWMScanner` for both odd and even widths."""
    return center - (width // 2) if strand == "+" else center - ((width - 1) // 2)


def _score_site_on_dna(seq, lo_kernel, g_start, strand):
    w = lo_kernel.shape[1]
    sub = seq[g_start : g_start + w]
    if strand == "-":
        sub = rc_dna(sub)
    idx = {"A": 0, "C": 1, "G": 2, "T": 3}
    return float(sum(lo_kernel[idx[ch], j] for j, ch in enumerate(sub)))


def calibrate_pwm_thresholds(pfms, *, seq_len=100, n_null=400, seed=12345):
    """Calibrate per-motif binding thresholds from random-DNA null quantiles (width-fair FPR)."""
    rng = np.random.default_rng(seed)
    bg = ["".join(BASES[i] for i in rng.integers(0, 4, size=seq_len)) for _ in range(n_null)]
    x_bg = encode_dna_onehot(bg)
    lo_list, max_scores, thresholds, scales = [], [], [], []
    for pfm in pfms:
        lo = pfm_to_log_odds_kernel(pfm)
        w = lo.shape[1]
        max_s = float(np.max(lo, axis=0).sum())
        win = np.lib.stride_tricks.sliding_window_view(x_bg, w, axis=2)
        sc = np.einsum("nclw,cw->nl", win, lo)
        q999 = float(np.quantile(sc, 0.999))
        thresh = max(0.70 * max_s, q999 + 0.8)
        scale = 1.0 / max(0.55, 0.055 * max_s)
        lo_list.append(lo)
        max_scores.append(max_s)
        thresholds.append(thresh)
        scales.append(scale)
    return lo_list, max_scores, thresholds, scales


def _site_occupancy(score, thresh, scale):
    """Smooth physical binding occupancy from realized DNA PWM log2-odds score."""
    z = (score - thresh) * scale
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0))))


def _plant_site(seq_chars, probs, g_start, strand, rng, sharpness=2.2):
    p = _oriented_probs(probs, strand)
    w = p.shape[1]
    for j in range(w):
        col = np.power(np.clip(p[:, j], 1e-4, 1.0), sharpness)
        col /= col.sum()
        seq_chars[g_start + j] = BASES[int(rng.choice(4, p=col))]


def _plant_pair_compatible_dna(seq_chars, p1, g1, s1, p2, g2, s2, rng, sharpness=2.2):
    """Plant two motifs onto a single DNA sequence, sampling shared columns from their joint PFM."""
    op1 = _oriented_probs(p1, s1)
    op2 = _oriented_probs(p2, s2)
    w1, w2 = op1.shape[1], op2.shape[1]
    d1 = {g1 + j: op1[:, j] for j in range(w1)}
    d2 = {g2 + j: op2[:, j] for j in range(w2)}
    all_pos = sorted(set(d1.keys()) | set(d2.keys()))
    for pos in all_pos:
        if pos in d1 and pos in d2:
            q = d1[pos] * d2[pos]
            col = np.power(np.clip(q, 1e-6, 1.0), sharpness)
        elif pos in d1:
            col = np.power(np.clip(d1[pos], 1e-4, 1.0), sharpness)
        else:
            col = np.power(np.clip(d2[pos], 1e-4, 1.0), sharpness)
        col /= col.sum()
        seq_chars[pos] = BASES[int(rng.choice(4, p=col))]


def _sample_clean_bg(rng, seq_len, lo_list, thresholds):
    """Draw random uniform DNA with no accidental high-affinity phantom motif above threshold."""
    for _ in range(15):
        s = "".join(BASES[i] for i in rng.integers(0, 4, size=seq_len))
        x = encode_dna_onehot([s])[0]  # [4, L]
        clean = True
        for lo, thr in zip(lo_list, thresholds):
            w = lo.shape[1]
            win = np.lib.stride_tricks.sliding_window_view(x, w, axis=1)
            sc_f = np.einsum("clw,cw->l", win, lo)
            sc_r = np.einsum("clw,cw->l", win, lo[::-1, ::-1])
            if float(max(sc_f.max(), sc_r.max())) >= thr - 0.5:
                clean = False
                break
        if clean:
            return list(s)
    return list(s)


def simulate_raw_dna_dataset(
    fps,
    pfms,
    pair_list,
    n_samples,
    *,
    seq_len=100,
    noise_std=0.08,
    rare_opp_frac=0.10,
    seed=0,
):
    """Simulate raw 100-bp DNA sequences and expression driven by discrete 3D PFMC2 v0.3 physics.

    Regimes:
      - `decoy_only`       (10%): random background DNA + 1 weak mutated decoy site (~0 activity).
      - `single_site`      (15%): 1 real planted TF site (`y ~ p1`).
      - `well_separated`   (30%): 2 non-clashing compatible sites (`y ~ p1 + p2`).
      - `same_groove_clash`(35% - rare_opp_frac/2): 3D steric clash (`y ~ max(p1, p2)`).
      - `opp_groove_coop`  (rare_opp_frac): opposite-groove co-occupancy (`y ~ p1 + p2 + 0.9*p1*p2`).

    Simulator limitations (reported transparently):
      - Plants 0-2 motifs in uniform random 100-bp DNA (filtered for phantom background hits)
        without chromatin/nucleosome context.
      - Uses rigid-DNA discrete PFMC2 v0.3 `score_pair_cooccupancy` as ground-truth interaction oracle.
    """
    rng = np.random.default_rng(seed)
    K = len(fps)
    probs_list = [_pfm_probs(m) for m in pfms]
    lo_list, max_scores, thresholds, scales = calibrate_pwm_thresholds(pfms, seq_len=seq_len)

    # Pre-catalogue physically sequence-constructible (k1, k2, s1, s2, delta) offsets for each interaction regime
    regime_catalog = {"well_separated": [], "same_groove_clash": [], "opp_groove_coop": []}
    for k1, k2 in pair_list:
        for s1 in ("+", "-"):
            for s2 in ("+", "-"):
                for delta in range(-14, 15):
                    if k1 == k2 and s1 == s2 and delta == 0:
                        continue
                    c1, c2 = 50, 50 + delta
                    g1 = _g_start(c1, fps[k1]["width"], s1)
                    g2 = _g_start(c2, fps[k2]["width"], s2)
                    # Check whether a single DNA sequence can simultaneously bind both motifs at this offset
                    op1 = _oriented_probs(probs_list[k1], s1)
                    op2 = _oriented_probs(probs_list[k2], s2)
                    d1 = {g1 + j: op1[:, j] for j in range(op1.shape[1])}
                    d2 = {g2 + j: op2[:, j] for j in range(op2.shape[1])}
                    test_chars = ["A"] * seq_len
                    for pos in set(d1.keys()) | set(d2.keys()):
                        if pos in d1 and pos in d2:
                            q = d1[pos] * d2[pos]
                        elif pos in d1:
                            q = d1[pos]
                        else:
                            q = d2[pos]
                        test_chars[pos] = BASES[int(np.argmax(q))]
                    tseq = "".join(test_chars)
                    p1_max = _site_occupancy(_score_site_on_dna(tseq, lo_list[k1], g1, s1), thresholds[k1], scales[k1])
                    p2_max = _site_occupancy(_score_site_on_dna(tseq, lo_list[k2], g2, s2), thresholds[k2], scales[k2])
                    if p1_max < 0.55 or p2_max < 0.55:
                        continue
                    sc = score_pair_cooccupancy(fps[k1], float(g1), s1, fps[k2], float(g2), s2, mode="balanced")
                    if sc["is_clash"]:
                        regime_catalog["same_groove_clash"].append((k1, k2, s1, s2, delta))
                    elif sc["status"] == "opposite_groove_cooccupancy":
                        regime_catalog["opp_groove_coop"].append((k1, k2, s1, s2, delta))
                    else:
                        regime_catalog["well_separated"].append((k1, k2, s1, s2, delta))

    seqs, ys, regimes = [], [], []
    p_decoy = 0.10
    p_single = 0.15
    p_opp = float(rare_opp_frac) if regime_catalog["opp_groove_coop"] else 0.0
    p_clash = 0.35
    p_sep = max(0.05, 1.0 - p_decoy - p_single - p_opp - p_clash)
    reg_names = ["decoy_only", "single_site", "well_separated", "same_groove_clash", "opp_groove_coop"]
    reg_probs = np.array([p_decoy, p_single, p_sep, p_clash, p_opp], dtype=np.float64)
    reg_probs /= reg_probs.sum()

    for _ in range(n_samples):
        target_reg = str(rng.choice(reg_names, p=reg_probs))
        bg = _sample_clean_bg(rng, seq_len, lo_list, thresholds)

        if target_reg == "decoy_only":
            k1 = int(rng.integers(0, K))
            s1 = "+" if rng.random() < 0.5 else "-"
            c1 = int(rng.integers(20, seq_len - 20))
            g1 = _g_start(c1, fps[k1]["width"], s1)
            # Plant a weak mutated decoy (sharpness=0.8 + 3-4 random base mutations)
            _plant_site(bg, probs_list[k1], g1, s1, rng, sharpness=0.8)
            for mpos in rng.choice(fps[k1]["width"], size=min(4, max(2, fps[k1]["width"] // 3)), replace=False):
                bg[g1 + int(mpos)] = BASES[int(rng.integers(0, 4))]
            seq = "".join(bg)
            sc1 = _score_site_on_dna(seq, lo_list[k1], g1, s1)
            p1 = _site_occupancy(sc1, thresholds[k1], scales[k1])
            seqs.append(seq)
            ys.append(p1 + float(rng.normal(0.0, noise_std)))
            regimes.append("decoy_only")
            continue

        if target_reg == "single_site":
            k1 = int(rng.integers(0, K))
            s1 = "+" if rng.random() < 0.5 else "-"
            c1 = int(rng.integers(20, seq_len - 20))
            g1 = _g_start(c1, fps[k1]["width"], s1)
            _plant_site(bg, probs_list[k1], g1, s1, rng, sharpness=float(rng.uniform(2.2, 3.8)))
            seq = "".join(bg)
            p1 = _site_occupancy(_score_site_on_dna(seq, lo_list[k1], g1, s1), thresholds[k1], scales[k1])
            seqs.append(seq)
            ys.append(p1 + float(rng.normal(0.0, noise_std)))
            regimes.append("single_site")
            continue

        # 2-TF interacting or well-separated sequence: ensure physically constructible composite DNA
        pool = regime_catalog[target_reg]
        for _attempt in range(30):
            k1, k2, s1, s2, delta = pool[int(rng.integers(0, len(pool)))]
            if rng.random() < 0.5:
                k1, k2, s1, s2, delta = k2, k1, s2, s1, -delta
            c1 = int(rng.integers(24, seq_len - 24))
            c2 = c1 + delta
            if c2 < 14 or c2 >= seq_len - 14:
                continue
            g1 = _g_start(c1, fps[k1]["width"], s1)
            g2 = _g_start(c2, fps[k2]["width"], s2)
            cand = list(bg)
            sharp = float(rng.uniform(2.5, 4.2))
            _plant_pair_compatible_dna(cand, probs_list[k1], g1, s1, probs_list[k2], g2, s2, rng, sharpness=sharp)
            seq = "".join(cand)
            p1 = _site_occupancy(_score_site_on_dna(seq, lo_list[k1], g1, s1), thresholds[k1], scales[k1])
            p2 = _site_occupancy(_score_site_on_dna(seq, lo_list[k2], g2, s2), thresholds[k2], scales[k2])
            if p1 >= 0.50 and p2 >= 0.50:
                break
        if target_reg == "same_groove_clash":
            act = max(p1, p2)
        elif target_reg == "opp_groove_coop":
            act = p1 + p2 + 0.9 * p1 * p2
        else:
            act = p1 + p2
        seqs.append(seq)
        ys.append(act + float(rng.normal(0.0, noise_std)))
        regimes.append(target_reg)

    return seqs, np.asarray(ys, dtype=np.float64), regimes


class RawDNAPWMScanner(nn.Module):
    """Exact RC-equivariant Conv1d PWM scanner mapping raw one-hot DNA `[B, 4, L]` -> `[B, 2K, L]`."""

    def __init__(self, pfms, *, trainable=False, dtype=torch.float32):
        super().__init__()
        self.K = len(pfms)
        max_w = max(m.shape[1] for m in pfms)
        self.k_len = max_w if (max_w % 2 == 1) else (max_w + 1)
        self.pad = self.k_len // 2

        W_init = np.zeros((self.K, 4, self.k_len), dtype=np.float64)
        b_init = np.zeros((self.K,), dtype=np.float64)
        lo_list, _, thresholds, scales = calibrate_pwm_thresholds(pfms)
        for k, (lo, thr, sc) in enumerate(zip(lo_list, thresholds, scales)):
            w = lo.shape[1]
            left = (self.k_len - w) // 2
            W_init[k, :, left : left + w] = lo * sc
            b_init[k] = -thr * sc

        self.W_pwm = nn.Parameter(torch.tensor(W_init, dtype=dtype), requires_grad=bool(trainable))
        self.b_pwm = nn.Parameter(torch.tensor(b_init, dtype=dtype), requires_grad=bool(trainable))
        self.register_buffer("prior_W_pwm", self.W_pwm.detach().clone())
        self.register_buffer("prior_b_pwm", self.b_pwm.detach().clone())

    def pwm_anchor_loss(self):
        return 0.5 * (((self.W_pwm - self.prior_W_pwm) ** 2).sum() + ((self.b_pwm - self.prior_b_pwm) ** 2).sum())

    def forward(self, x):
        # x: [B, 4, L]
        W_rc = torch.flip(self.W_pwm, dims=[-2, -1])
        W_both = torch.cat([self.W_pwm, W_rc], dim=0)
        b_both = torch.cat([self.b_pwm, self.b_pwm], dim=0)
        return F.conv1d(x, W_both, bias=b_both, padding=self.pad)


class DeNovoDNACNN(nn.Module):
    """End-to-end RC-equivariant 2-layer DNA CNN (0 motif priors, 0 3D footprint priors)."""

    def __init__(self, n_motifs=16, hidden=24, motif_len=15, inter_len=15, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.conv1 = nn.Conv1d(4, n_motifs, kernel_size=motif_len, padding=motif_len // 2)
        self.conv2 = nn.Conv1d(2 * n_motifs, hidden, kernel_size=inter_len, padding=inter_len // 2)
        self.head = nn.Linear(hidden, 1)

    def _forward_strand(self, x):
        x_rc = torch.flip(x, dims=[-2, -1])
        h_fwd = F.relu(self.conv1(x))
        h_rev = torch.flip(F.relu(self.conv1(x_rc)), dims=[-1])
        h1 = torch.cat([h_fwd, h_rev], dim=1)
        h2 = F.relu(self.conv2(h1)).sum(dim=-1)
        return self.head(h2).squeeze(-1)

    def forward(self, x):
        # Exact RC invariance via strand averaging
        x_rc = torch.flip(x, dims=[-2, -1])
        return 0.5 * (self._forward_strand(x) + self._forward_strand(x_rc))


class PWMAdaptiveAdditiveNet(nn.Module):
    """Real HT-SELEX PWM scanner + additive occupancy readout (0 interaction / 3D priors)."""

    def __init__(self, pfms):
        super().__init__()
        self.scanner = RawDNAPWMScanner(pfms, trainable=False)
        K = len(pfms)
        self.aff_scale = nn.Parameter(torch.ones(K))
        self.aff_bias = nn.Parameter(torch.zeros(K))
        self.readout_w = nn.Parameter(torch.ones(K))
        self.readout_b = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        a_raw = self.scanner(x)
        scale = torch.cat([self.aff_scale, self.aff_scale], dim=0)[None, :, None]
        bias = torch.cat([self.aff_bias, self.aff_bias], dim=0)[None, :, None]
        occ = torch.sigmoid(scale * a_raw + bias)
        K = self.scanner.K
        occ_tf = occ[:, :K, :] + occ[:, K:, :]
        return (occ_tf.sum(dim=-1) * self.readout_w[None, :]).sum(dim=-1) + self.readout_b


class PWMUnconstrainedCNN(nn.Module):
    """Real HT-SELEX PWM scanner + RC-averaged unconstrained 2-layer interaction CNN (0 3D priors)."""

    def __init__(self, pfms, hidden=24, k_len=15, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.scanner = RawDNAPWMScanner(pfms, trainable=False)
        K = len(pfms)
        self.aff_scale = nn.Parameter(torch.ones(K))
        self.aff_bias = nn.Parameter(torch.zeros(K))
        self.conv = nn.Conv1d(2 * K, hidden, kernel_size=k_len, padding=k_len // 2)
        self.head = nn.Linear(hidden, 1)

    def _score_occ(self, occ):
        h = F.relu(self.conv(occ)).sum(dim=-1)
        return self.head(h).squeeze(-1)

    def forward(self, x):
        a_raw = self.scanner(x)
        scale = torch.cat([self.aff_scale, self.aff_scale], dim=0)[None, :, None]
        bias = torch.cat([self.aff_bias, self.aff_bias], dim=0)[None, :, None]
        occ = torch.sigmoid(scale * a_raw + bias)
        K = self.scanner.K
        occ_rc = torch.cat([torch.flip(occ[:, K:, :], dims=[-1]), torch.flip(occ[:, :K, :], dims=[-1])], dim=1)
        return 0.5 * (self._score_occ(occ) + self._score_occ(occ_rc))


class RawDNABoltzmannFootprintNet(nn.Module):
    """End-to-end raw-DNA `[B, 4, L]` -> RC-equivariant PWM Conv1d -> BoltzmannFootprintCooccupancyNet."""

    def __init__(self, pfms, fps, *, trainable_pwm=False, seed=0):
        super().__init__()
        self.scanner = RawDNAPWMScanner(pfms, trainable=trainable_pwm)
        self.boltzmann = BoltzmannFootprintCooccupancyNet(len(fps), init_footprints=fps, seed=seed)
        with torch.no_grad():
            # Start synergy saturation gain in the active regime so w_syn_opp remains identifiable
            self.boltzmann.raw_syn_gain.fill_(2.5)

    def forward(self, x):
        a_raw = self.scanner(x)
        y_hat, _ = self.boltzmann(a_raw)
        return y_hat


def train_torch_model(
    model,
    x_tr,
    y_tr,
    *,
    epochs=75,
    warmup_epochs=25,
    batch_size=64,
    lr=0.03,
    ft_lr=0.01,
    weight_decay=1e-4,
    prior_anchor=0.0,
    pwm_anchor=0.0,
    footprint_mode=False,
    seed=0,
):
    """Train a raw-DNA PyTorch model with optional warmup + prior-anchored fine-tuning."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    N = len(y_tr)

    def run_phase(n_ep, phase_lr, use_anchor):
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=phase_lr, weight_decay=weight_decay)
        model.train()
        for _ in range(n_ep):
            perm = rng.permutation(N)
            for s0 in range(0, N, batch_size):
                idx = perm[s0 : s0 + batch_size]
                xb = x_tr[idx]
                yb = y_tr[idx]
                opt.zero_grad()
                yh = model(xb)
                loss = 0.5 * F.mse_loss(yh, yb)
                if hasattr(model, "boltzmann"):
                    # Physical identifiability: steric suppression is handled by Z_comp, not negative w_opp_boost
                    loss = (
                        loss
                        + 0.05 * (F.relu(-model.boltzmann.w_opp_boost) ** 2)
                        + 0.002 * (model.boltzmann.w_syn_opp ** 2)
                    )
                if use_anchor and prior_anchor > 0.0 and hasattr(model, "boltzmann"):
                    loss = loss + (prior_anchor / max(1, N)) * model.boltzmann.prior_anchor_loss(mode="body_only")
                if use_anchor and pwm_anchor > 0.0 and hasattr(model, "scanner"):
                    loss = loss + (pwm_anchor / max(1, N)) * model.scanner.pwm_anchor_loss()
                loss.backward()
                opt.step()

    if isinstance(model, RawDNABoltzmannFootprintNet):
        if not footprint_mode:
            model.boltzmann.set_footprint_grad(False)
            model.scanner.W_pwm.requires_grad_(False)
            model.scanner.b_pwm.requires_grad_(False)
            run_phase(epochs, lr, False)
        else:
            # Phase 1: warmup interaction parameters with frozen structural + PWM priors
            model.boltzmann.set_footprint_grad(False)
            model.scanner.W_pwm.requires_grad_(False)
            model.scanner.b_pwm.requires_grad_(False)
            run_phase(warmup_epochs, lr, False)
            # Phase 2: prior-anchored end-to-end fine-tuning of 3D footprint body + DNA PWM weights
            model.boltzmann.set_footprint_grad(footprint_mode)
            model.scanner.W_pwm.requires_grad_(True)
            model.scanner.b_pwm.requires_grad_(True)
            run_phase(epochs - warmup_epochs, ft_lr, True)
    else:
        run_phase(epochs, lr, False)


def _run_one_n_seed(task):
    """Run all 5 models for a single (n_train, seed) on 1 PyTorch CPU thread."""
    import multiprocessing  # noqa: F401
    torch.set_num_threads(1)
    (
        n_tr, seed, do_checks, fps, pfms, train_pairs, seq_len,
        seqs_seen, y_seen, reg_seen, seqs_unseen, y_unseen, reg_unseen,
    ) = task
    model_names = [
        "denovo_dna_cnn",
        "pwm_additive",
        "pwm_unconstrained_cnn",
        "pwm_boltzmann_frozen",
        "pwm_boltzmann_anchored",
    ]
    seqs_tr, y_tr_np, _ = simulate_raw_dna_dataset(
        fps, pfms, train_pairs, n_tr, seq_len=seq_len, rare_opp_frac=0.10, seed=1000 * n_tr + seed,
    )
    x_tr = torch.from_numpy(encode_dna_onehot(seqs_tr))
    y_tr = torch.tensor(y_tr_np, dtype=torch.float32)

    runs = []
    game_check = None
    rc_equiv_check = None
    for mname in model_names:
        t0 = time.perf_counter()
        if mname == "denovo_dna_cnn":
            model = DeNovoDNACNN(n_motifs=16, hidden=24, motif_len=15, inter_len=15, seed=seed)
            train_torch_model(model, x_tr, y_tr, epochs=60, lr=0.008, seed=seed)
        elif mname == "pwm_additive":
            model = PWMAdaptiveAdditiveNet(pfms)
            train_torch_model(model, x_tr, y_tr, epochs=60, lr=0.04, seed=seed)
        elif mname == "pwm_unconstrained_cnn":
            model = PWMUnconstrainedCNN(pfms, hidden=24, k_len=15, seed=seed)
            train_torch_model(model, x_tr, y_tr, epochs=60, lr=0.01, seed=seed)
        elif mname == "pwm_boltzmann_frozen":
            model = RawDNABoltzmannFootprintNet(pfms, fps, trainable_pwm=False, seed=seed)
            train_torch_model(model, x_tr, y_tr, epochs=60, lr=0.04, footprint_mode=False, seed=seed)
        elif mname == "pwm_boltzmann_anchored":
            model = RawDNABoltzmannFootprintNet(pfms, fps, trainable_pwm=True, seed=seed)
            train_torch_model(
                model, x_tr, y_tr,
                epochs=65, warmup_epochs=30, lr=0.04, ft_lr=0.008,
                prior_anchor=0.25, pwm_anchor=1.0, footprint_mode="body_only", seed=seed,
            )
        train_s = time.perf_counter() - t0

        pred = TorchSeq2ExprPredictor(model, model_name=mname)
        yp_seen = predict_native(pred, seqs_seen, batch_size=128)
        yp_unseen = predict_native(pred, seqs_unseen, batch_size=128)
        ev_seen = evaluate_seq2expr_predictions(y_seen, yp_seen, reg_seen)
        ev_unseen = evaluate_seq2expr_predictions(y_unseen, yp_unseen, reg_unseen)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        if do_checks and mname == "pwm_boltzmann_anchored":
            game_check = verify_native_vs_http(pred, seqs_unseen[:300], batch_size=64, atol=1e-5)
            yp_fwd = predict_native(pred, seqs_unseen[:64], batch_size=64)
            yp_rev = predict_native(pred, [rc_dna(s) for s in seqs_unseen[:64]], batch_size=64)
            rc_equiv_check = dict(
                n_sequences=64,
                max_rc_abs_diff=float(np.max(np.abs(yp_fwd - yp_rev))),
                pwm_max_delta=float((model.scanner.W_pwm - model.scanner.prior_W_pwm).abs().max().item()),
                body_max_delta=float((model.boltzmann.body_d_min - model.boltzmann.prior_body_d_min).abs().max().item()),
            )

        runs.append(dict(
            n_train=int(n_tr),
            seed=int(seed),
            model=mname,
            n_trainable_params=int(n_params),
            train_seconds=round(train_s, 3),
            seen=ev_seen,
            unseen=ev_unseen,
        ))
        print(
            f"N={n_tr:4d} seed={seed} {mname:22s} | "
            f"SEEN R2={ev_seen['r2']:+.3f} | UNSEEN R2={ev_unseen['r2']:+.3f} "
            f"RMSE={ev_unseen['rmse']:.3f} clash={ev_unseen['per_regime']['same_groove_clash']['rmse']:.3f} "
            f"opp={ev_unseen['per_regime']['opp_groove_coop']['rmse']:.3f} "
            f"cat={ev_unseen['catastrophic_rate']*100:4.1f}% ({train_s:.1f}s)",
            flush=True,
        )
    return runs, game_check, rc_equiv_check


def run_benchmark(base_dir, out_dir, *, n_list=(200, 500, 1000), seeds=(0, 1, 2), seq_len=100, workers=3):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    torch.set_num_threads(1)
    t_all = time.perf_counter()
    tfs, fps, pfms, _ = load_dna_panel(base_dir)
    K = len(fps)

    # Disjoint TF-pair split: 10 unseen test pairs (5 major+minor + 5 major+major) vs 26 train pairs
    all_pairs = list(itertools.combinations_with_replacement(range(K), 2))
    unseen_pairs = [
        (1, 6), (5, 6), (3, 7), (4, 7), (5, 7),  # 5 unseen major+minor pairs (SOX18 & TBX3)
        (0, 1), (0, 4), (1, 5), (2, 4), (3, 5),  # 5 unseen major+major pairs
    ]
    unseen_set = set(unseen_pairs)
    train_pairs = [p for p in all_pairs if p not in unseen_set]

    # Fixed independent evaluation sets (discovery/train vs seen-pair test vs unseen-pair test)
    seqs_seen, y_seen, reg_seen = simulate_raw_dna_dataset(
        fps, pfms, train_pairs, 300, seq_len=seq_len, rare_opp_frac=0.20, seed=9001,
    )
    seqs_unseen, y_unseen, reg_unseen = simulate_raw_dna_dataset(
        fps, pfms, unseen_pairs, 400, seq_len=seq_len, rare_opp_frac=0.20, seed=9002,
    )

    model_names = [
        "denovo_dna_cnn",
        "pwm_additive",
        "pwm_unconstrained_cnn",
        "pwm_boltzmann_frozen",
        "pwm_boltzmann_anchored",
    ]
    tasks = [
        (
            n_tr, seed, (n_tr == max(n_list) and seed == seeds[0]),
            fps, pfms, train_pairs, seq_len,
            seqs_seen, y_seen, reg_seen, seqs_unseen, y_unseen, reg_unseen,
        )
        for n_tr in n_list
        for seed in seeds
    ]

    raw_runs = []
    game_check = None
    rc_equiv_check = None
    if workers > 1 and len(tasks) > 1:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=ctx) as ex:
            for runs, gc, rc in ex.map(_run_one_n_seed, tasks):
                raw_runs.extend(runs)
                if gc is not None:
                    game_check = gc
                if rc is not None:
                    rc_equiv_check = rc
    else:
        for task in tasks:
            runs, gc, rc = _run_one_n_seed(task)
            raw_runs.extend(runs)
            if gc is not None:
                game_check = gc
            if rc is not None:
                rc_equiv_check = rc

    # Aggregate mean ± std across seeds
    summary = []
    for n_tr in n_list:
        for mname in model_names:
            sub = [r for r in raw_runs if r["n_train"] == n_tr and r["model"] == mname]
            def _agg(fn):
                vals = [fn(r) for r in sub]
                return round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4)
            r2_s = _agg(lambda r: r["seen"]["r2"])
            r2_u = _agg(lambda r: r["unseen"]["r2"])
            rm_u = _agg(lambda r: r["unseen"]["rmse"])
            cl_u = _agg(lambda r: r["unseen"]["per_regime"]["same_groove_clash"]["rmse"])
            op_u = _agg(lambda r: r["unseen"]["per_regime"]["opp_groove_coop"]["rmse"])
            dc_u = _agg(lambda r: r["unseen"]["per_regime"]["decoy_only"]["rmse"])
            cat_u = _agg(lambda r: r["unseen"]["catastrophic_rate"])
            ss_u = _agg(lambda r: r["unseen"]["signed_sensitivity"]["signed_recovery_ratio"])
            ts = _agg(lambda r: r["train_seconds"])
            summary.append(dict(
                n_train=int(n_tr),
                model=mname,
                n_trainable_params=sub[0]["n_trainable_params"],
                seen_r2_mean=r2_s[0], seen_r2_std=r2_s[1],
                unseen_r2_mean=r2_u[0], unseen_r2_std=r2_u[1],
                unseen_rmse_mean=rm_u[0], unseen_rmse_std=rm_u[1],
                unseen_clash_rmse_mean=cl_u[0], unseen_clash_rmse_std=cl_u[1],
                unseen_opp_rmse_mean=op_u[0], unseen_opp_rmse_std=op_u[1],
                unseen_decoy_rmse_mean=dc_u[0], unseen_decoy_rmse_std=dc_u[1],
                unseen_cat_rate_mean=cat_u[0], unseen_cat_rate_std=cat_u[1],
                unseen_signed_sens_mean=ss_u[0], unseen_signed_sens_std=ss_u[1],
                train_s_mean=ts[0],
            ))

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(
        panel_tfs=tfs,
        seq_len=int(seq_len),
        n_train_pairs=len(train_pairs),
        n_unseen_pairs=len(unseen_pairs),
        unseen_pairs=[(tfs[a], tfs[b]) for a, b in unseen_pairs],
        total_runtime_s=round(time.perf_counter() - t_all, 2),
        game_native_vs_http=game_check,
        rc_and_e2e_grad_check=rc_equiv_check,
        summary=summary,
        raw_runs=raw_runs,
    )
    (out_dir / "seq2expr_pilot.json").write_text(json.dumps(payload, indent=2) + "\n")
    _write_markdown_report(out_dir / "results.md", payload)
    return payload


def _write_markdown_report(md_path, payload):
    lines = [
        "# Raw-DNA Sequence-to-Expression CNN Pilot & GAME-Style Native/HTTP Verification",
        "",
        "## Experimental setup & information accounting",
        f"- **Inputs:** Raw `{payload['seq_len']}` bp DNA strings encoded as `[B, 4, {payload['seq_len']}]` one-hot tensors (no pre-computed site affinity arrays).",
        f"- **TF panel (8 real human TFs from `atlas_v03/`):** {', '.join(payload['panel_tfs'])} (real HT-SELEX PFMs + real 3D `.pfmc2` v0.3 footprints; includes correlated ETS pair `SPI1`/`ELK1` and both odd & even motif widths).",
        f"- **Generalization split:** `{payload['n_train_pairs']}` seen TF pairs in training (with `opp_groove_coop` held rare at `10%` of training sequences, plus `10%` mutated decoy-only controls) vs `{payload['n_unseen_pairs']}` strictly held-out **unseen TF pairs** (`N = 400` test sequences, `0` pair leakage).",
        "- **What each model sees:**",
        "  - `denovo_dna_cnn`: raw DNA only (`0` PWM priors, `0` 3D footprint priors).",
        "  - `pwm_additive`: real HT-SELEX PWMs (`0` interaction / 3D priors).",
        "  - `pwm_unconstrained_cnn`: real HT-SELEX PWMs + unconstrained interaction CNN (`0` 3D priors).",
        "  - `pwm_boltzmann_frozen`: real HT-SELEX PWMs + frozen `.pfmc2` v0.3 3D footprints.",
        "  - `pwm_boltzmann_anchored`: real HT-SELEX PWMs + prior-anchored end-to-end fine-tuning of BOTH 3D footprint body geometry and raw-DNA PWM base weights.",
        "",
        "## Unseen-pair zero-shot performance (mean ± std across 3 seeds)",
        "",
        "| N_train | Model | Params | Seen R² | Unseen R² | Unseen RMSE | Clash RMSE | Rare Opp-Coop RMSE | Decoy RMSE | Catastrophic (>1.0) | Signed Sensitivity | Train (s) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in payload["summary"]:
        lines.append(
            f"| {s['n_train']} | `{s['model']}` | {s['n_trainable_params']} | "
            f"{s['seen_r2_mean']:+.3f} ± {s['seen_r2_std']:.3f} | "
            f"{s['unseen_r2_mean']:+.3f} ± {s['unseen_r2_std']:.3f} | "
            f"{s['unseen_rmse_mean']:.3f} | {s['unseen_clash_rmse_mean']:.3f} | "
            f"{s['unseen_opp_rmse_mean']:.3f} | {s['unseen_decoy_rmse_mean']:.3f} | "
            f"{s['unseen_cat_rate_mean']*100:.1f}% | {s['unseen_signed_sens_mean']:.2f} | {s['train_s_mean']:.1f} |"
        )
    gc = payload["game_native_vs_http"]
    rc = payload["rc_and_e2e_grad_check"]
    lines.extend([
        "",
        "## GAME-style Native vs Local HTTP equivalence & end-to-end checks",
        f"- **Numerical equivalence (`N = {gc['n_sequences']}`, `batch_size = {gc['batch_size']}`):** `max |Native - HTTP| = {gc['max_abs_diff']:.2e}` (`equivalent = {gc['equivalent']}` at `atol = {gc['atol']:.0e}`).",
        f"- **Runtime & throughput overhead:** Native `{gc['native_ms']:.1f} ms` (`{gc['native_seqs_per_s']:.1f} seqs/s`) vs Local HTTP `{gc['http_ms']:.1f} ms` (`{gc['http_seqs_per_s']:.1f} seqs/s`, `{gc['http_overhead_ratio']:.2f}×`).",
        f"- **Exact raw-DNA RC invariance (`N = {rc['n_sequences']}`):** `max |f(x) - f(rc(x))| = {rc['max_rc_abs_diff']:.2e}`.",
        f"- **End-to-end gradient flow verified:** `max |ΔW_pwm| = {rc['pwm_max_delta']:.4f}`, `max |Δbody_d_min| = {rc['body_max_delta']:.4f}`.",
        "",
        "## Limitations & scope",
        "- Synthetic 100-bp DNA enhancer simulator with 0–2 planted motifs and rigid-DNA discrete PFMC2 v0.3 oracle; does not model chromatin accessibility, nucleosomes, DNA bending, or long-range enhancer–promoter looping.",
        "- Local HTTP verification tests thin localhost JSON Predictor/Evaluator interoperability (`game_adapter.py`) and does **not** claim external containerized Apptainer GAME compliance until evaluated against the external GAME API.",
        "",
    ])
    md_path.write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=Path("seq2expr_pilot"))
    ap.add_argument("--n-list", type=int, nargs="+", default=[200, 500, 1000])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    payload = run_benchmark(args.base_dir, args.out_dir, n_list=tuple(args.n_list), seeds=tuple(args.seeds))
    print(f"\nDone in {payload['total_runtime_s']}s. GAME Native vs HTTP:", json.dumps(payload["game_native_vs_http"]))
    print("RC & E2E grad check:", json.dumps(payload["rc_and_e2e_grad_check"]))


if __name__ == "__main__":
    main()
