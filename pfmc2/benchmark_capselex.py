#!/usr/bin/env python3
"""Real experimental CAP-SELEX validation (Jolma et al. Nature 2015 + Xie et al. 2025).

Evaluates independent single-TF PFMC2 v0.3 footprints and the differentiable Boltzmann
C=10 3D footprint layer against real experimental human TF-TF CAP-SELEX composite and
spacing motifs from the Osmala et al. SELEX collection:

  1. Matched-spacing orientation control (observed vs 3 flipped orientations at IDENTICAL
     spacing & 1D PFM overlap, where 1D overlap baselines are mathematically 0.500).
  2. Tight spacing/orientation discrimination (observed vs screw-shifted & flipped decoys),
     plus overlapping-motif rescue analysis and breakdown by type (spacing vs composite)
     and TF family pair.
  3. 5-fold held-out UNSEEN TF-pair cross-validation training BoltzmannFootprintCooccupancyModel
     vs Unconstrained 2-layer 1D CNN and 1D baselines directly on real CAP-SELEX data.
"""
import argparse
import csv
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from diff_footprint import (
    BoltzmannFootprintCooccupancyModel,
    continuous_pair_clash_score,
)
from dna_motif_vector import read_pfm
from footprint import read_pfmc2_footprint, score_pair_cooccupancy
from generate_pfmc2 import ROOT, fetch
from homology_transfer import _col_pearson, pfm_probs_and_ic
from pilot_boltzmann_cnn import adam_train_boltzmann
from pilot_diff_cooccupancy_cnn import UnconstrainedConvCNN, adam_train


def _read_pfm_from_pfmc2(path):
    lines = Path(path).read_text().splitlines()
    return np.array([[float(x) for x in lines[r].split("\t")] for r in range(4)], dtype=float)


def _load_best_monomer_footprints(atlas_dir, metadata_path):
    """Select one best monomeric single-TF .pfmc2 v0.3 file per TF in atlas_v03."""
    meta_by_mid = {}
    with Path(metadata_path).open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            meta_by_mid[r.get("motif_ID", "")] = r

    by_tf = defaultdict(list)
    with (Path(atlas_dir) / "atlas_v03_index.tsv").open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            tf = r["tf"].upper()
            mmeta = meta_by_mid.get(r["motif_id"], {})
            mtype = (mmeta.get("type") or "").lower()
            is_dimeric = int(any(k in mtype for k in ("dimer", "trimer", "multimer")))
            tier = int(r["tier"])
            w = int(r["width"])
            is_rep = int(r["is_sym_rep"])
            n_grv = int(r["n_major_cols"]) + int(r["n_minor_cols"])
            # Prefer monomeric > dimeric, lower tier, symmetry rep, smaller width (monomer), more groove contacts
            rank = (is_dimeric, tier, 1 - is_rep, abs(w - 10), -n_grv, r["pfmc2_relpath"])
            by_tf[tf].append((rank, r))

    best = {}
    for tf, cands in by_tf.items():
        cands.sort(key=lambda x: x[0])
        r = cands[0][1]
        fpath = Path(atlas_dir) / r["pfmc2_relpath"]
        fp = read_pfmc2_footprint(fpath)
        fp["pfm"] = _read_pfm_from_pfmc2(fpath)
        fp["tf"] = tf
        fp["tier"] = int(r["tier"])
        fp["pdb"] = r["pdb"]
        fp["family"] = r["family"]
        fp["motif_id"] = r["motif_id"]
        fp["relpath"] = r["pfmc2_relpath"]
        best[tf] = fp
    return best


def align_monomer_into_composite(
    mono_pfm,
    cap_pfm,
    *,
    col_range=None,
    min_overlap=5,
    min_q_ic_frac=0.65,
    n_shuffles=100,
    seed=0,
):
    """Align the protein-contacted monomer core of `mono_pfm` into composite `cap_pfm` on both strands.

    When `col_range = (c_lo, c_hi)` (1-based inclusive, derived from PFMC2 Row 24 dna_pos_min..dna_pos_max)
    is given, aligns ONLY the actually bound monomer sub-PFM (solving dimeric HT-SELEX PFMs like TBX21,
    IRF8, POU2F1 where the crystal chain occupies only one half-site), and transforms the matched position
    back to the exact 1-based `g_start` of the full PFMC2 window!
    """
    full_w = mono_pfm.shape[1]
    if col_range is not None:
        c_lo = max(1, min(full_w, int(col_range[0])))
        c_hi = max(c_lo, min(full_w, int(col_range[1])))
        sub_pfm = mono_pfm[:, c_lo - 1 : c_hi]
    else:
        c_lo, c_hi = 1, full_w
        sub_pfm = mono_pfm

    pq, icq = pfm_probs_and_ic(sub_pfm, pseudocount=0.25)
    pt, ict = pfm_probs_and_ic(cap_pfm, pseudocount=0.25)
    lq, lt = pq.shape[1], pt.shape[1]
    tot_q = float(icq.sum())
    if tot_q <= 1e-9 or lt < min(min_overlap, lq):
        return []
    eff_min = min(int(min_overlap), lq, lt)

    def scan(p_q, ic_q):
        hits = []
        for strand, pu, icu in (("+", p_q, ic_q), ("-", p_q[::-1, ::-1], ic_q[::-1])):
            for offset in range(eff_min - lq, lt - eff_min + 1):
                t_lo = max(0, offset)
                t_hi = min(lt, offset + lq)
                ov = t_hi - t_lo
                if ov < eff_min:
                    continue
                q_lo = t_lo - offset
                q_hi = q_lo + ov
                q_ic_frac = float(icu[q_lo:q_hi].sum() / tot_q)
                if q_ic_frac + 1e-12 < min_q_ic_frac:
                    continue
                r_cols = _col_pearson(pu[:, q_lo:q_hi], pt[:, t_lo:t_hi])
                w = np.sqrt(icu[q_lo:q_hi] * ict[t_lo:t_hi])
                w_sum = float(w.sum())
                mean_r = float((w * r_cols).sum() / w_sum) if w_sum > 1e-12 else 0.0
                ic_sim = float((icu[q_lo:q_hi] * r_cols).sum() / tot_q)
                # Map sub-PFM start (sub_g = offset + 1) back to FULL PFMC2 1-based '+' start g_start:
                #   strand '+': full col c_lo sits at g = g_start + (c_lo - 1) == sub_g  => g_start = sub_g - (c_lo - 1)
                #   strand '-': full col c_hi sits at g = g_start + (full_w - c_hi) == sub_g => g_start = sub_g - (full_w - c_hi)
                sub_g = float(offset + 1)
                if strand == "+":
                    g_start = sub_g - float(c_lo - 1)
                else:
                    g_start = sub_g - float(full_w - c_hi)
                sub_center = sub_g + 0.5 * (lq - 1.0)
                full_center = g_start + 0.5 * (full_w - 1.0)
                hits.append(dict(
                    strand=strand,
                    offset=int(offset),
                    g_start=g_start,
                    g_center=full_center,
                    sub_center=sub_center,
                    sub_lo=int(t_lo + 1),
                    sub_hi=int(t_hi),
                    overlap_bp=int(ov),
                    q_ic_frac=q_ic_frac,
                    mean_r=mean_r,
                    ic_sim=ic_sim,
                ))
        hits.sort(key=lambda h: (-h["ic_sim"], -h["mean_r"]))
        return hits

    hits = scan(pq, icq)
    if not hits:
        return []

    rng = np.random.default_rng(seed)
    null_best = []
    for _ in range(n_shuffles):
        perm = rng.permutation(lq)
        sh_hits = scan(pq[:, perm], icq[perm])
        null_best.append(sh_hits[0]["ic_sim"] if sh_hits else -1.0)
    null_arr = np.asarray(null_best, dtype=float)
    for h in hits[:12]:
        h["emp_p"] = float((1 + np.sum(null_arr >= h["ic_sim"])) / (n_shuffles + 1))
    return hits


def auroc_score(labels, scores):
    pos = [s for l, s in zip(labels, scores) if l == 1]
    neg = [s for l, s in zip(labels, scores) if l == 0]
    if not pos or not neg:
        return None
    wins = sum((1.0 if p > n else (0.5 if p == n else 0.0)) for p in pos for n in neg)
    return float(wins / (len(pos) * len(neg)))


def exact_sign_perm_pvalue(diffs, n_perm=10000, seed=42):
    """Two-sided paired sign-flip permutation p-value for mean(diffs) != 0."""
    arr = np.asarray(diffs, dtype=float)
    obs = abs(float(np.mean(arr)))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(arr)))
    null = np.abs(np.mean(signs * arr[None, :], axis=1))
    return float((1 + np.sum(null >= obs - 1e-12)) / (n_perm + 1))


def run_capselex_cnn_cv(aligned_items, best_fps, *, seed=11):
    """5-fold CV over DISJOINT TF-TF pairs training Boltzmann vs Unconstrained CNN on real CAP-SELEX."""
    # Build TF panel of all unique TFs participating in aligned CAP-SELEX motifs
    tf_list = sorted({it["tf1"] for it in aligned_items} | {it["tf2"] for it in aligned_items})
    tf_to_idx = {t: i for i, t in enumerate(tf_list)}
    K = len(tf_list)
    fps = [best_fps[t] for t in tf_list]

    # Group items by unordered TF pair so train/test splits have ZERO pair leakage
    pair_to_items = defaultdict(list)
    for it in aligned_items:
        pkey = tuple(sorted((it["tf1"], it["tf2"])))
        pair_to_items[pkey].append(it)

    pairs = sorted(pair_to_items.keys())
    rng = np.random.default_rng(seed)
    perm_pairs = list(pairs)
    rng.shuffle(perm_pairs)
    n_folds = 5
    folds = [perm_pairs[i::n_folds] for i in range(n_folds)]

    seq_len = 44
    c1_pos = 22

    def build_examples(pair_subset):
        X_list, y_list, meta_list = [], [], []
        for pk in pair_subset:
            for it in pair_to_items[pk]:
                k1, k2 = tf_to_idx[it["tf1"]], tf_to_idx[it["tf2"]]
                obs_s1, obs_s2 = it["s1"], it["s2"]
                w1, w2 = it["w1"], it["w2"]
                cr1, cr2 = it["cr1"], it["cr2"]
                sub_g1, sub_g2 = it["sub_g1"], it["sub_g2"]

                def _full_ctr(sub_g, full_w, cr, st):
                    c_lo, c_hi = cr
                    gs = float(sub_g - (c_lo - 1)) if st == "+" else float(sub_g - (full_w - c_hi))
                    return gs + 0.5 * (full_w - 1.0)

                obs_dg_sub = int(round(it["dg_ctr"]))
                obs_set = set()
                for other in pair_to_items[pk]:
                    if other["tf1"] == it["tf1"]:
                        obs_set.add((int(round(other["dg_ctr"])), other["s1"], other["s2"]))
                    else:
                        obs_set.add((-int(round(other["dg_ctr"])), other["s2"], other["s1"]))

                def make_row(sh_bp, s1, s2, label, kind):
                    fc1 = _full_ctr(sub_g1, w1, cr1, s1)
                    fc2 = _full_ctr(sub_g2 + sh_bp, w2, cr2, s2)
                    dg_full = int(round(fc2 - fc1))
                    c2_pos = int(np.clip(c1_pos + dg_full, 6, seq_len - 7))
                    a = np.full((2 * K, seq_len), -6.0, dtype=float)
                    u1 = k1 if s1 == "+" else K + k1
                    u2 = k2 if s2 == "+" else K + k2
                    a[u1, c1_pos] = 3.5
                    a[u2, c2_pos] = 3.5
                    X_list.append(a)
                    y_list.append(float(label))
                    meta_list.append(dict(pair=pk, motif_id=it["motif_id"], kind=kind, dg=obs_dg_sub + sh_bp, s1=s1, s2=s2))

                # Positive: real experimentally observed CAP-SELEX spacing & orientation!
                make_row(0, obs_s1, obs_s2, 1.0, "obs")

                # Hard Decoys 1: The 3 IN-PLACE flipped orientations at IDENTICAL monomer-core spacing!
                for s1 in ("+", "-"):
                    for s2 in ("+", "-"):
                        if (obs_dg_sub, s1, s2) not in obs_set:
                            make_row(0, s1, s2, 0.0, "same_dg_flip")

                # Hard Decoys 2: Tight screw-shifted spacings in [-4, +4] with same orientation
                for sh in (-4, -3, -2, -1, 1, 2, 3, 4):
                    ndg = obs_dg_sub + sh
                    if abs(ndg) <= 12 and (ndg, obs_s1, obs_s2) not in obs_set:
                        make_row(sh, obs_s1, obs_s2, 0.0, "shifted")
        return np.asarray(X_list, dtype=float), np.asarray(y_list, dtype=float), meta_list

    # Use PyTorch BoltzmannFootprintCooccupancyNet + matching 2-layer 1D CNN for fast, exact 5-fold CV
    import torch
    import torch.nn as nn
    from torch_footprint import BoltzmannFootprintCooccupancyNet
    torch.set_num_threads(1)

    class TorchUnconstrainedCNN(nn.Module):
        def __init__(self, n_tfs, hidden=24, k_len=15):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(2 * n_tfs, hidden, kernel_size=k_len, padding=k_len // 2),
                nn.ReLU(),
                nn.Conv1d(hidden, 1, kernel_size=1),
            )

        def forward(self, x):
            p = torch.sigmoid(x)
            return self.net(p).sum(dim=(1, 2))

    def train_torch_boltz(model, X_tr_np, y_tr_np, *, epochs=45, warmup=20, lr=0.06, ft_lr=0.02, anchor=0.0, mode=False, seed_i=0):
        torch.manual_seed(seed_i)
        X_t = torch.tensor(X_tr_np, dtype=torch.float32)
        y_t = torch.tensor(y_tr_np, dtype=torch.float32)
        N = len(y_tr_np)

        def run_phase(n_ep, fp_mode, phase_lr, anc_w):
            model.set_footprint_grad(fp_mode)
            opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=phase_lr, weight_decay=1e-4)
            rng_p = np.random.default_rng(seed_i + (100 if anc_w > 0 else 0))
            for _ in range(n_ep):
                perm = rng_p.permutation(N)
                for s0 in range(0, N, 256):
                    idx = perm[s0 : s0 + 256]
                    opt.zero_grad()
                    yh, _ = model(X_t[idx])
                    loss = 0.5 * ((yh - y_t[idx]) ** 2).mean()
                    if anc_w > 0.0 and fp_mode:
                        loss = loss + anc_w * model.prior_anchor_loss(fp_mode) / max(1, N)
                    loss.backward()
                    opt.step()

        if not mode:
            run_phase(epochs, False, lr, 0.0)
        elif anchor > 0.0:
            run_phase(warmup, False, lr, 0.0)
            run_phase(epochs - warmup, mode, ft_lr, anchor)
        else:
            run_phase(epochs, mode, lr, 0.0)

    def train_torch_cnn(model, X_tr_np, y_tr_np, *, epochs=45, lr=0.015, seed_i=0):
        torch.manual_seed(seed_i)
        X_t = torch.tensor(X_tr_np, dtype=torch.float32)
        y_t = torch.tensor(y_tr_np, dtype=torch.float32)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
        rng_p = np.random.default_rng(seed_i)
        N = len(y_tr_np)
        for _ in range(epochs):
            perm = rng_p.permutation(N)
            for s0 in range(0, N, 256):
                idx = perm[s0 : s0 + 256]
                opt.zero_grad()
                yh = model(X_t[idx])
                loss = 0.5 * ((yh - y_t[idx]) ** 2).mean()
                loss.backward()
                opt.step()

    model_scores = defaultdict(lambda: ([], [], []))  # (y_all, pred_all, meta_all)

    for fi in range(n_folds):
        t_f = time.monotonic()
        test_pairs = folds[fi]
        train_pairs = [p for j, f in enumerate(folds) if j != fi for p in f]
        X_tr, y_tr_bin, _ = build_examples(train_pairs)
        X_te, y_te_bin, meta_te = build_examples(test_pairs)
        y_tr = 1.0 + y_tr_bin  # 1.0 = decoy, 2.0 = observed CAP-SELEX pair
        X_te_t = torch.tensor(X_te, dtype=torch.float32)

        # 1. Unconstrained 2-layer 1D CNN
        cnn = TorchUnconstrainedCNN(K, hidden=24, k_len=15)
        train_torch_cnn(cnn, X_tr, y_tr, epochs=45, lr=0.015, seed_i=seed + fi)
        with torch.no_grad():
            p_cnn = cnn(X_te_t).numpy()
        model_scores["unconstrained_cnn"][0].extend(y_te_bin.tolist())
        model_scores["unconstrained_cnn"][1].extend(p_cnn.tolist())
        model_scores["unconstrained_cnn"][2].extend(meta_te)

        # 2. Boltzmann (PFMC2 v0.3 prior, frozen)
        bf = BoltzmannFootprintCooccupancyNet(K, half_window=8, init_footprints=fps, seed=seed + fi)
        train_torch_boltz(bf, X_tr, y_tr, epochs=45, lr=0.06, mode=False, seed_i=seed + fi)
        with torch.no_grad():
            p_bf = bf(X_te_t)[0].numpy()
        model_scores["boltzmann_prior_frozen"][0].extend(y_te_bin.tolist())
        model_scores["boltzmann_prior_frozen"][1].extend(p_bf.tolist())
        model_scores["boltzmann_prior_frozen"][2].extend(meta_te)

        # 3. Boltzmann (prior-anchored body6 fine-tune)
        bb = BoltzmannFootprintCooccupancyNet(K, half_window=8, init_footprints=fps, seed=seed + fi)
        train_torch_boltz(bb, X_tr, y_tr, warmup=20, epochs=45, lr=0.06, ft_lr=0.02, anchor=5.0, mode="body_only", seed_i=seed + fi)
        with torch.no_grad():
            p_bb = bb(X_te_t)[0].numpy()
        model_scores["boltzmann_anchored_body6"][0].extend(y_te_bin.tolist())
        model_scores["boltzmann_anchored_body6"][1].extend(p_bb.tolist())
        model_scores["boltzmann_anchored_body6"][2].extend(meta_te)

        # 4. Boltzmann (de-novo random init, 0 priors)
        bd = BoltzmannFootprintCooccupancyNet(K, half_window=8, init_footprints=None, seed=seed + fi)
        train_torch_boltz(bd, X_tr, y_tr, epochs=50, lr=0.05, anchor=0.0, mode="all", seed_i=seed + fi)
        with torch.no_grad():
            p_bd = bd(X_te_t)[0].numpy()
        model_scores["boltzmann_denovo"][0].extend(y_te_bin.tolist())
        model_scores["boltzmann_denovo"][1].extend(p_bd.tolist())
        model_scores["boltzmann_denovo"][2].extend(meta_te)
        print(f"  Fold {fi+1}/{n_folds} done in {time.monotonic()-t_f:.1f}s (train={len(X_tr)}, test={len(X_te)})", flush=True)

    cv_summary = {}
    for mname, (ys, ps, metas) in model_scores.items():
        auc_all = auroc_score(ys, ps)
        idx_flip = [i for i, m in enumerate(metas) if m["kind"] in ("obs", "same_dg_flip")]
        auc_flip = auroc_score([ys[i] for i in idx_flip], [ps[i] for i in idx_flip])
        idx_sh = [i for i, m in enumerate(metas) if m["kind"] in ("obs", "shifted")]
        auc_sh = auroc_score([ys[i] for i in idx_sh], [ps[i] for i in idx_sh])
        # Within-motif paired orientation AUROC (each observed CAP-SELEX motif vs its own 3 flips!)
        by_mid = defaultdict(lambda: ([], []))
        for yv, pv, mv in zip(ys, ps, metas):
            if mv["kind"] == "obs":
                by_mid[mv["motif_id"]][0].append(pv)
            elif mv["kind"] == "same_dg_flip":
                by_mid[mv["motif_id"]][1].append(pv)
        w_scores = []
        for pos_s, neg_s in by_mid.values():
            if pos_s and neg_s:
                p0 = pos_s[0]
                w_scores.append(float(np.mean([1.0 if p0 > n + 1e-6 else (0.5 if abs(p0 - n) <= 1e-6 else 0.0) for n in neg_s])))
        cv_summary[mname] = dict(
            auroc_all=round(auc_all, 4),
            auroc_same_dg_orientation=round(auc_flip, 4),
            within_motif_orient_auroc=round(float(np.mean(w_scores)), 4) if w_scores else None,
            within_motif_orient_p=round(exact_sign_perm_pvalue([w - 0.5 for w in w_scores]), 5) if w_scores else None,
            auroc_shifted=round(auc_sh, 4),
            n_pos=int(sum(ys)),
            n_neg=int(len(ys) - sum(ys)),
        )
    return dict(n_tfs=K, n_unique_pairs=len(pairs), n_folds=n_folds, models=cv_summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--atlas", type=Path, default=Path("atlas_v03"))
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("capselex_pilot"))
    ap.add_argument("--skip-cv", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cap_cache = args.cache / "capselex_pfms"
    cap_cache.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    meta_path = args.cache / "metadata.tsv"
    best_fps = _load_best_monomer_footprints(args.atlas, meta_path)
    print(f"Loaded {len(best_fps)} best monomeric single-TF PFMC2 v0.3 footprints.", flush=True)

    # Gather all CAP-SELEX motifs where both TFs are in atlas_v03
    cap_rows = []
    with meta_path.open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r.get("experiment") != "CAP-SELEX":
                continue
            parts = (r.get("symbol") or "").upper().split("_")
            if len(parts) == 2 and parts[0] in best_fps and parts[1] in best_fps:
                cap_rows.append(r)
    print(f"Found {len(cap_rows)} CAP-SELEX rows with both TFs in atlas_v03.", flush=True)

    # Download/cache CAP-SELEX PFMs and align both monomers independently
    aligned = []
    skipped = Counter()
    for idx, r in enumerate(cap_rows):
        t1, t2 = r["symbol"].upper().split("_")
        fname = Path(r["filename"]).name
        try:
            pfm_path = fetch(ROOT + "Data/PWMs/pfms_tab/" + fname, cap_cache / fname)
            cap_pfm = read_pfm(pfm_path)
        except Exception as exc:
            skipped["download_fail"] += 1
            continue

        def _monomer_col_range(fp):
            env = fp["envelope"]
            w = fp["width"]
            dmin, dmax = env.get("dna_pos_min"), env.get("dna_pos_max")
            if dmin is None or dmax is None:
                return (1, w)
            c_lo = max(1, min(w, int(math.floor(dmin))))
            c_hi = max(c_lo, min(w, int(math.ceil(dmax))))
            # Ensure at least 5 bp if narrow
            if c_hi - c_lo + 1 < min(5, w):
                return (1, w)
            return (c_lo, c_hi)

        fp1, fp2 = best_fps[t1], best_fps[t2]
        cr1, cr2 = _monomer_col_range(fp1), _monomer_col_range(fp2)
        h1 = align_monomer_into_composite(fp1["pfm"], cap_pfm, col_range=cr1, min_overlap=5, min_q_ic_frac=0.65, n_shuffles=100, seed=1000 + idx)
        h2 = align_monomer_into_composite(fp2["pfm"], cap_pfm, col_range=cr2, min_overlap=5, min_q_ic_frac=0.65, n_shuffles=100, seed=2000 + idx)
        if not h1 or not h2:
            skipped["no_alignment"] += 1
            continue

        # Pick best joint pair of alignments (from top 8 each) with distinct monomer cores
        # (|sub_c1 - sub_c2| >= 3.0 bp) and statistically significant monomer matches (emp_p <= 0.05, mean_r >= 0.55)
        best_joint = None
        for a1 in h1[:8]:
            if a1.get("emp_p", 1.0) > 0.05 or a1["mean_r"] < 0.55:
                continue
            for a2 in h2[:8]:
                if a2.get("emp_p", 1.0) > 0.05 or a2["mean_r"] < 0.55:
                    continue
                if abs(a1["sub_center"] - a2["sub_center"]) < 3.0:
                    continue
                score = a1["ic_sim"] + a2["ic_sim"]
                if best_joint is None or score > best_joint[0]:
                    best_joint = (score, a1, a2)
        if best_joint is None:
            skipped["low_conf_or_collapsed"] += 1
            continue

        _, a1, a2 = best_joint
        s1, s2 = a1["strand"], a2["strand"]

        # Helper: place monomer at exact same genomic monomer-core start `sub_g` under either strand '+' or '-'
        def _gstart_for_strand(sub_g, full_w, cr, st):
            c_lo, c_hi = cr
            return float(sub_g - (c_lo - 1)) if st == "+" else float(sub_g - (full_w - c_hi))

        sub_g1 = float(a1["offset"] + 1)
        sub_g2 = float(a2["offset"] + 1)
        g1 = _gstart_for_strand(sub_g1, fp1["width"], cr1, s1)
        g2 = _gstart_for_strand(sub_g2, fp2["width"], cr2, s2)
        dg_ctr = a2["sub_center"] - a1["sub_center"]

        # Score observed placement with PFMC2 v0.3 and continuous differentiable kernels
        sc_bal = score_pair_cooccupancy(fp1, g1, s1, fp2, g2, s2, mode="balanced")
        sc_str = score_pair_cooccupancy(fp1, g1, s1, fp2, g2, s2, mode="strict")
        dc_obs = continuous_pair_clash_score(fp1, g1, s1, fp2, g2, s2)

        # Evaluate IN-PLACE matched-spacing orientation decoys (3 other strand combinations at EXACT same
        # monomer genomic half-sites sub_g1, sub_g2 -> identical 1D monomer-core overlap!)
        flip_c6, flip_c10, flip_bal_clash, flip_str_clash = [], [], [], []
        for fs1 in ("+", "-"):
            for fs2 in ("+", "-"):
                if fs1 == s1 and fs2 == s2:
                    continue
                fg1 = _gstart_for_strand(sub_g1, fp1["width"], cr1, fs1)
                fg2 = _gstart_for_strand(sub_g2, fp2["width"], cr2, fs2)
                fsc_b = score_pair_cooccupancy(fp1, fg1, fs1, fp2, fg2, fs2, mode="balanced")
                fsc_s = score_pair_cooccupancy(fp1, fg1, fs1, fp2, fg2, fs2, mode="strict")
                fdc = continuous_pair_clash_score(fp1, fg1, fs1, fp2, fg2, fs2)
                flip_c6.append(fdc["body_overlap"])
                flip_c10.append(fdc["clash_energy"])
                flip_bal_clash.append(int(fsc_b["is_clash"]))
                flip_str_clash.append(int(fsc_s["is_clash"]))

        def _pfm_ov(ga, wa, gb, wb):
            return max(0.0, min(ga + wa - 1.0, gb + wb - 1.0) - max(ga, gb) + 1.0)

        w1_sub = cr1[1] - cr1[0] + 1
        w2_sub = cr2[1] - cr2[0] + 1
        sub_ov_obs = _pfm_ov(sub_g1, w1_sub, sub_g2, w2_sub)

        # Evaluate tight screw-shifted decoys (shift in -5..+5 excluding 0, keeping orientation)
        sh_c6, sh_c10, sh_pfm_ov, sh_dna_ov, sh_bal_clash = [], [], [], [], []
        for sh in (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5):
            ssc = score_pair_cooccupancy(fp1, g1, s1, fp2, g2 + sh, s2, mode="balanced")
            sdc = continuous_pair_clash_score(fp1, g1, s1, fp2, g2 + sh, s2)
            sh_c6.append(sdc["body_overlap"])
            sh_c10.append(sdc["clash_energy"])
            sh_pfm_ov.append(_pfm_ov(sub_g1, w1_sub, sub_g2 + sh, w2_sub))
            sh_dna_ov.append(ssc["dna_overlap_bp"])
            sh_bal_clash.append(int(ssc["is_clash"]))

        aligned.append(dict(
            motif_id=r["motif_ID"],
            symbol=r["symbol"],
            tf1=t1, tf2=t2,
            fam1=fp1["family"], fam2=fp2["family"],
            fam_pair=r.get("Lambert2018_families", "NA"),
            study=r.get("study", "NA"),
            cap_type=r.get("type", "NA"),
            representative=r.get("representative", "NA"),
            shared_pdb=int(fp1["pdb"] == fp2["pdb"]),
            pdb1=fp1["pdb"], pdb2=fp2["pdb"],
            cap_width=int(cap_pfm.shape[1]),
            w1=fp1["width"], w2=fp2["width"],
            cr1=list(cr1), cr2=list(cr2),
            sub_g1=sub_g1, sub_g2=sub_g2,
            g1=g1, s1=s1, g2=g2, s2=s2, dg_ctr=round(dg_ctr, 2),
            r1=round(a1["mean_r"], 3), r2=round(a2["mean_r"], 3),
            p1=round(a1["emp_p"], 4), p2=round(a2["emp_p"], 4),
            pfm_ov=round(sub_ov_obs, 2),
            dna_ov=round(sc_bal["dna_overlap_bp"], 2),
            phi_ov=round(sc_bal["phi_overlap_deg"], 1),
            bal_status=sc_bal["status"],
            bal_clash=int(sc_bal["is_clash"]),
            str_status=sc_str["status"],
            str_clash=int(sc_str["is_clash"]),
            obs_c6=round(dc_obs["body_overlap"], 4),
            obs_c10=round(dc_obs["clash_energy"], 4),
            obs_opp=round(dc_obs["opposite_groove"], 4),
            flip_c6_mean=round(float(np.mean(flip_c6)), 4),
            flip_c10_mean=round(float(np.mean(flip_c10)), 4),
            flip_c6=flip_c6,
            flip_c10=flip_c10,
            flip_bal_clash=flip_bal_clash,
            flip_str_clash=flip_str_clash,
            sh_c6=sh_c6,
            sh_c10=sh_c10,
            sh_pfm_ov=sh_pfm_ov,
            sh_dna_ov=sh_dna_ov,
            sh_bal_clash=sh_bal_clash,
        ))

    n_aln = len(aligned)
    n_indep = sum(1 for x in aligned if x["shared_pdb"] == 0)
    print(f"Unambiguously aligned {n_aln}/{len(cap_rows)} CAP-SELEX motifs ({len({tuple(sorted((x['tf1'], x['tf2']))) for x in aligned})} unique TF pairs; {n_indep}/{n_aln} zero-shared-PDB); skipped={dict(skipped)}", flush=True)

    # ---- Evaluation 1: IN-PLACE Matched-spacing orientation control (IDENTICAL 1D monomer overlap!) ----
    y_f, s_c6_f, s_c10_f, s_pfm_f = [], [], [], []
    diffs_c6, diffs_c10 = [], []
    within_c6, within_c10 = [], []
    obs_bal_ok = sum(1 for x in aligned if not x["bal_clash"])
    obs_str_ok = sum(1 for x in aligned if not x["str_clash"])
    flip_bal_ok = sum(1 - c for x in aligned for c in x["flip_bal_clash"])
    flip_str_ok = sum(1 - c for x in aligned for c in x["flip_str_clash"])
    n_flips = sum(len(x["flip_bal_clash"]) for x in aligned)

    for x in aligned:
        y_f.append(1); s_c6_f.append(-x["obs_c6"]); s_c10_f.append(-x["obs_c10"]); s_pfm_f.append(-x["pfm_ov"])
        for c6, c10 in zip(x["flip_c6"], x["flip_c10"]):
            y_f.append(0); s_c6_f.append(-c6); s_c10_f.append(-c10); s_pfm_f.append(-x["pfm_ov"])
        diffs_c6.append(x["flip_c6_mean"] - x["obs_c6"])
        diffs_c10.append(x["flip_c10_mean"] - x["obs_c10"])
        # Within-motif paired AUROC (fraction of own 3 flipped orientations with higher clash than observed)
        w6 = float(np.mean([1.0 if f > x["obs_c6"] + 1e-6 else (0.5 if abs(f - x["obs_c6"]) <= 1e-6 else 0.0) for f in x["flip_c6"]]))
        w10 = float(np.mean([1.0 if f > x["obs_c10"] + 1e-6 else (0.5 if abs(f - x["obs_c10"]) <= 1e-6 else 0.0) for f in x["flip_c10"]]))
        within_c6.append(w6)
        within_c10.append(w10)

    # Also subset to overlapping/close motifs (pfm_ov >= 1.0 bp or |dg_ctr| <= 9.0 bp) where 3D orientation matters most!
    close = [x for x in aligned if x["pfm_ov"] >= 1.0 or abs(x["dg_ctr"]) <= 9.0]
    y_fc, s_c6_fc, s_c10_fc = [], [], []
    diffs_c6_c, diffs_c10_c = [], []
    for x in close:
        y_fc.append(1); s_c6_fc.append(-x["obs_c6"]); s_c10_fc.append(-x["obs_c10"])
        for c6, c10 in zip(x["flip_c6"], x["flip_c10"]):
            y_fc.append(0); s_c6_fc.append(-c6); s_c10_fc.append(-c10)
        diffs_c6_c.append(x["flip_c6_mean"] - x["obs_c6"])
        diffs_c10_c.append(x["flip_c10_mean"] - x["obs_c10"])

    # ---- Evaluation 2: Observed vs tight shifted decoys (-5..+5) ----
    y_sh, s_c6_sh, s_c10_sh, s_pfm_sh, s_dna_sh = [], [], [], [], []
    for x in aligned:
        y_sh.append(1); s_c6_sh.append(-x["obs_c6"]); s_c10_sh.append(-x["obs_c10"]); s_pfm_sh.append(-x["pfm_ov"]); s_dna_sh.append(-x["dna_ov"])
        for c6, c10, po, do in zip(x["sh_c6"], x["sh_c10"], x["sh_pfm_ov"], x["sh_dna_ov"]):
            y_sh.append(0); s_c6_sh.append(-c6); s_c10_sh.append(-c10); s_pfm_sh.append(-po); s_dna_sh.append(-do)

    # Overlapping CAP-SELEX rescue analysis (1D PFM overlap >= 1 bp and >= 2 bp)
    ov1 = [x for x in aligned if x["pfm_ov"] >= 1.0]
    ov2 = [x for x in aligned if x["pfm_ov"] >= 2.0]
    ov1_rescued_bal = sum(1 for x in ov1 if not x["bal_clash"])
    ov2_rescued_bal = sum(1 for x in ov2 if not x["bal_clash"])
    ov2_rescued_str = sum(1 for x in ov2 if not x["str_clash"])
    opp_grv_hits = [x for x in aligned if x["bal_status"] == "opposite_groove_cooccupancy"]

    # Breakdown by CAP-SELEX type and family pair
    by_type = defaultdict(list)
    by_fam = defaultdict(list)
    for x in aligned:
        by_type[x["cap_type"]].append(x)
        by_fam[x["fam_pair"]].append(x)

    eval1 = dict(
        n_aligned=n_aln,
        n_indep_pdb=n_indep,
        obs_bal_ok_pct=round(100.0 * obs_bal_ok / max(1, n_aln), 1),
        flip_bal_ok_pct=round(100.0 * flip_bal_ok / max(1, n_flips), 1),
        obs_str_ok_pct=round(100.0 * obs_str_ok / max(1, n_aln), 1),
        flip_str_ok_pct=round(100.0 * flip_str_ok / max(1, n_flips), 1),
        auroc_1d_pfm_ov=round(auroc_score(y_f, s_pfm_f), 4),
        auroc_diff_c6=round(auroc_score(y_f, s_c6_f), 4),
        auroc_diff_c10=round(auroc_score(y_f, s_c10_f), 4),
        within_motif_auroc_c6=round(float(np.mean(within_c6)), 4),
        within_motif_auroc_c10=round(float(np.mean(within_c10)), 4),
        within_perm_p_c6=round(exact_sign_perm_pvalue([w - 0.5 for w in within_c6]), 5),
        within_perm_p_c10=round(exact_sign_perm_pvalue([w - 0.5 for w in within_c10]), 5),
        mean_c6_obs=round(float(np.mean([x["obs_c6"] for x in aligned])), 3),
        mean_c6_flip=round(float(np.mean([x["flip_c6_mean"] for x in aligned])), 3),
        mean_c10_obs=round(float(np.mean([x["obs_c10"] for x in aligned])), 3),
        mean_c10_flip=round(float(np.mean([x["flip_c10_mean"] for x in aligned])), 3),
        perm_p_c6=round(exact_sign_perm_pvalue(diffs_c6), 5),
        perm_p_c10=round(exact_sign_perm_pvalue(diffs_c10), 5),
        close_subset=dict(
            n=len(close),
            auroc_diff_c6=round(auroc_score(y_fc, s_c6_fc), 4),
            auroc_diff_c10=round(auroc_score(y_fc, s_c10_fc), 4),
            perm_p_c6=round(exact_sign_perm_pvalue(diffs_c6_c), 5),
            perm_p_c10=round(exact_sign_perm_pvalue(diffs_c10_c), 5),
        ),
    )
    eval2 = dict(
        auroc_1d_pfm_ov=round(auroc_score(y_sh, s_pfm_sh), 4),
        auroc_1d_dna_ov=round(auroc_score(y_sh, s_dna_sh), 4),
        auroc_diff_c6=round(auroc_score(y_sh, s_c6_sh), 4),
        auroc_diff_c10=round(auroc_score(y_sh, s_c10_sh), 4),
        ov1_n=len(ov1), ov1_rescued_bal=ov1_rescued_bal,
        ov2_n=len(ov2), ov2_rescued_bal=ov2_rescued_bal, ov2_rescued_str=ov2_rescued_str,
        n_opposite_groove_cooccupancy=len(opp_grv_hits),
        opposite_groove_examples=[f"{x['symbol']}({x['motif_id']}, pfm_ov={x['pfm_ov']})" for x in opp_grv_hits[:10]],
    )

    print("\n=== EVAL 1: IN-PLACE MATCHED-SPACING ORIENTATION CONTROL (IDENTICAL 1D OVERLAP) ===")
    print(f"  1D PFM overlap AUROC = {eval1['auroc_1d_pfm_ov']:.3f} (exact random chance by design)")
    print(f"  Within-motif paired AUROC (obs vs own 3 flips): Diff C=6={eval1['within_motif_auroc_c6']:.3f} (p={eval1['within_perm_p_c6']:.4g}) | Diff C=10={eval1['within_motif_auroc_c10']:.3f} (p={eval1['within_perm_p_c10']:.4g})")
    print(f"  Pooled Diff C=6 AUROC = {eval1['auroc_diff_c6']:.3f} (mean clash obs={eval1['mean_c6_obs']:.2f} vs flip={eval1['mean_c6_flip']:.2f}, perm p={eval1['perm_p_c6']:.4g})")
    print(f"  Pooled Diff C=10 AUROC= {eval1['auroc_diff_c10']:.3f} (mean clash obs={eval1['mean_c10_obs']:.2f} vs flip={eval1['mean_c10_flip']:.2f}, perm p={eval1['perm_p_c10']:.4g})")
    print(f"  Close/overlapping subset (n={eval1['close_subset']['n']}): Diff C=6 AUROC={eval1['close_subset']['auroc_diff_c6']:.3f} (p={eval1['close_subset']['perm_p_c6']:.4g}), Diff C=10 AUROC={eval1['close_subset']['auroc_diff_c10']:.3f} (p={eval1['close_subset']['perm_p_c10']:.4g})")
    print(f"  PFMC2 v0.3 compatible rate: balanced obs={eval1['obs_bal_ok_pct']}% vs flip={eval1['flip_bal_ok_pct']}% | strict obs={eval1['obs_str_ok_pct']}% vs flip={eval1['flip_str_ok_pct']}%")

    print("\n=== EVAL 2: TIGHT SHIFTED DECOYS (-5..+5 bp) & OVERLAPPING RESCUE ===")
    print(f"  AUROC vs tight shifts: 1D PFM={eval2['auroc_1d_pfm_ov']:.3f} | 1D DNA-contact={eval2['auroc_1d_dna_ov']:.3f} | Diff C=6={eval2['auroc_diff_c6']:.3f} | Diff C=10={eval2['auroc_diff_c10']:.3f}")
    print(f"  Overlapping CAP-SELEX rescued by 3D footprint: PFM>=1bp: {ov1_rescued_bal}/{len(ov1)} ({100*ov1_rescued_bal/max(1,len(ov1)):.1f}%) | PFM>=2bp: {ov2_rescued_bal}/{len(ov2)} bal, {ov2_rescued_str}/{len(ov2)} strict")
    print(f"  Zero-shot opposite_groove_cooccupancy hits ({len(opp_grv_hits)}): {eval2['opposite_groove_examples']}")

    print("\n  Breakdown by CAP-SELEX type:")
    type_summary = {}
    for tp, items in sorted(by_type.items(), key=lambda kv: -len(kv[1])):
        ok_b = sum(1 for x in items if not x["bal_clash"])
        ok_s = sum(1 for x in items if not x["str_clash"])
        c6_o = float(np.mean([x["obs_c6"] for x in items]))
        c6_f = float(np.mean([x["flip_c6_mean"] for x in items]))
        type_summary[tp] = dict(n=len(items), bal_ok_pct=round(100*ok_b/len(items), 1), str_ok_pct=round(100*ok_s/len(items), 1), c6_obs=round(c6_o, 2), c6_flip=round(c6_f, 2))
        print(f"    {tp:12s} (n={len(items):2d}): bal_ok={100*ok_b/len(items):5.1f}% str_ok={100*ok_s/len(items):5.1f}% | C6 obs={c6_o:.2f} vs flip={c6_f:.2f}")

    print("\n  Breakdown by TF family pair (n >= 3):")
    fam_summary = {}
    for fp_name, items in sorted(by_fam.items(), key=lambda kv: -len(kv[1])):
        if len(items) < 3:
            continue
        ok_b = sum(1 for x in items if not x["bal_clash"])
        c6_o = float(np.mean([x["obs_c6"] for x in items]))
        c6_f = float(np.mean([x["flip_c6_mean"] for x in items]))
        fam_summary[fp_name] = dict(n=len(items), bal_ok_pct=round(100*ok_b/len(items), 1), c6_obs=round(c6_o, 2), c6_flip=round(c6_f, 2))
        print(f"    {fp_name:32s} (n={len(items):2d}): bal_ok={100*ok_b/len(items):5.1f}% | C6 obs={c6_o:.2f} vs flip={c6_f:.2f}")

    # ---- Evaluation 3: 5-fold UNSEEN-PAIR CV with Boltzmann CNN vs Unconstrained CNN ----
    cv_res = None
    if not args.skip_cv and len(aligned) >= 15:
        print("\n=== EVAL 3: 5-FOLD HELD-OUT UNSEEN-PAIR CV ON REAL CAP-SELEX ===", flush=True)
        cv_res = run_capselex_cnn_cv(aligned, best_fps, seed=11)
        for mname, d in cv_res["models"].items():
            print(f"  {mname:26s} | AUROC all={d['auroc_all']:.3f} | same-dg orient={d['auroc_same_dg_orientation']:.3f} (within-motif={d['within_motif_orient_auroc']:.3f}, p={d['within_motif_orient_p']:.4g}) | shifted={d['auroc_shifted']:.3f}", flush=True)

    out_obj = dict(
        elapsed_s=round(time.monotonic() - t0, 1),
        n_capselex_candidates=len(cap_rows),
        skipped=dict(skipped),
        eval1_matched_spacing_orientation=eval1,
        eval2_tight_shifts_and_rescue=eval2,
        by_type=type_summary,
        by_family_pair=fam_summary,
        eval3_unseen_pair_cv=cv_res,
        aligned_motifs=[{k: v for k, v in x.items() if k not in ("flip_c6", "flip_c10", "flip_bal_clash", "flip_str_clash", "sh_c6", "sh_c10", "sh_pfm_ov", "sh_dna_ov", "sh_bal_clash")} for x in aligned],
    )
    (args.out / "capselex_benchmark.json").write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"\nCompleted CAP-SELEX benchmark in {out_obj['elapsed_s']}s -> {args.out / 'capselex_benchmark.json'}", flush=True)


if __name__ == "__main__":
    main()
