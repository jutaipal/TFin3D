#!/usr/bin/env python3
"""Unified GM12878 chr20 Fiber-seq Suite:
  Stage 1: Physical sign constraint (enforce_nuc_blocking=True) + all 121 unique atlas_v03 TFs
           + Single-molecule positioned-dyad 1KX5 3D vs 1D test (empirical 1KX5-to-Fiber-seq alignment!)
  Stage 2: Zero-shot phased diploid heterozygous SNP allelic Fiber-seq VEP benchmark (HP=1 vs HP=2)
  Stage 3: Active 16-dinucleotide .admc3 scanner vs mononucleotide .pfmc3 head-to-head
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fiberseq_layer import FiberSeq3DModel, fiberseq_masked_bce_loss, split_x8_tensor
from pilot_fiberseq_gm12878 import _eval_predictions, _smooth_50bp
from pilot_nucleosome_3d import build_pwm_kernels, pearson_r
from torch_diff_footprint import DEFAULT_NUCLEOSOME_FOOTPRINT_PATH, Nucleosome3DCompetitionField, load_nucleosome_footprint_json

BASE = Path(__file__).resolve().parent
DEFAULT_ATLAS = BASE / "atlas_v03" / "atlas_v03_compact.json"
DEFAULT_LOCUS_DATA = Path("/tmp/tfin3d_fiberseq/gm12878_chr20_1kb.npz")
DEFAULT_SM_DATA = Path("/tmp/tfin3d_fiberseq/gm12878_single_mol_500bp.npz")
DEFAULT_VEP_DATA = Path("/tmp/tfin3d_fiberseq/gm12878_chr20_het_snps_vep.npz")
DEFAULT_PRECOMP_121 = Path("/tmp/tfin3d_fiberseq/gm12878_precomp_121tf_500bp.npz")
DEFAULT_ARM_DIR = Path("/tmp/tfin3d_fiberseq/suite_121tf_arms")
DEFAULT_OUT_JSON = BASE / "diff_footprint_pilot" / "fiberseq_121tf_vep_admc3_results.json"

LOCUS_ARMS = (
    "121tf_4base_no_nuc",
    "121tf_4base_1d",
    "121tf_4base_3d_pfmc3",
    "121tf_4base_3d_admc3",
    "121tf_5base_3d_pfmc3",
    "121tf_5base_3d_admc3",
)
SM_ARMS = ("sm_1d_two_zone", "sm_3d_1kx5_c10")


def load_all_unique_tfs_panel(atlas_path: Path) -> tuple[list[str], list[np.ndarray], list[dict]]:
    """Load all 121 unique human TFs from atlas_v03_compact.json (preferring Tier 1 -> 2 -> 3)."""
    entries = json.loads(atlas_path.read_text())["entries"]
    entries.sort(key=lambda e: (int(e["tier"]), e["motif_id"], e["tf"]))
    tfs, pfms, fps = [], [], []
    seen = set()
    for e in entries:
        if e["tf"] in seen:
            continue
        seen.add(e["tf"])
        tfs.append(e["tf"])
        pfms.append(np.asarray(e["pfm"], dtype=np.float64))
        fps.append(e["footprint"])
    return tfs, pfms, fps


def parse_locus_arm(arm: str) -> tuple[str, bool, str, bool]:
    """Return (input_mode, use_nucleosome, nucleosome_mode, use_dinuc)."""
    input_mode = "5base" if "_5base_" in arm else "4base"
    use_dinuc = arm.endswith("_admc3")
    if arm.endswith("_no_nuc"):
        return input_mode, False, "crystal_3d", use_dinuc
    if "_1d" in arm:
        return input_mode, True, "1d_two_zone", use_dinuc
    return input_mode, True, "crystal_3d", use_dinuc


def spearman_r(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return pearson_r(rx, ry)


def auroc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_t = (y_true > 0.5).astype(np.int64)
    n_pos = int(y_t.sum())
    n_neg = len(y_t) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_t) + 1, dtype=np.float64)
    return float((ranks[y_t == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def precompute_121tf(
    locus_path: Path,
    atlas_path: Path,
    out_path: Path,
    *,
    n_train: int = 900,
    seed: int = 17,
) -> None:
    t0 = time.monotonic()
    torch.set_num_threads(1)
    d = np.load(locus_path, allow_pickle=True)
    rng = np.random.default_rng(seed)
    n_tr_full = len(d["tr_x8"])
    tr_idx = np.sort(rng.choice(n_tr_full, size=min(n_train, n_tr_full), replace=False))

    # Take central 500-bp crop [250:750] of each 1-kb tile (spans ~3 nucleosomes + regulatory element!)
    sl = slice(250, 750)
    tr_x8 = d["tr_x8"][tr_idx, :, sl].astype(np.float32)
    tr_mask = d["tr_mask"][tr_idx, :, sl].astype(np.float32)
    tr_nuc = d["tr_nuc"][tr_idx, sl].astype(np.float32)
    va_x8 = d["va_x8"][:, :, sl].astype(np.float32)
    va_mask = d["va_mask"][:, :, sl].astype(np.float32)
    va_nuc = d["va_nuc"][:, sl].astype(np.float32)
    te_x8 = d["te_x8"][:, :, sl].astype(np.float32)
    te_mask = d["te_mask"][:, :, sl].astype(np.float32)
    te_nuc = d["te_nuc"][:, sl].astype(np.float32)

    tfs, pfms, _ = load_all_unique_tfs_panel(atlas_path)
    W_pwm = build_pwm_kernels(pfms, k_len=21)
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
        f_arr = np.stack([np.concatenate(fl, axis=0) for fl in f_lists], axis=1).astype(np.float32)
        f5_arr = np.concatenate(f5_list, axis=0)[:, None, :].astype(np.float32)
        return a_arr, f_arr, f5_arr

    a_tr, f_tr, f5_tr = encode(tr_x8)
    a_va, f_va, f5_va = encode(va_x8)
    a_te, f_te, f5_te = encode(te_x8)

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
    )
    print(f"Precomputed 121-TF 500-bp dataset {out_path} in {time.monotonic() - t0:.1f}s | K={K}, tr={len(tr_x8)}, va={len(va_x8)}, te={len(te_x8)}", flush=True)


def _split_feats(f_b: torch.Tensor):
    return (f_b[:, 0:1, :], f_b[:, 1:2, :], f_b[:, 2:3, :], f_b[:, 3:4, :])


def run_locus_arm(
    arm: str,
    precomp_path: Path,
    atlas_path: Path,
    arm_dir: Path,
    *,
    epochs: int = 6,
    batch_size: int = 32,
    lr: float = 0.025,
    weight_decay: float = 1e-4,
    seed: int = 17,
) -> dict:
    t0 = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    input_mode, use_nuc, nuc_mode, use_dinuc = parse_locus_arm(arm)
    d = np.load(precomp_path, allow_pickle=True)
    tfs = d["tfs"].tolist()
    K = len(tfs)
    _, pfms, fps = load_all_unique_tfs_panel(atlas_path)
    W_pwm = build_pwm_kernels(pfms, k_len=21)

    tr_x8, tr_mask, tr_a, tr_f, tr_f5 = (torch.from_numpy(d[k]) for k in ("tr_x8", "tr_mask", "tr_a", "tr_f", "tr_f5"))
    va_x8, va_mask, va_a, va_f, va_f5 = (torch.from_numpy(d[k]) for k in ("va_x8", "va_mask", "va_a", "va_f", "va_f5"))
    te_x8, te_mask, te_a, te_f, te_f5 = (torch.from_numpy(d[k]) for k in ("te_x8", "te_mask", "te_a", "te_f", "te_f5"))

    model = FiberSeq3DModel(
        W_pwm,
        fps,
        pwm_means=torch.from_numpy(d["pwm_means"]),
        pwm_stds=torch.from_numpy(d["pwm_stds"]),
        input_mode=input_mode,
        use_dinuc=use_dinuc,
        use_nucleosome=use_nuc,
        nucleosome_mode=nuc_mode,
        decouple_active_eviction=True,
        enforce_nuc_blocking=True,  # Physical sign constraint: nucleosomes ONLY block m6A!
        init_alpha_nuc=0.05,
        train_footprints=False,
        seed=seed,
    )
    with torch.no_grad():
        if use_nuc and model.coocc.nucleosome is not None:
            # Neutral in-vivo GC init so enforce_nuc_blocking learns true in-vivo human nucleosome sign cleanly.
            model.coocc.nucleosome.w_gc.fill_(0.0)
            xs0, _, x50 = split_x8_tensor(tr_x8[:64])
            mu0 = model.calibrate_nucleosome(
                xs0,
                x_5mc=x50 if input_mode == "5base" else None,
                a_seq_precomp=tr_a[:64],
                nuc_seq_feats=_split_feats(tr_f[:64]),
                f_5mc=tr_f5[:64] if input_mode == "5base" else None,
            )
            print(f"[{arm}] calibrated mu_nuc = {mu0:.3f} (enforce_nuc_blocking=True, use_dinuc={use_dinuc})", flush=True)

    # Slight L2 regularization on W_dinuc_fwd / W_5mc_fwd to prevent overfitting 16-dinuc x 121 TFs
    dinuc_params = [p for n, p in model.named_parameters() if p.requires_grad and ("W_dinuc" in n or "W_5mc" in n)]
    other_params = [p for n, p in model.named_parameters() if p.requires_grad and not ("W_dinuc" in n or "W_5mc" in n)]
    opt = torch.optim.AdamW([
        {"params": other_params, "lr": lr, "weight_decay": weight_decay},
        {"params": dinuc_params, "lr": lr * 0.5, "weight_decay": 1e-2},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)

    @torch.no_grad()
    def predict_split(x8_t, a_t, f_t, f5_t):
        model.eval()
        lg_l, cov_l = [], []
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
            lg_l.append(lg.numpy())
            if "cov_nuc" in info:
                cov_l.append(info["cov_nuc"].numpy())
        return np.concatenate(lg_l, axis=0), (np.concatenate(cov_l, axis=0) if cov_l else None)

    best_val_bce = 1e9
    best_state = None
    N_tr = len(tr_x8)
    for ep in range(1, epochs + 1):
        ep_t0 = time.monotonic()
        model.train()
        perm = rng.permutation(N_tr)
        loss_sum, nb = 0.0, 0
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
            nb += 1
        sched.step()

        va_lg, va_cov = predict_split(va_x8, va_a, va_f, va_f5)
        va_m = _eval_predictions(va_lg, d["va_x8"], d["va_mask"], d["va_nuc"], va_cov, input_mode)
        if va_m["m6a_bce"] < best_val_bce:
            best_val_bce = va_m["m6a_bce"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        extra = ""
        if use_nuc and model.coocc.nucleosome is not None:
            nuc = model.coocc.nucleosome
            extra = f" | w_gc={float(nuc.w_gc.detach()):+.2f} arm_mk={float(nuc.w_arm_mask().detach()):.2f}"
            if nuc.w_5mc is not None:
                extra += f" w5mc={float(nuc.w_5mc.detach()):+.2f}"
        print(
            f"[{arm}] ep {ep}/{epochs} | tr={loss_sum/nb:.4f} | val bce={va_m['m6a_bce']:.4f} "
            f"bp_r={va_m['m6a_bp_r']:.4f} acc50={va_m['acc50_pooled_r']:.4f} "
            f"cov_vs_ft_nuc={va_m['internal_cov_nuc_vs_fibertools_r']} | {time.monotonic()-ep_t0:.1f}s{extra}",
            flush=True,
        )

    assert best_state is not None
    model.load_state_dict(best_state)
    te_lg, te_cov = predict_split(te_x8, te_a, te_f, te_f5)
    te_m = _eval_predictions(te_lg, d["te_x8"], d["te_mask"], d["te_nuc"], te_cov, input_mode)

    learned = {"n_trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad)}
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
        }

    arm_dir.mkdir(parents=True, exist_ok=True)
    np.save(arm_dir / f"logits_{arm}.npy", te_lg.astype(np.float32))
    if te_cov is not None:
        np.save(arm_dir / f"cov_{arm}.npy", te_cov.astype(np.float32))
    torch.save(best_state, arm_dir / f"state_{arm}.pt")
    res = {"arm": arm, "elapsed_s": round(time.monotonic() - t0, 1), "test": te_m, "learned": learned}
    (arm_dir / f"arm_{arm}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[{arm}] DONE in {res['elapsed_s']}s | TEST {te_m}", flush=True)
    return res


def run_single_molecule_arm(
    arm: str,
    sm_path: Path,
    atlas_path: Path,
    arm_dir: Path,
    *,
    epochs: int = 8,
    batch_size: int = 32,
    lr: float = 0.03,
    seed: int = 17,
) -> dict:
    """Single-molecule positioned-dyad test (1d_two_zone vs 3d_1kx5_c10) with ZERO dyad jitter!"""
    t0 = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    nuc_mode = "crystal_3d" if "3d" in arm else "1d_two_zone"
    d = np.load(sm_path, allow_pickle=True)
    # Use compact 16 top diverse TFs (or 48 Tier-1 TFs) so single-molecule positioned-dyad runs in ~90s!
    from pilot_nucleosome_3d import load_tier1_panel
    tfs, pfms, fps = load_tier1_panel(atlas_path, max_k=32)
    W_pwm = build_pwm_kernels(pfms, k_len=21)

    tr_x8, tr_mask, tr_dyad = torch.from_numpy(d["tr_x8"]), torch.from_numpy(d["tr_mask"]), torch.from_numpy(d["tr_dyad"])
    va_x8, va_mask, va_dyad = torch.from_numpy(d["va_x8"]), torch.from_numpy(d["va_mask"]), torch.from_numpy(d["va_dyad"])
    te_x8, te_mask, te_dyad = torch.from_numpy(d["te_x8"]), torch.from_numpy(d["te_mask"]), torch.from_numpy(d["te_dyad"])

    # Convert crisp single-molecule dyad positions {0, 1} into pinned log_w_nuc_override:
    # +6.0 at exact called single-molecule dyad, -12.0 elsewhere -> zero dyad sliding jitter!
    def dyad_to_logw(dyad_t: torch.Tensor) -> torch.Tensor:
        return (dyad_t.unsqueeze(1) * 18.0 - 12.0)

    tr_lw, va_lw, te_lw = dyad_to_logw(tr_dyad), dyad_to_logw(va_dyad), dyad_to_logw(te_dyad)

    # Precompute PWM scores on single molecules
    with torch.no_grad():
        def scan_split(x8_t):
            out = []
            for s0 in range(0, len(x8_t), 64):
                out.append(F.conv1d(x8_t[s0 : s0 + 64, 0:4, :], W_pwm, padding=10))
            return torch.cat(out, dim=0)
        tr_a, va_a, te_a = scan_split(tr_x8), scan_split(va_x8), scan_split(te_x8)
        K = len(tfs)
        for k in range(K):
            vals = torch.cat([tr_a[:, k, :], tr_a[:, K + k, :]], dim=0)
            m, s = vals.mean(), vals.std().clamp_min(1e-4)
            for arr in (tr_a, va_a, te_a):
                arr[:, k, :] = (arr[:, k, :] - m) / s - 2.5
                arr[:, K + k, :] = (arr[:, K + k, :] - m) / s - 2.5

    model = FiberSeq3DModel(
        W_pwm,
        fps,
        input_mode="5base",  # score strictly binary mA / TomA (no 5mC target needed on single reads)
        use_nucleosome=True,
        nucleosome_mode=nuc_mode,
        decouple_active_eviction=True,
        enforce_nuc_blocking=True,
        init_alpha_nuc=0.2,
        train_footprints=False,
        seed=seed,
    )
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)

    @torch.no_grad()
    def eval_split(x8_t, mask_t, a_t, lw_t, dyad_np, nuc_np):
        model.eval()
        lg_l = []
        for s0 in range(0, len(x8_t), 64):
            lg, _ = model(x8_t[s0 : s0 + 64, 0:4, :], a_seq_precomp=a_t[s0 : s0 + 64], log_w_nuc_override=lw_t[s0 : s0 + 64])
            lg_l.append(lg.numpy())
        lg_np = np.concatenate(lg_l, axis=0)
        pr_np = 1.0 / (1.0 + np.exp(-np.clip(lg_np, -20.0, 20.0)))
        y_np = x8_t[:, 4:6, :].numpy()
        m_np = mask_t[:, 0:2, :].numpy() > 0.5
        l_m6a = lg_np[:, 0:2, :][m_np]
        y_m6a = y_np[m_np]
        p_m6a = pr_np[:, 0:2, :][m_np]
        bce_all = float(np.mean(np.maximum(l_m6a, 0.0) - l_m6a * y_m6a + np.log1p(np.exp(-np.abs(l_m6a)))))
        auc_all = auroc_binary(y_m6a, p_m6a)

        # Zone-specific single-molecule metrics around positioned dyads:
        #   inner core |d| <= 36 vs outer peelable arms 37 <= |d| <= 73 vs linkers
        d_dist = np.full(dyad_np.shape, 999, dtype=np.int32)
        for i in range(len(dyad_np)):
            ds = np.flatnonzero(dyad_np[i] > 0.5)
            if len(ds) > 0:
                grid = np.arange(dyad_np.shape[1])[:, None]
                d_dist[i] = np.min(np.abs(grid - ds[None, :]), axis=1)
        m_zone = np.broadcast_to((d_dist <= 73)[:, None, :], m_np.shape) & m_np
        m_arm = np.broadcast_to(((d_dist > 36) & (d_dist <= 73))[:, None, :], m_np.shape) & m_np
        l_z = lg_np[:, 0:2, :][m_zone]; y_z = y_np[m_zone]; p_z = pr_np[:, 0:2, :][m_zone]
        l_a = lg_np[:, 0:2, :][m_arm]; y_a = y_np[m_arm]; p_a = pr_np[:, 0:2, :][m_arm]
        bce_in_nuc = float(np.mean(np.maximum(l_z, 0.0) - l_z * y_z + np.log1p(np.exp(-np.abs(l_z)))))
        auc_in_nuc = auroc_binary(y_z, p_z)
        bce_arm = float(np.mean(np.maximum(l_a, 0.0) - l_a * y_a + np.log1p(np.exp(-np.abs(l_a)))))
        auc_arm = auroc_binary(y_a, p_a)
        return {
            "bce_all": round(bce_all, 5),
            "auroc_all": round(auc_all, 5),
            "bce_in_147bp": round(bce_in_nuc, 5),
            "auroc_in_147bp": round(auc_in_nuc, 5),
            "bce_outer36_arm": round(bce_arm, 5),
            "auroc_outer36_arm": round(auc_arm, 5),
        }, lg_np

    best_bce = 1e9
    best_state = None
    N_tr = len(tr_x8)
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(N_tr)
        for s0 in range(0, N_tr, batch_size):
            idx = perm[s0 : s0 + batch_size]
            opt.zero_grad(set_to_none=True)
            lg, _ = model(tr_x8[idx, 0:4, :], a_seq_precomp=tr_a[idx], log_w_nuc_override=tr_lw[idx])
            loss, _ = fiberseq_masked_bce_loss(lg, tr_x8[idx, 4:8, :], tr_mask[idx], input_mode="5base")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        va_m, _ = eval_split(va_x8, va_mask, va_a, va_lw, d["va_dyad"], d["va_nuc"])
        if va_m["bce_all"] < best_bce:
            best_bce = va_m["bce_all"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        nuc = model.coocc.nucleosome
        print(f"[{arm}] ep {ep}/{epochs} | val bce={va_m['bce_all']:.5f} auc={va_m['auroc_all']:.4f} auc_147={va_m['auroc_in_147bp']:.4f} arm_mk={float(nuc.w_arm_mask().detach()):.3f}", flush=True)

    assert best_state is not None
    model.load_state_dict(best_state)
    te_m, te_lg = eval_split(te_x8, te_mask, te_a, te_lw, d["te_dyad"], d["te_nuc"])
    nuc = model.coocc.nucleosome
    res = {
        "arm": arm,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "test": te_m,
        "learned_nuc": {
            "w_arm_mask": round(float(nuc.w_arm_mask().detach()), 4),
            "w_gyre": None if nuc.w_gyre() is None else round(float(nuc.w_gyre().detach()), 4),
        },
    }
    arm_dir.mkdir(parents=True, exist_ok=True)
    np.save(arm_dir / f"logits_{arm}.npy", te_lg.astype(np.float32))
    (arm_dir / f"arm_{arm}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"[{arm}] DONE in {res['elapsed_s']}s | TEST {te_m}", flush=True)
    return res


def empirical_1kx5_single_mol_audit(sm_path: Path) -> dict:
    """Direct zero-parameter comparison of empirical GM12878 single-molecule mA/TomA(d) vs PDB 1KX5!"""
    d = np.load(sm_path, allow_pickle=True)
    x8 = np.concatenate([d["tr_x8"], d["va_x8"], d["te_x8"]], axis=0)
    dyad = np.concatenate([d["tr_dyad"], d["va_dyad"], d["te_dyad"]], axis=0)

    # Accumulate mA and TomA at exact offset d in [-73, +73] from every called single-molecule dyad!
    ma_s, ma_n = np.zeros(147), np.zeros(147)
    ta_s, ta_n = np.zeros(147), np.zeros(147)
    n_dyads = 0
    for i in range(len(x8)):
        for c in np.flatnonzero(dyad[i] > 0.5):
            if c < 73 or c + 74 > x8.shape[2]:
                continue
            sl = x8[i, :, c - 73 : c + 74]  # [8, 147]
            ma_s += sl[4] * sl[0]
            ma_n += sl[0]
            ta_s += sl[5] * sl[3]
            ta_n += sl[3]
            n_dyads += 1
    ma_prof = ma_s / np.maximum(ma_n, 1.0)
    ta_prof = ta_s / np.maximum(ta_n, 1.0)
    m6a_prof = (ma_s + ta_s) / np.maximum(ma_n + ta_n, 1.0)

    nuc1kx5 = load_nucleosome_footprint_json(DEFAULT_NUCLEOSOME_FOOTPRINT_PATH)
    F_core = np.asarray(nuc1kx5["F_core"])
    F_arm = np.asarray(nuc1kx5["F_arm"])
    F_gyre = np.asarray(nuc1kx5["F_gyre"])
    hist_total = (F_core + 0.5 * F_arm + 0.7 * F_gyre).mean(axis=0)  # [147]
    d_grid = np.arange(-73, 74)
    inner = np.abs(d_grid) <= 36
    outer = (np.abs(d_grid) > 36) & (np.abs(d_grid) <= 73)

    return {
        "n_aligned_single_mol_nucleosomes": int(n_dyads),
        "m6a_rate_inner_core_le36": round(float(m6a_prof[inner].mean()), 5),
        "m6a_rate_outer_arm_37_73": round(float(m6a_prof[outer].mean()), 5),
        "outer_vs_inner_breathing_ratio": round(float(m6a_prof[outer].mean() / max(float(m6a_prof[inner].mean()), 1e-6)), 2),
        "corr_empirical_m6a_vs_1kx5_steric": round(pearson_r(m6a_prof, hist_total), 4),
        "corr_mA_vs_rev_TomA_dyad_symmetry": round(pearson_r(ma_prof, ta_prof[::-1]), 4),
    }


def evaluate_vep_and_summarize(
    precomp_path: Path,
    sm_path: Path,
    vep_path: Path,
    atlas_path: Path,
    arm_dir: Path,
    out_json: Path,
) -> None:
    torch.set_num_threads(1)
    d_pre = np.load(precomp_path, allow_pickle=True)
    d_vep = np.load(vep_path, allow_pickle=True)
    tfs, pfms, fps = load_all_unique_tfs_panel(atlas_path)
    W_pwm = build_pwm_kernels(pfms, k_len=21)
    pwm_means = torch.from_numpy(d_pre["pwm_means"])
    pwm_stds = torch.from_numpy(d_pre["pwm_stds"])

    x8_hp1 = torch.from_numpy(d_vep["x8_hp1"])
    x8_hp2 = torch.from_numpy(d_vep["x8_hp2"])
    y_delta = d_vep["delta_acc100"]
    d_5mc = d_vep["delta_5mc100"]
    N_snps = len(y_delta)
    c_sl = slice(200, 300)  # central 100 bp around the SNP (pos 250)

    locus_results = {}
    vep_results = {}
    vep_preds = {}

    for arm in LOCUS_ARMS:
        locus_results[arm] = json.loads((arm_dir / f"arm_{arm}.json").read_text())
        input_mode, use_nuc, nuc_mode, use_dinuc = parse_locus_arm(arm)
        model = FiberSeq3DModel(
            W_pwm,
            fps,
            pwm_means=pwm_means,
            pwm_stds=pwm_stds,
            input_mode=input_mode,
            use_dinuc=use_dinuc,
            use_nucleosome=use_nuc,
            nucleosome_mode=nuc_mode,
            decouple_active_eviction=True,
            enforce_nuc_blocking=True,
            train_footprints=False,
        )
        model.load_state_dict(torch.load(arm_dir / f"state_{arm}.pt", map_location="cpu", weights_only=True))
        model.eval()

        def pred_acc100(x8_t: torch.Tensor) -> np.ndarray:
            accs = []
            with torch.no_grad():
                for s0 in range(0, len(x8_t), 64):
                    xb = x8_t[s0 : s0 + 64]
                    x_seq, _, x_5mc = split_x8_tensor(xb)
                    lg, _ = model(x_seq, x_5mc=x_5mc if input_mode == "5base" else None)
                    pr = torch.sigmoid(lg[:, 0:2, c_sl]).numpy()
                    at_m = np.stack([x_seq[:, 0, c_sl].numpy(), x_seq[:, 3, c_sl].numpy()], axis=1)
                    acc = (pr * at_m).sum(axis=(1, 2)) / np.maximum(at_m.sum(axis=(1, 2)), 1.0)
                    accs.append(acc)
            return np.concatenate(accs, axis=0)

        p1 = pred_acc100(x8_hp1)
        p2 = pred_acc100(x8_hp2)
        dp = p2 - p1
        vep_preds[arm] = dp

        strong = np.abs(y_delta) >= 0.10
        epi_hi = np.abs(d_5mc) >= 0.15
        epi_lo = np.abs(d_5mc) < 0.05
        vep_results[arm] = {
            "all_snps_pearson_r": round(pearson_r(y_delta, dp), 5),
            "all_snps_spearman_rho": round(spearman_r(y_delta, dp), 5),
            "strong_allelic_n": int(strong.sum()),
            "strong_allelic_pearson_r": round(pearson_r(y_delta[strong], dp[strong]), 5) if int(strong.sum()) >= 5 else None,
            "strong_allelic_sign_acc": round(float(np.mean(np.sign(dp[strong]) == np.sign(y_delta[strong]))), 4) if int(strong.sum()) >= 5 else None,
            "low_d5mc_genetic_snps_r": round(pearson_r(y_delta[epi_lo], dp[epi_lo]), 5) if int(epi_lo.sum()) >= 10 else None,
            "high_d5mc_epigenetic_snps_r": round(pearson_r(y_delta[epi_hi], dp[epi_hi]), 5) if int(epi_hi.sum()) >= 10 else None,
        }

    # Paired bootstrap on VEP delta_acc100 Pearson r (B=1,000 over N_snps)
    rng = np.random.default_rng(42)
    bidx = rng.integers(0, N_snps, size=(1000, N_snps))
    vep_boot = []
    for a, b in [
        ("121tf_4base_no_nuc", "121tf_4base_1d"),
        ("121tf_4base_no_nuc", "121tf_4base_3d_pfmc3"),
        ("121tf_4base_3d_pfmc3", "121tf_4base_3d_admc3"),
        ("121tf_4base_3d_pfmc3", "121tf_5base_3d_pfmc3"),
        ("121tf_5base_3d_pfmc3", "121tf_5base_3d_admc3"),
        ("121tf_4base_no_nuc", "121tf_5base_3d_admc3"),
    ]:
        obs = pearson_r(y_delta, vep_preds[b]) - pearson_r(y_delta, vep_preds[a])
        ds = np.array([pearson_r(y_delta[i], vep_preds[b][i]) - pearson_r(y_delta[i], vep_preds[a][i]) for i in bidx])
        se = float(ds.std(ddof=1))
        vep_boot.append({
            "comparison": f"{b} - {a}",
            "delta_vep_r": round(obs, 5),
            "se": round(se, 5),
            "z": round(obs / max(se, 1e-12), 2),
        })

    # Single-molecule results + empirical 1KX5 dyad alignment audit
    sm_results = {arm: json.loads((arm_dir / f"arm_{arm}.json").read_text()) for arm in SM_ARMS}
    emp_1kx5 = empirical_1kx5_single_mol_audit(sm_path)

    summary = {
        "n_unique_tfs": len(tfs),
        "locus_121tf_enforce_blocking": locus_results,
        "single_molecule_positioned_dyad": sm_results,
        "empirical_1kx5_vs_gm12878_single_mol": emp_1kx5,
        "het_snp_allelic_vep_qc": json.loads(str(d_vep["stats_json"])),
        "het_snp_allelic_vep": vep_results,
        "het_snp_vep_bootstrap": vep_boot,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== STAGE 1: 121-TF GM12878 chr20 Fiber-seq (enforce_nuc_blocking=True, N_test=800 x 500bp) ===")
    for arm in LOCUS_ARMS:
        t = locus_results[arm]["test"]
        print(f"  {arm:24s}: m6a_bce={t['m6a_bce']:.5f} bp_r={t['m6a_bp_r']:.4f} acc50={t['acc50_pooled_r']:.4f} m5c_r={t['m5c_bp_r']} | cov_vs_ft_nuc={t['internal_cov_nuc_vs_fibertools_r']}")

    print("\n=== STAGE 1b: Single-Molecule Positioned-Dyad (Zero Dyad Jitter, N_test=600 single fibers) ===")
    for arm in SM_ARMS:
        print(f"  {arm:18s}: {sm_results[arm]['test']} | {sm_results[arm]['learned_nuc']}")
    print("  Empirical 1KX5 vs GM12878 single-mol dyads:", emp_1kx5)

    print(f"\n=== STAGE 2 & 3: Zero-Shot Phased Diploid Het-SNP Allelic VEP (chr20:49-63 Mb, N={N_snps} SNPs) ===")
    for arm in LOCUS_ARMS:
        print(f"  {arm:24s}: {vep_results[arm]}")
    print("\nVEP Paired Bootstrap (B=1,000):")
    for c in vep_boot:
        print(f"  {c['comparison']:46s}: delta_r={c['delta_vep_r']:+.5f} (SE={c['se']:.5f}, z={c['z']:+.2f})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, choices=["precompute", "summarize", *LOCUS_ARMS, *SM_ARMS])
    ap.add_argument("--locus-data", type=Path, default=DEFAULT_LOCUS_DATA)
    ap.add_argument("--sm-data", type=Path, default=DEFAULT_SM_DATA)
    ap.add_argument("--vep-data", type=Path, default=DEFAULT_VEP_DATA)
    ap.add_argument("--atlas", type=Path, default=DEFAULT_ATLAS)
    ap.add_argument("--precomp", type=Path, default=DEFAULT_PRECOMP_121)
    ap.add_argument("--arm-dir", type=Path, default=DEFAULT_ARM_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    if args.arm == "precompute":
        precompute_121tf(args.locus_data, args.atlas, args.precomp, seed=args.seed)
    elif args.arm == "summarize":
        evaluate_vep_and_summarize(args.precomp, args.sm_data, args.vep_data, args.atlas, args.arm_dir, args.out)
    elif args.arm in SM_ARMS:
        run_single_molecule_arm(args.arm, args.sm_data, args.atlas, args.arm_dir, epochs=args.epochs, seed=args.seed)
    else:
        run_locus_arm(args.arm, args.precomp, args.atlas, args.arm_dir, epochs=args.epochs, seed=args.seed)


if __name__ == "__main__":
    main()
