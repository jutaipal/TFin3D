#!/usr/bin/env python3
"""Single-molecule `.fmol` & Joint Single-Molecule + Allelic-Contrast Fiber-seq Benchmark for TFin3D.

Streams zero-copy flat mmap `.fmol` single-molecule chromatin fibers (512-bp individual fibers with
exact binary mA/TomA, 5mC, fibertools ns/nl nucleosome footprints & dyads, and as/al MSP patches)
alongside flat mmap `.fseq` diploid het-SNP allelic contrasts (`1 KB/pair`).

Runs two controlled scientific suites on strictly non-overlapping GM12878 chr20 splits
(Train 1-41 Mb | Val 42-48 Mb | Test 49-63 Mb):
  - Suite 2A (Conditioned single-molecule positioned-dyad physics):
      Conditions the 3D 1KX5 vs 1D nucleosome field on observed single-fiber dyads to measure
      intra-nucleosome outer-36bp breathing & rotational phase prediction on held-out molecules.
  - Suite 2B (Unsupervised single-molecule + Joint Single-Molecule & Allelic-Contrast training):
      Tests whether training directly on single-molecule fibers (with or without auxiliary ns/nl
      occupancy supervision) and jointly with diploid allelic contrasts improves all three held-out
      benchmarks simultaneously: single-molecule binary m6A/nucleosome calling, 6,039 diploid
      het-SNP VEP, and 800 genome-wide locus windows.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fiberseq_layer import (
    FiberSeq3DModel,
    fiberseq_allelic_contrast_loss,
    fiberseq_masked_bce_loss,
    maybe_compile_model,
    pred_m6a_window_acc,
    split_x8_tensor,
)
from fiberseq_mmap import (
    FmolMmapFile,
    build_fmol_mmap_dataloader,
    build_fseq_mmap_dataloader,
    unpack_fseq_u8_to_x8,
)
from pilot_fiberseq_121tf_vep_admc3 import (
    DEFAULT_ARM_DIR,
    DEFAULT_ATLAS,
    DEFAULT_PRECOMP_121,
    auroc_binary,
    load_all_unique_tfs_panel,
    parse_locus_arm,
)
from pilot_nucleosome_3d import build_pwm_kernels, pearson_r
from train_fiberseq_allelic import (
    _build_mask4,
    _rc_pair_batch,
    _split_nuc_f,
    compute_uniform_pwm_stats,
    evaluate_allelic_split,
    evaluate_locus_test,
    load_locus_anchor,
    load_split_from_fseq,
    paired_bootstrap_r,
)

BASE = Path(__file__).resolve().parent
DEFAULT_FMOL_DIR = Path("/tmp/tfin3d_fiberseq/chr20_fmol")
DEFAULT_FSEQ_DIR = Path("/tmp/tfin3d_fiberseq/chr20_fseq")
DEFAULT_OUT_DIR = Path("/tmp/tfin3d_fiberseq/single_mol_runs")
DEFAULT_OUT_JSON = BASE / "diff_footprint_pilot" / "fiberseq_single_mol_results.json"

# (run_name, base_arch, task_mode, use_signed_tf, use_aux_nuc_loss, use_allelic_joint, warm_start, n_steps)
SM_SUITE_ARMS = (
    # Suite 2A: Positioned-dyad single-molecule 3D 1KX5 vs 1D vs no_nuc
    ("sm_cond_no_nuc", "121tf_4base_no_nuc", "cond_dyad", True, False, False, False, 1),
    ("sm_cond_1d_two_zone", "121tf_4base_1d", "cond_dyad", True, False, False, False, 1),
    ("sm_cond_3d_1kx5_pfmc3", "121tf_4base_3d_pfmc3", "cond_dyad", True, False, False, False, 1),
    ("sm_cond_5base_3d_1kx5", "121tf_5base_3d_pfmc3", "cond_dyad", True, False, False, False, 1),
    ("sm_cond_5base_3d_admc3", "121tf_5base_3d_admc3", "cond_dyad", True, False, False, False, 1),
    # Suite 2B: Unconditioned single-molecule training & Joint Single-Mol + Allelic-Contrast
    ("sm_unsup_5base_3d_signed", "121tf_5base_3d_pfmc3", "uncond_sm", True, False, False, True, 1),
    ("sm_auxnuc_5base_3d_signed", "121tf_5base_3d_pfmc3", "uncond_sm", True, True, False, True, 1),
    ("joint_sm_allelic_5base_3d", "121tf_5base_3d_pfmc3", "joint_sm_allelic", True, True, True, True, 1),
    ("joint_sm_allelic_5base_3d_s2", "121tf_5base_3d_pfmc3", "joint_sm_allelic", True, True, True, True, 2),
    ("joint_sm_allelic_5base_admc3", "121tf_5base_3d_admc3", "joint_sm_allelic", True, True, True, True, 1),
)


def dyad_override_from_flags(nfg_u8: torch.Tensor) -> torch.Tensor:
    """Convert bit1 of `nuc_flags` (`[B, L]` uint8) into sharp `log_w_nuc_override` `[B, 1, L]`."""
    dyad = ((nfg_u8 & 2) != 0).to(dtype=torch.float32)  # [B, L]
    # Pin dyad probability ~1.0 at called fibertools dyads, ~0 elsewhere
    return (dyad * 16.0 - 8.0).unsqueeze(1)


def _aux_nuc_occupancy_loss(cov_nuc: torch.Tensor, nfg_u8: torch.Tensor) -> torch.Tensor:
    """BCE supervising predicted `cov_nuc` in (0, 1) against fibertools single-mol `in_nuc` (bit 0)."""
    target = ((nfg_u8 & 1) != 0).to(dtype=cov_nuc.dtype)
    p = cov_nuc.clamp(1e-5, 1.0 - 1e-5)
    return F.binary_cross_entropy(p, target)


@torch.no_grad()
def evaluate_single_mol_split(
    model: FiberSeq3DModel,
    mm: FmolMmapFile,
    *,
    input_mode: str,
    cond_dyad: bool,
    device: torch.device,
    use_amp: bool = False,
    max_eval: int = 3000,
    batch_size: int = 32,
) -> tuple[dict, np.ndarray]:
    """Evaluate single-molecule binary m6A BCE/AUROC/r, intra-nucleosome AUROC, and unsup nuc AUROC."""
    model.eval()
    N = min(len(mm), max_eval) if max_eval > 0 else len(mm)
    # Uniform stride across the file so all genomic regions in chr20:49-63 Mb are represented
    idx = np.linspace(0, len(mm) - 1, N, dtype=np.int64) if N < len(mm) else np.arange(len(mm), dtype=np.int64)

    all_y, all_p, all_l = [], [], []
    all_in_nuc, all_in_msp = [], []
    all_cov, all_nuc_true = [], []
    per_mol_bce = np.empty(N, dtype=np.float64)

    pos_out = 0
    for s0 in range(0, N, batch_size):
        s1 = min(s0 + batch_size, N)
        rec = mm.mmap[idx[s0:s1]]
        s_u8 = torch.from_numpy(np.array(rec["seq"], copy=True)).to(device, non_blocking=True)
        m_u8 = torch.from_numpy(np.array(rec["mod"], copy=True)).to(device, non_blocking=True)
        f_u8 = torch.from_numpy(np.array(rec["nuc_flags"], copy=True)).to(device, non_blocking=True)

        x8 = unpack_fseq_u8_to_x8(s_u8, m_u8)
        xs, y4, x5 = split_x8_tensor(x8)
        mask4 = _build_mask4(x8)
        ov = dyad_override_from_flags(f_u8) if cond_dyad else None

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            lg, _, info = model(
                xs,
                x_5mc=x5 if input_mode == "5base" else None,
                log_w_nuc_override=ov,
                dyad_norm=(1.0 if cond_dyad else None),
                return_details=True,
            )
        lg_f = lg.float()
        bce_map = F.binary_cross_entropy_with_logits(lg_f[:, 0:2, :], y4[:, 0:2, :], reduction="none")
        m_at = mask4[:, 0:2, :]
        mol_bce = (bce_map * m_at).sum(dim=(1, 2)) / m_at.sum(dim=(1, 2)).clamp_min(1.0)
        per_mol_bce[pos_out : pos_out + (s1 - s0)] = mol_bce.cpu().numpy()
        pos_out += s1 - s0

        m_bool = (m_at > 0.5).cpu().numpy()
        y_np = (y4[:, 0:2, :].cpu().numpy() > 0.5).astype(np.float32)
        l_np = lg_f[:, 0:2, :].cpu().numpy()
        p_np = 1.0 / (1.0 + np.exp(-np.clip(l_np, -20.0, 20.0)))
        in_nuc_2 = np.broadcast_to(((f_u8.cpu().numpy() & 1) != 0)[:, None, :], m_bool.shape)
        in_msp_2 = np.broadcast_to(((f_u8.cpu().numpy() & 4) != 0)[:, None, :], m_bool.shape)

        all_y.append(y_np[m_bool])
        all_p.append(p_np[m_bool])
        all_l.append(l_np[m_bool])
        all_in_nuc.append(in_nuc_2[m_bool])
        all_in_msp.append(in_msp_2[m_bool])
        if "cov_nuc" in info:
            all_cov.append(info["cov_nuc"].float().cpu().numpy().ravel())
            all_nuc_true.append(((f_u8.cpu().numpy() & 1) != 0).astype(np.float32).ravel())

    y_cat = np.concatenate(all_y)
    p_cat = np.concatenate(all_p)
    l_cat = np.concatenate(all_l)
    nuc_cat = np.concatenate(all_in_nuc)
    msp_cat = np.concatenate(all_in_msp)

    # Subsample up to 250k positions for fast exact AUROC
    rng = np.random.default_rng(17)
    sub = rng.choice(len(y_cat), size=min(250_000, len(y_cat)), replace=False)
    nuc_idx = np.flatnonzero(nuc_cat)
    nuc_sub = rng.choice(nuc_idx, size=min(150_000, len(nuc_idx)), replace=False) if len(nuc_idx) > 0 else nuc_idx
    msp_idx = np.flatnonzero(msp_cat)
    msp_sub = rng.choice(msp_idx, size=min(150_000, len(msp_idx)), replace=False) if len(msp_idx) > 0 else msp_idx

    bce_all = float(np.mean(np.maximum(l_cat, 0.0) - l_cat * y_cat + np.log1p(np.exp(-np.abs(l_cat)))))
    res = {
        "n_molecules": int(N),
        "m6a_bce": round(bce_all, 5),
        "m6a_auroc": round(auroc_binary(y_cat[sub], p_cat[sub]), 5),
        "m6a_bp_r": round(pearson_r(y_cat[sub], p_cat[sub]), 5),
        "in_nuc_m6a_auroc": round(auroc_binary(y_cat[nuc_sub], p_cat[nuc_sub]), 5) if len(nuc_sub) > 100 else None,
        "in_msp_m6a_auroc": round(auroc_binary(y_cat[msp_sub], p_cat[msp_sub]), 5) if len(msp_sub) > 100 else None,
    }
    if all_cov:
        cov_c = np.concatenate(all_cov)
        nt_c = np.concatenate(all_nuc_true)
        c_sub = rng.choice(len(cov_c), size=min(250_000, len(cov_c)), replace=False)
        res["sm_nuc_occ_r"] = round(pearson_r(nt_c[c_sub], cov_c[c_sub]), 5)
        res["sm_nuc_occ_auroc"] = round(auroc_binary(nt_c[c_sub], cov_c[c_sub]), 5)
    else:
        res["sm_nuc_occ_r"] = None
        res["sm_nuc_occ_auroc"] = None
    return res, per_mol_bce


def paired_bootstrap_mean_diff(a: np.ndarray, b: np.ndarray, *, B: int = 1000, seed: int = 17) -> dict:
    """Paired bootstrap of mean(a) - mean(b) (positive = b has lower BCE than a)."""
    rng = np.random.default_rng(seed)
    diff = a - b
    n = len(diff)
    obs = float(diff.mean())
    boots = np.empty(B, dtype=np.float64)
    for bi in range(B):
        idx = rng.integers(0, n, size=n)
        boots[bi] = float(diff[idx].mean())
    se = float(boots.std(ddof=1))
    return {
        "mean_base": round(float(a.mean()), 5),
        "mean_new": round(float(b.mean()), 5),
        "bce_improvement": round(obs, 5),
        "boot_se": round(se, 5),
        "z": round(obs / max(se, 1e-9), 2),
    }


def run_sm_arm(
    arm_spec: tuple,
    fmol_dir: Path,
    fseq_dir: Path,
    locus_anchor: dict[str, torch.Tensor],
    d_pre,
    W_pwm: torch.Tensor,
    fps: list[dict],
    pwm_means: torch.Tensor,
    pwm_stds: torch.Tensor,
    arm_dir: Path,
    out_dir: Path,
    *,
    epochs: int,
    epoch_mols: int,
    batch_size: int,
    io_workers: int,
    lr: float,
    seed: int,
    device: torch.device,
    use_amp: bool,
    max_eval_mols: int,
    learn_linker_edge: bool = False,
    use_compile: bool = False,
) -> tuple[dict, np.ndarray, np.ndarray | None]:
    run_name, base_arch, task_mode, use_signed, use_aux_nuc, use_allelic, warm_start, n_steps = arm_spec
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    input_mode, use_nuc, nuc_mode, use_dinuc = parse_locus_arm(base_arch)
    K = W_pwm.shape[0] // 2
    cond_dyad = (task_mode == "cond_dyad")

    model = FiberSeq3DModel(
        W_pwm,
        fps,
        pwm_means=pwm_means,
        pwm_stds=pwm_stds,
        input_mode=input_mode,
        use_dinuc=use_dinuc,
        use_signed_tf_open=use_signed,
        train_pwm_delta=False,
        use_nucleosome=use_nuc,
        nucleosome_mode=nuc_mode,
        decouple_active_eviction=True,
        enforce_nuc_blocking=True,
        learn_linker_edge=learn_linker_edge,
        init_alpha_nuc=0.25 if cond_dyad else 0.05,
        train_footprints=False,
        n_steps=n_steps,
        seed=seed,
    ).to(device)

    ckpt_path = arm_dir / f"state_{base_arch}.pt"
    if warm_start and ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True), strict=False)
    elif use_nuc and model.coocc.nucleosome is not None:
        with torch.no_grad():
            model.coocc.nucleosome.w_gc.fill_(0.0)
            if locus_anchor is not None:
                x0 = locus_anchor["x8"][:64].to(device)
                xs0, _, x50 = split_x8_tensor(x0)
                model.calibrate_nucleosome(
                    xs0,
                    x_5mc=x50 if input_mode == "5base" else None,
                    a_seq_precomp=locus_anchor["a"][:64].to(device),
                    nuc_seq_feats=_split_nuc_f(locus_anchor["f"][:64].to(device)),
                    f_5mc=locus_anchor["f5"][:64].to(device) if input_mode == "5base" else None,
                )
            else:
                mm_cal = FmolMmapFile(fmol_dir / "tr.fmol")
                n0 = min(64, len(mm_cal))
                rec0 = mm_cal.mmap[:n0]
                x0 = unpack_fseq_u8_to_x8(
                    torch.from_numpy(np.array(rec0["seq"], copy=True)).to(device),
                    torch.from_numpy(np.array(rec0["mod"], copy=True)).to(device),
                )
                xs0, _, x50 = split_x8_tensor(x0)
                model.calibrate_nucleosome(xs0, x_5mc=x50 if input_mode == "5base" else None)

    exec_model = maybe_compile_model(model, device, use_compile)
    is_compiled = exec_model is not model

    eff_lr = lr * (0.6 if warm_start else 1.5)
    reg_p = [p for n, p in model.named_parameters() if p.requires_grad and ("W_dinuc" in n or "W_5mc" in n)]
    sig_p = [p for n, p in model.named_parameters() if p.requires_grad and ("w_tf_open" in n or "raw_signed_patch" in n)]
    special = {id(p) for p in reg_p} | {id(p) for p in sig_p}
    other_p = [p for p in model.parameters() if p.requires_grad and id(p) not in special]
    groups = [{"params": other_p, "lr": eff_lr, "weight_decay": 1e-4}]
    if reg_p:
        groups.append({"params": reg_p, "lr": eff_lr * 0.5, "weight_decay": 2e-2})
    if sig_p:
        groups.append({"params": sig_p, "lr": eff_lr * 1.5, "weight_decay": 1e-3})
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=eff_lr * 0.1)

    sm_ds, sm_loader = build_fmol_mmap_dataloader(
        fmol_dir / "tr.fmol",
        batch_size=batch_size,
        num_workers=io_workers,
        prefetch_factor=4,
        pin_memory=(device.type == "cuda"),
        rc_augment=True,
        shuffle=True,
        max_mols_epoch=epoch_mols,
        seed=seed,
    )
    mm_va = FmolMmapFile(fmol_dir / "va.fmol")
    mm_te = FmolMmapFile(fmol_dir / "te.fmol")

    fseq_ds, fseq_loader = None, None
    fseq_va, fseq_te = None, None
    if not cond_dyad and (fseq_dir / "te.fseq").exists():
        fseq_va = load_split_from_fseq(fseq_dir / "va.fseq")
        fseq_te = load_split_from_fseq(fseq_dir / "te.fseq")
    if use_allelic and (fseq_dir / "tr.fseq").exists():
        fseq_ds, fseq_loader = build_fseq_mmap_dataloader(
            fseq_dir / "tr.fseq",
            batch_size=batch_size,
            num_workers=io_workers,
            prefetch_factor=4,
            pin_memory=(device.type == "cuda"),
            rc_augment=True,
            shuffle=True,
            max_pairs_epoch=epoch_mols,
            seed=seed + 31,
        )

    N_anc = len(locus_anchor["x8"]) if locus_anchor is not None else 0
    best_score = -1e9
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history = []
    tot_seqs = 0
    t_tr = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        sm_ds.set_epoch(ep)
        fseq_iter = None
        if fseq_loader is not None and fseq_ds is not None:
            fseq_ds.set_epoch(ep)
            fseq_iter = iter(fseq_loader)

        ep_loss = 0.0
        ep_sm = 0.0
        ep_nuc = 0.0
        ep_all = 0.0
        n_b = 0

        for s_u8, m_u8, f_u8 in sm_loader:
            s_d = s_u8.to(device, non_blocking=True)
            m_d = m_u8.to(device, non_blocking=True)
            f_d = f_u8.to(device, non_blocking=True)
            x8 = unpack_fseq_u8_to_x8(s_d, m_d)
            xs, y4, x5 = split_x8_tensor(x8)
            mask4 = _build_mask4(x8)
            ov = dyad_override_from_flags(f_d) if cond_dyad else None

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                lg, _, info = exec_model(
                    xs,
                    x_5mc=x5 if input_mode == "5base" else None,
                    log_w_nuc_override=ov,
                    dyad_norm=(1.0 if cond_dyad else None),
                    return_details=True,
                )
                loss_sm, _ = fiberseq_masked_bce_loss(lg.float(), y4, mask4, input_mode=input_mode)
                loss = loss_sm

                l_nuc_val = 0.0
                if use_aux_nuc and "cov_nuc" in info:
                    loss_nuc = _aux_nuc_occupancy_loss(info["cov_nuc"].float(), f_d)
                    loss = loss + 0.35 * loss_nuc
                    l_nuc_val = float(loss_nuc.detach())

                l_all_val = 0.0
                if fseq_iter is not None:
                    try:
                        s1_u8, m1_u8, s2_u8, m2_u8, w_raw = next(fseq_iter)
                    except StopIteration:
                        fseq_iter = iter(fseq_loader)
                        s1_u8, m1_u8, s2_u8, m2_u8, w_raw = next(fseq_iter)
                    x1 = unpack_fseq_u8_to_x8(s1_u8.to(device, non_blocking=True), m1_u8.to(device, non_blocking=True))
                    x2 = unpack_fseq_u8_to_x8(s2_u8.to(device, non_blocking=True), m2_u8.to(device, non_blocking=True))
                    xs1, y1, x51 = split_x8_tensor(x1)
                    xs2, y2, x52 = split_x8_tensor(x2)
                    m1, m2 = _build_mask4(x1), _build_mask4(x2)
                    w_snp = w_raw.to(device=device, dtype=torch.float32, non_blocking=True)

                    l1, l2 = model.forward_allelic_pair(
                        xs1, xs2,
                        x_5mc_1=x51 if input_mode == "5base" else None,
                        x_5mc_2=x52 if input_mode == "5base" else None,
                    ) if not is_compiled else exec_model(
                        torch.cat([xs1, xs2], dim=0),
                        x_5mc=torch.cat([x51, x52], dim=0) if input_mode == "5base" else None,
                    )[0].chunk(2, dim=0)
                    loss_pair, st_p = fiberseq_allelic_contrast_loss(
                        l1.float(), l2.float(), y1, y2, m1, m2,
                        input_mode=input_mode,
                        lambda_locus=0.2,
                        lambda_allelic=4.0,
                        lambda_base_diff=1.5,
                        lambda_corr=1.2,
                        win_start=78,
                        win_end=178,
                        snp_weights=w_snp,
                    )
                    if locus_anchor is not None and N_anc > 0:
                        # Genome-wide locus anchor batch (16 windows)
                        a_idx = torch.from_numpy(rng.integers(0, N_anc, size=16))
                        ax8 = locus_anchor["x8"][a_idx].to(device, non_blocking=True)
                        amask = locus_anchor["mask"][a_idx].to(device, non_blocking=True)
                        aa = locus_anchor["a"][a_idx].to(device, non_blocking=True)
                        af = locus_anchor["f"][a_idx].to(device, non_blocking=True)
                        af5 = locus_anchor["f5"][a_idx].to(device, non_blocking=True)
                        axs, ay, ax5 = split_x8_tensor(ax8)
                        a_flip = torch.nonzero(torch.from_numpy(rng.random(16) < 0.5).to(device), as_tuple=False).squeeze(-1)
                        axs, ay, amask, ax5, aa, af, af5 = _rc_pair_batch(axs, ay, amask, ax5, aa, af, af5, K, a_flip)
                        lg_anc, _ = exec_model(
                            axs, x_5mc=ax5 if input_mode == "5base" else None,
                            a_seq_precomp=aa, nuc_seq_feats=_split_nuc_f(af),
                            f_5mc=af5 if input_mode == "5base" else None,
                        )
                        loss_anc, _ = fiberseq_masked_bce_loss(lg_anc.float(), ay, amask, input_mode=input_mode)
                        loss = 0.6 * loss + loss_pair + 0.8 * loss_anc
                        tot_seqs += 2 * len(x1) + 16
                    else:
                        loss = 0.6 * loss + loss_pair
                        tot_seqs += 2 * len(x1)
                    l_all_val = st_p["loss_allelic"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            ep_loss += float(loss.detach())
            ep_sm += float(loss_sm.detach())
            ep_nuc += l_nuc_val
            ep_all += l_all_val
            n_b += 1
            tot_seqs += len(x8)

        sched.step()
        va_sm, _ = evaluate_single_mol_split(
            model, mm_va, input_mode=input_mode, cond_dyad=cond_dyad,
            device=device, use_amp=use_amp, max_eval=800, batch_size=32,
        )
        va_vep_r = None
        if use_allelic and fseq_va is not None:
            va_v, _ = evaluate_allelic_split(
                model, fseq_va, input_mode=input_mode, win_start=78, win_end=178,
                device=device, use_amp=use_amp, batch_size=32,
            )
            va_vep_r = va_v["all_r"]
            sel = va_vep_r - 0.5 * va_sm["m6a_bce"]
        else:
            sel = -va_sm["m6a_bce"]
        if sel > best_score:
            best_score = sel
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append({
            "ep": ep,
            "loss": round(ep_loss / max(n_b, 1), 5),
            "sm_bce": round(ep_sm / max(n_b, 1), 5),
            "nuc_bce": round(ep_nuc / max(n_b, 1), 5),
            "val_sm_bce": va_sm["m6a_bce"],
            "val_sm_auroc": va_sm["m6a_auroc"],
            "val_vep_r": va_vep_r,
        })

    train_seqs_per_s = tot_seqs / max(time.perf_counter() - t_tr, 1e-6)
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    te_sm, te_mol_bce = evaluate_single_mol_split(
        model, mm_te, input_mode=input_mode, cond_dyad=cond_dyad,
        device=device, use_amp=use_amp, max_eval=max_eval_mols, batch_size=32,
    )
    te_vep, te_dp = None, None
    te_locus = None
    if not cond_dyad:
        if fseq_te is not None:
            te_vep, te_dp = evaluate_allelic_split(
                model, fseq_te, input_mode=input_mode, win_start=78, win_end=178,
                device=device, use_amp=use_amp, batch_size=32,
            )
        if d_pre is not None:
            te_locus = evaluate_locus_test(model, d_pre, input_mode=input_mode, device=device, use_amp=use_amp)

    nuc_params = {}
    if use_nuc and model.coocc.nucleosome is not None:
        nuc = model.coocc.nucleosome
        nuc_params = {
            "alpha_nuc": round(float(nuc.alpha_nuc().detach()), 4),
            "w_arm_mask": round(float(nuc.w_arm_mask().detach()), 4),
            "w_gyre": None if nuc.w_gyre() is None else round(float(nuc.w_gyre().detach()), 4),
            "edge_gain": None if nuc.linker_edge_gain() is None else round(float(nuc.linker_edge_gain().detach()), 4),
            "edge_pos_bp": None if nuc.linker_edge_pos() is None else round(float(nuc.linker_edge_pos().detach()), 2),
        }

    res = {
        "run_name": run_name,
        "base_arch": base_arch,
        "task_mode": task_mode,
        "n_steps": n_steps,
        "use_signed_tf": use_signed,
        "use_aux_nuc_loss": use_aux_nuc,
        "use_allelic_joint": use_allelic,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "train_seqs_per_s": round(train_seqs_per_s, 1),
        "test_single_mol": te_sm,
        "test_allelic_vep": te_vep,
        "test_locus": te_locus,
        "learned_nuc": nuc_params,
        "history": history,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out_dir / f"state_{run_name}.pt")
    np.save(out_dir / f"te_mol_bce_{run_name}.npy", te_mol_bce.astype(np.float64))
    if te_dp is not None:
        np.save(out_dir / f"te_dp_{run_name}.npy", te_dp.astype(np.float32))
    (out_dir / f"res_{run_name}.json").write_text(json.dumps(res, indent=2) + "\n")

    vep_s = "" if te_vep is None else f" | VEP all_r={te_vep['all_r']:.4f} str_r={te_vep['strong_r']} std={te_vep['effect_std_ratio']:.3f}"
    loc_s = "" if te_locus is None else f" | LOC bp_r={te_locus['m6a_bp_r']:.4f} nuc_r={te_locus['nuc_cov_r']}"
    print(
        f"[{run_name}] {res['elapsed_s']:.1f}s ({res['train_seqs_per_s']:.0f} seq/s) | "
        f"SM bce={te_sm['m6a_bce']:.5f} auroc={te_sm['m6a_auroc']:.4f} in_nuc={te_sm['in_nuc_m6a_auroc']} "
        f"sm_nuc_auroc={te_sm['sm_nuc_occ_auroc']}{vep_s}{loc_s}",
        flush=True,
    )
    return res, te_mol_bce, te_dp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fmol-dir", type=Path, default=DEFAULT_FMOL_DIR)
    ap.add_argument("--fseq-dir", type=Path, default=DEFAULT_FSEQ_DIR)
    ap.add_argument("--precomp-locus", type=Path, default=DEFAULT_PRECOMP_121)
    ap.add_argument("--atlas", type=Path, default=DEFAULT_ATLAS)
    ap.add_argument("--arm-dir", type=Path, default=DEFAULT_ARM_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--io-workers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--epoch-mols", type=int, default=1536)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-eval-mols", type=int, default=2500)
    ap.add_argument("--lr", type=float, default=0.008)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--learn-linker-edge", action="store_true", help="Enable learnable symmetric 3D 1KX5 linker-exit radial modulation.")
    ap.add_argument("--bf16", action="store_true", help="Enable CUDA bfloat16 AMP (default: TF32/fp32 on CUDA).")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile (Inductor C++/Triton fusion).")
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_amp = (device.type == "cuda") and bool(args.bf16)
    if device.type == "cpu":
        torch.set_num_threads(args.threads)

    print(
        f"Single-Mol Suite | device={device} amp={use_amp} compile={args.compile} edge={args.learn_linker_edge} "
        f"threads={torch.get_num_threads()} epochs={args.epochs} epoch_mols={args.epoch_mols} max_eval_mols={args.max_eval_mols}",
        flush=True,
    )

    d_pre = np.load(args.precomp_locus, allow_pickle=True) if (args.precomp_locus is not None and args.precomp_locus.exists()) else None
    tfs, pfms, fps = load_all_unique_tfs_panel(args.atlas)
    W_pwm = build_pwm_kernels(pfms, k_len=21)
    if d_pre is not None:
        pwm_means = torch.from_numpy(d_pre["pwm_means"])
        pwm_stds = torch.from_numpy(d_pre["pwm_stds"])
        locus_anchor = load_locus_anchor(d_pre, win_len=256)
    else:
        pwm_means, pwm_stds = compute_uniform_pwm_stats(W_pwm)
        locus_anchor = None

    selected = SM_SUITE_ARMS if not args.arms else [a for a in SM_SUITE_ARMS if a[0] in set(args.arms)]
    results, bce_map, dp_map = {}, {}, {}
    t_all = time.perf_counter()

    for spec in selected:
        run_name = spec[0]
        rf = args.out_dir / f"res_{run_name}.json"
        bf = args.out_dir / f"te_mol_bce_{run_name}.npy"
        df = args.out_dir / f"te_dp_{run_name}.npy"
        if args.skip_existing and rf.exists() and bf.exists():
            res = json.loads(rf.read_text())
            results[run_name] = res
            bce_map[run_name] = np.load(bf)
            if df.exists():
                dp_map[run_name] = np.load(df)
            sm = res["test_single_mol"]
            print(
                f"[{run_name}] CACHED | SM bce={sm['m6a_bce']:.5f} auroc={sm['m6a_auroc']:.4f} "
                f"in_nuc={sm['in_nuc_m6a_auroc']} sm_nuc_auroc={sm['sm_nuc_occ_auroc']}",
                flush=True,
            )
            continue
        res, mol_bce, te_dp = run_sm_arm(
            spec, args.fmol_dir, args.fseq_dir, locus_anchor, d_pre, W_pwm, fps, pwm_means, pwm_stds,
            args.arm_dir, args.out_dir,
            epochs=args.epochs, epoch_mols=args.epoch_mols, batch_size=args.batch_size,
            io_workers=args.io_workers, lr=args.lr, seed=args.seed,
            device=device, use_amp=use_amp, max_eval_mols=args.max_eval_mols,
            learn_linker_edge=args.learn_linker_edge, use_compile=args.compile,
        )
        results[run_name] = res
        bce_map[run_name] = mol_bce
        if te_dp is not None:
            dp_map[run_name] = te_dp

    # Paired bootstraps on single-molecule BCE (B=1000) and diploid VEP (B=1000)
    sm_boots = {}
    for a, b in [
        ("sm_cond_no_nuc", "sm_cond_1d_two_zone"),
        ("sm_cond_1d_two_zone", "sm_cond_3d_1kx5_pfmc3"),
        ("sm_cond_3d_1kx5_pfmc3", "sm_cond_5base_3d_1kx5"),
        ("sm_cond_5base_3d_1kx5", "sm_cond_5base_3d_admc3"),
        ("sm_unsup_5base_3d_signed", "sm_auxnuc_5base_3d_signed"),
        ("sm_auxnuc_5base_3d_signed", "joint_sm_allelic_5base_3d"),
    ]:
        if a in bce_map and b in bce_map and len(bce_map[a]) == len(bce_map[b]):
            sm_boots[f"{b}__vs__{a}"] = paired_bootstrap_mean_diff(bce_map[a], bce_map[b], B=1000, seed=args.seed)

    vep_boots = {}
    if (args.fseq_dir / "te.fseq").exists():
        y_te = load_split_from_fseq(args.fseq_dir / "te.fseq")["delta_acc"]
        for a, b in [
            ("sm_unsup_5base_3d_signed", "joint_sm_allelic_5base_3d"),
            ("sm_auxnuc_5base_3d_signed", "joint_sm_allelic_5base_3d"),
            ("joint_sm_allelic_5base_3d", "joint_sm_allelic_5base_3d_s2"),
            ("joint_sm_allelic_5base_3d", "joint_sm_allelic_5base_admc3"),
        ]:
            if a in dp_map and b in dp_map:
                vep_boots[f"{b}__vs__{a}"] = paired_bootstrap_r(y_te, dp_map[a], dp_map[b], B=1000, seed=args.seed)

    manifest_path = args.fmol_dir / "manifest.json"
    fmol_stats = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    summary = {
        "hardware": {
            "device": str(device),
            "amp_bf16": use_amp,
            "cpu_threads": torch.get_num_threads(),
            "epochs": args.epochs,
            "epoch_mols": args.epoch_mols,
            "max_eval_mols": args.max_eval_mols,
            "suite_wall_s": round(time.perf_counter() - t_all, 2),
        },
        "fmol_extraction_stats": fmol_stats,
        "arms": results,
        "paired_bootstrap_sm_bce": sm_boots,
        "paired_bootstrap_vep_r": vep_boots,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nWrote single-molecule & joint suite summary to {args.out_json} in {summary['hardware']['suite_wall_s']:.1f}s", flush=True)
    print("\nPAIRED BOOTSTRAP (SINGLE-MOL BCE IMPROVEMENT, B=1000):", flush=True)
    for k, v in sm_boots.items():
        print(f"  {k}: {v['mean_base']:.5f} -> {v['mean_new']:.5f} (improv={v['bce_improvement']:+.5f}, z={v['z']:+.2f})", flush=True)
    if vep_boots:
        print("\nPAIRED BOOTSTRAP (HELD-OUT 6,039-SNP VEP r, B=1000):", flush=True)
        for k, v in vep_boots.items():
            print(f"  {k}: {v['r_base']:.4f} -> {v['r_new']:.4f} (delta={v['delta_r']:+.4f}, z={v['z']:+.2f})", flush=True)


if __name__ == "__main__":
    main()
