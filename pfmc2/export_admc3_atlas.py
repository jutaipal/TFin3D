#!/usr/bin/env python3
"""Export full 121-TF validated numbers-only `.pfmc3` (29-row) and `.admc3` (45-row) atlas from Fiber-seq.

Scans real GM12878 Fiber-seq chromatin fibers (`.fmol` zero-copy mmap OR 1-kb `.npz` locus windows)
with vectorized PyTorch PWM scanning (CUDA or CPU), aligns top genomic binding hits on both strands
into strict motif `+` orientation using `RC_PERM_8 = [3, 2, 1, 0, 5, 4, 7, 6]`, and populates:
  - Rows 1..4 : canonical `A, C, G, T` PFM from PFMC2 v0.3
  - Rows 5..8 : empirical base-conditioned `mA` (at A), `TomA` (at T), `mC` (at C), `GomC` (at G)
                modification rates across bound Fiber-seq hits (`ND` where coverage < `--min-obs`)
  - Rows 9..24 (`.admc3`): empirical 16 adjacent dinucleotide counts (`AA`..`TT`, width `W - 1`)
  - Structural/contact/provenance/envelope/bitmask rows preserved strictly per PFMC3_ADMC3_SPEC.md.

Optionally attaches summary diagnostics from a trained `FiberSeq3DModel` checkpoint (`--model-ckpt`)
into `atlas_admc3_manifest.json` (learned 5mC delta-affinity, `.admc3` dinucleotide L2 norm, and
signed activator/repressor weights per TF), while keeping every `.pfmc3`/`.admc3` file strictly
numbers-only with zero text headers and verifying `validate_c3_file` + exact RC involution.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from admc3 import (
    DINUC_ORDER_16,
    RC_PERM_8,
    c3_record_to_arrays,
    pfmc2_to_admc3_record,
    pfmc2_to_pfmc3_record,
    rc_c3_record,
    read_admc3,
    read_pfmc3,
    validate_c3_file,
    write_admc3,
    write_pfmc3,
)
from fiberseq_mmap import FmolMmapFile, unpack_fseq_u8_to_x8
from pilot_fiberseq_121tf_vep_admc3 import DEFAULT_ATLAS, load_all_unique_tfs_panel
from pilot_nucleosome_3d import build_pwm_kernels
from train_fiberseq_allelic import compute_uniform_pwm_stats

BASE = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = BASE / "atlas_v03" / "fiberseq_c3_atlas"


def _load_unique_atlas_entries(atlas_path: Path) -> list[dict]:
    entries = json.loads(atlas_path.read_text())["entries"]
    entries.sort(key=lambda e: (int(e["tier"]), e["motif_id"], e["tf"]))
    out: list[dict] = []
    seen: set[str] = set()
    for e in entries:
        if e["tf"] in seen:
            continue
        seen.add(e["tf"])
        out.append(e)
    return out


def _iter_x8_batches(
    *,
    fmol_paths: list[Path] | None = None,
    locus_npz: Path | None = None,
    batch_size: int = 256,
    max_seqs: int = 0,
    device: torch.device,
):
    """Yield `[B, 8, L]` float32 tensors on `device` from `.fmol` mmap files or locus `.npz`."""
    emitted = 0
    if fmol_paths:
        for p in fmol_paths:
            mm = FmolMmapFile(p)
            n = len(mm)
            for s0 in range(0, n, batch_size):
                if max_seqs > 0 and emitted >= max_seqs:
                    return
                s1 = min(s0 + batch_size, n)
                if max_seqs > 0:
                    s1 = min(s1, s0 + (max_seqs - emitted))
                rec = mm.mmap[s0:s1]
                s_u8 = torch.from_numpy(np.array(rec["seq"], copy=True)).to(device, non_blocking=True)
                m_u8 = torch.from_numpy(np.array(rec["mod"], copy=True)).to(device, non_blocking=True)
                yield unpack_fseq_u8_to_x8(s_u8, m_u8)
                emitted += s1 - s0
        return

    if locus_npz is not None:
        with np.load(locus_npz, allow_pickle=True) as d:
            parts = [d[k] for k in ("tr_x8", "va_x8", "te_x8") if k in d]
            x8_all = np.concatenate(parts, axis=0)
        n = len(x8_all) if max_seqs <= 0 else min(len(x8_all), max_seqs)
        for s0 in range(0, n, batch_size):
            s1 = min(s0 + batch_size, n)
            yield torch.from_numpy(x8_all[s0:s1].astype(np.float32)).to(device, non_blocking=True)
        return

    raise ValueError("Provide either --fmol-dir/--fmol or --locus-npz")


@torch.no_grad()
def export_full_admc3_atlas(
    *,
    atlas_path: Path,
    out_dir: Path,
    fmol_paths: list[Path] | None = None,
    locus_npz: Path | None = None,
    model_ckpt: Path | None = None,
    z_thresh: float = 3.2,
    min_obs: int = 5,
    max_hits_per_tf: int = 4000,
    batch_size: int = 256,
    max_seqs: int = 0,
    device: torch.device | None = None,
) -> dict:
    t0 = time.perf_counter()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    entries = _load_unique_atlas_entries(atlas_path)
    tfs, pfms, _ = load_all_unique_tfs_panel(atlas_path)
    assert [e["tf"] for e in entries] == tfs
    K = len(entries)
    W_pwm = build_pwm_kernels(pfms, k_len=21).to(device=device, dtype=torch.float32)  # [2K, 4, 21]
    means, stds = compute_uniform_pwm_stats(W_pwm.cpu())
    means2 = torch.cat([means, means]).to(device=device, dtype=torch.float32)
    stds2 = torch.cat([stds, stds]).to(device=device, dtype=torch.float32).clamp_min(1e-4)
    W_eff = W_pwm / stds2[:, None, None]
    b_eff = -means2 / stds2

    widths = [int(e["width"]) for e in entries]
    mod_sums = [np.zeros((4, w), dtype=np.float64) for w in widths]
    mod_cnts = [np.zeros((4, w), dtype=np.float64) for w in widths]
    dinuc_cnts = [np.zeros((16, max(w - 1, 0)), dtype=np.float64) for w in widths]
    hit_counts = np.zeros(K, dtype=np.int64)

    rc_perm_np = np.array(RC_PERM_8, dtype=np.int64)
    n_seqs_scanned = 0

    for x8_gpu in _iter_x8_batches(
        fmol_paths=fmol_paths, locus_npz=locus_npz, batch_size=batch_size, max_seqs=max_seqs, device=device
    ):
        B, _, L = x8_gpu.shape
        n_seqs_scanned += B
        # Fast vectorized standardized PWM scan across all 121 TFs x 2 strands on GPU/CPU
        z_scores = F.conv1d(x8_gpu[:, 0:4, :], W_eff, bias=b_eff, padding=10)  # [B, 2K, L]
        hits_mask = z_scores >= float(z_thresh)
        if not bool(hits_mask.any()):
            continue

        # Move batch x8 + hit coordinates to CPU once per batch
        x8_np = x8_gpu.cpu().numpy()
        nz = torch.nonzero(hits_mask, as_tuple=False).cpu().numpy()  # [M, 3]: (b, ch, pos)
        # Group hits by TF index (ch % K)
        tf_ids = nz[:, 1] % K
        strands = nz[:, 1] // K  # 0 = fwd, 1 = rev
        order = np.argsort(tf_ids, kind="mergesort")
        nz = nz[order]
        tf_ids = tf_ids[order]
        strands = strands[order]

        uniq_k, starts, counts = np.unique(tf_ids, return_index=True, return_counts=True)
        for k_val, s_idx, cnt in zip(uniq_k, starts, counts):
            k = int(k_val)
            rem = max_hits_per_tf - int(hit_counts[k])
            if rem <= 0:
                continue
            W = widths[k]
            half_l = W // 2
            half_r = W - half_l

            b_arr = nz[s_idx : s_idx + cnt, 0]
            p_arr = nz[s_idx : s_idx + cnt, 2]
            st_arr = strands[s_idx : s_idx + cnt]
            valid = (p_arr >= half_l) & (p_arr + half_r <= L)
            if not np.any(valid):
                continue
            b_arr = b_arr[valid][:rem]
            p_arr = p_arr[valid][:rem]
            st_arr = st_arr[valid][:rem]
            n_take = len(b_arr)
            if n_take == 0:
                continue

            # Extract [n_take, 8, W] slices cleanly
            offsets = np.arange(-half_l, half_r, dtype=np.int64)[None, :]  # [1, W]
            cols = p_arr[:, None] + offsets  # [n_take, W]
            slices = x8_np[b_arr[:, None], :, cols]  # [n_take, W, 8] -> transpose to [n_take, 8, W]
            slices = np.transpose(slices, (0, 2, 1))
            is_rev = st_arr == 1
            if np.any(is_rev):
                slices[is_rev] = slices[is_rev][:, rc_perm_np, ::-1]

            # Accumulate base-conditioned mA (at A=0), TomA (at T=3), mC (at C=1), GomC (at G=2)
            base_rows = (0, 3, 1, 2)
            for m_i, b_i in enumerate(base_rows):
                bm = slices[:, b_i, :] > 0.5  # [n_take, W]
                mod_sums[k][m_i] += (slices[:, 4 + m_i, :] * bm).sum(axis=0)
                mod_cnts[k][m_i] += bm.sum(axis=0)

            # Accumulate exact 16 adjacent dinucleotides (AA..TT = 4*b0 + b1)
            if W >= 2:
                seq_idx = np.argmax(slices[:, 0:4, :], axis=1)  # [n_take, W]
                valid_base = slices[:, 0:4, :].max(axis=1) > 0.5
                valid_di = valid_base[:, :-1] & valid_base[:, 1:]
                di_idx = seq_idx[:, :-1] * 4 + seq_idx[:, 1:]  # [n_take, W-1] in 0..15
                for j in range(W - 1):
                    vj = valid_di[:, j]
                    if np.any(vj):
                        dinuc_cnts[k][:, j] += np.bincount(di_idx[vj, j], minlength=16)

            hit_counts[k] += n_take

    # Optional learned parameter diagnostics from a trained FiberSeq3DModel checkpoint
    ckpt_diag: dict[str, dict] = {}
    if model_ckpt is not None and model_ckpt.exists():
        sd = torch.load(model_ckpt, map_location="cpu", weights_only=True)
        w_open = sd.get("head.w_tf_open_m6a")
        w_5mc = sd.get("W_5mc_fwd")
        w_di = sd.get("W_dinuc_fwd")
        for k, tf_name in enumerate(tfs):
            d_k: dict[str, float] = {}
            if w_open is not None and k < len(w_open):
                d_k["learned_w_tf_open_m6a"] = round(float(w_open[k].item()), 5)
            if w_5mc is not None and k < len(w_5mc):
                d_k["learned_w_5mc_sum"] = round(float(w_5mc[k].sum().item()), 5)
                d_k["learned_w_5mc_l2"] = round(float(w_5mc[k].norm().item()), 5)
            if w_di is not None and k < len(w_di):
                d_k["learned_w_dinuc_l2"] = round(float(w_di[k].norm().item()), 5)
            ckpt_diag[tf_name] = d_k

    out_dir.mkdir(parents=True, exist_ok=True)
    pfmc3_dir = out_dir / "pfmc3"
    admc3_dir = out_dir / "admc3"
    pfmc3_dir.mkdir(parents=True, exist_ok=True)
    admc3_dir.mkdir(parents=True, exist_ok=True)

    exported_records = []
    n_with_mod = 0
    n_with_dinuc = 0

    for k, e in enumerate(entries):
        tf_name = e["tf"]
        W = widths[k]
        pfmc2_path = BASE / e["source_file"]
        mod_rates = np.where(
            mod_cnts[k] >= float(min_obs),
            np.round(mod_sums[k] / np.maximum(mod_cnts[k], 1.0), 4),
            np.nan,
        )
        has_any_mod = bool(np.any(~np.isnan(mod_rates)))
        has_any_dinuc = bool(hit_counts[k] > 0 and W >= 2 and dinuc_cnts[k].sum() > 0)
        if has_any_mod:
            n_with_mod += 1
        if has_any_dinuc:
            n_with_dinuc += 1

        dinuc_mat = dinuc_cnts[k] if has_any_dinuc else None
        stem = f"{tf_name}_{e['pdb_id']}"
        rec_p3 = pfmc2_to_pfmc3_record(pfmc2_path, mod_rows=mod_rates)
        rec_a3 = pfmc2_to_admc3_record(pfmc2_path, mod_rows=mod_rates, dinuc_rows=dinuc_mat)

        p3_path = write_pfmc3(rec_p3, pfmc3_dir / f"{stem}.pfmc3")
        a3_path = write_admc3(rec_a3, admc3_dir / f"{stem}.admc3")

        err_p3 = validate_c3_file(p3_path)
        err_a3 = validate_c3_file(a3_path)
        if err_p3 or err_a3:
            raise RuntimeError(f"Validation failed for {stem}: pfmc3={err_p3} admc3={err_a3}")

        # Strict round-trip & RC involution audit on every exported file
        p3_back = read_pfmc3(p3_path)
        a3_back = read_admc3(a3_path)
        assert rc_c3_record(rc_c3_record(p3_back)) == p3_back, f"RC involution failed for {p3_path}"
        assert rc_c3_record(rc_c3_record(a3_back)) == a3_back, f"RC involution failed for {a3_path}"
        arrs = c3_record_to_arrays(a3_back)
        assert arrs["rows8"].shape == (8, W)
        assert arrs["dinuc_rows"].shape == (16, W - 1)

        def _rel(p: Path) -> str:
            try:
                return str(p.relative_to(BASE))
            except ValueError:
                return str(p.relative_to(out_dir))

        rec_meta = {
            "tf": tf_name,
            "tier": int(e["tier"]),
            "motif_id": e["motif_id"],
            "pdb_id": e["pdb_id"],
            "width": W,
            "n_hits": int(hit_counts[k]),
            "pfmc3": _rel(p3_path),
            "admc3": _rel(a3_path),
            "mean_mA": None if np.all(np.isnan(mod_rates[0])) else round(float(np.nanmean(mod_rates[0])), 4),
            "mean_TomA": None if np.all(np.isnan(mod_rates[1])) else round(float(np.nanmean(mod_rates[1])), 4),
            "mean_mC": None if np.all(np.isnan(mod_rates[2])) else round(float(np.nanmean(mod_rates[2])), 4),
            "mean_GomC": None if np.all(np.isnan(mod_rates[3])) else round(float(np.nanmean(mod_rates[3])), 4),
            **ckpt_diag.get(tf_name, {}),
        }
        exported_records.append(rec_meta)

    manifest = {
        "format_version": "0.4",
        "spec": "pfmc2/PFMC3_ADMC3_SPEC.md",
        "n_tfs": K,
        "n_seqs_scanned": int(n_seqs_scanned),
        "z_thresh": float(z_thresh),
        "min_obs": int(min_obs),
        "max_hits_per_tf": int(max_hits_per_tf),
        "n_tfs_with_mod_rows": int(n_with_mod),
        "n_tfs_with_dinuc_rows": int(n_with_dinuc),
        "total_hits": int(hit_counts.sum()),
        "model_ckpt": str(model_ckpt) if model_ckpt is not None else None,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "entries": exported_records,
    }
    manifest_path = out_dir / "atlas_admc3_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Exported {K} validated .pfmc3 + .admc3 files to {out_dir} in {manifest['elapsed_s']:.2f}s | "
        f"seqs={n_seqs_scanned:,} | total_hits={manifest['total_hits']:,} | "
        f"with_mod={n_with_mod}/{K} | with_dinuc={n_with_dinuc}/{K}",
        flush=True,
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--atlas", type=Path, default=DEFAULT_ATLAS)
    ap.add_argument("--fmol-dir", type=Path, default=None, help="Directory with tr.fmol/va.fmol/te.fmol (or split subdirs).")
    ap.add_argument("--fmol", type=Path, nargs="*", default=None, help="Explicit .fmol file(s).")
    ap.add_argument("--locus-npz", type=Path, default=None, help="Alternative 1-kb .npz locus file.")
    ap.add_argument("--model-ckpt", type=Path, default=None, help="Optional trained FiberSeq3DModel .pt checkpoint for manifest stats.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--z-thresh", type=float, default=3.2)
    ap.add_argument("--min-obs", type=int, default=5)
    ap.add_argument("--max-hits-per-tf", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-seqs", type=int, default=0)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = ap.parse_args()

    fmol_paths: list[Path] = []
    if args.fmol:
        fmol_paths.extend(args.fmol)
    if args.fmol_dir is not None:
        fmol_paths.extend(sorted(args.fmol_dir.rglob("*.fmol")))
    fmol_paths = list(dict.fromkeys(fmol_paths))

    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)

    export_full_admc3_atlas(
        atlas_path=args.atlas,
        out_dir=args.out_dir,
        fmol_paths=fmol_paths or None,
        locus_npz=args.locus_npz,
        model_ckpt=args.model_ckpt,
        z_thresh=args.z_thresh,
        min_obs=args.min_obs,
        max_hits_per_tf=args.max_hits_per_tf,
        batch_size=args.batch_size,
        max_seqs=args.max_seqs,
        device=dev,
    )


if __name__ == "__main__":
    main()
