#!/usr/bin/env python3
"""High-throughput C-accelerated, parallel producer-consumer BAM extractor for diploid Fiber-seq.

Engineered from the outset to scale from 20x single-chromosome pilots to 1000x whole-genome
phased PacBio HiFi Fiber-seq datasets:
  - Pure-C99 L1-resident CIGAR + MM/ML pileup kernel (`_fast_mm.c` -> `_fast_mm.so`, auto-compiled
    with `gcc -O3 -march=native`), eliminating pysam's per-modification Python tuple allocations
    (automatic fallback to vectorized NumPy if `gcc` is unavailable).
  - Parallel `ProcessPoolExecutor` over fixed-size genomic tiles (`--chunk-mb`, default 2 Mb),
    with one independent `pysam.AlignmentFile` reader per worker (~144 MB bounded RAM/worker,
    overflow-proof `uint32` accumulators).
  - Producer-consumer asynchronous shard writer (`--shard-dir`, bounded queue) so disk I/O and
    serialization never stall BAM reader workers.
  - Optional `--vcf` / `--sites-tsv` guided mode: restricts extraction to known phased diploid
    heterozygous SNPs (0|1 or 1|0) and skips tiles without target SNPs.
  - Compact `float16` 8-row tensor storage `[A, C, G, T, mA, TomA, mC, GomC]` matching
    `PFMC3_ADMC3_SPEC.md`, plus haplotype coverage weights for precision-weighted allelic training.
"""
from __future__ import annotations

import argparse
import ctypes
import gzip
import json
import os
import queue
import subprocess
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pysam

BASE = Path(__file__).resolve().parent
DEFAULT_BAM = Path("/tmp/tfin3d_fiberseq/GM12878_PM00001.chr20.20x.bam")
DEFAULT_OUT = Path("/tmp/tfin3d_fiberseq/gm12878_chr20_allelic_256bp.npz")

_C_LIB = None
_C_LIB_TRIED = False


def load_fast_mm_lib(*, compile_if_missing: bool = True):
    """Load (and auto-compile if needed) `_fast_mm.so`. Returns ctypes CDLL or None."""
    global _C_LIB, _C_LIB_TRIED
    if _C_LIB_TRIED:
        return _C_LIB
    _C_LIB_TRIED = True
    src = BASE / "_fast_mm.c"
    so = BASE / "_fast_mm.so"
    if compile_if_missing and src.exists() and (not so.exists() or src.stat().st_mtime > so.stat().st_mtime):
        try:
            subprocess.run(
                ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(src), "-o", str(so)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass
    if not so.exists():
        return None
    try:
        lib = ctypes.CDLL(str(so))
        lib.accumulate_read_c.argtypes = [
            ctypes.c_char_p,   # seq
            ctypes.c_int32,    # qlen
            ctypes.c_int32,    # is_rev
            ctypes.c_int64,    # ref_start
            ctypes.c_int64,    # c0
            ctypes.c_int64,    # c1
            ctypes.c_void_p,   # cig_ops (int32*)
            ctypes.c_void_p,   # cig_lens (int32*)
            ctypes.c_int32,    # n_cig
            ctypes.c_char_p,   # mm_str
            ctypes.c_void_p,   # ml_arr (uint8*)
            ctypes.c_int32,    # ml_len
            ctypes.c_int32,    # m6a_thresh
            ctypes.c_void_p,   # q_to_r (int32*)
            ctypes.c_void_p,   # base_cnt (uint32[4*clen])
            ctypes.c_void_p,   # cov_hp (uint32[clen])
            ctypes.c_void_p,   # ma_hp (uint32[clen])
            ctypes.c_void_p,   # toma_hp (uint32[clen])
            ctypes.c_void_p,   # mc_sum (float32[clen])
            ctypes.c_void_p,   # mc_obs (uint32[clen])
            ctypes.c_void_p,   # gomc_sum (float32[clen])
            ctypes.c_void_p,   # gomc_obs (uint32[clen])
        ]
        lib.accumulate_read_c.restype = ctypes.c_int64
        _C_LIB = lib
    except Exception:
        _C_LIB = None
    return _C_LIB


def load_candidate_sites(path: Path, chrom: str) -> np.ndarray:
    """Load 0-based sorted heterozygous SNP positions on `chrom` from VCF (.vcf/.vcf.gz) or 2-col TSV."""
    opener = gzip.open if str(path).endswith(".gz") else open
    is_vcf = ".vcf" in path.name.lower()
    pos_list = []
    with opener(path, "rt") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2 or parts[0] != chrom:
                continue
            if is_vcf:
                # Keep biallelic single-base SNPs; if sample GT is present, require phased het (0|1 or 1|0)
                if len(parts) >= 5 and (len(parts[3]) != 1 or len(parts[4]) != 1):
                    continue
                if len(parts) >= 10:
                    gt = parts[9].split(":", 1)[0]
                    if gt not in ("0|1", "1|0"):
                        continue
                pos_list.append(int(parts[1]) - 1)  # VCF is 1-based -> 0-based
            else:
                pos_list.append(int(parts[1]))
    if not pos_list:
        return np.zeros((0,), dtype=np.int64)
    return np.unique(np.asarray(pos_list, dtype=np.int64))


def _extract_tile(task: tuple) -> dict:
    """Producer worker: extract all clean diploid het-SNP allelic pairs in one genomic tile."""
    (
        bam_path,
        chrom,
        c0,
        c1,
        win_len,
        contrast_len,
        min_hp_cov,
        min_purity,
        min_acc,
        max_diffs_contrast,
        min_spacing,
        m6a_ml_thresh,
        min_mapq,
        max_snps_tile,
        backend,
        cand_sites_tile,
    ) = task

    t0 = time.perf_counter()
    half = win_len // 2
    c_half = contrast_len // 2
    clen = c1 - c0

    use_c = False
    c_lib = None
    if backend in ("auto", "c"):
        c_lib = load_fast_mm_lib(compile_if_missing=True)
        use_c = c_lib is not None
        if backend == "c" and not use_c:
            raise RuntimeError("Requested --backend c but _fast_mm.so failed to compile/load")

    # Bounded per-worker arrays (~144 MB for a 2 Mb tile); uint32 is overflow-proof well beyond 1000x depth.
    base_cnt = np.zeros((2, 4, clen), dtype=np.uint32)
    cov_hp = np.zeros((2, clen), dtype=np.uint32)
    ma_hp = np.zeros((2, clen), dtype=np.uint32)
    toma_hp = np.zeros((2, clen), dtype=np.uint32)
    mc_sum = np.zeros((2, clen), dtype=np.float32)
    mc_obs = np.zeros((2, clen), dtype=np.uint32)
    gomc_sum = np.zeros((2, clen), dtype=np.float32)
    gomc_obs = np.zeros((2, clen), dtype=np.uint32)

    n_reads_scanned = 0
    n_reads_used = 0
    n_mod_calls = 0

    if use_c:
        acc_fn = c_lib.accumulate_read_c
        # Preallocated reusable per-worker scratch buffers (zero mallocs inside read loop!)
        q_to_r_buf = np.empty(65536, dtype=np.int32)
        cig_ops_buf = np.empty(4096, dtype=np.int32)
        cig_lens_buf = np.empty(4096, dtype=np.int32)
        bc_ptrs = [base_cnt[0].ctypes.data, base_cnt[1].ctypes.data]
        cov_ptrs = [cov_hp[0].ctypes.data, cov_hp[1].ctypes.data]
        ma_ptrs = [ma_hp[0].ctypes.data, ma_hp[1].ctypes.data]
        toma_ptrs = [toma_hp[0].ctypes.data, toma_hp[1].ctypes.data]
        mc_s_ptrs = [mc_sum[0].ctypes.data, mc_sum[1].ctypes.data]
        mc_o_ptrs = [mc_obs[0].ctypes.data, mc_obs[1].ctypes.data]
        gomc_s_ptrs = [gomc_sum[0].ctypes.data, gomc_sum[1].ctypes.data]
        gomc_o_ptrs = [gomc_obs[0].ctypes.data, gomc_obs[1].ctypes.data]

        with pysam.AlignmentFile(str(bam_path), "rb", threads=1) as bam:
            for r in bam.fetch(chrom, c0, c1):
                n_reads_scanned += 1
                if r.is_unmapped or r.is_secondary or r.is_supplementary or r.mapping_quality < min_mapq:
                    continue
                if not r.has_tag("HP"):
                    continue
                hp_val = int(r.get_tag("HP"))
                if hp_val != 1 and hp_val != 2:
                    continue
                if r.has_tag("MM"):
                    mm_s = r.get_tag("MM")
                    ml_obj = r.get_tag("ML") if r.has_tag("ML") else None
                elif r.has_tag("Mm"):
                    mm_s = r.get_tag("Mm")
                    ml_obj = r.get_tag("Ml") if r.has_tag("Ml") else None
                else:
                    continue
                if not mm_s:
                    continue
                seq = r.query_sequence
                if not seq:
                    continue
                cig = r.cigartuples
                if not cig:
                    continue

                qlen = len(seq)
                if qlen > q_to_r_buf.size:
                    q_to_r_buf = np.empty(qlen * 2, dtype=np.int32)
                n_cig = len(cig)
                if n_cig > cig_ops_buf.size:
                    cig_ops_buf = np.empty(n_cig * 2, dtype=np.int32)
                    cig_lens_buf = np.empty(n_cig * 2, dtype=np.int32)
                for ci, (op, ln) in enumerate(cig):
                    cig_ops_buf[ci] = op
                    cig_lens_buf[ci] = ln

                if ml_obj is not None and len(ml_obj) > 0:
                    ml_ptr, ml_len = ml_obj.buffer_info()
                else:
                    ml_ptr, ml_len = 0, 0

                h = hp_val - 1
                rc = acc_fn(
                    seq.encode("ascii"),
                    qlen,
                    1 if r.is_reverse else 0,
                    r.reference_start,
                    c0,
                    c1,
                    cig_ops_buf.ctypes.data,
                    cig_lens_buf.ctypes.data,
                    n_cig,
                    mm_s.encode("ascii"),
                    ml_ptr,
                    ml_len,
                    m6a_ml_thresh,
                    q_to_r_buf.ctypes.data,
                    bc_ptrs[h],
                    cov_ptrs[h],
                    ma_ptrs[h],
                    toma_ptrs[h],
                    mc_s_ptrs[h],
                    mc_o_ptrs[h],
                    gomc_s_ptrs[h],
                    gomc_o_ptrs[h],
                )
                if rc >= 0:
                    n_reads_used += 1
                    n_mod_calls += int(rc)
    else:
        with pysam.AlignmentFile(str(bam_path), "rb", threads=1) as bam:
            for r in bam.fetch(chrom, c0, c1):
                n_reads_scanned += 1
                if r.is_unmapped or r.is_secondary or r.is_supplementary or r.mapping_quality < min_mapq:
                    continue
                if not r.has_tag("HP"):
                    continue
                hp_val = int(r.get_tag("HP"))
                if hp_val != 1 and hp_val != 2:
                    continue
                mods = r.modified_bases
                if not mods:
                    continue
                seq = r.query_sequence
                if not seq:
                    continue
                cig = r.cigartuples
                if not cig:
                    continue

                h = hp_val - 1
                qlen = len(seq)
                q_to_r = np.full(qlen, -1, dtype=np.int32)
                r_idx = r.reference_start
                q_idx = 0
                for op, ln in cig:
                    if op == 0 or op == 7 or op == 8:
                        r_lo = r_idx if r_idx > c0 else c0
                        r_end = r_idx + ln
                        r_hi = r_end if r_end < c1 else c1
                        if r_hi > r_lo:
                            q_to_r[q_idx + (r_lo - r_idx) : q_idx + (r_hi - r_idx)] = np.arange(
                                r_lo - c0, r_hi - c0, dtype=np.int32
                            )
                        q_idx += ln
                        r_idx = r_end
                    elif op == 1 or op == 4:
                        q_idx += ln
                    elif op == 2 or op == 3:
                        r_idx += ln
                    if r_idx >= c1:
                        break

                valid_q = np.flatnonzero(q_to_r >= 0)
                if valid_q.size == 0:
                    continue
                n_reads_used += 1
                valid_r = q_to_r[valid_q]
                sb_all = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
                sb = sb_all[valid_q]

                cov_hp[h, valid_r] += 1
                base_cnt[h, 0, valid_r[sb == 65]] += 1
                base_cnt[h, 1, valid_r[sb == 67]] += 1
                base_cnt[h, 2, valid_r[sb == 71]] += 1
                base_cnt[h, 3, valid_r[sb == 84]] += 1

                for (_, _, code), vals in mods.items():
                    if not vals:
                        continue
                    if code == "a":
                        arr = np.asarray(vals, dtype=np.int32)
                        n_mod_calls += int(arr.shape[0])
                        keep = arr[:, 1] >= m6a_ml_thresh
                        if not np.any(keep):
                            continue
                        qps = arr[keep, 0]
                        rps = q_to_r[qps]
                        ok = rps >= 0
                        if not np.any(ok):
                            continue
                        qps, rps = qps[ok], rps[ok]
                        b = sb_all[qps]
                        ma_hp[h, rps[b == 65]] += 1
                        toma_hp[h, rps[b == 84]] += 1
                    elif code == "m":
                        arr = np.asarray(vals, dtype=np.int32)
                        n_mod_calls += int(arr.shape[0])
                        qps = arr[:, 0]
                        rps = q_to_r[qps]
                        ok = rps >= 0
                        if not np.any(ok):
                            continue
                        qps, rps = qps[ok], rps[ok]
                        probs = arr[ok, 1].astype(np.float32) * (1.0 / 255.0)
                        b = sb_all[qps]
                        is_c = b == 67
                        if np.any(is_c):
                            rc = rps[is_c]
                            mc_sum[h, rc] += probs[is_c]
                            mc_obs[h, rc] += 1
                        is_g = b == 71
                        if np.any(is_g):
                            rg = rps[is_g]
                            gomc_sum[h, rg] += probs[is_g]
                            gomc_obs[h, rg] += 1

    # Candidate SNP positions: either VCF-guided or vectorized de-novo discovery across the tile
    if cand_sites_tile is not None:
        rel_pos = cand_sites_tile - c0
        rel_pos = rel_pos[(rel_pos >= half) & (rel_pos + half <= clen)]
        if rel_pos.size > 0:
            c1_s = base_cnt[0, :, rel_pos].sum(axis=0, dtype=np.uint32)
            c2_s = base_cnt[1, :, rel_pos].sum(axis=0, dtype=np.uint32)
            d1_s = np.argmax(base_cnt[0, :, rel_pos], axis=0)
            d2_s = np.argmax(base_cnt[1, :, rel_pos], axis=0)
            p1_s = base_cnt[0, d1_s, rel_pos] / np.maximum(c1_s, 1)
            p2_s = base_cnt[1, d2_s, rel_pos] / np.maximum(c2_s, 1)
            ok_het = (
                (c1_s >= min_hp_cov) & (c2_s >= min_hp_cov)
                & (p1_s >= min_purity) & (p2_s >= min_purity)
                & (d1_s != d2_s)
            )
            het_pos = rel_pos[ok_het]
        else:
            het_pos = np.zeros((0,), dtype=np.int64)
    else:
        c1_arr = base_cnt[0].sum(axis=0, dtype=np.uint32)
        c2_arr = base_cnt[1].sum(axis=0, dtype=np.uint32)
        dom1 = np.argmax(base_cnt[0], axis=0)
        dom2 = np.argmax(base_cnt[1], axis=0)
        idx_all = np.arange(clen)
        pur1 = base_cnt[0, dom1, idx_all] / np.maximum(c1_arr, 1)
        pur2 = base_cnt[1, dom2, idx_all] / np.maximum(c2_arr, 1)
        is_het = (
            (c1_arr >= min_hp_cov) & (c2_arr >= min_hp_cov)
            & (pur1 >= min_purity) & (pur2 >= min_purity)
            & (dom1 != dom2)
        )
        het_pos = np.flatnonzero(is_het)

    coords_list, x8_hp1_list, x8_hp2_list = [], [], []
    acc1_list, acc2_list, d5mc_list = [], [], []
    cov1_list, cov2_list, ndiff_list = [], [], []

    idx_w = np.arange(win_len)
    c_sl = slice(half - c_half, half + c_half)
    last_taken = -min_spacing - 1

    for p in het_pos:
        p = int(p)
        if max_snps_tile > 0 and len(coords_list) >= max_snps_tile:
            break
        if p - last_taken < min_spacing or p < half or p + half > clen:
            continue
        s, e = p - half, p + half
        if int(cov_hp[0, s:e].min()) < min_hp_cov or int(cov_hp[1, s:e].min()) < min_hp_cov:
            continue

        x8_pair = np.zeros((2, 8, win_len), dtype=np.float32)
        acc_c = np.zeros(2, dtype=np.float32)
        mc_c = np.zeros(2, dtype=np.float32)
        dom_pair = np.empty((2, win_len), dtype=np.int8)

        for h in (0, 1):
            dom = np.argmax(base_cnt[h, :, s:e], axis=0)
            dom_pair[h] = dom
            x8_pair[h, dom, idx_w] = 1.0
            denom = np.maximum(cov_hp[h, s:e].astype(np.float32), 1.0)
            ma = (ma_hp[h, s:e].astype(np.float32) / denom) * x8_pair[h, 0]
            toma = (toma_hp[h, s:e].astype(np.float32) / denom) * x8_pair[h, 3]

            mo = mc_obs[h, s:e]
            go = gomc_obs[h, s:e]
            mc = np.where(mo > 0, mc_sum[h, s:e] / np.maximum(mo.astype(np.float32), 1.0), 0.0) * x8_pair[h, 1]
            gomc = np.where(go > 0, gomc_sum[h, s:e] / np.maximum(go.astype(np.float32), 1.0), 0.0) * x8_pair[h, 2]

            is_cg = (dom[:-1] == 1) & (dom[1:] == 2)
            c_only = is_cg & (mo[:-1] > 0) & (go[1:] == 0)
            g_only = is_cg & (go[1:] > 0) & (mo[:-1] == 0)
            gomc[1:][c_only] = mc[:-1][c_only]
            mc[:-1][g_only] = gomc[1:][g_only]

            x8_pair[h, 4] = ma
            x8_pair[h, 5] = toma
            x8_pair[h, 6] = mc
            x8_pair[h, 7] = gomc

            at_c = float(x8_pair[h, 0, c_sl].sum() + x8_pair[h, 3, c_sl].sum())
            acc_c[h] = float((ma[c_sl].sum() + toma[c_sl].sum()) / max(at_c, 1.0))
            cg_cnt = float(is_cg[half - c_half : half + c_half].sum())
            mc_c[h] = float((mc[c_sl].sum() + gomc[c_sl].sum()) / max(2.0 * cg_cnt, 1.0)) if cg_cnt > 0 else 0.0

        if float(acc_c.max()) < min_acc:
            continue
        n_diffs = int(np.sum(dom_pair[0, c_sl] != dom_pair[1, c_sl]))
        if n_diffs > max_diffs_contrast:
            continue

        coords_list.append(c0 + p)
        x8_hp1_list.append(x8_pair[0].astype(np.float16))
        x8_hp2_list.append(x8_pair[1].astype(np.float16))
        acc1_list.append(float(acc_c[0]))
        acc2_list.append(float(acc_c[1]))
        d5mc_list.append(float(mc_c[1] - mc_c[0]))
        cov1_list.append(float(cov_hp[0, s + half - c_half : s + half + c_half].mean()))
        cov2_list.append(float(cov_hp[1, s + half - c_half : s + half + c_half].mean()))
        ndiff_list.append(n_diffs)
        last_taken = p

    dt = time.perf_counter() - t0
    n_snps = len(coords_list)
    if n_snps > 0:
        pack = {
            "coords": np.asarray(coords_list, dtype=np.int64),
            "x8_hp1": np.stack(x8_hp1_list, axis=0),  # float16
            "x8_hp2": np.stack(x8_hp2_list, axis=0),  # float16
            "acc100_hp1": np.asarray(acc1_list, dtype=np.float32),
            "acc100_hp2": np.asarray(acc2_list, dtype=np.float32),
            "delta_acc100": np.asarray(acc2_list, dtype=np.float32) - np.asarray(acc1_list, dtype=np.float32),
            "delta_5mc100": np.asarray(d5mc_list, dtype=np.float32),
            "cov_hp1": np.asarray(cov1_list, dtype=np.float32),
            "cov_hp2": np.asarray(cov2_list, dtype=np.float32),
            "n_diffs_100": np.asarray(ndiff_list, dtype=np.int32),
        }
    else:
        pack = {
            "coords": np.zeros((0,), dtype=np.int64),
            "x8_hp1": np.zeros((0, 8, win_len), dtype=np.float16),
            "x8_hp2": np.zeros((0, 8, win_len), dtype=np.float16),
            "acc100_hp1": np.zeros((0,), dtype=np.float32),
            "acc100_hp2": np.zeros((0,), dtype=np.float32),
            "delta_acc100": np.zeros((0,), dtype=np.float32),
            "delta_5mc100": np.zeros((0,), dtype=np.float32),
            "cov_hp1": np.zeros((0,), dtype=np.float32),
            "cov_hp2": np.zeros((0,), dtype=np.float32),
            "n_diffs_100": np.zeros((0,), dtype=np.int32),
        }

    return {
        "chrom": chrom,
        "c0": c0,
        "c1": c1,
        "backend": "c" if use_c else "numpy",
        "n_snps": n_snps,
        "n_reads_scanned": n_reads_scanned,
        "n_reads_used": n_reads_used,
        "n_mod_calls": n_mod_calls,
        "elapsed_s": dt,
        "pack": pack,
    }


def extract_region_parallel(
    bam_path: Path,
    chrom: str,
    reg_start: int,
    reg_end: int,
    *,
    workers: int = 4,
    chunk_bp: int = 2_000_000,
    win_len: int = 256,
    contrast_len: int = 100,
    min_hp_cov: int = 5,
    min_purity: float = 0.85,
    min_acc: float = 0.06,
    max_diffs_contrast: int = 3,
    min_spacing: int = 250,
    m6a_ml_thresh: int = 200,
    min_mapq: int = 20,
    max_snps_tile: int = 0,
    backend: str = "auto",
    candidate_sites: np.ndarray | None = None,
    shard_dir: Path | None = None,
    uncompressed_shards: bool = False,
) -> tuple[dict[str, np.ndarray] | None, dict]:
    """Producer-consumer parallel extraction across `[reg_start, reg_end)`."""
    t0 = time.perf_counter()
    # Compile once in main process before spawning workers to avoid race conditions
    if backend in ("auto", "c"):
        load_fast_mm_lib(compile_if_missing=True)

    tasks = []
    for c0 in range(reg_start, reg_end, chunk_bp):
        c1 = min(c0 + chunk_bp, reg_end)
        tile_sites = None
        if candidate_sites is not None:
            lo = int(np.searchsorted(candidate_sites, c0, side="left"))
            hi = int(np.searchsorted(candidate_sites, c1, side="left"))
            if hi <= lo:
                continue  # skip tiles with zero VCF candidate SNPs!
            tile_sites = candidate_sites[lo:hi]
        tasks.append(
            (
                str(bam_path),
                chrom,
                c0,
                c1,
                win_len,
                contrast_len,
                min_hp_cov,
                min_purity,
                min_acc,
                max_diffs_contrast,
                min_spacing,
                m6a_ml_thresh,
                min_mapq,
                max_snps_tile,
                backend,
                tile_sites,
            )
        )

    # Dedicated consumer writer thread for streaming shards (overlaps disk I/O with BAM parsing!)
    write_q: queue.Queue = queue.Queue(maxsize=max(4, workers * 2))
    writer_err: list[Exception] = []
    written_shards: list[str] = []

    def _writer_consumer():
        try:
            save_fn = np.savez if uncompressed_shards else np.savez_compressed
            while True:
                item = write_q.get()
                if item is None:
                    break
                sp, pack = item
                sp.parent.mkdir(parents=True, exist_ok=True)
                save_fn(sp, **pack)
                written_shards.append(str(sp))
                write_q.task_done()
        except Exception as exc:
            writer_err.append(exc)

    writer_thread = None
    if shard_dir is not None:
        writer_thread = threading.Thread(target=_writer_consumer, daemon=True)
        writer_thread.start()

    results = []
    if workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            r = _extract_tile(t)
            if shard_dir is not None:
                if r["n_snps"] > 0:
                    sp = shard_dir / f"{r['chrom']}_{r['c0']}_{r['c1']}.npz"
                    write_q.put((sp, r["pack"]))
                r["pack"] = None
            results.append(r)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_extract_tile, t) for t in tasks]
            for f in as_completed(futs):
                r = f.result()
                if shard_dir is not None:
                    if r["n_snps"] > 0:
                        sp = shard_dir / f"{r['chrom']}_{r['c0']}_{r['c1']}.npz"
                        write_q.put((sp, r["pack"]))
                    r["pack"] = None
                results.append(r)

    if writer_thread is not None:
        write_q.put(None)
        writer_thread.join()
        if writer_err:
            raise writer_err[0]

    results.sort(key=lambda d: d["c0"])
    wall_s = time.perf_counter() - t0
    span_mb = (reg_end - reg_start) / 1e6
    tot_reads = sum(r["n_reads_scanned"] for r in results)
    tot_used = sum(r["n_reads_used"] for r in results)
    tot_mods = sum(r["n_mod_calls"] for r in results)
    tot_snps = sum(r["n_snps"] for r in results)
    used_backend = results[0]["backend"] if results else backend

    merged = None
    if shard_dir is None:
        keys = [
            "coords", "x8_hp1", "x8_hp2", "acc100_hp1", "acc100_hp2",
            "delta_acc100", "delta_5mc100", "cov_hp1", "cov_hp2", "n_diffs_100",
        ]
        if results:
            merged = {k: np.concatenate([r["pack"][k] for r in results], axis=0) for k in keys}
        else:
            merged = {
                "coords": np.zeros((0,), dtype=np.int64),
                "x8_hp1": np.zeros((0, 8, win_len), dtype=np.float16),
                "x8_hp2": np.zeros((0, 8, win_len), dtype=np.float16),
                "acc100_hp1": np.zeros((0,), dtype=np.float32),
                "acc100_hp2": np.zeros((0,), dtype=np.float32),
                "delta_acc100": np.zeros((0,), dtype=np.float32),
                "delta_5mc100": np.zeros((0,), dtype=np.float32),
                "cov_hp1": np.zeros((0,), dtype=np.float32),
                "cov_hp2": np.zeros((0,), dtype=np.float32),
                "n_diffs_100": np.zeros((0,), dtype=np.int32),
            }

    stats = {
        "region": f"{chrom}:{reg_start}-{reg_end}",
        "backend": used_backend,
        "vcf_guided": candidate_sites is not None,
        "span_mb": round(span_mb, 2),
        "workers": workers,
        "n_tiles": len(tasks),
        "n_shards_written": len(written_shards),
        "wall_s": round(wall_s, 3),
        "mb_per_s": round(span_mb / max(wall_s, 1e-6), 3),
        "reads_scanned": tot_reads,
        "reads_used": tot_used,
        "reads_used_per_s": round(tot_used / max(wall_s, 1e-6), 1),
        "mod_calls_M": round(tot_mods / 1e6, 3),
        "mod_calls_M_per_s": round((tot_mods / 1e6) / max(wall_s, 1e-6), 3),
        "n_het_snps": tot_snps,
    }
    if merged is not None and tot_snps > 1:
        da = merged["delta_acc100"]
        dm = merged["delta_5mc100"]
        stats["n_strong_abs_ge_010"] = int(np.sum(np.abs(da) >= 0.10))
        stats["mean_abs_delta_acc"] = round(float(np.abs(da).mean()), 4)
        stats["mean_hp_cov"] = round(float(0.5 * (merged["cov_hp1"].mean() + merged["cov_hp2"].mean())), 2)
        stats["corr_d5mc_dacc"] = round(float(np.corrcoef(dm, da)[0, 1]), 4)
    return merged, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bam", type=Path, default=DEFAULT_BAM)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--chrom", default="chr20")
    ap.add_argument("--workers", type=int, default=min(os.cpu_count() or 4, 8))
    ap.add_argument("--chunk-mb", type=float, default=2.0)
    ap.add_argument("--win-len", type=int, default=256)
    ap.add_argument("--contrast-len", type=int, default=100)
    ap.add_argument("--min-hp-cov", type=int, default=5)
    ap.add_argument("--min-acc", type=float, default=0.06)
    ap.add_argument("--backend", choices=("auto", "c", "numpy"), default="auto")
    ap.add_argument("--vcf", type=Path, default=None, help="Optional phased het-SNP VCF (.vcf/.vcf.gz) or 2-col TSV.")
    ap.add_argument("--shard-dir", type=Path, default=None, help="Streaming producer-consumer shard directory for 1000x WGS.")
    ap.add_argument("--uncompressed-shards", action="store_true", help="Write uncompressed .npz shards for max NVMe throughput.")
    ap.add_argument(
        "--benchmark-scaling",
        action="store_true",
        help="Benchmark C vs NumPy and 1-worker vs N-worker throughput on chr20:49-63 Mb.",
    )
    args = ap.parse_args()

    chunk_bp = int(round(args.chunk_mb * 1_000_000))
    cand_sites = load_candidate_sites(args.vcf, args.chrom) if args.vcf is not None else None
    if cand_sites is not None:
        print(f"Loaded {len(cand_sites)} candidate phased het SNPs on {args.chrom} from {args.vcf}", flush=True)

    bench = {}
    if args.benchmark_scaling:
        print(f"Benchmarking C vs NumPy and 1 vs {args.workers} workers on {args.chrom}:49-63 Mb...", flush=True)
        _, st_np4 = extract_region_parallel(
            args.bam, args.chrom, 49_000_000, 63_000_000,
            workers=args.workers, chunk_bp=chunk_bp, win_len=args.win_len,
            contrast_len=args.contrast_len, min_hp_cov=args.min_hp_cov, min_acc=args.min_acc,
            backend="numpy", candidate_sites=cand_sites,
        )
        _, st_c1 = extract_region_parallel(
            args.bam, args.chrom, 49_000_000, 63_000_000,
            workers=1, chunk_bp=chunk_bp, win_len=args.win_len,
            contrast_len=args.contrast_len, min_hp_cov=args.min_hp_cov, min_acc=args.min_acc,
            backend="c", candidate_sites=cand_sites,
        )
        _, st_c4 = extract_region_parallel(
            args.bam, args.chrom, 49_000_000, 63_000_000,
            workers=args.workers, chunk_bp=chunk_bp, win_len=args.win_len,
            contrast_len=args.contrast_len, min_hp_cov=args.min_hp_cov, min_acc=args.min_acc,
            backend="c", candidate_sites=cand_sites,
        )
        bench = {
            f"numpy_w{args.workers}": st_np4,
            "c_w1": st_c1,
            f"c_w{args.workers}": st_c4,
            "c_vs_numpy_speedup": round(st_np4["wall_s"] / max(st_c4["wall_s"], 1e-6), 2),
            "c_parallel_speedup": round(st_c1["wall_s"] / max(st_c4["wall_s"], 1e-6), 2),
        }
        print("SCALING BENCHMARK:", json.dumps(bench, indent=2), flush=True)

    splits = {
        "tr": (1_000_000, 41_000_000),
        "va": (42_000_000, 48_000_000),
        "te": (49_000_000, 63_000_000),
    }
    out_arrays = {}
    all_stats = {"win_len": args.win_len, "contrast_len": args.contrast_len, "scaling_benchmark": bench}
    t_all = time.perf_counter()
    for name, (s0, s1) in splits.items():
        sd = (args.shard_dir / name) if args.shard_dir is not None else None
        pack, st = extract_region_parallel(
            args.bam, args.chrom, s0, s1,
            workers=args.workers, chunk_bp=chunk_bp, win_len=args.win_len,
            contrast_len=args.contrast_len, min_hp_cov=args.min_hp_cov, min_acc=args.min_acc,
            backend=args.backend, candidate_sites=cand_sites,
            shard_dir=sd, uncompressed_shards=args.uncompressed_shards,
        )
        all_stats[name] = st
        print(f"SPLIT {name}: {json.dumps(st)}", flush=True)
        if pack is not None:
            for k, v in pack.items():
                out_arrays[f"{name}_{k}"] = v

    all_stats["total_wall_s"] = round(time.perf_counter() - t_all, 3)
    if args.shard_dir is None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out_arrays["stats_json"] = np.array(json.dumps(all_stats))
        np.savez_compressed(args.out, **out_arrays)
        sz_mb = args.out.stat().st_size / (1024 * 1024)
        print(f"Saved {args.out} ({sz_mb:.2f} MB) in {all_stats['total_wall_s']:.2f}s", flush=True)
    else:
        meta_path = args.shard_dir / "manifest.json"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(all_stats, indent=2) + "\n")
        print(f"Wrote streaming shards + manifest to {meta_path} in {all_stats['total_wall_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
