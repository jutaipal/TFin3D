#!/usr/bin/env python3
"""Bare-metal C+htslib+pthreads BAM -> flat 1-KB/pair mmap `.fseq` extractor & GPU-native loader.

Designed specifically for 1000x whole-genome Fiber-seq (multi-TB multi-flowcell BAMs):
  1. Pure-C99 `htslib` + `pthreads` extraction (`_fiberseq_hts.c` -> `_fiberseq_hts.so`):
       - Zero Python in the BAM/CIGAR/MM/ML/SNP-calling/packing loop.
       - Multi-BAM `--bam-list` support: sums multiple SMRT-Cell / Revio BAMs directly into each
         2-Mb tile pileup with zero `samtools merge` pre-pass.
       - Scales linearly across 64-256 CPU cores (lock-free work-stealing tiles + optional
         `--bgzf-threads` per worker).
  2. Ultra-compact flat `mmap` binary format (`.fseq`, `1,056 bytes/pair` at `L=256`):
       - 64-byte header (`FSEQ0001`) + contiguous fixed-size records:
         `FseqRecMeta (32B) | seq1[L] (uint8 0..3) | mod1[L] (uint8 0..255) | seq2[L] | mod2[L]`.
       - Because mA lives only on A, TomA on T, mC on C, GomC on G, 1 byte/base encodes ALL 4
         modification channels at native PacBio 8-bit precision -> **7.8x smaller than float16**
         (1.26 GB uncompressed for 1.2M whole-genome het SNPs!).
       - Opens via `np.memmap` in <1 ms with zero decompression and shared OS page cache across
         all DDP GPU ranks.
  3. GPU-native unpacking (`unpack_fseq_u8_to_x8`) + 2-op exact `uint8` RC (`rc_fseq_u8`):
       - Transfers only 1 KB/pair over PCIe (8x less bandwidth than float16), then unpacks to
         `[B, 8, L]` directly on GPU in 4 vectorized ops.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import pysam
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from fiberseq_allelic_extract import DEFAULT_BAM, load_candidate_sites

BASE = Path(__file__).resolve().parent
FSEQ_MAGIC = b"FSEQ0001"
FSEQ_HEADER_BYTES = 64

_HTS_LIB = None


class _ExtractSummaryC(ctypes.Structure):
    _fields_ = [
        ("n_snps", ctypes.c_int64),
        ("reads_scanned", ctypes.c_int64),
        ("reads_used", ctypes.c_int64),
        ("mod_calls", ctypes.c_int64),
        ("n_tiles", ctypes.c_int32),
        ("status", ctypes.c_int32),
    ]


def load_hts_extractor_lib(*, compile_if_missing: bool = True) -> ctypes.CDLL:
    """Load (and auto-compile natively against pysam's htslib if needed) `_fiberseq_hts.so`."""
    global _HTS_LIB
    if _HTS_LIB is not None:
        return _HTS_LIB

    src = BASE / "_fiberseq_hts.c"
    so = BASE / "_fiberseq_hts.so"
    if compile_if_missing and src.exists() and (not so.exists() or src.stat().st_mtime > so.stat().st_mtime):
        inc = pysam.get_include()
        hts_libs = [p for p in pysam.get_libraries() if "libchtslib" in p]
        if not hts_libs:
            raise RuntimeError("Could not locate pysam libchtslib shared library")
        hts_so = hts_libs[0]
        rdir = str(Path(hts_so).parent)
        cmd = (
            ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(src), "-o", str(so)]
            + [f"-I{d}" for d in inc]
            + [hts_so, f"-Wl,-rpath,{rdir}", "-lpthread", "-lm"]
        )
        subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(str(so))
    lib.extract_region_to_fseq_c.argtypes = [
        ctypes.POINTER(ctypes.c_char_p),  # bam_paths
        ctypes.c_int32,                   # n_bams
        ctypes.c_char_p,                  # chrom
        ctypes.c_int64,                   # reg_start
        ctypes.c_int64,                   # reg_end
        ctypes.c_int64,                   # chunk_bp
        ctypes.c_int32,                   # n_threads
        ctypes.c_int32,                   # bgzf_threads
        ctypes.c_int32,                   # win_len
        ctypes.c_int32,                   # contrast_len
        ctypes.c_int32,                   # min_hp_cov
        ctypes.c_double,                  # min_purity
        ctypes.c_double,                  # min_acc
        ctypes.c_int32,                   # max_diffs_contrast
        ctypes.c_int32,                   # min_spacing
        ctypes.c_int32,                   # m6a_ml_thresh
        ctypes.c_int32,                   # min_mapq
        ctypes.c_int32,                   # max_snps_tile
        ctypes.c_void_p,                  # cand_sites (int64*)
        ctypes.c_int64,                   # n_cand_sites
        ctypes.c_char_p,                  # out_fseq_path
        ctypes.POINTER(_ExtractSummaryC), # out_summary
    ]
    lib.extract_region_to_fseq_c.restype = ctypes.c_int

    lib.extract_single_molecules_to_fmol_c.argtypes = [
        ctypes.POINTER(ctypes.c_char_p),  # bam_paths
        ctypes.c_int32,                   # n_bams
        ctypes.c_char_p,                  # chrom
        ctypes.c_int64,                   # reg_start
        ctypes.c_int64,                   # reg_end
        ctypes.c_int64,                   # chunk_bp
        ctypes.c_int32,                   # n_threads
        ctypes.c_int32,                   # bgzf_threads
        ctypes.c_int32,                   # win_len
        ctypes.c_int32,                   # stride_bp
        ctypes.c_int32,                   # max_per_locus
        ctypes.c_int32,                   # min_m6a
        ctypes.c_int32,                   # min_dyads
        ctypes.c_int32,                   # m6a_ml_thresh
        ctypes.c_int32,                   # min_mapq
        ctypes.c_int32,                   # require_phased
        ctypes.c_int32,                   # max_mols_tile
        ctypes.c_char_p,                  # out_fmol_path
        ctypes.POINTER(_ExtractSummaryC), # out_summary
    ]
    lib.extract_single_molecules_to_fmol_c.restype = ctypes.c_int

    lib.extract_region_fused_c.argtypes = [
        ctypes.POINTER(ctypes.c_char_p),  # bam_paths
        ctypes.c_int32,                   # n_bams
        ctypes.c_char_p,                  # chrom
        ctypes.c_int64,                   # reg_start
        ctypes.c_int64,                   # reg_end
        ctypes.c_int64,                   # chunk_bp
        ctypes.c_int32,                   # n_threads
        ctypes.c_int32,                   # bgzf_threads
        ctypes.c_int32,                   # win_len
        ctypes.c_int32,                   # contrast_len
        ctypes.c_int32,                   # min_hp_cov
        ctypes.c_double,                  # min_purity
        ctypes.c_double,                  # min_acc
        ctypes.c_int32,                   # max_diffs_contrast
        ctypes.c_int32,                   # min_spacing
        ctypes.c_int32,                   # m6a_ml_thresh
        ctypes.c_int32,                   # min_mapq
        ctypes.c_int32,                   # max_snps_tile
        ctypes.c_void_p,                  # cand_sites
        ctypes.c_int64,                   # n_cand_sites
        ctypes.c_char_p,                  # out_fseq_path
        ctypes.c_int32,                   # sm_win_len
        ctypes.c_int32,                   # sm_stride_bp
        ctypes.c_int32,                   # sm_max_per_locus
        ctypes.c_int32,                   # sm_min_m6a
        ctypes.c_int32,                   # sm_min_dyads
        ctypes.c_int32,                   # sm_require_phased
        ctypes.c_int32,                   # sm_max_mols_tile
        ctypes.c_char_p,                  # out_fmol_path
        ctypes.POINTER(_ExtractSummaryC), # out_fseq_summary
        ctypes.POINTER(_ExtractSummaryC), # out_fmol_summary
    ]
    lib.extract_region_fused_c.restype = ctypes.c_int
    lib.set_hts_reference_c.argtypes = [ctypes.c_char_p]
    lib.set_hts_reference_c.restype = None
    _HTS_LIB = lib
    return lib


def _set_lib_ref(lib: ctypes.CDLL, ref_fasta: Path | str | None) -> None:
    if ref_fasta is not None and str(ref_fasta).strip():
        lib.set_hts_reference_c(str(ref_fasta).encode("utf-8"))
    else:
        lib.set_hts_reference_c(b"")


def extract_region_hts_fseq(
    bam_paths: list[Path] | Path,
    chrom: str,
    reg_start: int,
    reg_end: int,
    out_fseq: Path,
    *,
    ref_fasta: Path | str | None = None,
    threads: int = 4,
    bgzf_threads: int = 1,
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
    candidate_sites: np.ndarray | None = None,
) -> dict:
    """Run bare-metal C+htslib+pthreads extraction directly into a flat mmap `.fseq` file (BAM or CRAM)."""
    t0 = time.perf_counter()
    lib = load_hts_extractor_lib(compile_if_missing=True)
    _set_lib_ref(lib, ref_fasta)
    if isinstance(bam_paths, (str, Path)):
        bam_list = [Path(bam_paths)]
    else:
        bam_list = [Path(p) for p in bam_paths]

    c_bams = (ctypes.c_char_p * len(bam_list))(*[str(p).encode("utf-8") for p in bam_list])
    out_fseq = Path(out_fseq)
    out_fseq.parent.mkdir(parents=True, exist_ok=True)

    cand_ptr = 0
    cand_n = 0
    if candidate_sites is not None and len(candidate_sites) > 0:
        cand_arr = np.ascontiguousarray(candidate_sites, dtype=np.int64)
        cand_ptr = cand_arr.ctypes.data
        cand_n = int(len(cand_arr))
    else:
        cand_arr = None

    summary = _ExtractSummaryC()
    rc = lib.extract_region_to_fseq_c(
        c_bams,
        len(bam_list),
        chrom.encode("utf-8"),
        int(reg_start),
        int(reg_end),
        int(chunk_bp),
        int(threads),
        int(bgzf_threads),
        int(win_len),
        int(contrast_len),
        int(min_hp_cov),
        float(min_purity),
        float(min_acc),
        int(max_diffs_contrast),
        int(min_spacing),
        int(m6a_ml_thresh),
        int(min_mapq),
        int(max_snps_tile),
        cand_ptr,
        cand_n,
        str(out_fseq).encode("utf-8"),
        ctypes.byref(summary),
    )
    if rc != 0:
        raise RuntimeError(f"extract_region_to_fseq_c failed with status {rc}")

    wall_s = time.perf_counter() - t0
    span_mb = (reg_end - reg_start) / 1e6
    sz_mb = out_fseq.stat().st_size / (1024 * 1024)
    return {
        "region": f"{chrom}:{reg_start}-{reg_end}",
        "backend": "htslib_c_pthreads",
        "n_bams": len(bam_list),
        "vcf_guided": cand_n > 0,
        "span_mb": round(span_mb, 2),
        "threads": int(threads),
        "bgzf_threads": int(bgzf_threads),
        "n_tiles": int(summary.n_tiles),
        "wall_s": round(wall_s, 3),
        "mb_per_s": round(span_mb / max(wall_s, 1e-6), 3),
        "reads_scanned": int(summary.reads_scanned),
        "reads_used": int(summary.reads_used),
        "reads_used_per_s": round(summary.reads_used / max(wall_s, 1e-6), 1),
        "mod_calls_M": round(summary.mod_calls / 1e6, 3),
        "mod_calls_M_per_s": round((summary.mod_calls / 1e6) / max(wall_s, 1e-6), 3),
        "n_het_snps": int(summary.n_snps),
        "fseq_mb": round(sz_mb, 3),
        "bytes_per_pair": int(32 + 4 * win_len),
        "out_fseq": str(out_fseq),
    }


def fseq_record_dtype(win_len: int) -> np.dtype:
    """Exact NumPy structured dtype matching `FseqRecMeta + seq1/mod1/seq2/mod2`."""
    return np.dtype(
        [
            ("coord", "<i8"),
            ("acc100_hp1", "<f4"),
            ("acc100_hp2", "<f4"),
            ("delta_5mc100", "<f4"),
            ("cov_hp1", "<f4"),
            ("cov_hp2", "<f4"),
            ("n_diffs_100", "<u2"),
            ("flags", "<u2"),
            ("seq1", "u1", (win_len,)),
            ("mod1", "u1", (win_len,)),
            ("seq2", "u1", (win_len,)),
            ("mod2", "u1", (win_len,)),
        ],
        align=False,
    )


class FseqMmapFile:
    """Zero-copy memory-mapped reader for a flat `.fseq` diploid allelic binary file."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        with open(self.path, "rb") as fh:
            raw_hdr = fh.read(FSEQ_HEADER_BYTES)
        if len(raw_hdr) < FSEQ_HEADER_BYTES or raw_hdr[:8] != FSEQ_MAGIC:
            raise ValueError(f"Invalid .fseq header in {self.path}")
        self.version, self.win_len, self.contrast_len, self.record_bytes, self.n_records = struct.unpack(
            "<IIIIQ", raw_hdr[8:32]
        )
        self.dtype = fseq_record_dtype(self.win_len)
        assert self.dtype.itemsize == self.record_bytes
        if self.n_records > 0:
            self.mmap = np.memmap(
                self.path, dtype=self.dtype, mode="r", offset=FSEQ_HEADER_BYTES, shape=(self.n_records,)
            )
        else:
            self.mmap = np.empty((0,), dtype=self.dtype)

    def __len__(self) -> int:
        return int(self.n_records)

    @property
    def coords(self) -> np.ndarray:
        return self.mmap["coord"]

    @property
    def delta_acc100(self) -> np.ndarray:
        return (self.mmap["acc100_hp2"] - self.mmap["acc100_hp1"]).astype(np.float32)

    @property
    def delta_5mc100(self) -> np.ndarray:
        return self.mmap["delta_5mc100"]

    def snp_weights(self, idx: np.ndarray | slice = slice(None)) -> np.ndarray:
        rec = self.mmap[idx]
        c1 = np.maximum(rec["cov_hp1"].astype(np.float32), 1.0)
        c2 = np.maximum(rec["cov_hp2"].astype(np.float32), 1.0)
        a1 = rec["acc100_hp1"].astype(np.float32)
        a2 = rec["acc100_hp2"].astype(np.float32)
        cov_prec = np.minimum(1.0 / (1.0 / c1 + 1.0 / c2), 25.0)
        return cov_prec * (0.5 + 4.0 * np.maximum(a1, a2))


def rc_fseq_u8(seq_u8: torch.Tensor, mod_u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact reverse-complement on packed uint8 (seq in 0..3, mod in 0..255) in 2 tensor ops.

    Because A(0)<->T(3) and C(1)<->G(2), `3 - seq` complements DNA and reversing `mod` alongside
    `seq` automatically swaps mA<->TomA and mC<->GomC upon unpacking!
    """
    return (3 - seq_u8).flip(-1), mod_u8.flip(-1)


def unpack_fseq_u8_to_x8(
    seq_u8: torch.Tensor,
    mod_u8: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Unpack packed uint8 `[B, L]` `(seq, mod)` -> `[B, 8, L]` `[A,C,G,T,mA,TomA,mC,GomC]` on GPU/CPU."""
    oh = F.one_hot(seq_u8.long().clamp(0, 3), num_classes=4).permute(0, 2, 1).to(dtype=dtype)
    m = mod_u8.to(dtype=dtype).unsqueeze(1) * (1.0 / 255.0)
    # Channel order: mA (A=0), TomA (T=3), mC (C=1), GomC (G=2)
    mod4 = oh[:, (0, 3, 1, 2), :] * m
    return torch.cat([oh, mod4], dim=1)


class FseqMmapStreamDataset(IterableDataset):
    """Zero-copy mmap producer dataset yielding packed `uint8` batches (1 KB/pair over PCIe!)."""

    def __init__(
        self,
        fseq_paths: list[Path] | Path,
        *,
        batch_size: int = 32,
        rc_augment: bool = True,
        shuffle: bool = True,
        max_pairs_epoch: int = 0,
        ddp_rank: int = 0,
        ddp_world: int = 1,
        seed: int = 17,
    ) -> None:
        super().__init__()
        if isinstance(fseq_paths, (str, Path)):
            p = Path(fseq_paths)
            self.paths = sorted(p.glob("*.fseq")) if p.is_dir() else [p]
        else:
            self.paths = [Path(x) for x in fseq_paths]
        if not self.paths:
            raise FileNotFoundError(f"No .fseq files found in {fseq_paths}")
        self.batch_size = int(batch_size)
        self.rc_augment = bool(rc_augment)
        self.shuffle = bool(shuffle)
        self.max_pairs_epoch = int(max_pairs_epoch)
        self.ddp_rank = int(ddp_rank)
        self.ddp_world = max(int(ddp_world), 1)
        self.seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __iter__(self):
        wi = get_worker_info()
        w_id = wi.id if wi is not None else 0
        n_w = wi.num_workers if wi is not None else 1
        global_worker = self.ddp_rank * n_w + w_id
        total_workers = self.ddp_world * n_w
        rng = np.random.default_rng(self.seed + 10007 * self._epoch + 97 * global_worker)

        mmaps = [FseqMmapFile(p) for p in self.paths]
        lengths = [len(m) for m in mmaps]
        cum = np.cumsum([0] + lengths)
        total_n = int(cum[-1])
        if total_n == 0:
            return

        # Partition indices deterministically across all (ddp_rank, worker_id)
        if self.shuffle:
            ep_rng = np.random.default_rng(self.seed + 10007 * self._epoch)
            all_idx = ep_rng.permutation(total_n)
        else:
            all_idx = np.arange(total_n, dtype=np.int64)
        if self.max_pairs_epoch > 0 and self.max_pairs_epoch < total_n:
            all_idx = all_idx[: self.max_pairs_epoch]
        my_idx = all_idx[global_worker::total_workers]

        # Single-file fast path (zero searchsorted overhead!)
        single = len(mmaps) == 1
        mm0 = mmaps[0] if single else None

        for s0 in range(0, len(my_idx), self.batch_size):
            idx = my_idx[s0 : s0 + self.batch_size]
            if self.shuffle and len(idx) < 4:
                continue
            if single and mm0 is not None:
                rec = mm0.mmap[idx]
                s1 = torch.from_numpy(np.array(rec["seq1"], copy=True))
                m1 = torch.from_numpy(np.array(rec["mod1"], copy=True))
                s2 = torch.from_numpy(np.array(rec["seq2"], copy=True))
                m2 = torch.from_numpy(np.array(rec["mod2"], copy=True))
                w = torch.from_numpy(mm0.snp_weights(idx).astype(np.float32))
            else:
                f_ids = np.searchsorted(cum[1:], idx, side="right")
                loc_ids = idx - cum[f_ids]
                L = mmaps[0].win_len
                s1_a = np.empty((len(idx), L), dtype=np.uint8)
                m1_a = np.empty((len(idx), L), dtype=np.uint8)
                s2_a = np.empty((len(idx), L), dtype=np.uint8)
                m2_a = np.empty((len(idx), L), dtype=np.uint8)
                w_a = np.empty((len(idx),), dtype=np.float32)
                for fi in np.unique(f_ids):
                    sel = f_ids == fi
                    li = loc_ids[sel]
                    rec = mmaps[int(fi)].mmap[li]
                    s1_a[sel] = rec["seq1"]
                    m1_a[sel] = rec["mod1"]
                    s2_a[sel] = rec["seq2"]
                    m2_a[sel] = rec["mod2"]
                    w_a[sel] = mmaps[int(fi)].snp_weights(li)
                s1, m1, s2, m2, w = (
                    torch.from_numpy(s1_a),
                    torch.from_numpy(m1_a),
                    torch.from_numpy(s2_a),
                    torch.from_numpy(m2_a),
                    torch.from_numpy(w_a),
                )

            if self.rc_augment:
                flip_mask = torch.from_numpy(rng.random(len(idx)) < 0.5)
                if bool(flip_mask.any()):
                    s1_rc, m1_rc = rc_fseq_u8(s1, m1)
                    s2_rc, m2_rc = rc_fseq_u8(s2, m2)
                    fm = flip_mask[:, None]
                    s1 = torch.where(fm, s1_rc, s1)
                    m1 = torch.where(fm, m1_rc, m1)
                    s2 = torch.where(fm, s2_rc, s2)
                    m2 = torch.where(fm, m2_rc, m2)

            yield s1, m1, s2, m2, w


def build_fseq_mmap_dataloader(
    fseq_paths: list[Path] | Path,
    *,
    batch_size: int = 32,
    num_workers: int = 2,
    prefetch_factor: int = 4,
    pin_memory: bool = False,
    rc_augment: bool = True,
    shuffle: bool = True,
    max_pairs_epoch: int = 0,
    ddp_rank: int = 0,
    ddp_world: int = 1,
    seed: int = 17,
) -> tuple[FseqMmapStreamDataset, DataLoader]:
    """Create a zero-copy mmap producer-consumer DataLoader emitting packed uint8 batches."""
    ds = FseqMmapStreamDataset(
        fseq_paths,
        batch_size=batch_size,
        rc_augment=rc_augment,
        shuffle=shuffle,
        max_pairs_epoch=max_pairs_epoch,
        ddp_rank=ddp_rank,
        ddp_world=ddp_world,
        seed=seed,
    )
    kw = {}
    if num_workers > 0:
        kw["prefetch_factor"] = prefetch_factor
        kw["persistent_workers"] = False
        kw["multiprocessing_context"] = "spawn"
    loader = DataLoader(ds, batch_size=None, num_workers=num_workers, pin_memory=pin_memory, **kw)
    return ds, loader


FMOL_MAGIC = b"FMOL0001"


def extract_single_molecules_hts_fmol(
    bam_paths: list[Path] | Path,
    chrom: str,
    reg_start: int,
    reg_end: int,
    out_fmol: Path,
    *,
    ref_fasta: Path | str | None = None,
    threads: int = 4,
    bgzf_threads: int = 1,
    chunk_bp: int = 2_000_000,
    win_len: int = 512,
    stride_bp: int = 2000,
    max_per_locus: int = 2,
    min_m6a: int = 3,
    min_dyads: int = 1,
    m6a_ml_thresh: int = 200,
    min_mapq: int = 20,
    require_phased: bool = False,
    max_mols_tile: int = 0,
) -> dict:
    """Pure-C99 multi-threaded single-molecule fiber extraction -> flat mmap `.fmol` (BAM or CRAM)."""
    t0 = time.perf_counter()
    lib = load_hts_extractor_lib(compile_if_missing=True)
    _set_lib_ref(lib, ref_fasta)
    bam_list = [Path(bam_paths)] if isinstance(bam_paths, (str, Path)) else [Path(p) for p in bam_paths]
    c_bams = (ctypes.c_char_p * len(bam_list))(*[str(p).encode("utf-8") for p in bam_list])
    out_fmol = Path(out_fmol)
    out_fmol.parent.mkdir(parents=True, exist_ok=True)

    summary = _ExtractSummaryC()
    rc = lib.extract_single_molecules_to_fmol_c(
        c_bams,
        len(bam_list),
        chrom.encode("utf-8"),
        int(reg_start),
        int(reg_end),
        int(chunk_bp),
        int(threads),
        int(bgzf_threads),
        int(win_len),
        int(stride_bp),
        int(max_per_locus),
        int(min_m6a),
        int(min_dyads),
        int(m6a_ml_thresh),
        int(min_mapq),
        1 if require_phased else 0,
        int(max_mols_tile),
        str(out_fmol).encode("utf-8"),
        ctypes.byref(summary),
    )
    if rc != 0:
        raise RuntimeError(f"extract_single_molecules_to_fmol_c failed with status {rc}")

    wall_s = time.perf_counter() - t0
    span_mb = (reg_end - reg_start) / 1e6
    sz_mb = out_fmol.stat().st_size / (1024 * 1024)
    return {
        "region": f"{chrom}:{reg_start}-{reg_end}",
        "backend": "htslib_c_pthreads_fmol",
        "n_bams": len(bam_list),
        "span_mb": round(span_mb, 2),
        "threads": int(threads),
        "n_tiles": int(summary.n_tiles),
        "wall_s": round(wall_s, 3),
        "mb_per_s": round(span_mb / max(wall_s, 1e-6), 3),
        "reads_scanned": int(summary.reads_scanned),
        "reads_used": int(summary.reads_used),
        "n_molecules": int(summary.n_snps),
        "mols_per_s": round(summary.n_snps / max(wall_s, 1e-6), 1),
        "fmol_mb": round(sz_mb, 3),
        "bytes_per_mol": int(32 + 3 * win_len),
        "out_fmol": str(out_fmol),
    }


def extract_region_hts_fused(
    bam_paths: list[Path] | Path,
    chrom: str,
    reg_start: int,
    reg_end: int,
    out_fseq: Path,
    out_fmol: Path,
    *,
    ref_fasta: Path | str | None = None,
    threads: int = 4,
    bgzf_threads: int = 1,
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
    candidate_sites: np.ndarray | None = None,
    sm_win_len: int = 512,
    sm_stride_bp: int = 2000,
    sm_max_per_locus: int = 2,
    sm_min_m6a: int = 3,
    sm_min_dyads: int = 1,
    sm_require_phased: bool = False,
    sm_max_mols_tile: int = 0,
) -> tuple[dict, dict]:
    """Single-pass pure-C99 `htslib+pthreads` extractor emitting BOTH `.fseq` and `.fmol` in one BAM/CRAM pass."""
    t0 = time.perf_counter()
    lib = load_hts_extractor_lib(compile_if_missing=True)
    _set_lib_ref(lib, ref_fasta)
    bam_list = [Path(bam_paths)] if isinstance(bam_paths, (str, Path)) else [Path(p) for p in bam_paths]
    c_bams = (ctypes.c_char_p * len(bam_list))(*[str(p).encode("utf-8") for p in bam_list])
    out_fseq, out_fmol = Path(out_fseq), Path(out_fmol)
    out_fseq.parent.mkdir(parents=True, exist_ok=True)
    out_fmol.parent.mkdir(parents=True, exist_ok=True)

    cand_ptr = None
    cand_n = 0
    if candidate_sites is not None and len(candidate_sites) > 0:
        cand_arr = np.ascontiguousarray(candidate_sites, dtype=np.int64)
        cand_ptr = cand_arr.ctypes.data
        cand_n = int(len(cand_arr))
    else:
        cand_arr = None

    s_fseq = _ExtractSummaryC()
    s_fmol = _ExtractSummaryC()
    rc = lib.extract_region_fused_c(
        c_bams, len(bam_list), chrom.encode("utf-8"),
        int(reg_start), int(reg_end), int(chunk_bp), int(threads), int(bgzf_threads),
        int(win_len), int(contrast_len), int(min_hp_cov), float(min_purity), float(min_acc),
        int(max_diffs_contrast), int(min_spacing), int(m6a_ml_thresh), int(min_mapq),
        int(max_snps_tile), cand_ptr, cand_n, str(out_fseq).encode("utf-8"),
        int(sm_win_len), int(sm_stride_bp), int(sm_max_per_locus), int(sm_min_m6a),
        int(sm_min_dyads), 1 if sm_require_phased else 0, int(sm_max_mols_tile),
        str(out_fmol).encode("utf-8"), ctypes.byref(s_fseq), ctypes.byref(s_fmol),
    )
    if rc != 0:
        raise RuntimeError(f"extract_region_fused_c failed with status {rc}")

    wall_s = time.perf_counter() - t0
    span_mb = (reg_end - reg_start) / 1e6
    fseq_mb = out_fseq.stat().st_size / (1024 * 1024)
    fmol_mb = out_fmol.stat().st_size / (1024 * 1024)
    st_fseq = {
        "region": f"{chrom}:{reg_start}-{reg_end}",
        "backend": "htslib_c_pthreads_fused",
        "n_bams": len(bam_list),
        "vcf_guided": cand_n > 0,
        "span_mb": round(span_mb, 2),
        "threads": int(threads),
        "bgzf_threads": int(bgzf_threads),
        "n_tiles": int(s_fseq.n_tiles),
        "wall_s": round(wall_s, 3),
        "mb_per_s": round(span_mb / max(wall_s, 1e-6), 3),
        "reads_scanned": int(s_fseq.reads_scanned),
        "reads_used": int(s_fseq.reads_used),
        "reads_used_per_s": round(s_fseq.reads_used / max(wall_s, 1e-6), 1),
        "mod_calls_M": round(s_fseq.mod_calls / 1e6, 3),
        "mod_calls_M_per_s": round((s_fseq.mod_calls / 1e6) / max(wall_s, 1e-6), 3),
        "n_het_snps": int(s_fseq.n_snps),
        "fseq_mb": round(fseq_mb, 3),
        "bytes_per_pair": int(32 + 4 * win_len),
        "out_fseq": str(out_fseq),
    }
    st_fmol = {
        "region": f"{chrom}:{reg_start}-{reg_end}",
        "backend": "htslib_c_pthreads_fused",
        "n_bams": len(bam_list),
        "span_mb": round(span_mb, 2),
        "threads": int(threads),
        "n_tiles": int(s_fmol.n_tiles),
        "wall_s": round(wall_s, 3),
        "mb_per_s": round(span_mb / max(wall_s, 1e-6), 3),
        "reads_scanned": int(s_fmol.reads_scanned),
        "reads_used": int(s_fmol.reads_used),
        "n_molecules": int(s_fmol.n_snps),
        "mols_per_s": round(s_fmol.n_snps / max(wall_s, 1e-6), 1),
        "fmol_mb": round(fmol_mb, 3),
        "bytes_per_mol": int(32 + 3 * sm_win_len),
        "out_fmol": str(out_fmol),
    }
    return st_fseq, st_fmol


def fmol_record_dtype(win_len: int) -> np.dtype:
    """Exact NumPy structured dtype matching `FmolRecMeta + seq/mod/nuc_flags`."""
    return np.dtype(
        [
            ("coord", "<i8"),
            ("m6a_rate", "<f4"),
            ("n_m6a", "<u2"),
            ("n_dyads", "<u2"),
            ("mapq", "<u2"),
            ("hp", "u1"),
            ("is_rev", "u1"),
            ("reserved", "u1", (12,)),
            ("seq", "u1", (win_len,)),
            ("mod", "u1", (win_len,)),
            ("nuc_flags", "u1", (win_len,)),
        ],
        align=False,
    )


class FmolMmapFile:
    """Zero-copy memory-mapped reader for a flat `.fmol` single-molecule chromatin fiber file."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        with open(self.path, "rb") as fh:
            raw_hdr = fh.read(FSEQ_HEADER_BYTES)
        if len(raw_hdr) < FSEQ_HEADER_BYTES or raw_hdr[:8] != FMOL_MAGIC:
            raise ValueError(f"Invalid .fmol header in {self.path}")
        self.version, self.win_len, self.record_bytes, self.flags, self.n_records = struct.unpack(
            "<IIIIQ", raw_hdr[8:32]
        )
        self.dtype = fmol_record_dtype(self.win_len)
        assert self.dtype.itemsize == self.record_bytes
        if self.n_records > 0:
            self.mmap = np.memmap(
                self.path, dtype=self.dtype, mode="r", offset=FSEQ_HEADER_BYTES, shape=(self.n_records,)
            )
        else:
            self.mmap = np.empty((0,), dtype=self.dtype)

    def __len__(self) -> int:
        return int(self.n_records)


def rc_fmol_u8(
    seq_u8: torch.Tensor, mod_u8: torch.Tensor, nfg_u8: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact RC on packed single-molecule uint8 tensors `(seq, mod, nuc_flags)`."""
    return (3 - seq_u8).flip(-1), mod_u8.flip(-1), nfg_u8.flip(-1)


class FmolMmapStreamDataset(IterableDataset):
    """Zero-copy mmap producer dataset yielding packed single-molecule `(seq, mod, nuc_flags)` uint8 batches."""

    def __init__(
        self,
        fmol_paths: list[Path] | Path,
        *,
        batch_size: int = 32,
        rc_augment: bool = True,
        shuffle: bool = True,
        max_mols_epoch: int = 0,
        ddp_rank: int = 0,
        ddp_world: int = 1,
        seed: int = 17,
    ) -> None:
        super().__init__()
        if isinstance(fmol_paths, (str, Path)):
            p = Path(fmol_paths)
            self.paths = sorted(p.glob("*.fmol")) if p.is_dir() else [p]
        else:
            self.paths = [Path(x) for x in fmol_paths]
        if not self.paths:
            raise FileNotFoundError(f"No .fmol files found in {fmol_paths}")
        self.batch_size = int(batch_size)
        self.rc_augment = bool(rc_augment)
        self.shuffle = bool(shuffle)
        self.max_mols_epoch = int(max_mols_epoch)
        self.ddp_rank = int(ddp_rank)
        self.ddp_world = max(int(ddp_world), 1)
        self.seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __iter__(self):
        wi = get_worker_info()
        w_id = wi.id if wi is not None else 0
        n_w = wi.num_workers if wi is not None else 1
        global_worker = self.ddp_rank * n_w + w_id
        total_workers = self.ddp_world * n_w
        rng = np.random.default_rng(self.seed + 10007 * self._epoch + 97 * global_worker)

        mmaps = [FmolMmapFile(p) for p in self.paths]
        lengths = [len(m) for m in mmaps]
        cum = np.cumsum([0] + lengths)
        total_n = int(cum[-1])
        if total_n == 0:
            return

        if self.shuffle:
            ep_rng = np.random.default_rng(self.seed + 10007 * self._epoch)
            all_idx = ep_rng.permutation(total_n)
        else:
            all_idx = np.arange(total_n, dtype=np.int64)
        if self.max_mols_epoch > 0 and self.max_mols_epoch < total_n:
            all_idx = all_idx[: self.max_mols_epoch]
        my_idx = all_idx[global_worker::total_workers]

        single = len(mmaps) == 1
        mm0 = mmaps[0] if single else None

        for s0 in range(0, len(my_idx), self.batch_size):
            idx = my_idx[s0 : s0 + self.batch_size]
            if self.shuffle and len(idx) < 4:
                continue
            if single and mm0 is not None:
                rec = mm0.mmap[idx]
                s_t = torch.from_numpy(np.array(rec["seq"], copy=True))
                m_t = torch.from_numpy(np.array(rec["mod"], copy=True))
                f_t = torch.from_numpy(np.array(rec["nuc_flags"], copy=True))
            else:
                f_ids = np.searchsorted(cum[1:], idx, side="right")
                loc_ids = idx - cum[f_ids]
                L = mmaps[0].win_len
                s_a = np.empty((len(idx), L), dtype=np.uint8)
                m_a = np.empty((len(idx), L), dtype=np.uint8)
                f_a = np.empty((len(idx), L), dtype=np.uint8)
                for fi in np.unique(f_ids):
                    sel = f_ids == fi
                    rec = mmaps[int(fi)].mmap[loc_ids[sel]]
                    s_a[sel] = rec["seq"]
                    m_a[sel] = rec["mod"]
                    f_a[sel] = rec["nuc_flags"]
                s_t, m_t, f_t = torch.from_numpy(s_a), torch.from_numpy(m_a), torch.from_numpy(f_a)

            if self.rc_augment:
                flip_mask = torch.from_numpy(rng.random(len(idx)) < 0.5)
                if bool(flip_mask.any()):
                    sr, mr, fr = rc_fmol_u8(s_t, m_t, f_t)
                    fm = flip_mask[:, None]
                    s_t = torch.where(fm, sr, s_t)
                    m_t = torch.where(fm, mr, m_t)
                    f_t = torch.where(fm, fr, f_t)
            yield s_t, m_t, f_t


def build_fmol_mmap_dataloader(
    fmol_paths: list[Path] | Path,
    *,
    batch_size: int = 32,
    num_workers: int = 2,
    prefetch_factor: int = 4,
    pin_memory: bool = False,
    rc_augment: bool = True,
    shuffle: bool = True,
    max_mols_epoch: int = 0,
    ddp_rank: int = 0,
    ddp_world: int = 1,
    seed: int = 17,
) -> tuple[FmolMmapStreamDataset, DataLoader]:
    """Create a zero-copy mmap producer-consumer DataLoader over `.fmol` single-molecule fibers."""
    ds = FmolMmapStreamDataset(
        fmol_paths,
        batch_size=batch_size,
        rc_augment=rc_augment,
        shuffle=shuffle,
        max_mols_epoch=max_mols_epoch,
        ddp_rank=ddp_rank,
        ddp_world=ddp_world,
        seed=seed,
    )
    kw = {}
    if num_workers > 0:
        kw["prefetch_factor"] = prefetch_factor
        kw["persistent_workers"] = False
        kw["multiprocessing_context"] = "spawn"
    loader = DataLoader(ds, batch_size=None, num_workers=num_workers, pin_memory=pin_memory, **kw)
    return ds, loader


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("allelic", "single-mol", "both"), default="allelic")
    ap.add_argument("--bam", type=Path, nargs="+", default=[DEFAULT_BAM], help="One or more phased BAM/CRAM files.")
    ap.add_argument("--bam-list", type=Path, default=None, help="Optional newline-delimited list of BAM/CRAM paths (1000x multi-flowcell).")
    ap.add_argument("--ref", type=Path, default=None, help="Reference FASTA (.fa with .fai) required when reading CRAM files.")
    ap.add_argument("--chrom", default="chr20")
    ap.add_argument("--chroms", default=None, help="Comma-separated chromosomes for full-chromosome multi-chrom extraction (e.g. chr1,chr2,...,chr20).")
    ap.add_argument("--start", type=int, default=None, help="Single-region 0-based start (omit for default chr20 tr/va/te splits).")
    ap.add_argument("--end", type=int, default=None, help="Single-region 0-based end.")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/tfin3d_fiberseq/chr20_fseq"))
    ap.add_argument("--out-file", type=Path, default=None, help="Output .fseq/.fmol path when --start/--end are specified.")
    ap.add_argument("--threads", type=int, default=min(os.cpu_count() or 4, 64))
    ap.add_argument("--bgzf-threads", type=int, default=1)
    ap.add_argument("--chunk-mb", type=float, default=2.0)
    ap.add_argument("--win-len", type=int, default=256)
    ap.add_argument("--sm-win-len", type=int, default=512)
    ap.add_argument("--sm-stride-bp", type=int, default=2000)
    ap.add_argument("--sm-max-per-locus", type=int, default=2)
    ap.add_argument("--contrast-len", type=int, default=100)
    ap.add_argument("--min-hp-cov", type=int, default=5)
    ap.add_argument("--min-acc", type=float, default=0.06)
    ap.add_argument("--vcf", type=Path, default=None, help="Optional phased het-SNP VCF (.vcf/.vcf.gz) or 2-col TSV.")
    args = ap.parse_args()

    bams = list(args.bam)
    if args.bam_list is not None:
        bams = [Path(l.strip()) for l in args.bam_list.read_text().splitlines() if l.strip() and not l.startswith("#")]

    cand = load_candidate_sites(args.vcf, args.chrom) if args.vcf is not None else None
    chunk_bp = int(round(args.chunk_mb * 1_000_000))

    if args.chroms:
        import pysam
        chrom_list = [c.strip() for c in args.chroms.split(",") if c.strip()]
        mode_open = "rc" if str(bams[0]).endswith(".cram") else "rb"
        with pysam.AlignmentFile(str(bams[0]), mode_open, reference_filename=(str(args.ref) if args.ref else None)) as af:
            sq_lens = {af.get_reference_name(i): int(af.get_reference_length(af.get_reference_name(i))) for i in range(af.nreferences)}
        all_st = {"win_len": args.win_len, "sm_win_len": args.sm_win_len, "contrast_len": args.contrast_len, "chroms": {}}
        t0 = time.perf_counter()
        for ch in chrom_list:
            if ch not in sq_lens:
                raise ValueError(f"Chromosome {ch!r} not found in alignment header")
            s0, s1 = 0, sq_lens[ch]
            cand_c = load_candidate_sites(args.vcf, ch) if args.vcf is not None else None
            if args.mode == "both":
                st_f, st_m = extract_region_hts_fused(
                    bams, ch, s0, s1, args.out_dir / f"{ch}.fseq", args.out_dir / f"{ch}.fmol",
                    ref_fasta=args.ref, threads=args.threads, bgzf_threads=args.bgzf_threads, chunk_bp=chunk_bp,
                    win_len=args.win_len, contrast_len=args.contrast_len, min_hp_cov=args.min_hp_cov,
                    min_acc=args.min_acc, candidate_sites=cand_c, sm_win_len=args.sm_win_len,
                    sm_stride_bp=args.sm_stride_bp, sm_max_per_locus=args.sm_max_per_locus,
                )
                all_st["chroms"][ch] = {"fseq": st_f, "fmol": st_m}
                print(f"FUSED {ch}: snps={st_f['n_het_snps']} mols={st_m['n_molecules']} ({st_f['wall_s']}s)", flush=True)
            elif args.mode == "allelic":
                st_f = extract_region_hts_fseq(
                    bams, ch, s0, s1, args.out_dir / f"{ch}.fseq",
                    ref_fasta=args.ref, threads=args.threads, bgzf_threads=args.bgzf_threads, chunk_bp=chunk_bp,
                    win_len=args.win_len, contrast_len=args.contrast_len, min_hp_cov=args.min_hp_cov,
                    min_acc=args.min_acc, candidate_sites=cand_c,
                )
                all_st["chroms"][ch] = st_f
                print(f"FSEQ {ch}: snps={st_f['n_het_snps']} ({st_f['wall_s']}s)", flush=True)
            else:
                st_m = extract_single_molecules_hts_fmol(
                    bams, ch, s0, s1, args.out_dir / f"{ch}.fmol",
                    ref_fasta=args.ref, threads=args.threads, bgzf_threads=args.bgzf_threads, chunk_bp=chunk_bp,
                    win_len=args.sm_win_len, stride_bp=args.sm_stride_bp, max_per_locus=args.sm_max_per_locus,
                )
                all_st["chroms"][ch] = st_m
                print(f"FMOL {ch}: mols={st_m['n_molecules']} ({st_m['wall_s']}s)", flush=True)
        all_st["total_wall_s"] = round(time.perf_counter() - t0, 3)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "manifest.json").write_text(json.dumps(all_st, indent=2) + "\n")
        print(f"Wrote multi-chrom mmap files to {args.out_dir} in {all_st['total_wall_s']:.2f}s", flush=True)
        return

    if args.start is not None and args.end is not None:
        if args.mode in ("allelic", "both"):
            out_p = args.out_file if (args.out_file and args.mode == "allelic") else (args.out_dir / f"{args.chrom}_{args.start}_{args.end}.fseq")
            st = extract_region_hts_fseq(
                bams, args.chrom, args.start, args.end, out_p,
                ref_fasta=args.ref, threads=args.threads, bgzf_threads=args.bgzf_threads, chunk_bp=chunk_bp,
                win_len=args.win_len, contrast_len=args.contrast_len,
                min_hp_cov=args.min_hp_cov, min_acc=args.min_acc, candidate_sites=cand,
            )
            print(json.dumps(st, indent=2), flush=True)
        if args.mode in ("single-mol", "both"):
            out_m = args.out_file if (args.out_file and args.mode == "single-mol") else (args.out_dir / f"{args.chrom}_{args.start}_{args.end}.fmol")
            st_m = extract_single_molecules_hts_fmol(
                bams, args.chrom, args.start, args.end, out_m,
                ref_fasta=args.ref, threads=args.threads, bgzf_threads=args.bgzf_threads, chunk_bp=chunk_bp,
                win_len=args.sm_win_len, stride_bp=args.sm_stride_bp, max_per_locus=args.sm_max_per_locus,
            )
            print(json.dumps(st_m, indent=2), flush=True)
        return

    splits = {"tr": (1_000_000, 41_000_000), "va": (42_000_000, 48_000_000), "te": (49_000_000, 63_000_000)}
    all_st = {"win_len": args.win_len, "sm_win_len": args.sm_win_len, "contrast_len": args.contrast_len}
    t0 = time.perf_counter()
    for name, (s0, s1) in splits.items():
        if args.mode in ("allelic", "both"):
            st = extract_region_hts_fseq(
                bams, args.chrom, s0, s1, args.out_dir / f"{name}.fseq",
                ref_fasta=args.ref, threads=args.threads, bgzf_threads=args.bgzf_threads, chunk_bp=chunk_bp,
                win_len=args.win_len, contrast_len=args.contrast_len,
                min_hp_cov=args.min_hp_cov, min_acc=args.min_acc, candidate_sites=cand,
            )
            all_st[name] = st
            print(f"FSEQ {name}: {json.dumps(st)}", flush=True)
        if args.mode in ("single-mol", "both"):
            st_m = extract_single_molecules_hts_fmol(
                bams, args.chrom, s0, s1, args.out_dir / f"{name}.fmol",
                ref_fasta=args.ref, threads=args.threads, bgzf_threads=args.bgzf_threads, chunk_bp=chunk_bp,
                win_len=args.sm_win_len, stride_bp=args.sm_stride_bp, max_per_locus=args.sm_max_per_locus,
            )
            all_st[f"sm_{name}"] = st_m
            print(f"FMOL {name}: {json.dumps(st_m)}", flush=True)
    all_st["total_wall_s"] = round(time.perf_counter() - t0, 3)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "manifest.json").write_text(json.dumps(all_st, indent=2) + "\n")
    print(f"Wrote flat mmap splits to {args.out_dir} in {all_st['total_wall_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
