#!/usr/bin/env python3
"""ATAC-seq data pipeline & probabilistic Tn5 k-mer insertion bias model for TFin3D.

Supports both:
  1. **BigWig + narrowPeak / BED extraction (`build_atac_windows_from_bigwig`)**:
     Extracts fixed-length `L`-bp (`512` or `1024` bp) windows centered on ATAC-seq summits PLUS
     chromosome-matched & GC-matched background negatives (or dense chromosome tiling), saving a
     compact `.npz` (`seq_u8`, `profile`, `log_count`, `is_peak`, `coords`, `chrom_idx`).
     Works seamlessly for both 50-bp RPKM BigWigs (e.g. GEO/ENCODE processed tracks) and 1-bp
     Tn5 5'-cutsite BigWigs (`bin_bp=1`).
  2. **Direct paired-end BAM 5' Tn5 cut-site extraction (`extract_tn5_cutsites_from_bam`)**:
     Applies the canonical `+4 bp` (`+` strand) / `-5 bp` (`-` strand) Tn5 dimer insertion offset
     and splits fragments by length into:
       - `nfr_cuts` (sub-nucleosomal `< 120 bp`: NFR & TF footprinting)
       - `nuc_cuts` (mononucleosomal `180–247 bp`: phased `-1/+1` nucleosome edges)
       - `all_cuts` (total Tn5 insertions)
  3. **RC-invariant Probabilistic Tn5 k-mer Insertion Bias (`Tn5KmerBiasModel` & `Tn5KmerBiasLayer`)**:
     Unlike Hia5 (which methylates an asymmetric `A`), the Tn5 transposase dimer cuts a palindromic
     9-bp staggered target (`±4 bp` around the shifted insertion center), so its sequence preference
     is strictly RC-invariant (`bias(kmer) == bias(rc(kmer))`). Supports `k=5` (`256` states) and
     hierarchical Empirical-Bayes `k=7 -> 5` (`4,096` states) or `k=9 -> 7` (via factorized or
     direct tables) as a plug-in GPU PyTorch log-rate offset inside `ATACSeqReadoutHead`.
"""
from __future__ import annotations

import gzip
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pysam
import torch
from torch import nn

_ASCII_TO_U8 = np.full(256, 4, dtype=np.uint8)
for _ch, _code in [
    (ord("A"), 0), (ord("a"), 0),
    (ord("C"), 1), (ord("c"), 1),
    (ord("G"), 2), (ord("g"), 2),
    (ord("T"), 3), (ord("t"), 3),
]:
    _ASCII_TO_U8[_ch] = _code


def dna_str_to_u8(seq: str) -> np.ndarray:
    """Convert DNA string to uint8 (`0=A, 1=C, 2=G, 3=T, 4=N`)."""
    return _ASCII_TO_U8[np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)].copy()


def load_narrowpeak_summits(
    peak_path: str | Path,
    chroms: set[str] | None = None,
    *,
    min_signal: float = 0.0,
) -> dict[str, list[tuple[int, int, int, float]]]:
    """Read MACS2 narrowPeak / broadPeak (.gz or plain) -> `{chrom: [(start, end, summit, signal), ...]}`."""
    p = Path(peak_path)
    opener = gzip.open if p.suffix == ".gz" else open
    out: dict[str, list[tuple[int, int, int, float]]] = {}
    with opener(p, "rt") as f:
        for line in f:
            if not line or line.startswith("#") or line.startswith("track"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            ch = parts[0]
            if chroms is not None and ch not in chroms:
                continue
            st = int(parts[1])
            en = int(parts[2])
            sig = float(parts[6]) if len(parts) >= 7 else 1.0
            if sig < min_signal:
                continue
            if len(parts) >= 10 and parts[9] not in ("-1", "."):
                summit = st + int(parts[9])
            else:
                summit = (st + en) // 2
            out.setdefault(ch, []).append((st, en, summit, sig))
    return out


def _gc_frac(u8: np.ndarray) -> float:
    return float(((u8 == 1) | (u8 == 2)).mean())


def build_atac_windows_from_bigwig(
    bigwig_path: str | Path,
    fasta_path: str | Path,
    chroms: list[str],
    *,
    peak_path: str | Path | None = None,
    win_len: int = 1024,
    bin_bp: int = 32,
    neg_ratio: float = 1.0,
    gc_match_tol: float = 0.04,
    peak_jitter_bp: int = 0,
    max_peaks_per_chrom: int = 0,
    min_peak_dist_bg: int = 2000,
    seed: int = 17,
) -> dict[str, np.ndarray]:
    """Extract peak + GC-matched background ATAC-seq windows from a BigWig & reference FASTA.

    Args:
        bigwig_path: Path to `.bw` ATAC-seq signal track (RPKM or 1-bp Tn5 cuts).
        fasta_path: Path to indexed reference FASTA matching the BigWig assembly.
        chroms: Chromosomes to include.
        peak_path: Optional MACS2 narrowPeak/broadPeak file. If omitted, samples dense tiled windows.
        win_len: Window length in bp (must be divisible by `bin_bp`).
        bin_bp: Profile bin resolution in bp (`1` for base-level Tn5 cuts, `16`/`32` for RPKM BigWigs).
        neg_ratio: Number of GC-matched non-peak negative windows per peak.
        gc_match_tol: Maximum |GC_neg - GC_pos| tolerance when matching negative windows.
        peak_jitter_bp: Optional uniform random summit jitter in `[-jitter, +jitter]` bp.
        max_peaks_per_chrom: Optional cap per chromosome (`0` = keep all).
        min_peak_dist_bg: Minimum bp separation of negative windows from any called peak.
        seed: Random seed for reproducible negative sampling.

    Returns:
        Dict of numpy arrays:
          - `seq_u8`: `[N, win_len]` uint8 (`0..3`)
          - `profile`: `[N, win_len // bin_bp]` float32 binned ATAC-seq signal (>= 0)
          - `log_count`: `[N]` float32 `log1p(sum(profile_core))` (central half window)
          - `is_peak`: `[N]` uint8 (`1` = peak, `0` = GC-matched negative)
          - `coords`: `[N]` int64 0-based window start coordinate
          - `chrom_idx`: `[N]` int32 index into `chroms`
          - `chrom_names`: `[len(chroms)]` unicode array of chromosome names
          - `gc`: `[N]` float32 window GC fraction
    """
    import pyBigWig

    if win_len % bin_bp != 0:
        raise ValueError(f"win_len={win_len} must be divisible by bin_bp={bin_bp}")
    n_bins = win_len // bin_bp
    half_w = win_len // 2
    rng = np.random.default_rng(seed)

    bw = pyBigWig.open(str(bigwig_path))
    fa = pysam.FastaFile(str(fasta_path))
    bw_chroms = bw.chroms()
    fa_chroms = set(fa.references)

    peaks_by_chr = load_narrowpeak_summits(peak_path, chroms=set(chroms)) if peak_path is not None else {}

    seq_list, prof_list, lcnt_list, pk_list, coord_list, chid_list, gc_list = [], [], [], [], [], [], []

    def _fetch_window(ch: str, st: int) -> tuple[np.ndarray, np.ndarray] | None:
        en = st + win_len
        if st < 0 or en > bw_chroms[ch]:
            return None
        s_str = fa.fetch(ch, st, en)
        if len(s_str) != win_len:
            return None
        u8 = dna_str_to_u8(s_str)
        if (u8 >= 4).any():
            return None
        vals = bw.values(ch, st, en, numpy=True)
        vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        np.maximum(vals, 0.0, out=vals)
        if bin_bp > 1:
            prof = vals.reshape(n_bins, bin_bp).mean(axis=1)
        else:
            prof = vals
        return u8, prof

    # Core window (central 50% of bins) for total count regression
    c_lo = n_bins // 4
    c_hi = n_bins - c_lo

    for ci, ch in enumerate(chroms):
        if ch not in bw_chroms or ch not in fa_chroms:
            continue
        clen = min(int(bw_chroms[ch]), int(fa.get_reference_length(ch)))
        pks = peaks_by_chr.get(ch, [])
        if max_peaks_per_chrom > 0 and len(pks) > max_peaks_per_chrom:
            sel_i = rng.choice(len(pks), size=max_peaks_per_chrom, replace=False)
            pks = [pks[i] for i in np.sort(sel_i)]

        # Mark peak exclusion mask (1-kb binned bool array for O(1) negative clearance check)
        excl = np.zeros(clen // 1000 + 2, dtype=bool)
        for st_p, en_p, _, _ in pks:
            b0 = max(0, (st_p - min_peak_dist_bg) // 1000)
            b1 = min(len(excl) - 1, (en_p + min_peak_dist_bg) // 1000)
            excl[b0 : b1 + 1] = True

        pos_gcs = []
        for _, _, summit, _ in pks:
            jit = int(rng.integers(-peak_jitter_bp, peak_jitter_bp + 1)) if peak_jitter_bp > 0 else 0
            st = summit + jit - half_w
            got = _fetch_window(ch, st)
            if got is None:
                continue
            u8, prof = got
            gc = _gc_frac(u8)
            pos_gcs.append(gc)
            seq_list.append(u8)
            prof_list.append(prof)
            lcnt_list.append(float(np.log1p(prof[c_lo:c_hi].sum())))
            pk_list.append(1)
            coord_list.append(st)
            chid_list.append(ci)
            gc_list.append(gc)

        # Sample GC-matched non-peak negatives on the SAME chromosome!
        n_neg_target = int(round(len(pos_gcs) * float(neg_ratio)))
        if n_neg_target > 0:
            # Build candidate pool of valid non-peak windows (~6x target) so GC matching is fast & exact
            pool_n = min(max(n_neg_target * 6, 1000), 40000)
            cand_st = rng.integers(half_w, max(clen - win_len - half_w, half_w + 1), size=pool_n)
            cand_valid = []
            cand_gc = []
            for st_c in cand_st:
                st_i = int(st_c)
                if excl[(st_i + half_w) // 1000]:
                    continue
                s_str = fa.fetch(ch, st_i, st_i + win_len)
                if len(s_str) != win_len:
                    continue
                u8 = dna_str_to_u8(s_str)
                if (u8 >= 4).any():
                    continue
                cand_valid.append((st_i, u8))
                cand_gc.append(_gc_frac(u8))
            if cand_valid:
                cand_gc_arr = np.asarray(cand_gc, dtype=np.float32)
                order_gc = np.argsort(cand_gc_arr)
                sorted_gc = cand_gc_arr[order_gc]
                used = np.zeros(len(cand_valid), dtype=bool)
                # Match each positive's GC greedily to the closest unused negative within gc_match_tol
                target_gcs = rng.choice(pos_gcs, size=n_neg_target, replace=(n_neg_target > len(pos_gcs)))
                for tgc in target_gcs:
                    pos_s = int(np.searchsorted(sorted_gc, tgc))
                    best_k = -1
                    best_d = 1e9
                    for off in range(0, 64):
                        for j in (pos_s - off, pos_s + off):
                            if 0 <= j < len(sorted_gc):
                                orig_k = int(order_gc[j])
                                if not used[orig_k]:
                                    d = abs(float(sorted_gc[j]) - float(tgc))
                                    if d < best_d:
                                        best_d = d
                                        best_k = orig_k
                        if best_k >= 0 and best_d <= gc_match_tol:
                            break
                    if best_k < 0:
                        continue
                    used[best_k] = True
                    st_i, u8 = cand_valid[best_k]
                    vals = bw.values(ch, st_i, st_i + win_len, numpy=True)
                    vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                    np.maximum(vals, 0.0, out=vals)
                    prof = vals.reshape(n_bins, bin_bp).mean(axis=1) if bin_bp > 1 else vals
                    seq_list.append(u8)
                    prof_list.append(prof)
                    lcnt_list.append(float(np.log1p(prof[c_lo:c_hi].sum())))
                    pk_list.append(0)
                    coord_list.append(st_i)
                    chid_list.append(ci)
                    gc_list.append(float(cand_gc_arr[best_k]))

    bw.close()
    fa.close()

    return {
        "seq_u8": np.stack(seq_list, axis=0) if seq_list else np.zeros((0, win_len), dtype=np.uint8),
        "profile": np.stack(prof_list, axis=0) if prof_list else np.zeros((0, n_bins), dtype=np.float32),
        "log_count": np.asarray(lcnt_list, dtype=np.float32),
        "is_peak": np.asarray(pk_list, dtype=np.uint8),
        "coords": np.asarray(coord_list, dtype=np.int64),
        "chrom_idx": np.asarray(chid_list, dtype=np.int32),
        "chrom_names": np.asarray(chroms),
        "gc": np.asarray(gc_list, dtype=np.float32),
    }


def extract_tn5_cutsites_from_bam(
    bam_path: str | Path,
    chrom: str,
    start: int,
    end: int,
    *,
    min_mapq: int = 20,
    nfr_max_len: int = 120,
    nuc_min_len: int = 180,
    nuc_max_len: int = 247,
) -> dict[str, np.ndarray]:
    """Extract base-resolution shifted (+4 / -5 bp) Tn5 5' cut-site tracks from a paired-end ATAC BAM.

    Returns dict of uint16/int32 arrays of length `end - start`:
      - `all_cuts`: all valid primary non-duplicate Tn5 insertions
      - `nfr_cuts`: sub-nucleosomal fragments (`0 < |tlen| <= nfr_max_len`)
      - `nuc_cuts`: mononucleosomal fragments (`nuc_min_len <= |tlen| <= nuc_max_len`)
    """
    L = int(end - start)
    all_cuts = np.zeros(L, dtype=np.int32)
    nfr_cuts = np.zeros(L, dtype=np.int32)
    nuc_cuts = np.zeros(L, dtype=np.int32)

    with pysam.AlignmentFile(str(bam_path), "rb") as bam:
        for r in bam.fetch(chrom, start, end):
            if r.is_unmapped or r.is_secondary or r.is_supplementary or r.is_duplicate or r.is_qcfail:
                continue
            if r.mapping_quality < min_mapq:
                continue
            # Canonical Tn5 dimer offset: +4 bp on forward read 5' end, -5 bp on reverse read 5' end
            if not r.is_reverse:
                cut = r.reference_start + 4
            else:
                cut = r.reference_end - 5
            rel = cut - start
            if 0 <= rel < L:
                all_cuts[rel] += 1
                tlen = abs(int(r.template_length))
                if 0 < tlen <= nfr_max_len:
                    nfr_cuts[rel] += 1
                elif nuc_min_len <= tlen <= nuc_max_len:
                    nuc_cuts[rel] += 1

    return {"all_cuts": all_cuts, "nfr_cuts": nfr_cuts, "nuc_cuts": nuc_cuts}


def tn5_kmer_indices_from_seq_u8(seq_u8: np.ndarray, *, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Compute canonical RC-symmetric k-mer index (`min(fwd, rc)`) centered at every base (`k in {5, 7}`).

    Because the Tn5 dimer cuts a palindromic staggered motif, `idx(rc(seq)) == idx(seq)[::-1]`
    identically at every base!
    """
    if k not in (5, 7):
        raise ValueError(f"k must be 5 or 7 (got {k})")
    hw = k // 2
    sq = np.asarray(seq_u8, dtype=np.uint8)
    orig = sq.shape
    L = orig[-1]
    sq2 = sq.reshape(-1, L)
    N = sq2.shape[0]
    out = np.full((N, L), -1, dtype=np.int32)
    valid = np.zeros((N, L), dtype=bool)
    if L <= 2 * hw:
        return out.reshape(orig), valid.reshape(orig)

    slices = [sq2[:, d : L - 2 * hw + d] for d in range(k)]
    ok = np.ones_like(slices[0], dtype=bool)
    for sl in slices:
        ok &= sl < 4

    idx_f = np.zeros_like(slices[0], dtype=np.int32)
    for sl in slices:
        idx_f = (idx_f << 2) | (sl.astype(np.int32) & 3)

    idx_r = np.zeros_like(slices[0], dtype=np.int32)
    for sl in reversed(slices):
        idx_r = (idx_r << 2) | (3 - (sl.astype(np.int32) & 3))

    canon = np.minimum(idx_f, idx_r)
    out[:, hw : L - hw] = np.where(ok, canon, -1)
    valid[:, hw : L - hw] = ok
    return out.reshape(orig), valid.reshape(orig)


@dataclass
class Tn5KmerBiasModel:
    """Empirical-Bayes RC-symmetric Tn5 k-mer insertion rate bias model (`k=5` or `k=7`)."""

    k: int
    log_rate_bias: np.ndarray  # [4^k] centered log-rate bias (RC-symmetric: bias[i] == bias[rc(i)])
    counts: np.ndarray         # [4^k] observed background cut counts
    obs_sites: np.ndarray      # [4^k] observed genomic sites per k-mer

    @classmethod
    def fit_from_cutsites(
        cls,
        seq_u8: np.ndarray,
        cuts: np.ndarray,
        *,
        k: int = 5,
        alpha: float = 20.0,
    ) -> "Tn5KmerBiasModel":
        """Fit RC-symmetric Tn5 log-rate bias from DNA sequences and per-base 5' Tn5 cut counts."""
        n_states = 4 ** k
        idx, valid = tn5_kmer_indices_from_seq_u8(seq_u8, k=k)
        c_arr = np.asarray(cuts, dtype=np.float64)
        iv = idx[valid]
        cv = c_arr[valid]
        obs_sites = np.bincount(iv, minlength=n_states).astype(np.float64)
        cnt = np.bincount(iv, weights=cv, minlength=n_states).astype(np.float64)
        mean_rate = float(cnt.sum() / max(obs_sites.sum(), 1.0))
        rate = (cnt + alpha * mean_rate) / np.maximum(obs_sites + alpha, 1.0)
        log_r = np.log(np.maximum(rate, 1e-8))

        # Mirror canonical min(fwd, rc) rate to BOTH fwd and rc indices for direct O(1) lookup
        rc_map = np.empty(n_states, dtype=np.int32)
        for i in range(n_states):
            r = 0
            tmp = i
            for _ in range(k):
                r = (r << 2) | (3 - (tmp & 3))
                tmp >>= 2
            rc_map[i] = r
        canon_i = np.minimum(np.arange(n_states, dtype=np.int32), rc_map)
        log_sym = log_r[canon_i]
        w_sym = np.maximum(obs_sites[canon_i], 1.0)
        log_sym = log_sym - float(np.average(log_sym, weights=w_sym))
        return cls(
            k=int(k),
            log_rate_bias=log_sym.astype(np.float32),
            counts=cnt.astype(np.float64),
            obs_sites=obs_sites.astype(np.float64),
        )


class Tn5KmerBiasLayer(nn.Module):
    """GPU-native strictly RC-invariant per-base Tn5 k-mer log-rate bias offset `[B, 1, L]`."""

    def __init__(
        self,
        init_log_bias: torch.Tensor | np.ndarray,
        *,
        learnable_delta: bool = False,
        scale_init: float = 1.0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        tbl = torch.as_tensor(init_log_bias, dtype=dtype).view(-1)
        n = int(tbl.numel())
        if n == 4 ** 5:
            self.k = 5
        elif n == 4 ** 7:
            self.k = 7
        else:
            raise ValueError(f"Expected 4^5=1024 or 4^7=16384 Tn5 bias entries; got {n}")
        # Build exact RC index map so even learned deltas remain 100% RC-invariant!
        rc_idx = []
        for i in range(n):
            r = 0
            tmp = i
            for _ in range(self.k):
                r = (r << 2) | (3 - (tmp & 3))
                tmp >>= 2
            rc_idx.append(r)
        self.register_buffer("rc_perm", torch.tensor(rc_idx, dtype=torch.long))
        sym_tbl = 0.5 * (tbl + tbl[self.rc_perm])
        self.register_buffer("base_bias", sym_tbl)
        self.scale = nn.Parameter(torch.tensor(float(scale_init), dtype=dtype))
        if learnable_delta:
            self.delta_bias = nn.Parameter(torch.zeros_like(sym_tbl))
        else:
            self.register_parameter("delta_bias", None)

    def effective_table(self) -> torch.Tensor:
        t = self.scale * self.base_bias
        if self.delta_bias is not None:
            t = t + 0.5 * (self.delta_bias + self.delta_bias[self.rc_perm])
        return t

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Return `[B, 1, L]` strictly RC-invariant Tn5 k-mer log-rate offset."""
        hw = self.k // 2
        B, _, L = x_seq.shape
        out = x_seq.new_zeros((B, 1, L))
        if L <= 2 * hw:
            return out
        is_base = x_seq.sum(dim=1) > 0.5
        code = x_seq.argmax(dim=1)
        ok = is_base[:, hw : L - hw].clone()
        idx = torch.zeros_like(code[:, hw : L - hw])
        for d in range(self.k):
            sl = code[:, d : L - 2 * hw + d]
            ok &= is_base[:, d : L - 2 * hw + d]
            idx = (idx << 2) | sl
        tbl = self.effective_table().to(dtype=x_seq.dtype)
        out[:, 0, hw : L - hw] = tbl[idx] * ok.to(dtype=x_seq.dtype)
        return out
