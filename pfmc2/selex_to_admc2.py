"""HT-SELEX reads -> motifscan (PWM + denoised ADM) -> 3D structure -> .admc2 (PFMC2 v0.4) helper.

Learns unbiased multinomial PWMs and adjacent-dinucleotide counts directly from HT-SELEX reads
(FASTQ/FASTA/SEQ, plain or .gz) using `jutaipal/motifscan` (`tss_motif`), denoises dinucleotides
via `admc2.py` (replacing non-significant steps with exact mononucleotide outer products), and
attaches 3D structural data via a provenance-tagged cascade:

  1. `existing`: Align & transfer Row 17, Rows 5-16, Row 24, Rows 25-27 from existing TFin3D `.pfmc2`
                 models (`catalogue_v4` / `tiered_atlas`), applying exact B-DNA shift & C2-dyad RC transforms.
  2. `rederive`: Live rederivation from Rohs lab DNAproDB (`dnaprodb.usc.edu`) + RCSB PDB mmCIF
                 via `generate_pfmc2.py`, plus measured Row 24 `StericEnvelope` and Rows 25-27
                 `GrooveOcclusion` directly from PDB heavy atoms.
  3. `af3`:      Ingest a local AlphaFold 3 protein-DNA `.cif` model (`--af3-cif <path>`),
                 computing Row 17, Row 24, and Rows 25-27 directly from AF3 coordinates with
                 `evidence_flag = 4` (predicted) and Rows 5-16 strictly `ND`.
  4. `auto`:     Try `existing` -> `rederive` -> `af3` (if `--af3-cif` supplied) -> sequence-only fallback.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PFMC2_DIR = Path(__file__).resolve().parent
if str(PFMC2_DIR) not in sys.path:
    sys.path.insert(0, str(PFMC2_DIR))

from admc2 import Admc2DinucBlock, fit_denoised_dinuc_from_counts  # noqa: E402
from dna_motif_vector import (  # noqa: E402
    BASES as DNA_BASES,
    B_RISE,
    B_TWIST,
    MASS,
    axial_to_pfm,
    base_frame,
    best_pwm_hits,
    pwm_from_pfm,
    unit,
)
from generate_pfmc2 import (  # noqa: E402
    _all_dna_strand,
    _detect_pdb_duplexes,
    _filter_bystander_modes,
    _heavy_atom_distance,
    _process_structure,
    _protein_residues,
    _write_pfmc2,
    load_coordinates,
    load_dnaprodb,
    nuc_id,
    read_cif,
    resolve_human_uniprot,
    search_human_entities,
)
from steric_envelope import (  # noqa: E402
    GrooveOcclusion,
    StericEnvelope,
    compute_groove_occlusion,
    compute_steric_envelope,
)
from steric_kernel import Pfmc2Record, parse_pfmc2_file  # noqa: E402

BASES = 'ACGT'


def prepare_sequence_file(
    path: Path,
    tmp_dir: Path,
    tag: str,
    max_reads: int | None = None,
    dedup: bool = True,
) -> Path:
    """Convert FASTQ (.fastq/.fq, plain or .gz) to one-seq-per-line `.seq` for `tss_motif`; pass FASTA/SEQ through.

    When `dedup=True` and read length `L >= 20` (20N/40N randomized SELEX libraries where true
    identical-read collisions have probability < 1e-6), exact clonal PCR duplicates are removed
    so PCR jackpots cannot hijack motif seeding.
    """
    p = Path(path)
    is_gz = p.suffix.lower() == '.gz'
    opener = (lambda f: gzip.open(f, 'rt')) if is_gz else (lambda f: open(f, 'r'))
    with opener(p) as fh:
        first = fh.readline()
        second = fh.readline()
    is_fastq = first.startswith('@')
    sample_seq = second.strip() if (is_fastq or first.startswith('>')) else first.strip()
    do_dedup = bool(dedup and len(sample_seq) >= 20)
    if not is_fastq and max_reads is None and not do_dedup:
        return p

    out_seq = tmp_dir / f'{tag}.seq'
    n_written = 0
    seen: set[str] | None = set() if do_dedup else None

    def _emit(seq: str, fout) -> bool:
        nonlocal n_written
        s = seq.strip()
        if not s:
            return False
        if seen is not None:
            if s in seen:
                return False
            seen.add(s)
        fout.write(s + '\n')
        n_written += 1
        return (max_reads is not None and n_written >= max_reads)

    with opener(p) as fin, open(out_seq, 'w') as fout:
        if is_fastq:
            for i, line in enumerate(fin):
                if i % 4 == 1:
                    if _emit(line, fout):
                        break
        elif first.startswith('>'):
            cur = []
            for line in fin:
                if line.startswith('>'):
                    if cur:
                        if _emit(''.join(cur), fout):
                            cur = []
                            break
                        cur = []
                else:
                    cur.append(line.strip())
            if cur and (max_reads is None or n_written < max_reads):
                _emit(''.join(cur), fout)
        else:
            for line in fin:
                if _emit(line, fout):
                    break
    return out_seq


def _pad_or_trim_dinuc_to_pwm(
    mono_counts: np.ndarray,
    seed: str,
    sig_seq: Path,
    bg_seq: Path | None,
    fdr_alpha: float = 1e-3,
    min_mi_bits: float = 0.04,
    prior_alpha: float = 15.0,
) -> tuple[Admc2DinucBlock, dict]:
    """Compute unbiased multinomial-2 adjacent dinucleotide counts via `tss_motif.MotifSource.adm_counts` and denoise."""
    import tss_motif as tm

    W = mono_counts.shape[1]
    cons = ''.join(BASES[i] for i in np.argmax(mono_counts, axis=0))
    # Align `seed` (or consensus if seed is shorter/different) into the reported PWM frame
    src = tm.MotifSource(str(sig_seq), str(bg_seq) if bg_seq is not None else None)
    # Count dinucleotides on the exact PWM consensus window so every step 0..W-2 is directly aligned to mono_counts!
    # Also compute using refined_seed if same length; using consensus ensures exact column 1..W correspondence.
    query_seed = seed if (seed and len(seed) == W and all(c in 'ACGTN' for c in seed.upper())) else cons
    adm_res = src.adm_counts([query_seed])
    entry = adm_res[0] if isinstance(adm_res, (list, tuple)) else adm_res
    if isinstance(entry, dict):
        sig_d = np.asarray(entry['signal'], dtype=np.float64)
        bg_d = entry.get('background')
        lam = float(entry.get('lambda') or 0.0)
        sf = float(entry.get('sizefactor') or 1.0)
        if bg_d is not None and lam > 0.0 and sf > 0.0:
            raw_step_x_16 = np.maximum(0.0, sig_d - (lam / sf) * np.asarray(bg_d, dtype=np.float64))
        else:
            raw_step_x_16 = sig_d
    else:
        raw_step_x_16 = np.asarray(entry, dtype=np.float64)
    if raw_step_x_16.ndim == 3:
        raw_step_x_16 = raw_step_x_16[0]
    if raw_step_x_16.shape == (W - 1, 16):
        raw_16_x_step = raw_step_x_16.T
    elif raw_step_x_16.shape == (16, W - 1):
        raw_16_x_step = raw_step_x_16
    else:
        raise ValueError(f'Unexpected adm_counts shape {raw_step_x_16.shape} for W={W}')

    block, diag = fit_denoised_dinuc_from_counts(
        mono_counts,
        raw_16_x_step,
        fdr_alpha=fdr_alpha,
        min_mi_bits=min_mi_bits,
        prior_alpha=prior_alpha,
    )
    diag['adm_query_seed'] = query_seed
    diag['adm_step_totals'] = [int(round(float(x))) for x in raw_16_x_step.sum(axis=0)]
    if isinstance(entry, dict):
        diag['adm_matched_signal'] = int(entry.get('matched_signal') or 0)
        diag['adm_matched_background'] = int(entry.get('matched_background') or 0)
    return block, diag


def select_canonical_selex_motif(
    motifs: list[dict],
    motif_index: int = 0,
    max_canonical_width: int = 16,
    homopolymer_frac: float = 0.72,
) -> dict:
    """Select a clean, non-homopolymer canonical SELEX motif purely from in vitro autoseed output.

    Guards against two real-world HT-SELEX failure modes identified on ENA PRJEB3289:
      1. Poly-G / homopolymer artifacts (e.g. failed libraries with `GGGGGGGGGG`).
      2. Full-read-length (`W >= 19` on 20N oligos) tandem-dimer or adapter-flank seeds with
         `fold = inf` (zero background counts) when a strongly enriched canonical core motif
         (`8 <= W <= max_canonical_width`, finite `fold >= 15`) is also present.
    """
    if not motifs:
        raise RuntimeError('motifscan autoseed found no enriched motifs')

    def _is_homopolymer(counts_arr: np.ndarray) -> bool:
        cons = ''.join(BASES[i] for i in np.argmax(counts_arr, axis=0))
        return max(cons.count(b) for b in BASES) / max(len(cons), 1) > homopolymer_frac

    clean = []
    for m in motifs:
        if (m.get('best_match') or {}).get('contamination', {}).get('warning', False):
            continue
        arr = np.asarray(m['counts'], dtype=np.float64)
        if _is_homopolymer(arr):
            continue
        clean.append(m)
    pool = clean if clean else motifs

    if motif_index > 0:
        return pool[min(motif_index, len(pool) - 1)]

    top = pool[0]
    top_w = np.asarray(top['counts'], dtype=np.float64).shape[1]
    top_fold = float(top.get('fold', 0.0) or 0.0)
    if top_w > max_canonical_width:
        cores = [
            m for m in pool
            if 8 <= np.asarray(m['counts'], dtype=np.float64).shape[1] <= max_canonical_width
            and math.isfinite(float(m.get('fold', 0.0) or 0.0))
            and float(m.get('fold', 0.0) or 0.0) >= 15.0
        ]
        if cores:
            c0_fold = float(cores[0].get('fold', 0.0) or 0.0)
            if (not math.isfinite(top_fold)) or (c0_fold >= 0.05 * top_fold):
                return cores[0]
    return top


def _markov1_drift_stats(reads: list[str]) -> tuple[dict[str, float], dict[str, float]]:
    """Estimate global 1st-order Markov mononucleotide and transition probabilities from reads."""
    mc: Counter[str] = Counter()
    dc: Counter[str] = Counter()
    for s in reads:
        mc.update(s)
        for i in range(len(s) - 1):
            dc[s[i:i + 2]] += 1
    tot_m = sum(mc[b] for b in BASES) + 4.0
    p1 = {b: (mc[b] + 1.0) / tot_m for b in BASES}
    p2: dict[str, float] = {}
    for a in BASES:
        row = sum(dc[a + b] for b in BASES) + 4.0
        for b in BASES:
            p2[a + b] = (dc[a + b] + 1.0) / row
    return p1, p2


def _seed_markov1_fold(
    seed: str,
    p1_bg: dict[str, float],
    p2_bg: dict[str, float],
    p1_sig: dict[str, float],
    p2_sig: dict[str, float],
) -> float:
    """Expected fold enrichment P_sig^(1)(seed) / P_bg^(1)(seed) purely from 1st-order Markov drift."""
    rc_map = str.maketrans('ACGTNacgtn', 'TGCANtgcan')

    def _prob(seq: str, p1: dict[str, float], p2: dict[str, float]) -> float:
        lp = 0.0
        prev: str | None = None
        for ch in seq.upper():
            if ch in BASES:
                lp += math.log(p1[ch] if prev is None else p2[prev + ch])
                prev = ch
            else:
                prev = None
        return math.exp(lp)

    s = seed.upper()
    rc = s.translate(rc_map)[::-1]
    ps = 0.5 * (_prob(s, p1_sig, p2_sig) + _prob(rc, p1_sig, p2_sig))
    pb = 0.5 * (_prob(s, p1_bg, p2_bg) + _prob(rc, p1_bg, p2_bg))
    return ps / max(pb, 1e-30)


def _multinomial1_pwm_from_seed(reads: list[str], seed: str, pad: int = 1) -> np.ndarray:
    """Build an unbiased multinomial-1 PWM (4, len(seed)+2*pad) around an ungapped k-mer seed."""
    rc_map = str.maketrans('ACGT', 'TGCA')
    b2i = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    s = seed.upper()
    K = len(s)
    W = K + 2 * pad
    counts = np.zeros((4, W), dtype=np.float64)
    if not reads:
        return counts
    L = len(reads[0])
    clean_reads = [r for r in reads if len(r) == L and all(c in BASES for c in r)]
    if not clean_reads or L < W:
        return counts
    s_arr = np.array([b2i[c] for c in s], dtype=np.int8)
    rc_s = s.translate(rc_map)[::-1]
    rc_arr = np.array([b2i[c] for c in rc_s], dtype=np.int8)
    is_pal = (s == rc_s)
    lut = np.full(256, -1, dtype=np.int8)
    for c, idx in b2i.items():
        lut[ord(c)] = idx
    enc = lut[np.frombuffer(''.join(clean_reads).encode('ascii'), dtype=np.uint8).reshape(len(clean_reads), L)]
    for st in range(pad, L - pad - K + 1):
        sub = enc[:, st:st + K]
        for pat, rev in ((s_arr, False),) + (() if is_pal else ((rc_arr, True),)):
            mm = (sub != pat[None, :])
            n_mm = mm.sum(axis=1)
            ex = np.where(n_mm == 0)[0]
            if ex.size:
                win = enc[ex, st - pad:st + K + pad]
                if rev:
                    win = 3 - win[:, ::-1]
                for p in range(W):
                    for b in range(4):
                        counts[b, p] += float(np.sum(win[:, p] == b))
            m1 = np.where(n_mm == 1)[0]
            if m1.size:
                pos_mm = np.argmax(mm[m1], axis=1)
                bases = sub[m1, pos_mm]
                if rev:
                    pos_mm = (K - 1) - pos_mm
                    bases = 3 - bases
                for p, b in zip(pos_mm + pad, bases):
                    counts[int(b), int(p)] += 1.0
    return counts


def _markov1_kmer_fallback(
    sig_reads: list[str],
    bg_reads: list[str],
    p1_bg: dict[str, float],
    p2_bg: dict[str, float],
    p1_sig: dict[str, float],
    p2_sig: dict[str, float],
    k: int = 8,
    min_sig_count: int = 35,
    min_adj_fold: float = 1.35,
) -> tuple[str, float, float, float] | None:
    """Return top ungapped canonical k-mer (kmer, g_adj, adj_fold, raw_fold) beating 1st-order Markov drift."""
    rc_map = str.maketrans('ACGT', 'TGCA')

    def _canon(s: str) -> str:
        rc = s.translate(rc_map)[::-1]
        return s if s <= rc else rc

    k_sig: Counter[str] = Counter()
    k_bg: Counter[str] = Counter()
    for s in sig_reads:
        for i in range(len(s) - k + 1):
            sub = s[i:i + k]
            if 'N' not in sub:
                k_sig[_canon(sub)] += 1
    for s in bg_reads:
        for i in range(len(s) - k + 1):
            sub = s[i:i + k]
            if 'N' not in sub:
                k_bg[_canon(sub)] += 1

    scale = max(len(bg_reads), 1) / max(len(sig_reads), 1)
    best: tuple[float, float, float, str] | None = None
    for km, c_s in k_sig.items():
        if c_s < min_sig_count:
            continue
        # Reject single-base runs (>= 5/8) and low-complexity 2-base purine/pyrimidine tracts (>= 7/8)
        if max(km.count(b) for b in BASES) >= k - 3:
            continue
        if (km.count('A') + km.count('G') >= k - 1) or (km.count('C') + km.count('T') >= k - 1):
            continue
        c_b = k_bg.get(km, 0)
        raw_fold = ((c_s + 5.0) * scale) / (c_b + 5.0)
        mkv = _seed_markov1_fold(km, p1_bg, p2_bg, p1_sig, p2_sig)
        adj = raw_fold / mkv
        if adj < min_adj_fold:
            continue
        g_adj = float(c_s) * math.log(adj)
        if best is None or g_adj > best[0]:
            best = (g_adj, adj, raw_fold, km)
    if best is None:
        return None
    return (best[3], best[0], best[1], best[2])


def learn_motif_with_motifscan(
    signal_path: Path,
    background_path: Path | None = None,
    motif_index: int = 0,
    max_reads: int | None = None,
    fdr_alpha: float = 1e-3,
    min_mi_bits: float = 0.04,
    prior_alpha: float = 15.0,
    fast: bool = False,
    max_canonical_width: int = 16,
    dedup: bool = True,
    markov1_fallback: bool = True,
    trim_low_ic_flanks: bool = False,
) -> dict:
    """Run `tss_motif.autoseed` on HT-SELEX reads and produce unbiased PWM + denoised ADMC2 dinucleotides.

    Runs `autoseed(..., adm=False)` to avoid repeating motifscan's separate ADM bootstrap loop
    (~2.2x faster), deduplicates clonal PCR copies on L >= 20 libraries, applies a pure in vitro
    1st-order Markov dinucleotide matched-null fallback if `autoseed` latches onto bulk CG-drift
    noise (e.g. weak unmethylated libraries with global C1->C4 CpG drift), then computes exact
    background-corrected multinomial-2 dinucleotide counts via `MotifSource.adm_counts` and denoises.
    """
    import tss_motif as tm

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        sig_seq = prepare_sequence_file(signal_path, tmp, 'signal', max_reads=max_reads, dedup=dedup)
        bg_seq = (
            prepare_sequence_file(background_path, tmp, 'background', max_reads=max_reads, dedup=dedup)
            if background_path
            else None
        )

        res = tm.autoseed(
            str(sig_seq),
            str(bg_seq) if bg_seq is not None else None,
            adm=False,
            fast=fast,
            svg=False,
            orient=True,
        )
        motifs = res.get('motifs', [])
        if not motifs:
            raise RuntimeError(f'motifscan autoseed found no enriched motifs in {signal_path}')

        chosen = select_canonical_selex_motif(
            motifs,
            motif_index=motif_index,
            max_canonical_width=max_canonical_width,
        )

        counts = np.asarray(chosen['counts'], dtype=np.float64)  # (4, W)
        W = counts.shape[1]
        cons = ''.join(BASES[i] for i in np.argmax(counts, axis=0))
        seed = chosen.get('refined_seed') or chosen.get('original_seed') or ''
        fold = float(chosen.get('fold', 0.0) or 0.0)
        seed_source = 'motifscan_autoseed'
        markov1_adj_fold: float | None = None

        # Pure in vitro 1st-order Markov dinucleotide matched-null guard:
        # When bulk C1->C4 dinucleotide (e.g. CG) drift makes gapped CpG noise seeds beat a weaker
        # true ungapped TF motif under uniform 0-order fold, detect adj_fold < 1.35 and fall back
        # to the top Markov-adjusted ungapped 8-mer multinomial-1 PWM (zero external priors).
        if markov1_fallback and bg_seq is not None and motif_index == 0:
            sig_reads = [l.strip().upper() for l in open(sig_seq) if l.strip()]
            bg_reads = [l.strip().upper() for l in open(bg_seq) if l.strip()]
            if sig_reads and bg_reads and len(sig_reads[0]) >= 20 and len(sig_reads) >= 500:
                p1_bg, p2_bg = _markov1_drift_stats(bg_reads)
                p1_sig, p2_sig = _markov1_drift_stats(sig_reads)
                mkv_fold = _seed_markov1_fold(seed or cons, p1_bg, p2_bg, p1_sig, p2_sig)
                if math.isfinite(fold):
                    markov1_adj_fold = fold / mkv_fold
                    if markov1_adj_fold < 1.35:
                        col_sum = float(counts.sum(axis=0).mean())
                        chosen_g = col_sum * max(0.0, math.log(max(markov1_adj_fold, 1e-6)))
                        fb = _markov1_kmer_fallback(
                            sig_reads, bg_reads, p1_bg, p2_bg, p1_sig, p2_sig,
                            k=8, min_sig_count=max(30, int(0.0012 * len(sig_reads))), min_adj_fold=1.35,
                        )
                        if fb is not None:
                            fb_kmer, fb_g, fb_adj, fb_raw = fb
                            if fb_g >= max(30.0, 2.0 * chosen_g):
                                fb_counts = _multinomial1_pwm_from_seed(sig_reads, fb_kmer, pad=1)
                                fb_cons = ''.join(BASES[i] for i in np.argmax(fb_counts, axis=0))
                                if fb_counts.sum() > 0 and max(fb_cons.count(b) for b in BASES) / max(len(fb_cons), 1) <= 0.72:
                                    counts = fb_counts
                                    W = counts.shape[1]
                                    cons = fb_cons
                                    seed = cons
                                    fold = float(fb_raw)
                                    markov1_adj_fold = float(fb_adj)
                                    seed_source = 'markov1_kmer_fallback'

        if trim_low_ic_flanks and W > 14:
            p_tmp = (counts + 0.5) / (counts.sum(axis=0, keepdims=True) + 2.0)
            ic = np.sum(p_tmp * np.log2(p_tmp / 0.25), axis=0)
            lo, hi = 0, W
            while hi - lo > 12 and ic[lo] < 0.25:
                lo += 1
            while hi - lo > 12 and ic[hi - 1] < 0.25:
                hi -= 1
            if lo > 0 or hi < W:
                counts = counts[:, lo:hi]
                W = counts.shape[1]
                cons = ''.join(BASES[i] for i in np.argmax(counts, axis=0))
                seed = cons

        bm = chosen.get('best_match') or {}
        bm_name = bm.get('best') or ''
        guessed_tf = bm_name.split('_')[0] if bm_name and not bm_name.startswith('MA') else (chosen.get('tf') or '')

        dinuc_block, dinuc_diag = _pad_or_trim_dinuc_to_pwm(
            counts, seed, sig_seq, bg_seq,
            fdr_alpha=fdr_alpha, min_mi_bits=min_mi_bits, prior_alpha=prior_alpha,
        )

        return dict(
            counts=counts,
            width=W,
            consensus=cons,
            refined_seed=seed,
            fold=fold,
            seed_source=seed_source,
            markov1_adj_fold=(round(float(markov1_adj_fold), 3) if markov1_adj_fold is not None else None),
            guessed_tf=guessed_tf,
            best_match=dict(
                best=bm_name,
                score=float(bm.get('score', 0.0) or 0.0),
                top=[(x[0], round(float(x[1]), 4)) for x in (bm.get('top') or [])[:3]],
            ),
            motifscan_adm_better=None,
            dinuc_block=dinuc_block,
            dinuc_diag=dinuc_diag,
            n_motifs_found=len(motifs),
        )


def _encode_seq_file(path: Path, max_reads: int = 8000) -> np.ndarray:
    """Fast ASCII-LUT encoding of equal-length ACGT reads from FASTQ/FASTA/SEQ (.gz or plain)."""
    lut = np.full(256, -1, dtype=np.int8)
    for i, ch in enumerate(BASES):
        lut[ord(ch)] = i
        lut[ord(ch.lower())] = i
    opener = (lambda f: gzip.open(f, 'rt')) if path.suffix.lower() == '.gz' else (lambda f: open(f, 'r'))
    seqs: list[str] = []
    with opener(path) as fh:
        first = fh.readline()
        is_fq = first.startswith('@')
        is_fa = first.startswith('>')
        fh.seek(0)
        if is_fq:
            for i, line in enumerate(fh):
                if i % 4 == 1:
                    seqs.append(line.strip())
                    if len(seqs) >= max_reads:
                        break
        elif is_fa:
            cur = []
            for line in fh:
                if line.startswith('>'):
                    if cur:
                        seqs.append(''.join(cur))
                        cur = []
                        if len(seqs) >= max_reads:
                            break
                else:
                    cur.append(line.strip())
            if cur and len(seqs) < max_reads:
                seqs.append(''.join(cur))
        else:
            for line in fh:
                s = line.strip()
                if s:
                    seqs.append(s)
                    if len(seqs) >= max_reads:
                        break
    if not seqs:
        return np.zeros((0, 0), dtype=np.uint8)
    L = len(seqs[0])
    good = [s for s in seqs if len(s) == L]
    buf = np.frombuffer(''.join(good).encode('ascii', errors='replace'), dtype=np.uint8).reshape(len(good), L)
    arr = lut[buf]
    return arr[np.all(arr >= 0, axis=1)].astype(np.uint8)


def refine_selex_energy_suffstat(
    counts_by_round: list[tuple[int, np.ndarray]],
    bg_probs: np.ndarray | None = None,
    n_iters: int = 120,
) -> dict:
    """Opt-in ProBound-inspired multi-round sufficient-statistics energy calibration (~10 ms pure NumPy).

    Follows ProBound's multi-round biophysical enrichment equation with explicit non-specific binding
    floor `alpha_NS` and free per-round effective selection exponents `rho_r` (capturing late-round
    saturation; Rube et al., Nature Biotechnology 2022, DOI 10.1038/s41587-022-01307-0):
        q^{(r)}_{b,j} = softmax_b( log(P0_{b,j}) + rho_r * log(alpha_NS + exp(eps_{b,j})) )
    Anchors `rho[0] = 1.0` so `eps_{b,j} = -DeltaDeltaG_{b,j} / RT` is in earliest-round energy units.
    """
    C_list = [np.asarray(c, dtype=np.float64) for _, c in counts_by_round]
    W = C_list[0].shape[1]
    R = len(C_list)
    if bg_probs is None:
        log_p0 = np.full((4, W), math.log(0.25), dtype=np.float64)
    else:
        bp = np.maximum(np.asarray(bg_probs, dtype=np.float64), 1e-6)
        bp /= bp.sum(axis=0, keepdims=True)
        log_p0 = np.log(bp)

    p_hi = (C_list[-1] + 0.5) / (C_list[-1].sum(axis=0, keepdims=True) + 2.0)
    eps = (np.log(p_hi) - log_p0) / 2.0
    eps -= eps.max(axis=0, keepdims=True)
    log_ns = math.log(1e-3)
    rho = np.array([1.0 + 0.5 * i for i in range(R)], dtype=np.float64)

    m_e, v_e = np.zeros_like(eps), np.zeros_like(eps)
    m_ns, v_ns = 0.0, 0.0
    m_r, v_r = np.zeros_like(rho), np.zeros_like(rho)
    inv_N = 1.0 / max(sum(float(c.sum()) for c in C_list), 1.0)

    for it in range(1, n_iters + 1):
        ns = math.exp(max(-16.0, min(-0.5, log_ns)))
        ee = np.exp(np.clip(eps, -20.0, 5.0))
        z = ns + ee
        lz = np.log(z)
        g_e = np.zeros_like(eps)
        g_ns = 0.0
        g_r = np.zeros_like(rho)
        for idx in range(R):
            C = C_list[idx]
            Nc = C.sum(axis=0, keepdims=True)
            lg = log_p0 + rho[idx] * lz
            lg -= lg.max(axis=0, keepdims=True)
            q = np.exp(lg)
            q /= q.sum(axis=0, keepdims=True)
            diff = (C - Nc * q) * inv_N
            g_e += diff * (rho[idx] * (ee / z))
            g_ns += float(np.sum(diff * (rho[idx] * (ns / z))))
            g_r[idx] = float(np.sum(diff * lz))
        g_e -= 2e-5 * (eps - eps.mean(axis=0, keepdims=True))

        lr = 0.14
        b1, b2, ae = 0.9, 0.999, 1e-8
        m_e = b1 * m_e + (1.0 - b1) * g_e
        v_e = b2 * v_e + (1.0 - b2) * (g_e ** 2)
        eps += lr * (m_e / (1.0 - b1 ** it)) / (np.sqrt(v_e / (1.0 - b2 ** it)) + ae)
        eps -= eps.max(axis=0, keepdims=True)

        m_ns = b1 * m_ns + (1.0 - b1) * g_ns
        v_ns = b2 * v_ns + (1.0 - b2) * (g_ns ** 2)
        log_ns += (0.8 * lr) * (m_ns / (1.0 - b1 ** it)) / (math.sqrt(v_ns / (1.0 - b2 ** it)) + ae)
        log_ns = max(-16.0, min(-0.5, log_ns))

        if R >= 2 and it > 5:
            m_r = b1 * m_r + (1.0 - b1) * g_r
            v_r = b2 * v_r + (1.0 - b2) * (g_r ** 2)
            step_r = (0.5 * lr) * (m_r / (1.0 - b1 ** it)) / (np.sqrt(v_r / (1.0 - b2 ** it)) + ae)
            for idx in range(1, R):
                rho[idx] = max(0.2, rho[idx] + step_r[idx])

    p_eq = np.exp(eps)
    p_eq /= p_eq.sum(axis=0, keepdims=True)
    return dict(eps_mono=eps, pfm_probs=p_eq, alpha_ns=math.exp(log_ns), rho=[round(float(x), 3) for x in rho])


def _build_count_table(
    reads_by_round: list[tuple[int, np.ndarray]],
    max_reads_per_round: int = 10000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Build a ProBound-style deduplicated multi-round read count table (U, L) + (U, R).

    Uses 2-bit uint64 packing for reads of length L <= 32 (O(N log N) C-speed `np.unique`)
    and falls back to lexicographic row deduplication for longer reads.
    """
    rng = np.random.default_rng(seed)
    R = len(reads_by_round)
    round_vals = [r for r, _ in reads_by_round]
    L = reads_by_round[0][1].shape[1]

    chunks, r_labels = [], []
    for idx, (_, arr) in enumerate(reads_by_round):
        sub = arr[rng.choice(len(arr), size=max_reads_per_round, replace=False)] if len(arr) > max_reads_per_round else arr
        chunks.append(sub)
        r_labels.append(np.full(len(sub), idx, dtype=np.int32))
    all_reads = np.concatenate(chunks, axis=0)
    r_cat = np.concatenate(r_labels)

    if L <= 32:
        shifts = (2 * np.arange(L - 1, -1, -1, dtype=np.uint64))[None, :]
        keys = np.sum(all_reads.astype(np.uint64) << shifts, axis=1)
        uniq_keys, inv = np.unique(keys, return_inverse=True)
        U = len(uniq_keys)
        uniq_reads = np.empty((U, L), dtype=np.uint8)
        for pos in range(L):
            uniq_reads[:, pos] = ((uniq_keys >> np.uint64(2 * (L - 1 - pos))) & np.uint64(3)).astype(np.uint8)
    else:
        uniq_reads, inv = np.unique(all_reads, axis=0, return_inverse=True)
        U = len(uniq_reads)

    cnt_mat = np.bincount(inv * R + r_cat, minlength=U * R).reshape(U, R).astype(np.float64)
    return uniq_reads, cnt_mat, round_vals


def _lbfgs_minimize_np(fun_and_grad, x0: np.ndarray, max_iter: int = 20, m: int = 7, gtol: float = 1e-5):
    """Pure-NumPy two-loop L-BFGS with Armijo backtracking (zero SciPy/PyTorch dependency)."""
    x = x0.copy().astype(np.float64)
    f, g = fun_and_grad(x)
    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    rho_hist: list[float] = []

    for _ in range(max_iter):
        gnorm = float(np.linalg.norm(g))
        if gnorm < gtol:
            break
        q = g.copy()
        alphas = []
        for s, y, rho in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a = rho * float(np.dot(s, q))
            alphas.append(a)
            q -= a * y
        if y_hist:
            gamma = float(np.dot(s_hist[-1], y_hist[-1])) / max(float(np.dot(y_hist[-1], y_hist[-1])), 1e-12)
        else:
            gamma = min(1.0, 1.0 / max(gnorm, 1.0))
        r = gamma * q
        for s, y, rho, a in zip(s_hist, y_hist, rho_hist, reversed(alphas)):
            r += s * (a - rho * float(np.dot(y, r)))
        d = -r
        dg = float(np.dot(d, g))
        if dg >= 0.0:
            d = -g
            dg = -float(np.dot(g, g))

        step = 1.0
        accepted = False
        for _ls in range(10):
            x_new = x + step * d
            f_new, g_new = fun_and_grad(x_new)
            if np.isfinite(f_new) and f_new <= f + 1e-4 * step * dg:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

        s = x_new - x
        y = g_new - g
        sy = float(np.dot(s, y))
        x, f, g = x_new, f_new, g_new
        if sy > 1e-12:
            if len(s_hist) >= m:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)
            s_hist.append(s)
            y_hist.append(y)
            rho_hist.append(1.0 / sy)
    return x, f


def refine_selex_energy_fastread(
    reads_by_round: list[tuple[int, np.ndarray]],
    init_counts: np.ndarray,
    active_dinuc_steps: list[int] | None = None,
    l2_mono: float = 1e-3,
    l2_dinuc: float = 2e-3,
    n_iters: int = 20,
    max_reads_per_round: int = 10000,
    seed: int = 42,
    flank_pad: int | None = None,
    filter_homopolymer_reads: bool = True,
    l2_anchor: float = 0.0,
) -> dict:
    """Opt-in warm-started pure-NumPy ProBound count-table L-BFGS MLE (~1.1-3.5s).

    Adapts the core biophysical likelihood and optimization structure of ProBound
    (Rube et al., Nature Biotechnology 40, 1520-1527, 2022, DOI 10.1038/s41587-022-01307-0;
    PyProBound: Li, Melo & Bussemaker, Genome Biology 25, 284, 2024, DOI 10.1186/s13059-024-03424-2):
      - Deduplicated multi-round read count table `(U, L)` + `(U, R)`, with pure in vitro filtering
        of extreme single-base homopolymer sequencing/PCR artifacts (`>55%` single base on `L >= 20`).
      - 5'/3' neutral overhang padding (`flank_pad`, default `min(4, W // 2)` on `L >= 20`) so TF
        binding sites spanning the variable/constant adapter junction score in-register instead of
        forcing L-BFGS to shift the core to the window edge.
      - Overflow-free shifted log-sum-exp sliding-window partition sum
        `log Z(s) = log(alpha_NS + sum_{x,strand} exp(E(s_{x:x+W})))` with optional sparse
        adjacent-dinucleotide couplings ONLY on ADMC2-gated `active_dinuc_steps`.
      - Conditional multi-round multinomial likelihood `P(r | s) = softmax_r(eta_r + rho_r * log Z(s))`
        with last-round-anchored saturation gauge (`rho_0 = 0`, `rho_last = 1.0`, intermediate
        `rho_r in (0, 1)`), mean-centered initial `eta_r`, unclipped zero-mean `log_ns`, and
        pure-in-vitro homopolymer-collapse anchor guard.
    """
    from admc2 import DINUC_RC_PERM

    c_init = np.asarray(init_counts, dtype=np.float64)
    W = c_init.shape[1]

    # Pure in vitro quality filter: drop extreme single-base homopolymer artifact reads
    # (>55% of one base across L >= 20, e.g. poly-C enrichment artifacts) unless >50% would be dropped.
    cleaned_rounds: list[tuple[int, np.ndarray]] = []
    for r_idx, arr in reads_by_round:
        if filter_homopolymer_reads and arr.ndim == 2 and arr.shape[1] >= 20 and len(arr) >= 200:
            max_bf = np.max([(arr == b).mean(axis=1) for b in range(4)], axis=0)
            keep = max_bf <= 0.55
            if keep.mean() >= 0.50:
                arr = arr[keep]
        cleaned_rounds.append((r_idx, arr))

    uniq_reads, cnt_mat, round_vals = _build_count_table(
        cleaned_rounds, max_reads_per_round=max_reads_per_round, seed=seed
    )
    U, L = uniq_reads.shape
    R = len(round_vals)
    if L < W:
        raise ValueError(f'Read length {L} is shorter than motif width {W}')

    pad = min(4, W // 2) if (flank_pad is None and L >= 20) else int(flank_pad or 0)
    if pad > 0:
        padded = np.full((U, L + 2 * pad), 4, dtype=np.uint8)
        padded[:, pad:pad + L] = uniq_reads
    else:
        padded = uniq_reads
    Lp = padded.shape[1]
    P = Lp - W + 1
    N_tot = float(cnt_mat.sum())
    inv_N = 1.0 / max(N_tot, 1.0)
    u_tot = cnt_mat.sum(axis=1)

    steps = list(active_dinuc_steps) if active_dinuc_steps else []
    n_act = len(steps)

    rc_base_lut = np.array([3, 2, 1, 0, 4], dtype=np.int32)
    dinuc_rc_17 = np.array(list(DINUC_RC_PERM) + [16], dtype=np.int32)

    s0, s1 = padded.strides
    win = np.lib.stride_tricks.as_strided(padded, shape=(U, P, W), strides=(s0, s1, s1))
    wf_idx = [win[:, :, j].ravel().astype(np.int32) for j in range(W)]
    wr_idx = [rc_base_lut[win[:, :, W - 1 - j].ravel()] for j in range(W)]
    df_idx, dr_idx = [], []
    for j in steps:
        b1f = win[:, :, j].astype(np.int32)
        b2f = win[:, :, j + 1].astype(np.int32)
        df = np.where((b1f < 4) & (b2f < 4), b1f * 4 + b2f, 16)
        df_idx.append(df.ravel())
        j_rc = (W - 2) - j
        b1r = win[:, :, j_rc].astype(np.int32)
        b2r = win[:, :, j_rc + 1].astype(np.int32)
        dr = np.where((b1r < 4) & (b2r < 4), b1r * 4 + b2r, 16)
        dr_idx.append(dinuc_rc_17[dr.ravel()])

    def _score_logz(arr_p: np.ndarray, e_mat: np.ndarray, lns_val: float | None, e_din: np.ndarray | None = None):
        nr, lr_ = arr_p.shape
        pr = lr_ - W + 1
        st0, st1 = arr_p.strides
        w_view = np.lib.stride_tricks.as_strided(arr_p, shape=(nr, pr, W), strides=(st0, st1, st1))
        e5 = np.vstack([e_mat, np.zeros((1, W), dtype=np.float64)])
        erc5 = np.vstack([e_mat[::-1, ::-1], np.zeros((1, W), dtype=np.float64)])
        ef = np.zeros((nr, pr), dtype=np.float64)
        er = np.zeros((nr, pr), dtype=np.float64)
        for j in range(W):
            ef += e5[w_view[:, :, j], j]
            er += erc5[w_view[:, :, j], j]
        if e_din is not None and steps:
            ed17 = np.vstack([e_din, np.zeros((1, W - 1), dtype=np.float64)])
            ed_rc17 = np.vstack([e_din[DINUC_RC_PERM, ::-1], np.zeros((1, W - 1), dtype=np.float64)])
            for j in steps:
                b1f = w_view[:, :, j].astype(np.int32)
                b2f = w_view[:, :, j + 1].astype(np.int32)
                di_f = np.where((b1f < 4) & (b2f < 4), b1f * 4 + b2f, 16)
                ef += ed17[di_f, j]
                j_rc = (W - 2) - j
                b1r = w_view[:, :, j_rc].astype(np.int32)
                b2r = w_view[:, :, j_rc + 1].astype(np.int32)
                di_r = np.where((b1r < 4) & (b2r < 4), b1r * 4 + b2r, 16)
                er += ed_rc17[di_r, j_rc]
        m_u = np.maximum(ef.max(axis=1), er.max(axis=1))
        if lns_val is not None:
            m_u = np.maximum(m_u, lns_val)
        af = np.exp(ef - m_u[:, None])
        ar = np.exp(er - m_u[:, None])
        ns_s = np.exp(lns_val - m_u) if lns_val is not None else np.zeros(nr, dtype=np.float64)
        z_s = ns_s + af.sum(axis=1) + ar.sum(axis=1)
        log_z = m_u + np.log(np.maximum(z_s, 1e-300))
        inv_z = 1.0 / np.maximum(z_s, 1e-300)
        return log_z, ns_s * inv_z, af * inv_z[:, None], ar * inv_z[:, None]

    p_init = (c_init + 0.5) / (c_init.sum(axis=0, keepdims=True) + 2.0)
    eps0 = (np.log(p_init) - np.log(p_init).max(axis=0, keepdims=True)) / 2.0
    eps0 -= eps0.mean(axis=0, keepdims=True)
    init_cons = ''.join(BASES[i] for i in np.argmax(c_init, axis=0))
    init_is_homopoly = max(init_cons.count(b) for b in BASES) / max(W, 1) > 0.72

    r0_mask = cnt_mat[:, 0] > 0
    lz0_i, _, _, _ = _score_logz(padded[r0_mask][:min(2000, int(r0_mask.sum()))], eps0, None)
    log_ns0 = float(np.clip(float(np.median(lz0_i)) + math.log(2.0), -25.0, 45.0))

    n_mid = max(0, R - 2)
    mid_u0 = (
        np.array([math.log((i / (R - 1.0)) / (1.0 - i / (R - 1.0))) for i in range(1, R - 1)], dtype=np.float64)
        if n_mid > 0
        else np.zeros(0, dtype=np.float64)
    )
    rho0 = np.zeros(R, dtype=np.float64)
    rho0[-1] = 1.0
    if n_mid > 0:
        rho0[1:-1] = 1.0 / (1.0 + np.exp(-mid_u0))

    lz_all0, _, _, _ = _score_logz(padded, eps0, log_ns0)
    mean_lz0 = float(np.average(lz_all0, weights=u_tot))
    r_tot = cnt_mat.sum(axis=0)
    eta0 = np.log(np.maximum(r_tot / N_tot, 1e-6))
    eta_free0 = (eta0[1:] - eta0[0]) - rho0[1:] * mean_lz0

    x0 = np.concatenate([eps0.ravel(), [log_ns0], eta_free0, mid_u0, np.zeros(16 * n_act, dtype=np.float64)])
    idx_ns = 4 * W
    idx_eta = idx_ns + 1
    idx_rho = idx_eta + (R - 1)
    idx_din = idx_rho + n_mid

    def _unpack(x: np.ndarray):
        em = x[:idx_ns].reshape(4, W)
        em_c = em - em.mean(axis=0, keepdims=True)
        lns = float(np.clip(x[idx_ns], -30.0, 50.0))
        eta = np.zeros(R, dtype=np.float64)
        eta[1:] = x[idx_eta:idx_rho]
        rho = np.zeros(R, dtype=np.float64)
        rho[-1] = 1.0
        if n_mid > 0:
            u = np.clip(x[idx_rho:idx_din], -6.0, 6.0)
            rho[1:-1] = 1.0 / (1.0 + np.exp(-u))
        ed = None
        if n_act > 0:
            ed = np.zeros((16, W - 1), dtype=np.float64)
            rd = x[idx_din:].reshape(n_act, 4, 4)
            rd = rd - rd.mean(axis=2, keepdims=True) - rd.mean(axis=1, keepdims=True) + rd.mean(axis=(1, 2), keepdims=True)
            for ki, j in enumerate(steps):
                ed[:, j] = rd[ki].ravel()
        return em_c, lns, eta, rho, ed

    def _run_lbfgs(anchor_w: float):
        def _fg(x: np.ndarray):
            em, lns, eta, rho, ed = _unpack(x)
            log_Z, ns_frac, af_frac, ar_frac = _score_logz(padded, em, lns, ed)
            logits = eta[None, :] + log_Z[:, None] * rho[None, :]
            lmax = logits.max(axis=1, keepdims=True)
            el = np.exp(logits - lmax)
            se = el.sum(axis=1, keepdims=True)
            nll = -float(np.sum(cnt_mat * ((logits - lmax) - np.log(se)))) * inv_N
            reg = (
                l2_mono * float(np.sum(em * em))
                + (anchor_w * float(np.sum((em - eps0) ** 2)) if anchor_w > 0.0 else 0.0)
                + (l2_dinuc * float(np.sum(ed * ed)) if ed is not None else 0.0)
            )

            d_logits = (u_tot[:, None] * (el / se) - cnt_mat) * inv_N
            g_eta = d_logits[:, 1:].sum(axis=0)
            g_u = (
                (d_logits[:, 1:-1] * log_Z[:, None]).sum(axis=0) * (rho[1:-1] * (1.0 - rho[1:-1]))
                if n_mid > 0
                else np.zeros(0, dtype=np.float64)
            )
            d_logZ = d_logits @ rho
            g_lns = 0.0 if (x[idx_ns] <= -30.0 or x[idx_ns] >= 50.0) else float(np.sum(d_logZ * ns_frac))

            wf = (d_logZ[:, None] * af_frac).ravel()
            wr = (d_logZ[:, None] * ar_frac).ravel()
            g_em = np.zeros((4, W), dtype=np.float64)
            for j in range(W):
                g_em[:, j] = (
                    np.bincount(wf_idx[j], weights=wf, minlength=5)[:4]
                    + np.bincount(wr_idx[j], weights=wr, minlength=5)[:4]
                )
            g_em += 2.0 * l2_mono * em
            if anchor_w > 0.0:
                g_em += 2.0 * anchor_w * (em - eps0)
            g_em -= g_em.mean(axis=0, keepdims=True)

            g_din = np.zeros(16 * n_act, dtype=np.float64)
            for ki, j in enumerate(steps):
                gd = (
                    np.bincount(df_idx[ki], weights=wf, minlength=17)[:16]
                    + np.bincount(dr_idx[ki], weights=wr, minlength=17)[:16]
                ).reshape(4, 4)
                gd += 2.0 * l2_dinuc * ed[:, j].reshape(4, 4)
                gd = gd - gd.mean(axis=1, keepdims=True) - gd.mean(axis=0, keepdims=True) + gd.mean()
                g_din[ki * 16:(ki + 1) * 16] = gd.ravel()

            return nll + reg, np.concatenate([g_em.ravel(), [g_lns], g_eta, g_u, g_din])

        return _lbfgs_minimize_np(_fg, x0, max_iter=n_iters, m=7)

    def _shift_pfm_corr(p_a: np.ndarray, p_b: np.ndarray, max_shift: int = 2) -> float:
        w = p_a.shape[1]
        best = -1.0
        for pa in (p_a, p_a[::-1, ::-1]):
            for sh in range(-max_shift, max_shift + 1):
                a0, b0 = max(0, sh), min(w, w + sh)
                a1, b1 = max(0, -sh), min(w, w - sh)
                if b0 - a0 < max(4, w - max_shift):
                    continue
                u = (pa[:, a0:b0] - 0.25).ravel()
                v = (p_b[:, a1:b1] - 0.25).ravel()
                den = float(np.linalg.norm(u) * np.linalg.norm(v))
                if den > 1e-12:
                    c = float(np.dot(u, v) / den)
                    if c > best:
                        best = c
        return best

    x_opt, _ = _run_lbfgs(float(l2_anchor))
    em, lns, _, rho, ed = _unpack(x_opt)
    # Pure in vitro drift guard: if unconstrained L-BFGS abandoned a non-homopolymer canonical seed
    # for a >72% single-base homopolymer or drifted off-seed (PFM corr < 0.50 across +/-2 bp shifts
    # & strands, e.g. chasing bulk C1->C4 CG drift on low-enrichment libraries), retry with gentle anchor.
    anchor_triggered = False
    learned_cons = ''.join(BASES[i] for i in np.argmax(em, axis=0))
    p_eq0 = np.exp(em - em.max(axis=0, keepdims=True))
    p_eq0 /= p_eq0.sum(axis=0, keepdims=True)
    seed_pfm_corr = _shift_pfm_corr(p_eq0, p_init, max_shift=2)
    is_homopoly_collapse = max(learned_cons.count(b) for b in BASES) / max(W, 1) > 0.72
    if l2_anchor <= 0.0 and (not init_is_homopoly) and (is_homopoly_collapse or seed_pfm_corr < 0.75):
        x_opt, _ = _run_lbfgs(0.02)
        em, lns, _, rho, ed = _unpack(x_opt)
        p_eq0 = np.exp(em - em.max(axis=0, keepdims=True))
        p_eq0 /= p_eq0.sum(axis=0, keepdims=True)
        seed_pfm_corr = _shift_pfm_corr(p_eq0, p_init, max_shift=2)
        anchor_triggered = True

    col_max = em.max(axis=0)
    em_g = em - col_max[None, :]
    ns_g = math.exp(max(-60.0, min(60.0, lns - float(np.sum(col_max)))))
    p_eq = np.exp(em_g)
    p_eq /= p_eq.sum(axis=0, keepdims=True)
    return dict(
        eps_mono=em_g,
        eps_dinuc=ed,
        active_steps=steps,
        pfm_probs=p_eq,
        alpha_ns=ns_g,
        rho=[round(float(v), 3) for v in rho],
        n_reads_used=int(N_tot),
        n_unique_reads=U,
        flank_pad=pad,
        anchor_triggered=anchor_triggered,
        seed_pfm_corr=round(float(seed_pfm_corr), 4),
    )


def _align_pfms(p_query: np.ndarray, p_ref: np.ndarray) -> dict[str, float | int]:
    """Align query PFM (4, Wq) to reference PFM (4, Wr) across shifts and strands."""
    pq = p_query / np.maximum(p_query.sum(axis=0, keepdims=True), 1e-12)
    pr = p_ref / np.maximum(p_ref.sum(axis=0, keepdims=True), 1e-12)
    wq, wr = pq.shape[1], pr.shape[1]
    cr = pr - 0.25
    best = dict(corr=-2.0, shift=0, rc=0, overlap=0)
    for rc in (0, 1):
        qq = pq if rc == 0 else pq[::-1, ::-1]
        cq = qq - 0.25
        for sh in range(-wq + 4, wr - 3):
            # sh = index in ref where query col 0 lands
            lo_r = max(0, sh)
            hi_r = min(wr, sh + wq)
            lo_q = lo_r - sh
            hi_q = hi_r - sh
            ov = hi_r - lo_r
            if ov < min(6, wq, wr):
                continue
            a = cq[:, lo_q:hi_q]
            b = cr[:, lo_r:hi_r]
            # IC-weighted Pearson correlation over aligned core
            ic_q = np.maximum(0.0, 2.0 + np.sum(qq[:, lo_q:hi_q] * np.log2(np.maximum(qq[:, lo_q:hi_q], 1e-9)), axis=0))
            ic_r = np.maximum(0.0, 2.0 + np.sum(pr[:, lo_r:hi_r] * np.log2(np.maximum(pr[:, lo_r:hi_r], 1e-9)), axis=0))
            w_ic = 0.5 * (ic_q + ic_r)
            wa = (a * w_ic[None, :]).ravel()
            wb = (b * w_ic[None, :]).ravel()
            corr = float(np.dot(wa, wb) / (np.linalg.norm(wa) * np.linalg.norm(wb) + 1e-12))
            # Prefer larger IC coverage
            cov = float(np.sum(ic_r)) / max(1e-6, float(np.sum(np.maximum(0.0, 2.0 + np.sum(pr * np.log2(np.maximum(pr, 1e-9)), axis=0)))))
            score = corr * (0.5 + 0.5 * cov)
            if score > best.get('score', -2.0):
                best = dict(score=score, corr=corr, shift=sh, rc=rc, overlap=ov)
    return best


def transfer_from_existing_c2(
    tf: str,
    query_counts: np.ndarray,
    catalogue_dir: Path | None = None,
    min_corr: float = 0.75,
) -> dict | None:
    """Path 1: Find best matching existing TFin3D `.pfmc2` model and transfer 3D geometry & contacts into query frame."""
    cat = catalogue_dir or (PFMC2_DIR / 'catalogue_v4' / 'run')
    tier2 = PFMC2_DIR / 'tiered_atlas' / 'tier2'
    tier3 = PFMC2_DIR / 'tiered_atlas' / 'tier3'

    candidates: list[tuple[int, Path]] = []
    for priority, root in ((1, cat), (2, tier2), (3, tier3)):
        if not root.exists():
            continue
        for fp in sorted(root.glob(f'{tf}_*/*.pfmc2')):
            if '_retained' in fp.name:
                continue
            candidates.append((priority, fp))
        for fp in sorted(root.glob(f'{tf}_*.pfmc2')):
            if '_retained' in fp.name:
                continue
            candidates.append((priority, fp))

    best = None
    W_q = query_counts.shape[1]
    for priority, fp in candidates:
        try:
            rec = parse_pfmc2_file(fp)
        except Exception:
            continue
        if not (0.5 <= rec.pfm_position <= rec.width + 0.5):
            continue
        al = _align_pfms(query_counts, rec.counts)
        if al['corr'] < min_corr:
            continue
        # Rank by tier priority first (Tier 1 preferred), then alignment score
        rank = (-priority, al['score'])
        if best is None or rank > best['rank']:
            best = dict(rank=rank, priority=priority, path=fp, rec=rec, align=al)

    if best is None:
        return None

    rec: Pfmc2Record = best['rec']
    al = best['align']
    sh = int(al['shift'])  # query col 0 lands at ref col sh (when rc==0)
    rc = int(al['rc'])
    raw_lines = [ln.rstrip('\r\n') for ln in best['path'].read_text().splitlines() if ln.strip()]

    # Exact B-DNA frame transform from ref frame -> query frame:
    # Ref col j_r corresponds to query col j_q:
    #   rc == 0: j_r = sh + j_q      => pos_q = pos_r - sh;               phi_q = (phi_r - sh * B_TWIST) % 360
    #   rc == 1: j_r = sh + W_q - 1 - j_q => pos_q = sh + W_q - pos_r + 1; phi_q = ((sh + W_q - 1)*B_TWIST - phi_r + 180) % 360
    if rc == 0:
        pos_q = rec.pfm_position - sh
        phi_q = (rec.phi_deg - sh * B_TWIST) % 360.0
    else:
        pos_q = sh + W_q - rec.pfm_position + 1.0
        phi_q = ((sh + W_q - 1.0) * B_TWIST - rec.phi_deg + 180.0) % 360.0
    z_q = (pos_q - 1.0) * B_RISE

    # Transfer Rows 5-16 contact rows into query frame (reversing strand rows 5<->16, 6<->15, ... if rc == 1!)
    ref_rows12 = [raw_lines[4 + k].split('\t') for k in range(12)]
    q_rows12 = [['ND'] * W_q for _ in range(12)]
    for k in range(12):
        src_k = (11 - k) if rc == 1 else k
        src_row = ref_rows12[src_k]
        for j_q in range(W_q):
            j_r = (sh + W_q - 1 - j_q) if rc == 1 else (sh + j_q)
            if 0 <= j_r < rec.width and j_r < len(src_row):
                q_rows12[k][j_q] = src_row[j_r]

    # Transfer Row 24 steric envelope if present
    env_q = None
    if rec.envelope is not None:
        e = rec.envelope
        if rc == 0:
            z_lo, z_hi = e.z_min_bp - sh, e.z_max_bp - sh
        else:
            z_lo, z_hi = sh + W_q - e.z_max_bp + 1.0, sh + W_q - e.z_min_bp + 1.0
        env_q = StericEnvelope(
            n_heavy_atoms=e.n_heavy_atoms, rg_A=e.rg_A, r90_A=e.r90_A,
            z_min_bp=z_lo, z_max_bp=z_hi, r_min_A=e.r_min_A, r_max_A=e.r_max_A,
            phi_half_span_deg=e.phi_half_span_deg,
        )

    r18 = raw_lines[17].split('\t')
    r21 = raw_lines[20].split('\t')
    return dict(
        source='existing_c2',
        source_file=str(best['path']),
        pdb=r18[2] if len(r18) > 2 else 'ND',
        pmid=r18[1] if len(r18) > 1 else 'ND',
        motif_chain=r21[2] if len(r21) > 2 else 'ND',
        partner_chain=r21[3] if len(r21) > 3 else 'ND',
        protein_chain=r21[4] if len(r21) > 4 else 'ND',
        model_num=int(r21[1]) if len(r21) > 1 and r21[1].isdigit() else 1,
        evidence_flag=int(r21[6]) if len(r21) > 6 and r21[6].isdigit() else best['priority'],
        com_flag=int(r21[8]) if len(r21) > 8 and r21[8].isdigit() else 0,
        contact_prog_line=raw_lines[19],
        geom_prog_line=raw_lines[18],
        geom=dict(pfm_position=pos_q, phi=phi_q, r=rec.r_A, z=z_q),
        rows12=q_rows12,
        steric_envelope=env_q,
        groove_occlusion=None,
        alignment=al,
    )


def _compute_v03_sterics_from_cif_chains(
    chains: dict,
    motif_chain: str,
    partner_chain: str,
    protein_chain: str,
    matrix: np.ndarray,
    pwm: np.ndarray,
) -> tuple[dict, StericEnvelope, GrooveOcclusion] | None:
    """Align `pwm` to duplex `(motif_chain, partner_chain)` in loaded mmCIF `chains`, returning Row 17 + Row 24-27."""
    duplexes = _detect_pdb_duplexes(chains)
    target_dup = None
    for d in duplexes:
        cids = (d['chain1'], d['chain2'])
        if cids == (motif_chain, partner_chain) or cids == (partner_chain, motif_chain):
            target_dup = d
            break
    if target_dup is None and duplexes:
        target_dup = duplexes[0]
    if target_dup is None:
        return None

    c1_id, c2_id = target_dup['chain1'], target_dup['chain2']
    s1 = _all_dna_strand(chains, c1_id)
    s2 = _all_dna_strand(chains, c2_id)
    nid_to_res = {nuc_id(c1_id, r[0]): r for r in s1}
    nid_to_res.update({nuc_id(c2_id, r[0]): r for r in s2})
    pair_map = {}
    for n1, n2, _ in target_dup['pairs']:
        pair_map[n1] = n2
        pair_map[n2] = n1

    seq1 = ''.join(DNA_BASES.get(r[1], 'N') for r in s1)
    seq2 = ''.join(DNA_BASES.get(r[1], 'N') for r in s2)
    W = matrix.shape[1]

    # Scan valid ACGT windows on both strands (handling partial overhang if duplex is slightly shorter than W)
    best_hit = None
    for cid, strand_res, seq_str, partner_cid in ((c1_id, s1, seq1, c2_id), (c2_id, s2, seq2, c1_id)):
        if len(seq_str) < W:
            # Allow partial alignment when motif slightly overhangs duplex ends
            for sh in range(-(W - 6), len(seq_str) - 5):
                lo_s = max(0, sh)
                hi_s = min(len(seq_str), sh + W)
                sub = seq_str[lo_s:hi_s]
                if len(sub) < 6 or any(ch not in 'ACGT' for ch in sub):
                    continue
                cols = np.arange(lo_s - sh, hi_s - sh)
                sc = float(pwm[['ACGT'.index(ch) for ch in sub], cols].sum())
                if best_hit is None or sc > best_hit[0]:
                    best_hit = (sc, sh, cid, partner_cid, strand_res)
        else:
            for off in range(len(seq_str) - W + 1):
                word = seq_str[off:off + W]
                if any(ch not in 'ACGT' for ch in word):
                    continue
                sc = float(pwm[['ACGT'.index(ch) for ch in word], np.arange(W)].sum())
                if best_hit is None or sc > best_hit[0]:
                    best_hit = (sc, off, cid, partner_cid, strand_res)

    if best_hit is None:
        return None
    top_sc, off, mc, pc, s_fwd = best_hit

    c1_list, c2_list, cols_1based = [], [], []
    col_residues: dict[int, list[tuple[str, dict[str, np.ndarray]]]] = {}
    for j in range(W):
        idx = off + j
        if not (0 <= idx < len(s_fwd)):
            continue
        r_f = s_fwd[idx]
        n_f = nuc_id(mc, r_f[0])
        n_r = pair_map.get(n_f)
        r_r = nid_to_res.get(n_r) if n_r else None
        entries = [(r_f[1], {an: val[0] for an, val in r_f[2].items() if val[1] != 'H'})]
        if r_r is not None:
            entries.append((r_r[1], {an: val[0] for an, val in r_r[2].items() if val[1] != 'H'}))
        col_residues[j + 1] = entries
        if "C1'" in r_f[2] and r_r is not None and "C1'" in r_r[2]:
            c1_list.append(r_f[2]["C1'"][0])
            c2_list.append(r_r[2]["C1'"][0])
            cols_1based.append(j + 1)

    if len(c1_list) < 3:
        return None
    c1_arr = np.asarray(c1_list, dtype=np.float64)
    c2_arr = np.asarray(c2_list, dtype=np.float64)
    cols_arr = np.asarray(cols_1based, dtype=np.float64)
    mids = 0.5 * (c1_arr + c2_arr)
    # PCA helix axis oriented along 5'->3' motif strand
    centered = mids - mids.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    ez = unit(vt[0])
    if (mids[-1] - mids[0]) @ ez < 0:
        ez = -ez
    # base_frame expects paired index i relative to first paired col (col 1 -> i = 1 - cols_arr[0])
    i_base1 = int(round(1.0 - cols_arr[0]))
    origin, basis, _, anchor_offset = base_frame(mids, c1_arr, c2_arr, ez, i_base1)

    prot_res = _protein_residues(chains, protein_chain)
    if not prot_res:
        return None
    pts, weights = [], []
    for _, _, atoms in prot_res:
        for val in atoms.values():
            el = val[1]
            if el == 'H':
                continue
            pts.append(val[0])
            weights.append(MASS.get(el, 12.011))
    prot_xyz = np.asarray(pts, dtype=np.float64)
    com_xyz = np.average(prot_xyz, axis=0, weights=np.asarray(weights, dtype=np.float64))

    v = basis @ (com_xyz - origin)
    r_A = float(np.hypot(v[0], v[1]))
    phi_deg = float(np.degrees(np.arctan2(v[1], v[0])) % 360.0)
    z_A = float(v[2])
    paired_z = (mids - origin) @ basis[2]
    if np.all(np.diff(paired_z) > 0):
        pfm_pos = float(axial_to_pfm(z_A, paired_z, cols_arr))
        extrap = bool(z_A < paired_z[0] or z_A > paired_z[-1])
    else:
        pfm_pos, extrap = float(1.0 + z_A / B_RISE), True

    env = compute_steric_envelope(
        prot_xyz, origin, basis, com_phi_deg=phi_deg,
        paired_z=paired_z if np.all(np.diff(paired_z) > 0) else None,
        paired_columns=cols_arr if np.all(np.diff(paired_z) > 0) else None,
    )
    occ = compute_groove_occlusion(prot_xyz, W, col_residues)
    geom = dict(
        pfm_position=pfm_pos, phi=phi_deg, r=r_A, z=z_A,
        anchor_offset=int(anchor_offset), extrapolated=bool(extrap),
        motif_chain=mc, partner_chain=pc, protein_chain=protein_chain,
        pwm_score_bits=float(top_sc),
    )
    return geom, env, occ


def rederive_from_dnaprodb_pdb(
    tf: str,
    counts: np.ndarray,
    cache_dir: Path,
    pdb_pin: str | None = None,
    max_candidates: int = 5,
) -> dict | None:
    """Path 2: Live rederivation from Rohs lab DNAproDB + RCSB PDB using `generate_pfmc2.py` + Row 24-27 sterics."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    pwm = pwm_from_pfm(counts)
    motif_stub = dict(study='HT-SELEX_motifscan', motif_ID=f'{tf}_selex')

    uniprot_accs = resolve_human_uniprot(tf, cache_dir)
    eids = search_human_entities(tf, uniprot_accs, cache_dir)
    if pdb_pin:
        eids = [e for e in eids if e.upper().startswith(pdb_pin.upper() + '_')] or eids

    args_ns = SimpleNamespace(
        dnaprodb_json=None,
        dnaprodb_release=None,
        min_score=0.0,
        min_overlap=min(6, counts.shape[1]),
        min_info_fraction=0.60,
        orientation_gap_bits=1.0,
        shuffles=200,
        shuffle_seed=42,
        shuffle_pfm_seed=None,
        plot=False,
    )

    with tempfile.TemporaryDirectory() as td:
        tmp_out = Path(td)
        for eid in eids[:max_candidates]:
            res = _process_structure(
                eid, tf, uniprot_accs, motif_stub, counts, pwm, cache_dir, tmp_out, args_ns
            )
            pfmc2_files = sorted(tmp_out.glob(f'{tf}_{res["pdb"]}*.pfmc2'))
            pfmc2_files = [f for f in pfmc2_files if '_retained' not in f.name] or pfmc2_files
            if not pfmc2_files:
                continue
            fp = pfmc2_files[0]
            try:
                rec = parse_pfmc2_file(fp)
            except Exception:
                continue
            raw_lines = [ln.rstrip('\r\n') for ln in fp.read_text().splitlines() if ln.strip()]
            r18 = raw_lines[17].split('\t')
            r21 = raw_lines[20].split('\t')
            r22 = raw_lines[21].split('\t') if len(raw_lines) > 21 else []
            r23 = raw_lines[22].split('\t') if len(raw_lines) > 22 else []
            pdb = res['pdb']

            # Compute measured Row 24 StericEnvelope and Rows 25-27 GrooveOcclusion directly from the PDB heavy atoms
            db, _, _ = load_dnaprodb(pdb, cache_dir, None)
            chains, _, _, _ = load_coordinates(pdb, cache_dir, db=db)
            env, occ = None, None
            mc, pc, prot_c = r21[2], r21[3], r21[4]
            if chains is not None:
                # Resolve assembly chain IDs if present
                asm_mc = mc if mc in chains else next((c for c in chains if c.startswith(mc + '-')), mc)
                asm_pc = pc if pc in chains else next((c for c in chains if c.startswith(pc + '-')), pc)
                asm_prot = prot_c if prot_c in chains else next((c for c in chains if c.startswith(prot_c + '-')), prot_c)
                v03 = _compute_v03_sterics_from_cif_chains(chains, asm_mc, asm_pc, asm_prot, counts, pwm)
                if v03 is not None:
                    _, env, occ = v03

            def _to_f(tok: str):
                return None if tok == 'ND' else float(tok)

            motif_fit = (
                dict(
                    score_bits=_to_f(r22[0]), score_gap_bits=_to_f(r22[1]), empirical_p=_to_f(r22[2]),
                    motif_start=_to_f(r22[3]), overlap_bp=_to_f(r22[4]), min_heavy_dist_A=_to_f(r22[5]),
                )
                if len(r22) >= 6 else None
            )
            struct_fit = (
                dict(
                    resolution_A=_to_f(r23[0]), n_paired_bp=_to_f(r23[1]), axis_rms_A=_to_f(r23[2]),
                    mean_rise_A=_to_f(r23[3]), symmetry_flag=_to_f(r23[4]), total_modes=_to_f(r23[5]),
                    symmetry_group_size=_to_f(r23[6]),
                )
                if len(r23) >= 7 else None
            )

            return dict(
                source='rederived_dnaprodb_pdb',
                pdb=pdb,
                entity_id=eid,
                pmid=r18[1] if len(r18) > 1 else 'ND',
                dnaprodb_status=res.get('dnaprodb_status', 'unknown'),
                motif_chain=mc,
                partner_chain=pc,
                protein_chain=prot_c,
                model_num=int(r21[1]) if r21[1].isdigit() else 1,
                anchor_offset=int(r21[5]) if r21[5].lstrip('-').isdigit() else 0,
                evidence_flag=int(r21[6]) if r21[6].isdigit() else 1,
                frac_flag=int(r21[7]) if r21[7].isdigit() else 0,
                com_flag=int(r21[8]) if r21[8].isdigit() else 0,
                contact_prog_line=raw_lines[19],
                geom_prog_line=raw_lines[18],
                geom=dict(pfm_position=rec.pfm_position, phi=rec.phi_deg, r=rec.r_A, z=rec.z_A),
                rows12=[raw_lines[4 + k].split('\t') for k in range(12)],
                motif_fit=motif_fit,
                struct_fit=struct_fit,
                steric_envelope=env,
                groove_occlusion=occ,
            )
    return None


def derive_from_af3_cif(
    af3_cif: Path,
    counts: np.ndarray,
    protein_chain: str | None = None,
) -> dict | None:
    """Path 3: Derive Row 17 COM, Row 24 steric envelope, and Rows 25-27 occlusion from a local AlphaFold 3 .cif."""
    chains = read_cif(Path(af3_cif))
    duplexes = _detect_pdb_duplexes(chains)
    if not duplexes:
        return None
    dup = duplexes[0]
    c1_id, c2_id = dup['chain1'], dup['chain2']
    dna_cids = {c1_id, c2_id}
    prot_cids = [cid for cid in chains if cid not in dna_cids and _protein_residues(chains, cid)]
    if not prot_cids:
        return None

    if protein_chain and protein_chain in prot_cids:
        best_p = protein_chain
    else:
        dna_res = _all_dna_strand(chains, c1_id) + _all_dna_strand(chains, c2_id)
        best_p = min(prot_cids, key=lambda cid: _heavy_atom_distance(_protein_residues(chains, cid), dna_res))

    pwm = pwm_from_pfm(counts)
    v03 = _compute_v03_sterics_from_cif_chains(chains, c1_id, c2_id, best_p, counts, pwm)
    if v03 is None:
        return None
    geom, env, occ = v03
    W = counts.shape[1]
    return dict(
        source='alphafold3_cif',
        source_file=str(af3_cif),
        pdb=Path(af3_cif).stem,
        pmid='ND',
        motif_chain=geom['motif_chain'],
        partner_chain=geom['partner_chain'],
        protein_chain=best_p,
        model_num=1,
        anchor_offset=geom['anchor_offset'],
        evidence_flag=4,
        frac_flag=int(geom['extrapolated']),
        com_flag=0,
        contact_prog_line='AlphaFold3_local_cif\tND',
        geom_prog_line='dna_motif_vector\t0.4.0',
        geom=geom,
        rows12=[['ND'] * W for _ in range(12)],
        steric_envelope=env,
        groove_occlusion=occ,
    )


def run_selex_to_admc2(
    signal_path: Path | str,
    out_dir: Path | str,
    tf: str | None = None,
    background_path: Path | str | None = None,
    struct_mode: str = 'auto',
    pdb_pin: str | None = None,
    af3_cif: Path | str | None = None,
    cache_dir: Path | str | None = None,
    max_reads: int | None = None,
    fdr_alpha: float = 1e-3,
    min_mi_bits: float = 0.04,
    fast: bool = False,
    energy_refine: str = 'none',
    extra_cycles: list[tuple[int, Path | str]] | None = None,
) -> dict:
    """End-to-end helper: HT-SELEX reads -> motifscan (PWM + denoised ADM) -> [optional ProBound energy] -> 3D structure -> 44-row `.admc2`."""
    from admc2 import _sinkhorn_to_marginals, _step_mi_bits

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cache = Path(cache_dir) if cache_dir else (out_path / '.struct_cache')

    # Step 1: Discover PWM & denoised adjacent dinucleotides with motifscan
    ms = learn_motif_with_motifscan(
        Path(signal_path),
        Path(background_path) if background_path else None,
        max_reads=max_reads,
        fdr_alpha=fdr_alpha,
        min_mi_bits=min_mi_bits,
        fast=fast,
    )
    tf_name = (tf or ms['guessed_tf'] or 'UNKNOWN').upper()
    counts = ms['counts']
    W = ms['width']
    dinuc_block: Admc2DinucBlock = ms['dinuc_block']

    # Step 1b (optional, opt-in): ProBound-inspired biophysical energy calibration (Rube et al. 2022)
    energy_meta = None
    ref_eps_dinuc = None
    orig_counts = counts.copy()
    if energy_refine == 'fastread' and background_path is not None:
        reads_list: list[tuple[int, np.ndarray]] = [(0, _encode_seq_file(Path(background_path), max_reads=10000))]
        if extra_cycles:
            for r_num, fp in sorted(extra_cycles, key=lambda t: t[0]):
                reads_list.append((int(r_num), _encode_seq_file(Path(fp), max_reads=10000)))
        sig_round = max([r for r, _ in reads_list] + [0]) + 1
        reads_list.append((sig_round, _encode_seq_file(Path(signal_path), max_reads=10000)))
        if all(arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] >= W for _, arr in reads_list):
            act_steps = [j for j in range(W - 1) if dinuc_block.active_steps[j]]
            ref = refine_selex_energy_fastread(
                reads_list, counts, active_dinuc_steps=act_steps, max_reads_per_round=10000
            )
            col_totals = np.maximum(counts.sum(axis=0, keepdims=True), 1.0)
            counts = ref['pfm_probs'] * col_totals
            ref_eps_dinuc = ref.get('eps_dinuc')
            energy_meta = dict(
                mode='fastread_lbfgs',
                alpha_ns=ref['alpha_ns'],
                rho=ref['rho'],
                n_reads_used=ref['n_reads_used'],
                n_unique_reads=ref['n_unique_reads'],
                sparse_dinuc_steps=[j + 1 for j in act_steps],
            )
    elif energy_refine == 'suffstat' and extra_cycles and ms.get('refined_seed'):
        import tss_motif as tm

        seed = ms['refined_seed']
        if len(seed) == W:
            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                bg_seq = prepare_sequence_file(Path(background_path), tmp, 'bg', max_reads=max_reads) if background_path else None
                c_by_r: list[tuple[int, np.ndarray]] = []
                bg_c = None
                all_c = list(sorted(extra_cycles, key=lambda t: t[0])) + [(max(r for r, _ in extra_cycles) + 1, signal_path)]
                for r_num, fp in all_c:
                    sq = prepare_sequence_file(Path(fp), tmp, f'c{r_num}', max_reads=max_reads)
                    src = tm.MotifSource(str(sq), str(bg_seq) if bg_seq else None)
                    b = src.build([seed])[0]
                    sc = np.asarray(b['signal_counts'], dtype=np.float64)
                    pad = (sc.shape[1] - W) // 2
                    c_by_r.append((int(r_num), sc[:, pad:pad + W]))
                    if bg_c is None and b.get('background_counts') is not None:
                        bg_c = np.asarray(b['background_counts'], dtype=np.float64)[:, pad:pad + W]
                bg_p = (bg_c + 1.0) / (bg_c.sum(axis=0, keepdims=True) + 4.0) if bg_c is not None else None
                ref = refine_selex_energy_suffstat(c_by_r, bg_probs=bg_p)
                col_totals = np.maximum(counts.sum(axis=0, keepdims=True), 1.0)
                counts = ref['pfm_probs'] * col_totals
                energy_meta = dict(mode='suffstat', alpha_ns=ref['alpha_ns'], rho=ref['rho'])

    if energy_meta is not None:
        # Check whether L-BFGS stayed in the exact same motif register before carrying over dinucleotide steps
        al_reg = _align_pfms(counts, orig_counts)
        same_register = (al_reg.get('shift') == 0 and al_reg.get('rc') == 0)
        energy_meta['preserved_register'] = same_register
        mp_new = counts / np.maximum(counts.sum(axis=0, keepdims=True), 1e-12)
        old_p = dinuc_block.dinuc_probs()
        mi_new = np.zeros(W - 1, dtype=np.float64)
        din_new = np.zeros((16, W - 1), dtype=np.float64)
        for j in range(W - 1):
            n_j = float(np.sum(dinuc_block.dinuc_table[:, j])) or float(np.sum(counts[:, j]))
            outer = np.outer(mp_new[:, j], mp_new[:, j + 1])
            if same_register and dinuc_block.active_steps[j]:
                if ref_eps_dinuc is not None:
                    w_j = outer * np.exp(np.clip(ref_eps_dinuc[:, j].reshape(4, 4), -6.0, 6.0))
                    p_proj = _sinkhorn_to_marginals(w_j, mp_new[:, j], mp_new[:, j + 1])
                else:
                    p_proj = _sinkhorn_to_marginals(old_p[:, j].reshape(4, 4), mp_new[:, j], mp_new[:, j + 1])
                mi_new[j] = _step_mi_bits(p_proj)
                din_new[:, j] = n_j * p_proj.ravel()
            else:
                mi_new[j] = 0.0
                din_new[:, j] = n_j * outer.ravel()
        dinuc_block = Admc2DinucBlock(mi_bits=mi_new, dinuc_table=din_new)

    # Step 2: Structural attachment cascade
    struct = None
    if struct_mode in ('existing', 'auto'):
        struct = transfer_from_existing_c2(tf_name, counts)
    if struct is None and struct_mode in ('rederive', 'auto'):
        struct = rederive_from_dnaprodb_pdb(tf_name, counts, cache, pdb_pin=pdb_pin)
    if struct is None and af3_cif is not None and struct_mode in ('af3', 'auto'):
        struct = derive_from_af3_cif(Path(af3_cif), counts)

    # Step 3: Serialize 44-row .admc2 (PFMC2 v0.4)
    admc2_file = out_path / f'{tf_name}_{struct_mode}.admc2'
    if struct is not None:
        _write_pfmc2(
            path=admc2_file,
            matrix=counts.tolist(),
            rows=struct['rows12'],
            geom=struct['geom'],
            motif=dict(study='HT-SELEX_motifscan', motif_ID=f'{tf_name}_selex'),
            pmid=struct.get('pmid', 'ND'),
            pdb=struct.get('pdb', 'ND'),
            contact_prog_line=struct.get('contact_prog_line', 'ND\tND'),
            model_num=struct.get('model_num', 1),
            motif_chain=struct.get('motif_chain', 'ND'),
            partner_chain=struct.get('partner_chain', 'ND'),
            protein_chain=struct.get('protein_chain', 'ND'),
            anchor_offset=struct.get('anchor_offset', 0),
            evidence_flag=struct.get('evidence_flag', 1),
            frac_flag=struct.get('frac_flag', 0),
            com_flag=struct.get('com_flag', 0),
            geom_prog_line=struct.get('geom_prog_line'),
            motif_fit=struct.get('motif_fit'),
            struct_fit=struct.get('struct_fit'),
            steric_envelope=struct.get('steric_envelope'),
            groove_occlusion=struct.get('groove_occlusion'),
            admc2_dinuc=dinuc_block,
        )
    else:
        _write_pfmc2(
            path=admc2_file,
            matrix=counts.tolist(),
            rows=[['ND'] * W for _ in range(12)],
            geom=None,
            motif=dict(study='HT-SELEX_motifscan', motif_ID=f'{tf_name}_selex'),
            pmid='ND',
            pdb='ND',
            contact_prog_line='ND\tND',
            model_num=0,
            motif_chain='ND',
            partner_chain='ND',
            protein_chain='ND',
            anchor_offset=0,
            evidence_flag=0,
            frac_flag=0,
            com_flag=0,
            steric_envelope=None,
            groove_occlusion=None,
            admc2_dinuc=dinuc_block,
        )

    # Verify round-trip parse when structural Row 17 is present
    parsed_ok = False
    if struct is not None:
        rec = parse_pfmc2_file(admc2_file)
        parsed_ok = (rec.format_version == '0.4' and rec.dinuc is not None)

    summary = dict(
        tf=tf_name,
        signal_file=str(signal_path),
        background_file=str(background_path) if background_path else None,
        struct_mode_requested=struct_mode,
        struct_source_used=struct['source'] if struct else 'sequence_only',
        energy_refinement=energy_meta,
        admc2_file=str(admc2_file),
        parsed_ok=parsed_ok,
        motif=dict(
            width=W,
            consensus=''.join(BASES[i] for i in np.argmax(counts, axis=0)),
            refined_seed=ms['refined_seed'],
            fold=round(ms['fold'], 2),
            guessed_tf=ms['guessed_tf'],
            best_match=ms['best_match'],
            motifscan_adm_better=ms['motifscan_adm_better'],
        ),
        dinuc=dict(
            n_steps=W - 1,
            active_steps=[int(j + 1) for j in range(W - 1) if dinuc_block.active_steps[j]],
            max_raw_mi_bits=round(float(max(ms['dinuc_diag']['raw_mi_bits'])), 4) if W > 1 else 0.0,
            raw_mi_bits=[round(float(x), 4) for x in ms['dinuc_diag']['raw_mi_bits']],
            denoised_mi_bits=[round(float(x), 4) for x in dinuc_block.mi_bits.tolist()],
            adm_step_totals=ms['dinuc_diag']['adm_step_totals'],
        ),
        structure=(
            dict(
                pdb=struct.get('pdb'),
                pmid=struct.get('pmid'),
                evidence_flag=struct.get('evidence_flag'),
                pfm_position=round(float(struct['geom']['pfm_position']), 4),
                phi_deg=round(float(struct['geom']['phi']), 2),
                r_A=round(float(struct['geom']['r']), 2),
                has_row24_envelope=struct.get('steric_envelope') is not None,
                has_rows25_27_occlusion=struct.get('groove_occlusion') is not None,
                alignment=struct.get('alignment'),
                dnaprodb_status=struct.get('dnaprodb_status'),
            )
            if struct
            else None
        ),
    )
    (out_path / f'{tf_name}_{struct_mode}_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Learn PWM + denoised ADM from HT-SELEX reads via motifscan and attach 3D structure -> .admc2')
    ap.add_argument('--signal', required=True, help='HT-SELEX signal reads (.fastq/.fa/.seq, plain or .gz)')
    ap.add_argument('--background', default=None, help='Optional Cycle-0 background reads')
    ap.add_argument('--tf', default=None, help='Human TF gene symbol (auto-guessed from motifscan if omitted)')
    ap.add_argument('--out', required=True, help='Output directory')
    ap.add_argument('--struct-mode', choices=['auto', 'existing', 'rederive', 'af3'], default='auto')
    ap.add_argument('--pdb', default=None, help='Optional PDB ID pin for live DNAproDB/PDB rederivation')
    ap.add_argument('--af3-cif', default=None, help='Optional local AlphaFold 3 protein-DNA .cif path')
    ap.add_argument('--max-reads', type=int, default=None, help='Optional read cap for fast pilots')
    ap.add_argument('--fast', action='store_true', help='Enable motifscan autoseed fast mode (~3.3x faster overall)')
    ap.add_argument(
        '--energy-refine',
        choices=['none', 'fastread', 'suffstat'],
        default='none',
        help='Optional ProBound-inspired biophysical energy calibration (default: none for fastest autoseed output)',
    )
    ap.add_argument(
        '--extra-cycles',
        nargs='*',
        default=None,
        help='Optional earlier SELEX cycle files in round:path format (e.g. 1:c1.fq.gz 2:c2.fq.gz 3:c3.fq.gz)',
    )
    args = ap.parse_args()
    extra = None
    if args.extra_cycles:
        extra = []
        for item in args.extra_cycles:
            r_s, path_s = item.split(':', 1)
            extra.append((int(r_s), path_s))
    res = run_selex_to_admc2(
        signal_path=args.signal,
        out_dir=args.out,
        tf=args.tf,
        background_path=args.background,
        struct_mode=args.struct_mode,
        pdb_pin=args.pdb,
        af3_cif=args.af3_cif,
        max_reads=args.max_reads,
        fast=args.fast,
        energy_refine=args.energy_refine,
        extra_cycles=extra,
    )
    print(json.dumps(res, indent=2))
