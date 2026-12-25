#!/usr/bin/env python3
"""Parse PacBio/ONT Fiber-seq BAM (MM/ML + fibertools ns/nl/as/al tags) into 8-row TFin3D tensors.

Exact 8-row channel order (matching PFMC3_ADMC3_SPEC.md):
  0: A, 1: C, 2: G, 3: T, 4: mA, 5: TomA, 6: mC, 7: GomC

Additive encoding:
  - Rows 0..3 hold canonical duplex DNA sequence {0, 1} on reference (+) strand.
  - Rows 4..7 hold modification fractions in [0, 1] (or binary {0, 1} on single molecules):
      mA   : 6mA on (+) strand at A positions
      TomA : T on (+) strand opposite 6mA on (-) strand
      mC   : 5mC on (+) strand at C positions (CpG)
      GomC : G on (+) strand opposite 5mC on (-) strand (CpG)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pysam

DEFAULT_BAM = Path("/tmp/tfin3d_fiberseq/GM12878_PM00001.chr20.20x.bam")
DEFAULT_OUT = Path("/tmp/tfin3d_fiberseq/gm12878_chr20_1kb.npz")

BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3, "a": 0, "c": 1, "g": 2, "t": 3}


def _pileup_region(
    bam: pysam.AlignmentFile,
    chrom: str,
    reg_start: int,
    reg_end: int,
    *,
    win_len: int = 1000,
    min_cov: int = 10,
    min_strand_cov: int = 2,
    m6a_ml_thresh: int = 200,
    max_windows: int = 1500,
    seed: int = 17,
) -> tuple[dict[str, np.ndarray], dict]:
    """Stream reads overlapping [reg_start, reg_end) in chunks to pile up exact 8-row 1-kb windows."""
    # Process in 2-Mb memory-bounded chunks (~60 MB RAM peak).
    chunk_size = 2_000_000
    all_candidates = []

    for c0 in range(reg_start, reg_end, chunk_size):
        c1 = min(c0 + chunk_size, reg_end)
        clen = c1 - c0
        base_cnt = np.zeros((4, clen), dtype=np.uint16)
        cov_fwd = np.zeros(clen, dtype=np.uint16)
        cov_rev = np.zeros(clen, dtype=np.uint16)
        ma_sum = np.zeros(clen, dtype=np.uint16)
        toma_sum = np.zeros(clen, dtype=np.uint16)
        mc_sum = np.zeros(clen, dtype=np.float32)
        mc_obs = np.zeros(clen, dtype=np.uint16)
        gomc_sum = np.zeros(clen, dtype=np.float32)
        gomc_obs = np.zeros(clen, dtype=np.uint16)
        nuc_sum = np.zeros(clen, dtype=np.uint16)
        dyad_sum = np.zeros(clen, dtype=np.uint16)
        msp_sum = np.zeros(clen, dtype=np.uint16)

        n_reads_chunk = 0
        for r in bam.fetch(chrom, c0, c1):
            if r.is_unmapped or r.is_secondary or r.is_supplementary or r.mapping_quality < 20:
                continue
            seq = r.query_sequence
            if not seq:
                continue
            mb = r.modified_bases
            if not mb:
                continue
            n_reads_chunk += 1
            qlen = len(seq)
            is_rev = r.is_reverse

            # Map aligned (qpos -> rpos) for exact base/modification projection onto [c0, c1).
            # Fast vectorized CIGAR projection.
            q_to_r = np.full(qlen, -1, dtype=np.int32)
            q_idx = 0
            r_idx = r.reference_start
            for op, length in (r.cigartuples or ()):
                if op in (0, 7, 8):  # M, =, X
                    r_lo = max(r_idx, c0)
                    r_hi = min(r_idx + length, c1)
                    if r_hi > r_lo:
                        dq0 = r_lo - r_idx
                        dq1 = r_hi - r_idx
                        q_to_r[q_idx + dq0 : q_idx + dq1] = np.arange(r_lo - c0, r_hi - c0, dtype=np.int32)
                    q_idx += length
                    r_idx += length
                elif op in (1, 4):  # I, S
                    q_idx += length
                elif op in (2, 3):  # D, N
                    r_idx += length

            valid_q = np.flatnonzero(q_to_r >= 0)
            if len(valid_q) == 0:
                continue
            valid_r = q_to_r[valid_q]

            if is_rev:
                cov_rev[valid_r] += 1
            else:
                cov_fwd[valid_r] += 1

            # Tally reference consensus bases
            seq_bytes = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)[valid_q]
            base_cnt[0, valid_r[seq_bytes == 65]] += 1  # A
            base_cnt[1, valid_r[seq_bytes == 67]] += 1  # C
            base_cnt[2, valid_r[seq_bytes == 71]] += 1  # G
            base_cnt[3, valid_r[seq_bytes == 84]] += 1  # T

            # Project MM/ML base modifications using exact strand-verified base identity in reference-oriented seq.
            for (_, _, code), vals in mb.items():
                if not vals:
                    continue
                if code == "a":
                    for qp, ml in vals:
                        if ml < m6a_ml_thresh:
                            continue
                        rp = int(q_to_r[qp])
                        if rp < 0:
                            continue
                        b = seq[qp]
                        if b == "A":
                            ma_sum[rp] += 1
                        elif b == "T":
                            toma_sum[rp] += 1
                elif code == "m":
                    for qp, ml in vals:
                        rp = int(q_to_r[qp])
                        if rp < 0:
                            continue
                        prob = float(ml) / 255.0
                        b = seq[qp]
                        if b == "C":
                            mc_sum[rp] += prob
                            mc_obs[rp] += 1
                        elif b == "G":
                            gomc_sum[rp] += prob
                            gomc_obs[rp] += 1

            # Project fibertools nucleosome calls (ns/nl) and MSPs (as/al), flipping molecular coords when is_rev=True.
            if r.has_tag("ns") and r.has_tag("nl"):
                ns_arr = r.get_tag("ns")
                nl_arr = r.get_tag("nl")
                for s_mol, ln_mol in zip(ns_arr, nl_arr):
                    if ln_mol <= 0:
                        continue
                    if is_rev:
                        qs = qlen - int(s_mol) - int(ln_mol)
                        qe = qlen - int(s_mol)
                    else:
                        qs = int(s_mol)
                        qe = int(s_mol) + int(ln_mol)
                    qs = max(0, qs)
                    qe = min(qlen, qe)
                    if qe <= qs:
                        continue
                    r_slice = q_to_r[qs:qe]
                    r_slice = r_slice[r_slice >= 0]
                    if len(r_slice) > 0:
                        nuc_sum[r_slice] += 1
                        mid_q = (qs + qe) // 2
                        mid_r = int(q_to_r[mid_q])
                        if mid_r >= 0:
                            dyad_sum[max(0, mid_r - 4) : min(clen, mid_r + 5)] += 1

            if r.has_tag("as") and r.has_tag("al"):
                as_arr = r.get_tag("as")
                al_arr = r.get_tag("al")
                for s_mol, ln_mol in zip(as_arr, al_arr):
                    if ln_mol < 80:  # track substantial accessible patches (MSPs >= 80 bp)
                        continue
                    if is_rev:
                        qs = qlen - int(s_mol) - int(ln_mol)
                        qe = qlen - int(s_mol)
                    else:
                        qs = int(s_mol)
                        qe = int(s_mol) + int(ln_mol)
                    qs = max(0, qs)
                    qe = min(qlen, qe)
                    if qe <= qs:
                        continue
                    r_slice = q_to_r[qs:qe]
                    r_slice = r_slice[r_slice >= 0]
                    if len(r_slice) > 0:
                        msp_sum[r_slice] += 1

        if n_reads_chunk == 0:
            continue

        cov_tot = cov_fwd.astype(np.int32) + cov_rev.astype(np.int32)
        n_tiles = clen // win_len
        for t in range(n_tiles):
            s = t * win_len
            e = s + win_len
            c_tot = cov_tot[s:e]
            c_f = cov_fwd[s:e]
            c_r = cov_rev[s:e]
            if int(c_tot.min()) < min_cov or int(c_f.min()) < min_strand_cov or int(c_r.min()) < min_strand_cov:
                continue
            bc = base_cnt[:, s:e]
            if int(bc.sum(axis=0).min()) < min_cov:
                continue
            dom = np.argmax(bc, axis=0)
            # Reject high-ambiguity / repetitive indel tiles
            if float((bc[dom, np.arange(win_len)] / np.maximum(bc.sum(axis=0), 1)).mean()) < 0.95:
                continue

            seq_oh = np.zeros((4, win_len), dtype=np.float32)
            seq_oh[dom, np.arange(win_len)] = 1.0

            denom_tot = np.maximum(c_tot.astype(np.float32), 1.0)
            ma = (ma_sum[s:e].astype(np.float32) / denom_tot) * seq_oh[0]
            toma = (toma_sum[s:e].astype(np.float32) / denom_tot) * seq_oh[3]

            mc_o = mc_obs[s:e]
            gomc_o = gomc_obs[s:e]
            mc = np.where(mc_o > 0, mc_sum[s:e] / np.maximum(mc_o.astype(np.float32), 1.0), 0.0) * seq_oh[1]
            gomc = np.where(gomc_o > 0, gomc_sum[s:e] / np.maximum(gomc_o.astype(np.float32), 1.0), 0.0) * seq_oh[2]
            # Symmetric CpG mask: score 5mC where at least 2 reads observed that strand at a CpG
            cpg_c = np.zeros(win_len, dtype=np.float32)
            cpg_g = np.zeros(win_len, dtype=np.float32)
            is_cg = (dom[:-1] == 1) & (dom[1:] == 2)
            cpg_c[:-1] = is_cg.astype(np.float32) * (mc_o[:-1] >= min_strand_cov).astype(np.float32)
            cpg_g[1:] = is_cg.astype(np.float32) * (gomc_o[1:] >= min_strand_cov).astype(np.float32)

            nuc_occ = np.clip(nuc_sum[s:e].astype(np.float32) / denom_tot, 0.0, 1.0)
            nuc_dyad = np.clip(dyad_sum[s:e].astype(np.float32) / denom_tot, 0.0, 1.0)
            msp_frac = float((msp_sum[s:e].astype(np.float32) / denom_tot).max())

            x8 = np.concatenate([seq_oh, ma[None], toma[None], mc[None], gomc[None]], axis=0).astype(np.float32)
            mod_mask = np.stack([seq_oh[0], seq_oh[3], cpg_c, cpg_g], axis=0).astype(np.float32)
            all_candidates.append({
                "coord": c0 + s,
                "x8": x8,
                "mod_mask": mod_mask,
                "nuc_occ": nuc_occ.astype(np.float32),
                "nuc_dyad": nuc_dyad.astype(np.float32),
                "msp_peak": msp_frac,
                "mean_m6a": float((ma.sum() + toma.sum()) / max(float((seq_oh[0] + seq_oh[3]).sum()), 1.0)),
            })

    # Balanced selection: 50% accessible/regulatory (top msp_peak / m6A) + 50% background nucleosomal chromatin.
    rng = np.random.default_rng(seed)
    n_avail = len(all_candidates)
    if n_avail > max_windows:
        order = np.argsort([-c["msp_peak"] for c in all_candidates])
        n_reg = min(max_windows // 2, int(np.sum([c["msp_peak"] >= 0.15 for c in all_candidates])))
        reg_idx = order[:n_reg]
        bg_pool = order[n_reg:]
        bg_idx = rng.choice(bg_pool, size=max_windows - n_reg, replace=False)
        sel = np.sort(np.concatenate([reg_idx, bg_idx]))
        selected = [all_candidates[int(i)] for i in sel]
    else:
        selected = all_candidates

    pack = {
        "coords": np.array([c["coord"] for c in selected], dtype=np.int64),
        "x8": np.stack([c["x8"] for c in selected], axis=0),
        "mod_mask": np.stack([c["mod_mask"] for c in selected], axis=0),
        "nuc_occ": np.stack([c["nuc_occ"] for c in selected], axis=0),
        "nuc_dyad": np.stack([c["nuc_dyad"] for c in selected], axis=0),
        "msp_peak": np.array([c["msp_peak"] for c in selected], dtype=np.float32),
    }

    # QC stats
    x8_all = pack["x8"]
    mm_all = pack["mod_mask"]
    ma_rate = float(x8_all[:, 4].sum() / max(float(mm_all[:, 0].sum()), 1.0))
    toma_rate = float(x8_all[:, 5].sum() / max(float(mm_all[:, 1].sum()), 1.0))
    mc_rate = float((x8_all[:, 6] * mm_all[:, 2]).sum() / max(float(mm_all[:, 2].sum()), 1.0))
    gomc_rate = float((x8_all[:, 7] * mm_all[:, 3]).sum() / max(float(mm_all[:, 3].sum()), 1.0))

    # CpG strand correlation (mC[j] vs GomC[j+1] where both observed)
    both_cg = (mm_all[:, 2, :-1] > 0.5) & (mm_all[:, 3, 1:] > 0.5)
    if int(both_cg.sum()) > 10:
        v1 = x8_all[:, 6, :-1][both_cg]
        v2 = x8_all[:, 7, 1:][both_cg]
        cg_corr = float(np.corrcoef(v1, v2)[0, 1])
    else:
        cg_corr = float("nan")

    # Anti-correlation between m6A (mA+TomA at A/T) and fibertools nucleosome occupancy
    at_mask = (mm_all[:, 0] + mm_all[:, 1]) > 0.5
    m6a_at = (x8_all[:, 4] + x8_all[:, 5])[at_mask]
    nuc_at = pack["nuc_occ"][at_mask]
    m6a_nuc_corr = float(np.corrcoef(m6a_at, nuc_at)[0, 1])

    stats = {
        "region": f"{chrom}:{reg_start}-{reg_end}",
        "n_candidates": n_avail,
        "n_selected": len(selected),
        "n_reg_msp_ge_015": int(np.sum(pack["msp_peak"] >= 0.15)),
        "mean_mA_at_A": round(ma_rate, 4),
        "mean_TomA_at_T": round(toma_rate, 4),
        "mean_mC_at_CpG": round(mc_rate, 4),
        "mean_GomC_at_CpG": round(gomc_rate, 4),
        "cpg_strand_mC_vs_GomC_r": round(cg_corr, 4),
        "m6A_vs_fibertools_nuc_occ_r": round(m6a_nuc_corr, 4),
        "mean_nuc_occ": round(float(pack["nuc_occ"].mean()), 4),
    }
    return pack, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bam", type=Path, default=DEFAULT_BAM)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--chrom", default="chr20")
    ap.add_argument("--win-len", type=int, default=1000)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=400)
    ap.add_argument("--n-test", type=int, default=800)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    t0 = time.monotonic()
    bai = Path(str(args.bam) + ".bai")
    if not bai.exists():
        print(f"Indexing {args.bam}...", flush=True)
        pysam.index(str(args.bam))

    bam = pysam.AlignmentFile(str(args.bam), "rb")
    # Strict non-overlapping genomic-coordinate splits on chr20 (64.4 Mb total):
    #   Train: 1 Mb - 41 Mb | Val: 42 Mb - 48 Mb | Test: 49 Mb - 63 Mb (1 Mb buffer between splits!)
    tr_pack, tr_stats = _pileup_region(
        bam, args.chrom, 1_000_000, 41_000_000, win_len=args.win_len, max_windows=args.n_train, seed=args.seed
    )
    print("TRAIN QC:", json.dumps(tr_stats), flush=True)
    va_pack, va_stats = _pileup_region(
        bam, args.chrom, 42_000_000, 48_000_000, win_len=args.win_len, max_windows=args.n_val, seed=args.seed + 1
    )
    print("VAL   QC:", json.dumps(va_stats), flush=True)
    te_pack, te_stats = _pileup_region(
        bam, args.chrom, 49_000_000, 63_000_000, win_len=args.win_len, max_windows=args.n_test, seed=args.seed + 2
    )
    print("TEST  QC:", json.dumps(te_stats), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        tr_x8=tr_pack["x8"], tr_mask=tr_pack["mod_mask"], tr_nuc=tr_pack["nuc_occ"], tr_dyad=tr_pack["nuc_dyad"], tr_coords=tr_pack["coords"],
        va_x8=va_pack["x8"], va_mask=va_pack["mod_mask"], va_nuc=va_pack["nuc_occ"], va_dyad=va_pack["nuc_dyad"], va_coords=va_pack["coords"],
        te_x8=te_pack["x8"], te_mask=te_pack["mod_mask"], te_nuc=te_pack["nuc_occ"], te_dyad=te_pack["nuc_dyad"], te_coords=te_pack["coords"],
        stats_json=np.array(json.dumps({"train": tr_stats, "val": va_stats, "test": te_stats})),
    )
    print(f"Saved {args.out} in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
