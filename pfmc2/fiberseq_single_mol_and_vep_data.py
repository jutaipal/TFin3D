#!/usr/bin/env python3
"""Extract two real GM12878 chr20 Fiber-seq benchmarks from GM12878_PM00001.chr20.20x.bam:

  1. Single-molecule positioned-dyad dataset (500-bp individual chromatin fiber slices):
       - Exact binary {0, 1} mA & TomA per molecule + fibertools ns/nl dyad coordinates (strand-verified)
       - Strict non-overlapping chr20 coordinate splits: Train 1-41 Mb | Val 42-48 Mb | Test 49-63 Mb
  2. Phased diploid heterozygous SNP allelic Fiber-seq VEP benchmark (HP=1 vs HP=2 in same cells):
       - High-coverage het SNPs (>= 5 reads per haplotype, >= 85% allele purity on each haplotype)
       - Exact 500-bp haplotype x8 tensors [A,C,G,T,mA,TomA,mC,GomC] for HP=1 and HP=2
       - Ground-truth allelic delta accessibility (acc_HP2 - acc_HP1) & allelic delta 5mC
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pysam

DEFAULT_BAM = Path("/tmp/tfin3d_fiberseq/GM12878_PM00001.chr20.20x.bam")
DEFAULT_SM_OUT = Path("/tmp/tfin3d_fiberseq/gm12878_single_mol_500bp.npz")
DEFAULT_VEP_OUT = Path("/tmp/tfin3d_fiberseq/gm12878_chr20_het_snps_vep.npz")


def extract_single_molecule_slices(
    bam: pysam.AlignmentFile,
    chrom: str,
    reg_start: int,
    reg_end: int,
    *,
    win_len: int = 500,
    n_target: int = 800,
    m6a_ml_thresh: int = 200,
    seed: int = 17,
) -> tuple[dict[str, np.ndarray], dict]:
    """Extract individual single-molecule 500-bp chromatin fiber slices with exact binary mA/TomA & dyads."""
    rng = np.random.default_rng(seed)
    x8_list, mask_list, dyad_list, nuc_list, coord_list = [], [], [], [], []
    # Stride across the region so slices come from diverse genomic loci & molecules
    step_bp = max((reg_end - reg_start) // max(n_target * 2, 1), 5000)

    for probe_pos in range(reg_start, reg_end - win_len, step_bp):
        if len(x8_list) >= n_target:
            break
        reads_at_pos = []
        for r in bam.fetch(chrom, probe_pos, probe_pos + 1):
            if r.is_unmapped or r.is_secondary or r.is_supplementary or r.mapping_quality < 20:
                continue
            if not r.modified_bases or not r.has_tag("ns") or not r.has_tag("nl"):
                continue
            if r.reference_start <= probe_pos - 200 and r.reference_end >= probe_pos + win_len + 200:
                reads_at_pos.append(r)
            if len(reads_at_pos) >= 6:
                break
        if not reads_at_pos:
            continue
        r = reads_at_pos[int(rng.integers(0, len(reads_at_pos)))]
        seq = r.query_sequence
        qlen = len(seq)
        is_rev = r.is_reverse

        # Map query positions covering [probe_pos, probe_pos + win_len)
        # Keep only clean ungapped/near-ungapped slices (exact 1-to-1 length match for crisp bp resolution)
        q_start = -1
        q_end = -1
        q_idx = 0
        r_idx = r.reference_start
        indels = 0
        for op, ln in (r.cigartuples or ()):
            if op in (0, 7, 8):
                if q_start < 0 and r_idx + ln > probe_pos:
                    q_start = q_idx + (probe_pos - r_idx)
                if q_start >= 0 and q_end < 0 and r_idx + ln >= probe_pos + win_len:
                    q_end = q_idx + (probe_pos + win_len - r_idx)
                    break
                q_idx += ln
                r_idx += ln
            elif op in (1, 4):
                if q_start >= 0 and q_end < 0:
                    indels += ln
                q_idx += ln
            elif op in (2, 3):
                if q_start >= 0 and q_end < 0:
                    indels += ln
                r_idx += ln
        if q_start < 0 or q_end < 0 or (q_end - q_start) != win_len or indels > 0:
            continue

        subseq = seq[q_start:q_end]
        raw_b = np.frombuffer(subseq.encode("ascii"), dtype=np.uint8)
        seq_oh = np.zeros((4, win_len), dtype=np.float32)
        seq_oh[0] = (raw_b == 65)
        seq_oh[1] = (raw_b == 67)
        seq_oh[2] = (raw_b == 71)
        seq_oh[3] = (raw_b == 84)
        if float(seq_oh.sum()) < win_len:
            continue  # skip N bases

        ma = np.zeros(win_len, dtype=np.float32)
        toma = np.zeros(win_len, dtype=np.float32)
        mc = np.zeros(win_len, dtype=np.float32)
        gomc = np.zeros(win_len, dtype=np.float32)
        for (_, _, code), vals in r.modified_bases.items():
            if code == "a":
                for qp, ml in vals:
                    if ml >= m6a_ml_thresh and q_start <= qp < q_end:
                        loc = qp - q_start
                        if subseq[loc] == "A":
                            ma[loc] = 1.0
                        elif subseq[loc] == "T":
                            toma[loc] = 1.0
            elif code == "m":
                for qp, ml in vals:
                    if q_start <= qp < q_end:
                        loc = qp - q_start
                        prob = float(ml) / 255.0
                        if subseq[loc] == "C":
                            mc[loc] = prob
                        elif subseq[loc] == "G":
                            gomc[loc] = prob

        # Require at least some m6A calls on the fiber slice (skip completely unmethylated dead reads)
        n_m6a = float(ma.sum() + toma.sum())
        if n_m6a < 3.0:
            continue

        # Project exact single-molecule nucleosome dyads & footprints (strand-verified coordinate flip!)
        dyad = np.zeros(win_len, dtype=np.float32)
        nuc_cov = np.zeros(win_len, dtype=np.float32)
        ns_arr = r.get_tag("ns")
        nl_arr = r.get_tag("nl")
        n_dyads_in = 0
        for s_mol, ln_mol in zip(ns_arr, nl_arr):
            if ln_mol < 90 or ln_mol > 220:
                continue
            if is_rev:
                qs = qlen - int(s_mol) - int(ln_mol)
                qe = qlen - int(s_mol)
            else:
                qs = int(s_mol)
                qe = int(s_mol) + int(ln_mol)
            if qe <= q_start or qs >= q_end:
                continue
            ov_s = max(0, qs - q_start)
            ov_e = min(win_len, qe - q_start)
            nuc_cov[ov_s:ov_e] = 1.0
            mid = (qs + qe) // 2 - q_start
            if 0 <= mid < win_len:
                dyad[mid] = 1.0
                n_dyads_in += 1
        if n_dyads_in == 0:
            continue

        x8 = np.concatenate([seq_oh, ma[None], toma[None], mc[None], gomc[None]], axis=0)
        mask = np.stack([seq_oh[0], seq_oh[3], np.zeros(win_len, np.float32), np.zeros(win_len, np.float32)], axis=0)
        x8_list.append(x8)
        mask_list.append(mask)
        dyad_list.append(dyad)
        nuc_list.append(nuc_cov)
        coord_list.append(probe_pos)

    pack = {
        "x8": np.stack(x8_list, axis=0).astype(np.float32),
        "mask": np.stack(mask_list, axis=0).astype(np.float32),
        "dyad": np.stack(dyad_list, axis=0).astype(np.float32),
        "nuc_cov": np.stack(nuc_list, axis=0).astype(np.float32),
        "coords": np.array(coord_list, dtype=np.int64),
    }
    at = pack["mask"][:, 0] + pack["mask"][:, 1]
    m6a = pack["x8"][:, 4] + pack["x8"][:, 5]
    in_nuc = pack["nuc_cov"] > 0.5
    stats = {
        "n_molecules": len(x8_list),
        "mean_dyads_per_500bp": round(float(pack["dyad"].sum(axis=1).mean()), 2),
        "m6a_rate_inside_nuc": round(float(m6a[in_nuc & (at > 0.5)].mean()), 5),
        "m6a_rate_outside_nuc": round(float(m6a[(~in_nuc) & (at > 0.5)].mean()), 5),
    }
    return pack, stats


def extract_het_snps_vep(
    bam: pysam.AlignmentFile,
    chrom: str,
    reg_start: int,
    reg_end: int,
    *,
    win_len: int = 500,
    min_hp_cov: int = 5,
    m6a_ml_thresh: int = 200,
    max_snps: int = 600,
) -> tuple[dict[str, np.ndarray], dict]:
    """Extract phased diploid (HP=1 vs HP=2) heterozygous SNPs with exact allelic Fiber-seq tracks."""
    half = win_len // 2
    chunk_size = 2_000_000
    snp_records = []

    for c0 in range(reg_start, reg_end, chunk_size):
        if len(snp_records) >= max_snps:
            break
        c1 = min(c0 + chunk_size, reg_end)
        clen = c1 - c0
        # Per-haplotype (hp=0 -> HP1, hp=1 -> HP2) pileups
        base_cnt = np.zeros((2, 4, clen), dtype=np.uint16)
        cov_hp = np.zeros((2, clen), dtype=np.uint16)
        ma_hp = np.zeros((2, clen), dtype=np.uint16)
        toma_hp = np.zeros((2, clen), dtype=np.uint16)
        mc_sum = np.zeros((2, clen), dtype=np.float32)
        mc_obs = np.zeros((2, clen), dtype=np.uint16)
        gomc_sum = np.zeros((2, clen), dtype=np.float32)
        gomc_obs = np.zeros((2, clen), dtype=np.uint16)

        for r in bam.fetch(chrom, c0, c1):
            if r.is_unmapped or r.is_secondary or r.is_supplementary or r.mapping_quality < 20:
                continue
            if not r.has_tag("HP") or not r.modified_bases:
                continue
            hp_val = int(r.get_tag("HP"))
            if hp_val not in (1, 2):
                continue
            h = hp_val - 1
            seq = r.query_sequence
            if not seq:
                continue
            qlen = len(seq)
            q_to_r = np.full(qlen, -1, dtype=np.int32)
            q_idx = 0
            r_idx = r.reference_start
            for op, ln in (r.cigartuples or ()):
                if op in (0, 7, 8):
                    r_lo = max(r_idx, c0)
                    r_hi = min(r_idx + ln, c1)
                    if r_hi > r_lo:
                        q_to_r[q_idx + (r_lo - r_idx) : q_idx + (r_hi - r_idx)] = np.arange(r_lo - c0, r_hi - c0, dtype=np.int32)
                    q_idx += ln
                    r_idx += ln
                elif op in (1, 4):
                    q_idx += ln
                elif op in (2, 3):
                    r_idx += ln

            valid_q = np.flatnonzero(q_to_r >= 0)
            if len(valid_q) == 0:
                continue
            valid_r = q_to_r[valid_q]
            cov_hp[h, valid_r] += 1
            sb = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)[valid_q]
            base_cnt[h, 0, valid_r[sb == 65]] += 1
            base_cnt[h, 1, valid_r[sb == 67]] += 1
            base_cnt[h, 2, valid_r[sb == 71]] += 1
            base_cnt[h, 3, valid_r[sb == 84]] += 1

            for (_, _, code), vals in r.modified_bases.items():
                if code == "a":
                    for qp, ml in vals:
                        if ml < m6a_ml_thresh:
                            continue
                        rp = int(q_to_r[qp])
                        if rp < 0:
                            continue
                        b = seq[qp]
                        if b == "A":
                            ma_hp[h, rp] += 1
                        elif b == "T":
                            toma_hp[h, rp] += 1
                elif code == "m":
                    for qp, ml in vals:
                        rp = int(q_to_r[qp])
                        if rp < 0:
                            continue
                        b = seq[qp]
                        prob = float(ml) / 255.0
                        if b == "C":
                            mc_sum[h, rp] += prob
                            mc_obs[h, rp] += 1
                        elif b == "G":
                            gomc_sum[h, rp] += prob
                            gomc_obs[h, rp] += 1

        # Identify clean heterozygous SNPs: both HP1 & HP2 have >= min_hp_cov, purity >= 0.85, and different consensus base!
        c1_arr = base_cnt[0].sum(axis=0)
        c2_arr = base_cnt[1].sum(axis=0)
        dom1 = np.argmax(base_cnt[0], axis=0)
        dom2 = np.argmax(base_cnt[1], axis=0)
        pur1 = base_cnt[0, dom1, np.arange(clen)] / np.maximum(c1_arr, 1)
        pur2 = base_cnt[1, dom2, np.arange(clen)] / np.maximum(c2_arr, 1)
        is_het = (
            (c1_arr >= min_hp_cov)
            & (c2_arr >= min_hp_cov)
            & (pur1 >= 0.85)
            & (pur2 >= 0.85)
            & (dom1 != dom2)
        )
        het_pos = np.flatnonzero(is_het)
        last_taken = -1000
        for p in het_pos:
            if len(snp_records) >= max_snps:
                break
            if p - last_taken < 250 or p < half or p + half > clen:
                continue
            s, e = p - half, p + half
            if int(cov_hp[0, s:e].min()) < min_hp_cov or int(cov_hp[1, s:e].min()) < min_hp_cov:
                continue

            # Build exact [8, 500] haplotype tensors
            x8_pair = np.zeros((2, 8, win_len), dtype=np.float32)
            acc_100 = np.zeros(2, dtype=np.float32)
            mc_100 = np.zeros(2, dtype=np.float32)
            for h in (0, 1):
                bc = base_cnt[h, :, s:e]
                dom = np.argmax(bc, axis=0)
                x8_pair[h, dom, np.arange(win_len)] = 1.0
                denom = np.maximum(cov_hp[h, s:e].astype(np.float32), 1.0)
                ma = (ma_hp[h, s:e].astype(np.float32) / denom) * x8_pair[h, 0]
                toma = (toma_hp[h, s:e].astype(np.float32) / denom) * x8_pair[h, 3]
                mc = np.where(mc_obs[h, s:e] > 0, mc_sum[h, s:e] / np.maximum(mc_obs[h, s:e].astype(np.float32), 1.0), 0.0) * x8_pair[h, 1]
                gomc = np.where(gomc_obs[h, s:e] > 0, gomc_sum[h, s:e] / np.maximum(gomc_obs[h, s:e].astype(np.float32), 1.0), 0.0) * x8_pair[h, 2]
                # Symmetric CpG fill when a haplotype has single-strand CpG coverage (prevents missing-strand noise)
                is_cg = (dom[:-1] == 1) & (dom[1:] == 2)
                c_only = is_cg & (mc_obs[h, s : e - 1] > 0) & (gomc_obs[h, s + 1 : e] == 0)
                g_only = is_cg & (gomc_obs[h, s + 1 : e] > 0) & (mc_obs[h, s : e - 1] == 0)
                gomc[1:][c_only] = mc[:-1][c_only]
                mc[:-1][g_only] = gomc[1:][g_only]
                x8_pair[h, 4] = ma
                x8_pair[h, 5] = toma
                x8_pair[h, 6] = mc
                x8_pair[h, 7] = gomc

                # Central 100-bp accessibility around the SNP (mean m6A across A/T bases)
                c_sl = slice(half - 50, half + 50)
                at_c = x8_pair[h, 0, c_sl].sum() + x8_pair[h, 3, c_sl].sum()
                acc_100[h] = float((ma[c_sl].sum() + toma[c_sl].sum()) / max(float(at_c), 1.0))
                cg_cnt = float(is_cg[half - 50 : half + 50].sum())
                mc_100[h] = float((mc[c_sl].sum() + gomc[c_sl].sum()) / max(2.0 * cg_cnt, 1.0)) if cg_cnt > 0 else 0.0

            # Keep regulatory / accessible SNPs (at least one haplotype has >= 0.06 accessibility in central 100 bp)
            if float(acc_100.max()) < 0.06:
                continue
            # Require SNP to be isolated (<= 3 total sequence diffs in central 100 bp so signal is causal cis-SNP!)
            n_diffs_100 = int(np.sum(np.argmax(x8_pair[0, 0:4, half - 50 : half + 50], axis=0) != np.argmax(x8_pair[1, 0:4, half - 50 : half + 50], axis=0)))
            if n_diffs_100 > 3:
                continue

            snp_records.append({
                "coord": int(c0 + p),
                "x8_hp1": x8_pair[0],
                "x8_hp2": x8_pair[1],
                "acc100_hp1": float(acc_100[0]),
                "acc100_hp2": float(acc_100[1]),
                "delta_acc100": float(acc_100[1] - acc_100[0]),
                "delta_5mc100": float(mc_100[1] - mc_100[0]),
                "n_diffs_100": n_diffs_100,
            })
            last_taken = int(p)

    pack = {
        "coords": np.array([r["coord"] for r in snp_records], dtype=np.int64),
        "x8_hp1": np.stack([r["x8_hp1"] for r in snp_records], axis=0).astype(np.float32),
        "x8_hp2": np.stack([r["x8_hp2"] for r in snp_records], axis=0).astype(np.float32),
        "acc100_hp1": np.array([r["acc100_hp1"] for r in snp_records], dtype=np.float32),
        "acc100_hp2": np.array([r["acc100_hp2"] for r in snp_records], dtype=np.float32),
        "delta_acc100": np.array([r["delta_acc100"] for r in snp_records], dtype=np.float32),
        "delta_5mc100": np.array([r["delta_5mc100"] for r in snp_records], dtype=np.float32),
        "n_diffs_100": np.array([r["n_diffs_100"] for r in snp_records], dtype=np.int32),
    }
    stats = {
        "region": f"{chrom}:{reg_start}-{reg_end}",
        "n_het_snps": len(snp_records),
        "n_strong_allelic_abs_delta_ge_010": int(np.sum(np.abs(pack["delta_acc100"]) >= 0.10)),
        "mean_abs_delta_acc100": round(float(np.abs(pack["delta_acc100"]).mean()), 4),
        "corr_delta_5mc_vs_delta_acc": round(float(np.corrcoef(pack["delta_5mc100"], pack["delta_acc100"])[0, 1]), 4),
    }
    return pack, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bam", type=Path, default=DEFAULT_BAM)
    ap.add_argument("--sm-out", type=Path, default=DEFAULT_SM_OUT)
    ap.add_argument("--vep-out", type=Path, default=DEFAULT_VEP_OUT)
    ap.add_argument("--chrom", default="chr20")
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    t0 = time.monotonic()
    bam = pysam.AlignmentFile(str(args.bam), "rb")

    # 1. Single-molecule 500-bp slices (non-overlapping chr20 blocks matching ensemble splits)
    sm_tr, st_tr = extract_single_molecule_slices(bam, args.chrom, 1_000_000, 41_000_000, n_target=1000, seed=args.seed)
    sm_va, st_va = extract_single_molecule_slices(bam, args.chrom, 42_000_000, 48_000_000, n_target=300, seed=args.seed + 1)
    sm_te, st_te = extract_single_molecule_slices(bam, args.chrom, 49_000_000, 63_000_000, n_target=600, seed=args.seed + 2)
    print("SINGLE-MOL QC:", json.dumps({"train": st_tr, "val": st_va, "test": st_te}), flush=True)

    args.sm_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.sm_out,
        tr_x8=sm_tr["x8"], tr_mask=sm_tr["mask"], tr_dyad=sm_tr["dyad"], tr_nuc=sm_tr["nuc_cov"], tr_coords=sm_tr["coords"],
        va_x8=sm_va["x8"], va_mask=sm_va["mask"], va_dyad=sm_va["dyad"], va_nuc=sm_va["nuc_cov"], va_coords=sm_va["coords"],
        te_x8=sm_te["x8"], te_mask=sm_te["mask"], te_dyad=sm_te["dyad"], te_nuc=sm_te["nuc_cov"], te_coords=sm_te["coords"],
        stats_json=np.array(json.dumps({"train": st_tr, "val": st_va, "test": st_te})),
    )

    # 2. Held-out phased diploid heterozygous SNPs on chr20:49-63 Mb (zero overlap with train/val!)
    vep_pack, vep_stats = extract_het_snps_vep(bam, args.chrom, 49_000_000, 63_000_000, max_snps=600)
    print("HET-SNP VEP QC:", json.dumps(vep_stats), flush=True)
    np.savez_compressed(
        args.vep_out,
        **vep_pack,
        stats_json=np.array(json.dumps(vep_stats)),
    )
    print(f"Done in {time.monotonic() - t0:.1f}s -> {args.sm_out}, {args.vep_out}", flush=True)


if __name__ == "__main__":
    main()
