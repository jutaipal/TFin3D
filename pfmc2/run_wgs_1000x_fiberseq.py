#!/usr/bin/env python3
"""Turnkey 1000x Whole-Genome Fiber-seq Runner for TFin3D (Extract + Multi-GPU DDP + SLURM Array).

Handles the complete end-to-end pipeline from raw phased Fiber-seq BAMs (1 to 100+ flowcell BAMs,
any reference genome: hg38, T2T-CHM13, mm39) to trained TFin3D `.pfmc3`/`.admc3` 5-base 3D models:

  Stage 1 (`--stage extract` or `all`):
    - Auto-discovers chromosome names, lengths, and non-empty contigs from BAM headers/indices.
    - Assigns strictly non-overlapping Train / Val / Test splits:
        * Multi-chromosome WGS: `chr1..chr18` (Train), `chr19..chr20` (Val), `chr21..chr22` (Test)
          (automatically adapts to `1..22` naming or custom `--train-chroms`/`--val-chroms`/`--test-chroms`).
        * Single-chromosome BAM (e.g. chr20 pilot): splits cleanly by genomic coordinate (`tr`/`va`/`te`).
    - Pre-compiles the pure-C99 `htslib + pthreads` extractor (`_fiberseq_hts.c`) once.
    - Streams every chromosome into zero-copy flat mmap `.fseq` (diploid allelic contrasts, 1 KB/pair)
      and/or `.fmol` (single-molecule chromatin fibers with binary m6A/5mC + fibertools ns/nl dyads,
      1.5 KB/fiber) with atomic `.tmp` -> rename commits and per-chromosome `.done.json` checkpoints.
    - Supports `--chrom-filter <chrom>` for zero-contention parallel execution across HPC nodes.

  Stage 2 (`--stage train` or `all`):
    - Launches single-node CPU/GPU or multi-GPU `torchrun --standalone --nproc_per_node=<G>` DDP
      with `bfloat16` AMP + producer-consumer zero-copy `mmap` workers (`train_fiberseq_allelic.py`
      and/or `train_fiberseq_single_mol.py`), resumable via `--skip-existing`.

  Stage 3 (`--slurm-array`):
    - Generates ready-to-submit multi-node SLURM HPC scripts under `<work-dir>/slurm/`:
        * `01_extract_array.sbatch` (1 chromosome per cluster node; ~2-3 min wall time for 1000x WGS)
        * `02_train_ddp.sbatch` (multi-GPU `torchrun` DDP job chained via `afterok`)
        * `submit_all.sh` (one-line submission wrapper)
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import pysam

from fiberseq_mmap import (
    extract_region_hts_fseq,
    extract_region_hts_fused,
    extract_single_molecules_hts_fmol,
    load_candidate_sites,
    load_hts_extractor_lib,
)

BASE = Path(__file__).resolve().parent

DEFAULT_TRAIN_CHROMS = [f"chr{i}" for i in range(1, 19)]
DEFAULT_VAL_CHROMS = ["chr19", "chr20"]
DEFAULT_TEST_CHROMS = ["chr21", "chr22"]
DEFAULT_WGS_ARMS = [
    "ac_signed_4base_3d_pfmc3",
    "ac_signed_5base_3d_pfmc3",
    "ac_signed_pwmd_5base_3d_admc3",
]


@dataclass(frozen=True)
class RegionTask:
    split: str       # "tr" | "va" | "te"
    chrom: str
    start: int
    end: int
    tag: str         # filename stem, e.g. "chr1" or "chr20_tr"


def resolve_bam_list(bams: list[Path] | None, bam_list_file: Path | None) -> list[Path]:
    out: list[Path] = []
    if bams:
        out.extend(Path(p) for p in bams)
    if bam_list_file is not None:
        for line in Path(bam_list_file).read_text().splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                out.append(Path(s))
    # Deduplicate preserving order
    seen: set[str] = set()
    uniq: list[Path] = []
    for p in out:
        rp = str(p.resolve()) if p.exists() else str(p)
        if rp not in seen:
            seen.add(rp)
            uniq.append(p)
    if not uniq:
        raise ValueError("Provide at least one BAM via --bam or --bam-list.")
    return uniq


def discover_bam_contigs(bam_path: Path, *, require_mapped: bool = True) -> dict[str, tuple[int, int]]:
    """Return `{contig_name: (length_bp, mapped_reads)}` from BAM header and index (if present)."""
    contigs: dict[str, tuple[int, int]] = {}
    with pysam.AlignmentFile(str(bam_path), "rb") as af:
        lengths = {ref: int(ln) for ref, ln in zip(af.references, af.lengths)}
        mapped_map: dict[str, int] = {}
        try:
            for st in af.get_index_statistics():
                mapped_map[st.contig] = int(st.mapped)
        except Exception:
            # Index stats unavailable (e.g. unindexed or synthetic BAM) -> treat all header contigs as present
            mapped_map = {ref: -1 for ref in lengths}

    for ref, ln in lengths.items():
        m = mapped_map.get(ref, 0)
        if (not require_mapped) or m != 0:
            contigs[ref] = (ln, m)
    return contigs


def _match_chrom_list(requested: list[str], available: dict[str, tuple[int, int]]) -> list[str]:
    """Match requested chromosome names against BAM contigs (supports `chr1` <-> `1`)."""
    out: list[str] = []
    for name in requested:
        if name in available:
            out.append(name)
        elif name.startswith("chr") and name[3:] in available:
            out.append(name[3:])
        elif (not name.startswith("chr")) and f"chr{name}" in available:
            out.append(f"chr{name}")
    return out


def build_region_plan(
    bam_contigs: dict[str, tuple[int, int]],
    *,
    train_chroms: list[str] | None = None,
    val_chroms: list[str] | None = None,
    test_chroms: list[str] | None = None,
    single_chrom_region: tuple[int, int] | None = None,
    margin_bp: int = 100_000,
) -> list[RegionTask]:
    """Construct strictly non-overlapping Train / Val / Test extraction tasks.

    If >= 2 chromosomes match, splits by whole chromosome (`tr`, `va`, `te`).
    If only 1 chromosome is present in the BAM (e.g. a single-chromosome pilot BAM), splits that
    chromosome by non-overlapping genomic coordinates (`5%..68%`, `69%..78%`, `79%..98%`, or
    within `single_chrom_region` if specified).
    """
    tr_req = train_chroms if train_chroms is not None else DEFAULT_TRAIN_CHROMS
    va_req = val_chroms if val_chroms is not None else DEFAULT_VAL_CHROMS
    te_req = test_chroms if test_chroms is not None else DEFAULT_TEST_CHROMS

    tr_c = _match_chrom_list(tr_req, bam_contigs)
    va_c = _match_chrom_list(va_req, bam_contigs)
    te_c = _match_chrom_list(te_req, bam_contigs)

    # Remove any accidental overlap across splits (te > va > tr priority)
    te_set = set(te_c)
    va_c = [c for c in va_c if c not in te_set]
    va_set = set(va_c)
    tr_c = [c for c in tr_c if c not in te_set and c not in va_set]

    n_matched = len(tr_c) + len(va_c) + len(te_c)
    if n_matched == 0 and len(bam_contigs) > 0:
        # Fallback: take all non-empty contigs ordered by length descending
        ordered = [c for c, _ in sorted(bam_contigs.items(), key=lambda kv: -kv[1][0])]
        if len(ordered) >= 3:
            te_c = [ordered[-1]]
            va_c = [ordered[-2]]
            tr_c = ordered[:-2]
            n_matched = len(ordered)
        else:
            tr_c = ordered[:1]
            n_matched = len(tr_c)

    if n_matched >= 2 and (len(tr_c) > 0 and len(va_c) > 0 and len(te_c) > 0):
        tasks: list[RegionTask] = []
        for split, clist in (("tr", tr_c), ("va", va_c), ("te", te_c)):
            for c in clist:
                clen = bam_contigs[c][0]
                s0 = min(margin_bp, clen // 20)
                e0 = max(s0 + 1, clen - min(margin_bp, clen // 20))
                tasks.append(RegionTask(split=split, chrom=c, start=s0, end=e0, tag=c))
        return tasks

    # Single-chromosome coordinate-split fallback (strictly non-overlapping tr / va / te)
    only_c = (tr_c + va_c + te_c)[0]
    clen = bam_contigs[only_c][0]
    if single_chrom_region is not None:
        r0, r1 = int(single_chrom_region[0]), min(int(single_chrom_region[1]), clen)
        span = max(r1 - r0, 1000)
        tr_s, tr_e = r0, r0 + int(0.60 * span)
        va_s, va_e = r0 + int(0.62 * span), r0 + int(0.78 * span)
        te_s, te_e = r0 + int(0.80 * span), r1
    else:
        tr_s, tr_e = int(0.02 * clen), int(0.65 * clen)
        va_s, va_e = int(0.66 * clen), int(0.77 * clen)
        te_s, te_e = int(0.78 * clen), int(0.98 * clen)

    return [
        RegionTask("tr", only_c, tr_s, tr_e, f"{only_c}_tr"),
        RegionTask("va", only_c, va_s, va_e, f"{only_c}_va"),
        RegionTask("te", only_c, te_s, te_e, f"{only_c}_te"),
    ]


def _write_manifest(base_dir: Path, kind: str, meta: dict) -> Path:
    """Aggregate per-task `.done.json` summaries into `<base_dir>/manifest.json`."""
    splits: dict[str, list[dict]] = {"tr": [], "va": [], "te": []}
    for sp in ("tr", "va", "te"):
        sp_dir = base_dir / sp
        if sp_dir.exists():
            for p in sorted(sp_dir.glob("*.done.json")):
                splits[sp].append(json.loads(p.read_text()))
    tot_key = "n_het_snps" if kind == "fseq" else "n_molecules"
    size_key = "fseq_mb" if kind == "fseq" else "fmol_mb"
    manifest = {
        **meta,
        "kind": kind,
        "totals_by_split": {
            sp: {
                "n_files": len(recs),
                tot_key: int(sum(r.get(tot_key, 0) for r in recs)),
                "total_mb": round(sum(r.get(size_key, 0.0) for r in recs), 3),
                "total_wall_s": round(sum(r.get("wall_s", 0.0) for r in recs), 2),
            }
            for sp, recs in splits.items()
        },
        "splits": splits,
    }
    mpath = base_dir / "manifest.json"
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest, indent=2) + "\n")
    return mpath


def run_extraction_stage(
    bams: list[Path],
    tasks: list[RegionTask],
    work_dir: Path,
    *,
    mode: str = "both",
    vcf: Path | None = None,
    threads: int = 16,
    bgzf_threads: int = 1,
    chunk_bp: int = 2_000_000,
    win_len: int = 256,
    contrast_len: int = 100,
    min_hp_cov: int = 5,
    min_acc: float = 0.06,
    sm_win_len: int = 512,
    sm_stride_bp: int = 2000,
    sm_max_per_locus: int = 2,
    chrom_filter: str | None = None,
    force: bool = False,
) -> dict:
    """Execute resumable pure-C99 extraction across all scheduled tasks."""
    # Pre-compile shared library once before running any tasks
    load_hts_extractor_lib(compile_if_missing=True)

    fseq_dir = work_dir / "fseq"
    fmol_dir = work_dir / "fmol"
    t_stage = time.perf_counter()
    cand_cache: dict[str, object] = {}

    selected = [t for t in tasks if (chrom_filter is None or t.chrom == chrom_filter or t.tag == chrom_filter)]
    if not selected:
        raise ValueError(f"--chrom-filter={chrom_filter!r} matched 0 tasks (available: {[t.tag for t in tasks]})")

    for task in selected:
        out_fseq = fseq_dir / task.split / f"{task.tag}.fseq"
        done_fseq = fseq_dir / task.split / f"{task.tag}.done.json"
        out_fmol = fmol_dir / task.split / f"{task.tag}.fmol"
        done_fmol = fmol_dir / task.split / f"{task.tag}.done.json"

        need_fseq = (mode in ("allelic", "both")) and (force or not (done_fseq.exists() and out_fseq.exists()))
        need_fmol = (mode in ("single-mol", "both")) and (force or not (done_fmol.exists() and out_fmol.exists()))

        if need_fseq and need_fmol:
            if vcf is not None and task.chrom not in cand_cache:
                cand_cache[task.chrom] = load_candidate_sites(vcf, task.chrom)
            cand = cand_cache.get(task.chrom)
            tmp_fseq = out_fseq.with_suffix(".fseq.tmp")
            tmp_fmol = out_fmol.with_suffix(".fmol.tmp")
            st_e, st_s = extract_region_hts_fused(
                bams, task.chrom, task.start, task.end, tmp_fseq, tmp_fmol,
                threads=threads, bgzf_threads=bgzf_threads, chunk_bp=chunk_bp,
                win_len=win_len, contrast_len=contrast_len, min_hp_cov=min_hp_cov, min_acc=min_acc,
                candidate_sites=cand,
                sm_win_len=sm_win_len, sm_stride_bp=sm_stride_bp, sm_max_per_locus=sm_max_per_locus,
            )
            tmp_fseq.replace(out_fseq)
            tmp_fmol.replace(out_fmol)
            st_e["out_fseq"], st_e["split"], st_e["tag"] = str(out_fseq), task.split, task.tag
            st_s["out_fmol"], st_s["split"], st_s["tag"] = str(out_fmol), task.split, task.tag
            done_fseq.write_text(json.dumps(st_e, indent=2) + "\n")
            done_fmol.write_text(json.dumps(st_s, indent=2) + "\n")
            print(
                f"[fused {task.split}/{task.tag}] {st_e['wall_s']:.2f}s ({st_e['mb_per_s']:.2f} Mb/s, "
                f"{st_e['mod_calls_M_per_s']:.2f}M mods/s) | {st_e['n_het_snps']:,} SNPs ({st_e['fseq_mb']:.2f} MB) + "
                f"{st_s['n_molecules']:,} mols ({st_s['fmol_mb']:.2f} MB)",
                flush=True,
            )
            continue

        if mode in ("allelic", "both"):
            if not need_fseq:
                st = json.loads(done_fseq.read_text())
                print(
                    f"[fseq {task.split}/{task.tag}] CACHED | {st['n_het_snps']:,} SNPs | {st['fseq_mb']:.2f} MB",
                    flush=True,
                )
            else:
                if vcf is not None and task.chrom not in cand_cache:
                    cand_cache[task.chrom] = load_candidate_sites(vcf, task.chrom)
                cand = cand_cache.get(task.chrom)
                tmp_fseq = out_fseq.with_suffix(".fseq.tmp")
                st = extract_region_hts_fseq(
                    bams, task.chrom, task.start, task.end, tmp_fseq,
                    threads=threads, bgzf_threads=bgzf_threads, chunk_bp=chunk_bp,
                    win_len=win_len, contrast_len=contrast_len, min_hp_cov=min_hp_cov, min_acc=min_acc,
                    candidate_sites=cand,
                )
                tmp_fseq.replace(out_fseq)
                st["out_fseq"], st["split"], st["tag"] = str(out_fseq), task.split, task.tag
                done_fseq.write_text(json.dumps(st, indent=2) + "\n")
                print(
                    f"[fseq {task.split}/{task.tag}] {st['wall_s']:.2f}s ({st['mb_per_s']:.2f} Mb/s, "
                    f"{st['mod_calls_M_per_s']:.2f}M mods/s) | {st['n_het_snps']:,} SNPs | {st['fseq_mb']:.2f} MB",
                    flush=True,
                )

        if mode in ("single-mol", "both"):
            if not need_fmol:
                st = json.loads(done_fmol.read_text())
                print(
                    f"[fmol {task.split}/{task.tag}] CACHED | {st['n_molecules']:,} mols | {st['fmol_mb']:.2f} MB",
                    flush=True,
                )
            else:
                tmp_fmol = out_fmol.with_suffix(".fmol.tmp")
                st = extract_single_molecules_hts_fmol(
                    bams, task.chrom, task.start, task.end, tmp_fmol,
                    threads=threads, bgzf_threads=bgzf_threads, chunk_bp=chunk_bp,
                    win_len=sm_win_len, stride_bp=sm_stride_bp, max_per_locus=sm_max_per_locus,
                )
                tmp_fmol.replace(out_fmol)
                st["out_fmol"], st["split"], st["tag"] = str(out_fmol), task.split, task.tag
                done_fmol.write_text(json.dumps(st, indent=2) + "\n")
                print(
                    f"[fmol {task.split}/{task.tag}] {st['wall_s']:.2f}s ({st['mols_per_s']:.0f} mol/s) | "
                    f"{st['n_molecules']:,} mols | {st['fmol_mb']:.2f} MB",
                    flush=True,
                )

    out_manifests = {}
    if mode in ("allelic", "both"):
        mp = _write_manifest(
            fseq_dir,
            "fseq",
            {"win_len": win_len, "contrast_len": contrast_len, "n_bams": len(bams), "vcf": str(vcf) if vcf else None},
        )
        out_manifests["fseq_manifest"] = str(mp)
    if mode in ("single-mol", "both"):
        mp = _write_manifest(
            fmol_dir,
            "fmol",
            {"win_len": sm_win_len, "stride_bp": sm_stride_bp, "max_per_locus": sm_max_per_locus, "n_bams": len(bams)},
        )
        out_manifests["fmol_manifest"] = str(mp)
    out_manifests["extract_wall_s"] = round(time.perf_counter() - t_stage, 2)
    return out_manifests


def build_train_command(
    work_dir: Path,
    *,
    python_exe: str,
    gpus: int,
    threads: int,
    io_workers: int,
    epochs: int,
    epoch_pairs: int,
    batch_size: int,
    lr: float,
    arms: list[str],
    precomp_locus: Path | None,
    arm_dir: Path | None,
    use_compile: bool = False,
    learn_linker_edge: bool = False,
    reset_tf_open: bool = False,
) -> list[str]:
    """Build single-process or multi-GPU `torchrun` DDP command for `train_fiberseq_allelic.py`."""
    script = str(BASE / "train_fiberseq_allelic.py")
    if gpus > 1:
        torchrun_bin = str(Path(python_exe).parent / "torchrun")
        if not Path(torchrun_bin).exists():
            cmd = [python_exe, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpus}", script, "--ddp"]
        else:
            cmd = [torchrun_bin, "--standalone", f"--nproc_per_node={gpus}", script, "--ddp"]
    else:
        cmd = [python_exe, script]

    cmd.extend([
        "--fseq-dir", str(work_dir / "fseq"),
        "--out-dir", str(work_dir / "models" / "allelic"),
        "--out-json", str(work_dir / "models" / "wgs_allelic_results.json"),
        "--threads", str(threads),
        "--io-workers", str(io_workers),
        "--epochs", str(epochs),
        "--epoch-pairs", str(epoch_pairs),
        "--batch-size", str(batch_size),
        "--lr", str(lr),
        "--skip-existing",
    ])
    if precomp_locus is not None:
        cmd.extend(["--precomp-locus", str(precomp_locus)])
    else:
        cmd.extend(["--precomp-locus", str(work_dir / "__no_precomp_locus__.npz")])
    if arm_dir is not None:
        cmd.extend(["--arm-dir", str(arm_dir)])
    else:
        cmd.extend(["--arm-dir", str(work_dir / "__no_warm_start__")])
    if use_compile:
        cmd.append("--compile")
    if learn_linker_edge:
        cmd.append("--learn-linker-edge")
    if reset_tf_open:
        cmd.append("--reset-tf-open")
    if arms:
        cmd.append("--arms")
        cmd.extend(arms)
    return cmd


def generate_slurm_scripts(
    work_dir: Path,
    tasks: list[RegionTask],
    bams: list[Path],
    *,
    python_exe: str,
    mode: str,
    vcf: Path | None,
    extract_cpus: int,
    bgzf_threads: int,
    gpus: int,
    train_cpus: int,
    io_workers: int,
    epochs: int,
    epoch_pairs: int,
    batch_size: int,
    lr: float,
    arms: list[str],
    partition_cpu: str,
    partition_gpu: str,
    slurm_account: str | None,
) -> dict[str, str]:
    """Emit ready-to-submit multi-node SLURM array extraction + multi-GPU DDP training scripts."""
    slurm_dir = work_dir / "slurm"
    logs_dir = slurm_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    # Save BAM list & unique task tags for array indexing
    bam_list_path = slurm_dir / "bams.list"
    bam_list_path.write_text("\n".join(str(p) for p in bams) + "\n")
    tags = list(dict.fromkeys(t.tag for t in tasks))
    tags_path = slurm_dir / "task_tags.list"
    tags_path.write_text("\n".join(tags) + "\n")

    acct_line = f"#SBATCH --account={slurm_account}\n" if slurm_account else ""
    vcf_arg = f" --vcf {shlex.quote(str(vcf))}" if vcf is not None else ""
    runner_script = shlex.quote(str(Path(__file__).resolve()))
    py_q = shlex.quote(python_exe)
    wd_q = shlex.quote(str(work_dir))

    extract_sbatch = f"""#!/bin/bash
#SBATCH --job-name=tfin3d_fseq_ext
#SBATCH --partition={partition_cpu}
{acct_line}#SBATCH --array=0-{max(len(tags) - 1, 0)}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={extract_cpus}
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output={logs_dir}/extract_%A_%a.out
#SBATCH --error={logs_dir}/extract_%A_%a.err

set -euo pipefail
TAG=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" {shlex.quote(str(tags_path))})
echo "[$(date -Iseconds)] Extracting ${{TAG}} on $(hostname) with {extract_cpus} CPUs"
{py_q} {runner_script} \\
  --bam-list {shlex.quote(str(bam_list_path))} \\
  --work-dir {wd_q} \\
  --mode {shlex.quote(mode)} \\
  --stage extract \\
  --chrom-filter "${{TAG}}" \\
  --threads {extract_cpus} \\
  --bgzf-threads {bgzf_threads}{vcf_arg}
"""

    train_cmd = build_train_command(
        work_dir,
        python_exe=python_exe,
        gpus=gpus,
        threads=train_cpus,
        io_workers=io_workers,
        epochs=epochs,
        epoch_pairs=epoch_pairs,
        batch_size=batch_size,
        lr=lr,
        arms=arms,
        precomp_locus=None,
        arm_dir=None,
    )
    train_cmd_str = " \\\n  ".join(shlex.quote(c) for c in train_cmd)

    train_sbatch = f"""#!/bin/bash
#SBATCH --job-name=tfin3d_fseq_ddp
#SBATCH --partition={partition_gpu}
{acct_line}#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={train_cpus}
#SBATCH --gres=gpu:{gpus}
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output={logs_dir}/train_%j.out
#SBATCH --error={logs_dir}/train_%j.err

set -euo pipefail
echo "[$(date -Iseconds)] Launching TFin3D DDP training on $(hostname) ({gpus} GPUs)"
# Refresh aggregated manifest across all extracted chromosome tasks
{py_q} {runner_script} \\
  --bam-list {shlex.quote(str(bam_list_path))} \\
  --work-dir {wd_q} \\
  --mode {shlex.quote(mode)} \\
  --stage manifest-only

{train_cmd_str}
"""

    submit_sh = f"""#!/bin/bash
set -euo pipefail
# Pre-compile pure-C99 htslib extractor once before submitting array jobs
{py_q} -c "import sys; sys.path.insert(0, {shlex.quote(str(BASE))}); from fiberseq_mmap import load_hts_extractor_lib; load_hts_extractor_lib(True)"
JID_EXT=$(sbatch --parsable {shlex.quote(str(slurm_dir / '01_extract_array.sbatch'))})
echo "Submitted extraction array job: ${{JID_EXT}} ({len(tags)} tasks)"
JID_TRN=$(sbatch --parsable --dependency=afterok:${{JID_EXT}} {shlex.quote(str(slurm_dir / '02_train_ddp.sbatch'))})
echo "Submitted DDP training job:     ${{JID_TRN}} (afterok:${{JID_EXT}})"
"""

    p_ext = slurm_dir / "01_extract_array.sbatch"
    p_trn = slurm_dir / "02_train_ddp.sbatch"
    p_sub = slurm_dir / "submit_all.sh"
    p_ext.write_text(extract_sbatch)
    p_trn.write_text(train_sbatch)
    p_sub.write_text(submit_sh)
    p_sub.chmod(0o755)
    return {
        "slurm_dir": str(slurm_dir),
        "extract_sbatch": str(p_ext),
        "train_sbatch": str(p_trn),
        "submit_sh": str(p_sub),
        "n_array_tasks": len(tags),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bam", type=Path, nargs="*", default=None, help="One or more phased Fiber-seq BAM files.")
    ap.add_argument("--bam-list", type=Path, default=None, help="Newline-delimited list of phased BAM paths.")
    ap.add_argument("--vcf", type=Path, default=None, help="Optional phased het-SNP VCF (.vcf/.vcf.gz) or TSV (5-10x faster).")
    ap.add_argument("--work-dir", type=Path, required=True, help="Resumable output directory for .fseq/.fmol/models/slurm.")
    ap.add_argument("--mode", choices=("allelic", "single-mol", "both"), default="both")
    ap.add_argument("--stage", choices=("extract", "train", "all", "manifest-only"), default="all")
    ap.add_argument("--train-chroms", nargs="*", default=None, help="Override Train chromosomes (default chr1..chr18).")
    ap.add_argument("--val-chroms", nargs="*", default=None, help="Override Val chromosomes (default chr19 chr20).")
    ap.add_argument("--test-chroms", nargs="*", default=None, help="Override Test chromosomes (default chr21 chr22).")
    ap.add_argument("--single-chrom-region", type=int, nargs=2, default=None, metavar=("START", "END"),
                    help="Optional [START, END) bp sub-region when running a single-chromosome pilot.")
    ap.add_argument("--chrom-filter", default=None, help="Process only one chromosome/tag (used by SLURM array workers).")
    ap.add_argument("--force", action="store_true", help="Re-extract even if .done.json exists.")

    # Pure-C extraction parameters
    ap.add_argument("--threads", type=int, default=min(os.cpu_count() or 4, 64))
    ap.add_argument("--bgzf-threads", type=int, default=1)
    ap.add_argument("--chunk-mb", type=float, default=2.0)
    ap.add_argument("--win-len", type=int, default=256)
    ap.add_argument("--contrast-len", type=int, default=100)
    ap.add_argument("--min-hp-cov", type=int, default=5)
    ap.add_argument("--min-acc", type=float, default=0.06)
    ap.add_argument("--sm-win-len", type=int, default=512)
    ap.add_argument("--sm-stride-bp", type=int, default=2000)
    ap.add_argument("--sm-max-per-locus", type=int, default=2)

    # Training parameters
    ap.add_argument("--gpus", type=int, default=0, help="Number of GPUs for DDP training (0=auto-detect CUDA, 1=single, >1=torchrun).")
    ap.add_argument("--io-workers", type=int, default=4, help="Producer DataLoader workers per GPU rank.")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--epoch-pairs", type=int, default=65536, help="Allelic SNP pairs/epoch (0=all WGS SNPs per epoch).")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.006)
    ap.add_argument("--arms", nargs="*", default=DEFAULT_WGS_ARMS)
    ap.add_argument("--precomp-locus", type=Path, default=None, help="Optional locus-anchor .npz (omit for pure WGS runs).")
    ap.add_argument("--arm-dir", type=Path, default=None, help="Optional warm-start checkpoint directory.")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile (Inductor C++/Triton fusion) during training.")
    ap.add_argument("--learn-linker-edge", action="store_true", help="Enable learnable symmetric 3D 1KX5 linker-exit modulation.")
    ap.add_argument("--reset-tf-open", action="store_true", help="Zero-init w_tf_open when warm-starting allelic contrast.")

    # SLURM HPC array script generation
    ap.add_argument("--slurm-array", action="store_true", help="Generate SLURM array + DDP scripts under <work-dir>/slurm/ and exit.")
    ap.add_argument("--slurm-partition-cpu", default="cpu")
    ap.add_argument("--slurm-partition-gpu", default="gpu")
    ap.add_argument("--slurm-account", default=None)
    ap.add_argument("--slurm-gpus", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="Print discovered chromosome plan and commands without executing.")
    args = ap.parse_args()

    bams = resolve_bam_list(args.bam, args.bam_list)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    contigs = discover_bam_contigs(bams[0], require_mapped=True)
    tasks = build_region_plan(
        contigs,
        train_chroms=args.train_chroms,
        val_chroms=args.val_chroms,
        test_chroms=args.test_chroms,
        single_chrom_region=tuple(args.single_chrom_region) if args.single_chrom_region else None,
    )

    plan_path = args.work_dir / "wgs_plan.json"
    plan_payload = {
        "n_bams": len(bams),
        "bams": [str(p) for p in bams],
        "n_contigs_discovered": len(contigs),
        "n_tasks": len(tasks),
        "tasks": [asdict(t) for t in tasks],
    }
    plan_path.write_text(json.dumps(plan_payload, indent=2) + "\n")
    print(
        f"TFin3D 1000x WGS Runner | bams={len(bams)} | contigs={len(contigs)} | "
        f"tasks={len(tasks)} (tr={sum(t.split=='tr' for t in tasks)}, "
        f"va={sum(t.split=='va' for t in tasks)}, te={sum(t.split=='te' for t in tasks)}) | "
        f"work_dir={args.work_dir}",
        flush=True,
    )

    if args.slurm_array:
        sl = generate_slurm_scripts(
            args.work_dir,
            tasks,
            bams,
            python_exe=sys.executable,
            mode=args.mode,
            vcf=args.vcf,
            extract_cpus=args.threads,
            bgzf_threads=args.bgzf_threads,
            gpus=args.slurm_gpus,
            train_cpus=max(args.slurm_gpus * args.io_workers + 4, 16),
            io_workers=args.io_workers,
            epochs=args.epochs,
            epoch_pairs=args.epoch_pairs,
            batch_size=args.batch_size,
            lr=args.lr,
            arms=args.arms,
            partition_cpu=args.slurm_partition_cpu,
            partition_gpu=args.slurm_partition_gpu,
            slurm_account=args.slurm_account,
        )
        print(f"Generated SLURM HPC workflow ({sl['n_array_tasks']} array tasks): {sl['submit_sh']}", flush=True)
        return

    if args.stage == "manifest-only":
        if args.mode in ("allelic", "both"):
            _write_manifest(args.work_dir / "fseq", "fseq", {"win_len": args.win_len, "contrast_len": args.contrast_len, "n_bams": len(bams)})
        if args.mode in ("single-mol", "both"):
            _write_manifest(args.work_dir / "fmol", "fmol", {"win_len": args.sm_win_len, "stride_bp": args.sm_stride_bp, "n_bams": len(bams)})
        print("Refreshed manifests.", flush=True)
        return

    if args.gpus == 0:
        try:
            import torch
            eff_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
        except Exception:
            eff_gpus = 1
    else:
        eff_gpus = int(args.gpus)

    train_cmd = build_train_command(
        args.work_dir,
        python_exe=sys.executable,
        gpus=eff_gpus,
        threads=args.threads,
        io_workers=args.io_workers,
        epochs=args.epochs,
        epoch_pairs=args.epoch_pairs,
        batch_size=args.batch_size,
        lr=args.lr,
        arms=args.arms,
        precomp_locus=args.precomp_locus,
        arm_dir=args.arm_dir,
        use_compile=args.compile,
        learn_linker_edge=args.learn_linker_edge,
        reset_tf_open=args.reset_tf_open,
    )

    if args.dry_run:
        print("\n[DRY-RUN] Planned region tasks:", flush=True)
        for t in tasks:
            print(f"  {t.split:2s}  {t.tag:12s}  {t.chrom}:{t.start:,}-{t.end:,} ({(t.end-t.start)/1e6:.2f} Mb)")
        print("\n[DRY-RUN] Training command:", flush=True)
        print("  " + " ".join(shlex.quote(c) for c in train_cmd), flush=True)
        return

    if args.stage in ("extract", "all"):
        run_extraction_stage(
            bams,
            tasks,
            args.work_dir,
            mode=args.mode,
            vcf=args.vcf,
            threads=args.threads,
            bgzf_threads=args.bgzf_threads,
            chunk_bp=int(round(args.chunk_mb * 1_000_000)),
            win_len=args.win_len,
            contrast_len=args.contrast_len,
            min_hp_cov=args.min_hp_cov,
            min_acc=args.min_acc,
            sm_win_len=args.sm_win_len,
            sm_stride_bp=args.sm_stride_bp,
            sm_max_per_locus=args.sm_max_per_locus,
            chrom_filter=args.chrom_filter,
            force=args.force,
        )

    if args.stage in ("train", "all"):
        print("\n[Stage 2] Launching training:\n  " + " ".join(shlex.quote(c) for c in train_cmd), flush=True)
        subprocess.run(train_cmd, check=True)


if __name__ == "__main__":
    main()
