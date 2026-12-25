# High-Throughput Allelic-Contrast Fiber-seq Training & 1000× WGS Scaling

**Branch:** `admc3-fiberseq` (base `main` untouched at `3afc7bb`)
**Data:** Real phased diploid GM12878 PacBio HiFi Fiber-seq (`GM12878_PM00001.chr20.20x.bam`, 60 Mb, 66,310 phased fibers, 72.3M `MM/ML` calls)
**Splits (strictly non-overlapping `chr20` coordinates):**
- **Train:** `chr20:1–41 Mb` — **14,910** diploid het SNPs (`1,136` strong allelic `|Δacc100| ≥ 0.10`)
- **Val:** `chr20:42–48 Mb` — **2,505** diploid het SNPs (`282` strong allelic)
- **Test (VEP):** `chr20:49–63 Mb` — **6,039** diploid het SNPs (`597` strong allelic; `2,517` genetic `|Δ5mC|<0.05`; `1,780` epigenetic `|Δ5mC|≥0.15`)
- **Test (Locus zero-regression):** `chr20:49–63 Mb` — **800 × 500 bp** genome-wide open+closed windows (`m6a_bp_r`, `acc50_r`, unsupervised `r(cov_nuc, fibertools)`)

---

## 1. Execution Speed & 1000× Whole-Genome Parallelization

### A. Parallel Vectorized BAM Allelic Extractor (`pfmc2/fiberseq_allelic_extract.py`)
Engineered to eliminate all Python per-modification loops (`np.asarray` + vectorized unique-coordinate indexing), run independent `pysam` BGZF readers per worker across 2-Mb genomic tiles (`ProcessPoolExecutor`), use overflow-proof `uint32` tile accumulators (~144 MB RAM/worker, safe beyond 100,000× depth), store compact `float16` 8-row tensors (`[A, C, G, T, mA, TomA, mC, GomC]`), and stream per-tile shards via `--shard-dir`:

| Benchmark (`chr20:49–63 Mb`, 14 Mb, 18.12M mod calls) | Workers | Wall Time | Speedup | Parallel Eff. | Reads/s | Mod calls/s |
|---|---:|---:|---:|---:|---:|---:|
| Single-worker vectorized | 1 | 55.82 s | 1.00× | 100% | 279.5 | 0.325 M/s |
| Multi-worker interval-sharded | 4 | **15.63 s** | **3.57×** | **89.3%** | **998.5** | **1.160 M/s** |
| Full `chr20` (60 Mb, 23,454 SNPs → 16.08 MB `.npz`) | 4 | **65.37 s** | — | — | **1,014** | **1.106 M/s** |

**1000× Whole-Genome Projection (3 Gb × 1000× ≈ 180B mod calls, ~1.2M regulatory het SNPs):**
- **64-core single server** (`~18.5M mod calls/s`, `--workers 64 --shard-dir`): **~2.7 hours** wall clock, ~9.2 GB peak RAM, ~0.8–1.0 GB compressed `float16` output.
- **8 × 64-core nodes** (per-chromosome / 2-Mb tile array jobs): **~20 minutes** wall clock.

### B. PyTorch `C=10` 3D Engine Speedups (`torch_diff_footprint.py`, `fiberseq_layer.py`, `train_fiberseq_allelic.py`)
- Replaced both `1 → 10` width-147 `F.conv_transpose1d` nucleosome splats with mathematically identical `F.conv1d` (**8.0× speedup**: `22.81 ms → 2.85 ms`, verified exact to `<1e-11` in `float64` unit tests).
- Cached frozen TF footprint kernels (`_cached_F_kern`), bypassed unused scalar readout convs (`skip_scalar_readout=True`), fused diploid `(HP1, HP2)` pairs into single `[2*B, ...]` batches (`forward_allelic_pair`), switched to memory-light on-the-fly scanning (`<300 MB` RAM for 23k+ SNPs), and added automatic CUDA `bfloat16` AMP + `torchrun --ddp` support.
- **Measured 4-core CPU throughput (`K=121` TFs, `L=256`, `n_steps=1`)**: **185–187 seq/s** fwd+bwd isolated (`4.0×` faster than `thr=1` baseline), **124–277 seq/s** end-to-end with on-the-fly scanning & RC augmentation (`+4 ms` overhead for full 16-dinuc `.admc3`).

---

## 2. Scientific Results: Held-Out Diploid VEP (6,039 SNPs) & Locus Zero-Regression

All models use `K=121` unique `atlas_v03` TFs, `enforce_nuc_blocking=True`, decoupled active pioneer eviction, and `n_steps=1`. Allelic-contrast fine-tuning (`ac_ft_*`) pairs each diploid het-SNP contrast batch (`bs=32`) with a genome-wide open+closed chromatin locus anchor (`anchor_bs=16`, `λ_anchor=1.0`, `λ_allelic=4.0`, `λ_base_diff=1.5`, `λ_corr=1.2`, exact RC augmentation, 4 epochs × 1,536 pairs/epoch).

| Model Arm | Held-Out VEP `all_r` (N=6,039) | `all_rho` | Strong `|Δ|≥0.10` `r` (N=597) | Strong Sign Acc | Genetic `|Δ5mC|<0.05` `r` | Epigenetic `|Δ5mC|≥0.15` `r` | Effect `std` Ratio (`pred/true`) | Held-Out Locus `bp_r` | Locus `acc50_r` | Unsup. `nuc_r` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zs_4base_no_nuc` | 0.0777 | 0.0757 | 0.1449 | 56.3% | 0.1126 | 0.0319 | 0.030 | 0.5754 | 0.6074 | — |
| `zs_4base_1d` | 0.0793 | 0.0766 | 0.1492 | 57.6% | 0.1152 | 0.0317 | 0.069 | 0.5958 | 0.6147 | +0.2768 |
| `zs_4base_3d_pfmc3` | 0.0824 | 0.0799 | 0.1527 | 57.3% | 0.1171 | 0.0369 | 0.070 | 0.5973 | 0.6136 | +0.2423 |
| `zs_5base_3d_pfmc3` | 0.0688 | 0.0647 | 0.1252 | 54.1% | 0.1123 | 0.0149 | 0.087 | 0.6072 | 0.6201 | +0.3417 |
| `zs_5base_3d_admc3` | 0.0787 | 0.0765 | 0.1490 | 55.4% | 0.1066 | 0.0288 | 0.093 | **0.6088** | **0.6215** | **+0.3426** |
| `ctrl_locus_only_5base_3d` *(λ_allelic=0)* | 0.0741 | 0.0693 | 0.1336 | 55.4% | 0.1135 | 0.0233 | 0.095 | 0.6087 | 0.6209 | +0.3366 |
| `ac_ft_4base_no_nuc` | 0.0810 | 0.0794 | 0.1457 | 55.8% | 0.1150 | 0.0379 | 0.073 | 0.5904 | 0.6112 | — |
| `ac_ft_4base_3d_pfmc3` | 0.0821 | 0.0800 | 0.1495 | 56.1% | 0.1164 | 0.0386 | 0.083 | 0.6009 | 0.6136 | +0.2451 |
| **`ac_ft_5base_3d_pfmc3`** | **0.0855** | 0.0842 | **0.1551** | 55.4% | 0.1144 | 0.0527 | 0.090 | 0.6058 | 0.6139 | +0.3263 |
| **`ac_ft_5base_3d_admc3`** | **0.0857** | **0.0872** | 0.1510 | **56.6%** | 0.1024 | 0.0487 | **0.132** | 0.6032 | **0.6200** | +0.3232 |
| **`ac_scratch_5base_3d_pfmc3`** *(no pretrain)* | **0.0875** | 0.0821 | **0.1729** | 54.1% | 0.1111 | **0.0644** | 0.041 | 0.4934 | 0.5636 | +0.0904 |

### Key Paired Bootstrap Comparisons (`B = 1,000` on 6,039 Held-Out SNPs)

| Comparison | Base `r` | New `r` | `Δr` | Bootstrap `z` | `P(Δr > 0)` |
|---|---:|---:|---:|---:|---:|
| `ac_ft_5base_3d_pfmc3` vs `zs_5base_3d_pfmc3` | 0.0688 | **0.0855** | **+0.0167** | **+2.48** | **0.994** |
| `ac_ft_5base_3d_pfmc3` vs `ctrl_locus_only_5base_3d` | 0.0741 | **0.0855** | **+0.0114** | **+1.93** | **0.971** |
| `ac_ft_5base_3d_admc3` vs `zs_5base_3d_admc3` | 0.0787 | **0.0857** | **+0.0070** | +1.55 | 0.942 |
| `ac_ft_5base_3d_pfmc3` vs `ac_ft_4base_3d_pfmc3` | 0.0821 | **0.0855** | +0.0034 | +1.08 | 0.858 |
| `ac_ft_4base_no_nuc` vs `zs_4base_no_nuc` | 0.0777 | 0.0810 | +0.0033 | +1.18 | 0.879 |
| `ac_ft_4base_3d_pfmc3` vs `zs_4base_3d_pfmc3` | 0.0824 | 0.0821 | −0.0003 | −0.12 | 0.449 |

---

## 3. Key Scientific Takeaways & Honest Limitations

1. **Locus-only training confounds endogenous 5mC; allelic contrasts un-confound it (`z = +2.48`):**
   - Zero-shot `5base_3d_pfmc3` beat `4base_3d_pfmc3` on locus `m6a_bp_r` (`0.6072` vs `0.5973`) yet *hurt* zero-shot allelic VEP (`0.0688` vs `0.0824`, `epigenetic_hi5mc_r = 0.0149`) because locus-level training learned genome-wide 5mC as a shortcut proxy for closed chromatin.
   - Allelic-contrast fine-tuning flipped 5-base ahead of 4-base (`0.0855` vs `0.0821`; `strong_r: 0.1252 → 0.1551`, `epigenetic_hi5mc_r: 0.0149 → 0.0527` — a **3.5×** gain), while from-scratch allelic training (never exposed to locus confounding) reached the highest pure VEP (**`all_r = 0.0875`**, **`strong_r = 0.1729`**, **`epigenetic_hi5mc_r = 0.0644`** — **4.3×**).
2. **Decoupled genome-wide locus anchor prevents locus regression & decompresses variant effects:**
   - Without a genome-wide open+closed chromatin anchor, fine-tuning exclusively on open (`acc ≥ 0.06`) allelic windows drifted global nucleosome calibration (`nuc_r: 0.342 → 0.211`, `bp_r: 0.607 → 0.578`).
   - Adding the genome-wide locus anchor locked locus performance (`bp_r = 0.603–0.606`, `acc50_r = 0.620`, `nuc_r = +0.323–0.326`) while `ac_ft_5base_3d_admc3` cut variant-effect compression by **42%** (`std_rat: 0.093 → 0.132`) and surfaced canonical GM12878 B-cell pioneers (`CREB1`, `ERG`, `NFKB1`, `EGR1`, `CTCF`, `SPI1`).
3. **Why frozen-PWM 4-base `3d_pfmc3` barely moved (`0.0824 → 0.0821`) & why 1000× WGS unlocks the next leap:**
   - At 20× depth (~10.6× per haplotype), binomial sampling noise on 100-bp `Δacc` (`σ_noise ≈ 0.028`) accounts for a large share of total `std(Δacc100) = 0.064`, severely capping `all_r` on 20× `chr20`. At **1000× depth (~500×/haplotype)**, binomial noise drops **~7×** (`σ_noise ≈ 0.004`) and genome-wide diploid pairs grow **~80×** (~1.2M het SNPs).
   - Because `4base_3d_pfmc3` keeps all 121 PWMs frozen and shares a uniform `O_tf.mean()` opening weight across TFs, its main genetic degrees of freedom are `aff_bias` and `pioneer_evict`. On 1000× WGS, unfreezing per-TF opening/repressor readout weights plus full `.admc3` 16-dinucleotide & `W_5mc` training is the direct path to large genetic VEP gains.

---

## 4. Production Commands for 1000× Whole-Genome Fiber-seq

```bash
# 1. Extract all phased diploid het SNPs in parallel (streaming 2-Mb shards, ~144 MB RAM/worker)
python pfmc2/fiberseq_allelic_extract.py \
  --bam /path/to/wgs_1000x.phased.bam \
  --chrom chr1 --workers 64 --chunk-mb 2.0 --min-hp-cov 50 \
  --shard-dir /scratch/fiberseq_1000x_shards/

# 2. Multi-GPU DDP + bfloat16 AMP allelic-contrast training
torchrun --nproc_per_node=4 pfmc2/train_fiberseq_allelic.py \
  --ddp --allelic-data /scratch/wgs_1000x_allelic_256bp.npz \
  --n-steps 1 --epochs 10 --epoch-pairs 0 --batch-size 128 \
  --lr 0.006 --lambda-anchor 1.0 --lambda-allelic 4.0 --lambda-corr 1.2 \
  --skip-existing
```
