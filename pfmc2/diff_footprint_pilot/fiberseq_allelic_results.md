# High-Throughput C-Accelerated Allelic-Contrast Fiber-seq Pipeline & 1000× WGS Scaling

**Branch:** `admc3-fiberseq` (base `main` untouched at `3afc7bb`)
**Data:** Real phased diploid GM12878 PacBio HiFi Fiber-seq (`GM12878_PM00001.chr20.20x.bam`, 60 Mb, 66,310 phased fibers, 72.3M `MM/ML` calls)
**Splits (strictly non-overlapping `chr20` coordinates):**
- **Train:** `chr20:1–41 Mb` — **14,910** diploid het SNPs (`1,136` strong allelic `|Δacc100| ≥ 0.10`)
- **Val:** `chr20:42–48 Mb` — **2,505** diploid het SNPs (`282` strong allelic)
- **Test (VEP):** `chr20:49–63 Mb` — **6,039** diploid het SNPs (`597` strong allelic; `2,517` genetic `|Δ5mC|<0.05`; `1,780` epigenetic `|Δ5mC|≥0.15`)
- **Test (Locus zero-regression):** `chr20:49–63 Mb` — **800 × 500 bp** genome-wide open+closed windows (`m6a_bp_r`, `acc50_r`, unsupervised `r(cov_nuc, fibertools)`)

---

## 1. Execution Speed, C99 `MM/ML` Kernel & Producer-Consumer 1000× WGS Infra

### A. Pure-C99 `MM/ML` Kernel (`pfmc2/_fast_mm.c`) + Producer-Consumer Sharded BAM Extractor (`pfmc2/fiberseq_allelic_extract.py`)
- `_fast_mm.c` (auto-compiled with `gcc -O3 -march=native -shared -fPIC`) parses BAM sequence, CIGAR, raw `MM` delta strings, and zero-copy `ML` `uint8` buffers directly in L1-resident C loops — eliminating `pysam.modified_bases`'s per-modification Python tuple allocations (~18M tuples per 14 Mb at 20×; ~180B tuples for 1000× WGS).
- Verified **exact `0.00e+00` bit-for-bit parity** against `pysam.modified_bases` across all **6,039** `chr20:49–63 Mb` SNPs and **18.12M** modification calls (`x8_hp1`, `x8_hp2`, `delta_acc100`, `delta_5mc100`, `cov_hp1`, `cov_hp2`).
- Supports `--vcf` / TSV candidate phased-SNP (`0|1`, `1|0`) guided extraction (skipping empty tiles immediately), overflow-proof `uint32` tile accumulators (~144 MB RAM/worker), and an async **producer-consumer shard writer** (`--shard-dir`, `--uncompressed-shards`) so disk I/O never stalls BAM readers.

| Benchmark (`chr20:49–63 Mb`, 14 Mb, 18.12M mod calls) | Backend | Workers | Wall Time | Speedup vs NumPy w1 | Reads/s | Mod calls/s |
|---|---|---:|---:|---:|---:|---:|
| Vectorized NumPy (`pysam.modified_bases`) | `numpy` | 1 | 55.82 s | 1.00× | 279.5 | 0.325 M/s |
| Vectorized NumPy (`pysam.modified_bases`) | `numpy` | 4 | 16.55 s | 3.37× | 942.8 | 1.095 M/s |
| **Compiled C99 `_fast_mm.c`** | `c` | 1 | **16.77 s** | **3.33×** | 930.4 | 1.081 M/s |
| **Compiled C99 `_fast_mm.c`** (merged) | `c` | 4 | **7.48 s** | **7.46×** | 2,085.8 | 2.422 M/s |
| **Compiled C99 `_fast_mm.c` + async shards** (`te` split) | `c` | 4 | **5.58 s** | **10.0×** | **2,798.3** | **3.250 M/s** |
| **Full `chr20` (60 Mb, 23,454 SNPs → 30 streaming shards)** | `c` | 4 | **25.29 s** | — | **2,622** | **2.858 M/s** |

**1000× Whole-Genome Projection (3 Gb × 1000× ≈ 180B mod calls, ~1.2M regulatory het SNPs):**
- **64-core single NVMe server** (`~52M mod calls/s`, `--workers 64 --shard-dir --uncompressed-shards`): **~58 minutes** wall clock (~9.2 GB peak RAM), right at the BGZF decompression ceiling.
- **8 × 64-core cluster nodes** (per-chromosome / 2-Mb tile array jobs): **~7 minutes** wall clock.

### B. Asynchronous Producer-Consumer Streaming Trainer (`fiberseq_shard_loader.py` + `train_fiberseq_allelic.py`)
- **Producer**: `AllelicShardStreamDataset` + PyTorch `DataLoader(num_workers=N, prefetch_factor=4, pin_memory=True, multiprocessing_context="spawn")` partitions shards deterministically across `(ddp_rank, worker_id)`, mixes loci in a rolling buffer, performs exact RC augmentation in CPU worker processes, and fills a bounded pinned-RAM prefetch queue.
- **Consumer**: GPU (`cuda` + `bfloat16` AMP + `torchrun --ddp`) or multi-threaded CPU consumes pre-built fused `[2*B, ...]` pairs (`forward_allelic_pair`) with `8.0×`-faster `F.conv1d` nucleosome splats, cached frozen TF kernels, and `skip_scalar_readout=True` (**185–187 seq/s** isolated / **124–277 seq/s** end-to-end on 4 CPU cores).

---

## 2. Scientific Results: Held-Out Diploid VEP (6,039 SNPs) & Locus Zero-Regression

All models use `K=121` unique `atlas_v03` TFs, `enforce_nuc_blocking=True`, decoupled active pioneer eviction, and `n_steps=1`. Allelic-contrast arms pair each diploid het-SNP batch (`bs=32`) with a genome-wide open+closed chromatin locus anchor (`anchor_bs=16`, `λ_anchor=1.0`, `λ_allelic=4.0`, `λ_base_diff=1.5`, `λ_corr=1.2`, 4 epochs × 1,536 pairs/epoch). New `ac_signed_*` arms add strictly RC-equivariant per-TF signed activator/repressor opening weights (`w_tf_open_m6a [K]`) and optional regularized RC-paired PWM delta (`W_pwm_delta_fwd [K, 4, 21]`), trained end-to-end streaming from the C-extracted shards.

| Model Arm | VEP `all_r` (N=6,039) | `all_rho` | Strong `\|Δ\|≥0.10` `r` (N=597) | Strong Sign Acc | Genetic `\|Δ5mC\|<0.05` `r` | Epigenetic `\|Δ5mC\|≥0.15` `r` | Effect `std` Ratio | Locus `bp_r` | Locus `acc50_r` | Unsup. `nuc_r` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zs_4base_no_nuc` | 0.0777 | 0.0757 | 0.1449 | 56.3% | 0.1126 | 0.0319 | 0.030 | 0.5754 | 0.6074 | — |
| `zs_4base_1d` | 0.0793 | 0.0766 | 0.1492 | 57.6% | 0.1152 | 0.0317 | 0.069 | 0.5958 | 0.6147 | +0.2768 |
| `zs_4base_3d_pfmc3` | 0.0824 | 0.0799 | 0.1527 | 57.3% | 0.1171 | 0.0369 | 0.070 | 0.5973 | 0.6136 | +0.2423 |
| `zs_5base_3d_pfmc3` | 0.0688 | 0.0647 | 0.1252 | 54.1% | 0.1123 | 0.0149 | 0.087 | 0.6072 | 0.6201 | +0.3417 |
| `zs_5base_3d_admc3` | 0.0787 | 0.0765 | 0.1490 | 55.4% | 0.1066 | 0.0288 | 0.093 | **0.6088** | **0.6215** | **+0.3426** |
| `ctrl_locus_only_5base_3d` *(λ_allelic=0)* | 0.0741 | 0.0693 | 0.1336 | 55.4% | 0.1135 | 0.0233 | 0.095 | 0.6087 | 0.6209 | +0.3366 |
| `ac_ft_4base_no_nuc` | 0.0810 | 0.0794 | 0.1457 | 55.8% | 0.1150 | 0.0379 | 0.073 | 0.5904 | 0.6112 | — |
| `ac_ft_4base_3d_pfmc3` | 0.0821 | 0.0800 | 0.1495 | 56.1% | 0.1164 | 0.0386 | 0.083 | 0.6009 | 0.6136 | +0.2451 |
| `ac_ft_5base_3d_pfmc3` | 0.0855 | 0.0842 | 0.1551 | 55.4% | 0.1144 | 0.0527 | 0.090 | 0.6058 | 0.6139 | +0.3263 |
| `ac_ft_5base_3d_admc3` | 0.0857 | 0.0872 | 0.1510 | 56.6% | 0.1024 | 0.0487 | **0.132** | 0.6032 | 0.6200 | +0.3232 |
| `ac_scratch_5base_3d_pfmc3` *(no pretrain)* | 0.0875 | 0.0821 | **0.1729** | 54.1% | 0.1111 | **0.0644** | 0.041 | 0.4934 | 0.5636 | +0.0904 |
| **`ac_signed_4base_3d_pfmc3`** *(signed TF)* | **0.0866** | 0.0837 | 0.1554 | 55.8% | **0.1194** | 0.0427 | 0.080 | 0.5950 | 0.6090 | +0.1964 |
| **`ac_signed_pwmd_4base_3d`** *(signed + ΔPWM)* | 0.0865 | 0.0836 | 0.1559 | **56.6%** | 0.1189 | 0.0425 | 0.078 | 0.5944 | 0.6081 | +0.1879 |
| **`ac_signed_5base_3d_pfmc3`** *(signed TF)* | **0.0952** | **0.0922** | 0.1674 | **56.6%** | 0.1185 | 0.0595 | 0.084 | 0.6032 | 0.6170 | +0.2858 |
| **`ac_signed_pwmd_5base_3d_admc3`** *(signed + ΔPWM + .admc3)* | 0.0870 | 0.0827 | **0.1681** | 56.0% | 0.1169 | 0.0493 | 0.097 | 0.6058 | 0.6183 | +0.3340 |

### Key Paired Bootstrap Comparisons (`B = 1,000` on 6,039 Held-Out SNPs)

| Comparison | Base `r` | New `r` | `Δr` | Bootstrap `z` |
|---|---:|---:|---:|---:|
| **`ac_signed_5base_3d_pfmc3` vs `zs_5base_3d_pfmc3`** | 0.0688 | **0.0952** | **+0.0265** | **+2.53** |
| **`ac_signed_5base_3d_pfmc3` vs unsigned `ac_ft_5base_3d_pfmc3`** | 0.0855 | **0.0952** | **+0.0097** | **+1.96** |
| **`ac_signed_4base_3d_pfmc3` vs unsigned `ac_ft_4base_3d_pfmc3`** | 0.0821 | **0.0866** | **+0.0044** | **+1.99** |
| `ac_ft_5base_3d_pfmc3` vs `zs_5base_3d_pfmc3` | 0.0688 | 0.0855 | +0.0167 | +2.48 |
| `ac_ft_5base_3d_pfmc3` vs `ctrl_locus_only_5base_3d` | 0.0741 | 0.0855 | +0.0114 | +1.93 |
| `ac_signed_pwmd_5base_3d_admc3` vs `ac_ft_5base_3d_admc3` (genetic `\|Δ5mC\|<0.05`, N=2,517) | 0.1024 | **0.1169** | **+0.0146** | +1.62 |

---

## 3. Key Scientific Takeaways

1. **Signed per-TF activator/repressor readout broke the 4-base plateau (`z = +1.99`) and pushed 5-base to `all_r = 0.0952` (`z = +2.53`):**
   - Removing the uniform-sign `O_tf.mean()` constraint boosted **4-base pure DNA** VEP from `0.0821 → 0.0866` (`z = +1.99`, `gen_r = 0.1194`) and **5-base** VEP from `0.0855 → 0.0952` (`z = +1.96`, `+38.4%` over zero-shot `0.0688`, `rho = 0.0922` / `+42.5%`, `strong_r = 0.1674`), while keeping locus accuracy intact (`bp_r = 0.6032`, `acc50_r = 0.6170`).
   - Learned signed weights separated canonical B-cell activators (**`ETS1`, `ERG`, `ETV7`, `EHF`, `SPI1/PU.1`, `FOXO1`, `FOXK1`** positive) from canonical repressors (**`E2F7`, `ETV3`** negative).
2. **Allelic contrasts un-confound locus-level 5mC & preserve locus accuracy via the genome-wide anchor:**
   - Zero-shot `5base` trailed `4base` on allelic SNPs (`0.0688` vs `0.0824`) because locus-only training used 5mC as a shortcut proxy for closed chromatin; allelic-contrast training reversed this cleanly while the genome-wide locus anchor prevented nucleosome drift (`nuc_r = +0.29–0.33`, `bp_r = 0.603–0.606`).
3. **Why 1000× WGS unlocks the next step:**
   - On 20× `chr20`, binomial depth noise (~10.6×/haplotype, `σ ≈ 0.028`) limits `ΔPWM` (`W_pwm_delta_fwd`) gains beyond signed per-TF weights (`0.0865` vs `0.0866`). At **1000× WGS** (~500×/haplotype, ~7× lower noise, ~1.2M het SNPs), the same C99 extractor + streaming shard `DataLoader` + `torchrun` DDP pipeline is ready to train `W_pwm_delta`, `.admc3` 16-dinucleotides, and `W_5mc` at full genome scale.

---

## 4. Production Commands for 1000× Whole-Genome Fiber-seq

```bash
# 1. C-accelerated parallel extraction with optional phased VCF guidance & async shard writer
python pfmc2/fiberseq_allelic_extract.py \
  --bam /path/to/wgs_1000x.phased.bam --chrom chr1 \
  --vcf /path/to/phased_het_snps.vcf.gz \
  --backend c --workers 64 --chunk-mb 2.0 --min-hp-cov 50 \
  --shard-dir /scratch/fiberseq_1000x_shards/ --uncompressed-shards

# 2. Multi-GPU DDP + bf16 AMP training with async producer-consumer shard DataLoader
torchrun --nproc_per_node=4 pfmc2/train_fiberseq_allelic.py \
  --ddp --shard-dir /scratch/fiberseq_1000x_shards/ --io-workers 4 \
  --n-steps 1 --epochs 10 --epoch-pairs 0 --batch-size 128 \
  --arms ac_signed_5base_3d_pfmc3 ac_signed_pwmd_5base_3d_admc3 \
  --skip-existing
```
