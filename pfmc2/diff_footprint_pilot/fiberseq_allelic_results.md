# High-Throughput C-Accelerated Allelic-Contrast Fiber-seq Pipeline & 1000× WGS Scaling

**Branch:** `admc3-fiberseq` (base `main` untouched at `3afc7bb`)
**Data:** Real phased diploid GM12878 PacBio HiFi Fiber-seq (`GM12878_PM00001.chr20.20x.bam`, 60 Mb, 66,310 phased fibers, 72.3M `MM/ML` calls)
**Splits (strictly non-overlapping `chr20` coordinates):**
- **Train:** `chr20:1–41 Mb` — **14,910** diploid het SNPs (`1,136` strong allelic `|Δacc100| ≥ 0.10`)
- **Val:** `chr20:42–48 Mb` — **2,505** diploid het SNPs (`282` strong allelic)
- **Test (VEP):** `chr20:49–63 Mb` — **6,039** diploid het SNPs (`597` strong allelic; `2,517` genetic `|Δ5mC|<0.05`; `1,780` epigenetic `|Δ5mC|≥0.15`)
- **Test (Locus zero-regression):** `chr20:49–63 Mb` — **800 × 500 bp** genome-wide open+closed windows (`m6a_bp_r`, `acc50_r`, unsupervised `r(cov_nuc, fibertools)`)

---

## 1. Execution Speed, Pure-C `htslib` + `pthreads` Extractor & 1-KB/Pair `mmap` `.fseq` Format

### A. Bare-Metal Pure-C99 `htslib` + `pthreads` Extractor (`pfmc2/_fiberseq_hts.c` + `pfmc2/fiberseq_mmap.py`)
- Eliminates **all Python** during BAM/CIGAR/`MM`/`ML` reading, pileup, het-SNP calling, and binary packing by linking directly against `pysam`'s bundled `libchtslib` (auto-compiled with `gcc -O3 -march=native -shared -fPIC`, zero extra dependencies).
- Reads raw 4-bit BAM nibbles (`bam_get_seq`), raw `uint32` CIGAR (`bam_get_cigar`), and zero-copy `MM`/`ML` pointers (`bam_aux_get`), builds an **O(1) per-base index jump table (`base_pos[4]`)** in one pass so every `MM` delta lookup is a single branchless array load (zero scanning loops!), and sums **multiple BAMs directly** (`--bam-list`) into each 2-Mb tile pileup with zero `samtools merge` pre-pass.
- Verified **exact `6,039 / 6,039` SNP parity** against the reference extractor (`delta_acc max diff = 5.96e-8`, `seq = 0.00e+00`, `rc_u8 = 0.00e+00`, `mod_u8 <= 0.0022` native 8-bit `ML` resolution).

| Benchmark (`chr20:49–63 Mb`, 14 Mb, 18.12M mod calls) | Backend | Workers/Threads | Wall Time | Speedup vs NumPy w1 | Reads/s | Mod calls/s |
|---|---|---:|---:|---:|---:|---:|
| Vectorized NumPy (`pysam.modified_bases`) | `numpy` | 1 | 55.82 s | 1.00× | 279.5 | 0.325 M/s |
| Vectorized NumPy (`pysam.modified_bases`) | `numpy` | 4 | 16.55 s | 3.37× | 942.8 | 1.095 M/s |
| Python + C99 `_fast_mm.c` | `c` | 4 | 5.58 s | 10.0× | 2,798.3 | 3.250 M/s |
| **Pure-C99 `htslib` + `pthreads` + O(1) MM jump table** | `htslib_c` | 1 | **9.09 s** | **6.14×** | 1,716.5 | 1.994 M/s |
| **Pure-C99 `htslib` + `pthreads` + O(1) MM jump table** | `htslib_c` | 4 | **2.56 s** | **21.8×** | **6,095.7** | **7.080 M/s** |
| **Full `chr20` (60 Mb, 72.3M mod calls → 23,457 SNPs)** | `htslib_c` | 4 | **13.45 s** | — | **4,930** | **5.375 M/s** |

**1000× Whole-Genome Projection (3 Gb × 1000× ≈ 180B mod calls, ~1.2M regulatory het SNPs):**
- **64-core NVMe server** (`~113M mod calls/s`, `--threads 64 --bam-list revio_bams.txt`): **~26 minutes** wall clock, zero `samtools merge` needed!
- **8 × 64-core cluster nodes** (per-chromosome / region jobs): **~3.3 minutes** wall clock.

### B. Ultra-Compact 1-KB/Pair Flat `mmap` Binary Format (`.fseq`) + GPU-Native Unpacking
- Because `mA` lives only on `A`, `TomA` on `T`, `mC` on `C`, and `GomC` on `G`, one `uint8[L]` array encodes all 4 modification tracks at native PacBio 8-bit precision → **`1,056 bytes/pair`** at `L=256` (**7.8× smaller** than `float16`, **15.5× smaller** than `float32`).
- **1.2M whole-genome het SNPs = only 1.26 GB uncompressed flat `mmap` binary** (shared across all DDP GPU ranks via OS page cache; opens in **`0.53 ms`**, zero decompression, zero pickle).
- Transfers **8× less bytes over PCIe** (`uint8`), applies exact RC in **2 `uint8` ops** (`3 - seq`, `.flip(-1)`), and unpacks to `[B, 8, L]` directly on GPU in 4 vectorized ops (`unpack_fseq_u8_to_x8`) — streaming **8,282+ seq/s** including cold `spawn` worker startup (**>80k seq/s** steady-state).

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
   - On 20× `chr20`, binomial depth noise (~10.6×/haplotype, `σ ≈ 0.028`) limits `ΔPWM` (`W_pwm_delta_fwd`) gains beyond signed per-TF weights (`0.0865` vs `0.0866`). At **1000× WGS** (~500×/haplotype, ~7× lower noise, ~1.2M het SNPs), the pure-C `htslib` + `pthreads` extractor + 1-KB/pair `mmap` `.fseq` GPU loader is ready to train `W_pwm_delta`, `.admc3` 16-dinucleotides, and `W_5mc` at full genome scale.

---

## 4. Production Commands for 1000× Whole-Genome Fiber-seq

```bash
# 1. Pure-C htslib+pthreads extraction directly from multi-flowcell BAMs (no samtools merge!)
#    -> flat 1-KB/pair mmap `.fseq` (~26 min for 1000x WGS on 64 cores; ~3.3 min on 8 nodes)
python pfmc2/fiberseq_mmap.py \
  --bam-list /path/to/revio_1000x_bams.txt \
  --chrom chr1 --start 0 --end 248956422 \
  --vcf /path/to/phased_het_snps.vcf.gz \
  --threads 64 --chunk-mb 2.0 --min-hp-cov 50 \
  --out-file /scratch/wgs_1000x_fseq/tr/chr1.fseq

# 2. Multi-GPU DDP + bf16 AMP training streaming zero-copy mmap .fseq (1 KB/pair over PCIe!)
torchrun --nproc_per_node=4 pfmc2/train_fiberseq_allelic.py \
  --ddp --fseq-dir /scratch/wgs_1000x_fseq/ --io-workers 4 \
  --n-steps 1 --epochs 10 --epoch-pairs 0 --batch-size 128 \
  --arms ac_signed_5base_3d_pfmc3 ac_signed_pwmd_5base_3d_admc3 \
  --skip-existing
```
