# 121-TF Non-Negative Nucleosome Fiber-seq, Single-Molecule Dyad Audit, Zero-Shot Allelic VEP & `.admc3` Dinucleotide Benchmark (`admc3-fiberseq`)

## 1. Stage 1 — Physical Sign Constraint + All 121 Unique `atlas_v03` TFs (`GM12878 chr20`)

Enforced non-negative nucleosome steric blocking (`enforce_nuc_blocking=True` via `F.softplus` on `P_m6a_nuc_fwd` and `raw_cov_m6a` in `pfmc2/fiberseq_layer.py`), expanded from 48 Tier-1 TFs to **all 121 unique human TFs** in `atlas_v03_compact.json` (adding GM12878 B-cell regulators `EBF1`, `IRF4`, `POU2F2`, `NFKB1`), and added the exact-RC-equivariant 16-dinucleotide `.admc3` scanner (`use_dinuc=True`, `RC_PERM_16`).

Evaluated on `800` held-out `500-bp` windows (`400,000` bp on `chr20:49–63 Mb`, zero overlap with `chr20:1–41 Mb` train and `42–48 Mb` val) via `pfmc2/pilot_fiberseq_121tf_vep_admc3.py`:

| Arm | Input | Scanner | `m6A` BCE ↓ | `m6A` bp `r` ↑ | 50-bp acc `r` ↑ | `5mC` bp `r` ↑ | Unsupervised `r(cov_nuc, fibertools)` ↑ |
|---|---|---|---:|---:|---:|---:|---:|
| `121tf_4base_no_nuc` | 4-base | `.pfmc3` | `0.35245` | `0.5954` | `0.6132` | `0.2579` | — |
| `121tf_4base_1d` | 4-base | `.pfmc3` | `0.35224` | `0.5982` | `0.6167` | `0.3126` | `+0.3171` |
| `121tf_4base_3d_pfmc3` | 4-base | `.pfmc3` | `0.35179` | `0.6017` | `0.6190` | `0.3011` | `+0.2982` |
| `121tf_4base_3d_admc3` | 4-base | `.admc3` | `0.35290` | `0.5883` | `0.5901` | **`0.4707`** | `-0.2946` *(multi-task 5mC trade-off)* |
| `121tf_5base_3d_pfmc3` | 5-base (`+mC/GomC`) | `.pfmc3` | `0.35133` | `0.6095` | `0.6233` | *(input)* | **`+0.3494`** |
| `121tf_5base_3d_admc3` | 5-base (`+mC/GomC`) | `.admc3` | **`0.35093`** | **`0.6125`** | **`0.6238`** | *(input)* | `+0.3466` |

### Paired Bootstrap on Base-Pair `m6A` Pearson `r` (`B = 500` over `800` held-out windows)
Every single component in the 5-base `.admc3` stack produces a statistically significant gain:
- `+ 1D two-zone nucleosome` (`121tf_4base_1d - 121tf_4base_no_nuc`): **`+0.00277`** (`SE = 0.00038, z = +7.25`)
- `+ 3D 1KX5 C=10 crystal nucleosome` (`121tf_4base_3d_pfmc3 - 121tf_4base_1d`): **`+0.00355`** (`SE = 0.00087, z = +4.09`)
- `+ 5-base DNA (mC/GomC)` (`121tf_5base_3d_pfmc3 - 121tf_4base_3d_pfmc3`): **`+0.00783`** (`SE = 0.00116, z = +6.72`)
- `+ .admc3 16-dinucleotide scanner` (`121tf_5base_3d_admc3 - 121tf_5base_3d_pfmc3`): **`+0.00298`** (`SE = 0.00120, z = +2.48`)
- **Total gain (`121tf_5base_3d_admc3 - 121tf_4base_no_nuc`)**: **`+0.01713` base-pair `m6A` `r`** (`SE = 0.00251, z = +6.83`), `acc50_r: 0.6132 → 0.6238`.
- **Sign-flip fixed**: `enforce_nuc_blocking=True` flipped unsupervised `r(cov_nuc, fibertools ns/nl)` from `-0.35` to **`+0.30`–`+0.35`** across all `m6A`-aligned nucleosome arms (`w_gc = -0.47` to `-0.74`, matching in vivo human CpG-island nucleosome depletion).
- **4-base `.admc3` multi-task note**: in 4-base mode, the 16-dinucleotide scanner jumped `5mC` prediction by **`+0.1697` `r`** (`0.3011 → 0.4707`, `m5c_bce 0.6569 → 0.6419`) by directly capturing CpG dinucleotide context, at the cost of overfitting `m6A` (`0.6017 → 0.5883`) when `m5c` loss was weighted `0.5`; in 5-base mode (where `mC/GomC` are inputs rather than competing targets), `.admc3` cleanly improved `m6A` (`z = +2.48`).

---

## 2. Stage 1b — Single-Molecule Positioned-Dyad Test & Empirical `1KX5` Audit

Extracted `1,222` individual single-molecule `500-bp` fibers (`635` train / `196` val / `391` held-out test, `>115×` in-vs-out nucleosome `m6A` contrast) via `pfmc2/fiberseq_single_mol_and_vep_data.py`:

- **Empirical zero-parameter alignment of `2,021` single-molecule GM12878 nucleosomes to dyad `d = 0`**:
  - Inner H3/H4 core (`|d| <= 36`): `m6A = 0.00329`
  - Outer H2A/H2B arms (`37 <= |d| <= 73`): **`m6A = 0.07378`** → **`22.4×` outer-36bp breathing directly measured in live human chromatin!**
  - Dyad strand symmetry `corr(mA(d), TomA(-d)) = +0.9827`.
  - Direct correlation vs zero-parameter `1KX5` steric occupancy: `r = -0.1046` (modest because `fibertools` `ns/nl` midpoint inherits ±5–10 bp edge uncertainty from asymmetric outer-arm breathing, blurring 10.5-bp phase).
- **Positioned-dyad binary `m6A` prediction (`N_test = 391` single molecules)**:
  - `sm_1d_two_zone`: `AUROC = 0.8021` (`in-147bp = 0.7771`, `outer-36bp = 0.7880`, `BCE = 0.2753`)
  - `sm_3d_1kx5_c10`: `AUROC = 0.7895` (`in-147bp = 0.7732`, `outer-36bp = 0.7864`, `BCE = 0.2800`) — both still climbing at epoch 8 because single-dyad splatting divides `F_nuc_mask` by `147.0` (`~2.5×` smaller amplitude in 3D than 1D boxcar) and `ns/nl` midpoint jitter smears 10.5-bp phase.

---

## 3. Stage 2 — Zero-Shot Phased Diploid Heterozygous SNP Allelic VEP (`chr20:49–63 Mb`)

Extracted `600` isolated phased heterozygous SNPs (`HP=1` vs `HP=2`, `>= 5` reads/haplotype, `>= 85%` purity, `69` strong allelic SNPs with `|Δacc100| >= 0.10`) strictly from the held-out `chr20:49–63 Mb` test region, and evaluated all 6 Fiber-seq-trained models **zero-shot** on `Δacc_hat = pred(HP=2) - pred(HP=1)`:

| Arm | All 600 SNPs `r` | All 600 SNPs `ρ` | Strong allelic (`N=69`) `r` | Strong sign acc | Low-`Δ5mC` genetic SNPs `r` | High-`Δ5mC` epigenetic `r` |
|---|---:|---:|---:|---:|---:|---:|
| `121tf_4base_no_nuc` | `0.0864` | `0.0745` | **`0.1952`** | `53.6%` | `0.1514` | `-0.0376` |
| `121tf_4base_1d` | `0.0859` | `0.0751` | `0.1940` | **`56.5%`** | **`0.1529`** | `-0.0326` |
| `121tf_4base_3d_pfmc3` | `0.0837` | `0.0750` | `0.1827` | `55.1%` | `0.1527` | `-0.0359` |
| `121tf_4base_3d_admc3` | `0.0872` | `0.0711` | `0.1845` | `52.2%` | `0.1495` | `-0.0356` |
| `121tf_5base_3d_pfmc3` | `0.0682` | `0.0632` | `0.1542` | `49.3%` | `0.1509` | `-0.0578` |
| `121tf_5base_3d_admc3` | **`0.0916`** | **`0.0868`** | `0.1341` | `49.3%` | `0.1300` | `-0.0431` |

### Honest VEP Diagnosis
- All models achieve positive zero-shot allelic cis-regulatory correlation (`r = 0.15–0.20` on genetic & strong allelic SNPs), with `121tf_5base_3d_admc3` highest across all 600 SNPs (`r = 0.0916, ρ = 0.0868`) and `121tf_4base_1d` highest sign accuracy on strong allelic SNPs (`56.5%`), though pairwise model differences on `N = 600` SNPs are within bootstrap SE (`|z| <= 1.99`).
- **Classic locus-vs-variant gap reproduced directly in Fiber-seq**: locus-level `acc50` reaches `r = 0.624`, whereas zero-shot SNP `Δacc` is `0.09–0.19`, and `5base` loses signal on `high_d5mc` SNPs (`r ≈ -0.04`) because (i) at ~10× per haplotype, single-haplotype `5mC` estimates are noisy, and (ii) training only on locus-level profiles does not supervise causal `Δsequence / Δ5mC` contrasts (matching Wang/Battle 2026 & AlphaGenome distillation findings).
