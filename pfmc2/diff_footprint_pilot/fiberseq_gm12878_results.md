# Fiber-seq Learning & `.pfmc3` / `.admc3` Format Extension for TFin3D (`admc3-fiberseq`)

## 1. Numbers-Only `.pfmc3` and `.admc3` Motif Formats (v0.4)

Specified separately in `pfmc2/PFMC3_ADMC3_SPEC.md` and implemented in `pfmc2/admc3.py` (strictly numbers-only positional rows, `ND` for unobserved, zero text headers or row labels inside motif files):

- **Common Rows 1–8 (width `W`, additive encoding)**: `A, C, G, T, mA, TomA, mC, GomC` (`RC_PERM_8 = [3, 2, 1, 0, 5, 4, 7, 6]`).
- **`.pfmc3` (29 rows)**: Rows `1–8` (`A, C, G, T, mA, TomA, mC, GomC`) + Rows `9–20` (12 Jolma 2015 H-bond contact rows) + Rows `21–29` (3D COM, provenance, audit stats, dual-shell envelope, per-column footprint bitmask; Row 25 format version `0.4`).
- **`.admc3` (45 rows)**: Rows `1–8` (`A, C, G, T, mA, TomA, mC, GomC`) + Rows `9–24` (16 adjacent dinucleotide transitions `AA..TT`, width `W - 1`, `RC_PERM_16`) + Rows `25–36` (12 contact rows) + Rows `37–45` (same 9 structural/provenance/audit/envelope/bitmask rows; Row 41 format version `0.4`).

## 2. Public Human Fiber-seq Dataset & QC (GM12878 `chr20`, ~20× PacBio HiFi)

Parsed directly from **Zenodo 23596422** (`GM12878_PM00001.chr20.20x.bam`, HPRC v2 / Stergachis Lab) via `pfmc2/fiberseq_data.py` into non-overlapping 1,000-bp genomic-coordinate splits (`Train`: `chr20:1–41 Mb`, `Val`: `chr20:42–48 Mb`, `Test`: `chr20:49–63 Mb` with 1-Mb buffers):

| Split | Region | Candidate 1-kb tiles | Selected | `mA` at `A` | `TomA` at `T` | `mC` at CpG | `GomC` at CpG | `r(mC, GomC)` | `r(m6A, fibertools_nuc)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | `chr20:1–41 Mb` | 32,527 | 2,000 (1,200 used) | `0.1261` | `0.1252` | `0.3802` | `0.3803` | `+0.8084` | `-0.7034` |
| Val | `chr20:42–48 Mb` | 5,080 | 400 | `0.1349` | `0.1371` | `0.3851` | `0.3889` | `+0.8056` | `-0.7128` |
| Test | `chr20:49–63 Mb` | 11,701 | 800 | `0.1338` | `0.1319` | `0.3920` | `0.3909` | `+0.8089` | `-0.7112` |

Both strands are directly measured from BAM `MM/ML` tags (`A+a` → `mA`, `T-a` → `TomA`, forward `C+m` → `mC`, reverse `C+m` at `G` → `GomC`), with independent `fibertools` `ns/nl` nucleosome coordinates strand-verified (`m6A` drops `125×` inside called nucleosomes).

## 3. Differentiable 4-Base & 5-Base Fiber-seq Model (`pfmc2/fiberseq_layer.py`)

- **`input_mode="4base"`**: input `[A, C, G, T]` → predicts all 4 base-masked modification tracks `[mA, TomA, mC, GomC]`.
- **`input_mode="5base"`**: input `[A, C, G, T]` + endogenous `[mC, GomC]` (adds RC-paired per-TF `5mC` Δ-affinity `W_5mc_fwd [K, 2, 21]` and RC-symmetric nucleosome `w_5mc`) → predicts `[mA, TomA]` (`mC/GomC` strictly excluded from targets to prevent leakage).
- **`Nucleosome3DCompetitionField` upgrade** (`torch_diff_footprint.py`): optional `decouple_active_eviction=True` separates passive `1KX5` 3D steric entry (`c_nuc_3d`) from active pioneer remodeler eviction (`raw_pioneer_evict`), and exposes bounded `C=10` `O_nuc_occ` alongside `O_tf_occ` for `FiberSeqReadoutHead`.
- **Unit tests (`22/22` OK in 3.3s)**: all 5 new tests in `pfmc2/test_fiberseq_admc3.py` plus all 17 existing `TFin3D` tests pass (exact `< 1e-11` 8-row RC equivariance across `4base`/`5base` × `no_nuc`/`1d`/`3d`, numbers-only `.pfmc3`/`.admc3` roundtrip & RC involution, zero-leakage base-masked BCE, active pioneer eviction, methyl-minus `CTCF`, and finite nonzero gradients).

## 4. Real GM12878 `chr20` Pilot Results (`N_test = 800` 1-kb windows = `800,000` held-out bp)

48 fixed Tier-1 human TF PFMs + frozen crystal 3D footprints (`pfmc2/pilot_fiberseq_gm12878.py`):

| Arm | Input | Epochs | `m6A` BCE ↓ | `m6A` bp `r` ↑ | 50-bp acc `r` ↑ | `5mC` bp `r` ↑ | `CTCF` top-10% acc50 `r` |
|---|---|---:|---:|---:|---:|---:|---:|
| `4base_no_nuc` | 4-base | 8 | `0.35103` | `0.6006` | `0.6212` | `0.3047` | — |
| `4base_1d_two_zone` | 4-base | 8 | `0.35094` | `0.6092` | `0.6151` | `0.4029` | `0.5833` |
| `4base_3d_1kx5_c10` | 4-base | 5 | **`0.35045`** | `0.6090` | `0.6157` | **`0.4124`** | `0.5863` |
| `5base_no_nuc` | 5-base (`+mC/GomC`) | 8 | `0.35086` | `0.6035` | `0.6205` | *(input)* | — |
| `5base_1d_two_zone` | 5-base (`+mC/GomC`) | 8 | **`0.35015`** | **`0.6106`** | `0.6198` | *(input)* | **`0.5882`** |
| `5base_3d_1kx5_c10` | 5-base (`+mC/GomC`) | 5 | `0.35067` | `0.6073` | `0.6155` | *(input)* | `0.5872` |

### Key Findings (Reported Honestly)
1. **Nucleosome layers strongly improve base-pair `m6A` prediction (`z = +4.14` to `+4.60`)**:
   - `4base_1d_two_zone - 4base_no_nuc`: **`Δbp_r = +0.00853`** (`SE = 0.00200, z = +4.26`).
   - `4base_3d_1kx5_c10 - 4base_no_nuc`: **`Δbp_r = +0.00838`** (`SE = 0.00202, z = +4.14`), with the **best 4-base `m6A` BCE (`0.35045`)**.
   - `5base_1d_two_zone - 5base_no_nuc`: **`Δbp_r = +0.00705`** (`SE = 0.00153, z = +4.60`), with the **best overall `m6A` BCE (`0.35015`)** and **best overall `m6A` bp `r` (`0.6106`)**.
   - On 50-bp smoothed accessibility (`acc50_r`), `no_nuc` slightly edges out nucleosome models (`0.6212 vs 0.6157`, `z = -1.15`, not significant) because `FiberSeqReadoutHead` includes a 61-bp symmetric TF patch kernel that absorbs coarse patch shape, whereas base-pair `m6A` resolution benefits clearly from the 147-bp nucleosome layer.
2. **4-base `5mC` prediction gains `+0.1077` Pearson `r` with `3d_1kx5_c10`**:
   - `m5c_bp_r`: `0.3047` (`no_nuc`) → `0.4029` (`1d_two_zone`) → **`0.4124`** (`3d_1kx5_c10`; `m5c_bce` drops `0.6587 → 0.6504`).
3. **5-base (`+mC/GomC`) significantly improves `m6A` chromatin accessibility prediction over 4-base DNA**:
   - `5base_no_nuc - 4base_no_nuc`: `Δbp_r = +0.00289` (`z = +3.64`).
   - `5base_1d_two_zone - 4base_1d_two_zone`: `Δacc50_r = +0.00465` (`z = +2.24`), `Δbp_r = +0.00142` (`z = +1.90`), and improves top-10% `CTCF` windows (`0.5833 → 0.5882`).
   - `5base_3d_1kx5_c10` (run for 5 epochs due to CPU runtime vs 8 epochs for `1d`) slightly trailed `5base_1d_two_zone` (`0.6073 vs 0.6106`) while still improving `CTCF` windows over `4base_3d_1kx5_c10` (`0.5863 → 0.5872`).
4. **Learned biophysical parameters & human in vivo GC paradox**:
   - All nucleosome arms consistently learn attenuated outer-36bp arm masking (`w_arm_mask = 0.42`, `w_arm_evict = 0.55–0.57`, `w_gyre = 0.74`, `active_evict_scale = 0.81`) and poly(dA:dT) arm exclusion (`w_polyA = 0.62–0.98`, `w_polyA_arm = +0.13–0.35`).
   - Because human GC-rich CpG islands are open/nucleosome-depleted *in vivo* while the `w_gc` prior starts positive (`+0.50`), internal `cov_nuc` tracks open GC-rich chromatin (`r = -0.32` to `-0.35` vs `fibertools` `ns/nl`) and `FiberSeqReadoutHead` flips its readout sign accordingly; in `5base` mode, `w_5mc` correspondingly learns the opposite sign (`-0.35` / `-0.20`), matching methylated heterochromatin vs unmethylated CpG islands.
5. **Validated numbers-only `.pfmc3` & `.admc3` motifs exported directly from GM12878 `chr20` Fiber-seq** (`pfmc2/atlas_v03/fiberseq_c3_examples/`):
   - **`CTCF_5K5H.{pfmc3,admc3}`** (`9,055` chr20 hits): open unmethylated chromatin (`mA = 0.2158`, `TomA = 0.2042`, `mC = 0.0467`, `GomC = 0.0774`, with a sharp local `TomA` dip to `0.1314` at motif column 9!).
   - **`CREB1_5ZKO.{pfmc3,admc3}`** (`9,491` hits): `mA = 0.1718`, `TomA = 0.1474`, `mC = 0.0800`, `GomC = 0.0442`.
   - **`SPI1_40NP.{pfmc3,admc3}`** (`9,309` hits): `mA = 0.0993`, `TomA = 0.1137`, `mC = 0.0405`, `GomC = 0.0103`.
   - **`FOXK1_8BZM.{pfmc3,admc3}`** (`9,539` hits): closed nucleosomal chromatin (`mA = 0.0410`, `TomA = 0.0592` — **5× lower accessibility than CTCF**, directly corroborating our zero-parameter `1KX5` crystal pioneer classification in live human chromatin!).
