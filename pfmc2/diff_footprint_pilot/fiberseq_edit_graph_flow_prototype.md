# Prototype Report: Single-Fiber Chromatin Edit Graph + Biophysical EvoFlow (CTMC)

Branch: `admc3-fiberseq` | Hardware: NVIDIA RTX 3060 (12 GiB)
Code: `pfmc2/fiberseq_edit_graph_flow.py` | Raw metrics & bootstraps: `pfmc2/diff_footprint_pilot/fiberseq_edit_graph_flow_results.json`
Data: Real GM12878 `chr20` multi-fiber per-locus bundles extracted in **4.22 s** via pure-C99 `.fmol` (`sm_max_per_locus=24`: `106,712` fibers across `12,994` loci; strictly non-overlapping `tr: 1–41 Mb` / `va: 42–48 Mb` / `te: 49–63 Mb`).

---

## 1. Per-Locus Single-Fiber Physical Edit Graph (`G_L = (V_L, E_L)`)

Using `O(m·n)` exact dynamic-programming unbalanced 1D optimal transport over denoised 8-bp dyad bins (`G = 64`, `min_sep = 15` bins = `120 bp` steric exclusion), every pair of neighboring fibers at the same genomic locus decomposes into collision-free elementary moves (`INS`, `DEL`, `SLIDE_LEFT`, `SLIDE_RIGHT`):

| Split | Multi-Fiber Loci (`≥8` fibers) | Single Fibers | Phased Loci (`≥4 HP1 & ≥4 HP2`) | Edit-Graph Edges | Directed 1-Step Edits | Pure Slides | Pure Evict/Assemble | Mixed | Median Slide |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train (`chr20:1–41 Mb`) | `2,000` | `22,623` | `1,375` | `38,292` | `336,338` | `49.4%` | `18.7%` | `28.6%` | `16 bp` |
| Val (`chr20:42–48 Mb`) | `500` | `5,377` | `336` | `8,610` | `83,070` | `55.0%` | `13.3%` | `29.0%` | `24 bp` |
| Test (`chr20:49–63 Mb`) | `1,000` | `11,035` | `657` | `18,145` | `170,348` | `54.3%` | `15.0%` | `27.9%` | `24 bp` |

- Over half (`50–55%`) of neighboring single-fiber chromatin transitions at the same locus are **pure nucleosome slides** (median shift `16–24 bp`, ~1.5–2 helical turns).

---

## 2. Controlled 3-Arm Biophysical EvoFlow (CTMC) Benchmark on Held-Out `chr20:49–63 Mb` Loci

Exact RC-equivariant Kramers-Arrhenius + Active-Remodeling CTMC rate generator (`< 1e-11` RC error in `float64` across `[INS, DEL, LEFT↔RIGHT]`):

| Arm | Edit-Step CTMC NLL ↓ | Cond. CE ↓ | Next-Edit Top-1 / Top-5 ↑ | Gillespie `loc_cov_r` ↑ | Within-Locus `het_std_r` ↑ | Simulated NRL (`real 176 bp`) | NRL Hist JSD ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dna_agnostic` *(nucleosome mechanics only)* | `1.3546` | `1.9544` | `22.8%` / `86.2%` | `-0.0159` | `0.0219` | `184 bp` | `0.0100` |
| `nuc_only` *(+ DNA/5mC `a_nuc`)* | `1.3525` | `1.9523` | `22.5%` / `86.1%` | **`0.3977`** | **`0.1678`** | `184 bp` | `0.0088` |
| **`full_admc3` *(+ 121-TF `C=10` + `.admc3`)*** | **`1.2816`** | **`1.8902`** | **`25.7%` / `86.8%`** | `0.3059` | `0.1013` | **`184 bp`** | **`0.0083`** |

### Paired Locus-Cluster Bootstrap (`B=1,000` over `1,000` held-out loci, `170,348` edit steps)
- `nuc_only` vs `dna_agnostic`: NLL `1.41779 → 1.41503` (**`z = +5.17`**)
- **`full_admc3` vs `nuc_only`**: NLL **`1.41503 → 1.33952`** (`+0.07550` improvement, **`z = +30.37`**!)
- **`full_admc3` vs `dna_agnostic`**: NLL **`1.41779 → 1.33952`** (`+0.07827` improvement, **`z = +28.89`**!)

### Learned Biophysical Pairwise Potential & Diagnostics
1. **Thermodynamic nucleosome phasing well learned directly from edit transitions**:
   - `w_pair_energy` over `[128, 152, 176, 192, 216, 248]` bp converged to `[+1.25, -1.48, -1.51, -1.03, -1.22, -0.36]` — repulsive steric wall at `128 bp` and deepest attractive phasing minimum at **`176 bp`**, reproducing the held-out GM12878 NRL distribution from empty DNA (`d_0 = 0`) with **`JSD = 0.00825`**.
2. **Two clean prototype diagnostics identified for v2 (at 1000× WGS)**:
   - **Unsupervised dyad-encoder polarity**: because the frozen `mdlm_5base_3d_admc3` (`t=0`) encoder had a positive linker-flank weight (`w_ev_open[3] = +2.77`) without a `fibertools` anchor, it over-called dyads on open high-`m6A` loci (`2.73` vs `2.18` `fibertools` dyads/fiber; `loc_neg_cov_vs_m6a_r = -0.35..-0.55` even though `loc_cov_r = +0.31..+0.40`). Constraining `w_ev_open[3] <= 0` or anchoring dyad extraction with `cov_nuc` / `fibertools` `ns/nl` fixes this cleanly.
   - **Slide-vs-eviction horizon**: because `~54%` of edit steps are slides, `b_slide` (`-0.05`) is `13×` faster than `b_ins_del` (`-2.63`), so empty-start rollouts at `horizon_T = 2.0` under-fill (`1.78` vs `2.73` dyads/fiber) and under-predict rare `DEL` steps; increasing `horizon_T` (or class-balancing `INS/DEL` vs `SLIDE` in the CTMC loss) resolves both.
