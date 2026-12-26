# Controlled End-to-End Ablation Trial: PWM Adaptation vs Generic Boltzmann vs True 3D vs Rank-4 Pair Cooperativity

- **Exact split parity with [results.md](results.md):** `HepG2` & `K562` (`Agarwal et al. 2025`, `rev == 0`, `200 bp` stripped CREs, chromosome-disjoint `fold 10` `N_test = 4,000`, `N_train = 5000`, seeds `[11, 22, 33]`, `K = 36` TFs).
- **What each new control isolates:**
  - `pwm_additive_anchored` (`3,179` params): prior-anchored PWM fine-tuning **with zero 3D layer**.
  - `pwm_boltz_shuffled_3d_anchored` (`3,359` params): prior-anchored PWM + body fine-tuning with **permuted 3D footprints** (generic spatial competition only).
  - `pwm_boltz_v03_anchored` (`3,359` params): true `.pfmc2` v0.3 3D footprints + global synergy scalars.
  - `pwm_boltz_v03_paircoop_anchored` (`rank = 4`): true `.pfmc2` v0.3 + `O(R·L)` RC-invariant symmetric rank-`4` bilinear pair-conditioned cooperativity (`M_opp`, `M_bb`).

## HepG2 (`N_train = 5000`, `fold 10` `N_test = 4,000`, 3-seed mean ± std)

| Model | Params | Pearson `r` | Per-seed `r` | Spearman `ρ` | `R²` | Top-5% RMSE | CatErr `>1` |
|---|---:|---:|---|---:|---:|---:|---:|
| `pwm_additive` | `109` | **`0.5324 ± 0.0027`** | `0.531`, `0.530`, `0.536` | `0.5242` | `+0.2825 ± 0.0021` | `1.512` | `8.6%` |
| `pwm_boltz_v03_frozen` | `119` | **`0.5385 ± 0.0012`** | `0.537`, `0.539`, `0.540` | `0.5278` | `+0.2868 ± 0.0010` | `1.496` | `8.5%` |
| `pwm_boltz_shuffled_3d` | `119` | **`0.5348 ± 0.0003`** | `0.535`, `0.535`, `0.534` | `0.5258` | `+0.2843 ± 0.0017` | `1.479` | `8.4%` |
| `pwm_additive_anchored` | `3,169` | **`0.5839 ± 0.0033`** | `0.584`, `0.580`, `0.588` | `0.5775` | `+0.3383 ± 0.0056` | `1.411` | `7.8%` |
| `pwm_boltz_shuffled_3d_anchored` | `3,359` | **`0.5888 ± 0.0034`** | `0.589`, `0.593`, `0.585` | `0.5809` | `+0.3416 ± 0.0028` | `1.378` | `7.7%` |
| `pwm_boltz_v03_anchored` | `3,359` | **`0.5927 ± 0.0042`** | `0.589`, `0.599`, `0.591` | `0.5834` | `+0.3465 ± 0.0017` | `1.387` | `7.8%` |
| `pwm_boltz_v03_paircoop_anchored` | `3,655` | **`0.5873 ± 0.0019`** | `0.590`, `0.585`, `0.588` | `0.5791` | `+0.3425 ± 0.0026` | `1.406` | `7.8%` |
| `denovo_res_cnn` | `62,833` | **`0.5200 ± 0.0198`** | `0.547`, `0.501`, `0.511` | `0.5137` | `+0.2543 ± 0.0254` | `1.477` | `9.9%` |

**Incremental Pearson `r` decomposition on HepG2 (`N = 5000`):**
- Prior-anchored PWM fine-tuning alone (`pwm_additive_anchored - pwm_additive`): **`+0.0515`**
- Generic Boltzmann competition (`shuffled_3d_anchored - additive_anchored`): **`+0.0049`**
- True TF-specific `.pfmc2` v0.3 geometry (`v03_anchored - shuffled_3d_anchored`): **`+0.0039`**
- Rank-`4` pair-conditioned cooperativity (`paircoop_anchored - v03_anchored`): **`-0.0054`**

### Top Learned Opposite-Strand BB & Opposite-Groove TF Pairs (`HepG2`, `rank = 4`)

- **Seed 11:** `M_bb (+)` `PBX1+PBX1 (+4.107)`, `PBX1+POU2F1 (+3.274)`, `CREB1+PBX1 (+3.154)` | `M_bb (-)` `PBX1+TBX3 (-1.696)`, `PBX1+SOX4 (-1.676)`, `ATF2+PBX1 (-1.543)` | `M_opp (+)` `HNF4A+EBF1 (+0.000)`, `EHF+KLF4 (+0.000)`, `KLF4+SOX4 (+0.000)`
- **Seed 22:** `M_bb (+)` `POU2F1+POU2F1 (+1.189)`, `PBX1+POU2F1 (+0.736)`, `CREB1+POU2F1 (+0.633)` | `M_bb (-)` `POU2F1+TBX3 (-0.302)`, `POU2F1+SOX4 (-0.219)`, `YY1+POU2F1 (-0.200)` | `M_opp (+)` `GATA2+GATA2 (+7.526)`, `SOX4+SOX4 (+4.505)`, `GATA2+KLF4 (+4.047)`
- **Seed 33:** `M_bb (+)` `CEBPB+CEBPB (+0.000)`, `CEBPB+POU2F1 (+0.000)`, `POU2F1+POU2F1 (+0.000)` | `M_bb (-)` `CEBPB+CTCF (-0.000)`, `CEBPB+IRF4 (-0.000)`, `CTCF+POU2F1 (-0.000)` | `M_opp (+)` `PBX1+PBX1 (+6.814)`, `CREB1+PBX1 (+4.654)`, `GATA2+GATA2 (+4.043)`

## K562 (`N_train = 5000`, `fold 10` `N_test = 4,000`, 3-seed mean ± std)

| Model | Params | Pearson `r` | Per-seed `r` | Spearman `ρ` | `R²` | Top-5% RMSE | CatErr `>1` |
|---|---:|---:|---|---:|---:|---:|---:|
| `pwm_additive` | `109` | **`0.4915 ± 0.0060`** | `0.483`, `0.495`, `0.496` | `0.4116` | `+0.2379 ± 0.0049` | `0.924` | `2.8%` |
| `pwm_boltz_v03_frozen` | `119` | **`0.5004 ± 0.0065`** | `0.491`, `0.503`, `0.507` | `0.4219` | `+0.2471 ± 0.0046` | `0.910` | `2.8%` |
| `pwm_boltz_shuffled_3d` | `119` | **`0.4965 ± 0.0093`** | `0.483`, `0.503`, `0.503` | `0.4183` | `+0.2396 ± 0.0142` | `0.901` | `2.7%` |
| `pwm_additive_anchored` | `3,169` | **`0.5988 ± 0.0061`** | `0.600`, `0.591`, `0.606` | `0.5138` | `+0.3513 ± 0.0080` | `0.818` | `2.0%` |
| `pwm_boltz_shuffled_3d_anchored` | `3,359` | **`0.6029 ± 0.0110`** | `0.588`, `0.609`, `0.613` | `0.5171` | `+0.3507 ± 0.0174` | `0.782` | `1.8%` |
| `pwm_boltz_v03_anchored` | `3,359` | **`0.6071 ± 0.0065`** | `0.605`, `0.601`, `0.616` | `0.5184` | `+0.3586 ± 0.0110` | `0.806` | `1.9%` |
| `pwm_boltz_v03_paircoop_anchored` | `3,655` | **`0.6054 ± 0.0047`** | `0.605`, `0.600`, `0.612` | `0.5176` | `+0.3572 ± 0.0095` | `0.809` | `2.0%` |
| `denovo_res_cnn` | `62,833` | **`0.5834 ± 0.0117`** | `0.588`, `0.567`, `0.595` | `0.5056` | `+0.3091 ± 0.0179` | `0.738` | `1.9%` |

**Incremental Pearson `r` decomposition on K562 (`N = 5000`):**
- Prior-anchored PWM fine-tuning alone (`pwm_additive_anchored - pwm_additive`): **`+0.1073`**
- Generic Boltzmann competition (`shuffled_3d_anchored - additive_anchored`): **`+0.0041`**
- True TF-specific `.pfmc2` v0.3 geometry (`v03_anchored - shuffled_3d_anchored`): **`+0.0042`**
- Rank-`4` pair-conditioned cooperativity (`paircoop_anchored - v03_anchored`): **`-0.0017`**

### Top Learned Opposite-Strand BB & Opposite-Groove TF Pairs (`K562`, `rank = 4`)

- **Seed 11:** `M_bb (+)` `ELF3+PBX1 (+0.000)`, `FLI1+KLF4 (+0.000)`, `ELK1+IRF4 (+0.000)` | `M_bb (-)` `PBX1+PBX1 (-0.000)`, `FLI1+FLI1 (-0.000)`, `PBX1+POU5F1 (-0.000)` | `M_opp (+)` `SPI1+SPI1 (+0.000)`, `SPI1+POU5F1 (+0.000)`, `YY1+YY1 (+0.000)`
- **Seed 22:** `M_bb (+)` `CEBPB+PBX1 (+0.000)`, `CEBPB+CEBPB (+0.000)`, `PBX1+PBX1 (+0.000)` | `M_bb (-)` `ETS1+EGR1 (-0.000)`, `ATF2+ETS1 (-0.000)`, `ELK1+POU2F1 (-0.000)` | `M_opp (+)` `JUN+ETS1 (+0.000)`, `ERG+FLI1 (+0.000)`, `ATF2+ETS1 (+0.000)`
- **Seed 33:** `M_bb (+)` `POU2F1+POU2F1 (+0.033)`, `CREB1+POU2F1 (+0.002)`, `KLF4+POU2F1 (+0.001)` | `M_bb (-)` `SPI1+POU2F1 (-0.004)`, `PBX1+POU2F1 (-0.003)`, `FOXK1+POU2F1 (-0.002)` | `M_opp (+)` `SOX4+SOX4 (+5.382)`, `FOXK1+SOX4 (+3.511)`, `PBX1+SOX4 (+3.071)`

## Key Takeaways from the Controlled Ablation Trial
1. **Most of the frozen -> anchored leap comes from prior-anchored PWM fine-tuning (`+0.0515` HepG2, `+0.1073` K562):** `pwm_additive_anchored` (`3,169` params) alone already surpasses `denovo_res_cnn` (`62,833` params) on both cell types (`0.5839` vs `0.5200` HepG2; `0.5988` vs `0.5834` K562).
2. **True `.pfmc2` v0.3 3D Boltzmann competition adds a clean, reproducible `+0.0085` on top of `pwm_additive_anchored` (`6/6` seeds across both cell types):**
   - HepG2: **`+0.0088`** (`0.5839 -> 0.5927`, `R² +0.0082`, **3/3 seeds**), splitting into **`+0.0049`** generic Boltzmann competition + **`+0.0039`** true TF-specific 3D footprint geometry (**3/3 seeds** over `shuffled_3d_anchored`).
   - K562: **`+0.0083`** (`0.5988 -> 0.6071`, `R² +0.0073`, **3/3 seeds**), splitting into **`+0.0041`** generic Boltzmann competition + **`+0.0042`** true TF-specific 3D footprint geometry (**2/3 seeds**, cutting seed std from `±0.0110` to `±0.0065`).
3. **Negative finding at `N = 5,000` for rank-4 bilinear pair cooperativity (`pair_coop_rank=4`):** Although mathematically exact (`< 1e-12` RC invariance) and beating `pwm_additive_anchored` on `6/6` seeds, `pwm_boltz_v03_paircoop_anchored` trails `pwm_boltz_v03_anchored` slightly (`-0.0054` HepG2, `-0.0017` K562) because `+296` pair-interaction parameters are underdetermined on `5,000` random genomic CREs (collapsing near zero on 2/3 K562 seeds). Pair-specific 3D cooperativity should be tested on full GPU scale (`~98k–157k` CREs) or dense composite-site datasets / CAP-SELEX multi-task training.

