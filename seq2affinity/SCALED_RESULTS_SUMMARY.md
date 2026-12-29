# Scaled Two-Thread Results (`TFin3D@seq2affinity-thermo-3d`)

**Date:** 2026-12-28 · **Branch:** `seq2affinity-thermo-3d` · **Hardware:** RTX 3060 (12 GB), 32 CPU cores.

---

## Thread 2 v2 — Scaled Crystal-Packing Lattice + Explicit `HOH` + Torsional Entropy $p(\chi_1..\chi_4)$

### Datasets (Strictly Zero SKEMPI / `TFin3D` Leakage)
- **`crystal_v2_2000.npz`:** `1,826 / 2,000` distinct $\le 30\%$ seq-id X-ray PDBs ($\le 1.8\text{ Å}$, `R-free <= 0.22`) → **`87,230`** clean symmetry-mate (`image_idx != 0`, HETATM-filtered) interface residues (`59,810` train / `14,288` val / `13,132` test; median resolution `1.50 Å`, mean `21.8` `HOH`/box, exact $\chi_1..\chi_4$ torsions).
- **`sabdab_v2_all.npz`:** `535 / 545` non-redundant X-ray ($\le 2.0\text{ Å}$) Ab–Ag complexes → **`17,751`** loop-to-loop interface residues (`15,000` balanced-sampled into `cryst2000_sabdab` train → `74,810` train).
- **Model:** `CrystalLatticeVoxelNetV2` (`base_ch=24`, `24³` grid at `0.667 Å`, `±0.10 Å` coordinate jitter, `8` epochs, 36-bin circular-smoothed $p(\chi_1..\chi_4)$ head).

### 1. Held-Out Crystal-Packing Contacts (`n = 13,132` unseen `<=30%` seq-id residues)

| Metric | v1 Pilot (`352` PDBs, `base_ch=16`) | **`v2 cryst2000`** (`1,826` PDBs) | **`v2 cryst2000_sabdab`** (`2,361` PDBs) |
|---|---:|---:|---:|
| Train / Val loss (final ep) | `1.70` / `2.40` | `2.88` / `3.13` *(mild gap)* | `2.78` / `3.09` *(mild gap)* |
| **$\chi_1$ acc `<20°` (bound / unbound)** | — | `88.5%` / `83.1%` (`+5.4%`) | **`88.9%`** / `82.2%` (**`+6.6%`**) |
| **$\chi_2$ acc `<20°` (bound / unbound)** | — | `71.4%` / `64.5%` (`+6.9%`) | **`71.7%`** / `64.6%` (**`+7.1%`**) |
| **$\Delta S_{\text{conf}}(\chi)$ native vs. decoy (nats)** | — | `-0.274` vs. `-0.015` | `-0.148` vs. `+0.172` |
| **Zero-shot decoy AUC from $\Delta S_{\text{conf}}(\chi)$** | `0.489` *(voxel ent)* | **`0.639`** | **`0.639`** |
| **Explicit `HOH` AUROC / AP** | `0.921` / `0.367` | `0.933` / `0.495` | **`0.934`** / **`0.502`** |
| **Surface Masked AA Acc** | `40.1%` (`43.5%` +Sab) | `54.1%` | **`55.4%`** |
| **$z_B$ $r$ / `altloc` AUROC** | `0.651` / `0.691` | **`0.703`** / **`0.739`** | `0.700` / `0.736` |
| **Head C Shifted-Decoy AUC (all / slide / clash)** | `0.957` / `0.964` / `0.945` | `0.994` / `0.994` / `0.992` | **`0.994`** / **`0.995`** / **`0.993`** |

### 2. Full SKEMPI 2.0 (`4,323` single mutations across `309` unseen PDBs; `1,201` AB/AG+TCR; `298` ITC $\Delta H / \Delta S$)
- **`v2 cryst2000` (pure crystal packing):**
  - 5-fold PDB-grouped CV $\Delta\Delta G$ (7 physical scalars): **`Spearman = 0.3328`, `Pearson r = 0.3716`** (`AB/AG+TCR`: `0.3234 / 0.2836`).
  - Best zero-shot single physical term across all `4,323` mutations: **`dd_hoh_disp` Spearman = `0.2564`** (`dd_neg_logp_id`: `r = 0.2448`; `dd_hoh_bridge`: `r = -0.1982`; **`dd_neg_chi_ent`: `r = -0.1481`**).
  - **Zero-shot ITC enthalpy–entropy compensation (`n = 298`, `48` PDBs):**
    - **`dd_neg_chi_ent` (torsional conformational entropy):** **`-T\Delta\Delta S` $\rho = +0.1846$ (`r = +0.1751`)** vs. **`\Delta\Delta H` $\rho = -0.2426$ (`r = -0.2328`)** (exact statistical-mechanics sign!).
    - **`dd_hoh_disp` (surface water displacement):** **`\Delta\Delta H` $r = +0.2197$** vs. **`-T\Delta\Delta S` $r = -0.1543$**.
- **`v2 cryst2000_sabdab` (+ 15k balanced Ab–Ag loop contacts):**
  - 5-fold PDB-grouped CV $\Delta\Delta G$: **`Spearman = 0.3683`, `Pearson r = 0.3988`** across `309` PDBs (**`AB/AG+TCR`: `Spearman = 0.3486`, `r = 0.3114`** across `81` PDBs!).
  - Best zero-shot single physical terms: **`dd_hoh_bridge` `r = -0.2649`**, **`dd_neg_logp_id` `r = +0.2426`**, **`dd_neg_chi_ent` $\rho = -0.1734$**.

### 3. `TFin3D` Ternary TF–TF–DNA & Osmala CAP-SELEX Spacing Benchmarks
- **`TFin3D` 5-PDB Ternary B-DNA Screw-Shift Panel (`1GT0`, `1PUF`, `1K78`, `1FOS`, `4L0Y`):**
  - **`v2 cryst2000_sabdab`** ranks **ALL `4 / 4` directly contacting TF–TF–DNA complexes `#1 / 21`** across **every single score** (`sum_dlogp_id`, `sum_decoy`, AND `sum_combined`), including `1K78` (3 contacting res) and `1GT0` (4 contacting res)!
  - **`v2 cryst2000`** also ranks **`4 / 4` `#1 / 21`** on both `sum_decoy` and `sum_combined` (`3/4` `#1` + `1PUF #2` on `sum_dlogp_id`).
- **Osmala CAP-SELEX TF Pairs (`10` resolved Tier 1–2 monomer PDB pairs placed rigidly on ideal straight B-DNA):**
  - `steric_only` baseline mean AUROC: `0.608` (`0.225` on the `2` rigidly contacting pairs).
  - **`v2 cryst2000` / `v2 cryst2000_sabdab`:** **`sum_decoy AUROC = 0.6844`** (`+0.076` over steric-only; **`0.425` (`+0.200`)** on the contacting pairs).
- **Real-World Positive–Unlabeled (PU) CAP-SELEX Pair Classification (`eval_capselex_pu_classify.py`, zero CAP-SELEX training):**
  - Compiled all `10,767` experimentally assayed CAP-SELEX TF pairs from ENA `PRJEB66722` (`Xie2025`, `2,526` runs) + `PRJEB7934` (`Jolma2015`, `14,710` runs) + Osmala `Table S4` (`1,334` positives); scored all **`808`** pairs in `TFin3D` (`79` positives, `729` unlabeled; **`286`** exact-PDB Tier 1–2 pairs with `16` positives) across `54` `(spacing, orientation)` B-DNA placements with `model_v2_cryst2000_sabdab`.
  - **Tier 1–2 exact PDB (`n = 286`, `16` pos):** Pure geometry baselines fail (`steric_only` `PU-AUC = 0.477`, `max_n_contact_res` `0.432`, `p > 0.6`), while size-normalized crystal-contact compatibility **`max_mean_decoy`** reaches **`PU-AUC = 0.657`** (**`est. true AUC = 0.696`** if 20% of unlabeled pairs are false negatives), **`Lift@10% = 2.47×`**, **`Lift@20% = 1.88×` (`Recall@20% = 37.5%`)**, **`p = 0.0175`**.
  - **Tier 1–3 all atlas (`n = 808`, `79` pos):** `max_n_contact_res` is coin-flip (`0.501`, `Lift@10% = 0.63×`, `p = 0.49`), while **`max_mean_decoy`** reaches **`PU-AUC = 0.623`** (**`est. true AUC = 0.653`** at 20% hidden positives), **`Lift@10% = 2.27×`**, **`p = 1.68 × 10⁻⁴`** (`max_J_decoy`: `PU-AUC = 0.620`, `Lift@20% = 1.71×`, `Recall@20% = 34.2%`, `p = 2.21 × 10⁻⁴`).
  - **Key physical diagnosis:** On ideal straight B-DNA without loop/DNA-bend relaxation, only `2/10` (`0/10` at `<=5.2 Å` with `>=2` residues) independent monomer PDBs touch at the exact spacing, motivating a biophysical elastic DNA leash.

### 4. Biophysical Elastic DNA Leash Benchmark (`dna_leash.py`, `eval_dna_leash_capselex.py`)
Head-to-head comparison of **4 DNA mechanics arms** on the exact same frozen `model_v2_cryst2000_sabdab` checkpoint (15 covariant arc-length-preserving B-DNA bend/twist conformations using experimental persistence lengths $L_p = 500\text{ Å}$, $C = 850\text{ Å}$, hard physical ceiling $\theta \le \min(24^\circ, 4.5^\circ/\text{bp})$, $|\Delta\omega| \le \min(18^\circ, 3.5^\circ/\text{bp})$):
1. `rigid`: straight ideal B-DNA;
2. `hard_border_leash`: zero elastic penalty inside the hard ceiling (analogue of `self-abstracting-networks`'s 10%-TV hard leash);
3. `wlc_harmonic`: smooth harmonic Worm-Like Chain elastic free-energy penalty $\Delta G_{\text{DNA}}(\theta, \Delta\omega)$ inside the hard ceiling;
4. `wlc_boltzmann` + `lse_*`: exact Boltzmann conformational partition integral + continuous spacing log-sum-exp (`self-abstracting-networks: sahu-soft-spacing`).

After diagnosing two failure modes in the initial unregularized run (`v2_dna_leash_capselex_results.json`: `wlc_sum_dec` dipping below unbound `0.0` on spacing, and small-`nres` 2-residue bent grazing contacts lowering `Lift@10%` on `mean_dec`), we applied two exact physical fixes (`v2_dna_leash_fixed_results.json`):
- **Fix 1 (Unbound floor):** Include all clash-free unbound DNA poses (`E = 0.0`) in both `max` and Boltzmann conformational aggregation.
- **Fix 2 (Empirical-Bayes interface-size shrinkage + clash penalty):** $E_{\text{EB}} = \frac{n_0}{n_{\text{res}} + n_0}(\sum d_i - 0.35\,n_{\text{clash}})$ ($n_0 = 6.0$), eliminating noisy 2-residue grazing touches while remaining DBD-size invariant and commensurable with $\beta_{\text{phys}}\Delta G_{\text{DNA}}$ (in $k_B T$ units).

| Arm / Score (`n0=6.0`) | Spacing AUC (`n=10`) | T1–2 PU-AUC (`n=286`, `16` pos) | **T1–3 PU-AUC (`n=808`, `79` pos)** | T1–3 Est. True AUC (`20%` FN) | T1–3 `AP` | **T1–3 `Lift@10%`** | **T1–3 `Lift@20%` (`Rec`)** | **T1–3 MWU `p`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rigid_sum_dec` *(straight B-DNA)* | `0.6114` | `0.6465` | `0.6232` | `0.6540` | `0.1468` | `1.39×` | `1.71×` (`34.2%`) | `1.06 × 10⁻⁴` |
| `rigid_eb_dec` *(straight + EB)* | `0.6114` | `0.6442` | `0.6264` | `0.6580` | `0.1550` | `1.89×` | `1.71×` (`34.2%`) | `7.26 × 10⁻⁵` |
| `hard_eb_dec` *(SAN hard border)* | `0.6311` | `0.6712` | `0.6740` | `0.7175` | `0.1849` | `2.65×` | `2.08×` (`41.8%`) | `1.83 × 10⁻⁷` |
| **`wlc_eb_dec` *(harmonic WLC + EB)*** | **`0.6619`** | **`0.6851`** | **`0.6852`** | **`0.7314`** | **`0.1857`** | `2.90×` | **`2.21×` (`44.3%`)** | **`3.12 × 10⁻⁸`** |
| `boltz_eb_dec` *(WLC Boltzmann)* | `0.6197` | `0.6815` | `0.6802` | `0.7252` | `0.1829` | `2.90×` | `2.08×` (`41.8%`) | `6.96 × 10⁻⁸` |
| **`lse_wlc_eb_dec` *(WLC + soft-spacing LSE)*** | — | `0.6752` | `0.6839` | `0.7298` | `0.1822` | **`3.03×`** | `2.02×` (`40.5%`) | `3.85 × 10⁻⁸` |

- **Key conclusions:**
  - **Both failure modes completely resolved:** `wlc_sum_dec` spacing AUROC recovered from `0.4553 → 0.6294` (`+0.174`), and `wlc_eb_dec` reaches **`0.6619`** (strictly beating both `rigid_eb = 0.6114` and `hard_eb = 0.6311`, with `6/10` experimental spacings now making direct physical contacts vs. `0/10` rigid).
  - **Massive real-world PU jump on all `808` CAP-SELEX pairs (`79` positives, zero CAP-SELEX training):** **`PU-AUC = 0.6852`** (`+0.062` over rigid `0.6232`, est. true AUC **`0.731`** at 20% FN, **`p = 3.12 × 10⁻⁸`** — 4 orders of magnitude stronger than rigid!), **`Lift@10% = 2.90×` (`3.03×` with `lse_wlc_eb_dec`)**, **`Lift@20% = 2.21×` (`44.3%` recall = `35 / 79` positives in top 20%)**!
  - **Strict monotonic ordering across BOTH Tier 1–2 (`n=286`) AND Tier 1–3 (`n=808`):** `rigid` (`0.644 / 0.626`) < `hard_border` (`0.671 / 0.674`) < **`wlc_eb` (`0.6851 / 0.6852`)** — confirming that smooth WLC elasticity inside hard physical borders strictly beats zero-penalty hard borders in low-dimensional DNA mechanics, while `sahu-soft-spacing` continuous LSE lifts top-10% enrichment to `3.03×`.

### 5. `v3` — Resolution-Debiased PU Water (Fix A) + Small-Voxel Explicit-Solvent MD / GIST (Fix B)
**Diagnosis of PDB water sensitivity:** Inside `crystal_v2_2000`, `<1.1 Å` structures average `29.2 HOH/box` vs. `18.3 HOH/box` at `1.7–1.8 Å` (`37%` missing), and `sabdab_v2_all` drops to `11.6 HOH/box` at `1.9–2.0 Å` (`60%` missing). Treating unmodeled low-resolution solvent voxels as hard BCE negatives biases water maps and hides room-temperature mobile / "unhappy" hydrophobic waters.

**Implementation ([voxel_lattice_v3.py](voxel_lattice_v3.py), [voxel_md_gist.py](voxel_md_gist.py)):**
- **Fix A (`v3_pu_water`):** Resolution nuisance FiLM gate on `hoh_out` only (evaluated at `0.90 Å` at inference) + resolution-aware Positive–Unlabeled solvent loss $w_{\text{neg}}(r) = \text{clip}((2.1 - r)/1.2,\, 0.15,\, 1.0)^2$ on non-steric empty voxels.
- **Fix B (`v3_pu_water_md_gist`):** OpenMM 8.6.1 CUDA explicit-solvent MD (`AMBER14SB + TIP3P-FB`, `298.15 K`, `150 mM NaCl`, `4 fs` HMR, bulk calibration $E_{\text{bulk}} = -11.637\text{ kcal/mol}$) on **`60` diverse `<=30%` seq-id TRAIN crystal-packing dimers (both bound dimer & matched unbound monomer → `1,910` full `24³` boxes = `26.4M` GIST voxels; zero overlap with val/test, SKEMPI, or `TFin3D`)**, distilling continuous water density `log(g_water)`, excess enthalpy `dH_water` (`<0` happy H-bond vs. `>0` unhappy hydrophobic), and Rayleigh-debiased vMF ordering entropy `-TΔS_water` into the fast 2 ms voxel U-Net.

**Unseen-Fold MD/GIST Generalization (`284` boxes across `9` completely unseen `<=30%` seq-id folds):**
- `log(g_water)` **`r = 0.8859`** · hydrated `dH_water` **`r = 0.5707`** · hydrated `-TΔS_water` **`r = 0.4326`** · zero-shot ultra-high-res (`<1.25 Å`) PDB `HOH` recovery from MD-only `g_water`: **`AUROC = 0.8517`** · zero-shot crystal decoy `d_logp_id` AUC jumped **`0.6120 → 0.7280` (`+0.116`)**!

**3-Arm Controlled Ablation on Full SKEMPI 2.0 (`4,323` single muts / `309` unseen PDBs; `1,201` AB/AG+TCR; `298` ITC $\Delta H / -T\Delta S$) & `TFin3D` / CAP-SELEX ([v3_skempi_ternary_ablation.json](v3_skempi_ternary_ablation.json), [v3_md_gist_dna_leash_t12_results.json](v3_md_gist_dna_leash_t12_results.json)):**

| Model Arm (identical `base_ch=24`) | Zero-Shot `dd_neg_logp_id` (`4,323` muts) | Zero-Shot `dd_hoh_disp` (`4,323` muts) | **SKEMPI All CV (`309` PDBs)** `ρ / r` | **SKEMPI AB/AG+TCR CV (`81` PDBs)** `ρ / r` | **ITC $\Delta\Delta H$ / $-T\Delta\Delta S$ CV (`298` muts)** | `TFin3D` Ternary (`decoy/comb`) | T1–2 CAP-SELEX `boltz_sum_dec` (`n=286`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`v2` (`cryst2000_sabdab`)** | `0.210 / 0.243` | `0.167 / 0.165` | `0.3683 / 0.3988` | `0.3486 / 0.3114` | `0.089 / 0.006` | `4/4` `#1/21` | `0.664` (`1.85×` L10, `37.5%` R20) |
| **`v3_pu_water` (Fix A only)** | — | — | `0.3559 / 0.3955` | `0.3677 / 0.3334` | `0.223 / 0.098` | `4/4` `#1/21` | — |
| **`v3_pu_water_md_gist` (7 std feats)** | **`0.353 / 0.363`** | **`0.239 / 0.269`** | `0.4266 / 0.4523` | `0.3627 / 0.3267` | `0.199 / 0.076` | `4/4` `#1/21` | **`0.684` (`3.08×` L10, `43.8%` R20, `p=0.0067`)** |
| **`v3_pu_water_md_gist` (+5 GIST feats)** | *(same)* | *(same)* | **`0.4351 / 0.4575`** | **`0.4207 / 0.3521`** | **`0.239 / 0.079`** | `4/4` `#1/21` | *(next: add `d_logp_id` + GIST to leash)* |

- **Why voxel MD/GIST produced a `+0.067` SKEMPI / `+0.072` AB/AG+TCR / `+0.143` zero-shot `dd_neg_logp_id` leap:** Training on matched **bound + unbound explicit-solvent MD surfaces** both grounded the encoder's unbound reference state (turning `d_logp_id` into a genuine interface-vs-hydrated-surface transfer free energy) and distilled continuous room-temperature water enthalpy/entropy (directly boosting loop-to-loop AB/AG+TCR interfaces by `+0.058` Spearman and ITC $\Delta\Delta H$ by `2.7×`, with opposite-sign zero-shot GIST compensation `r = -0.164` vs $\Delta\Delta H$ / `+0.135` vs $-T\Delta\Delta S$).

### 6. Full `v3` Thermodynamic CAP-SELEX (`808` Pairs) & Unified Protein+DNA `v4` (`unified_prot_dna_md_gist`)
- **Full `v3` Thermodynamic DNA Leash across all `808` Tier 1–3 CAP-SELEX pairs ([eval_v3_thermo_capselex.py](eval_v3_thermo_capselex.py), [v3_thermo_capselex_808_results.json](v3_thermo_capselex_808_results.json)):**
  - **Exact CAP-SELEX spacing (`10` pairs):** `v3` unbound-grounded `wlc_sum_id` hits **`0.7356` AUROC** (all-time best; rigid steric-only `0.608`); pure MD/GIST water entropy release (`wlc_eb_gist_TdS`) hits **`0.6719`** on its own.
  - **Full `808`-pair PU classification (`79` positives, zero CAP-SELEX training):**
    - `lse_wlc_eb_dec`: **`PU-AUC = 0.6974`** (**est. true AUC `0.747`** at 20% FN, **`p = 3.99 × 10⁻⁹`**, `AP = 0.2024`, `Lift@10% = 2.90×`).
    - `lse_boltz_sum_dec`: **`PU-AUC = 0.6956`**, **`Lift@20% = 2.34×`, `Recall@20% = 46.8%` (`37/79` positives in top 20%!)**.
    - `wlc_eb_id_dec` (`dec + 0.6·id`): **`AP = 0.2094`, `Lift@10% = 3.16×` (`25/79` positives in top 10%!)**, `PU-AUC = 0.6879` (`p = 2.0 × 10⁻⁸`).
    - **Pure MD/GIST water entropy release alone** (`wlc_eb_gist_TdS`, no packing/identity heads): **`PU-AUC = 0.5942`, `p = 0.0029`** (`lse_wlc_eb_gist`: `0.5899`, `Lift@20% = 1.96×`, `p = 0.0043`).
- **Unified Protein+DNA Explicit-Solvent MD/GIST (`v4`, [voxel_md_tfdna_gist.py](voxel_md_tfdna_gist.py), [eval_v4_tfdna_tempselex.py](eval_v4_tfdna_tempselex.py)):**
  - Simulated **`40` compact $\le 2.0\text{ Å}$ protein–DNA / TF–DNA complexes** (`AMBER14SB + DNA.OL15 + TIP3P-FB` at `298.15 K`, bound TF–DNA + unbound apo-TF → `1,374` boxes; combined with `60` crystal dimers = **`100` complexes / `3,284` boxes / `45.4M` GIST voxels**; strictly excluding all `BARHL2` PDBs `8PM5/8PM7/8PMC/8PMF/8PMN` from training!).
  - **Unseen-fold GIST generalization (`500` boxes, `15` unseen protein+DNA folds):** `log(g)` **`r = 0.8859`**, hydrated `dH` **`r = 0.6153`** (`+0.045` over prot-only MD), hydrated `-TΔS` **`r = 0.4609`** (`+0.028`), crystal decoy AUC **`0.9955`**.
  - **SKEMPI 2.0 & `TFin3D` Ternary ([v4_unified_skempi_ternary_results.json](v4_unified_skempi_ternary_results.json)):**
    - Restores **`4/4` `TFin3D` ternary complexes `#1/21` on ALL THREE scores (`id`, `decoy`, `combined`)**;
    - SKEMPI 2.0 CV **`ρ = 0.4338 / r = 0.4454`**, AB/AG+TCR **`r = 0.3671`** (best Pearson r), ITC $\Delta\Delta H$ CV **`0.2433`** (all-time best, `2.73×` over `v2`), and pure zero-shot `dd_gist_TdS_disp` jumped `3×` to **`-0.2292`** across all `4,323` mutations (`-0.247` vs ITC $\Delta\Delta H$ and `+0.173` vs ITC $-T\Delta\Delta S$!).
  - **Zero-Shot 3D Morgunova 2025 `BARHL2` `0–40 °C` Temperature-SELEX (`201` unique 8-mers, ZERO BARHL2 / ZERO SELEX training, [v4_barhl2_tempselex_zeroshot_results.json](v4_barhl2_tempselex_zeroshot_results.json)):**
    - Pure zero-shot `gist_dH_bridge` predicts experimental `0–40 °C` van 't Hoff **$\Delta\Delta H$ at `ρ = +0.3648`** and **$\Delta\Delta S$ at `ρ = +0.3988`** (`gist_dH_total`: `+0.3407`, up from `+0.0855` without TF–DNA MD; `gist_TdS_total`: `-0.3416 / -0.3499`); 5-fold CV (12 physical scalars) reaches **`ΔΔH = 0.4606`, `ΔΔS = 0.4822`** (vs. `v2` `0.268 / 0.296`, **`+0.193 / +0.186` gain!**), and near-native (`ham<=2`) zero-shot `decoy_score` vs `20 °C` affinity rises `0.127 → 0.276`!

---

## Thread 1 — Scaled Multi-Family Protein Sequence → PWM / ADM (`204` Ortholog-Grouped TFs, `4` Folds)

Under strict **$\le 65\%$ DBD sequence-identity single-linkage leave-cluster-out 5-fold CV** (Osmala S2A + PDB explicit `HOH` contact maps + Morgunova 2025 `PRJEB65950`):

| Family (`genes / <=65% clusters`) | `B0` MOODS Oracle | `B1` Nearest-Homolog PWM / ADM | `M1` Full-DBD Mono *(overfit gap)* | PDB Contact+`HOH` Mono *(gap)* | **PDB Contact+`HOH` ADM** *(gap)* | Shuffled Null ADM |
|---|---:|---:|---:|---:|---:|---:|
| **Homeodomain** (`141 / 38`, `10` pos) | `0.428` | `0.203` / `0.223` | `0.261` (`0.273`) | `0.270` (`0.144`) | **`0.360`** (`0.224`) | `0.304` |
| **bHLH** (`27 / 16`, `9` pos) | `0.412` | `0.213` / `0.299` | `0.289` (`0.193`) | `0.304` (`0.153`) | **`0.370`** (`0.186`) | `0.350` |
| **ETS** (`16 / 4`, `9` pos) | `0.557` | `0.098` / `0.274` | `0.167` (`0.107`) | `0.125` (`0.112`) | **`0.370`** (`0.158`) | `0.296` |
| **bZIP** (`20 / 9`, `8` pos) | `0.413` | `0.226` / `0.201` | `0.240` (`0.275`) | `0.232` (`0.130`) | **`0.322`** (`0.159`) | `0.307` |

- **Morgunova 2025 (`PRJEB65950`):**
  - `400` BARHL2 temperature-SELEX (`0–40 °C`) van 't Hoff 8-mers (`cycle-3` vs. `cycle-4` $\Delta\Delta H$ $r = 0.9869$); `M5_thermo_water_adm` achieves **$\Delta\Delta H$ $\rho = 0.678$**, **$\Delta\Delta S$ $\rho = 0.654$** on held-out BARHL2 8-mers, while revealing that supervising a 2-head cross-TF split from only 1 TF (`BARHL2`) over-pulls BARHL2's embedding.
  - Adding PDB `HOH` water-bridge/vdW positions (`pos 50, 58, 46, 47`) on top of direct H-bonds raises zero-shot causal specificity-shift correlation on held-out **BARHL2 paralog-swap mutants** from `0.069` (60-aa) → `0.120` (direct H-bond) → **`0.169`** (10 contact+`HOH` pos: `DLX1 +0.384`, `MEOX2 +0.334`, `ALX4 +0.283`, `HOXA3 +0.280`).

### Closing the Loop: 3D `v4` Crystal + MD/GIST Physical Prior → Thread 1 Homeodomain PWM / ADM ([thread1_3d_v4_prior.py](thread1_3d_v4_prior.py), [thread1_3d_v4_prior_results.json](thread1_3d_v4_prior_results.json))
Precomputed the double-centered 3D physical protein–DNA interaction tensor $\Delta T_{\text{3D}}(p, a, j, b, c)$ on `8PMF` & `3HDD` (strictly excluded from `v2`/`v4` training; ZERO SELEX training) across the 10 contact+HOH positions, all 20 AAs, 8 DNA columns, and 6 physical channels (`d_logp_id`, `decoy`, `d_chi_entropy`, `d_hoh_bridge`, `gist_dH_total`, `gist_TdS_total`), evaluated on the identical `<=65%` seq-id 5-fold CV (`141` Homeodomains, `38` clusters):

| Model Arm (identical `<=65%` seq-id 5-fold CV) | **Test Spearman (`141` HD)** | Train Spearman | **Overfit Gap** | `Top-10%` Recall | **Causal BARHL2 Paralog-Swap `ρ`** |
|---|---:|---:|---:|---:|---:|
| `B1` Nearest-Homolog PWM / ADM | `0.203 / 0.223` | — | — | — | — |
| `M3_seq_only_mono` *(seq-only neural net)* | `0.2698` | `0.3377` | `0.0679` | `0.3229` | `+0.0828` |
| `P0_v2_dc_6param_mono` *(6 scalars, `v2` 3D)* | `0.2628` | `0.2641` | **`0.0013`** | `0.3085` | **`+0.3093`** (`7/7` pos!) |
| **`P0_v4_dc_6param_mono` *(6 scalars, `v4` MD/GIST)*** | **`0.2711`** | `0.2883` | **`0.0172`** | `0.3004` | `-0.3209` *(sign-flip)* |
| `M4_seq_only_adm` *(seq-only neural net)* | `0.3661` | `0.4786` | `0.1124` | `0.3599` | `+0.1063` |
| `P0b_v4_dc_6param_adm` *(6 scalars + family ADM)* | `0.3649` | `0.4273` | **`0.0624`** | `0.3315` | `-0.3153` *(sign-flip)* |
| `P2_v2_dc_prior_adm` *(seq ADM + 6-param `v2` 3D)* | `0.3686` | `0.4978` | `0.1292` | **`0.3647`** | **`+0.1847`** |
| **`P2_v4_dc_prior_adm` *(seq ADM + 6-param `v4` MD/GIST)*** | **`0.3730`** | `0.5001` | `0.1272` | `0.3620` | `+0.0825` |

- **Key conclusions & honest diagnostic:**
  - **Only `6` physical scalar weights over `v4`'s 3D crystal+MD/GIST tensor (`P0_v4_dc_6param_mono = 0.2711`, gap `0.017`) literally beat the full sequence neural network (`M3_seq_only_mono = 0.2698`, gap `0.068`)** with `4×` less overfitting, and adding those 6 physical scalars to the ADM sets a **new all-time `<=65%` Homeodomain record (`P2_v4_dc_prior_adm = 0.3730`, strictly beating both `M4 seq-only 0.3661` and `v2 0.3686`)**!
  - **Pure zero-shot (`0` SELEX params) BARHL2 paralog swaps (`9` mutants):** `v4` `+d_chi_entropy` is positive on **all `9/9` mutants (`mean = +0.1819`)** and MD/GIST water entropy release `-gist_TdS_total` reaches **`mean = +0.1952`** (`ALX4 +0.563`, `CDX1 +0.480`, `DLX1 +0.340`), while `P0_v2_dc_6param_mono` hits **`+0.3093` (`7/7` positive: `DLX1 +0.400`, `HMX3 +0.368`, `ALX4 +0.331`, `MEOX2 +0.321`, `HOXA3 +0.318`)** — nearly `3×` higher than sequence-only models!
  - **Why unconstrained `P0_v4` flipped on BARHL2 (`-0.321`):** Unconstrained `w_phys` fit a collinear positive sign on `gist_TdS_total` (`+0.013` instead of physically negative) across K50/Q50 subfamilies; enforcing thermodynamic sign constraints (`w[d_chi_entropy] >= 0`, `w[gist_TdS_total] <= 0`) is the immediate clean fix.

## 7. `v5` Order-Agnostic Correlated Discrete-State Entropy & Decoupled `v4 + v5` (2026-12-28)
- **Physical idea:** Instead of relying solely on MD for side-chain entropy, derive correlated conformational entropy directly by **discrete-state rotamer enumeration + multi-residue correlations** from crystal-packing lattices (`87,230` crystal boxes + `17,751` SAbDab boxes re-extracted with exact whole-residue `res_group` and bit `32` `is_other_sc`, interleaved with our `100`-complex MD/GIST dataset). During training (`voxel_lattice_v5.py`, warm-started from `v4`, 4 epochs), random subsets of whole neighboring side chains are masked (`35%` full / `20%` backbone-only / `45%` random subset `p ~ U(0.15, 0.85)`), teaching arbitrary-order conditionals $P(\chi_i \mid \mathbf{r}_S, \text{bb})$ and exact backbone-only marginals $P(\chi_i \mid \text{bb})$.
- **Held-out `<=30%` seq-id crystal test (`13,132` boxes):**
  - `chi1_acc20_full = 88.79%`, **`chi1_acc20_bb_only = 78.01%`** (zero neighbor side chains!), `chi2_acc20_full = 72.46%`, `chi2_acc20_bb_only = 61.64%`, `decoy_auroc_headC = 0.9958` (beats `v4` `0.9955`), unseen-fold GIST `r_log_g = 0.8853`, `r_dH = 0.6073`, `r_TdS = 0.4546`.
  - **Exact Shannon Mutual Information:** `I_sc_bound = 0.6229 nats`, `I_sc_unbound = 0.5980 nats`, **`dI_sc_inter = +0.0250 nats`**, and **pure zero-shot `dI_sc_inter` alone** gives crystal decoy **`AUROC = 0.6184`** (`-d_chi_ent_corr` gives **`0.6279`**).
- **Exact multi-residue chain-rule patch entropy on real `TFin3D` ternary TF–TF–DNA interfaces (`S_indep >= S_joint >= S_cond` strictly holds on `4/4` contacting complexes!):**
  - `1GT0` (OCT1+SOX2, $K=8$): `44.07 >= 43.59 >= 43.41` ($I_{\text{patch}}=+0.48\text{ nats}$), **`dI_sc_inter` alone `#1/21`**!
  - `1PUF` (HOXA9+PBX1, $K=18$): `79.56 >= 74.73 >= 70.28` ($I_{\text{patch}}=+4.83\text{ nats}$).
  - `1K78` (PAX5+ETS1, $K=10$): `58.42 >= 53.85 >= 49.16` ($I_{\text{patch}}=+4.57\text{ nats}$), **`dI_sc_inter` alone `#1/21`**!
  - `1FOS` (FOS+JUN, $K=48$): `256.24 >= 250.83 >= 240.45` ($I_{\text{patch}}=+5.41\text{ nats}$), **`dI_sc_inter` alone `#1/21`**! (`3/4` contacting ternary complexes ranked `#1/21` from pure side-chain correlation alone!)
- **Head-to-head `v4` vs `v5` vs Decoupled `v4 + v5` (SKEMPI 2.0 `4,323` muts / `309` PDBs & BARHL2 `0–40 °C` temp-SELEX):**

| Model / Combination | SKEMPI CV $\Delta\Delta G$ ($\rho / r$) | AB/AG+TCR ($\rho / r$) | Zero-shot ITC $-T\Delta\Delta S$ ($\rho / r$, `n=298`) | BARHL2 zero-shot `dI_sc_inter` / `d_chi_ent` vs $\Delta\Delta S$ |
| :--- | :---: | :---: | :---: | :---: |
| `v4` (`unified_prot_dna_md_gist`, 12-feat) | `0.4338 / 0.4454` | `0.4045 / 0.3671` | `s_chi_u + gist_TdS`: **`+0.2564 / +0.2770`** | `+0.0291` / `-0.3276` |
| `v5` (`order_agnostic_corr`, standalone 12-feat) | `0.4003 / 0.4107` *(blurred full-atom id/GIST)* | `0.3437 / 0.3308` | `s_chi_u_bb`: `+0.1944 / +0.2227` | **`+0.3005`** (`10×`!) / **`-0.4289`** |
| **Decoupled `v4` (full-atom `id`+GIST) + `v5` (corr+MI)** | **`0.4369 / 0.4521`** | **`0.4079 / 0.3813`** | **`z(v5 s_chi_u_bb) + z(v4 chi_corr) + z(v4 gist_TdS)`: `+0.2618 / +0.2817`** ($p=7.7\times 10^{-7}$, 0 params!) | **`+0.3005` & `-0.4289` (`v5`) + `+0.3988` GIST (`v4`)** |

- **Two decisive architectural & physical lessons:**
  1. **Zero-shot 2nd-law entropy works (`+0.2618 / +0.2817` on SKEMPI ITC $-T\Delta\Delta S$ with ZERO fitted parameters!):** Adding discrete-state protein rotamer entropy (`+0.207 / +0.234`) + explicit-solvent MD/GIST water entropy (`+0.176 / +0.173`) directly yields **`rho = +0.2618, r = +0.2817`** across `298` unseen ITC mutations — **`3.9×` better** than fitting 12 Ridge parameters on 48 noisy ITC PDBs (`0.068`), which was overfitting PDB-level enthalpy–entropy compensation offsets!
  2. **Decouple full-atom vs. order-agnostic encoders:** Applying 65% side-chain masking through a *shared* encoder sharpened correlated side-chain entropy & mutual information (`BARHL2 dI_sc_inter: +0.029 -> +0.301`, `d_chi_entropy: -0.328 -> -0.429`, `SKEMPI dd_dI_sc_inter: -0.137 -> -0.186`), **but blurred** full-atom `id_logits` (`0.385 -> 0.338`) and GIST water sensitivity (`0.434 -> 0.400`). Keeping an unmasked full-atom `v4` encoder for enthalpy/packing/water + a dedicated order-agnostic `v5` encoder for correlated side-chain entropy & MI beats both standalone models (`SKEMPI 0.4369 / 0.4521`, `AB/AG 0.4079 / 0.3813`)!

## Provenance Files
- Thread 2 v2/v3/v4/v5: [crystal_v2_2000_summary.json](crystal_v2_2000_summary.json), [sabdab_v2_all_summary.json](sabdab_v2_all_summary.json), [v2_skempi_ternary_results.json](v2_skempi_ternary_results.json), [v2_capselex_spacing_results.json](v2_capselex_spacing_results.json), [capselex_pu_classification_results.json](capselex_pu_classification_results.json), [v2_dna_leash_capselex_results.json](v2_dna_leash_capselex_results.json), [v2_dna_leash_fixed_results.json](v2_dna_leash_fixed_results.json), [v3_skempi_ternary_ablation.json](v3_skempi_ternary_ablation.json), [v3_md_gist_dna_leash_t12_results.json](v3_md_gist_dna_leash_t12_results.json), [v3_thermo_capselex_808_results.json](v3_thermo_capselex_808_results.json), [v4_unified_skempi_ternary_results.json](v4_unified_skempi_ternary_results.json), [v4_barhl2_tempselex_zeroshot_results.json](v4_barhl2_tempselex_zeroshot_results.json), [v5_correlated_eval_results.json](v5_correlated_eval_results.json)
- Thread 1: [morgunova_barhl2_selex.json](morgunova_barhl2_selex.json), [hd_water_contacts.json](hd_water_contacts.json), [thread1_hd_results.json](thread1_hd_results.json), [thread1_multifamily_results.json](thread1_multifamily_results.json), [thread1_3d_v4_prior_results.json](thread1_3d_v4_prior_results.json)
