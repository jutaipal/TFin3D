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
4. `wlc_boltzmann`: exact Boltzmann free-energy partition integral over all 15 WLC poses (plus `lse_*` continuous spacing aggregation inspired by `self-abstracting-networks: sahu-soft-spacing`).

| Arm / Score | Spacing Contact (`n=10`) | Spacing AUROC (`n=10`) | Tier 1–2 PU-AUC (`n=286`, `16` pos) | Est. True AUC (`20%` FN) | `Lift@10%` | `Lift@20%` (`Rec@20%`) | MWU `p` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `n_leash_contact_placements` *(geom ctrl)* | `6 / 10` | — | `0.3646` | `0.3307` | `0.62×` | `0.31×` (`6.2%`) | `0.966` |
| `rigid_sum_dec` | `0 / 10` | `0.6114` | `0.6472` | `0.6840` | `2.47×` | `1.88×` (`37.5%`) | `0.0213` |
| `hard_sum_dec` *(SAN hard border)* | `6 / 10` | `0.5542` | `0.6569` | `0.6962` | `2.47×` | `1.88×` (`37.5%`) | `0.0175` |
| **`wlc_sum_dec` *(harmonic WLC)*** | `6 / 10` | `0.4553` | **`0.6671`** | `0.7089` | `1.85×` | `1.88×` (`37.5%`) | `0.0124` |
| `boltz_sum_dec` *(WLC Boltzmann)* | `6 / 10` | `0.6097` | `0.6660` | `0.7075` | `1.85×` | `1.88×` (`37.5%`) | `0.0129` |
| `rigid_mean_dec` | `0 / 10` | `0.5897` | `0.6569` | `0.6962` | `2.47×` | `1.88×` (`37.5%`) | `0.0175` |
| `hard_mean_dec` *(SAN hard border)* | `6 / 10` | **`0.6892`** | `0.6545` *(↓)* | `0.6931` | `1.23×` *(↓)* | `1.25×` (`25.0%`) | `0.0190` |
| `wlc_mean_dec` *(harmonic WLC)* | `6 / 10` | **`0.6892`** | `0.6674` | `0.7092` | `0.62×` *(↓)* | `0.94×` (`18.8%`) | `0.0123` |
| **`boltz_mean_dec` *(WLC Boltzmann)*** | `6 / 10` | `0.6081` | **`0.6729`** | **`0.7161`** | `0.62×` *(↓)* | `1.57×` (`31.2%`) | **`0.0101`** |
| **`lse_rigid_mean_dec` *(soft-spacing LSE)*** | `0 / 10` | — | `0.6553` | `0.6942` | **`3.08×`** | **`2.19×` (`43.8%`)** | `0.0185` |

- **Key conclusions & honest trade-offs:**
  - **DNA leash recovers real physical contacts (`0/10 → 6/10`)** at experimental CAP-SELEX spacings (`MEIS2–ONECUT1` `#1/21`, `CREB1–ELK1` `0.889`, `ELK1–ONECUT1` `0.850`, `TBX3–ONECUT1` `0.850`) and lifts `mean_dec` spacing AUROC from `0.5897 → 0.6892` (`+0.100`).
  - **Hard borders alone underperform smooth WLC physics on PU classification:** Unlike high-dimensional many-PWM optimization in `self-abstracting-networks`, a zero-penalty hard border (`hard_mean_dec`) degrades PU-AUC (`0.6569 → 0.6545`) and halves `Lift@10%` (`2.47× → 1.23×`) by allowing spurious extreme bends. Adding the harmonic WLC penalty + Boltzmann partition integral strictly improves PU-AUC (`0.6569 → 0.6674 → 0.6729`, `p = 0.0101`; `sum_dec`: `0.6472 → 0.6671`).
  - **`sahu-soft-spacing` continuous Boltzmann LSE across placements (`lse_rigid_mean_dec`)** boosts top-end enrichment to **`Lift@10% = 3.08×`**, **`Lift@20% = 2.19×` (`43.8%` recall)**, **`PU-AP = 0.1424`**.
  - **Known failure mode to fix next:** On `mean_dec`, taking `max` over `54 × 15 = 810` bent poses allows tiny 2-residue grazing contacts to produce high-variance top-10% false positives (`Lift@10%` drops to `0.62×` on `wlc/boltz_mean_dec`), whereas `sum_dec` avoids this (`Lift@20% = 1.88×`). Next step: size-regularized empirical-Bayes `mean_dec` shrinkage (`n/(n+n0)`) + joint conformational/spacing Boltzmann integration.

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

## Provenance Files
- Thread 2 v2: [crystal_v2_2000_summary.json](crystal_v2_2000_summary.json), [sabdab_v2_all_summary.json](sabdab_v2_all_summary.json), [v2_skempi_ternary_results.json](v2_skempi_ternary_results.json), [v2_capselex_spacing_results.json](v2_capselex_spacing_results.json), [capselex_pu_classification_results.json](capselex_pu_classification_results.json), [v2_dna_leash_capselex_results.json](v2_dna_leash_capselex_results.json)
- Thread 1: [morgunova_barhl2_selex.json](morgunova_barhl2_selex.json), [hd_water_contacts.json](hd_water_contacts.json), [thread1_hd_results.json](thread1_hd_results.json), [thread1_multifamily_results.json](thread1_multifamily_results.json)
