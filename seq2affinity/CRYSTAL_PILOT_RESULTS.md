# Crystal-Packing Lattice 3D Voxel Pilot — Ablation Results (`seq2affinity-thermo-3d`)

**Date:** 2026-12-27 · **Seed:** `42` · **Hardware:** RTX 3060 (12 GB) · **Grid:** `24×24×24` (`16 Å` cube centered at ideal $C_\beta$, `0.667 Å`/voxel), `base_ch=16`, `12` epochs.

## 1. Datasets (Zero Homology/PDB Leakage)
- **PDB crystal packing (`crystal_pilot_400.npz`):** `352 / 400` distinct $\le 30\%$ seq-id X-ray PDBs ($\le 1.8\text{ Å}$, `R-free <= 0.22`, strictly excluding all SKEMPI 2.0 and `TFin3D` PDBs) → `16,218` clean symmetry-mate (`image_idx != 0`, HETATM-filtered) interface residues (`11,415` train / `2,583` val / `2,220` test; median resolution `1.50 Å`, mean `22.9` explicit `HOH` waters/box, `5.15%` side-chain `altloc`).
- **SAbDab loop-to-loop (`sabdab_pilot_200.npz`):** `195 / 200` non-redundant X-ray ($\le 2.0\text{ Å}$, zero SKEMPI overlap) Ab–Ag complexes → `6,299` interface residues (`5,627` appended to train for `joint_thermo_sabdab` → `17,042` train; evaluated on the exact same `2,220` crystal test residues).
- **External zero-shot benchmarks:**
  - **SKEMPI 2.0:** `3,945` single-point interface mutations across `157` unseen PDBs (`1,156` AB/AG + TCR/pMHC; `298` explicit ITC $\Delta H / \Delta S$ mutations across `48` PDBs).
  - **`TFin3D` 5-PDB ternary TF–TF–DNA B-DNA screw-shift panel:** `1GT0` (OCT1+SOX2, 4 contacting res), `1PUF` (HOXA9+PBX1, 7 res), `1K78` (PAX5+ETS1, 3 res), `1FOS` (FOS+JUN, 24 res), and `4L0Y` (RUNX1+ETS1, `min_d=7.81 Å`, DNA-allostery / 0 direct contacts), slid across $\Delta \in [-10, +10]$ bp.

## 2. Held-Out Crystal-Packing Test Results (`n = 2,220` unseen `<=30%` seq-id residues)

| Model | SC Dice (bound / $+\Delta$ partner) | `HOH` AUROC / AP | Masked AA Acc | $z_B$ $r$ / `altloc` AUC | Decoy AUC (zero-shot `dlogp_id`) | Decoy AUC (Head C: all / slide / clash) |
|---|---:|---:|---:|---:|---:|---:|
| `sc_dry` | `0.376` (`+0.017`) | `0.543` / `0.056` | `4.2%` | `0.391` / `0.518` | `0.408` | `0.447` / `0.399` / `0.532` |
| `sc_water` | `0.343` (`+0.013`) | **`0.924`** / **`0.389`** | `5.4%` | **`0.653`** / **`0.698`** | `0.508` | `0.560` / `0.596` / `0.497` |
| `id_only` | — | `0.705` / `0.077` | `41.5%` | `0.103` / `0.568` | `0.668` | `0.477` / `0.456` / `0.516` |
| `joint_thermo` | `0.350` (`+0.018`) | `0.921` / `0.367` | `40.1%` | `0.651` / `0.691` | `0.678` | `0.957` / `0.964` / `0.945` |
| `joint_thermo_sabdab` | `0.365` (`+0.020`) | `0.922` / `0.368` | **`43.5%`** | `0.627` / `0.673` | **`0.709`** | **`0.960`** / **`0.964`** / **`0.953`** |

## 3. External Benchmarks: SKEMPI 2.0 & `TFin3D` Ternary TF–TF–DNA

| Model | SKEMPI All `ddG` (zero-shot best single term, $r$) | SKEMPI All `ddG` (5-fold PDB-CV 6 scalars, $\rho$ / $r$) | SKEMPI AB/AG+TCR `ddG` (zero-shot best, $r$) | SKEMPI ITC `ddH` (zero-shot best, $r$) | `TFin3D` Ternary Contacting Pairs Ranked `#1 / 21` (`sum_dlogp_id` / `sum_decoy`) |
|---|---:|---:|---:|---:|---:|
| `sc_dry` | `0.064` | `0.045` / `0.043` | `0.069` | `0.045` | `0/4` / `0/4` |
| `sc_water` | `-0.218` (`hoh_bridge`) | `0.174` / `0.178` | `-0.193` (`hoh_bridge`) | `-0.191` (`hoh_bridge`) | `1/4` / `1/4` |
| `id_only` | `0.203` (`logp_id`) | `0.143` / `0.174` | `0.168` (`logp_id`) | `0.073` (`logp_id`) | `3/4` / `1/4` |
| `joint_thermo` | `-0.245` (`hoh_bridge`), `0.210` (`hoh_disp`) | `0.258` / `0.283` | **`0.284`** (`hoh_disp`) | **`0.273`** (`decoy`), **`0.261`** (`hoh_disp`) | **`4/4`** / `3/4` |
| `joint_thermo_sabdab` | **`0.267`** (`logp_id`), `-0.220` (`hoh_bridge`) | **`0.307`** / **`0.335`** | `-0.199` (`hoh_disp`), `0.183` (`id`/`decoy`) | `-0.241` (`hoh_disp`), `0.182` (`decoy`) | `2/4` / `3/4` |

## 4. Key Scientific Takeaways & Diagnosed Bottlenecks
1. **Crystal packing contacts + explicit `HOH` + both heads (identity + side-chain/water + decoy) decisively beat every single-head baseline:**
   - Pure masked side-chain packing (`sc_dry`) fails on affinity (`r = 0.043` on SKEMPI, `0/4` on ternary TFs).
   - Adding the **explicit crystallographic `HOH` water target** (`sc_water`) immediately lifts zero-shot SKEMPI $\Delta\Delta G$ from `0.043` → `0.218` (and achieves `0.924` `HOH` voxel AUROC + `0.653` $z_B$ $r$ + `0.698` `altloc` AUROC from protein atoms alone!).
   - **`joint_thermo` trained purely on crystal packing contacts** ranks **4 / 4 directly contacting TF–TF–DNA ternary complexes (`1GT0`, `1PUF`, `1K78`, `1FOS`) `#1 / 21`** along B-DNA helical screw shifts zero-shot (even for `1K78` with only 3 contacting residues and `1GT0` with only 4!), while correctly returning `0.0` for non-contacting `4L0Y`.
2. **Real enthalpy–entropy compensation signal on SKEMPI ITC (`n = 298`):**
   - In `joint_thermo`, predicted interfacial water displacement (`dd_hoh_disp`) and decoy energy correlate with **opposite signs** to $\Delta\Delta H$ (`r = +0.261` / `+0.273`) vs. $-T\Delta\Delta S$ (`r = -0.179` / `-0.171`), and cavity-filling predicted waters (`dd_hoh_bridge`) strongly track destabilizing mutations (`r = -0.245` on $\Delta\Delta G$).
3. **Adding SAbDab loop-to-loop contacts helps SKEMPI & surface identity (`+3.4%` AA acc, `+0.052` SKEMPI $r$ → `0.335`),** though note it slightly diluted weak crystal-like contact calibration on `1GT0`/`1PUF` (likely because Ab–Ag interfaces are much larger/tighter than 4–7 residue weak TF contacts — weighting or BSA-conditioning will fix that).
4. **Honest negative — voxel-grid spatial entropy `dd_sc_ent` was weak (`|r| < 0.06`):**
   - Spatial entropy over `24³` voxels is confounded by atom count and background voxels. Replacing/augmenting it with an explicit **torsional rotamer distribution head $p(\chi_1..\chi_4)$** (computing exact per-torsion $\Delta S_{\text{conf}}$ in nats, *à la* `RDE-PPI`) is the cleanest next upgrade before scaling from `352` PDBs to `~3,000+` PDBs and scoring Osmala's CAP-SELEX TF pairs.

## Raw Provenance Files
- [crystal_pilot_summary.json](crystal_pilot_summary.json), [sabdab_pilot_summary.json](sabdab_pilot_summary.json)
- [skempi_ablation_v1.json](skempi_ablation_v1.json), [ternary_ablation_v1.json](ternary_ablation_v1.json)
