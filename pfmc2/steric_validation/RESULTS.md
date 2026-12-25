# PFMC2 v0.3 Steric Envelope & Kernel: Ternary PDB Co-Crystal Validation

Date: 2026-12-25  
Branch: `pfmc2-steric-envelope`  
Script: [validate_ternary_sterics.py](../validate_ternary_sterics.py)  
Raw outputs: [ternary_validation.tsv](ternary_validation.tsv), [ternary_summary.json](ternary_summary.json)

## Motivation

Downstream sequence-to-expression and variant-effect experiments in [`jutaipal/self-abstracting-networks`](https://github.com/jutaipal/self-abstracting-networks) (branch `vep-3d-steric-clutter`) showed that enforcing steric exclusion across overlapping motif placements cuts flanking neutral variant-effect clutter substantially, while naive 1D window exclusion falsely forbids opposite-face and minor/major-groove co-binding.

PFMC2 v0.2 records store only the protein center of mass (Row 17: `pfm_position, phi_deg, r_A, z_A`) and direct base H-bond counts (Rows 9–12), without measured 3D protein volume or heavy-atom groove occupancy. PFMC2 v0.3 adds four strictly backward-compatible, numbers-only rows:

- **Row 24** (`StericEnvelope`, 8 fields): `n_heavy_atoms`, `rg_A`, `r90_A`, `z_min_bp`, `z_max_bp`, `r_min_A`, `r_max_A`, `phi_half_span_deg` (measured in the Row 17 B-DNA cylindrical frame).
- **Rows 25–27** (`GrooveOcclusion`, `W` columns each): per-column minimum heavy-atom distance (Å) from the protein chain to major-groove base atoms (Row 25), minor-groove base atoms (Row 26), and sugar-phosphate backbone atoms (Row 27).

## Validation Protocol

We evaluated five experimentally solved TF–TF–DNA ternary crystal structures retrieved directly from RCSB mmCIF:

| PDB | Protein 1 (Family) | Protein 2 (Family) | Structural regime |
|---|---|---|---|
| `1GT0` | OCT1 (`POU`) | SOX2 (`HMG`) | Major + minor groove, DNA bent by SOX2 |
| `1PUF` | HOXA9 (`Homeodomain`) | PBX1 (`Homeodomain`) | Cooperative close grazing-contact dimer |
| `1K78` | PAX5 (`PAX`) | ETS1 (`Ets`) | Cooperative non-overlapping multi-domain pair |
| `4L0Y` | RUNX1 (`Runt`) | ETS1 (`Ets`) | Close opposite-face co-binding (`dp = +3 bp`, `137.5°` azimuthal separation) |
| `1FOS` | c-FOS (`bZIP`) | c-JUN (`bZIP`) | Obligate intertwined leucine-zipper heterodimer (`dp = 0 bp`) |

For each complex:
1. Row 17, Row 24, and Rows 25–27 are computed independently for each protein chain from heavy-atom coordinates.
2. **Cross-TF scan (`5 × 21 = 105` placements):** Protein 2 is slid rigidly along the ideal B-DNA screw axis (`+3.4 Å/bp` rise, `+360/10.5°/bp` twist) across `delta_bp ∈ [-10, +10]`.
3. **Self-flank scan (`10 × 3 = 30` placements):** Each protein is slid onto itself at `delta_bp ∈ {-3, -2, -1, +1, +2, +3}` (symmetrized over 3 positive and 3 negative offsets across the 5 complexes).
4. **Physical ground truth:** Exact 3D heavy-atom steric collision defined as `>= 15` inter-chain heavy-atom pairs `< 2.2 Å` (all 5 native co-bound `delta = 0` complexes have `0` clashing atom pairs).

## Summary Results

| Method | Co-bound false clashes (`delta=0`) | Cross-TF AUROC | Cross-TF Acc | All AUROC (`n=135`) | All Acc (`n=135`) | Self-flank recall (`n=30`) |
|---|---:|---:|---:|---:|---:|---:|
| `naive_1d` (1D window overlap) | `4/5` (`80.0%`) | `0.7500` | `69.5%` | `0.7500` | `76.3%` | `1.0000` (`30/30`) |
| `v02_sphere` (Row 17 COM + family Rg + H-bonds) | `2/5` (`40.0%`) | `0.8586` | `81.0%` | `0.9065` | `85.2%` | `1.0000` (`30/30`) |
| `v03_envelope` (Row 24 cylindrical wedge + Rows 25–27 occlusion) | **`1/5` (`20.0%`)** | **`0.8689`** | **`86.7%`** | `0.9021` | **`88.2%`** | `0.9333` (`28/30`) |

### Native Co-Bound Complexes (`delta_bp = 0`, Ground Truth = Non-Clashing)

| PDB | Pair | `dp` (bp) | True min heavy dist (Å) | `naive_1d` clash | `v02_sphere` clash | `v03_envelope` clash | `v03` clearance (Å) | `v03` grazing score |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `1GT0` | OCT1 + SOX2 | `-10` | `3.50` | `0.00` | `0.00` | `0.00` | `+24.07` | `0.00` |
| `1PUF` | HOXA9 + PBX1 | `-4` | `2.95` | `1.00` (FP) | `0.17` | `0.17` | `+3.12` | **`0.75`** |
| `1K78` | PAX5 + ETS1 | `-9` | `2.57` | `1.00` (FP) | `0.00` | `0.00` | `+18.77` | `0.00` |
| `4L0Y` | RUNX1 + ETS1 | `+3` | `7.81` | `1.00` (FP) | `0.98` (FP) | **`0.00`** | **`+23.29`** | `0.00` |
| `1FOS` | c-FOS + c-JUN | `0` | `2.90` | `1.00` (FP) | `1.00` (FP) | `1.00` (FP) | `-14.65` | `0.00` |

Key qualitative findings:
- **`4L0Y` (RUNX1 + ETS1):** Both `naive_1d` and isotropic `v02_sphere` falsely forbid this real opposite-face co-bound complex (`dp = +3 bp`, experimental closest atom separation `7.81 Å`). Measured Row 24 angular half-spans (`RUNX1`: `32.2°`, `ETS1`: `54.7°`) resolve their `137.5°` opposite-face azimuthal separation cleanly (`v03` clash `0.00`, clearance `+23.29 Å`).
- **`1PUF` (HOXA9 + PBX1):** `v03_envelope` avoids a false steric clash (`0.17`) while flagging `grazing = 0.75` (`clearance = +3.12 Å`), matching the known direct protein–protein cooperative interaction surface between the HOXA9 hexapeptide/homeodomain and PBX1.

## Known Limitations & Negative Findings

1. **Obligate coiled-coil heterodimers (`1FOS`, c-FOS + c-JUN):** At `dp = 0`, both monomers physically intertwine around the same coiled-coil axis (`r_A ≈ 27–28 Å`, `r_max ≈ 66–67 Å`, `phi_half_span > 100°`). Any rigid-body monomer steric kernel flags them as overlapping (`clearance = -14.65 Å`). Obligate heterodimers should be modeled as composite dimer motifs rather than two independent rigid monomers.
2. **DNA bending (`1GT0`, OCT1 + SOX2):** SOX2 induces a severe DNA bend (~70°), so the straight-axis PCA projection (`axial_to_pfm`) is non-monotonic and falls back to linear `1 + z / 3.4`. Consequently, rigid ideal-B-DNA screw sliding on `1GT0` misses 5 cross-TF collisions (`delta = +1..+5 bp`) where the real bent helix brings SOX2 closer to OCT1 than an ideal straight duplex predicts.
3. **Inner-loop vs. outer-barrel angular anisotropy (`4L0Y` `RUNX1_self` at `delta = ±3 bp`):** These are the `2/30` self-flank misses (`self_flank_recall = 0.9333`). RUNX1 has a large outer β-barrel at `r ≈ 25–42 Å` giving a narrow 90%-atom angular half-span (`32.2°`), whereas its thinner DNA-contacting loop at `r ≈ 9–14 Å` spans a wider angle and collides (`57` atom pairs `< 2.2 Å`, `min_d = 0.46 Å`) at `±3 bp` (`102.9°` helical twist). Because `dphi_gap > 15°` gates out groove clashes for opposite-face pairs, `RUNX1_self` at `±3 bp` is under-predicted. A future refinement could record inner (`r < 15 Å`) vs. outer (`r >= 15 Å`) angular spans separately without overfitting to this 5-complex pilot.
4. **Pilot scope:** Only 5 ternary PDB structures were evaluated here (`135` total placements). Scaling to a larger non-redundant ternary co-crystal benchmark and backfilling Row 24 + Rows 25–27 across the full `catalogue_v4` / `tiered_atlas` corpus remain future work.
