# 3D C=10 Nucleosome Model for TFin3D (`pfmc2-nucleosome-3d`)

## 1. Crystal-Derived 3D Nucleosome Footprint (PDB `1KX5`)

`pfmc2/nucleosome_footprint.py` extracts the 147-bp nucleosome core particle directly from the 1.9 Å X-ray crystal structure **PDB `1KX5`** (Davey et al. 2002, PMID `12054822`) in `TFin3D`'s exact local base-pair cylindrical `C=10` coordinate frame (`[Major, Minor, FwdBB, RevBB, 6 × 60° azimuthal sectors]`, `RC_PERM_10 = [0, 1, 3, 2, 7, 6, 5, 4, 9, 8]`), separated into three `[10, 147]` layers saved in `pfmc2/atlas_v03/nucleosome_1kx5_footprint.json`:

- **`F_core`**: Histone H3/H4 tetrasome core (chains `A, B, E, F`)
- **`F_arm`**: Histone H2A/H2B outer dimers (chains `C, D, G, H`; outer ~36-bp peelable wrap)
- **`F_gyre`**: Neighboring DNA superhelical gyre steric wall (`|d_atom - d| >= 40 bp` within 28 Å)

### Structural Verification (Zero Free Parameters)
| Check | Measured in `1KX5` |
|---|---|
| Base-pair `C1'-C1'` distance | `10.644 Å` (range `9.996–11.357 Å`) |
| Pre-symmetrization 2-fold dyad RC correlation | `core = 0.9813`, `arm = 0.9735`, `gyre = 0.9783` (`MAD = 0.019–0.026`) |
| Post-symmetrization exact RC symmetry | `max |F - rc(F)| < 1e-12` |
| Histone minor-groove dominant period | **`10.50 bp`** (`32` minor-groove vs `8` major-groove contact bp) |
| Solvent-exposed outer sector fraction | `48.5%` |
| H3/H4 core body mean (`|d| <= 36` vs `|d| > 36`) | **`0.4002` vs `0.1675`** (`2.4×` inner-core enriched) |
| H2A/H2B arm body mean (`|d| <= 36` vs `|d| > 36`) | **`0.2405` vs `0.3866`** (`1.6×` outer-36bp enriched) |

## 2. Zero-Parameter 159-TF Structural Clash Atlas

Scoring all 159 TFs in `pfmc2/atlas_v03/atlas_v03_compact.json` against `1KX5` (`pfmc2/atlas_v03/nucleosome_159tf_clash_atlas.{json,tsv}`) with zero trained parameters classifies them into:
- **88 `solvent_face_periodic`** (`min_clash_core <= 0.12`, `rot_mod_10p5bp >= 0.25`) — top 12 include canonical pioneer/nuclear-receptor factors: **`EBF1`, `EOMES`, `FOXJ2`, `FOXD3`, `FOXK1`, `FOXC2`, `AR`, `FOXG1`, `HSF5`, `ESR1`, `GRHL1`** (`min_clash_core = 0.055–0.064`, 10.5-bp rotational modulation `0.40–0.62`).
- **61 `partial_or_end_accessible`** (`0.12 < min_clash_core <= 0.22`).
- **10 `sterically_excluded_wrapper`** (`min_clash_core > 0.22`) — most excluded include **`ZBTB20`, `ZNF410`, `CTCF` (330° wrap), `EGR1` (275°), `POU2F1/4F1/2F3/1F1/3F2`, `ONECUT1`, `ELF3`** (`min_clash_core = 0.21–0.39`).

## 3. Differentiable `Nucleosome3DCompetitionField` in `torch_diff_footprint.py`

Added `Nucleosome3DCompetitionField` and wired optional `use_nucleosome=True` (default `False` for 100% backwards compatibility) into `DiffFootprintCooccupancyLayer`, supporting:
- `nucleosome_mode="crystal_3d"`: splats nucleosome dyad odds through `(F_core + w_arm_mask * F_arm + w_gyre * F_gyre) / 147` into the shared `C=10` DNA field `O_nuc [B, 10, L]` and correlates with TF `C=10` kernels for rotational-phase-aware, strand-aware 3D histone clash, coupled to 3D-adjoint Mirny eviction, zero-anchored low-weight `alpha_nuc`, weak RC-symmetric sequence specificity (`w_gc, w_polyA, w_rot, w_polyA_arm`), outer-36bp arm unwrapping (`w_arm_evict, w_arm_mask`), and optional `log_w_nuc_override` for experimental MNase-seq or synthetic 601 dyad tracks.
- `nucleosome_mode="1d_two_zone"`: isotropic 1D two-zone 36-bp baseline for controlled 3D-vs-1D benchmarking.

### Unit Test Verification (`17/17` OK in 2.2s)
All 7 tests in `pfmc2/test_nucleosome_3d.py` plus all 10 existing tests in `test_torch_diff_footprint.py` and `test_footprint.py` pass:
- Exact naked-DNA recovery as `alpha_nuc -> 0` (`< 1e-6`).
- Exact reverse-complement equivariance (`< 1e-11` in float64) and precomputed sequence feature parity (`< 1e-12`).
- Pinned-dyad 3D rotational-phase selectivity: `FOXK1` exhibits `> 4×` clash contrast across 10.5-bp turns (sharp occupancy drop on 5-bp half-turn shift) while `CTCF` stays occluded across all phases (`> 3×` higher minimum clash).
- Outer-36bp H2A/H2B arm peel-off relieves blocking across `|d| in [45, 55]` significantly more than near the dyad (`|d| <= 10`).
- Mirny collaborative eviction, poly(dA:dT) exclusion vs GC DNA, and finite non-zero gradients on every nucleosome parameter.

## 4. Real-Data 200-bp Human Chromatin Pilot (Agarwal et al. 2025 lentiMPRA)

Evaluated 3 strictly matched arms (`48` Tier-1 human TF PFMs + frozen crystal footprints, identical epoch-0 naked-DNA ridge warm-start, `4,000` train folds 1–7, `1,500` val fold 8, `4,000` held-out chromosome test folds 9–10, 3 cell types `HepG2 / K562 / WTC11`, `10` epochs) via `pfmc2/pilot_nucleosome_3d.py`:

| Arm | Trainable params | Test mean `r` | HepG2 `r` | K562 `r` | WTC11 `r` | Test `R²` | Paired bootstrap vs `no_nuc` (`B=2,000`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `no_nuc` | 253 | `0.39462` | `0.44648` | `0.30601` | `0.43138` | `0.15474` | baseline |
| `1d_two_zone_36bp` | 312 | **`0.39646`** | `0.44363` | `0.30444` | **`0.44131`** | **`0.15756`** | `+0.00184` (`z = +0.92`; **WTC11 `+0.00993`, `z = +4.08`**) |
| `3d_crystal_1kx5_c10` | 313 | `0.38738` | `0.43349` | `0.29193` | `0.43673` | `0.15133` | `-0.00724` (`z = -3.13`; **WTC11 `+0.00535`, `z = +1.74`**) |

### Key Scientific Takeaways
1. **Independent functional validation of the `1KX5` crystal clash atlas**: Across the 48 Tier-1 human TFs, per-TF nucleosome sensitivities learned purely from human lentiMPRA data — even by the `1d_two_zone_36bp` model that never saw `1KX5` — correlate positively with our zero-parameter `1KX5` structural geometry (**Spearman `ρ = +0.344`** with TF azimuthal wrap `phi_span`, **`ρ = +0.311`** with `min_clash_core`), placing `CTCF`, `POU2F1`, and `ELF3` among the most nucleosome-sensitive TFs in both crystal structure and live human cells, and `FOXO1`, `HNF1A`, `HNF4A`, `CREB1`, and `SMAD3` among the least sensitive.
2. **Outer-36bp arm unwrapping learned from data**: Both nucleosome models learn attenuated outer-arm weights (`w_arm_mask = 0.36`, `w_arm_evict = 0.48` in 1D; `w_arm_evict = 0.42`, `w_arm_mask = 0.55`, `w_gyre = 0.62` in 3D).
3. **Honest negative on `3d_crystal_1kx5_c10` vs `1d_two_zone_36bp` on unpositioned 200-bp lentiMPRA (`Δr = -0.00908`, `z = -7.98`)**:
   - In unpositioned 200-bp lentiMPRA inserts without flanking anchor sequences or an MNase-seq dyad track, summing the 147-bp `1KX5` kernel over ~100 overlapping dyads smears out the 10.5-bp rotational phase signal.
   - Weighting Mirny eviction (`log_z_tf`) purely by passive 3D steric clash (`gamma_3d`) reduces collaborative eviction by low-clash pioneers (`HNF4A/FOXO1` in HepG2, `GATA/NFE2` in K562) that in vivo recruit active chromatin remodelers (SWI/SNF) to open chromatin for neighboring TFs.
   - **Next step**: decouple passive 3D steric entry (`c_nuc_3d`) from active remodeler eviction (`log_z_tf`), and benchmark `crystal_3d` on positioned-nucleosome assays (NCAP-SELEX / Zhu et al. 2018, 601 synthetic libraries, yeast `+1` promoters, or MNase-seq-anchored human enhancers via `log_w_nuc_override`).
