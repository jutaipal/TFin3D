# All-Atom Grazing-Zone Interface & DNA Phosphate-Deformation Diagnostic Pilot

## 1. All-Atom Physical Regime Breakdown (80 Real CAP-SELEX Motifs, 0 Shared PDB)
- **Hard backbone overlap (`min Cα–Cα < 4.5 Å` or `bb < 3.5 Å`):** `18/80` (`22.5%`) — requires DNA bending / domain rearrangement.
- **Side-chain grazing zone (`Cα >= 4.5 Å`, `heavy < 5.0 Å`):** `23/80` (`28.8%`) — local `χ1` side-chain repacking relieves **`89.2%`** of rigid side-chain steric clash energy on clashing grazing cases.
- **Non-contacting DBDs (`min heavy >= 5.0 Å`):** `39/80` (`48.8%`) — zero direct DBD–DBD atomic contact; cooperativity must be DNA-mediated (phosphate/groove deformation), long-range electrostatic, or via unobserved flexible tails.
- **Opposite-side helical placement (`90° <= Δφ <= 180°`):** **`53/80` (`66.2%`)**; shared overlapping experimental DNA phosphates (`>= 2`): `58/80`; opposite-strand phosphate clamping (`>= 1` shared bp): `51/80`.

## 2. Classic Opposite-Side DNA-Mediated Crystal Controls (`3WU1`, `31CY`)

| Crystal Complex | `min Cα` (Å) | `min heavy` (Å) | `Δφ` (°) | Opposite-Side? | Opposite-Strand P-Clamp BPs (`<= 5.5 Å`) | Minor Groove `W_min` Range (Å) |
|---|---:|---:|---:|---|---:|---:|
| `3WU1_ETS1+RUNX1(AML1)` | `15.65` | `7.68` | `145.8°` | `True` | `3` (`bp [6, 9, 10]`) | `10.84–17.05` |
| `31CY_FLI1+ERG(Morgunova)` | `15.09` | `9.85` | `177.6°` | `True` | `5` (`bp [8, 9, 10, 11, 12]`) | `9.49–17.82` |

## 3. Matched-Spacing Orientation Control Benchmark (80 CAP-SELEX Motifs, 1D Baseline = `0.500`)

| Physics Score | Within-Motif Paired AUROC | Sign-Flip `p` | Pooled AUROC |
|---|---:|---:|---:|
| `coarse_diff_c10` | **`0.6125`** | `0.0560` | `0.5795` |
| `rigid_clash` | **`0.5833`** | `0.0265` | `0.5686` |
| `repack_clash` | **`0.5729`** | `0.0318` | `0.5582` |
| `repack_clash_elec` | **`0.6396`** | `0.0008` | `0.6037` |
| `repack_phys` | **`0.6062`** | `0.0082` | `0.5886` |
| `elec_only` | **`0.6021`** | `0.0141` | `0.5759` |
| `comb_c10_elec` | **`0.6500`** | `0.0036` | `0.5875` |
| `phos_dot` | **`0.5229`** | `0.5710` | `0.5500` |
| `phos_cos` | **`0.5146`** | `0.7293` | `0.5493` |
| `groove_dot` | **`0.4854`** | `0.7708` | `0.4995` |
| `dpp_dot` | **`0.5208`** | `0.6292` | `0.5412` |
| `opp_bb_clamp` | **`0.5375`** | `0.2880` | `0.5443` |
| `bb_net` | **`0.5583`** | `0.1171` | `0.5675` |
| `comb_c10_elec_bb` | **`0.6875`** | `0.0003` | `0.6047` |

## 4. Strictly Unbiased (Orientation-Invariant) Stratified Paired AUROC

| Orientation-Invariant Stratum | `n` | `coarse_diff_c10` | `rigid_clash` | `repack_clash` | `repack_clash_elec` | `elec_only` | `comb_c10_elec` | `phos_dot` | `groove_dot` | `dpp_dot` | `bb_net` | `comb_c10_elec_bb` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tight_any4(<5A)` | 68 | `0.588` | `0.598` (`p=0.024`) | `0.586` (`p=0.029`) | `0.654` (`p=0.001`) | `0.610` (`p=0.019`) | `0.632` (`p=0.016`) | `0.520` | `0.490` | `0.542` | `0.564` | `0.681` (`p=0.001`) |
| `grazing_band_any4` | 31 | `0.581` | `0.575` | `0.565` | `0.688` (`p=0.010`) | `0.688` (`p=0.010`) | `0.677` (`p=0.031`) | `0.565` | `0.581` | `0.629` (`p=0.031`) | `0.521` | `0.774` (`p=0.001`) |
| `pfm_overlap>=2bp` | 44 | `0.477` | `0.595` (`p=0.089`) | `0.572` | `0.617` (`p=0.045`) | `0.534` | `0.515` | `0.538` | `0.432` | `0.508` | `0.591` | `0.591` |
| `shared_P_any4>=2` | 62 | `0.548` | `0.624` (`p=0.006`) | `0.602` (`p=0.013`) | `0.664` (`p=0.001`) | `0.610` (`p=0.019`) | `0.586` | `0.530` | `0.489` | `0.495` | `0.600` (`p=0.023`) | `0.634` (`p=0.021`) |
| `far_any4(>=5A)` | 12 | `0.750` | `0.500` | `0.500` | `0.556` | `0.556` | `0.750` | `0.542` | `0.458` | `0.403` | `0.528` | `0.722` |

## Limitations & Mechanistic Notes
- Rigid ideal B-DNA superposition ignores global DNA bending (`SOX`, `TBP`) and flexible N/C-terminal tails absent from DBD crystal structures.
- Single-TF crystal local phosphate shifts (`ΔP_local`) mix protein-induced deformation with DNA sequence-intrinsic shape and crystal packing forces from different oligonucleotides; by contrast, strand-specific backbone clamping (`opp_bb_clamp` / `bb_net`) and screened electrostatics (`elec_only`) are less sensitive to crystallization oligo noise.
