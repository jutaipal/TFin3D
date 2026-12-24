# PFMC2 v0.3 Structural DNA Footprints & Co-Occupancy Atlas

**Date:** 2026-12-24  
**Branch:** `pfmc2-footprint` (`main`, `pfmc2-dnaprodb`, and `pfmc2-homology-transfer` unmodified)  
**Format:** PFMC2 revision `0.3` (25 tab-separated rows, numbers-only + `ND`, no text headers)

## 1. PFMC2 v0.3 Footprint Specification (Rows 24–25)

Every `.pfmc2` v0.3 file retains Rows 1–23 unchanged (bumping Row 21 column 1 from `0.2` to `0.3`) and appends two compact, numbers-only footprint rows derived directly from 3D protein–DNA heavy-atom coordinates in the exact PFM base-1 cylindrical reference frame (`pfmc2/footprint.py`):

| Row | Width | Fields (tab-separated, numbers or `ND`) | Purpose for Co-Occupancy Scoring |
|---:|---:|---|---|
| **24** | 8 | `dna_pos_min`, `dna_pos_max`, `body_pos_min`, `body_pos_max`, `phi_start`, `phi_span`, `r_min_A`, `r_max_A` | **Dual-shell 3D cylindrical envelope:** DNA-contacting protein heavy atoms (`<= 5.0 Å` to bound duplex, capturing flanking overhangs `< 1` or `> W`) plus full-body/DBD-core `p02–p98` axial span, global PFM base-1 azimuthal wedge `[phi_start, phi_start + phi_span]` (matching Row 17 `phi`), and radial shell `[r_min_A, r_max_A]`. |
| **25** | `W` | Per-motif-column 4-bit integer mask (`0..15`, or `ND` if column unobserved/unpaired): `+1` major-groove base, `+2` minor-groove base, `+4` forward (motif-strand) sugar-phosphate backbone, `+8` reverse (partner-strand) sugar-phosphate backbone (`<= 4.5 Å` heavy-atom distance) | **Exact chemical groove/backbone occupancy:** Distinguishes same-groove steric exclusion (`(mA & mB) & 3 != 0`) from opposite-groove permissive co-occupancy (major + minor on shared bases), invariant to DNA bending/kinking (e.g. SOX4 65° kink). |

**Atom scope (dual-shell across tiers):**
- **Tier 1 (`evidence = 1`, `com_scope = 0`) & Tier 2 (`evidence = 2`, `com_scope = 0`):** DNA-contact shell uses chain heavy atoms `<= 5.0 Å` from the bound duplex (robust to extra crystal domains/tags); body shell uses the observed protein chain (`p02–p98`).
- **Tier 3 (`evidence = 3`, `com_scope = 1`):** Both Row 24 and Row 25 are computed strictly from the template's **conserved aligned DBD-core** heavy atoms projected into the query PFM base-1 frame (reversing columns and swapping backbone bits `4 ↔ 8` on `-`-strand PFM alignments). Specific base H-bond counts (Rows 5–16) remain strictly `ND`.

**Exact genomic placement transform (`score_pair_cooccupancy` in `pfmc2/footprint.py`):**
When placing a width-`W` motif on genomic window `[g0, g0 + W - 1]` (1-based on the `+` genome strand):
- **`+` strand:** axial interval `[g0 + pos_min - 1, g0 + pos_max - 1]`; genome azimuth `phi_g = (phi_start + (g0 - 1) * 34.2857°) mod 360°`; Row 25 masks as-is.
- **`-` strand:** axial interval `[g0 + W - pos_max, g0 + W - pos_min]`; genome azimuth mirrored via `phi_g = (180° - (phi_start + phi_span) + (g0 + W - 2) * 34.2857°) mod 360°`; Row 25 masks reversed with backbone bits `4 ↔ 8` swapped (major `1` and minor `2` invariant).

---

## 2. Ground-Truth Steric Clash & Co-Occupancy Benchmark

Evaluated on **58 unique real co-bound multi-chain TF–DNA crystal pairs** across **19 structurally diverse TF families** in `catalogue_v4` (`benchmark_footprint_cooccupancy.py`), comparing real native co-bound dimers (`shift = 0`, `n = 58`) plus helically screw-shifted placements (`Δg ∈ {-6, -4, -3, -2, -1, +1, +2, +3, +4, +6}` bp; total `638` placements: `301` severe all-atom clashes `>= 10` heavy-atom pairs `< 2.5 Å`, `291` zero-clash placements):

| Method / Ablation | Sensitivity (`>=10` clashes) | Specificity (`0` clashes) | Native Crystal Dimers OK (`n=58`) | F1 |
|---|---:|---:|---:|---:|
| Baseline 1a: 1D PFM window overlap (`>= 1 bp`) | 100.0% | 0.0% | 0.0% (0/58) | 67.4% |
| Baseline 1b: 1D PFM window overlap (`>= 3 bp`) | 100.0% | 0.0% | 0.0% (0/58) | 67.4% |
| Baseline 2: 1D DNA-contact span (`>= 2 bp`, no azimuth) | 83.1% | 57.4% | 37.9% (22/58) | 74.1% |
| Negative ablation: Helix-sheared `phi_local` wedge (`trim = 0.05`) | 88.0% | 49.1% | 25.9% (15/58) | 74.2% |
| **PFMC2 v0.3 Hybrid (`trim = 0.02`, global `phi`, `balanced`)** | **86.4%** | **79.0%** | **60.3% (35/58)** | **83.6%** |
| **PFMC2 v0.3 Hybrid (`trim = 0.02`, global `phi`, `strict`)** | **74.1%** | **89.7%** | **72.4% (42/58)** | **80.5%** |

**Key scientific lessons preserved from the benchmark:**
1. **Why global `phi` (matching Row 17) beats helix-following `phi_local` for rigid DBDs:** A globular DBD does not twist at `34.3°/bp` along its 8–10 bp axial shadow; subtracting `B_TWIST * (pos - 1)` sheared rigid-domain wedges to `230–295°` and dropped specificity to `49.1%`. Keeping Row 24's azimuthal wedge in the global PFM base-1 frame (same frame as Row 17) boosted specificity to `89.7%` (`strict`) / `79.0%` (`balanced`) and lifted `F1` to `83.6%`.
2. **Fundamental limit of single-monomer envelopes on domain-swapped dimers:** Nearly all remaining native-dimer false clashes in `strict` mode (`12–14/58`) are obligate intertwined / domain-swapped homodimers (`MEF2A`/`SRF` MADS-box `8/58`, `MAX`/`SREBF1` bHLH `3/58`, `NRF1`, `HNF4A` LBD) whose monomers physically interleave into a single shared globular fold. Non-intertwined independent-DBD dimers (`ETS`, `NR`, `Forkhead`, `bZIP`, `IRF`, `HSF`, `TBX`, `DM`, `CP2`, `MEIS`, `NFAT/NFKB`, `POU`, `SMAD`, `HNF1A`) are cleanly separated.
3. **Why `trim = 0.02` (`p02–p98`) beats `0.00` and `0.05`:** Untrimmed `min/max` (`0.00`) lets single flexible tail atoms degrade specificity (`63.6%`), while `0.05` over-trims the DBD azimuth on multi-domain constructs (`Sens = 54.8%`). `p02–p98` balances both (`F1 = 83.6%`).

---

## 3. Unified Tier 1–3 PFMC2 v0.3 Atlas Summary (`pfmc2/atlas_v03/`)

Built directly from cached experimental coordinates across all 159 clean covered motifs (`121` human TFs) in `77.0 s` (`build_v03_atlas.py`):

- **Validated PFMC2 v0.3 files emitted:** **415 / 415 PASS (0 errors)**
  - Tier 1 (`evidence = 1`, exact human): **227 files** across **66 motifs**
  - Tier 2 (`evidence = 2`, verified ortholog): **31 files** across **13 motifs**
  - Tier 3 (`evidence = 3`, gated paralog DBD-core): **157 files** across **80 motifs**
- **Overhang prevalence (`n = 355` symmetry representatives):** **`63.9%` (`227/355`)** have DNA-contact footprints (`<= 5.0 Å`) extending beyond the PFM `[1..W]` edges — confirming that a PFM-clipped footprint alone would miss flanking steric exclusion in nearly two-thirds of TF–DNA complexes.
- **Global medians (`n = 355` reps):** DNA-contact span `8.22 bp`, body `p02–p98` span `8.64 bp`, global azimuthal span `135.6°`, outer radius `r_max = 29.1 Å`.

### Per-Family Structural Footprint Signatures (`n = 355` symmetry reps)

| Family | Reps | Median DNA Span (bp) | Median `phi_span` (°) | Median Major Cols | Median Minor Cols | Structural Interpretation |
|---|---:|---:|---:|---:|---:|---|
| Nuclear receptor | 67 | 7.6 | 130.3° | 6.0 | 0.0 | Pure major-groove recognition helix |
| Homeodomain | 58 | 8.0 | 135.6° | 5.0 | 3.0 | Major-groove α3 + N-terminal minor-groove arm |
| POU | 35 | 7.9 | 136.8° | 6.0 | 0.0 | Major-groove bipartite recognition |
| Ets | 29 | 9.0 | 148.0° | 7.0 | 0.0 | Major-groove winged HTH |
| bZIP | 21 | 7.1 | 169.6° | 8.0 | 0.0 | Major-groove scissor α-helix |
| IRF | 18 | 12.2 | 113.7° | 6.0 | 0.0 | Extended major-groove + flanking loop contacts |
| Forkhead | 14 | 9.9 | 110.7° | 6.0 | 0.0 | Major-groove winged helix |
| MADS | 14 | 8.0 | 134.3° | 2.0 | 5.0 | Minor-groove primary binder |
| TBX | 9 | 9.7 | 149.0° | 3.0 | 5.0 | Major + deep C-terminal minor-groove helix |
| EBF | 8 | 15.1 | 121.1° | 6.0 | 5.0 | Wide bipartite dimer contacting both grooves |
| HMG (SOX) | 7 | 11.4 | 168.1° | 2.0 | 7.0 | Minor-groove binder + 2-bp intercalation kink |
| HSF | 7 | 8.3 | 95.2° | 7.0 | 0.0 | Compact major-groove HTH |
| MEIS | 7 | 6.7 | 117.1° | 6.0 | 0.0 | Compact TALE major-groove homeodomain |
| C2H2 ZF | 6 | 9.9 | 302.1° | 11.0 | 1.0 | Multi-finger helix wrapping 302° around major groove |

- **Unit tests (`unit_tests.log`):** **30 tests run (28 passed, 2 skipped for optional external files), 0 failures**, verifying opposite-groove co-occupancy vs same-groove clash, exact reverse-complement duplex invariance, flanking overhang clash detection outside PFM windows, Tier-3 `-`-strand footprint flipping, and PFMC2 v0.3 write/read/validate round-trips.

---

## 4. Usage for Downstream Motif-Matching Co-Occupancy Scoring

```python
from footprint import read_pfmc2_footprint, score_pair_cooccupancy

fp_a = read_pfmc2_footprint("pfmc2/atlas_v03/tier2/SOX4_ID-3423/SOX4_3U2B_t2.pfmc2")
fp_b = read_pfmc2_footprint("pfmc2/atlas_v03/tier1/SPI1_ID-0123/SPI1_8E3K.pfmc2")

# Evaluate genomic motif matches at 1-based '+' strand windows g_start_a, g_start_b
res = score_pair_cooccupancy(fp_a, 100, "+", fp_b, 108, "-", mode="balanced")
# res -> {'status': ..., 'is_clash': ..., 'groove_clash_bp': ..., 'opposite_groove_bp': ...,
#         'dna_overlap_bp': ..., 'body_overlap_bp': ..., 'phi_overlap_deg': ..., 'r_overlap_A': ...}
```

All 415 validated v0.3 files are indexed in [`atlas_v03_index.tsv`](atlas_v03_index.tsv) with summary metrics in [`audit_v03.json`](audit_v03.json).
