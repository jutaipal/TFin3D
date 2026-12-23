# Full human HT-SELEX representative catalogue extraction (v0.4.0 / PFMC2 v0.2) — 2026-12-23

**Outcome:** **401 / 401** representative human HT-SELEX motifs (297 unique human TF gene symbols from Osmala/Taipale Lab `metadata_final.tsv`) completed and **492 / 492** generated `.pfmc2` v0.2 files (347 mapped binding modes + 145 retained unmapped structures) passed independent source validation.

Run configuration: `generate_pfmc2.py` v0.4.0, `.pfmc2` format revision `0.2` (23 rows with compact numbers-only Row 22 and Row 23 fit stats), `batch_pfmc2.py` with atomic shared cache, Python 3.12.16, NumPy 2.5.5, Biopython 1.89, `--max-candidates 5`, `--min-score 0.0`, `--min-overlap 6`, `--min-info-fraction 0.7`, `--orientation-gap-bits 0.5`, `--shuffles 200`, `--shuffle-seed 42`, `--shuffled-controls 1`, `--workers 8`, `--timeout 240`.

## Summary: separate retrieval, mapping, annotation and shuffled-control coverage

| Stage | Human TFs (of 297) | Representative motifs (of 401) | Motif–structure pairs (of 307 retained) | Modes / cells |
|---|---:|---:|---:|---|
| **Retrieval (exact human TF–DNA PDBs)** | **87 (29.3%)** | **134 (33.4%)** | **307 retained** (214 unique PDBs: 208 DNAproDB, 6 PDB-only fallback, 13 symmetry-remapped) | 297 DNAproDB pairs, 10 PDB-fallback pairs, 16 symmetry-remapped pairs |
| **Mapping — real PFMs (`score >= 0`)** | **70 (23.6%; 80.5% of retrieved)** | **85 (21.2%; 63.4% of retrieved)** | **162 (52.8%)** (49 partial, 150 geom OK, 12 bent/nucleosome geom failed → `ND`, 145 retained unmapped → `ND`) | 347 modes (282 distinct symmetry clusters; 94 partial; 329 geom OK) |
| **Mapping — real PFMs (`empirical_p <= 0.05`)** | **56 (18.9%; 64.4% of retrieved)** | **67 (16.7%; 50.0% of retrieved)** | **123 (40.1%)** | 265 / 347 modes (76.4%) |
| **Mapping — shuffled-PFM controls (`score >= 0`)** | — | 31 / 134 retrieved motifs | **55 / 307 (17.9%)** falsely mapped | Confirms raw `score >= 0` is insufficient for specificity |
| **Mapping — shuffled-PFM controls (`p <= 0.05`)** | — | 8 / 134 retrieved motifs | **15 / 307 (4.89%)** falsely significant | Matches theoretical 5.0% calibration across the full catalogue |
| **Annotation (DNAproDB base-groove H bonds)** | **70 (23.6%)** | **85 (21.2%)** | **162 / 162 mapped pairs** (343 / 347 modes with ≥1 base cell) | **16,864 / 18,180 (92.8%)** base-groove cells evaluated; **1,508** direct base H bonds (8 backbone rows + unobserved/unpaired/mismatched/unknown-moiety cells remain `ND`) |

See [manifest.tsv](manifest.tsv), [retrieval_coverage.tsv](run/retrieval_coverage.tsv), [mapping_coverage.tsv](run/mapping_coverage.tsv), [annotation_coverage.tsv](run/annotation_coverage.tsv), [shuffled_controls.tsv](run/shuffled_controls.tsv), and [shuffled_controls_detail.json](shuffled_controls_detail.json).

## PFMC2 v0.2 fit-stat diagnostics (Rows 22–23)

Across the 329 geometry-valid mapped modes:
- **Straight-axis RMS deviation (`axis_rms_A`, Row 23 col 3):** median `3.14 Å`, 90th percentile `4.11 Å`, max `6.79 Å`. Immediately flags strongly curved straight-axis fits without external JSON lookup—for example `IRF3` (`ID-3453`, `2O6G`: `score = 22.11` bits, `p = 0.0050`, `axis_rms_A = 6.79 Å` on the long curved IFN-β enhanceosome) and `CRX` (`ID-3006`, `9B8U`: `axis_rms_A = 5.44 Å`, `mean_rise_A = 2.76 Å`, `p = 0.0796`).
- **Mean axial rise (`mean_rise_A`, Row 23 col 4):** median `3.28 Å/bp`, 10th–90th percentile `3.17–3.42 Å/bp`.
- **Structure resolution (`resolution_A`, Row 23 col 1):** `n = 340` X-ray/cryo-EM modes (9 NMR modes marked `ND`), median `2.58 Å`, range `0.95–4.10 Å`.

## Coverage by TF family (top families by calibrated `p <= 0.05` motifs)

| Family | Representative motifs | Retrieved (`>=1` human PDB) | Mapped (`score >= 0`) | Calibrated (`p <= 0.05`) |
|---|---:|---:|---:|---:|
| Nuclear receptor | 18 | 13 | 8 | 8 |
| Ets | 19 | 13 | 7 | 7 |
| Nuclear_receptor | 14 | 9 | 6 | 6 |
| Forkhead | 21 | 10 | 7 | 5 |
| Homeodomain | 49 | 10 | 7 | 5 |
| POU | 15 | 9 | 6 | 4 |
| bZIP | 18 | 6 | 6 | 4 |
| C2H2 ZF | 29 | 7 | 5 | 3 |
| IRF | 7 | 4 | 3 | 3 |
| bHLH | 16 | 3 | 3 | 3 |
| HSF | 5 | 3 | 2 | 2 |
| MADS | 3 | 3 | 3 | 2 |
| TBX | 11 | 3 | 2 | 2 |
| MEIS | 3 | 2 | 2 | 2 |

## Edge cases & negative findings preserved

1. **DNAproDB `None` moiety bug caught & fixed (`CENPB 1HLV`):** One H-bond record in DNAproDB for `1HLV` carried `nuc_moiety: null`. Normalized missing moieties to `"ND"` and kept the affected nucleotide's base-groove cells `"ND"` conservatively rather than undercounting; `CENPB ID-0058` then mapped and validated cleanly (`401/401`).
2. **Live PDB-only fallback structures (6 unique PDBs / 10 motif–structure pairs):** `9VRQ` (`FOXC2`), `8ZZZ` (`NR5A2`), `3CMY` (`PAX3`), `9A0R` (`TEAD1`), `28KE` and `8EBT` (`XPA`) were absent from DNAproDB (`found 0`). All 10 pairs executed PDB fallback cleanly and were retained with `ND` for unknown contacts/geometry (e.g. `8ZZZ` and `9A0R` lacked downloadable mmCIF/assembly coordinates; `8EBT` lacked a canonical duplex; `3CMY` lacked a valid motif window; `9VRQ` had a non-contacting 3.60-bit hit).
3. **Modified-base DNA (`EGR1`):** All 4 human EGR1 PDB structures (`4R2A`, `4R2C`, `4R2D`, `4X9J`) carry modified/methylated nucleotides inside the core recognition sequence and are retained unmapped (`ND`) rather than silently conflating modified bases with canonical `A/C/G/T`.
4. **Bent / nucleosomal DNA:** 12 mapped motif–structure pairs (18 modes) failed straight-axis monotonicity and are retained with `ND` geometry while preserving their DNAproDB base-groove H-bond counts.
5. **Limitations:** Bounded to `--max-candidates 5` per motif (not exhaustive for TFs with >5 PDBs), uses the current public Osmala GitHub metadata (not a pinned Zenodo DOI), still leaves the 8 backbone groove rows `ND` pending groove-splitting validation, and does not substitute non-human orthologs (accounting for the 210/297 human TFs with 0 retrieved exact-human TF–DNA structures).
