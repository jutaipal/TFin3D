# Twenty-TF feasibility pilot v0.3.0 (DNAproDB-first + PDB fallback + shuffled-PFM controls) — 2026-12-23

**Outcome:** All 20/20 manifest jobs completed and all 81/81 generated `.pfmc2` records (63 mapped binding modes + 18 retained unmapped structures across 46 retrieved exact-human TF–DNA structures) passed independent source validation. No full-scale 401-motif computation was started.

Run configuration: `generate_pfmc2.py` v0.3.0, `batch_pfmc2.py`, Python 3.12.16, NumPy 2.5.5, Biopython 1.89, `--max-candidates 3`, `--min-score 0.0`, `--min-overlap 6`, `--min-info-fraction 0.7`, `--orientation-gap-bits 0.5`, `--shuffles 200`, `--shuffle-seed 42`, `--shuffled-controls 5`, `--workers 6`, `--timeout 180`.

## Summary: separate retrieval, mapping and annotation coverage

| Stage | v0.2.0 pilot (2026-12-21) | v0.3.0 pilot — Real PFMs | v0.3.0 pilot — Shuffled-PFM controls (5 reps/TF) |
|---|---:|---:|---:|
| **Retrieval (TFs with exact-human TF–DNA PDBs)** | 18/20 searched (2 empty; 4 mouse-only hits in top 3) | **18/20 TFs (90.0%)**; **46/46 structures retained** (46 DNAproDB, 0 live PDB-fallback, 5 symmetry-remapped) | Same 46 structures × 5 reps = 230 structure evaluations |
| **Mapping — uncalibrated (`score >= 0`)** | 3/20 TFs (15.0%); 3 structures | **15/20 TFs (75.0%; 15/18 retrieved)**; **28/46 structures (60.9%)**; 63 modes (48 distinct symmetry clusters; 12 partial modes / 6 structs; 25 geom OK, 3 bent/nucleosome geom failed → `ND`; 18 retained unmapped → `ND`) | **45/230 structure evals (19.6%)**; 26/100 TF-replicates falsely mapped |
| **Mapping — shuffled-calibrated (`empirical_p <= 0.05`)** | Not evaluated | **11/20 TFs (55.0%; 11/18 retrieved)**; **19/46 structures (41.3%)**; 47/63 modes | **4/230 structure evals (1.74%)**; 3/100 TF-replicates falsely significant |
| **Annotation (DNAproDB base-groove H bonds)** | 3/20 TFs; 160/168 cells (95.2%) | **15/20 TFs**; **28/28 mapped structures** (63/63 modes); **2,984/3,236 base-groove cells (92.2%)**; 301 direct base H bonds (all 8 backbone groove rows + unobserved partial/unpaired/mismatched cells remain `ND`) | 45/230 structure evals (100% of falsely mapped controls had DNAproDB cells, demonstrating annotation alone does not prove motif specificity) |

See [retrieval_coverage.tsv](run/retrieval_coverage.tsv), [mapping_coverage.tsv](run/mapping_coverage.tsv), [annotation_coverage.tsv](run/annotation_coverage.tsv), [shuffled_controls.tsv](run/shuffled_controls.tsv), and [shuffled_controls_detail.json](shuffled_controls_detail.json).

## Retrieval coverage (18/20 TFs; 46 retained structures)

Resolving human TF symbols via reviewed human UniProt accessions (`organism_id:9606 AND reviewed:true`) plus human RCSB gene queries recovered verified exact-human TF–DNA structures for **18/20 TFs**:

- Recovered **ESR1** (`P03372`: `1HCQ`, `4AA6`), **POU2F1** (`P14859`: `1CQT`, `1E3O`, `1GT0`), **NFKB1** (`P19838`: `1SVC`, `2O61`, `3GUT`), and **GATA3** (`P23771`: `4HC7`, `4HC9`, `4HCA`), whose human PDB entities previously lacked `rcsb_gene_name` annotations or were masked behind mouse orthologs.
- **SOX4** (`Q06945`) and **TBX21** (`Q9UL17`) genuinely have **0** exact-human TF–DNA structures in PDB (previously retrieved `3U2B` and `5T1J` are *Mus musculus* orthologs, taxonomy 10090, and are not substituted).
- **46/46** retrieved structures had DNAproDB records. Five had symmetry-generated biological assemblies (`CREB1 5ZK1`, `HSF1 5D5U`, `MAX 1AN2`, `NFKB1 1SVC`, `POU2F1 1E3O`) whose remapped assembly chains were verified to sub-0.01 Å against RCSB `{pdb}-assembly1.cif.gz`.
- Because all 46 pilot structures existed in DNAproDB, the PDB-fallback path was verified explicitly by running `MAX 1AN2` (a symmetry-generated assembly duplex) with DNAproDB disabled ([pdb_fallback_check.log](pdb_fallback_check.log)): 3D coordinates matched DNAproDB-primary to `0.00e+00` (`pfm_position=3.550785`, `phi=172.038589`, `r=31.756887`, `z=8.291630`) while keeping all 12 contact rows `ND`.

## Mapping coverage, symmetry orientations and shuffled-PFM controls

| TF | PDBs mapped (of retained) | Best score (bits) | Best `empirical_p` | Real sig (`p<=0.05`) | Ctrl mapped (mean / 5 reps) | Ctrl sig (`p<=0.05`, reps) | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| SPI1 | 1/1 (`8E3K`) | 16.03 | 0.0050 | 1 | 0.0 | 0/5 | Exact reproduction of v0.1/v0.2 (`pos=8.837`, `phi=349.96`, `anc=-2`) |
| CLOCK | 1/1 (`4H10`) | 10.18 | 0.0050 | 1 | 0.2 | 0/5 | Both near-tied E-box orientations enumerated (`gap=0.131` bits) |
| CREB1 | 2/2 (`5ZK1`, `5ZKO`) | 6.80 | 0.0299 | 2 | 0.4 | 1/5 | Symmetry assembly `5ZK1` agrees with ASU `5ZKO` to 0.03 bp / 0.5° |
| CTCF | 1/3 (`5K5H`) | 16.76 | 0.0050 | 1 | 0.2 | 0/5 | Partial 13/17 bp match (`IC=0.91`, `offset=-2`, `anc=-2`, 12 H bonds) |
| ESR1 | 2/2 (`1HCQ`, `4AA6`) | 24.12 | 0.0050 | 2 | 0.0 | 0/5 | Homodimer modes agree across `1HCQ`/`4AA6` (`pos=4.8–5.2` & `12.9–13.0`, `phi=189–192°`) |
| HNF1A | 3/3 (`1IC8`, `8PI7`, `8PI8`) | 15.62 | 0.0050 | 3 | 1.0 | 0/5 | Homodimer modes agree across all 3 structures (`pos≈9.0/6.9`, `phi≈214°/71°`) |
| MAX | 1/3 (`1AN2`) | 16.93 | 0.0050 | 1 | 0.0 | 0/5 | Symmetry duplex + partial 14/17 bp (`IC=0.78`); 4 modes → 1 symmetry cluster |
| MEF2A | 3/3 (`1C7U`, `1EGW`, `3KOV`) | 16.69 | 0.0050 | 3 | 0.2 | 1/5 | NMR model 1 (`1C7U`) agrees with X-ray (`1EGW`) to ~0.2 bp / ~2° |
| NFKB1 | 1/3 (`1SVC`) | 20.03 | 0.0050 | 1 | 0.0 | 0/5 | Symmetry duplex + central A:A mismatch (`ND`); 4 modes → 2 exact symmetry clusters (`pos=8.97/5.03`) |
| POU2F1 | 3/3 (`1CQT`, `1E3O`, `1GT0`) | 7.14 | 0.0249 | 2 | 1.6 | 1/5 | Partial (`1CQT`, `1E3O`) + symmetry (`1E3O`); `1GT0` SOX2-bent DNA retained with `ND` geometry (`p=0.493`) |
| SMAD3 | 2/3 (`1MHD`, `1OZJ`) | 16.28 | 0.0050 | 2 | 0.0 | 0/5 | Homodimer modes agree across `1MHD`/`1OZJ` (`pos≈7.0/3.6`, `phi≈336°/159°`) |
| FOXA1 | 3/3 (`7VOX`, `8VFY`, `8VFZ`) | 6.54 | 0.1990 | 0 | 2.4 | 0/5 | Nucleosome structures (`8VFY`, `8VFZ`, 171 bp) fail straight-axis geometry (`ND`) and fail shuffled control (`p=0.707`, 5/5 control reps hit `score>=0`) |
| GATA3 | 1/3 (`4HCA`) | 2.55 | 0.0746 | 0 | 0.8 | 0/5 | Weak partial match (`p=0.075`); controls reach `4.20` bits |
| PAX5 | 2/2 (`1K78`, `1MDM`) | 1.01 | 0.2488 | 0 | 0.6 | 0/5 | Confirms prior warning: `1MDM` (`1.01` bits, `p=0.249`) is below shuffled controls (up to `5.18` bits) |
| TFAP2A | 2/2 (`8J0K`, `8J0R`) | 6.33 | 0.0746 | 0 | 1.2 | 0/5 | Low-IC gapped palindrome (`NGCCNNNNGGCN`); reproducible dimer geometry across `8J0K`/`8J0R` (`pos≈6.7/6.9`, `phi≈123°/152°`), but 5/5 shuffled reps also exceed 0 bits |
| EGR1 | 0/3 (`4R2A`, `4R2C`, `4R2D`) | ND | ND | 0 | 0.0 | 0/5 | Retained unmapped: all 3 contain methylated/modified CpG cytosines (`5CM`/`5FC`/`5HC`) inside the core site; not silently equated to unmodified `C` |
| HSF1 | 0/3 (`5D5U`, `5D5V`, `5HDN`) | -1.92 | ND | 0 | 0.4 | 0/5 | Retained unmapped: 15-bp 3-repeat trimer HSE motif vs 2-repeat crystallized oligos |
| IRF3 | 0/3 (`1T2K`, `2O61`, `2O6G`) | -8.61 | ND | 0 | 0.0 | 0/5 | Retained unmapped: 23-bp motif vs non-consensus enhanceosome sites |
| SOX4 | 0/0 | ND | ND | 0 | 0.0 | 0/5 | No exact-human TF–DNA structures in PDB |
| TBX21 | 0/0 | ND | ND | 0 | 0.0 | 0/5 | No exact-human TF–DNA structures in PDB |

### Key negative findings & methodological lessons

1. **Uncalibrated `min_score = 0.0` is insufficient for specificity:** Across 230 shuffled-PFM control structure evaluations, **19.6% (45/230)** produced contacting alignments with `score >= 0` (driven primarily by long 171-bp nucleosome DNA and low-IC motifs). Requiring empirical shuffled-PFM calibration (`empirical_p <= 0.05`) reduced the control false-positive rate to **1.74% (4/230)** and correctly flagged `PAX5 1MDM/1K78`, `FOXA1 8VFY/8VFZ`, and `POU2F1 1GT0` as non-specific matches.
2. **Modified bases (`EGR1`) require explicit chemical-modification policy:** All 3 top EGR1 structures (`4R2A`, `4R2C`, `4R2D`) carry modified cytosines (`5CM`/`5FC`/`5HC`) inside the motif; preserving them as non-canonical prevents silent conflation with unmodified cytosine, while unmodified structures (e.g. `4X9J`, rank 4) remain retrievable when `--max-candidates` is increased.
3. **Bent / nucleosomal DNA (`8VFY`, `8VFZ`, `1GT0`):** Global straight-axis PCA fails cleanly on strongly bent or wrapped DNA; retaining these structures with `ND` coordinates preserves their DNAproDB contacts and documents the failure mode transparently. Local window-axis geometry for curved/nucleosomal DNA is a clear candidate for future evaluation.
4. **Full-scale 401-motif run not started:** Before scaling across the full catalogue, consider (a) adopting calibrated `empirical_p` filtering/flagging by default, (b) increasing `--max-candidates` (or ranking candidates by resolution / unmodified DNA / motif score), (c) deciding whether local straight-axis geometry should be added for bent/nucleosomal complexes, and (d) completing the study-to-PMID table and backbone groove annotation validation.
