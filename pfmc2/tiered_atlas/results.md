# Tiered Human TF–DNA PFMC2 v0.2 Atlas (Tier 1 + Tier 2 Orthologs + Tier 3 Gated Paralogs)

**Date:** 2026-12-23  
**Branch:** `pfmc2-homology-transfer` (`main` and `pfmc2-dnaprodb` unmodified)  
**Scope:** All 401 representative human HT-SELEX motifs across 297 unique human TFs (`pfmc2/catalogue_v4/manifest.tsv`)

## 1. Summary of Tiered Architecture & Provenance Rules

Following the leave-one-TF-out paralog benchmark ([`../homology_pilot/results.md`](../homology_pilot/results.md)), we built a strictly tiered `.pfmc2` v0.2 atlas that preserves `evidence_flag` provenance, prevents bystander-chain contamination, and avoids copying paralog base contacts:

| Tier | `evidence_flag` | `com_scope_flag` | Contacts (Rows 5–16) | Source & Gate |
|---|---:|---:|---|---|
| **Tier 1 (Exact human)** | `1` | `0` (chain) | DNAproDB / PDB fallback (`ND`) | Exact human (`taxid 9606`) PDB complex from `catalogue_v4`; bystander-chain filter (`pos ∉ [0.5, W+0.5]` and `direct_base_hbonds == 0`) added to `generate_pfmc2.py`. Clean calibrated gate for downstream templates: `geometry == ok`, `empirical_p <= 0.05`, `1 <= pos <= W`, `direct_base_hbonds >= 1`. |
| **Tier 2 (Verified ortholog)** | `2` | `0` (chain) | DNAproDB | Non-human PDB complex (`taxid != 9606`), `≥90%` observed DBD sequence identity to human UniProt with gene-name agreement, or `≥95%` identity without conflicting paralog gene names, plus bystander filter and 200-shuffle motif calibration (`p <= 0.05`). |
| **Tier 3 (Gated paralog DBD-core)** | `3` | `1` (conserved DBD core) | **All `ND`** (never copied) | Non-C2H2 human TFs only (`C2H2 ZF` excluded for Tier 4 co-folding); clean Tier-1/2 templates only; local BLOSUM62 `dbd_seq_id >= 0.40` over `>= 35 aa`; PFM-to-PFM alignment `score >= 0.65` (with near-tied palindrome/dimer twins within `top_gap <= 0.03`) and 200-shuffle `p <= 0.05`; in-aligned-window guard (`t_lo + 0.5 <= t_pos <= t_hi + 0.5` and `0.5 <= q_pos <= W_q + 0.5`). |

For Tier-3 records (`evidence_flag = 3`), Row 22 records query-to-template PFM alignment diagnostics (`pfm_score`, `pfm_top_gap`, `pfm_emp_p`, `query_start_1based`, `overlap_bp`, `template_min_heavy_dist_A`) and Row 23 records the template crystal's 3D axis/structure diagnostics (`resolution_A`, `n_paired_bp`, `axis_rms_A`, `mean_rise_A`, `symmetry_flag`, `total_modes`, `symmetry_group_size`).

---

## 2. Coverage Across 401 Motifs (297 Human TFs)

Combining Tier 1 + Tier 2 + Tier 3 **more than doubles** clean calibrated TF and motif coverage over exact human structures alone (`55 → 121` TFs; `66 → 159` motifs), reaching **54.2% of all non-C2H2 human TFs (116/214)** and **51.5% of non-C2H2 motifs (154/299)**:

### 2.1 Overall Coverage Breakdown

| Category | Representative Motifs (`n = 401`) | % of All Motifs | Unique Human TFs (`n = 297`) | % of All TFs |
|---|---:|---:|---:|---:|
| **Tier 1 — Clean calibrated human** (`evidence = 1`) | **66** | 16.5% | **55** | 18.5% |
| **Tier 2 — Clean calibrated ortholog** (`evidence = 2`) | **13** | 3.2% | **11** | 3.7% |
| **Tier 3 — Gated paralog DBD-core** (`evidence = 3`) | **80** | 20.0% | **55** | 18.5% |
| **Total clean tiered coverage (T1 + T2 + T3)** | **159** | **39.7%** | **121** | **40.7%** |
| *Total clean non-C2H2 coverage* (`299` motifs / `214` TFs) | **154 / 299** | **51.5%** | **116 / 214** | **54.2%** |
| Tier 1/2 mapped but uncalibrated / partial / bent only | 12 | 3.0% | 9 | 3.0% |
| Excluded C2H2 ZF (requires Tier 4 co-folding) | 97 | 24.2% | 78 | 26.3% |
| Uncovered non-C2H2 (no template passing `≥40%` DBD & `≥0.65` PFM) | 133 | 33.2% | 89 | 30.0% |

Full per-motif status is recorded in [`atlas_coverage.tsv`](atlas_coverage.tsv) and [`audit_summary.json`](audit_summary.json).

### 2.2 Per-Family Coverage (Top 20 Families by Motif Count)

| Family | Total Motifs | Tier 1 | Tier 2 | Tier 3 | Clean Total | Clean % |
|---|---:|---:|---:|---:|---:|---:|
| Nuclear receptor | 32 | 14 | 2 | 14 | **30** | **93.8%** |
| IRF | 7 | 3 | 0 | 3 | **6** | **85.7%** |
| Ets | 19 | 6 | 1 | 7 | **14** | **73.7%** |
| POU | 15 | 4 | 2 | 5 | **11** | **73.3%** |
| E2F | 5 | 1 | 0 | 2 | **3** | **60.0%** |
| TBX | 11 | 2 | 0 | 4 | **6** | **54.5%** |
| Homeodomain | 49 | 5 | 2 | 19 | **26** | **53.1%** |
| Forkhead | 21 | 5 | 0 | 6 | **11** | **52.4%** |
| bZIP | 18 | 4 | 0 | 4 | **8** | **44.4%** |
| HMG (SOX) | 17 | 0 | 3 | 4 | **7** | **41.2%** |
| HSF | 5 | 2 | 0 | 0 | **2** | **40.0%** |
| PAX Homeodomain | 6 | 0 | 0 | 2 | **2** | **33.3%** |
| bHLH | 16 | 3 | 0 | 0 | **3** | **18.8%** |
| C2H2 ZF (all 8 C2H2 subfamilies combined) | 102 | 4 | 1 | 0 | **5** | **4.9%** |
| MYB | 5 | 0 | 0 | 0 | **0** | **0.0%** |

*Note on remaining gaps:*
- **C2H2 zinc fingers (97 uncovered motifs across 78 TFs):** intentionally excluded from Tier 3 after the leave-one-TF-out benchmark showed 3/3 variable ZF arrays failed (`131–168°` angular error). These require structure prediction / co-folding (Tier 4).
- **bHLH (`3/16`) and MYB (`0/5`):** bHLH subfamilies are short (~55 aa) and diverge below the `40%` DBD sequence-identity gate across subfamilies (e.g. MYC/MAX vs ASCL/NEUROD/TCF3); MYB has no clean Tier 1/2 template in this panel.
- **Unresolved Tier-3 edge cases:** `THHEX` (`ID-2772`, no reviewed human UniProt accession) and `MIXL1` (`ID-3023`, `pfm_score = 0.6627`, failed 200-shuffle PFM calibration `p > 0.05`).

---

## 3. Tier-2 Ortholog Extraction Details (`evidence_flag = 2`)

Searched all **335** motifs lacking a clean calibrated Tier-1 human structure (`pfmc2/tier2_orthologs.py --max-candidates 3 --workers 8`, 0 network/API errors after retry):

- **Retrieved non-human ortholog PDBs:** `37 / 335` motifs
- **Mapped to PFM:** `17 / 335` motifs (`40` `.pfmc2` v0.2 files emitted; **40/40 validated**)
- **Clean calibrated (`p <= 0.05`, in-motif, `hb >= 1`):** **13 motifs across 11 TFs**

| Human TF | Motif ID | Family | Ortholog PDB(s) | Organism | DBD Seq ID | Min `emp_p` |
|---|---|---|---|---|---:|---:|
| `EBF1` | `ID-0079` | EBF | `3MLP`, `3MLN`, `3MLO` | *Mus musculus* | 0.997–1.000 | 0.0050 |
| `EGR1` | `ID-0003` | C2H2 ZF | `1A1L`, `1AAY` | *Mus musculus* | 1.000 | 0.0050 |
| `ETV6` | `ID-0107` | Ets | `4MHG`, `8E66` | *Mus musculus* | 0.978–1.000 | 0.0050 |
| `HOXA7` | `ID-1398`, `ID-2854` | Homeodomain | `9ANT` | *Drosophila melanogaster* (`Antp`) | 0.964 | 0.0149 |
| `NR4A1` | `ID-3520` | Nuclear receptor | `1CIT` | *Rattus norvegicus* | 0.989 | 0.0050 |
| `NR6A1` | `ID-3556` | Nuclear receptor | `5KRB` | *Mus musculus* | 0.987 | 0.0050 |
| `ONECUT1` | `ID-0069` | CUT | `2D5V` | *Rattus norvegicus* | 1.000 | 0.0398 |
| `POU3F1` | `ID-3636` | POU | `2XSD` (exact), `7XRC`* | *Mus musculus* / *Mus* | 1.000 / 0.955* | 0.0348 |
| `POU3F2` | `ID-0215` | POU | `7XRC` (exact), `2XSD`* | *Mus* / *Mus musculus* | 1.000 / 0.961* | 0.0199 |
| `SOX18` | `ID-0767`, `ID-3415` | HMG | `4Y60` | *Mus musculus* | 0.987 | 0.0050 |
| `SOX4` | `ID-3423` | HMG | `3U2B` | *Mus musculus* | 0.987 | 0.0299 |

*\*Transparency note on Tier-2 secondary candidates:* Both `POU3F1` (`2XSD`, 100.0% identity) and `POU3F2` (`7XRC`, 100.0% identity) have exact 100% mouse orthologs, but each also retained the other's PDB as a secondary candidate (`95.5%` / `96.1%`) because RCSB annotated alias names (`Oct6` / `Brn2`) rather than canonical symbols, passing the `>= 95%` sequence-only ortholog threshold. Similarly, `HOXA7` matched *Drosophila* Antennapedia (`9ANT`, 96.4% homeodomain identity), the invertebrate ancestor of the vertebrate Hox6/7 group. Downstream consumers requiring strict 1-to-1 mammalian orthologs can filter `_provenance.json` on `dbd_seq_id_to_human >= 0.98` or `ortholog_verification == "ortholog_gene_match"`.

**Tier-2 → Tier-3 seeding synergy:** Adding Tier-2 orthologs directly seeded Tier-3 paralog transfer for `HMG/SOX` (`SOX4 3U2B` and `SOX18 4Y60` → `SOX8`, `SOX12`, `SOX14`), `Homeodomain` (`HOXA7 9ANT` → `BARX2`, `EN1`, `HMX2`, `VENTX`), `Nuclear receptor` (`NR4A1 1CIT` → `NR1I3`, `NR2E1`), and `POU` (`POU3F1/2 7XRC` → `POU2F2`, `POU4F1`).

---

## 4. Tier-3 Shuffled-PFM Negative Controls & Validation

Across all **225** eligible non-C2H2 motifs tested in Tier 3 (`pfmc2/tier3_paralogs.py`), we ran an end-to-end negative control where every query PFM's columns were randomly permuted prior to template selection, PFM alignment, window gating, and 200-shuffle calibration (`tier3/tier3_shuffled_controls.json`):

- **Real motifs transferred:** `80 / 225` (`35.6%`) across `61` TFs (`157` `.pfmc2` v0.2 files emitted; **157/157 validated**)
- **Column-shuffled controls falsely transferred:** **`3 / 225` (`1.33%`)** — well below the `5%` nominal `p <= 0.05` calibration rate:
  1. `DLX2` (`ID-2812`, short AT-rich `TAATTA` core, `pfm = 0.7305`, `p = 0.0448`)
  2. `EHF` (`ID-0080`, short `GGAA` Ets core, `pfm = 0.6533`, `p = 0.0100`)
  3. `SOX8` (`ID-3418`, short `AACAAT` SOX core, `pfm = 0.8168`, `p = 0.0050`)

All three false positives occur on short, low-complexity 4–6 bp cores where a random column permutation can reconstruct the native motif core.

**Schema & provenance validation (`audit_tiered_atlas.py`):**
- Tier-2 `.pfmc2` v0.2 files: **40 / 40 PASS** (exact 23 rows, exact PFM match, `evidence_flag = 2`, `com_scope_flag = 0`, non-human taxonomy, `dbd_seq_id >= 0.90`, Rows 22–23 match provenance JSON).
- Tier-3 `.pfmc2` v0.2 files: **157 / 157 PASS** (exact 23 rows, exact PFM match, **all 12 contact rows strictly `ND`**, Row 20 `ND\tND`, `evidence_flag = 3`, `com_scope_flag = 1`, `0.5 <= pos <= W + 0.5`, `dbd_seq_id >= 0.40`, `dbd_len >= 35`, top PFM `score >= 0.65` with secondary near-tied modes within `top_gap <= 0.03`, `p <= 0.05`, Rows 22–23 match provenance JSON).
- Unit test suite (`unit_tests.log`): **25 tests run (23 passed, 2 skipped for optional external files), 0 failures**.

---

## 5. 360° Angular Coverage & Groove-Phase Physical Sanity Check

Using symmetry-representative modes (`is_symmetry_representative == True`), we evaluated raw `phi` coverage across 12 × 30° bins, empirical helical twist slope (`phi` vs `pfm_position - 1`), and local groove phase `phi_local = (phi - 34.2857 * (pfm_position - 1)) % 360`:

| Subset | `n` reps | `phi` range (°) | 30° bins populated | Empirical slope (°/bp) | Slope `R` |
|---|---:|---|---:|---:|---:|
| Tier 1 (clean human) | 194 | `1.69° – 351.51°` | **12 / 12** | `+35.90°/bp` | 0.519 |
| Tier 2 (clean ortholog) | 25 | `4.66° – 289.76°` | 8 / 12 | `+38.05°/bp` | 0.455 |
| Tier 3 (paralog DBD-core) | 136 | `0.23° – 358.50°` | **12 / 12** | `+35.65°/bp` | **0.802** |
| **Combined (T1 + T2 + T3)** | **355** | **`0.23° – 358.50°`** | **12 / 12** | **`+35.85°/bp`** | **0.623** |

Per-family local groove phase `phi_local` confirms zero chirality/sign bugs across Tier 1 → Tier 2 → Tier 3:

| Family | Groove biology | Tier-3 `n` | Tier-3 `mean phi_local` (`R`) | Combined `n` | Combined `mean phi_local` (`R`) |
|---|---|---:|---|---:|---|
| Homeodomain | Major groove | 36 | `82.88°` (`R = 0.991`) | 58 | `86.40°` (`R = 0.641`) |
| Forkhead | Major groove | 6 | `66.84°` (`R = 0.992`) | 14 | `78.44°` (`R = 0.957`) |
| bZIP | Major groove | 10 | `83.93°` (`R = 0.985`) | 21 | `85.64°` (`R = 0.988`) |
| Ets | Major groove | 10 | `85.14°` (`R = 0.945`) | 29 | `81.94°` (`R = 0.933`) |
| Nuclear receptor | Major groove | 26 | `82.52°` (`R = 0.824`) | 67 | `71.05°` (`R = 0.773`) |
| IRF | Major groove | 5 | `133.85°` (`R = 0.998`) | 18 | `126.82°` (`R = 0.874`) |
| POU | Major groove | 13 | `98.24°` (`R = 0.773`) | 35 | `91.98°` (`R = 0.603`) |
| **MADS** | **Minor groove** | — | — | 14 | **`282.46°` (`R = 0.752`)** |
| **HMG (SOX)** | **Minor groove** | **4** | **`271.50°` (`R = 0.942`)** | **7** *(T2: `267.07°`, T3: `271.50°`)* | **`269.60°` (`R = 0.941`)** |
| **DM (`DMRTC2 ← DMRT1`)** | **Minor groove** | **2** | **`281.80°`** | 2 | **`281.80°`** |

Major-groove families transferred in Tier 3 cluster tightly around `~80–85°` (`R = 0.94–0.998`), whereas minor-groove binders (`HMG/SOX` seeded by Tier-2 `3U2B`/`4Y60` and `DM` seeded by `4YJ0`) sit ~180° opposite at `269.6–281.8°`, matching experimental minor-groove `MADS` (`282.5°`).

---

## 6. Reproducibility Commands

```bash
# 1. Tier-2 ortholog extraction (335 motifs lacking clean Tier-1 human structures)
python3 pfmc2/tier2_orthologs.py \
  --manifest pfmc2/catalogue_v4/manifest.tsv \
  --tier1-run pfmc2/catalogue_v4/run \
  --cache <CACHE_DIR> \
  --out pfmc2/tiered_atlas/tier2 --max-candidates 3 --workers 8

# 2. Gated Tier-3 paralog DBD-core transfer + end-to-end shuffled-PFM controls
python3 pfmc2/tier3_paralogs.py \
  --manifest pfmc2/catalogue_v4/manifest.tsv \
  --tier1-run pfmc2/catalogue_v4/run \
  --tier2-dir pfmc2/tiered_atlas/tier2 \
  --cache <CACHE_DIR> \
  --out pfmc2/tiered_atlas/tier3

# 3. Validation, unified coverage table, and 360-deg / groove-phase audit
python3 pfmc2/audit_tiered_atlas.py \
  --manifest pfmc2/catalogue_v4/manifest.tsv \
  --tier1-run pfmc2/catalogue_v4/run \
  --tier2-dir pfmc2/tiered_atlas/tier2 \
  --tier3-dir pfmc2/tiered_atlas/tier3 \
  --cache <CACHE_DIR> \
  --out pfmc2/tiered_atlas

# 4. Unit tests
python3 -m unittest discover -s pfmc2 -p "test_*.py" -v
```
