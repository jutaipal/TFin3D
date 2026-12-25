# Real ENA HT-SELEX (`PRJEB3289`) → `motifscan` → `.admc2` Pilot

Date: 2026-12-25  
Branch: `pfmc2-steric-envelope` (`jutaipal/TFin3D`)  
Helper: [`selex_to_admc2.py`](../selex_to_admc2.py)  
Pilot runner: [`run_ena_selex_pilot.py`](../run_ena_selex_pilot.py)  
Unit tests: [`test_selex_to_admc2.py`](../test_selex_to_admc2.py)

## 1. Pipeline Overview

[`selex_to_admc2.py`](../selex_to_admc2.py) takes raw HT-SELEX reads (`.fastq`/`.fa`/`.seq`, plain or `.gz`) + optional Cycle-0 background:
1. Runs **`jutaipal/motifscan`** (`tss_motif` v1.10.4 `autoseed(..., adm=True)` + `MotifSource.adm_counts`) to learn unbiased multinomial PWMs and background-corrected adjacent-dinucleotide counts (`spacek40 -dinuc` multinomial-2 rule).
2. Applies **`admc2.py`**'s noise filter (`G`-test BH-FDR `<= 1e-3` **and** `MI_j >= 0.04` bits) so independent steps are replaced by exact mononucleotide outer products (`PMI = 0`) and coupled steps use mononucleotide-product Dirichlet shrinkage (`alpha = 15`).
3. Attaches 3D structural data into a 44-row `.admc2` (PFMC2 v0.4) file via a provenance-tagged cascade (`--struct-mode auto | existing | rederive | af3`):
   - **Path 1 (`existing`):** aligns to existing `TFin3D` `.pfmc2` models (`catalogue_v4` / `tiered_atlas`) and transforms Row 17, Rows 5–16, and Row 24 into the newly learned motif's exact base-1 frame (exact B-DNA shift + C2-dyad RC).
   - **Path 2 (`rederive`):** live rederivation from **Rohs lab DNAproDB (`dnaprodb.usc.edu`) + RCSB PDB** via `generate_pfmc2.py`, plus measured **Row 24 `StericEnvelope`** and **Rows 25–27 `GrooveOcclusion`** directly from PDB heavy atoms.
   - **Path 3 (`af3`):** ingests any local **AlphaFold 3 protein–DNA `.cif`** (`--af3-cif <path>`), computing Row 17, Row 24, and Rows 25–27 directly from the `.cif` coordinates with Row 21 `evidence_flag = 4` (predicted) and Rows 5–16 strictly `ND`. *(Note: AlphaFold 3 has no open public prediction API, so `--af3-cif` ingests user-supplied / AlphaFold Server `.cif` files.)*

---

## 2. Real ENA `PRJEB3289` (Jolma et al. *Cell* 2013) Results

All four Cycle-4 human HT-SELEX runs were downloaded directly from ENA (`ftp.sra.ebi.ac.uk`) and analyzed against real Cycle-0 background `ZeroCycle_ERR195790` (`100,187` reads).

| TF | ENA run (reads) | Learned consensus (`W`) | Denoised active dinuc steps (`max MI` bits) | Path 1: Existing `TFin3D` c2 (`pos, phi, r`) | Path 2: Live Rohs DNAproDB+PDB (`pos, phi, r, rg`) | Existing vs. Live (`\|Δpos\|, \|Δphi\|`) |
|---|---|---|---:|---|---|---|
| **`SPI1`** | `ERR193745` (`68,440`) | `AAAAGAGGAAGTTGC` (`15`) | `[13, 14]` (`0.577`) | `40NP`: `7.80, 316.8°, 10.89 Å` (`corr=0.992`) | `8E3K`: `7.84, 315.7°, 11.07 Å, rg=12.4 Å` | **`0.039 bp, 1.15°`** *(across 2 PDBs!)* |
| **`ELK1`** | `ERR194179` (`64,458`) | `CCGGAAGTTTTTAACTT` (`17`) | `[6, 10–12, 14–16]` (`0.461`) | `1DUX`: `4.13, 174.0°, 13.36 Å` (`corr=0.987`) | `1DUX`: `4.13, 172.2°, 16.37 Å, rg=12.1 Å` | **`0.000 bp, 1.77°`** |
| **`MAX`** | `ERR195308` (`126,695`) | `ACCACGTGGT` (`10`) | **`[1, 9]`** (`0.186`) | `1AN2`: `5.55, 240.6°, 31.76 Å` (`corr=0.999`) | `1AN2`: `5.55, 239.2°, 27.59 Å, rg=26.5 Å` | **`0.000 bp, 1.44°`** |
| **`SRF`** | `ERR195064` (`60,156`) | `ATGCCCATATATGGTCAT` (`18`) | `[3, 15, 16, 17]` (`0.313`) | `1SRS`: `10.60, 207.6°, 18.12 Å` (`corr=0.994`) | *(18-bp motif overhangs 14-bp bent `1SRS` duplex)* | Existing c2 succeeded cleanly |

### Highlights & Verification
- **Classic bHLH flanking dinucleotide readout recovered automatically on `MAX` (`ERR195308`):** On `ACCACGTGGT`, `motifscan` + `.admc2` activated **only the exact symmetric 5' and 3' flanking steps `[1, 9]`** (`AC` / `GT`, `MI = 0.186 bits`, `motifscan adm_better = True`), denoising all 7 interior E-box steps (`2..8`) cleanly to `0.000`.
- **Cross-structure & Path-3 (AF3 `.cif`) agreement on `SPI1` (`ERR193745`):**
  - Existing-c2 transfer from `40NP` (`pos=7.798, phi=316.83°, r=10.89 Å`) and live Rohs DNAproDB+PDB rederivation from `8E3K` (`pos=7.837, phi=315.68°, r=11.07 Å`) agreed to **`0.039 bp`, `1.15°`, and `0.18 Å`**.
  - Feeding `8E3K.cif` through the `--af3-cif` ingestion path (`SPI1_af3_cif_path.admc2`, `evidence_flag = 4`, Rows 5–16 `ND`) recovered `pos=7.847, phi=315.65°, r=11.11 Å` (matching live DNAproDB+PDB within **`0.010 bp` and `0.03°`**) plus Row 24 steric envelope and Rows 25–27 groove occlusion (`maj_min = 2.88 Å`, `min_min = 4.31 Å`).
- **Why both `existing` and `rederive` paths matter (`SRF` `1SRS` & `ELK1`/`MAX` radial shifts):**
  - On `SRF`, `motifscan` discovered an 18-bp extended CArG motif (`ATGCCCATATATGGTCAT`) that overhangs the 14-bp bent duplex in `1SRS`, so live PDB alignment rejected it while `existing` c2 transfer (`SRF_1SRS_mode01.pfmc2`, `corr = 0.9935`) transferred exact coordinates cleanly.
  - On `ELK1` (`1DUX`) and `MAX` (`1AN2`), live rederivation agreed with `existing` transfer to `0.000 bp` in `pfm_position` and `1.4°–1.8°` in `phi_deg`, while `r_A` shifted by `3–4 Å` because the PCA helix axis fit over the newly discovered motif width (`17 bp` / `10 bp`) differed slightly from the catalogue motif's duplex window (`10 bp` / `12 bp`).
- **All 8 serialized 44-row `.admc2` files** in this directory parsed cleanly via `steric_kernel.parse_pfmc2_file`, and the full `TFin3D` unit test suite passed (`39` tests run, `37` passed, `2` skipped, `0` failures).
