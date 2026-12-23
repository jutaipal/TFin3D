# Paralog & Ortholog Transfer Feasibility Benchmark (`pfmc2-homology-transfer`) — 2026-12-23

**Question tested:** Does transferring `.pfmc2` 3D coordinates `(pfm_position, phi, r, z)` from related paralogs (Tier 3) or mammalian orthologs (Tier 2) produce wrong angles on known experimental human TFs—and if so, **why**, and can leak-free filters eliminate catastrophic errors?

## 1. Leave-one-TF-out paralog benchmark on 43 known calibrated human TFs (53 motif targets across 12 multi-TF families)

Evaluated on calibrated (`empirical_p ≤ 0.05`), geometry-valid experimental human TFs from `catalogue_v4` (`Nuclear receptor` 8, `Ets` 6, `Homeodomain` 5, `Forkhead` 4, `bHLH` 3, `C2H2 ZF` 3, `IRF` 3, `POU` 3, `bZIP` 2, `HSF` 2, `MADS` 2, `TBX` 2). Template selection is strictly leak-free (held-out TF excluded completely; template chosen using only same-family PFM alignment score + DBD sequence identity, never query 3D coordinates).

**Within-TF experimental cross-PDB noise floor** (82 pairs of independent PDBs for the *same* human TF & motif): median `|Δpos| = 0.25 bp`, median `|Δphi| = 4.9°`.

| Paralog transfer protocol | Targets (`n`) | Median `\|Δpos\|` | Median `\|Δphi\|` | Catastrophic `>45°` | Catastrophic `>1.5 bp` | Combined `>45° OR >1.5 bp` | Accurate `≤20° & ≤0.75 bp` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Naive ungated Full-chain Top-1** (raw templates, PFM selection) | 53 | `2.56 bp` | `57.8°` | **29/53 (54.7%)** | **32/53 (60.4%)** | **~60%** | 6/53 (11.3%) |
| **Clean templates (`1≤pos≤L, hb≥1`), ungated, Full-chain Top-1** | 53 | `1.36 bp` | `31.8°` | 23/53 (43.4%) | 25/53 (47.2%) | ~47% | 8/53 (15.1%) |
| **Clean templates, ungated, DBD-core Multi-mode** | 53 | `0.66 bp` | `14.9°` | 6/53 (11.3%) | 7/53 (13.2%) | ~15% | 27/53 (50.9%) |
| **Clean templates + Gated (`non-C2H2, pfm≥0.65, p≤0.05, id≥0.40`), Full Top-1** | 32 | `0.83 bp` | `29.7°` | 12/32 (37.5%) | 13/32 (40.6%) | 13/32 (40.6%) | 4/32 (12.5%) |
| **Clean templates + Gated, Full-chain Multi-mode** | 32 | `0.65 bp` | `10.4°` | 0/32 (0.0%) | 3/32 (9.4%) | 3/32 (9.4%) | 10/32 (31.3%) |
| **Clean templates + Gated, DBD-core Multi-mode** | **32** | **`0.55 bp`** | **`14.1°`** | **`0/32 (0.0%)`** | **`1/32 (3.1%)`** | **`1/32 (3.1%)`** | **`18/32 (56.3%)`** |

*(Joint `pfm × seq_id` selection gave nearly identical gated results: `n = 28/53`, median `|Δpos| = 0.64 bp`, median `|Δphi| = 13.4°`, `0/28 > 45°`, `1/28 = 3.6% > 1.5 bp`.)*

### Six concrete reasons naive paralog transfer gives wrong angles (all demonstrated on known cases)

1. **Palindromic / homodimer half-site choice (`20–21 / 53` cases on Top-1!):** Transferring only the single Top-1 mode picks the opposite half-site ~half the time on dimers/repeats (e.g., `NR2C2 ← RARA` `13.9 bp / 130°` → `0.28 bp / 4.5°`; `HNF4A ← NR2C2` `6.1 bp / 91°` → `0.66 bp / 0.7°`; `HSF1 ← HSF5` `10.0 bp` → `0.21 bp / 2.5°`; `AR ← ESR1` `8.0 bp` → `0.17 bp / 5.6°`). **Fix:** transfer the full multi-mode half-site set.
2. **Bystander out-of-motif template chains (discovered in `catalogue_v4`!):** 18 calibrated modes in `catalogue_v4` had `pfm_position` outside `[1, width]` with `direct_base_hbonds = 0`—most notably `RARA 1DSZ` (`pos = -0.76`, where `RARA` touched the edge of `RXR`'s half-site). That single artifact caused **4/4** high-confidence nuclear-receptor failures (`THRB`, `ESR1`, `NR4A2`, `ESRRA`, `123–140°` off). **Fix:** require `1 ≤ pfm_position ≤ width` and `direct_base_hbonds ≥ 1` on templates (immediately dropped `THRB ← RARA` from `123.2° → 0.7°` and `ESRRA ← RARA` from `137.8° → 14.0°`!).
3. **Construct / extra-domain COM shift (`com_scope = 0` vs `1`):** E.g. `ELF3 9SNL ← ELK1 1DUX` drops from `1.49 bp` (full chain) to **`0.01 bp, 6.5°`** (DBD core); `THRB 2NLL ← RARA 6XWG` drops from `31.8°` (full chain) to **`0.7°`** (DBD core).
4. **Variable C2H2 zinc fingers (`3 / 3` failed):** `CTCF`, `HIC2`, `ZNF410` gave **`131°–168°`** errors (and failed `pfm ≥ 0.65, p ≤ 0.05`). **Rule:** exclude C2H2 ZFs from paralog transfer; use orthologs (Tier 2) or co-folding (Tier 4).
5. **Pseudo-palindromic strand flip on AT-rich motifs (`BARHL2 8PMF ← CDX2 6ES2`):** `BARHL2` (`CTAAACGGT`) aligned its `TAAA` forward onto `CDX2` (`GCAATAAAA`, `mean_r = 0.88`, `pfm_score = 0.57, p = 0.0498`), producing a **`174.8° / 3.80 bp`** wrong angle—whereas the true homeodomain recognition helix binds `TAA` on the *opposite* strand (`strand='-'`, `0.34 bp / 7.4°`). **Fix:** `pfm ≥ 0.65` gating rejects this ambiguous alignment instead of emitting a 175° error.
6. **Direct-repeat spacing / full-helical-turn shift (the ONLY remaining `>1.5 bp` failure in the gated 32/53 subset!):** `THRB 2NLL` (DR4) ← `RARA 6XWG` (DR5) gave **`dPos = 10.45 bp, dPhi = 16.5°`**—a 1-turn (`10.5 bp = 360°`) shift onto the wrong direct-repeat copy (`phi` looks right while `pos` is 10 bp off!). Proves gating must check **both** `|Δphi|` and `|Δpos|`, and dimeric repeat templates need spacing/stoichiometry matching!
7. **DNA bending in the template (`FOXC2 6AKO ← FOXK1 8BZM`, `0.17 bp, 30.5°`):** `FOXK1 8BZM` has `axis_rms_A = 4.79 Å` (flagged in `.pfmc2` Row 23!), explaining the 30° angular residual.

## 2. Tier-2 Ortholog pilot (`evidence = 2`, mouse PDBs)

See [ortholog_pilot.json](ortholog_pilot.json):

| TF | Mouse PDB | DBD identity to human | PWM score (`p`) | `pfm_position` | `phi` | `axis_rms_A` | Direct base H bonds | vs. Human experimental truth |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `SPI1` | `1PUE` | **98.9%** (88 aa) | `20.92` (`0.005`) | `8.594` | `3.72°` | `4.16 Å` | 3 (`52/56` cells) | **`Δpos = 0.20 bp`, `Δphi = 12.6°`** (vs. human `8E3K`) |
| `GATA3` | `3DFV` | **100.0%** (56 aa) | `6.56` (`0.045`) | `4.185` | `132.8°` | `2.27 Å` | 4 (`44/44` cells) | `Δpos = 2.59 bp`, `Δphi = 47.9°` vs. human `4HCA` (**construct scope mismatch**: 1-finger `3DFV` vs. 2-finger `4HCA`!) |
| `SOX4` | `3U2B` | **98.7%** (76 aa) | `9.57` (`0.030`) | `5.390` | `72.71°` | `6.40 Å` | 8 (`40/40` cells) | **Recovered missing human TF!** Local phase `282.1°` = exact HMG minor groove; Row 23 flags `6.40 Å` SOX bend |
| `EGR1` | `1AAY` | **100.0%** (85 aa) | `18.30` (`0.005`) | `7.040` | `7.94°` | `3.00 Å` | 13 (`40/56` cells) | **Recovered unmodified-DNA EGR1!** (100% identical DBD; human PDBs all have methylated/modified CpG) |
| `NFKB1` | `1LE5` | — | unmapped | ND | ND | ND | 0 | Mouse `1LE5` oligo does not match human NFKB1 motif `ID-0189` above threshold |
| `TBX21` | `5T1J` | — | unmapped | ND | ND | ND | 0 | Mouse `5T1J` oligo does not match 19-bp dimeric motif `ID-0276` above threshold |

## Takeaways before scaling homology transfer

1. **Paralog transfer CAN give badly wrong angles (`55%` catastrophic if done naively!),** driven by Top-1 half-site flips, bystander out-of-motif templates, construct-tail COM shifts, C2H2 ZF variability, AT-rich pseudo-palindrome flips (`BARHL2 ← CDX2`), and direct-repeat spacing shifts (`DR4 ← DR5`).
2. **With clean in-motif templates + DBD-core COM (`com_scope = 1`) + multi-mode transfer + strict gating (`non-C2H2, pfm ≥ 0.65, p ≤ 0.05, seq_id ≥ 0.40`),** paralog angular errors drop to **`0/32 > 45°`** (`median 14.1°`, `median 0.55 bp`), with only `1/32` (`3.1%`) full-turn repeat-spacing shift (`THRB DR4 ← RARA DR5`).
3. **Recommended next implementation steps:**
   - First fix bystander-chain filtering in Tier 1 (`generate_pfmc2.py`: flag/exclude bystander chains whose COM lies outside the motif with 0 direct base H bonds) and add DBD-standardized COM (`com_scope = 1`).
   - Add **Tier 2 (`evidence = 2`, ≥95% DBD identity mammalian orthologs)** with construct-domain checks (immediately recovers `SOX4`, unmodified `EGR1`, etc.).
   - Deploy **Tier 3 (`evidence = 3`, gated DBD-core multi-mode paralog transfer)** ONLY for non-C2H2 families passing `pfm ≥ 0.65, p ≤ 0.05, seq_id ≥ 0.40` with explicit stoichiometry/repeat-spacing checks and `ND` base H-bond rows.
