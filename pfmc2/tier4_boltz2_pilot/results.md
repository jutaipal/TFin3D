# Targeted Tier-4 Boltz-2 Co-Folding Pilot (`tier4_boltz2_pilot/`)

**Date:** 2026-12-25  
**Branch:** `pfmc2-footprint`  
**Model:** Boltz-2 (`boltz 2.2.1`, `--model boltz2 --accelerator cpu --use_msa_server --seed 42`)  
**Script & artifacts:** [`pilot_tier4_boltz2.py`](../pilot_tier4_boltz2.py), [`tier4_boltz2_pilot.json`](tier4_boltz2_pilot.json), [`OSR1_ID-3720_boltz2_t4.pfmc2`](OSR1_ID-3720_boltz2_t4.pfmc2)

---

## 1. Scientific Scope & Case Selection

Rather than co-folding all human TFs indiscriminately, we tested Boltz-2 on **3 compact, high-signal cases (+1 shuffled-DNA negative control)** targeting the **two specific failure regimes** identified by our crystal and CAP-SELEX benchmarks:
1. **Known-crystal C2H2 ZF control (`HIC2`, `ID-0015`, PDB `7TXC`):** `84 aa` 3-finger DBD + `3 Zn²⁺` + `16 bp` dsDNA (`119` tokens), calibrated directly against experimental X-ray ground truth in `atlas_v03/tier1/HIC2_ID-0015/HIC2_7TXC.pfmc2`.
2. **Unmodeled human C2H2 ZF (`OSR1`, `ID-3720`, ZERO experimental PDB structures):** `88 aa` 3-finger DBD (`Q8TAX0` 171–258) + `3 Zn²⁺` + `16 bp` consensus dsDNA (`CGATGCTACTGTTCGA`), paired with a **matched shuffled-DNA negative control** (`OSR1_ID3720_shuf`: same protein, `3 Zn²⁺`, same base composition `CGACATTTGTGTGCGA`, PWM `score_bits = -9.09` vs `+15.47`).
3. **DNA-bending ternary heterodimer (`SOX2 + POU5F1` on `UTF1`, PDB `6HT5`):** `83 aa` SOX2 HMG + `156 aa` full POU5F1 POU_S/POU_HD + `21 bp` UTF1 dsDNA (`281` tokens) — the **sole 1/7 real crystal heterodimer** our straight-DNA single-TF `.pfmc2` v0.3 footprints flagged as a clash due to strong SOX2 DNA bending + direct PPI.

---

## 2. Quantitative Results

### 2a. C2H2 Zinc-Finger Calibration & Shuffled-DNA Control

| Case | PDB Status | `confidence_score` | `complex_pLDDT` | `ipTM` | `pTM` | Groove / DNA Contacts | Comparison vs Crystal / Control |
|---|---|---:|---:|---:|---:|---|---|
| **`HIC2_7TXC`** *(control)* | Known crystal `7TXC` | **0.9814** | **0.9832** | **0.9743** | **0.9746** | `37` atoms `<= 3.5 Å`, `8/9` identical Row 25 masks | **`Δpos = 0.046 bp`, `Δphi = 0.24°`, `Δr = 0.27 Å`, Major-groove Jaccard = `1.000`** |
| **`OSR1_ID3720`** *(unmodeled)* | **0 PDB structures** | **0.9760** | **0.9780** | **0.9681** | **0.9683** | `9/10` consecutive major-groove contacts (`[4,5,5,13,13,9,9,13,9,9]`), `phi_span = 295.2°` | Validated Tier-4 (`evidence_flag = 4`) `.pfmc2` v0.3 emitted (`3.3 min` CPU) |
| **`OSR1_ID3720_shuf`** *(neg. control)* | Shuffled DNA (`-9.09 bits`) | **0.8396** (`-0.136`) | **0.8177** (`-0.160`) | **0.9272** (`-0.041`) | **0.9366** | Only `4/10` motif cols contacted (`[13,13,13,9,8,0,0,0,0,0]`), slid off-motif (`dna_pos = [-3.55, 6.74]`) | **Key gating lesson:** `ipTM > 0.90` alone is NOT enough — require `pLDDT` + centered groove occupancy + shuffled-DNA delta! |

### 2b. Ternary DNA-Bending Heterodimer (`SOX2 + POU5F1 UTF1`, PDB `6HT5`)

| Metric | Straight-DNA `.pfmc2` v0.3 (Monomers) | **Boltz-2 Ternary Co-Fold** | Experimental Crystal `6HT5` |
|---|---|---|---|
| Confidence (`conf` / `pLDDT` / `ipTM`) | — | **`0.9763` / `0.9743` / `0.9847`** | X-ray reference |
| Steric Clash (`< 2.5 Å` heavy-atom pairs) | `contact_clash` (`Diff C=6 = 4.45`) | **`1` atom pair (resolved — zero severe clash)** | `0` |
| Direct `SOX2–POU5F1` PPI (`<= 4.5 Å`) | Not modeled | **`81` atom pairs** | `47` atom pairs *(partial POU chain E)* |
| DNA Axis Deviation (`axis_rms_A`) | Straight (`0 Å` assumed) | **`4.68 Å`** | `5.71 Å` |
| DNA Bend Angle (half-duplex) | `0°` | **`31.1°`** | `50.0°` |
| `SOX2` / `POU5F1` DNA contacts (`<= 4.5 Å`) | — | `132` / `117` atoms *(full POU_S + POU_HD)* | `124` / `42` atoms *(POU_HD partially unresolved)* |

---

## 3. Scientific Interpretation & Caveats

1. **Demonstrated pipeline fidelity & physical complementarity:**
   - Boltz-2 + `generate_pfmc2`/`footprint.py` cleanly generates validated 25-row Tier-4 (`evidence_flag = 4, com_scope_flag = 1`, 12 experimental contact rows strictly `ND`) `.pfmc2` v0.3 records — exemplified by [`OSR1_ID-3720_boltz2_t4.pfmc2`](OSR1_ID-3720_boltz2_t4.pfmc2) (`3.3 min` on 4 CPUs for a 3-finger C2H2 ZF with zero experimental structures).
   - On `SOX2 + POU5F1 (UTF1, 6HT5)`, ternary Boltz-2 co-folding resolves the exact steric clash (`1` atom pair vs `Diff C=6 = 4.45` on straight single-TF projections) by bending DNA (`axis_rms_A = 4.68 Å`) and forming the direct `SOX2–POU5F1` PPI (`81` contacts).
2. **Explicit caveats & negative control lessons (must preserve for scaling):**
   - **Pre-cutoff training overlap:** Both `7TXC` and `6HT5` were released in the PDB before Boltz-2's training cutoff, so they validate the **geometry/footprint extraction pipeline** and **ternary physics representation**, not out-of-distribution generalization. Only `OSR1` (`0` PDB structures) is genuinely de-novo.
   - **Non-specific DNA docking on shuffled controls (`ipTM = 0.927`):** Even on a shuffled duplex (`-9.09 bits`), Boltz-2 docked `OSR1` non-specifically off the end of the motif (`ipTM = 0.927`), while `confidence_score` (`-0.136`), `complex_pLDDT` (`-0.160`), and centered in-motif groove occupancy (`9/10` → `4/10` cols) separated consensus from shuffled DNA cleanly. Any future Tier-4 expansion across the remaining `97` unmodeled C2H2 ZFs MUST enforce a **paired shuffled-DNA negative control** + `complex_pLDDT >= 0.90` + centered groove-occupancy gate.
   - **Compute cost:** On CPU, 120-token 3-finger C2H2 ZFs take `~3.5 min/structure` (`~7 min` with shuffled control; ~11 hours for all 97 C2H2 ZFs on CPU, or ~10 minutes on a single GPU). On GPU, Tier-4 expansion to all 97 unmodeled C2H2 ZFs + `POU+T-box` / DNA-bending heterodimers is immediately practical.
