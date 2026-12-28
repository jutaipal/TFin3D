# Sequence-to-Affinity & Weak-PPI Thermodynamic Modelling Specification (`TFin3D@seq2affinity-thermo-3d`)

Follows [MISSION.md](../MISSION.md) (*Auftragstaktik*: nothing is sacred except held-out predictive performance), [AGENTS.md](../AGENTS.md), and [LEADERBOARD.tsv](../LEADERBOARD.tsv).

---

## 1. Unified Thermodynamic Formulation (Shared Across Both Threads)

Both TF–DNA binding specificity (Thread 1) and DNA-guided TF–TF cooperativity (Thread 2) are governed by **explicit interfacial water** and **enthalpy–entropy compensation**:

$$\Delta G(T) = \Delta H - T\Delta S = \Delta H_{\text{direct+water}} - T\left(\Delta S_{\text{conf}} + \Delta S_{\text{solv}}\right)$$

1. **Explicit water (`HOH`) channel:** High-resolution X-ray crystal structures ($\le 2.0\text{–}2.2\text{ Å}$) retain crystallographic water oxygens (`HOH`), occupancy, and normalized B-factors. Models predict explicit water occupancy both **unbound** (DNA-groove & protein-surface hydration shells) and **bound** (trapped bridging waters vs. displaced waters).
2. **Explicit entropy decomposition:**
   - **Conformational entropy ($\Delta S_{\text{conf}}$):** Computed directly from the change in Shannon entropy of predicted side-chain rotamer / local 3D density distributions between unbound and bound states ($S_{\text{conf}} = -\sum p\log p$), supervised by observed crystal `altloc` ensembles and normalized B-factors.
   - **Solvent entropy ($\Delta S_{\text{solv}}$):** Computed from the predicted change in ordered hydration-shell water occupancy upon complexation (releasing ordered groove/surface water $\Rightarrow \Delta S_{\text{solv}} > 0$; immobilizing a bridging water $\Rightarrow \Delta S_{\text{solv}} < 0$).
3. **Temperature deconvolution:** Experimental temperature-SELEX (`PRJEB65950`, 0–40 °C) and SKEMPI 2.0 ITC measurements (`443` mutations with explicit $\Delta H$ and $\Delta S$) constrain the $\Delta H$ vs. $-T\Delta S$ split rather than allowing arbitrary cancellation.

---

## 2. Verified Dataset Inventory (Step 0 Audit — 27 Dec 2026)

Generated reproducibly by [audit_datasets.py](audit_datasets.py) → [audit_summary.json](audit_summary.json).

### 2.1 Osmala Zenodo Sequence-to-Affinity Compendium (`10.5281/zenodo.25520368`, v2 of `10.5281/zenodo.21510832`)
- **Full metadata (`Table S4`):** `3,933` motifs (`1,898` CAP-SELEX, `1,738` HT-SELEX, `297` Methyl-HT-SELEX including `245` MethylPlus).
- **Sequence-to-affinity release (`included_in_S2A == yes`, `16,640,012` k-mer rows in `all.tsv`):** **`3,277` motifs** (`3,147` human, `130` mouse):
  - **Excluded (`ssDNA binding` stem-loops):** `73` motifs (kept separate from B-DNA duplex models).
  - **Clean dsDNA Single-TF (Thread 1):** **`1,577` motifs** (`832` monomeric, `710` homodimeric, `12` trimeric, `23` tetrameric) across `667` unique TF symbols (`599` human+mouse ortholog-grouped genes; `68` symbols appear in both human & mouse — **must be grouped before splitting**), `941` unique `TF1_dbd_clean` sequences (`1,577/1,577` populated!).
    - Top families: Homeodomain (`439` motifs / `156` gene groups), C2H2 ZF (`190` / `119`), Nuclear receptor (`140` / `35`), bHLH (`131` / `60`), bZIP (`128` / `40`), Ets (`85` / `24`), Forkhead (`64` / `25`), Homeodomain; POU (`60` / `14`), T-box (`48` / `14`).
    - **`TFin3D` overlap:** `159/159` `TFin3D` atlas motif IDs match `Table S4`; `119` S2A single-TF gene groups are in `TFin3D` Tier 1–3 (`55` Tier-1 exact PDB).
  - **Clean dsDNA TF-Pair / CAP-SELEX (Thread 2):** **`1,627` motifs** across `1,179` unique TF1–TF2 pairs (`1,212` `composite` + `415` `spacing`), `1,627/1,627` with both `TF1_dbd_clean` and `TF2_dbd_clean`.
    - **`1,511 / 1,627` (92.9%)** have **both** TF1 and TF2 single-TF motifs inside the S2A release — enabling direct comparison of monomer-additive predictions vs. cooperative dimer affinities!
    - **`75 / 1,627`** already have both partners in `TFin3D` Tier 1–3 (`12` spacing + `63` composite; `11` both Tier-1 exact PDB).
    - Top family pairs: Homeodomain+T-box, Homeodomain+Ets, Homeodomain+Homeodomain, Ets+Forkhead, bHLH+Ets, Homeodomain+TEA, bZIP+Ets.
  - **Built-in PWM baseline (`Table S2` / `Table S3`):** Every k-mer includes `motif_match_score_orig` (MOODS natural-log PWM score). Notably, in example heterodimer `ID-1107`, empirical rank #3 and #5 k-mers are ranked `#555` and `#2723` by MOODS PWM — quantifying large non-additive / cooperative effects.

### 2.2 Morgunova et al. (NSMB 2025, `10.1038/s41594-024-01449-6`) — ENA `PRJEB65950`
- **50 ENA sequencing runs** (publicly verified via ENA API):
  - **10 Temperature-SELEX runs** for BARHL2 across **5 temperatures (`0, 10, 20, 30, 40 °C`) × 2 cycles (`3, 4`)** — directly supervises $\Delta\Delta H$ vs. $\Delta\Delta S$ across dinucleotide steps.
  - **30 causal paralog-swap mutagenesis HT-SELEX runs** (BARHL2 interfacial residues mutated toward **14 other Homeodomains**: `ALX4, CDX1, DLX1, EMX1, HMX3, HOXA3, HOXB13, LBX1, MEOX2, NANOG, NKX1-2, PBX1, PKNOX1, SIX6`; cycles 3 & 4 + WT/Ctrl) — **gold-standard causal test** for Thread 1 protein-sequence → ADM prediction!
  - **4 Methyl-SELEX + 4 standard HT-SELEX runs** for BARHL2.
  - **11 sub-Ångström / high-res PDB structures with explicit interfacial waters:** `7Z5I`, `7Z5K` (MYF5); `8PM5`, `8PM7`, `8PMC`, `8PMF`, `8PMN`, `8PMV`, `8PN4`, `8PNA`, `8PNC` (BARHL2).

### 2.3 Structural, Crystal-Packing, Loop-Interface & Calorimetric Datasets
- **High-res PDB crystal packing contacts (RCSB X-ray $\le 2.0\text{ Å}$ with solvent `HOH`):** **`104,988` PDB entries** (hundreds of thousands of weak, small-BSA `150–1,000 Å²` lattice contacts + `altloc` + B-factors + `HOH`).
- **High-res PDB protein–DNA complexes:** **`2,721` X-ray $\le 2.2\text{ Å}$ complexes with solvent `HOH`** (`3,982` at $\le 2.5\text{ Å}$).
- **SAbDab (antibody–antigen / nanobody loop-to-loop interfaces):** **`20,700` entries (`10,517` PDBs)**; **`956` unique PDBs** at X-ray $\le 2.0\text{ Å}$ with protein/peptide antigens (`1,382` at $\le 2.2\text{ Å}$); `1,270` entries with $\Delta G$.
- **SKEMPI 2.0 (quantitative PPI mutation thermodynamics):** **`7,085` mutations across `345` PDBs** (`6,798` parsed $\Delta\Delta G$ across `341` PDBs; includes **`1,149` AB/AG** and **`751` TCR/pMHC** loop-rich interfaces; **`443` mutations across `52` PDBs** with explicit experimental **$\Delta H$ and $\Delta S$**!).
- **Existing `TFin3D` ternary & crystal co-occupancy benchmarks:** `5`-PDB ternary steric benchmark ([validate_ternary_sterics.py](../pfmc2/validate_ternary_sterics.py)) and `58`-pair (`638`-placement) real co-bound crystal TF-pair benchmark ([benchmark_footprint_cooccupancy.py](../pfmc2/benchmark_footprint_cooccupancy.py)).

---

## 3. Thread 1 Specification: Protein Sequence → PWM / ADM (TF–DNA)

### Objective
Given a TF's DBD protein sequence (and optional stoichiometry for homodimers), predict its **PWM and adjacent-dinucleotide model (ADM)** — parameterized via explicit $\Delta H$ and $\Delta S$ contributions per base and dinucleotide step — so that predicted k-mer affinities generalize to **unseen paralogs, subfamilies, and interfacial point mutants** without overfitting.

### Modelling Strategy (Anti-Overfitting First)
1. **Factorize 3D binding frame from local energetics:** Align each DBD family to `TFin3D` / high-res PDB protein–DNA templates (starting with crystal-rich families: Homeodomain, ETS, bHLH, bZIP, Forkhead, Nuclear Receptor; later C2H2 ZF via canonical finger registers / predicted structures) to map protein residues to DNA columns/grooves.
2. **Explicit interfacial water + dinucleotide readout:** Extract full PDB protein–DNA contacts (direct H-bond + vdW + **water-mediated bridges `HOH`** + backbone + DNA shape/dinucleotide geometry) from the `2,721` high-res PDB protein–DNA complexes. Learn shared, low-capacity local interaction potentials outputting $(\Delta H, \Delta S_{\text{conf}}, \Delta S_{\text{solv}})$ per base and adjacent dinucleotide step.
3. **SELEX count-to-energy calibration:** Model Osmala `count_score_orig` via a per-motif thermodynamic link function (effective cycle amplification $\beta_m$ + non-specific floor $c_m$):
   $$\hat{y}_m(s) \propto \exp\big(-\beta_m\,\Delta G(P_m, s; T_m)\big) + c_m$$
   coupled with pairwise/Plackett-Luce ranking loss so motif-specific SELEX saturation cannot distort $\Delta\Delta G$.

### Homology-Clean Splits (Zero Leakage)
- **Ortholog grouping:** Collapse human + mouse orthologs and $\ge 80\%$ DBD identity clusters into atomic groups before splitting.
- **Split 1A — Leave-Paralog-Cluster-Out (5-fold within family):** Group DBDs at $\le 60\%$ sequence identity within each family; evaluate held-out TF clusters.
- **Split 1B — Causal Interfacial Point-Mutant Benchmark (zero-shot / holdout):** All **14 BARHL2 paralog-swap mutants** from `PRJEB65950` (held out from training; evaluate shift in predicted vs. experimental ADM).
- **Split 1C — Temperature-Deconvolution Benchmark:** BARHL2 `0–40 °C` temperature-SELEX (`PRJEB65950`, held out or cross-validated by dinucleotide step) evaluating $\Delta\Delta H$ vs. $\Delta\Delta S$ slopes.

### Baselines, Ablations & Metrics
- **Baselines:** (B1) Nearest-DBD-homolog PWM/ADM transfer (*mandatory bar to beat*), (B2) MOODS additive PWM (`motif_match_score_orig`, upper bound for purely additive per-motif fits), (B3) sequence-only neural model without 3D contact factorization.
- **Ablations:** Dry (no `HOH` water channel), single-energy head (no $\Delta H / \Delta S$ split), mononucleotide-only (no ADM dinucleotide terms), shuffled-contact null control.
- **Primary metrics:**
  1. Held-out k-mer **Spearman $\rho$** and **log-count Pearson $r$** (overall + on Hamming-1/2 non-additive residuals vs. MOODS).
  2. Predicted vs. experimental **PWM & ADM IC-weighted Pearson $r$ / JS-divergence**.
  3. **BARHL2 mutant specificity-shift correlation** ($\Delta\text{ADM}_{\text{mut}-\text{WT}}$).
  4. **Temperature-SELEX van 't Hoff slope ($\Delta\Delta S$) correlation** across dinucleotides.

---

## 4. Thread 2 Specification: Weak Small-Interface PPI Energy for TF Pairs (Spacing & Orientation)

### Objective
Learn a calibrated, water- and entropy-aware **3D atomic contact energy** for weak, small-BSA protein–protein interfaces (`150–1,000 Å²`, `~1–4 kcal/mol`) from PDB crystal packing contacts + loop-rich Ab–Ag/peptide complexes, and evaluate it inside `TFin3D`'s B-DNA cylindrical frame + [torch_transfer_matrix.py](file:///home/agy/.gemini/antigravity-cli/scratch/TFin3D/pfmc2/torch_transfer_matrix.py) to predict **CAP-SELEX TF-pair spacing and orientation preferences**.

### Modelling Strategy (Full-Lattice Voxel + Water + Entropy)
1. **Local-frame 3D voxel / SE(3)-equivariant conditional model on full crystal lattices:**
   - Extract non-redundant (`<= 30%` seq-id clustered) crystal-packing interfaces from high-res X-ray PDBs ($\le 2.0\text{ Å}$ with `HOH`, BSA `150–1,000 Å²`, filtered for crystal artifacts/bridging ions/PEG), plus SAbDab ($\le 2.0\text{ Å}$ Ab–Ag/nanobody) for loop-to-loop contacts.
   - For each interface residue $i$, place a local backbone-aligned 3D voxel grid (e.g., `16 Å` cube at `0.5–0.75 Å` resolution, multi-channel heavy-atom types + **`HOH` water oxygen channel** + local B-factor/disorder target).
   - Train self-supervised to predict masked **side-chain atom density** AND **surrounding `HOH` water density** in two contexts:
     - **Unbound (`intra`):** conditioned only on residue $i$'s own chain.
     - **Bound (`intra + inter`):** conditioned on residue $i$'s chain + partner chain across the crystal/Ab–Ag interface.
2. **Thermodynamic interface energy readout:**
   - **Enthalpic / packing + bridging-water term ($\Delta H$-like):** Interface log-likelihood ratio of observed/packed side-chain atoms and bridging `HOH` density (bound vs. unbound).
   - **Conformational entropy ($\Delta S_{\text{conf}}$):** Change in predicted side-chain rotamer/voxel entropy between unbound and bound contexts.
   - **Solvent entropy ($\Delta S_{\text{solv}}$):** Change in predicted ordered hydration-shell `HOH` occupancy (displaced vs. newly immobilized waters).
3. **Contrastive decoy + thermodynamic calibration:**
   - Pair positive crystal contacts with **rigid-body / screw-shifted non-contacting decoy orientations** (NCE / margin loss) to separate favorable weak contacts from neutral gaps and steric clashes.
   - Calibrate physical units (`kcal/mol`) and $\Delta H / \Delta S$ balance on **SKEMPI 2.0** (`6,798` $\Delta\Delta G$, `443` explicit $\Delta H/\Delta S$).
4. **Integration with `TFin3D`:**
   - For any TF pair $(A, B)$ placed on B-DNA at relative spacing $\Delta p$ and orientation $o \in \{\text{HH, HT, TH, TT}\}$, evaluate $J_{AB}(\Delta p, o) = \Delta G_{\text{PPI}}(A, B \mid \Delta p, o)$ (with soft side-chain repacking / clash penalty) and feed into `TransferMatrixOccupancyLayer` to predict spacing/orientation enrichment profiles.

### Homology-Clean Splits (Zero Leakage)
- **PDB crystal / SAbDab / SKEMPI:** Cluster all chains at **$\le 30\%$ sequence identity** (MMseqs2 / CD-HIT) before splitting train/val/test complexes; for SKEMPI, use complex-level / hold-out-protein splits (respecting `Hold_out_proteins`).
- **CAP-SELEX TF pairs (`1,627` motifs):** Hold out entire **TF-pair family combinations** (and unseen TF paralogs) — e.g. evaluate on the `75` pairs where both TFs are already in `TFin3D` Tier 1–3, plus expanded family-template / AF3-or-Boltz monomer placements across all `1,511` pairs with both monomer motifs.

### Baselines, Ablations & Metrics
- **Baselines:** (B1) `TFin3D` rigid 3D steric kernel ([steric_kernel.py](../pfmc2/steric_kernel.py)) — separates clashes vs. allowed placements but has zero attractive cooperativity; (B2) dry statistical contact potential (no `HOH`, no entropy); (B3) additive monomer PWMs (`J = 0`).
- **Ablations:** No explicit `HOH` channel; no conformational/solvent entropy terms; crystal-only vs. crystal + SAbDab loop-to-loop training; no rigid-body negative decoys.
- **Primary metrics:**
  1. **Held-out crystal contacts:** side-chain rotamer/voxel recovery (RMSD / $\chi_1$–$\chi_2$ accuracy), **`HOH` water-site recovery** (precision/recall within `1.0 Å`), and native vs. decoy contact AUROC.
  2. **SKEMPI 2.0 (complex-split):** $\Delta\Delta G$ Pearson/Spearman $r$ (overall + AB/AG loop subset) and **$\Delta\Delta H$ / $\Delta\Delta S$ correlation** on the `443`-mutation ITC subset.
  3. **Held-out PDB ternary TF–TF–DNA (`58`-pair benchmark):** Clash vs. co-binding AUROC / F1.
  4. **Osmala CAP-SELEX (`cap_selex_spacing` leaderboard track):** Preferred spacing & orientation AUROC / Top-$k$ recall / held-out k-mer affinity gain over additive monomers (`J = 0`).

---

## 5. Phased Execution Roadmap

- **Phase 1 (Data pipelines — parallel):**
  - *Thread 1:* Download Osmala `sequence-to-affinity-data.zip` (1.52 GB) + Morgunova `PRJEB65950` BARHL2 temp-SELEX & mutant runs + build the high-res PDB protein–DNA contact+water extractor (`<= 2.2 Å`, `HOH` + vdW + H-bond + `altloc`/B-factor).
  - *Thread 2:* Build the high-res PDB crystal-packing + SAbDab lattice contact extractor (`<= 2.0 Å`, symmetry mates via space-group operations, BSA `150–1,000 Å²`, explicit `HOH`, `altloc`, B-factors, screw-shifted decoys) + SKEMPI 2.0 evaluator.
- **Phase 2 (Baselines & pilot benchmarks):**
  - *Thread 1:* Homeodomain + ETS + bHLH pilot (highest overlap between Osmala S2A, `TFin3D`, and Morgunova 2025): establish nearest-homolog PWM/ADM baseline, dry vs. water+entropy factorized model, and BARHL2 mutant/temp-SELEX evaluation.
  - *Thread 2:* Train compact local-frame 3D voxel model (side-chain + `HOH` + entropy) on ~5k–10k non-redundant high-res crystal & SAbDab interfaces; benchmark on held-out crystal contacts, SKEMPI $\Delta\Delta G / \Delta H / \Delta S$, and the `75`-pair `TFin3D` CAP-SELEX overlap.
- **Phase 3 (Scale & promote):**
  - Scale Thread 1 across all non-C2H2 families + C2H2 ZF, scale Thread 2 across all `1,511` CAP-SELEX pairs via `TransferMatrixOccupancyLayer`, and promote only verified winners to [LEADERBOARD.tsv](../LEADERBOARD.tsv) and `TFin3D@flagship`.
