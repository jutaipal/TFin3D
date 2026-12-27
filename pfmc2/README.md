# Experimental TF-to-PFMC2 generator (0.1.0)

Code, tests, documentation and figure written by ChatGPT (OpenAI), under
Jussi Taipale's scientific direction, 21 December 2026. Research prototype,
not production annotation; no changes to existing motifscan package code.

## Run

Python 3.10+ with NumPy and Biopython; Matplotlib is optional for the SVG.
Tested with NumPy 2.3.5, Biopython 1.89, Matplotlib 3.10.8.

```bash
pip install numpy biopython matplotlib
nohup python generate_pfmc2.py SPI1 --plot > spi1.log 2>&1
# Reproduce the same structure explicitly:
nohup python generate_pfmc2.py SPI1 --pdb 8E3K --motif-id ID-0123 --plot > spi1_pinned.log 2>&1
```

Input: human TF gene symbol. Retrieves the representative human HT-SELEX
motif from [Osmala/Taipale Lab's public collection](https://github.com/MariaOsmala/TFBS)
(GitHub main, not the Zenodo archive), RCSB Search and Data APIs, mmCIF from
RCSB, and [DNAproDB](https://dnaprodb.usc.edu/) computed hydrogen bonds.
Motif IDs and study metadata are retained. A single representative is required;
use --motif-id to resolve ambiguity. The original PFM is not modified.
The pilot PMID mapping is verified for Jolma2013 only; other studies get ND.
Cache downloads locally under .pfmc2_cache; use a fresh cache to update.

Selects the first usable exact-human-gene protein entity in the first 50 RCSB
search results (default tries 10; --max-candidates changes this).
This is not an exhaustive search or resolution ranking. Requires complementary
duplex, unique best PWM orientation/window, heavy-atom distance <=4 Å to motif,
and mapped DNAproDB contacts. PWM log2 odds against uniform background,
0.5 pseudocount and default minimum score 0 bits (NOT a calibrated p-value).
No ortholog or paralog substitution. Unsuccessful candidates are reported;
if none eligible, no PFMC2 is generated. PDB chain identities are verified
against DNAproDB assembly mapping; only model 1, observed single protein chain.
Missing terminal sugar atoms may be excluded from the paired fit, while
retaining all observed nucleotides for motif scanning. The original geometry
script has only this targeted change. No gaps/internal mismatches supported.

## PFMC2 format, revision 0.1 (21 tab-separated rows, no header)

Rows 1–16 follow Jolma et al., Nature 2015, DOI 10.1038/nature15518,
Supplementary Table S3. Each row has one value per motif base, in motif 5'→3'
orientation; reverse-strand rows are aligned to the corresponding forward
column, not in reverse strand sequence order. ND means not determined; zero
means the evaluated structure/database reports no bond of that category.
Do not pass ND-containing records to strict legacy numeric readers.

| Row | Content |
|---:|---|
|1–4|A, C, G, T PFM counts, respectively|
|5|Forward major phosphate H-bond count|
|6|Forward minor phosphate H-bond count|
|7|Forward major sugar H-bond count|
|8|Forward minor sugar H-bond count|
|9|Forward major base H-bond count|
|10|Forward minor base H-bond count|
|11|Reverse minor base H-bond count|
|12|Reverse major base H-bond count|
|13|Reverse minor sugar H-bond count|
|14|Reverse major sugar H-bond count|
|15|Reverse minor phosphate H-bond count|
|16|Reverse major phosphate H-bond count|
|17|Continuous PFM position, azimuth degrees, radial Å, axial Å|
|18|Motif-source PMID, structure-primary PMID, PDB ID, motif collection ID|
|19|Geometry program, version|
|20|Contact program, HBPLUS version|
|21|Format version, PDB model, motif DNA chain, partner DNA chain, protein chain, signed anchor step offset, evidence flag, fractional-position method flag, COM scope flag|

Row 21 flags: evidence 1 exact experimental human TF, 2 ortholog, 3 paralog,
4 predicted (only 1 implemented). Fractional position 0 measured
interpolation, 1 extrapolation. COM scope 0 all observed protein-chain atoms,
1 standardized domain (not implemented). Anchor offset 0 measured first motif
base pair, negative/positive for B-DNA extrapolation before/after paired
coordinates. No hashes. PDB revision, source repository, motif metadata,
program versions, candidate order, score and DNAproDB processing date in
the provenance JSON.

Position 1 is the first motif nucleotide, even if unpaired. Positive long axis
is the matching strand 5'→3'; fitted by PCA of observed C1' pair midpoints.
Zero azimuth is the vector from its C1' to its partner C1', perpendicular to
the axis. Right-handed positive rotation about the long axis; modulo 360.
For unpaired first nucleotide (or missing terminal sugar coordinates) use
3.4 Å rise and +360/10.5° twist per base step from nearest paired coordinate.
Position uses piecewise interpolation of paired-centre projections and
3.4 Å/base extrapolation outside their interval. Mass-weighted COM of all
observed atoms in the selected protein chain. This is not necessarily the
full-length protein; constructs differ across PDB entries.

## Contact coverage and limitations

DNAproDB classifies helical nucleotide moieties into major-groove base (wg),
minor-groove base (sg), phosphate (pp) and sugar (sr). See
https://pmc.ncbi.nlm.nih.gov/articles/PMC7145614/.
Count distinct direct atom-pair H bonds only (water_id NA); restrict to the
selected protein chain. Require a mapped corresponding DNAproDB pair and
evaluated interface. Unpaired or unclassifiable base columns get ND.
Zero is conditional on the database and observed structure, not a statement
about missing atoms or absence of contacts in vivo. DNAproDB does **not**
assign phosphate/sugar H bonds to major/minor grooves, so eight rows remain
ND; unsplit counts and raw bond assignments are separate audit TSVs. The
four base rows are provisional, not validated as numerically equivalent to
Jolma et al. 2015. Do not fill missing values with zero.

## SPI1 pilot (human)

ID-0123, original Jolma et al. Cell 2013 PMID 23332764. The TF-only run
identified 42 RCSB candidate entities and rejected 40NP_3, then selected
8E3K_3, human PU.1 ETS domain residues 165–270 (1.28 Å, primary PMID 37352101).
Match AATAAGCGGAAGTG, 16.0292 bits. First usable paired base is motif base 3;
anchor offset -2. COM at PFM position 8.837287, azimuth 349.964991 degrees,
radial 11.065725 Å, axial 26.059095 Å. Three direct major-groove base
H bonds (columns 8 and 9). Thirteen phosphate and sugar bonds are not assigned
to a groove; the raw bond table gives actual counts (12 phosphate, one sugar).
The first two columns have ND base contacts. The geometry is a straight-axis
approximation. TF-only and PDB-pinned runs produced identical numeric output.

Before production: benchmark against the legacy S3 motifs, derive/validate
backbone groove assignments, curate complete study-to-PMID mapping, pin a
Zenodo release or archive the selected source metadata, calibrate motif
matching, assess agreement across PDB copies/structures and standardize
domain COM scope. Batch only after that. The example is not a complete
structure-aware motif.

## DNAproDB integration (generator 0.2.0)

The existing contact backend remains DNAproDB. Supply an exported JSON object,
array, or directory of individual JSON records with `--dnaprodb-json`.
For example: `python generate_pfmc2.py SPI1 --pdb 8E3K --dnaprodb-json 8e3k.json --dnaprodb-release 3.0` (specify release only if known).
The separate `_motif_mapping.json` records nucleotide IDs, motif columns,
protein chain, COM, coordinate frame and direct hydrogen bonds. It is our
extension, not an upload format supported by DNAproDB. The 21-row PFMC2
format is unchanged. The bundled SPI1 example is the previous 0.1.0 result.
The current database download is a MongoDB dump; restore and export individual
JSON records or arrays before using this adapter. Direct MongoDB access is not
implemented. RCSB and motif metadata are still retrieved or read from cache.
Cite Mitra et al., Nucleic Acids Research, doi:10.1093/nar/gkae970.
Adapter tests use synthetic records; live integration has not been rerun.

## Batch pilot (21 December 2026)

Run from this directory with the same dependencies:

```bash
nohup python batch_pfmc2.py pilot/panel.tsv --out pilot_local --workers 6 --max-candidates 3 --timeout 150 > pilot_local.log 2>&1 &
```

One manifest row identifies a human TF and an explicit SELEX motif ID;
optional `pdb` constrains the search. Each job has its own cached inputs,
logs, status JSON and outputs; the batch emits an incrementally updated
summary.json (nonzero exit if any job fails). Repeat with the same output
and cache to reuse checked successes, retry failures without PFMC2, and
revalidate evidence. Use a new output directory for changed parameters or
to review/regenerate a previously written but invalid output. Keep the
cache: the validator needs original downloaded PFM, mmCIF, entity and
DNAproDB records. Do not publish caches indiscriminately.

```bash
nohup python catalogue_manifest.py .batch_cache/metadata.tsv all_representatives.tsv
```

The catalogue command only enumerates representative human HT-SELEX entries,
including multiple representatives per TF; it does not start the full run.
The committed pilot uses one preselected motif per TF and at most three
candidate entities. See [pilot/results.md](pilot/results.md). The pilot is
not a production database. In particular a successful consistency check
is not proof of motif specificity, and alternative binding modes have not
yet been resolved. Code and tests by ChatGPT under Jussi Taipale's direction.

## DNAproDB-first v0.3.0 pipeline and shuffled-PFM pilot (23 December 2026)

Generator v0.3.0 integrates `dnaprodb_inventory.py` and `partial_alignment.py`:

- **Exact human TF retrieval:** Resolves reviewed human UniProt accessions (`organism_id:9606`) in addition to exact human RCSB gene queries without substituting orthologs.
- **DNAproDB primary + PDB fallback:** Reads DNAproDB interfaces first (supporting mismatched pairs and nicked strands) and falls back to RCSB biological assembly mmCIF (`-assembly1.cif.gz`, then ASU `.cif`) when DNAproDB is unavailable or lacks a target TF interface, keeping all 12 contact rows `ND`.
- **Symmetry-generated duplexes:** Verifies DNAproDB `assembly_chains` against biological assembly 1 coordinates via 3D nucleotide origins and H-bond/contact distances.
- **Partial PFM matches & origin preservation:** Evaluates ungapped terminal-overhang alignments (`--min-overlap`, `--min-info-fraction`) while always preserving PFM base 1 as the coordinate origin via B-DNA extrapolation (`3.4 Å` rise, `+360/10.5°` twist) and keeping unobserved contact cells `ND`.
- **Multimeric orientations & symmetry clustering:** Enumerates all contacting target-TF chains and tied/near-tied motif orientations (`--orientation-gap-bits`), clustering geometrically equivalent symmetry copies so they are not double-counted.
- **Full retention with `ND`:** Retains every retrieved exact-human TF–DNA structure (including mapping, geometry, or annotation failures) as validated 21-row PFMC2 + provenance/inventory JSON with `ND` for unknowns.
- **Shuffled-PFM controls:** Computes 200-replicate column-shuffled empirical p-values per duplex and supports end-to-end shuffled-PFM batch control replicates (`--shuffled-controls`).

```bash
python3 batch_pfmc2.py pilot/panel.tsv --out pilot_v3/run --workers 6 --max-candidates 3 --shuffled-controls 5
```

See [pilot_v3/results.md](pilot_v3/results.md) for separate retrieval, mapping, annotation, and shuffled-control coverage tables.

## PFMC2 format revision 0.2 (23 rows) and 401-motif catalogue (23 December 2026)

Generator v0.4.0 bumps `.pfmc2` Row 21 column 1 to `0.2` and appends two compact, numbers-only diagnostic rows (using `ND` only when unknown, no text/headers) so anomalous records can be traced directly to alignment or axis-fit issues without external JSON:

| Row | Content (tab-separated, numbers or `ND`) |
|---:|---|
|22|Motif alignment fit (6 numbers): `score_bits`, `score_gap_bits`, `empirical_p` (200-shuffle null), `motif_start` (1-based first aligned PFM column), `overlap_bp`, `min_heavy_dist_A`|
|23|3D axis fit, structure & multimer (7 numbers): `resolution_A`, `n_paired_bp`, `axis_rms_A` (perpendicular RMS deviation of bp midpoints from fitted PCA axis, Å), `mean_rise_A` (Å/bp), `symmetry_flag` (`0` ASU, `1` symmetry assembly), `total_modes`, `symmetry_group_size`|

All 401 representative human HT-SELEX motifs (297 unique human TFs) were extracted with `--max-candidates 5`, `--shuffles 200`, and `--shuffled-controls 1` (atomic shared cache): 401/401 jobs and 492/492 `.pfmc2` files validated. See [catalogue_v4/results.md](catalogue_v4/results.md).

## Tiered extension: Tier-2 orthologs & Tier-3 gated paralog DBD-core transfer (23 December 2026)

On branch `pfmc2-homology-transfer`, we benchmarked paralog transfer via leave-one-TF-out cross-validation on known calibrated human TFs ([homology_pilot/results.md](homology_pilot/results.md)), added a bystander-chain filter (`pos ∉ [0.5, width+0.5]` with `0` direct base H bonds) to `generate_pfmc2.py`, and built a strictly provenance-tagged tiered atlas across all 401 representative motifs (297 human TFs):

- **Tier 1 (`evidence_flag = 1`, `com_scope_flag = 0`):** Clean calibrated exact human experimental structures (`66` motifs / `55` TFs).
- **Tier 2 (`evidence_flag = 2`, `com_scope_flag = 0`):** Verified non-human ortholog experimental structures (`tier2_orthologs.py`, `13` clean calibrated motifs / `11` TFs; `40/40` `.pfmc2` files validated).
- **Tier 3 (`evidence_flag = 3`, `com_scope_flag = 1`):** Gated paralog DBD-core coordinate transfers (`tier3_paralogs.py`, `80` motifs / `55` additional TFs; `157/157` `.pfmc2` files validated) for non-C2H2 families (`dbd_seq_id >= 0.40` over `>= 35 aa`, PFM alignment `score >= 0.65`, 200-shuffle `p <= 0.05`, in-aligned-window guard, all 12 contact rows strictly `ND`). End-to-end column-shuffled PFM negative control FP rate: `3/225` (`1.33%`).
- **Combined clean coverage:** `159/401` motifs (`39.7%`; `154/299 = 51.5%` non-C2H2) and `121/297` human TFs (`40.7%`; `116/214 = 54.2%` non-C2H2), with `97` C2H2 ZF motifs (`78` TFs) explicitly reserved for Tier-4 co-folding. See [tiered_atlas/results.md](tiered_atlas/results.md).

## PFMC2 format revision 0.3 (25 rows): Dual-shell 3D structural footprints (24 December 2026)

On branch `pfmc2-footprint`, generator v0.5.0 bumps `.pfmc2` Row 21 column 1 to `0.3` and appends two numbers-only structural footprint rows (`footprint.py`) for downstream motif-matching co-occupancy and steric-clash scoring:

| Row | Content (tab-separated, numbers or `ND`) |
|---:|---|
|24|Dual-shell 3D cylindrical envelope (8 numbers, `p02–p98` core, DBD-scoped to `<= 20.0 Å` from DNA): `dna_pos_min`, `dna_pos_max` (DNA-contacting protein heavy atoms `<= 5.0 Å` to bound duplex, capturing overhangs `< 1` or `> W`), `body_pos_min`, `body_pos_max`, `phi_start`, `phi_span` (global PFM base-1 azimuthal wedge in degrees matching Row 17), `r_min_A`, `r_max_A`|
|25|Per-motif-column chemical DNA groove/backbone occupancy (`W` integers `0..15` or `ND` if unobserved, `<= 4.5 Å` heavy-atom cutoff): `+1` major-groove base, `+2` minor-groove base, `+4` forward-strand backbone, `+8` reverse-strand backbone|

Benchmarked on 58 unique real co-bound crystal TF pairs (`638` native + screw-shifted placements): `F1 = 84.4%` (`Sens = 87.0%`, `Spec = 80.1%`, `Native Dimers OK = 60.3%` in `balanced` mode; `Spec = 89.7%`, `Native Dimers OK = 69.0%` in `strict` mode) versus `F1 = 67.4%` (`0%` specificity) for 1D PFM overlap. All **415 / 415** DBD-scoped Tier 1–3 `.pfmc2` v0.3 files (`159` motifs / `121` TFs, `med_r_max_A = 27.6 Å`) are validated in [atlas_v03/results.md](atlas_v03/results.md).

### Differentiable 3D footprint CNN layer (`diff_footprint.py`)

`diff_footprint.py` renders `.pfmc2` v0.3 Row 24 + Row 25 (with RC-symmetric linear tent interpolation for even-width motifs) into a translation- and reverse-complement-equivariant `C = 10` local base-pair-frame `conv1d` kernel (`4` inner groove/backbone channels + `6` outer 60° helical-sector body channels) with exact analytical gradients, exact algebraic self-exclusion, competitive clash/cooperativity equilibrium updates, and an opposite-groove transcriptional synergy readout (`w_syn_opp`).

- **Crystal-dimer continuous clash benchmark (`58` pairs / `638` placements):** `C = 6` outer helical-sector kernel achieves **`AUROC = 0.926`**, **`Best F1 = 86.2%`**, and `C = 10` dual-shell achieves **`AUROC = 0.883`**.
- **1-step Boltzmann partition competition & prior-anchored fine-tuning (`BoltzmannFootprintCooccupancyModel`, `pilot_boltzmann_cnn.py`, `8` real TFs, `10` held-out unseen pairs, 3 seeds):** Replaces iterative mean-field inhibition with divisive Boltzmann normalization ($p = z_{\text{eff}} / (1 + z_{\text{eff}} + Z_{\text{comp}})$) + contrast-sharpened opposite-groove coupling (`w_opp_boost`, `Ft_opp`) + saturating synergy readout + warmup + prior-anchored regularization $\alpha \|\theta - \theta_{\text{PFMC2}}\|^2$. Achieves **`UNSEEN-PAIR R² = 0.466 ± 0.061`** (`N = 100`), **`0.636 ± 0.015`** (`N = 300`, `Seen = 0.639`, `opp_coop RMSE = 0.740`), and **`0.627 ± 0.002`** (`N = 600`) versus `0.035 / 0.215 / 0.294` for an unconstrained 2-layer 1D CNN (`+0.33` to `+0.43 R²` gain, up to `55×` tighter seed stability than Mean-Field).
- **Real crystal heterodimer validation (`benchmark_heterodimers.py`, `7` multi-family crystal heterodimers using independent single-TF footprints from separate PDBs):** **`6/7 (85.7%)`** native heterodimers pass zero-shot (including `NFAT + FOS/JUN 1A02` after `20 Å` DBD-scoping and automatic `opposite_groove_cooccupancy` classification on `PBX1 + HOXA9 1PUF` at 7 bp PFM overlap); `PFMC2 v0.3` beats all 1D baselines (`F1 = 65.2%`, `Spec = 90.5%`, zero-shot continuous **`Diff C = 6 AUROC = 0.809`**, **`Diff C = 10 AUROC = 0.795`**). The sole remaining missed native complex (`SOX2 + POU5F1 UTF1 6HT5`) cleanly isolates genuine 65° SOX DNA bending (`axis_rms_A = 6.40 Å` on Row 23) + direct PPI as the trigger for explicit ternary co-folding. See [diff_footprint_pilot/results.md](diff_footprint_pilot/results.md).

### PyTorch drop-in layer & real experimental CAP-SELEX validation (`torch_footprint.py`, `benchmark_capselex.py`)

- **PyTorch `nn.Module` (`BoltzmannFootprintCooccupancyNet`, `torch_footprint.py`):** Native `F.conv_transpose1d` + `F.conv1d` implementation verified to `< 1e-12` forward parity, `< 1e-11` autograd gradient parity across all 14 parameter groups, `4.4e-16` RC equivariance (`float64`), and `119 seqs/s` on CPU (`float32`, full 121-TF atlas, `200 bp` enhancers).
- **Real experimental CAP-SELEX benchmark (`80` motifs / `63` unique human TF–TF pairs from Jolma 2015 + Xie 2025, `80/80` zero shared PDB):**
  - *Zero-shot matched-spacing orientation control (identical 1D overlap, 1D baseline = `0.500`):* **`Diff C = 10` within-motif paired AUROC = `0.596` (`p = 0.0198`)**, `PFMC2 v0.3` strict compatible rate `68.8%` vs `59.6%` flipped, and **`50.0%` (`22/44`)** rescue of overlapping (`>= 2 bp`) CAP-SELEX heterodimers (identifying `TGIF2 + TBX21 ID-2500` as `opposite_groove_cooccupancy`).
  - *5-fold held-out unseen-pair CV (`63` disjoint TF pairs):* PyTorch `BoltzmannFootprintCooccupancyNet` with PFMC2 v0.3 priors reaches **`within-motif orientation AUROC = 0.650` (`p = 0.0010`)** and **`shifted spacing AUROC = 0.586`** vs `0.501` shifted AUROC for an unconstrained 2-layer 1D CNN and `0.535` (`p = 0.40`) for zero-prior `boltzmann_denovo`. See [capselex_pilot/results.md](capselex_pilot/results.md).

### Targeted Tier-4 Boltz-2 co-folding pilot (`pilot_tier4_boltz2.py`)

Tested Boltz-2 (`boltz 2.2.1`, CPU) on 3 compact cases (+1 shuffled-DNA negative control) spanning the two regimes proven to need explicit co-folding:
- **Known-crystal C2H2 ZF control (`HIC2 7TXC`):** Recovers X-ray crystal geometry to **`Δpos = 0.046 bp`, `Δphi = 0.24°`, `Δr = 0.27 Å`**, **`1.000` Major-groove Jaccard** (`8/9` identical Row 25 masks; `ipTM = 0.974`).
- **Unmodeled human C2H2 ZF (`OSR1 ID-3720`, 0 PDB structures) vs shuffled-DNA control:** Emits a validated Tier-4 (`evidence_flag = 4`) `.pfmc2` v0.3 file (`confidence = 0.976`, `pLDDT = 0.978`, `9/10` consecutive major-groove contacts, `phi_span = 295.2°`); shuffled DNA drops `confidence` (`-0.136`), `pLDDT` (`-0.160`), and slides off-motif (`4/10` contacts) while retaining `ipTM = 0.927`, demonstrating that Tier-4 gating requires `pLDDT` + centered groove occupancy + shuffled-DNA control.
- **DNA-bending ternary heterodimer (`SOX2 + POU5F1 UTF1 6HT5`):** Resolves the sole 1/7 straight-DNA heterodimer failure (`1` atom clash `< 2.5 Å`, `81` direct PPI contacts `<= 4.5 Å`, DNA `axis_rms_A = 4.68 Å`, `ipTM = 0.985`). See [tier4_boltz2_pilot/results.md](tier4_boltz2_pilot/results.md).

### End-to-end raw-DNA sequence-to-expression CNN pilot & GAME-style Native/HTTP adapter (`pilot_seq2expr_cnn.py`, `game_adapter.py`)

- **Raw-DNA integration (`[B, 4, 100]` -> expression):** Pairs an exact RC-equivariant HT-SELEX PWM `Conv1d` front-end (`RawDNAPWMScanner`, width-fair random-DNA null thresholds) with [`BoltzmannFootprintCooccupancyNet`](torch_footprint.py) (`torch_footprint.py`, hardened with `Z_comp / E_opp / syn_raw >= 0` clamping to prevent `float32` catastrophic cancellation on strong consensus hits) and tests 8 real human TFs (`SPI1, CREB1, FOXK1, ELK1, HNF4A, POU2F2, SOX18, TBX3`; `26` seen vs `10` strictly held-out unseen TF pairs, rare `10%` opposite-groove cooperativity + `10%` decoy controls, 3 seeds):
  - At `N = 200` / `1000`, `pwm_boltzmann_frozen` (`32` params) reaches **`UNSEEN R² = +0.809 ± 0.029`** / **`+0.808 ± 0.035`** (catastrophic error rate `> 1.0`: **`1.5%` / `1.2%`**, signed 3D contrast sensitivity **`0.77` / `0.94`**) and `pwm_boltzmann_anchored` (`624` params, end-to-end fine-tuning of both 3D body & PWM base weights) reaches **`UNSEEN R² = +0.745 ± 0.028`** / **`+0.757 ± 0.026`** (**`2.5%` / `2.2%`** catastrophic), versus **`+0.347` / `+0.295`** (**`16.5%` / `18.2%`** catastrophic, signed sensitivity **`-0.03` / `-0.06`**) for `pwm_unconstrained_cnn` (`5,825` params) and **`-0.301` / `-0.004`** for `denovo_dna_cnn`.
  - **GAME-style Native vs Local HTTP equivalence (`game_adapter.py`):** Shared predictor/evaluator verified at **`max |Native - HTTP| = 0.00e+00`** (`N = 300`, `batch_size = 64`), with Native `67.8 ms` (`4,427 seqs/s`) vs Local HTTP `635.4 ms` (`472 seqs/s`, `9.38×` overhead). Local HTTP tests thin localhost JSON API interoperability and does not claim external Apptainer GAME compliance. See [seq2expr_pilot/results.md](seq2expr_pilot/results.md).

### Gated Tier-4 Boltz-2 GPU batch pipeline (`batch_tier4_boltz2.py`, `tier4_boltz2_batch/`)

- CPU `--dry-run` (`0.4 s`) builds a sharded GPU-ready manifest covering **`88` unmodeled human C2H2 ZF motifs** (`176` Boltz-2 YAML jobs: each true consensus duplex paired with a mandatory composition-matched shuffled-DNA negative control + exact `Zn2+` ions; median `195` tokens, max `409`, estimated `~22.4 min` on 1 GPU; `9` skipped entries logged) plus **`5` flagged `POU + T-box` CAP-SELEX composite clash heterodimers**, enforcing all 4 Tier-4 acceptance gates (`evaluate_tier4_gates`). See [tier4_boltz2_batch/README.md](tier4_boltz2_batch/README.md).

### All-atom grazing-zone interface & opposite-side DNA phosphate-clamping pilot (`pilot_atomic_interface.py`)

- **Physical regime breakdown across all `80` real CAP-SELEX motifs (`45` single-TF crystal atomic+phosphate models, `0` shared PDB):** `18/80` (`22.5%`) hard backbone overlap (`min Cα < 4.5 Å`), `23/80` (`28.8%`) side-chain grazing (`Cα >= 4.5 Å, heavy < 5.0 Å`; local `χ1` repacking relieves `89.2%` of rigid side-chain clash energy), and `39/80` (`48.8%`) non-contacting (`heavy >= 5.0 Å`). **`53/80` (`66.3%`)** occupy opposite sides of the helix (`Δφ >= 90°`) and `51/80` (`63.8%`) exhibit opposite-strand phosphate clamping (`<= 5.5 Å`).
- **Classic DNA-mediated crystal controls:** Both `3WU1` (`ETS1 + RUNX1`, `min_heavy = 7.68 Å`, `Δφ = 145.8°`, `3` opposite-strand P-clamped bp, `W_min` `10.84–17.05 Å`) and `31CY` (`FLI1 + ERG`, Morgunova, `min_heavy = 9.85 Å`, `Δφ = 177.6°`, `5` consecutive opposite-strand P-clamped bp `8–12`, `W_min` pinched `17.82 → 9.49 Å`) confirm zero direct PPI with strong opposite-strand phosphate clamping.
- **Zero-shot matched-spacing orientation benchmark (`80` motifs, 1D baseline = `0.500`, zero training):** Screened electrostatics alone achieves `paired AUROC = 0.6021 (p = 0.0141)`; repacked clash + electrostatics reaches **`0.6396 (p = 0.0008)`** (`0.617, p = 0.045` on overlapping `>= 2 bp` motifs where coarse `C=10` is `0.477`); opposite-strand phosphate clamping (`bb_net`) reaches **`0.600 (p = 0.0227)`** on unbiased `shared_P >= 2` (`n = 62`), whereas single-TF local phosphate shift vectors (`phos_dot = 0.523, p = 0.57`) are noisy across heterogeneous oligo crystals. Combining coarse 3D footprints + electrostatics + opposite-strand phosphate clamping (`comb_c10_elec_bb`) reaches **`paired AUROC = 0.6875 (p = 0.0003)`** overall and **`0.774 (p = 0.0007)`** in the unbiased grazing band (`n = 31`). See [atomic_interface_pilot/results.md](atomic_interface_pilot/results.md).

### Differentiable opposite-strand phosphate clamping & outer-shell 6-sector electrostatics in `BoltzmannFootprintCooccupancyNet` (`torch_footprint.py`, `benchmark_capselex_elec_bb.py`)

- **Fused `O(K·L)` PyTorch extensions (opt-in, exact `< 1e-12` NumPy parity when disabled, `< 1e-12` RC equivariance in `float64` when enabled):**
  1. `use_opp_bb_clamping=True`: pure asymmetric opposite-strand phosphate clamping (`ReLU(FWD_BB - REV_BB) <-> ReLU(REV_BB - FWD_BB)` from existing `.pfmc2` v0.3 Row 25; zero self-overlap and identically zero on head-on both-strand clashes).
  2. `init_charge_kernels=(Q_pos, Q_neg)` via `charge_kernels_from_atomic_model(..., r_min_A=12.0, kappa_phi=4.0)`: outer protein–protein electrostatic shell (`r >= 12 Å`, excluding the universal inner DNA-binding basic patch), fused directly into the Boltzmann `Z_comp` `conv_transpose1d + conv1d` pass as strictly positive like-charge partition repulsion (`λ_q_pos`, `λ_q_neg`; `use_q_attr=False` by default because rigid monomer `Q_pos·Q_neg` has inverted sign on colliding decoys).
- **CAP-SELEX benchmark (`80` real motifs / `63` disjoint TF–TF pairs, `0` shared PDB, 3 seeds):**
  - *Zero-shot (`0` fitted params, 1D = `0.500`):* Monotonic improvement on every metric from `zeroshot_v03` (`ALL = 0.6018, SHIFTED = 0.5981, ORIENT = 0.6854`) -> `+elec` (`0.6121 / 0.6051 / 0.7000`) -> **`+oppbb+elec` (`ALL = 0.6167, SHIFTED = 0.6089, ORIENT = 0.7083, p = 0.00010`)**.
  - *3-seed 5-fold strictly unseen-pair CV (class-balanced BCE):* `shared_v03_elec` beats `shared_v03` on every metric (`ALL 0.5850 -> 0.5992`, `SHIFTED 0.5845 -> 0.5974`, `ORIENT 0.6417 -> 0.6486, p = 0.00020`); `full_v03_oppbb_elec_froz` beats `full_v03_frozen` on every metric (`ALL 0.5786 -> 0.5919`, `SHIFTED 0.5871 -> 0.5989`, `ORIENT 0.6222 -> 0.6556, p = 0.00050`); and `full_v03_oppbb_elec_anc` beats `full_v03_anchored_body6` on `ALL` (`0.5927` vs `0.5803`) and `SHIFTED` (`0.6022` vs `0.5917`, `ORIENT = 0.6583 ± 0.0000`). Unconstrained cooperativity weights (`w_opp_boost`, `w_bb_boost`, `w_syn_bb`) invert negative under synthetic close-decoy binary classification (`shared_v03_oppbb = 0.5743`), highlighting the need for continuous expression supervision or positive priors when training cooperativity terms.
  - *CPU inference throughput (`float32, K = 44, L = 200 bp, B = 64`):* `82.3 ms` (`777.9 seqs/s`) vs `54.6 ms` (`1171.6 seqs/s`) baseline (`1.51×`). See [capselex_pilot/elec_bb_ablation.md](capselex_pilot/elec_bb_ablation.md).
- **Discrete co-occupancy sanity fixes (`footprint.py`, `atlas_v03/` provenance `body_sec6`):**
  - Added full-span per-bp 6-sector local-frame body masks (`body_sec6`, auto-loaded from sibling `*_provenance.json` with zero 25-row `.pfmc2` v0.3 schema breakage) to eliminate single-wedge azimuthal smearing on bipartite/helix-wrapping DBDs (`POU2F1` `267.6°`, `EGR1` `274.0°`), rescuing `2/2` (`ID-1025 POU2F1+ELK1`, `ID-1363 POU2F1+DLX2`) false clashes (`39/39 = 100.0%` non-contacting CAP-SELEX pass rate, `0` false clashes).
  - Guarded `groove_clash_bp >= 3` in `mode="balanced"` with `(phi_ov >= 10° or backbone_clash_bp >= 1)` and exposed `delta_phi_deg`, `opposite_strand_bb_bp`, `is_opposite_side`, and `body_sec6_overlap_cells`: both independent `ERG_5YBD` (`Δφ = 166.8°`) and monomer `ELK1_1DUX` (`Δφ = 151.9°`) now pass the Morgunova `31CY` opposite-side geometry (`is_opposite_side = True`, `opposite_strand_bb_bp = 4`, `phi_ov = 0.0°`), while the `58`-pair crystal dimer benchmark improves to **`F1 = 85.0%`** (`Spec = 83.5%`, `NativeDimersOK = 65.5%` = `38/58`, `Sens = 85.7%`, zero regression on `6/7` classic heterodimers).

### Consolidation: Self-contained Row 26, `scan_cooccupancy.py` CLI, & Tier-1 monomer expansion (26 December 2026)

- **Module map:**
  - *Core library & CLI:* `generate_pfmc2.py`, `footprint.py` (supports optional self-contained Row 26 `body_sec6` via `format_body_sec6_row` / `read_pfmc2_footprint` while remaining backward-compatible with 25-row v0.3), `diff_footprint.py`, `torch_footprint.py`, `game_adapter.py`, `scan_cooccupancy.py` (`pair` spacing/orientation scanner & `seq` FASTA/DNA PWM + 3D co-occupancy scanner).
  - *Atlas pipelines:* `batch_pfmc2.py`, `tier2_orthologs.py`, `tier3_paralogs.py`, `build_v03_atlas.py`, `batch_tier4_boltz2.py`.
  - *Benchmarks & exploratory pilots:* `benchmark_*.py` and `pilot_*.py`.
- **Key human Tier-1 monomer expansion (`atlas_v03/`):** Added **`63`** validated (`0` errors) Tier-1 experimental `.pfmc2` v0.3 files across **`15` additional human TFs** skipped by Osmala's `representative = YES` filter (`ARNT, ATF2, CEBPB, ETS2, ETV1, ETV4, FLI1, HNF1A, JUN, KLF4, NR3C1, POU5F1, RXRA, VDR, YY1`), expanding `atlas_v03/` to **`468` validated `.pfmc2` files across `135` unique human TFs**.

### Real human enhancer quantitative expression benchmark (`benchmark_lentimpra.py`, Agarwal et al. Nature 2025)

- **Protocol (`HepG2` & `K562`):** `rev == 0` unique genomic loci (`122,926` HepG2, `196,664` K562), constant 15-bp vector adaptors stripped (`200 bp` CREs), strict chromosome-disjoint folds (`Train ⊆ folds 1..8`, `Val = fold 9` `N = 2,000`, `Test = fold 10` `N = 4,000`), `K = 36` human `.pfmc2` v0.3 TFs, `N_train ∈ {500, 2000, 5000}` across `3` seeds (`11, 22, 33`).
- **Results (`fold 10` unseen-chromosome Pearson `r`, mean ± std across 3 seeds):**
  - **HepG2 (`N = 500 / 2,000 / 5,000`):** `pwm_boltz_v03_anchored` (`3,359` params) reaches **`0.4735 / 0.5432 / 0.5927`** (`R² = +0.209 / +0.289 / +0.347`, Top-5% RMSE `1.387` at `N = 5,000`) vs `pwm_boltz_v03_frozen` (`119` params: `0.4709 / 0.5180 / 0.5385`), `pwm_boltz_shuffled_3d` (`0.4694 / 0.5106 / 0.5348`), `pwm_additive` (`0.4577 / 0.5146 / 0.5324`), `pwm_unconstrained_cnn` (`41,929` params: `0.3160 / 0.4424 / 0.5186`), and `denovo_res_cnn` (`62,833` params: `0.2983 / 0.4212 / 0.5200`, `R² = +0.254`).
  - **K562 (`N = 500 / 2,000 / 5,000`):** `pwm_boltz_v03_anchored` (`3,359` params) reaches **`0.4616 / 0.5267 / 0.6071`** (`R² = +0.196 / +0.273 / +0.359`) vs `pwm_boltz_v03_frozen` (`0.4549 / 0.4860 / 0.5004`), `pwm_boltz_shuffled_3d` (`0.4520 / 0.4837 / 0.4965`), `pwm_additive` (`0.4484 / 0.4806 / 0.4915`), `pwm_unconstrained_cnn` (`0.3800 / 0.4249 / 0.4961`), and `denovo_res_cnn` (`0.3159 / 0.4681 / 0.5834`, `R² = +0.309`, lower K562 Top-5% RMSE `0.738` vs `0.806` since `GATA1` is absent from the `K = 36` panel).
- **Honest dissection:** `pwm_boltz_v03_frozen` beats both `pwm_additive` and `pwm_boltz_shuffled_3d` on all `6/6` `(cell, N)` means (`+0.002` to `+0.007` over shuffled 3D, with generic Boltzmann competition explaining roughly half of `frozen − additive`), steric clash barriers stay strictly positive across all runs, canonical lineage TFs (`HNF1A, ARNT, ELK1, ETS1` in HepG2; `FLI1, SPI1, ETS1, KLF4` in K562) are recovered automatically, while unconstrained global synergy scalars (`w_syn_bb`, `w_opp_boost`) shrink near zero/negative at `N = 5,000`, motivating pair-conditioned cooperativity and a `pwm_additive_anchored` follow-up ablation.
- **GAME-style Native vs Local HTTP equivalence (`400` real 200-bp HepG2 CREs, `batch_size = 64`):** **`max |Native - HTTP| = 0.00e+00`** (`Native 159.9 ms = 2,501 seqs/s` vs `Local HTTP 987.6 ms = 405 seqs/s`, `6.18×`). See [lentimpra_pilot/results.md](lentimpra_pilot/results.md).
- **Controlled `N = 5,000` end-to-end ablation (`benchmark_lentimpra_ablation.py`, 3 seeds each on HepG2 & K562):** Prior-anchored PWM fine-tuning (`pwm_additive_anchored`: `0.5839` HepG2 / `0.5988` K562) drives most of the frozen -> anchored leap (`+0.0515` / `+0.1073`), while `pwm_boltz_v03_anchored` (`0.5927` / `0.6071`) adds a consistent **`+0.0088` (HepG2, 3/3 seeds)** and **`+0.0083` (K562, 3/3 seeds)** on top of `pwm_additive_anchored`, splitting ~50/50 between generic Boltzmann competition (`+0.0049` / `+0.0041`) and true TF-specific `.pfmc2` v0.3 geometry (`+0.0039` / `+0.0042` over `pwm_boltz_shuffled_3d_anchored`, winning `5/6` seeds). Optional `O(R·L)` RC-invariant rank-4 pair-conditioned cooperativity (`pair_coop_rank=4` in `torch_footprint.py`) slightly underperforms at `N = 5,000` (`0.5873` / `0.6054`), indicating pair matrices require full-scale GPU data (`~98k–157k` CREs). See [lentimpra_pilot/ablation_results.md](lentimpra_pilot/ablation_results.md) and [GPU_HANDOFF.md](GPU_HANDOFF.md).

### GPU Track A & Track B: Tier-4 Boltz-2 Expansion (`160` TFs) & Full-Scale Agarwal 2025 lentiMPRA (`98k–157k` CREs, RTX 3060)

- **Track A — Tier-4 Boltz-2 GPU Batch & Erythroid Monomers (`batch_tier4_boltz2.py`, `promote_tier4_and_erythroid.py`):**
  - Co-folded `84/88` unmodeled human C2H2 ZF motifs (`168` true + composition-matched shuffled-DNA structures; `4` largest 10–12 ZF arrays >335 tokens transparently logged as `oom_12gb_vram` on 12 GiB RTX 3060) plus all `5/5` flagged `POU + T-box` CAP-SELEX dimers (`10` structures) in `48.5 min` GPU wall time using deduplicated shared MSAs.
  - **`25 / 88` C2H2 ZF motifs (`23` unique new human TFs)** passed all 4 automated acceptance gates (`conf >= 0.90`, `pLDDT >= 0.90`, shuffled-DNA specificity delta `>= +0.05`, groove occupancy `>= 50%`) and were promoted into `atlas_v03/tier4/` as validated 26-row `.pfmc2` v0.3 files (with Row 26 `body_sec6`, `0` validation errors). Crucially, **`54/84`** C2H2 ZFs failed the paired shuffled-DNA control (`Δ < +0.05`), confirming that raw Boltz-2 confidence alone is insufficient without shuffled-DNA gating.
  - **`3/5` POU + T-box CAP-SELEX dimers** (`POU2F2_TBX21`, `POU4F1_TBX21`, `POU2F1_TBX21 ID-1037`) resolved straight-DNA steric clashes (`0` clashes `<2.5 Å`, `8.8–17.7°` DNA bend, `Δconf = +0.046` to `+0.200`).
  - Added erythroid **`TAL1`** (Tier-1 exact human `2YPA`/`2YPB`, JASPAR `MA0091.2`, `emp_p = 0.0050`) and **`GATA1`** (Tier-2 verified mouse ortholog `3VD6`/`3VEK`, `98.96%` DBD id, `ID-1392`, `emp_p = 0.0348`), expanding `atlas_v03/` to **`497` validated `.pfmc2` v0.3 files across `160` unique human TFs** (`0` errors). See [tier4_boltz2_batch/results.md](tier4_boltz2_batch/results.md).
- **Track B — Full-Scale GPU lentiMPRA Benchmark (`benchmark_lentimpra_gpu.py`, `K = 160` TFs, full `fold 10`: `12,298` HepG2 & `19,670` K562 CREs, `N ∈ {500, 2k, 5k, 20k, full}`, 3 seeds `[11, 22, 33]`):**
  - **HepG2 (`N = full 98,336`):** `hybrid_boltz_legnet` reaches **`0.7200 ± 0.0043`** (`hybrid_boltz_rescnn` **`0.7168 ± 0.0012`**, `R² = +0.5121`, `CatErr > 1 = 4.4%`), beating standalone `human_legnet` (`0.7092 ± 0.0030`) across **all 5/5 sample-size regimes** (`+0.1540` at `N=500` to `+0.0108` at `N=98k`). Pure `pwm_boltz_v03_anchored` (`14,891` params, 57× smaller than `human_legnet`) reaches **`0.7098 ± 0.0005`** (`+0.0106` over `pwm_additive_anchored` `0.6992`, `+0.0021` over `pwm_boltz_shuffled_3d_anchored` `0.7077`, `3/3` seeds), with a **`+0.0165`** gain on close-spaced `<= 12 bp` CREs (`n = 2,993`) — **3.1× larger** than on widely-spaced `> 12 bp` CREs (`+0.0053`, `n = 1,907`).
  - **K562 (`N = full 157,328`):** `pwm_boltz_v03_anchored` reaches **`0.7372 ± 0.0009`**, beating `pwm_additive_anchored` (`0.7312`, `+0.0060`, `3/3` seeds) and `pwm_boltz_shuffled_3d_anchored` (`0.7343`, `+0.0029`, `3/3` seeds) while learning positive asymmetric opposite-strand phosphate clamping (`w_bb_boost = +0.231` to `+0.257`, `3/3` seeds). Honest negative finding: standalone `human_legnet` (`22` epochs, `lr = 5e-3`) reaches **`0.7717 ± 0.0060`** vs `hybrid_boltz_legnet` (`0.7504`, undertrained on its `6`-epoch damped residual schedule) on K562, and bilinear `pair_coop_rank ∈ {4, 8}` trails `pwm_boltz_v03_anchored` on both cell types even at `98k–157k`.
  - **GAME Native vs Local HTTP equivalence (`512` real HepG2 CREs, `cuda`):** **`max |Native - HTTP| = 1.19e-07`** (`equivalent = True`) for both `pwm_boltz_v03_anchored` (`3,081 seqs/s`) and `hybrid_boltz_legnet` (`1,505 seqs/s`). See [lentimpra_gpu/gpu_results.md](lentimpra_gpu/gpu_results.md).






