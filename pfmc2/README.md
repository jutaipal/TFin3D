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

## PFMC2 format revision 0.3 (27 rows) & pure-NumPy 3D steric kernel (25 December 2026)

On branch `pfmc2-steric-envelope` (branched off `pfmc2-homology-transfer`), we extend the numbers-only `.pfmc2` schema with four strictly additive rows capturing measured 3D DBD steric volume and groove occlusion, paired with a reusable pure-NumPy steric hindrance kernel engine for downstream sequence models (e.g. [`jutaipal/self-abstracting-networks`](https://github.com/jutaipal/self-abstracting-networks), branch `vep-3d-steric-clutter`):

| Row | Content (tab-separated, numbers or `ND`) |
|---:|---|
|24|Measured DBD 3D steric envelope in the Row 17 B-DNA cylindrical frame (8 numbers): `n_heavy_atoms`, `rg_A`, `r90_A`, `z_min_bp`, `z_max_bp`, `r_min_A`, `r_max_A`, `phi_half_span_deg`|
|25|Per-column minimum protein heavy-atom distance (Å) to major-groove base atoms (`W` columns)|
|26|Per-column minimum protein heavy-atom distance (Å) to minor-groove base atoms (`W` columns)|
|27|Per-column minimum protein heavy-atom distance (Å) to sugar-phosphate backbone atoms (`W` columns)|

- **Backward compatibility:** `_write_pfmc2` in `generate_pfmc2.py` keeps the 23-row `0.2` format by default and emits 27-row `0.3` records when `steric_envelope` or `groove_occlusion` is supplied. `steric_kernel.py` parses v0.1 (21 rows), v0.2 (23 rows, using graceful family-`Rg` + H-bond fallback), and v0.3 (27 rows) seamlessly with zero PyTorch dependency.
- **Modules:**
  - `steric_envelope.py` — computes Row 24 `StericEnvelope` and Rows 25–27 `GrooveOcclusion` directly from protein and DNA heavy-atom coordinates.
  - `steric_kernel.py` — builds translation-invariant `(2*M, 2*M, 2*max_dp + 1)` steric clash (`C`), grazing-contact (`G`), and signed surface clearance (`D`) tensors respecting exact B-DNA C2 dyad strand symmetry.
  - `validate_ternary_sterics.py` — validates `naive_1d` vs. `v02_sphere` vs. `v03_envelope` against exact 3D heavy-atom collisions on five real RCSB ternary TF–TF–DNA crystal structures (`1GT0`, `1PUF`, `1K78`, `4L0Y`, `1FOS`), reducing co-bound false clashes from `4/5` (`naive_1d`) and `2/5` (`v02_sphere`) to `1/5` (`1FOS` obligate coiled-coil heterodimer) and reaching `88.2%` overall accuracy (`cross-TF AUROC = 0.869`). See [steric_validation/RESULTS.md](steric_validation/RESULTS.md) for full tables and limitations.
  - `test_steric_kernel.py` — unit tests covering Row 24–27 round-trips, v0.2/v0.3 compatibility, C2 dyad symmetry, and opposite-face vs. same-face steric behavior.

## ADMC2 / PFMC2 format revision 0.4 (44 rows): denoised adjacent dinucleotides (25 December 2026)

To capture genuine adjacent-dinucleotide dependencies (DNA shape, minor-groove kinks, `CpG`/steric base-step coupling) without overfitting independent columns, `admc2.py` defines **`.admc2`** (PFMC2 format revision `0.4`) as a strictly backward-compatible superset of `.pfmc2` v0.3:

| Row | Content (tab-separated, numbers or `ND`) |
|---:|---|
|1–27|Identical to PFMC2 v0.3 (Row 21 format version `0.4`)|
|28|Per-step dinucleotide mutual information `MI_j` in bits (`W - 1` columns; `0.0` when tested and replaced by mononucleotide outer product; `ND` when untested)|
|29–44|Full rectangular `16 × (W - 1)` adjacent-dinucleotide matrix in canonical `motifscan` order (`first_base * 4 + second_base`: `AA, AC, AG, AT, CA, ..., TT`)|

- **Overfitting filter:** `fit_denoised_dinuc_from_counts` (for HT-SELEX / `.adm` counts) and `fit_denoised_dinuc_from_energy_residuals` (for CNN adjacent 2-bp ISM) apply a dual step-level gate (statistical significance **and** minimum effect size `MI_j >= 0.04` bits). Non-significant steps are filled with the exact mononucleotide outer product `P_j(a) * P_{j+1}(b)` (identically zero PMI, zero extra parameters); significant steps apply mononucleotide-product Dirichlet shrinkage `(N_obs + alpha * P_j * P_{j+1}) / (N + alpha)` preserving exact mononucleotide marginals.
- **Pure-NumPy / zero SciPy:** exact $\chi^2_9$ survival function, reverse-complement-symmetric ADM scorer (`score_windows_admc2`), and $O(W)$ left-to-right Markov sampler (`sample_admc2_instance`), verified by `test_admc2.py`.
- **Format converters (`admc2_to_pfm`, `admc2_to_adm`, and CLI in `admc2.py`):** Converts `.admc2` (or `.pfmc2`) files to standard 4-row tab-separated `.pfm` and MODER2/`motifscan` `.adm` (`16` `ADM_DI XY` conditional-transition rows + `4` `ADM_MONO_X` rows; directly readable by `tss_motif.read_pfm` / `tss_motif.read_adm`). Usage: `python3 pfmc2/admc2.py input.admc2 --pfm --adm` (or `--to-pfm out.pfm --to-adm out.adm`).
- **HT-SELEX reads → `motifscan` → `.admc2` helper (`selex_to_admc2.py`):** Learns unbiased multinomial PWMs and background-corrected adjacent-dinucleotide counts from raw HT-SELEX reads (`.fastq`/`.fa`/`.seq`, plain or `.gz`) using `jutaipal/motifscan` (`tss_motif`), denoises Rows 28–44 via `admc2.py`, and attaches 3D structural data via a 4-tier cascade: existing `TFin3D` `.pfmc2` models (`--struct-mode existing`), live Rohs DNAproDB + RCSB PDB rederivation with Row 24–27 sterics (`--struct-mode rederive`), local AlphaFold 3 `.cif` ingestion with `evidence_flag = 4` (`--struct-mode af3 --af3-cif ...`), or sequence-only fallback. Validated on 4 real ENA `PRJEB3289` HT-SELEX runs (`SPI1`, `ELK1`, `MAX`, `SRF`; see [selex_admc2_pilot/RESULTS.md](selex_admc2_pilot/RESULTS.md) and `test_selex_to_admc2.py`).
