# Twenty-TF feasibility pilot — 2026-12-21

**Outcome:** 3/20 (15%) generated PFMC2 records passing technical consistency
checks. 17/20 failed generation, not a claim that structures do not exist.
The complete representative catalogue has 401 motifs for 297 human gene
symbols, from the current public Osmala TFBS GitHub metadata (not the pinned
Zenodo archive). No full-scale computation was started.

## Results

| TF | PDB | PFM position | Azimuth (deg) | PWM bits | Next-best gap (bits) | Evaluated base-groove cells | Direct base H bonds |
|---|---|---:|---:|---:|---:|---:|---:|
| SPI1 | 8E3K | 8.837 | 349.965 | 16.029 | 59.258 | 48/56 | 3 |
| CLOCK | 4H10 | 5.252 | 253.692 | 10.177 | 0.131 | 40/40 | 4 |
| PAX5 | 1MDM | 10.143 | 216.301 | 1.011 | 11.113 | 72/72 | 10 |

160/168 base-groove cells evaluated across these three records; all eight
backbone groove rows per motif remain ND. The source checks compare the
unmodified PFM, reconstructed observed DNA window, PWM score and rank, exact
human gene entity and chain, mass-weighted COM, frame orthonormality,
cylindrical projection, DNAproDB direct H-bond atom-pair set, pairing and
exported counts. This is technical consistency, not an independent
biological validation of the annotations. The first motif base is always
the origin, SPI1 uses -2 bp B-DNA anchor correction. CLOCK's competing
window is very close in score; PAX5's absolute PWM match is weak. Both
require review before biological use. SPI1 reproduces the earlier example.

## Rejections

See coverage.tsv for each TF and original run logs in run/. Of the 17
failures, two (ESR1 and POU2F1) had empty RCSB search responses; 15 had
candidate entities but none accepted. Six of the failed TFs had tied
chain/window assignments among rejected candidates (CREB1, FOXA1, HNF1A,
MEF2A, SMAD3, TFAP2A). Three encountered DNA shorter than the PFM (CTCF,
EGR1, HSF1). Four encountered nonverified human gene candidates (GATA3,
NFKB1, SOX4, TBX21; multiple candidates). These categories
overlap. Other failures include non-complementary or bent duplexes, weak
matches and no contacting motif hit. Empty searches are not proof of no
structures: gene synonyms and missing annotations may prevent retrieval.
Three candidates per motif is a deliberate pilot cap, not exhaustive.
The panel spans diverse DNA-binding families and is not a random sample.

## Next steps before scaling

1. Enumerate the physically distinct contacting protein chains and motif
   orientations when tied instead of rejecting every homodimer. Use a
   per-mode identifier and report symmetry/ambiguity; do not pick an
   arbitrary chain. Avoid treating symmetry-equivalent copies as
   independent evidence.
2. For DNA shorter than the PFM, develop explicitly scored partial alignments
   with minimum informative coverage and calibrated background control;
   extrapolate from the first motif coordinate using B-DNA, not from the
   first observed paired base. Keep unobserved contact cells ND.
3. Improve exact human identity resolution using reviewed UniProt IDs,
   PDB reference accessions and aliases; do not silently substitute
   orthologs. Rank candidates by informative motif match and structure
   quality; calibrate scores and retain alternative binding modes.
4. Check source database revisions, missing study PMIDs, backbone groove
   assignment and DNAproDB contact geometry before release.

The runner and 20-TF panel were written by ChatGPT under Jussi Taipale's
scientific direction. Python 3.12, NumPy 2.3.5, Biopython 1.89. Three
candidates, min score 0 bits, six workers, 150 seconds/job.
