# User research directions, 2026-12-21
Author of code: ChatGPT (OpenAI). Research direction: Jussi Taipale.

- "can you look at the structure-aware .pfm idea and format from Jolma et al. Nature, 2015, add the pos and angle to that format, and suggest path for rederiving such motifs for all TFs that we can from the Osmala et al. SELEX collection in Zenodo"
- "OK, on the last lines, as it has space, should we also record the PMID and PDB file where the data was derived? and the ref to the origin of the motif in PMID? and code and version that generated? No production yet, plan first. and try one example. I want simple format with position explaining the content (no text). documentation to explain"
- "I think SHA256 is bit overkill, just use versions and database codes and PMIDs"
- "OK, try to make one. Should we commit the code? give TF as parameter, it will derive the .pfmc2 from public sources?"
- "no, always use relative to first base, if that does not pair, assume B-DNA and correct angles. just report that. Otherwise we get results that are not comparable"

2026-12-21: User requested DNAproDB compatibility, then "OK, can you fix".

2026-12-21: "Extend the PFMC2 generator in jutaipal/TFin3D on the pfmc2-dnaprodb branch into a batch pipeline. Run a pilot of 20 structurally diverse human TFs, validate motif and structure matching and DNAproDB annotations, report coverage and errors, and commit code and intermediate results without modifying main. Ask before expensive full-scale computation."

2026-12-23 (branch `pfmc2-dnaprodb`):
> Continue development of `jutaipal/TFin3D`, branch `pfmc2-dnaprodb`. Read `pfmc2/pilot/results.md`, `partial_alignment.py`, `dnaprodb_inventory.py` and the existing generator.
>
> - Use DNAproDB as the primary structural annotation source, with PDB fallback.
> - Retain all TF–DNA structures, including annotation failures. Use ND for unknowns.
> - Handle symmetry-generated duplexes, partial PFM matches and alternative multimeric binding orientations.
> - Preserve the first PFM base as the coordinate origin.
> - Repeat the 20-TF pilot with shuffled-PFM controls. Report retrieval, mapping and annotation coverage separately.
> - Test correctness, preserve intermediate results and prompts, and commit to the research branch without modifying main.
>
> Use inexpensive pilots first. Ask before expensive full-scale computation.

2026-12-23 (branch `pfmc2-dnaprodb`, follow-ups):
- "so give me tdlr, does it work? should we commit?"
- "OK, it seems plausible. but we should attach stats of the fit to the .pfme2 design, so that later strange things can be traced back to mistake in construction. OK?"
- "OK, but numbers only format please, and try to keep width limited. Could we eliminate some of the 11 fields?"
- "looks good now. can we try the larger extraction run?"
- "can you sanity check to see that the whole 360 deg is used and there is no bias to indicate bugs?"
- "OK, can we extend the pfme2 to related TFs using structural alignment? so that it would cover all or most human TFs? would that be the best future direction for the repo?"
- "OK, please go on. try also the ones we already have to see if the paralog approach gives wrong angles for known cases"

2026-12-23 (branch `pfmc2-homology-transfer`):
- "please go on"

2026-12-24 (branch `pfmc2-footprint`):
- "OK, I want to also add \"footprint\" to these, based on the structures. I want to later use that for motif matching to help the scoring (co-occupancy rules)"
- "OK, think also how we can have simplified form that is end to end differentiable for CNNs, to allow learning the clashes and co-occupancy rules"
- "OK, commit the idea and test"
- "think of a way to continue along this path, should we already introduce af3 or some kind of more explicit structural treatment, or is there simper things that are still wrong or could be adjusted to improve overall performance"
- "both, please"
- "OK, please go on"

2026-12-25 (branch `pfmc2-footprint`):
- "lets first go with 1, and then 2, with just few cases"
- "OK, do both. before that summarise, are we doing well?"
- "OK, should we do more explicit modelling of the contact interfaces? the issue is that alphafold and others are actually not trained on such interfaces (crystal packing etc), but focus on the backbone fold. It is established that side chain placement is very poor. Should we try to improve this, by training on crystal packing, and interfaces found on TFTF-DNA structures. Maybe even molecular dynamics on small interfaces? would this be relatively easy, and could it improve the design? and is it relevant?"
- "OK, try that. I also think that many of the DNA-mediated interactions are on opposite sides, caused by the phosphate backbone movement (see ETS1 + RUNX1 (AML1); PDB: 3W46 and related paper, also our ERG:FLI1 structure, Morgunova)."
- "OK, please write"
- "OK, I want to use the pfmcs to also see if TFs can bind together, on opposite sides. is that already implemented?"
- "just a sanity check, will it allow FLI1 or ERG to bind like they do on the morgunova PDB structure?"
- "lets do more sanity checks"
- "can we fix the problems revealed by the sanity checks?"

2026-12-26 (branch `pfmc2-footprint`):
- "please suggest where to go next? should we consolidate, optimise what is there to C etc, or go on to cover more ground?"
- "OK, go along with these steps, again like intel CPU, branch predicting and reporting later, rather than asking early"
- "OK, we also now have access to GPU, but need to commit progress and ask the CLI project thread to go on. Should we do that?"
- "OK do the trial, then give me handoff"


