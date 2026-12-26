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

2026-12-25 (branch `main` README cross-reference & branch `pfmc2-steric-envelope`):
- "can you give me list of relevant branches to send via slack? just short list with one sentence descriptors. Should we cross ref from tfin3d, and add to that design the features that characterise steric hindrance from self-abstracting-network approach"
- "can you suggest updates to tfin3d, including main readme"
- "OK, please do this"
- "should we extend the pfmc2 to dinucleotides? I am thinking simple model that just models adjacent dinucleotides if they are clearly poorly described by the mononucleotide model? I made .adms before, but all columns may not be needed. so .afmc2?"
- "sorry .admc2"
- "I think we can use the full .adm frame, but with noise filter. if the differences are not significant, maybe just calculate the dinuc freqs from the monos? or what do you think? I want to avoid overfitting"
- "1"
- "OK, can we make a helper that uses motifscan to learn PWMs from HT-SELEX reads, and adds the structural data from existing c2 models, or rederives from Rohs database / PDB / Alphafold 3. Can you find few HT-SELEX read examples from ENA and try?"
- "can you add small helpers to convert admc2 to .pfm and .adm?"
- "can you add relevant references and links to other repos to the repo?"
- "what about probound? is that relevant, can we use aspects of that design?"
- "OK, carefully cite probound, look into which aspects we could adopt from that to improve current model. Test before incorporating, consider also execution speed, as our autoseed pipeline has always focused on lightning-fast output"
- "OK, go on. But carefully cite Probound, I believe it is principled work"

2026-12-26 (branch `pfmc2-steric-envelope`, canonical SELEX motif guard from ADASTRA VEP audit):
- "are we improving the variant effect predictions?"
- "do both please"
- "OK, can we do more? or should we consolidate what is achieved"
- "OK, do B then A, and then lets fix the GPU issue"
