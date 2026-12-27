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

2026-12-25 (branch `pfmc2-nucleosome-3d`):
- "can we add a nucleosome model to TFin3D?"
- "yes please"

2026-12-25 (branch `admc3-fiberseq`):
- "OK, can we also modify it so it can learn from fiberseq? so add 4 rows, mA, TomA (T opposite to mA), mC and GomC. explain first. Fiberseq would be good for nucleosome modelling."
- "I want both, learning from fiber-seq, and then predicting based on 4 base or 5 base DNA (with mC). Try to construct first plan, load fiberseq from ENA or GEO etc."
- "for the c2, still no text on the motifs, spec spearately. use admc2"
- "OK, please go on. the order of rows: ACGT mA, TomA, mC, GomC. Do both .pfmc3 and admc3"
- "OK, are we making progress? what to do next?"
- "please do all of these, starting with your indicated order"
- "OK, lets train on allelic contrasts. but we have 1000X genome fiber-seq, so focus on speed of execution and parallelisation from the outset. I do not want slow code"
- "are we making progess?"
- "do both. do we have producer consumer infra already set up, the speed is mainly limited by file loading if we do the C right, if not, CUDA or assembly. but for strings, CUDA is no good I think. correct me if I am wrong"
- "does the code now run fast? 2-3 sentences max"
- "OK, can we optimise still, I mean I have 1000X genomes, they load slowly if not massively parallel"
- "OK, are we making progress? what next? 3-5 sentences"
- "What to do next?"
- "do 2, and 3 then. I need to go to sleep, so run longer please, predict the branches if needed, I will comment tomorrow"
- "focus on the core loops etc first, so 2 first, 3 then (we can adapt to our farm once we get the specs, I do not have them now)"

2026-12-26 (branch `admc3-fiberseq`, RTX 3060 GPU continuation):
- "did we finish the work on the 8 row admc3 or is that still ongoing in some thread? can you see all my conversations?"
- "OK, lets go on. do we need GPU?"
- "I think we should have GPU, but please go on"
- "OK did we make progress, summarise in 2-3 sentences, then push."
- "do you think more training data would help, or the recent masked diffusion and diffusion models, can we learn something from their approaches"
- "OK, but I need to get back to work and get our full dataset & farm for this. lets do prototyping for now"
- "but using the end to end diffusion and our quasi-features first is exactly on the path of the research program"
- "OK first read on evoflow, is that something we should consider for fiberseq"
- "what I want is an edit graph between the single fiber states, and then flow on that, does that make sense?"
- "OK, please go on"
- "OK go on, and can you figure out the edits and their weights also, present as image. is it feasible to derive edit graph with probabilities for individual loci with 1000 fibers?"
- "can you show the graph as fibers edited to other fibers also?"
- "can you commit"
- "but can you find barrier features? So explanatory variables for the barrier positions across the data?"
