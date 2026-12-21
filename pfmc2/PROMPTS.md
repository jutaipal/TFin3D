# User research directions, 2026-12-21
Author of code: ChatGPT (OpenAI). Research direction: Jussi Taipale.

- "can you look at the structure-aware .pfm idea and format from Jolma et al. Nature, 2015, add the pos and angle to that format, and suggest path for rederiving such motifs for all TFs that we can from the Osmala et al. SELEX collection in Zenodo"
- "OK, on the last lines, as it has space, should we also record the PMID and PDB file where the data was derived? and the ref to the origin of the motif in PMID? and code and version that generated? No production yet, plan first. and try one example. I want simple format with position explaining the content (no text). documentation to explain"
- "I think SHA256 is bit overkill, just use versions and database codes and PMIDs"
- "OK, try to make one. Should we commit the code? give TF as parameter, it will derive the .pfmc2 from public sources?"
- "no, always use relative to first base, if that does not pair, assume B-DNA and correct angles. just report that. Otherwise we get results that are not comparable"

2026-12-21: User requested DNAproDB compatibility, then "OK, can you fix".

2026-12-21: "Extend the PFMC2 generator in jutaipal/TFin3D on the pfmc2-dnaprodb branch into a batch pipeline. Run a pilot of 20 structurally diverse human TFs, validate motif and structure matching and DNAproDB annotations, report coverage and errors, and commit code and intermediate results without modifying main. Ask before expensive full-scale computation."
