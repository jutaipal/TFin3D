# Development prompts — DNA motif vector

- Date: 2026-12-21
- Human requester: Jussi Taipale
- Coding assistant: ChatGPT (OpenAI, GPT-6.2 family); exact per-turn model variant and reasoning setting not verified.
- Source motifscan commit: `8e41cce9980f9cc1c60eb564cc7dce3a64c8b103`.
- Implementation commit SHA: pending (fill in after committing the code).

The following task-specific user prompts are preserved verbatim and in
chronological order, including the corrections that determined the final
coordinate convention. General account-wide instructions and assistant
responses are not reproduced. This file can also be copied to a separate
`prompts` branch.

## 1. Initial request

> can you write script that finds vector from DNA to center of mass of DNA bound protein? I want distance from end of DNA (first base pair), and angle relative to the center base pair.

## 2. First angular clarification

> no, I want distance from end of DNA, and angle relative to the DNA long axis

## 3. Azimuth clarification

> no, sorry, I want angle in the same dimension the helix twists

## 4. Coordinate convention

> yes, cylindrical coordinates

## 5. Motif-relative coordinates

> OK, can you make it so that if I have a TF motif, it would find the motif from the pdb sequence, and give me the angles relative to the first bp of the motif

## 6. Experimental demonstration

> can you try, and show me the structure and the vector

## 7. Axial distance and performance

> I want also distance along DNA from the first base. Is the .py fast enough also

## 8. PFM input and GitHub deliverable

> OK, can you alter it so that it takes .pfm file, and reports the coordinates relative to the motif match? take the .pfm for the example from
> [https://github.com/jutaipal/motifscan](https://github.com/jutaipal/motifscan)
> test amd give me the python code and example to make new commit to github.

## 9. Required reference convention

> no, always use relative to first base, if that does not pair, assume B-DNA and correct angles. just report that. Otherwise we get results that are not comparable

## 10. Commit and provenance

> OK give commit message, should we also commit the prompts?

## 11. Authorship disclosure

> OK, add them to the zip. mention clearly that in the readme that you wrote the code

## 12. Example SVG

> should we commit the .svg also?

## 13. Inspect output

> OK, show me the output first

## 14. Continuous PFM position

> OK, but I want position on the .pfm as one vector, so base 3.2 or the like, and then the angle. Fix this if needed, and prepare new commit with .svg and example, and commit message

## Suggested implementation commit message

```
Add PFM-relative protein COM cylindrical coordinates with B-DNA extrapolation

- Identify the best PFM match on either DNA strand.
- Report axial distance, azimuth and radial distance.
- Preserve the first motif nucleotide as the invariant reference.
- Extrapolate unpaired reference positions using ideal B-DNA geometry.
- Validate against both PU.1–DNA complexes in PDB 1PUE.
- Add regression tests, example PFM and reproducible documentation.
- Record original development prompts and AI code authorship.
```

2026-12-31 (branch `fix/sign-constrained-thermo-prior`, branched from `seq2affinity-thermo-3d` `616f4e3`):
- "should we do more MD to make the models better, or will it be diminshing returns?"
- "can you check all the per|mut stuff and others, from tfin3d and self-abstracting-networks"
- "OK go forward"
