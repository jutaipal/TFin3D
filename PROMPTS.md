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

---

# Verbatim User Prompts — Cross-Repo Review & AGENTS.md Pioneering Rollout (2026-12-27)

- **Date:** 2026-12-27 (UTC)
- **Conversation ID:** `96a99aa0-9a77-45d3-ad00-629f31b50c30`
- **Model:** Gemini (High reasoning)
- **Associated commits:**
  - `jutaipal/self-abstracting-networks`: `main@d7cfb27`, `flagship@b5c2abe`, `review@57500b4`, `formal-fog-theory@3084718`, `feature-injection-neural-pilot@597fa3e`, `pilot/approx-multilayer-scaffold-combing@4b67dfb`, `pwm500-v2-feedback-results@308edd1`, `vep-footprint-baselines@f0577e4`, `vep-3d-steric-clutter@64447bf`, `wormhole-flow-wave-pilot@fbbb238`
  - `jutaipal/TFin3D`: `main@008cac4`, `flagship@7be6a6b`, `admc3-fiberseq@beafa6c`, `pfmc2-steric-envelope@952bc4e`, `pfmc2-footprint@859ccb1`
  - `jutaipal/reasoning_helper`: `main@02f6bc8`, `review@1195785`, `research/feature-injection-overhead@2c52b39`, `research/power-levers@9bb335e`
  - `jutaipal/composable-science`: `recovered-backup@b5f396e`
  - `jutaipal/solving-biology`: `main@68b10c9`, `review@8ede189`

## Verbatim prompts

1. `2026-12-27T10:04:25Z`
> can you critically review the self-abstracting-networks repo to see if we have made meaningful progress over known prior work, and list the 3 biggest practical and theoretical advances in order of importance, if you find any worth mentioning. Think also if combining some approaches tried has potential. Also 2-3 bullet points there, keep the text short, so bullet points with 2-3 sentences. what and why, if you know or have intuition about why. but success beats explanation

2. `2026-12-27T10:09:09Z`
> OK, first review my chats and see if something important is not yet committed

3. `2026-12-27T10:13:22Z`
> can you list anything important that is not committed yet?

4. `2026-12-27T10:19:49Z`
> can you review the other repos also that are referenced in my chats, to see if something is misplaced, or is a bigger advance either theoretically or practically

5. `2026-12-27T10:24:24Z`
> OK, do all of the repos and branches respect the auftraugstaktik approach, being ready to be improved on all branches by a more powerful model when it comes available? for progress, this is possibly the most important thing.

6. `2026-12-27T10:26:34Z`
> should we add the instruction to pioneer and enable new models to push through in the agents.md? what would be best text?

7. `2026-12-27T10:28:08Z`
> prioritise comms to future that is not visible currently?

8. `2026-12-27T10:29:30Z`
> OK, but retain anything that is valuable beyond the addition. if you find something, we should revise one more round

9. `2026-12-27T10:32:12Z`
> OK, add this across the board

### Follow-up prompts (capability-wall surrender & clues rollout)

- **Associated commits:**
  - `jutaipal/self-abstracting-networks`: `main@f9d0460`, `flagship@dc418f6`, `review@e13e85d`, `formal-fog-theory@a51cb9e`, `feature-injection-neural-pilot@5c0a5cf`, `pilot/approx-multilayer-scaffold-combing@d49f5bb`, `pwm500-v2-feedback-results@315e09c`, `vep-footprint-baselines@f55eef5`, `vep-3d-steric-clutter@c04cd45`, `wormhole-flow-wave-pilot@e59fc7b`
  - `jutaipal/TFin3D`: `main@3303234`, `flagship@dff11f9`, `admc3-fiberseq@23de26e`, `pfmc2-steric-envelope@547e8f0`, `pfmc2-footprint@ab3641f`
  - `jutaipal/reasoning_helper`: `main@097c49a`, `review@0d2e260`, `research/feature-injection-overhead@71ecbf7`, `research/power-levers@0a8b6ea`
  - `jutaipal/composable-science`: `recovered-backup@351ca70`
  - `jutaipal/solving-biology`: `main@a03c17b`, `review@f40c6b4`

10. `2026-12-27T11:23:36Z`
> should we somehow also add that the programs should use the repos to indicate where they failed or gave up because the solution was too hard? leaving clues where the solution may lay to stronger models

11. `2026-12-27T11:26:26Z`
> OK add that throughout

### Follow-up prompt (Astra suggestion: smallest discriminating experiment)

- **Associated commits:**
  - `jutaipal/self-abstracting-networks`: `main@68d032d`, `flagship@e472424`, `review@b7d6493`, `formal-fog-theory@e488df2`, `feature-injection-neural-pilot@614ca31`, `pilot/approx-multilayer-scaffold-combing@81beb00`, `pwm500-v2-feedback-results@0f19965`, `vep-footprint-baselines@9621337`, `vep-3d-steric-clutter@2fb561c`, `wormhole-flow-wave-pilot@b1cc3f3`
  - `jutaipal/TFin3D`: `main@332bc6d`, `flagship@92df30d`, `admc3-fiberseq@1085033`, `pfmc2-steric-envelope@c295bad`, `pfmc2-footprint@051f718`
  - `jutaipal/reasoning_helper`: `main@fe1a749`, `review@7b665a4`, `research/feature-injection-overhead@ec483bb`, `research/power-levers@ca19929`
  - `jutaipal/composable-science`: `recovered-backup@0a9f069`
  - `jutaipal/solving-biology`: `main@e188805`, `review@95c0960`

12. `2026-12-27T11:40:26Z`
> OK, Astra suggests to add
> The capability-wall instruction is worth keeping. It prevents future models from inheriting a predecessor’s limitations as scientific conclusions. I would additionally request the smallest discriminating experiment that could reopen each abandoned path.
