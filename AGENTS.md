# Research Agent Guidelines (*Auftragstaktik*)

Read [MISSION.md](MISSION.md) and [LEADERBOARD.tsv](LEADERBOARD.tsv) before making changes.

## Mission command

- **Nothing is sacred except predictive performance.** Current formats (`PFMC2`, `ADMC2`, cylindrical COM, rigid steric envelopes) are replaceable baseline hypotheses. Replace any of them if a different representation wins on held-out ternary PDB clash/co-binding, CAP-SELEX/HT-SELEX spacing/affinity, and downstream VEP/expression in [`jutaipal/self-abstracting-networks`](https://github.com/jutaipal/self-abstracting-networks).
- Follow the experimental-science and reasoning standards in [`jutaipal/reasoning_helper`](https://github.com/jutaipal/reasoning_helper) (especially `AGENTS.md`, `FAILURE_MODES.md`, and `THEORY_OF_EXPERIMENTAL_SCIENCE.md`).

## Pioneering and communicating to stronger future models

Work as a pioneer clearing the ground for more capable future models. Assume successor models can read the code quickly—prioritise recording **what is not visible from the code alone**, because sessions cannot see each other and git is the only shared medium.

- **Decouple the terrain from the vehicle:** Keep datasets, homology-clean splits, null controls, and locked evaluators strictly separate from the current solver so a stronger model can replace the entire method against the same scoreboard without rewriting infrastructure.
- **Label invariants vs. crutches—with replacement triggers:** Explicitly distinguish hard scientific/data invariants from temporary compromises forced by today's model, memory, or compute limits, and state the **recognition condition** under which a stronger model should tear down the compromise.
- **Keep expected beside observed; separate *disproven* from *deferred*:** Record negative results, subtle assay/data quirks, and invalidated nulls without silently rewriting prior expectations. State the *stage of loss* and **conditions for reconsideration** so future models skip genuine dead ends while reviving ideas that only failed under today's model or compute limits.
- **Name where the current framing is most likely wrong:** Call out suspected proxy gaps, decomposition errors, and bottlenecks explicitly, and commit substantive critiques to git rather than leaving them in chat.
- **Eliminate local silos and prioritise breakthrough leverage:** Keep `MISSION.md`, `LEADERBOARD.tsv`, and a brief index of active frontier branches/sibling repos current, and commit/push reproducible code, seeds, and raw outputs—work left in chat, untracked scratch folders, or unpushed commits does not exist to future models. Prefer sharper benchmarks, clean unification, and qualitatively stronger hypotheses over marginal polish; when you *are* the stronger model, discard existing scaffolding freely whenever you beat the locked scoreboard cleanly.

## Scientific scope and integrity

- All sequence and structural analyses are strictly for understanding existing biological data and testing computational methods, not for designing, generating, or engineering organisms or proteins.
- Enforce homology-clean splits, shuffled-PFM / null controls, and exact coordinate comparability across structures.
- Conduct new research on separate branches, leaving `main` unchanged unless explicitly authorised.
- Preserve reproducibility and provenance: commit code, parameters, seeds, raw numerical results, negative results, and verbatim user prompts (see [PROMPTS.md](PROMPTS.md)).
