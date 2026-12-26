# Research Agent Guidelines (*Auftragstaktik*)

Read [MISSION.md](MISSION.md) and [LEADERBOARD.tsv](LEADERBOARD.tsv) before making changes.

## Mission command

- **Nothing is sacred except predictive performance.** Current formats (`PFMC2`, `ADMC2`, cylindrical COM, rigid steric envelopes) are replaceable baseline hypotheses. Replace any of them if a different representation wins on held-out ternary PDB clash/co-binding, CAP-SELEX/HT-SELEX spacing/affinity, and downstream VEP/expression in [`jutaipal/self-abstracting-networks`](https://github.com/jutaipal/self-abstracting-networks).
- Follow the experimental-science and reasoning standards in [`jutaipal/reasoning_helper`](https://github.com/jutaipal/reasoning_helper) (especially `AGENTS.md`, `FAILURE_MODES.md`, and `THEORY_OF_EXPERIMENTAL_SCIENCE.md`).

## Scientific scope and integrity

- All sequence and structural analyses are strictly for understanding existing biological data and testing computational methods, not for designing, generating, or engineering organisms or proteins.
- Enforce homology-clean splits, shuffled-PFM / null controls, and exact coordinate comparability across structures.
- Conduct new research on separate branches, leaving `main` unchanged unless explicitly authorised.
- Preserve reproducibility and provenance: commit code, parameters, seeds, raw numerical results, negative results, and verbatim user prompts (see [PROMPTS.md](PROMPTS.md)).
