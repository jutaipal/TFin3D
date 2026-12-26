# Commander's Intent (*Auftragstaktik*)

> **Nothing is sacred except predictive performance.**
> Follow Helmuth von Moltke's principle of mission command (*Auftragstaktik*): this document specifies the **objective**, the **scoreboard**, and the **inviolable scientific constraints**. Every file format, coordinate convention, and steric approximation in this repository is expendable if a better representation wins on predictive performance.

---

## 1. Ultimate Objective

Turn biology into a **quantitative, predictive hard science**—one in which biological outcomes and regulatory states can be predicted accurately from sequence and 3D biophysical structure rather than described qualitatively in verbal concepts.

Within `TFin3D`, that mission reduces to a concrete structural-modelling target:
- Produce the **3D transcription-factor–DNA representation, steric/cooperativity kernel, and biophysical binding prior** that **maximises downstream predictive accuracy** on:
  1. **Experimental 3D ternary TF–TF–DNA structures:** accurately separating physically incompatible steric clashes from sterically compatible co-binding on held-out PDB complexes.
  2. **Experimental dimeric spacing, orientation, and affinity:** predicting cooperative/competitive binding patterns from HT-SELEX and CAP-SELEX measurements.
  3. **Downstream sequence-to-expression & 1-bp VEP:** improving 1-bp variant-effect calibration, reducing flank-clash clutter, and improving expression prediction when plugged into [`jutaipal/self-abstracting-networks`](https://github.com/jutaipal/self-abstracting-networks).

For the broader experimental-science rationale behind wide predictive modelling versus narrow concept extraction, see [`jutaipal/reasoning_helper/THEORY_OF_EXPERIMENTAL_SCIENCE.md`](https://github.com/jutaipal/reasoning_helper/blob/main/THEORY_OF_EXPERIMENTAL_SCIENCE.md).

### Theory and practice together
**Principled solutions push through the fog of war.** Pure biophysical theory without empirical testing drifts into rigid over-abstraction; pure empirical fitting without physical structure wastes samples and fails out-of-distribution. Combine 3D structural and thermodynamic principles with ruthless empirical testing on held-out complexes, SELEX, and downstream expression—keeping every principle that improves prediction and replacing any that does not.

---

## 2. Nothing Is Sacred (Explicit Authorisation to Future Models)

All current representations in this repository—including **cylindrical centre-of-mass coordinates, ideal B-DNA extrapolation, `PFMC2`/`ADMC2` row schemas (23/27/44 rows), and rigid steric envelopes**—are **replaceable baseline hypotheses**, not sacred deliverables.

If you are a human researcher or a next-generation AI model:
- You are **explicitly authorised—and expected—to supersede, simplify, or replace** `PFMC2`, cylindrical COM vectors, or the rigid steric kernel if another representation (for example: continuous 3D atomic/electronic density fields, DNA bending/shape deformations, learned differentiable steric potentials, or direct AlphaFold-3/biophysical free-energy fields) **strictly improves performance** on [LEADERBOARD.tsv](LEADERBOARD.tsv).
- Do not polish a format specification at the expense of predictive accuracy on experimental complexes and downstream sequence-to-expression models.

---

## 3. Victory Criteria (The Scoreboard)

A new representation or model advances the mission only when it improves on [LEADERBOARD.tsv](LEADERBOARD.tsv) under homology-clean evaluation:

1. **Ternary 3D clash vs. co-binding accuracy** on held-out experimental PDB protein–DNA complexes.
2. **Dimeric spacing/orientation and free-energy calibration** on experimental HT-SELEX / CAP-SELEX benchmarks (including shuffled-motif negative controls).
3. **Downstream VEP and expression gain** (clutter reduction, 1-bp SNV calibration, and held-out expression accuracy) when integrated into `self-abstracting-networks`.
4. **Runtime and modularity:** fast enough to be evaluated inside downstream sequence models without breaking reproducibility.

---

## 4. Inviolable Constraints (Rules of War, Not Tactics)

Everything about *how* you represent 3D TF–DNA geometry and energetics is free. Only these scientific integrity constraints are fixed:

1. **Comparable reference frame:** Coordinates or interaction energies must be directly comparable across distinct structures, motifs, and orientations (no silent coordinate drift).
2. **Zero structural/homology leakage:** Evaluate on held-out PDB complexes and TF families without training/tuning on test complexes; include shuffled-PFM and negative controls.
3. **Full reproducibility and provenance:** Commit code, seeds, raw outputs, negative results, and verbatim prompts per [AGENTS.md](AGENTS.md). Keep scientific scope strictly to computational modelling and understanding of existing biological data.
