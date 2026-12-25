# `TFin3D` Research Roadmap & Hard Mathematical Bottlenecks (2026-12-25)

## Authorship, Model Signature, and Provenance

| Field | Value |
|---|---|
| Date | `2026-12-25` (`22:31 UTC`) |
| Assistant | Antigravity |
| Model variant | Not reported to agent runtime *(not reconstructed)* |
| Reasoning level | Not reported to agent runtime *(not reconstructed)* |
| Research branch | `roadmap` (branched from `main` at `4553998894ab2703cde7e347510e95e48711f6f6`) |
| Companion roadmap | [`jutaipal/self-abstracting-networks@roadmap`](https://github.com/jutaipal/self-abstracting-networks/blob/roadmap/docs/research/FUTURE_DIRECTIONS_20261225.md) (`6b0ddf2618e0a169a487d63446005bc62babb161`) |
| Branches inspected | `main`, `pfmc2-dnaprodb`, `pfmc2-homology-transfer`, `pfmc2-steric-envelope`, `pfmc2-boltzmann-pytorch`, `pfmc2-nucleosome-3d`, `pfmc2-footprint`, `admc3-fiberseq` (`8ad93f0`) |

> **Epistemic note:** Demonstrated results below are taken directly from inspected repository artifacts on the named branches. All roadmap items, flagship consolidation plans, and mathematical escalations are proposals / hypotheses, not established results.

---

## 1. Current State Diagnosis

### Demonstrated strengths in `TFin3D`
- **Real-data biophysical validation (`admc3-fiberseq`):** On 800 held-out 500-bp GM12878 `chr20` Fiber-seq windows, every physical layer produces a statistically significant gain in base-pair `m6A` Pearson `r` (reaching `0.6125`):
  - `+ 1D two-zone nucleosome`: `+0.00277` (`SE = 0.00038`, `z = +7.25`)
  - `+ 3D 1KX5 C=10 crystal nucleosome`: `+0.00355` (`SE = 0.00087`, `z = +4.09`)
  - `+ 5-base DNA (mC/GomC)` and exact-RC-equivariant 16-dinucleotide `.admc3` scanning.
- **Zero-shot unseen-pair generalization (`pfmc2-footprint`):** Supplying real `.pfmc2` v0.3 3D footprints in a differentiable Boltzmann layer yields `Unseen R² = 0.809` (frozen) and `0.745` (prior-anchored) vs `0.347` for an unconstrained PWM-CNN at `N = 200` training sequences.
- **Clean structural atlas & denoised formats (`pfmc2-homology-transfer`, `pfmc2-steric-envelope`):** 159 clean calibrated motifs / 121 unique human TFs (`54.2%` of non-C2H2 human TFs), pure-NumPy 3D steric kernel validated on ternary PDBs, and denoised `.admc2` / `.admc3` dinucleotide models with `.pfm`/`.adm` interoperability.

### Core gaps & bottlenecks
1. **Branch sprawl across 7 feature branches:** `pfmc2-steric-envelope`, `pfmc2-boltzmann-pytorch`, `pfmc2-nucleosome-3d`, `pfmc2-footprint`, and `admc3-fiberseq` each advance parts of the physics stack without a single consolidated `flagship` library branch for downstream consumers (`self-abstracting-networks`).
2. **Missing C2H2 zinc fingers (Tier 4):** 97 C2H2-ZF motifs are reserved for Tier-4 co-folding and absent from the current calibrated 121-TF atlas.
3. **Straight B-DNA axis assumption:** `dna_motif_vector.py` and the steric kernel assume a straight helical axis, which degrades accuracy for strongly DNA-bending TFs (SOX, TBP, HNF4A, nucleosome-edge pioneer factors).
4. **Approximate partition-function scaling:** Exact $2^K$ grand-canonical Boltzmann enumeration does not scale to dense genomic windows, while local mean-field approximations can bias cooperative vs. clash gradients.

---

## 2. Prioritized Future Directions (Proposals)

### Priority 1 — Consolidate `TFin3D` into a `flagship` biophysics branch
Create a single consolidated branch (e.g., `flagship` or `flagship-biophysics`) keeping `TFin3D`'s clean domain boundary (structural geometry, motif formats, pure-NumPy + differentiable PyTorch physics layers, and biophysical validation; no generic self-abstraction or architecture-search code):
- Unified `.pfmc2` / `.admc2` / `.admc3` schema and tiered atlas (`121` TFs → expanding with Tier 4).
- Differentiable PyTorch `C=10` 3D steric + two-zone `1KX5` nucleosome + search-floor / finite-reservoir occupancy layer.
- Pinned by commit SHA from `self-abstracting-networks@flagship`, eliminating cross-repo code duplication.

### Priority 2 — Expand atlas coverage to Tier-4 C2H2 zinc fingers and DNA bending
- Ingest local AlphaFold 3 `.cif` complexes (`evidence_flag = 4` via `selex_to_admc2.py`) for the 97 reserved C2H2-ZF motifs with explicit geometry-confidence / pLDDT-interface gating.
- Add local helical-axis curvature / bending parameters to the cylindrical frame and steric kernel, validated against bent-DNA crystal complexes (SOX, TBP, nucleosome-bound pioneer TFs).

### Priority 3 — Exact $O(L)$ 1D transfer-matrix statistical mechanics for 3D steric + nucleosome + finite reservoir
Replace local mean-field approximations with an exact polynomial-time 1D transfer-matrix / dynamic-programming partition function (exploiting the finite axial range $R$ of 3D steric clashes on B-DNA), with differentiable log-sum-exp forward–backward messages and a saddle-point / Lagrange-multiplier solver for finite TF copy-number reservoirs $N_k$. Verify numerically against exact $2^K$ enumeration for small $K$.

### Priority 4 — Real-data validation on Fiber-seq + CAP-SELEX + Track 2 CNN inversion
- Scale the `admc3-fiberseq` 121-TF benchmark across additional chromosomes, cell types, and allelic VEP controls, and resolve the multi-task `5mC` vs `m6A` trade-off seen in the 4-base `.admc3` arm.
- Supply Tier-1/2 `TFin3D` crystal beacons and CAP-SELEX dimer ground truth to `self-abstracting-networks`'s `genint-PFMC2` inverter to test out-of-sample 3D pose recovery from real biological CNNs (BPNet / ChromBPNet / ProCapNet / Malinois / Fiber-seq CNNs).

---

## 3. Hard Mathematical Problems & Recommended Stronger Models / Tools

| # | Hard Mathematical Problem | Why It Is Hard | Recommended Model & Formal/Symbolic Tool Stack |
|---|---|---|---|
| **1** | **Exact polynomial-time 1D statistical mechanics for 3D steric + nucleosome + finite-reservoir Boltzmann occupancy** | Exact $2^K$ partition functions explode; local mean-field approximations distort cooperative vs. clash gradients. Exploiting bounded axial interaction range $R$ via a differentiable 1D transfer matrix + finite-reservoir Lagrange multiplier requires exact forward–backward free-energy derivatives and numerical stability. | **Claude Opus 4.6/5 (extended thinking)** or **OpenAI GPT-5.4 Pro / o3-pro** to derive exact transfer-matrix & saddle-point reservoir gradients; verify symbolically in **SymPy** and numerically against exact $2^K$ brute-force enumeration at small $K$. |
| **2** | **Identifiability & gauge-symmetry breaking of de novo 3D poses from scalar activity / epistasis** | Recovering `(z, φ, r)` + steric envelope from pairwise spacing–orientation epistasis is a helical phase-retrieval / distance-geometry problem with global gauge symmetries (chirality flip, azimuthal rotation, axial shift) and non-convex local minima. | **Gemini 3.1 Pro Deep Think** or **OpenAI GPT-5.4 Pro / o3-pro** for the minimal-anchor identifiability theorem; **Macaulay2 / SymPy** for symbolic Jacobian rank of pairwise clash distances; **spectral / SDP relaxation** over $SO(2) \times \mathbb{R}$ for initialization. |
| **3** | **Curved-axis / bent-DNA differential geometry for 3D steric occupancy** | Generalizing straight-axis cylindrical coordinates `(z, φ, r)` to curved DNA (SOX, TBP, nucleosome superhelix) requires a consistent Bishop / parallel-transport frame along the DNA centerline so steric distances remain coordinate-invariant without twist-frame discontinuities. | **GPT-5.4 Pro / o3-pro** or **Gemini 3.1 Pro Deep Think** for Bishop-frame / Frenet-free helical coordinate derivation; verify rigid-body and reparameterization invariance numerically against PDB nucleosome (`1KX5`) and bent-DNA complexes. |
| **4** | **Denoised `.admc2` / `.admc3` dinucleotide shrinkage & valid post-selection inference** | Separating genuine adjacent-dinucleotide couplings from finite-sample HT-SELEX/CNN-attribution noise without over-shrinking rare couplings or inflating false positives across hundreds of TF positions. | **GPT-5.4 Pro / o3-pro** or **Gemini 3.1 Pro Deep Think** for empirical-Bayes / e-value shrinkage thresholds; cross-check across two model families and validate against shuffled/synthetic ground-truth panels. |

### Operational guideline for model escalation
- **Code, data pipelines, PyTorch layers, and benchmark audits:** standard coding agents (Claude Sonnet/Opus, Gemini Pro, GPT-5.x).
- **New derivations (transfer-matrix statistical mechanics, curved-DNA frames, identifiability theorems, shrinkage bounds):** escalate to **max-reasoning / Deep Think / Pro-tier** models, cross-verify with a **second independent model family**, and validate with **SymPy + exact small-$K$ brute-force tests** or **Lean 4** (for formal proofs).

---

## 4. Role of `TFin3D` in the Broader Self-Abstraction & Search Problem

As detailed in [`self-abstracting-networks@roadmap`](https://github.com/jutaipal/self-abstracting-networks/blob/roadmap/docs/research/FUTURE_DIRECTIONS_20261225.md) (Sections 4–5):
- **Information-theoretic limits cannot be breached**, but **compiled physical priors** (`TFin3D` 3D geometry, steric envelopes, nucleosome occlusion, `.admc3` dinucleotides) legitimately tighten the hypothesis class and shrink the search space — mirroring how human cognition starts from a compiled library of physical primitives before abstracting aggressively and falsifying hypotheses quickly.
- **`TFin3D`'s specific role across Stages A–D:**
  - **Stage A (real-data hybrid win):** Supply the leashed biophysical core (`.admc3` + `C=10` 3D steric + `1KX5` nucleosome + search-floor reservoir) that sits alongside `self-abstracting-networks`'s tangent-orthogonal free block (`span([1, Φ, ∂Φ/∂θ])`).
  - **Stage B–C (fast falsification & library learning):** Provide exact ground-truth 3D crystal anchors (`Tier 1/2`) and physical clash/cooperativity constraints so de novo CNN inversions (`genint-PFMC2`), **exhaustive small-algorithm / abstraction enumeration**, and library-learning proposals can be rapidly falsified or confirmed against real structural biology and scored on the **$\text{IC}_{50}$ ($M_{50}$ / $N_{50}$) Algorithm Evaluator** (`self-abstracting-networks@algo-eval-ic50`).

---

## Verbatim Prompts (2026-12-25)

1. `2026-12-25T14:24:44-08:00`:
   > can you review the repo and suggest most productive future directions? if you think some math is too hard, also suggest stronger model to solve
2. `2026-12-25T14:28:44-08:00`:
   > can you commit a list of suggestions, sign it with model and level. make new branch for these. Should we do flagship branch for both?
3. `2026-12-25T14:29:28-08:00`:
   > should we call the branches roadmap?
4. `2026-12-25T14:31:03-08:00`:
   > OK good to list problems and suggested tools to solve! roadmap to both please
5. `2026-12-25T14:36:11-08:00`:
   > OK, but before doing more work, can you comment on whether we have made any headway on the more abstract issue, the self-abstracting networks themselves (combining features first with end to end, injecting features to fully differentiable models etc). Basically what I mean is the search problem. I do not believe that the information theoretical limit can be breached? am I wrong on that also? lets discuss first
6. `2026-12-25T14:39:31-08:00`:
   > can you add these to the roadmap also, as progress and challenges type thing, suggest models. Do we need more intelligence than the frontier models have, or is there no solution? I suspect there is better solutions than currently used, as human thought seems to be able to abstract aggressively and learn from few examples, and reject abstractions fast. Suggest a roadmap
7. `2026-12-25T14:41:40-08:00`:
   > also, is the problem correctly framed? or is the framing itself the problem? review reasoning helper repo if that is helpful. we may not arrive at a solution because of flaws in reasoning itself. even then, brute force should find a way
8. `2026-12-25T14:45:17-08:00`:
   > Not sure,  for me this is just intuitive, and I am investigating why we cannot solve something that seems close but far at the same time. I like your algo evaluator. but can we have empirical test with reasonable compute that does not fail because of false negatives. to progress, we need reliable signal
9. `2026-12-25T14:46:41-08:00`:
   > yes, respect information theory, make eval with 50%. add to roadmap exhaustive enumeration of algorithms thing you mentioned. We are dangerously close to new kind of science...
