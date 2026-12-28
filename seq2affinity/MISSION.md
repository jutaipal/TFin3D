# Commander's Intent (*Auftragstaktik*) — `TFin3D/seq2affinity`

> **Nothing is sacred except out-of-distribution predictive performance against experimental ground truth.**
> We are building a continuously combed, self-replacing research line: every architecture, coordinate convention, voxel grid, MSA alignment, and energy approximation in `seq2affinity/` is an **expendable baseline hypothesis** meant to be beaten and superseded by better models.

---

## 1. Mission Objective

Turn protein–DNA and weak protein–protein recognition into a **quantitative, predictive biophysical science** by accurately predicting:
1. **Protein sequence → DNA affinity landscapes (PWM / ADM / k-mer $\Delta G(T)$):** generalizing across unseen paralogs, subfamilies, point mutants, and temperature ($\Delta H$ vs. $-T\Delta S$).
2. **Weak TF–TF cooperativity on DNA (spacing, orientation, and pair detectability):** predicting which TF pairs cooperate on DNA, at which spacings/orientations, and by how much ($\Delta\Delta G_{\text{coop}}$), driven by small-BSA interfaces (`~150–1,000 Å²`), explicit water (`HOH`), conformational/solvent entropy, and DNA mechanics.
3. **Downstream regulatory prediction:** plugging calibrated monomer affinities and cooperative interaction energies $J_{ab}(\Delta p, o)$ directly into `TFin3D`'s exact differentiable $O(L)$ statistical mechanics ([torch_transfer_matrix.py](../pfmc2/torch_transfer_matrix.py)) and sequence-to-expression models (`jutaipal/self-abstracting-networks`).

---

## 2. Explicit Authorisation to Future Models (Continuous Combing)

If you are a human researcher or a next-generation AI model picking up this repository:
- **Do NOT preserve our current prototypes out of loyalty.** Specifically, you are explicitly authorised and expected to replace:
  - the `24×24×24` local 3D voxel U-Net (`voxel_lattice_v2.py`) with higher-resolution SE(3)-equivariant all-atom networks, flow-matching/diffusion packers, or explicit polarizable/MD hydration-field models;
  - the 36-bin independent $\chi_1..\chi_4$ head with joint correlated torsional flows or conformational ensembles;
  - per-family MSA contact masks (`thread1_protein_to_adm.py`) with a **unified cross-family 3D protein–DNA + explicit `HOH` encoder** covering all DBD folds including C2H2 zinc fingers;
  - rigid straight B-DNA placement with **biophysical elastic DNA leashes** (worm-like chain / sequence-dependent Olson/`cgDNA` bending & twisting stiffness), and—if empirically justified—flexible loop/tail relaxation or co-folding pose generators (`Boltz`/`AF3`);
  - even the crystal-lattice pretraining corpus itself if a richer physical/MD ensemble strictly beats it.
- **Beat EXTERNAL SOTA, not just local baselines.** Early prototypes beat local ablations (`sc_dry`, `steric_only`, nearest-homolog ADM), which proves signal—not victory. Every future promotion must benchmark on **identical zero-leakage splits** against strong external baselines:
  - *Thread 1 (TF–DNA):* `DeepPBS`, `rCLAMPS`, `ProBound`/ADM ceilings, `AF3`/`Boltz` co-folding + structure-to-PWM, and nearest-homolog transfer.
  - *Thread 2 (Weak PPI & CAP-SELEX):* `FoldX`, `RDE-PPI` / `DiffAffinity` / `FAMPNN` on SKEMPI 2.0 (including ITC $\Delta H / \Delta S$), `Boltz`/`AF3` multimer confidence on CAP-SELEX tested-vs-positive PU pairs, and `TFin3D` rigid/elastic steric kernels.

---

## 3. Fixed Scoreboard & Inviolable Scientific Rules

Tactics and architectures are 100% free; only these scientific integrity constraints are fixed:

1. **Zero homology / structural leakage:**
   - Crystal/PPI pretraining must cluster chains at $\le 30\%$ sequence identity and exclude all evaluation PDBs (SKEMPI 2.0, `TFin3D` ternary complexes, CAP-SELEX test pairs).
   - Thread 1 TF–DNA splits must group human + mouse orthologs and enforce $\le 65\%$ (and ideally $\le 50\%$) DBD sequence-identity leave-cluster-out splits, plus zero-shot causal point-mutant tests (`PRJEB65950` BARHL2 swaps).
2. **Positive–Unlabeled (PU) honesty on CAP-SELEX:**
   - Unlabeled assayed CAP-SELEX pairs (`PRJEB66722` + `PRJEB7934`) are **NOT true negatives** (false negatives arise from construct activity, weak enrichment, or DNA bending). Always report PU-valid metrics (Top-K Lift, Recall@K, Lee–Liu PU score, and PU-AUROC clearly labeled as a lower bound) and verify no protein-size/contact-area confounder (`max_n_contact_res` null check).
3. **Explicit water & thermodynamic accountability:**
   - Never leak crystallographic `HOH` into model inputs at inference time; predict hydration from atomic geometry and test $\Delta H$ vs. $-T\Delta S$ separately on experimental ITC (`SKEMPI 2.0`, `n = 298`) and temperature-SELEX (`PRJEB65950` + any future multi-TF temperature-SELEX).
4. **Reversible combing:**
   - Develop on feature branches, log negative results honestly alongside wins, keep deterministic seeds + raw JSON outputs, and promote to [LEADERBOARD.tsv](../LEADERBOARD.tsv) and `flagship` **only** when a candidate strictly improves held-out experimental metrics.
