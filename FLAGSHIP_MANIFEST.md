# Flagship Trunk Manifest (`TFin3D@flagship`)

## Reversible Promotion & Retraction Policy (*Auftragstaktik*)

- **`flagship` holds ONLY the current best verified biophysical representations and layers** on [LEADERBOARD.tsv](LEADERBOARD.tsv).
- **Promotion rule:** A candidate developed on a feature/pilot branch is promoted to `flagship` (via an atomic, revertible commit) **only when it strictly beats the current `flagship` champion** on held-out ternary PDB clashes, CAP-SELEX/HT-SELEX spacing/affinity, exact statistical mechanics, or downstream VEP/expression in [`jutaipal/self-abstracting-networks`](https://github.com/jutaipal/self-abstracting-networks).
- **Retraction rule:** Any candidate that does not strictly beat the current champion **retracts to its own branch to gather strength** rather than staying on `flagship`. Every promotion must remain cleanly reversible (`git revert`).

## Current Flagship Champions
- **Commander's Intent & Scoreboard:** [MISSION.md](MISSION.md), [LEADERBOARD.tsv](LEADERBOARD.tsv), [AGENTS.md](AGENTS.md).
- **3D Atlas & Steric Kernels:** Consolidated `PFMC2`/`ADMC2`/`ADMC3` 121-TF atlas, 3D steric envelope kernel (`pfmc2/steric_kernel.py`), and `1KX5` nucleosome two-zone model (`pfmc2/nucleosome_footprint.py`).
- **Exact Differentiable $O(L)$ Statistical Mechanics:** `pfmc2/transfer_matrix_statmech.py` + `pfmc2/torch_transfer_matrix.py` (`TransferMatrixOccupancyLayer`) — strictly beats local mean-field (`9.99e-16` vs. `0.3819` max occupancy bias at $K = 12$) and $2^K$ brute-force (`243 ms` at $K = 200$), with 5/5 tests and `float64` `torch.autograd.gradcheck` passing (including 1-step Implicit Function Theorem finite-reservoir differentiation).
