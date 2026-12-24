# PyTorch C=10 Differentiable Footprint Layer & Boltzmann Partition Normalization

Extends `pfmc2-footprint` (`277b988`) on branch `pfmc2-boltzmann-pytorch`:

- **`pfmc2/torch_diff_footprint.py`**: PyTorch `nn.Module` (`DiffFootprintCooccupancyLayer`) using `F.conv1d` / `F.conv_transpose1d`:
  - `equilibrium="mean_field"`: exact port of `diff_footprint.py` (verified `< 1e-10` forward and `< 1e-9` backward in `float64` against NumPy).
  - `equilibrium="boltzmann"`: affinity-invariant Boltzmann steric partition normalization $p = w / (1 + w + \kappa\, c_{\text{net}})$ in the shared $C = 10$ DNA occupancy field with Cauchy-Schwarz normalized clash kernels, exact self-exclusion, exact RC equivariance, and optional Pass-2 cooperative modulation.
  - `prior_anchor_loss()`: prior-centered L2 regularization $\|\theta - \theta_{\text{PFMC2}}\|^2$ over structurally initialized TFs.
- **`pfmc2/export_atlas_footprints.py`** & **`pfmc2/atlas_v03/atlas_v03_compact.json`**: single-file export of all 159 covered human TF motifs (`66` Tier 1, `13` Tier 2, `80` Tier 3) with PFM counts and Row 24/25 footprints.
- **`pfmc2/test_torch_diff_footprint.py`**: unit tests verifying NumPy/PyTorch parity, RC equivariance, isolated Langmuir limit, affinity-invariant clash sum, asymmetric winner-take-all exclusion, and prior-anchor regularization (`10/10` tests passing across `test_footprint.py` + `test_torch_diff_footprint.py`).

## 8-TF Unseen-Pair Pilot (`pilot_boltzmann_vs_meanfield.py`, 3 seeds)

Exact same 8 TFs, 18 training pairs, 10 unseen pairs, and seeds as `pilot_diff_cooccupancy_cnn.py`:

| $N_{\text{train}}$ | Model | Seen $R^2$ | Unseen $R^2$ ($\pm$ sd) | Unseen Clash RMSE | Unseen Opp-Groove RMSE |
|---:|---|---:|---:|---:|---:|
| 100 | `mean_field_prior_frozen` | 0.398 | 0.394 ± 0.062 | 0.399 | 1.251 |
| 100 | `boltzmann_prior_frozen` | **0.453** | **0.416 ± 0.045** | **0.360** | 1.336 |
| 100 | `boltzmann_prior_anchored` | 0.452 | **0.416 ± 0.044** | 0.364 | 1.339 |
| 300 | `mean_field_prior_frozen` | 0.569 | **0.547 ± 0.058** | 0.414 | **0.762** |
| 300 | `boltzmann_prior_frozen` | 0.567 | 0.532 ± 0.012 | **0.348** | 1.081 |
| 300 | `boltzmann_prior_anchored` | **0.572** | 0.545 ± 0.020 | 0.353 | 1.046 |
| 600 | `unconstrained_cnn` | 0.430 | 0.236 ± 0.110 | 0.471 | 1.352 |
| 600 | `mean_field_prior_frozen` | 0.577 | 0.487 ± 0.141 | 0.447 | **0.776** |
| 600 | `boltzmann_prior_frozen` | 0.586 | **0.574 ± 0.003** | 0.324 | 1.092 |
| 600 | `boltzmann_prior_anchored` | 0.585 | 0.573 ± 0.010 | **0.314** | 1.121 |
| 600 | `boltzmann_denovo` | **0.589** | 0.338 ± 0.098 | 0.381 | 1.257 |

### Findings (positive and negative)
- **Boltzmann steric partition cuts clash RMSE by 10–28% and dramatically stabilizes seeds** (`N=600` unseen $R^2 = 0.574 \pm 0.003$ vs. `0.487 ± 0.141` for mean-field; clash RMSE `0.324` vs. `0.447`).
- **Prior-anchored fine-tuning fixes the `277b988` unanchored collapse** (`0.573` vs. `0.184` in `277b988`), matching or improving clash RMSE (`0.314`) without degrading unseen-pair generalization.
- **Boltzmann de-novo learning** improves unseen-pair $R^2$ from `0.211` (mean-field) to `0.338` at `N=600`, outperforming the unconstrained 2-layer CNN (`0.236`).
- **Tradeoff / negative finding:** Boltzmann's Pass-1 backbone/body competition slightly damps glancing opposite-groove pairs before Pass-2 cooperativity, leaving `opp` RMSE higher (`1.09`) than mean-field (`0.78`). Separating groove-only vs. body competition or lifting opposite-groove `syn_feat` weighting is a clean future refinement.
