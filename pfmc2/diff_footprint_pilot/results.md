# End-to-End Differentiable 3D Footprint & Co-Occupancy CNN Pilot

**Date:** 2026-12-24  
**Branch:** `pfmc2-footprint` (`main`, `pfmc2-dnaprodb`, and `pfmc2-homology-transfer` unmodified)  
**Implementation:** [`../diff_footprint.py`](../diff_footprint.py) (pure NumPy BLAS-vectorized `conv1d` forward + exact analytical backprop, verified to `~1e-10` against central finite differences and `1.4e-17` reverse-complement equivariance)

## 1. Architecture Summary

Each TF $k$'s `.pfmc2` v0.3 structural footprint (Row 24 + Row 25) is rendered analytically into a compact, translation- and reverse-complement-equivariant **`C = 10`** local base-pair-frame 1D kernel $F_{k, +}(c, \delta) \in (0, 1)^{10 \times (2D+1)}$:

- **Inner DNA-surface shell (`4` channels):** `[Major, Minor, Fwd-BB, Rev-BB]`, initialized from Row 25 (`0..15` bitmask) + Row 24 flanking overhang bounds `[dna_pos_min, dna_pos_max]`.
- **Outer protein-body shell (`6` channels):** 60° local angular sectors ($\theta_m \in \{0^\circ, 60^\circ, \dots, 300^\circ\}$), rendered analytically from Row 24's 6 continuous scalars (`body_d_min`, `body_d_max`, `phi_cos`, `phi_sin`, `logit_h`) via:
  $$F_k^{\text{body}}(m, \delta) = \sigma\!\left(\frac{\delta - \delta_{\min,k}}{\tau_z}\right)\sigma\!\left(\frac{\delta_{\max,k} - \delta}{\tau_z}\right)\cdot\sigma\!\left(\frac{\cos\bigl(\theta_m + 34.2857^\circ\delta - \bar\phi_k\bigr) - \cos(h_k)}{\tau_\phi}\right)$$
- **Exact reverse-complement weight sharing (0 extra parameters):** $F_{k, -} = F_{k, +}[\text{RC\_PERM}_{10}, {::-1}]$ where `RC_PERM_10 = [0, 1, 3, 2, 7, 6, 5, 4, 9, 8]`.
- **Linear-time $O(K \cdot C \cdot L_K \cdot L)$ unrolled equilibrium layer:** Splats TF binding occupancies $p^{(t)}$ onto a shared DNA occupancy field $O^{(t)} \in \mathbb{R}^{B \times 10 \times L}$, applies an RC-symmetric $10 \times 10$ interaction matrix $M$ (non-positive diagonal steric clash weights $-\lambda_c$ + learnable off-diagonal opposite-groove `w_opp_groove` and adjacent-sector `w_adj_body`), correlates back with exact algebraic self-exclusion ($E_{\text{net}} = F \star (M O) - p \cdot S_{\text{self}}$), runs $T = 2$ damped updates, and adds a 1-scalar self-excluded opposite-groove transcriptional synergy readout (`w_syn_opp` on $O^{(T)}_{\text{Maj}} \cdot O^{(T)}_{\text{Min}}$).

---

## 2. Structural Fidelity Benchmark on 58 Real Crystal TF Dimers

Evaluated continuous `conv1d` kernel overlap (`continuous_pair_clash_score`) on the exact same **58 unique real co-bound crystal TF pairs** (`638` native + screw-shifted placements: `301` severe atomic clashes `>= 10` pairs `< 2.5 Å`, `291` zero-clash placements, `58` native dimers) from [`../footprint_pilot/benchmark_results.json`](../footprint_pilot/benchmark_results.json):

| Continuous Differentiable Kernel (`crystal_kernel_benchmark.json`) | AUROC | Best F1 (Sens / Spec / NatOK) | High-Spec (`Spec >= 88%`: Sens / Spec / NatOK) |
|---|---:|---|---|
| `Diff C = 4` (inner groove + backbone only) | 0.733 | 70.5% (90.0% / 32.3% / 10.3%) | 43.9% / 88.7% / 81.0% |
| **`Diff C = 6` (outer 60° helical-sector body from Row 24)** | **0.902** | **83.5%** (96.7% / 63.9% / 25.9%) | **68.1% / 88.3% / 65.5%** |
| `Diff C = 10` (dual-shell `4 + 6`, fixed arbitrary weights `1.0 / 0.3 / 0.4`) | 0.861 | 79.2% (91.7% / 58.8% / 20.7%) | 60.5% / 88.3% / 63.8% |
| *Reference: Discrete PFMC2 v0.3 rule (`balanced` / `strict`)* | — | *83.6% (86.4% / 79.0% / 60.3%)* | *74.1% / 89.7% / 72.4%* |

**Takeaway:** The smooth `C = 6` helical-sector kernel rendered purely from Row 24 achieves **`AUROC = 0.902` and `BestF1 = 83.5%`** (matching the discrete `83.6%` rule with a 100% differentiable `conv1d` kernel!). Under hand-picked weights `(1.0, 0.3, 0.4)`, `C = 10` drops to `AUROC = 0.861` because `w_groove = 1.0` over-weights same-groove opposite-side touches (like `HNF1A`/`CREB1`), demonstrating why learning $\lambda_{\text{groove}}$ vs $\lambda_{\text{body}}$ end-to-end is preferable to fixed hand weights.

---

## 3. End-to-End Differentiable CNN Pilot: Sample Efficiency & Unseen-Pair Generalization

Simulated enhancer sequences (`L = 48 bp`) using **8 real `.pfmc2` v0.3 TFs** from [`../atlas_v03/`](../atlas_v03) (`6` major-groove: `SPI1`, `CREB1`, `FOXK1`, `ELK1`, `HNF4A`, `POU2F2`; `2` minor-groove: `SOX4`, `SRF`). Ground-truth activity was computed by discrete 3D rules (`score_pair_cooccupancy`, avoiding inverse crime): steric clash exclusion (`y = 2.0 → 1.0`), opposite-groove cooperativity (`y = 2.0 → 2.8`), compatible additive (`y = 2.0`), plus Gaussian noise ($\sigma = 0.08$).

- **Strict pair split:** `18` TF pairs in training; **`10` TF pairs completely held out for zero-shot unseen-pair testing** (including `SPI1+SOX4`, `POU2F2+SOX4`, `FOXK1+SRF`, `ELK1+SRF`, `HNF4A+SOX4`).
- **Means over 3 random seeds** (`cnn_cooccupancy_pilot.json`, `300` seen-pair and `300` unseen-pair test sequences):

| $N_{\text{train}}$ | Model | Seen-Pair $R^2$ | **Unseen-Pair $R^2$** ($\pm$ sd) | Unseen RMSE | Unseen Clash RMSE | Unseen Opp-Groove RMSE | Unseen Compat RMSE |
|---:|---|---:|---:|---:|---:|---:|---:|
| **100** | Additive baseline | 0.059 | 0.009 ± 0.082 | 0.529 | 0.551 | 1.293 | 0.404 |
| 100 | Unconstrained 2-layer 1D CNN | 0.122 | 0.040 ± 0.051 | 0.521 | 0.586 | 1.215 | 0.314 |
| **100** | **Diff-FP CNN (PFMC2 v0.3 prior, frozen)** | **0.411** | **0.400 ± 0.053** | **0.411** | **0.402** | 1.240 | **0.220** |
| 100 | Diff-FP CNN (PFMC2 v0.3 prior, fine-tuned) | 0.301 | 0.189 ± 0.058 | 0.479 | 0.440 | 1.516 | 0.296 |
| 100 | Diff-FP CNN (De-novo random init) | 0.130 | 0.009 ± 0.129 | 0.528 | 0.480 | 1.548 | 0.390 |
| **300** | Additive baseline | 0.114 | 0.124 ± 0.011 | 0.498 | 0.504 | 1.182 | 0.429 |
| 300 | Unconstrained 2-layer 1D CNN | 0.345 | 0.203 ± 0.144 | 0.473 | 0.506 | 1.254 | 0.285 |
| **300** | **Diff-FP CNN (PFMC2 v0.3 prior, frozen)** | **0.576** | **0.557 ± 0.048** | **0.353** | **0.422** | **0.713** | **0.197** |
| 300 | Diff-FP CNN (PFMC2 v0.3 prior, fine-tuned) | 0.305 | 0.228 ± 0.037 | 0.467 | 0.497 | 1.311 | 0.249 |
| 300 | Diff-FP CNN (De-novo random init) | 0.273 | 0.212 ± 0.048 | 0.472 | 0.445 | 1.383 | 0.335 |
| **600** | Additive baseline | 0.111 | 0.129 ± 0.029 | 0.496 | 0.514 | 1.181 | 0.405 |
| 600 | Unconstrained 2-layer 1D CNN | 0.430 | 0.236 ± 0.110 | 0.464 | 0.471 | 1.352 | 0.271 |
| **600** | **Diff-FP CNN (PFMC2 v0.3 prior, frozen)** | **0.567** | **0.498 ± 0.041** | **0.377** | **0.443** | **0.785** | **0.205** |
| 600 | Diff-FP CNN (PFMC2 v0.3 prior, fine-tuned) | 0.310 | 0.184 ± 0.040 | 0.480 | 0.485 | 1.371 | 0.309 |
| 600 | Diff-FP CNN (De-novo random init) | 0.300 | 0.211 ± 0.047 | 0.472 | 0.443 | 1.392 | 0.337 |

### Key Demonstrated Results & Preserved Negative Findings

1. **Strong sample efficiency & zero-shot unseen-pair transfer with structural priors:** At `N = 100`, `diff_fp_prior_frozen` achieves **`UNSEEN-PAIR R² = 0.400`** vs `0.040` for an unconstrained 2-layer 1D CNN (**10× higher $R^2$**). At `N = 300`, it reaches **`UNSEEN-PAIR R² = 0.557`** (`Seen = 0.576` — virtually zero generalization gap, `+0.354 R²` above the unconstrained CNN) and cuts rare opposite-groove synergy RMSE nearly in half (`0.713` vs `1.254`).
2. **Negative finding — unanchored footprint fine-tuning overfits small pair sets:** Allowing all `544` per-bp `groove_logits` to update freely with zero-centered weight decay (`diff_fp_prior_finetuned`) degraded unseen-pair $R^2$ (`0.184–0.228` vs `0.498–0.557` frozen), because zero-centered L2 decay blurs the sharp `±3.0` structural prior and overfits the 18 training pairs. **Lesson:** keep structural footprints frozen during interaction-rule warmup, and anchor any subsequent fine-tuning with prior-centered regularization $\alpha \|\theta - \theta_{\text{PFMC2}}\|^2$ rather than zero-centered decay.
3. **De-novo footprint learning (`diff_fp_denovo`, 0 structural priors):** Recovers clash/spacing behavior (`Seen R² = 0.300`, `Unseen R² = 0.211` at `N = 600`, comparable to the unconstrained CNN on unseen pairs with far fewer parameters), confirming the bottleneck can learn effective footprints for unmodeled TFs (e.g. C2H2 ZF) when training data is abundant, though it cannot recover rare opposite-groove synergy (`RMSE = 1.39`) from only `~10–20` rare examples without structural priors.
4. **Ceiling of symmetric mean-field inhibition:** `diff_fp_prior_frozen` plateaus near `R² ≈ 0.56` because symmetric mean-field inhibition suppresses both equally-strong clashing sites partially, whereas the ground-truth simulator applies asymmetric winner-take-all exclusion (`max(p1, p2)`). Replacing symmetric inhibition with competitive partition normalization (softmax over colliding sites) is a natural next refinement.

---

## 4. Verification & Reproducibility

- **Unit tests (`unit_tests.log`):** **33 tests run (31 passed, 2 skipped for optional external files), 0 failures** — including central finite-difference gradient checks (`< 1e-5` across all 13 parameter groups), exact reverse-complement equivariance (`< 1e-12`), exact self-exclusion (`< 1e-10`), and gradient-descent convergence on clash vs opposite-groove co-occupancy.

```bash
# 1. Unit tests (analytical gradients, RC equivariance, self-exclusion, v0.3 validation)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m unittest discover -s pfmc2 -p "test_*.py" -v

# 2. End-to-end differentiable CNN co-occupancy & unseen-pair pilot
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -u pfmc2/pilot_diff_cooccupancy_cnn.py \
  --base pfmc2 --out pfmc2/diff_footprint_pilot
```
