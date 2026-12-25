# Raw-DNA Sequence-to-Expression CNN Pilot & GAME-Style Native/HTTP Verification

## Experimental setup & information accounting
- **Inputs:** Raw `100` bp DNA strings encoded as `[B, 4, 100]` one-hot tensors (no pre-computed site affinity arrays).
- **TF panel (8 real human TFs from `atlas_v03/`):** SPI1, CREB1, FOXK1, ELK1, HNF4A, POU2F2, SOX18, TBX3 (real HT-SELEX PFMs + real 3D `.pfmc2` v0.3 footprints; includes correlated ETS pair `SPI1`/`ELK1` and both odd & even motif widths).
- **Generalization split:** `26` seen TF pairs in training (with `opp_groove_coop` held rare at `10%` of training sequences, plus `10%` mutated decoy-only controls) vs `10` strictly held-out **unseen TF pairs** (`N = 400` test sequences, `0` pair leakage).
- **What each model sees:**
  - `denovo_dna_cnn`: raw DNA only (`0` PWM priors, `0` 3D footprint priors).
  - `pwm_additive`: real HT-SELEX PWMs (`0` interaction / 3D priors).
  - `pwm_unconstrained_cnn`: real HT-SELEX PWMs + unconstrained interaction CNN (`0` 3D priors).
  - `pwm_boltzmann_frozen`: real HT-SELEX PWMs + frozen `.pfmc2` v0.3 3D footprints.
  - `pwm_boltzmann_anchored`: real HT-SELEX PWMs + prior-anchored end-to-end fine-tuning of BOTH 3D footprint body geometry and raw-DNA PWM base weights.

## Unseen-pair zero-shot performance (mean ± std across 3 seeds)

| N_train | Model | Params | Seen R² | Unseen R² | Unseen RMSE | Clash RMSE | Rare Opp-Coop RMSE | Decoy RMSE | Catastrophic (>1.0) | Signed Sensitivity | Train (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 200 | `denovo_dna_cnn` | 12545 | -0.220 ± 0.274 | -0.301 ± 0.430 | 0.856 | 0.407 | 1.241 | 1.150 | 27.0% | 0.00 | 11.4 |
| 200 | `pwm_additive` | 25 | +0.525 ± 0.016 | +0.370 ± 0.061 | 0.603 | 0.560 | 0.913 | 0.305 | 9.6% | -0.01 | 0.7 |
| 200 | `pwm_unconstrained_cnn` | 5825 | +0.859 ± 0.007 | +0.347 ± 0.044 | 0.613 | 0.447 | 1.060 | 0.181 | 16.5% | -0.03 | 4.0 |
| 200 | `pwm_boltzmann_frozen` | 32 | +0.662 ± 0.034 | +0.809 ± 0.029 | 0.331 | 0.354 | 0.357 | 0.290 | 1.5% | 0.77 | 6.3 |
| 200 | `pwm_boltzmann_anchored` | 624 | +0.749 ± 0.014 | +0.745 ± 0.028 | 0.383 | 0.384 | 0.520 | 0.254 | 2.5% | 0.59 | 11.1 |
| 500 | `denovo_dna_cnn` | 12545 | -0.019 ± 0.031 | -0.072 ± 0.072 | 0.786 | 0.290 | 1.182 | 1.209 | 20.2% | 0.00 | 19.0 |
| 500 | `pwm_additive` | 25 | +0.527 ± 0.007 | +0.231 ± 0.022 | 0.666 | 0.467 | 1.150 | 0.234 | 22.2% | -0.10 | 1.4 |
| 500 | `pwm_unconstrained_cnn` | 5825 | +0.915 ± 0.005 | +0.273 ± 0.062 | 0.647 | 0.370 | 1.187 | 0.138 | 20.6% | -0.05 | 9.2 |
| 500 | `pwm_boltzmann_frozen` | 32 | +0.735 ± 0.025 | +0.708 ± 0.099 | 0.405 | 0.381 | 0.553 | 0.281 | 3.8% | 0.72 | 13.7 |
| 500 | `pwm_boltzmann_anchored` | 624 | +0.853 ± 0.014 | +0.734 ± 0.109 | 0.383 | 0.339 | 0.558 | 0.216 | 3.3% | 0.67 | 18.8 |
| 1000 | `denovo_dna_cnn` | 12545 | -0.004 ± 0.009 | -0.004 ± 0.005 | 0.761 | 0.408 | 1.066 | 1.331 | 19.3% | 0.01 | 39.8 |
| 1000 | `pwm_additive` | 25 | +0.556 ± 0.006 | +0.335 ± 0.052 | 0.619 | 0.553 | 0.996 | 0.243 | 12.3% | -0.06 | 3.3 |
| 1000 | `pwm_unconstrained_cnn` | 5825 | +0.937 ± 0.006 | +0.295 ± 0.106 | 0.636 | 0.455 | 1.116 | 0.165 | 18.2% | -0.06 | 20.3 |
| 1000 | `pwm_boltzmann_frozen` | 32 | +0.743 ± 0.029 | +0.808 ± 0.035 | 0.332 | 0.392 | 0.343 | 0.267 | 1.2% | 0.94 | 27.2 |
| 1000 | `pwm_boltzmann_anchored` | 624 | +0.862 ± 0.005 | +0.757 ± 0.026 | 0.374 | 0.354 | 0.560 | 0.195 | 2.2% | 0.58 | 37.9 |

## GAME-style Native vs Local HTTP equivalence & end-to-end checks
- **Numerical equivalence (`N = 300`, `batch_size = 64`):** `max |Native - HTTP| = 0.00e+00` (`equivalent = True` at `atol = 1e-05`).
- **Runtime & throughput overhead:** Native `67.8 ms` (`4427.3 seqs/s`) vs Local HTTP `635.4 ms` (`472.1 seqs/s`, `9.38×`).
- **Exact raw-DNA RC invariance (`N = 64`):** `max |f(x) - f(rc(x))| = 5.96e-06`.
- **End-to-end gradient flow verified:** `max |ΔW_pwm| = 0.7112`, `max |Δbody_d_min| = 0.7958`.

## Limitations & scope
- Synthetic 100-bp DNA enhancer simulator with 0–2 planted motifs and rigid-DNA discrete PFMC2 v0.3 oracle; does not model chromatin accessibility, nucleosomes, DNA bending, or long-range enhancer–promoter looping.
- Local HTTP verification tests thin localhost JSON Predictor/Evaluator interoperability (`game_adapter.py`) and does **not** claim external containerized Apptainer GAME compliance until evaluated against the external GAME API.
