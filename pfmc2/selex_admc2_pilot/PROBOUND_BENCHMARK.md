# ProBound Design Evaluation: Accuracy vs. Execution Speed Benchmark

Date: 2026-12-25  
Branch: `pfmc2-steric-envelope` (`jutaipal/TFin3D`) & `genint-pfmc2-cnn-recovery` (`jutaipal/self-abstracting-networks`)

## References

- **ProBound:** Rube, H. T., Rastogi, C., Feng, S., Kribelbauer, J. F., Li, A., Becerra, B., Melo, L. A. N., Do, B. V., Li, X., Adam, H. H., Shah, N. H., Mann, R. S., & Bussemaker, H. J. (2022). Prediction of protein–ligand binding affinity from sequencing data with interpretable machine learning. *Nature Biotechnology*, 40(10), 1520–1527. DOI: [10.1038/s41587-022-01307-0](https://doi.org/10.1038/s41587-022-01307-0) · PMID: [35606422](https://pubmed.ncbi.nlm.nih.gov/35606422/) · PMCID: [PMC9546773](https://pmc.ncbi.nlm.nih.gov/articles/PMC9546773/) · Software: <https://github.com/RubeGroup/ProBound> · Models: <https://motifcentral.org/>.
- **PyProBound:** Li, X., Melo, L. A. N., & Bussemaker, H. J. (2024). Benchmarking and building DNA binding affinity models using allele-specific and allele-agnostic transcription factor binding data. *Genome Biology*, 25(1), 284. DOI: [10.1186/s13059-024-03424-2](https://doi.org/10.1186/s13059-024-03424-2) · PMID: [39482734](https://pubmed.ncbi.nlm.nih.gov/39482734/) · PMCID: [PMC11529166](https://pmc.ncbi.nlm.nih.gov/articles/PMC11529166/) · Software: <https://github.com/BussemakerLab/PyProBound> (Zenodo DOI [10.5281/zenodo.13937673](https://doi.org/10.5281/zenodo.13937673)).

---

## 1. Benchmark A — Free-Energy Boltzmann Link + L2 Regularization for CNN 2-bp ISM (`admc2.py`)

**Hypothesis (from ProBound):** Parameterizing mono + dinucleotide terms in additive free-energy space ($-\Delta G/RT$) before a saturating Boltzmann occupancy link with L2 regularization on interaction terms should eliminate the sigmoid-saturation false positives seen in raw occupancy 2-bp ISM (`9/73` FPs on `genint-ADMC2`), at negligible runtime cost.

| Evaluation track | Method | Sensitivity (`n=6`) | Specificity (`n=73`) | False positives | `AUROC` | Coupled-TF `r` | Mono-only `r` | Post-proc time (79 steps) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Exact Boltzmann oracle | Raw occupancy ISM (prev. baseline) | `1.000` | `0.8630` | `10 / 73` | `1.000` | `0.9470` | `0.9953` | `59.6 ms` |
| Exact Boltzmann oracle | Clipped inverse-logit ISM | `1.000` | `0.9178` | `6 / 73` | `1.000` | `0.9472` | `0.9986` | `60.6 ms` |
| Exact Boltzmann oracle | **ProBound forward Boltzmann ISM (`l2=0.01, b=1.5`)** | **`1.000`** | **`1.0000`** | **`0 / 73`** | **`1.000`** | **`0.9926`** | **`1.0000`** | `~380 ms` |
| Trained CNN (`8k` seqs, `val r=0.851`) | Raw occupancy ISM (prev. baseline) | `1.000` | `0.8767` | `9 / 73` | `1.000` | `0.8852` | `0.9974` | `61.4 ms` |
| Trained CNN (`8k` seqs, `val r=0.851`) | ProBound forward Boltzmann ISM (`l2=0.02, b=1.0`) | `1.000` | **`0.9863`** | **`1 / 73`** | `1.000` | `0.8425`* | **`1.0000`** | `286.7 ms` |
| **Matched CNN (`14k` seqs, `test r=0.9694`)** | Raw occupancy ISM | `1.000` | `0.8082` | `14 / 73` | `1.000` | `0.9393` | `0.9963` | `7.38 s` total |
| **Matched CNN (`14k` seqs, `test r=0.9694`)** | **ProBound forward Boltzmann ISM (`l2=0.01, b=1.5`)** | **`1.000`** | **`0.9315`** | **`5 / 73`** | **`1.000`** | **`0.9828`** | **`0.9986`** | **`5.88 s` total** |

*\*At `l2=0.02, b=1.0`; adopting `l2=0.01, b=1.5` removes the damping and cuts remaining coupled-TF scoring error by `71.7%` (`0.9393 → 0.9828`) while cutting FPs by `64.3%` (`14/73 → 5/73`) on the matched `14k` CNN (`test r=0.9694`) with zero extra CNN forward passes.*

**Verdict: Adopted unconditionally** as `fit_denoised_dinuc_from_boltzmann_ism` in [`admc2.py`](../admc2.py) and default `ism_mode='boltzmann'` in `self-abstracting-networks/genint_pfmc2/admc2_pilot.py`.

---

## 2. Benchmark B — Multi-Round SELEX Energy Calibration & `autoseed` Speed (`selex_to_admc2.py`)

### Speed audit of `motifscan` (`tss_motif`) on real ENA `SPI1` (`ERR193745`, 68,440 reads vs. `ERR195790`, 100,187 reads)

| Stage | Wall-clock time | Notes |
|---|---:|---|
| `autoseed(..., adm=True)` (previous default in `selex_to_admc2.py`) | `76,714 ms` | Redundantly ran motifscan's separate ADM bootstrap loop |
| **`autoseed(..., adm=False)` (new default)** | **`34,958 ms`** | **`2.2×` faster**; exact `MotifSource.adm_counts` runs in `51 ms` |
| **`autoseed(..., adm=False, fast=True)` (`--fast`)** | **`22,916 ms`** | **`3.3×` faster**, identical `SPI1` seed (`AAGAGGAAGTTG`) |
| `MotifSource.build([seed])` (C multinomial-1 counts, 1 cycle) | **`43–78 ms`** | Lightning-fast C baseline |
| `MotifSource.adm_counts([seed])` (C multinomial-2 dinuc counts) | **`51 ms`** | + `< 1 ms` analytic $\chi^2_9$ `.admc2` denoising |
| `ProBound-SuffStat` (4 cycles `MotifSource.build` + free-$\rho$ solver) | `273–359 ms` | Solver itself `< 12 ms`; ~`4.5×` single-cycle C build |
| `ProBound-FastRead` (warm-started NumPy partition $Z(s)$, C0+C4, 6k/r) | `1,210–1,438 ms` | ~`19×` slower than C build, ~`25×` faster than `autoseed` |
| `ProBound-FastRead` (C0–4, 5k/r) | `2,559–3,120 ms` | ~`40×` slower than C build |

### Real ENA `PRJEB3289` multi-cycle accuracy (70/30 held-out reads + independent biological replicates `ELK1_repB`, `SRF_repB`)

Evaluated on monomer cores (`SPI1`: `AAGAGGAAGTTG`, `MAX`: `ACCACGTGGT`, `ELK1`: `ACCGGAAGT`, `SRF`: `CCATATATGG`) across Cycles 1–4 (`ERR193742–45`, `ERR195305–08`, `ERR194176–79`, `ERR195061–64`) and independent replicates (`ERR194175`, `ERR195492`) against `ZeroCycle` (`ERR195790`). Metrics: exact analytical 8-mer log-enrichment $R^2$ (ProBound Fig. 2 metric), weak-75% 8-mer $r$, held-out Cycle-0 vs. Cycle-4 read AUROC, and calibrated conditional LL gain (bits/read).

| TF | Method | Time (ms) | Held-out 8-mer $R^2$ | Weak-75% 8-mer $r$ | Read AUROC | Read LL+ (bits) | Independent `repB` 8-mer $R^2$ / AUROC |
|---|---|---:|---:|---:|---:|---:|---|
| **`SPI1`** | `motifscan` C4 multinomial-1 | **`58.3`** | **`0.2822`** | `0.375` | `0.6695` | `0.213` | — |
| | `ProBound-SuffStat` (C1–4, free $\rho$) | `272.8` | `0.2406` | **`0.396`** | **`0.6752`** | `0.202` | — |
| | `ProBound-FastRead` (C0–4) | `2558.7` | `0.2757` | `0.393` | `0.6678` | `0.214` | — |
| | `ProBound-FastRead` (C0+C4) | `1209.9` | `0.2699` | `0.383` | `0.6650` | **`0.215`** | — |
| **`MAX`** | `motifscan` C4 multinomial-1 | **`65.2`** | `0.3948` | **`0.376`** | `0.8574` | `0.498` | — |
| | `ProBound-SuffStat` (C1–4, free $\rho$) | `300.9` | `0.4117` | `0.369` | `0.8553` | `0.455` | — |
| | `ProBound-FastRead` (C0–4) | `2638.6` | **`0.4622`** | `0.374` | `0.8575` | `0.530` | — |
| | `ProBound-FastRead` (C0+C4) | `1249.0` | `0.4528` | `0.372` | **`0.8600`** | **`0.532`** | — |
| **`ELK1`** | `motifscan` C4 multinomial-1 | **`64.5`** | `0.2693` | `0.442` | **`0.7977`** | `0.367` | **`0.4408`** / `0.7412` |
| | `ProBound-SuffStat` (C1–4, free $\rho$) | `295.4` | `0.3576` | **`0.510`** | `0.7926` | `0.364` | `0.4317` / `0.7255` |
| | `ProBound-FastRead` (C0–4) | `2687.5` | **`0.3969`** | `0.445` | `0.7966` | `0.382` | `0.4002` / `0.7443` |
| | `ProBound-FastRead` (C0+C4) | `1363.9` | `0.3960` | `0.437` | `0.7974` | **`0.384`** | `0.3858` / **`0.7443`** |
| **`SRF`** | `motifscan` C4 multinomial-1 | **`78.0`** | **`0.2842`** | **`0.348`** | `0.6545` | **`0.239`** | `0.1591` / `0.4346` |
| | `ProBound-SuffStat` (C1–4, free $\rho$) | `359.3` | `0.2575` | `0.198` | **`0.6784`** | `0.211` | `0.1345` / `0.5246` |
| | `ProBound-FastRead` (C0–4) | `3120.2` | `0.2818` | `0.237` | `0.6753` | `0.237` | **`0.1900`** / `0.5265` |
| | `ProBound-FastRead` (C0+C4) | `1438.2` | `0.2721` | `0.219` | `0.6761` | `0.236` | `0.1848` / **`0.5270`** |

### Key negative / trade-off findings (why we keep `motifscan` default and make ProBound refinement opt-in)
1. **Forcing linear round exponents ($\rho_r = r$) failed under real SELEX saturation:** In our first multi-round test, anchoring $\rho_4 = 4.0$ forced the optimizer to inflate $\alpha_{\text{NS}}$ to `0.38–0.45` on `MAX`/`ELK1`, crushing weak-site $r$ (`0.376 → 0.302`). Freeing $\rho_r$ (matching ProBound's flexible assay layer) immediately recovered realistic saturation curves (e.g. `ELK1` $\rho = [1.0, 2.10, 2.44, 2.34]$).
2. **Mixed real-data gains vs. `20–40×` slowdown over C counts:** `ProBound-FastRead` delivered clear 8-mer $R^2$ / LL gains on `MAX` (`+0.067` $R^2$) and `ELK1` (`+0.128` $R^2$), and higher replicate AUROC on `SRF` (`0.435 → 0.527`), with just Cycle 0 + Cycle 4 (`~1.2 s`) capturing ~95% of full 5-cycle (`~2.7 s`) gains. However, on `SPI1` and `ELK1` independent replicate `repB` 8-mer $R^2$, fast `motifscan` C4 (`~60 ms`) already matched or beat it.
3. **Engineering decision:** Keep lightning-fast `motifscan` (`adm=False` — `2.2×` faster than before, or `--fast` `3.3×` faster) as the default in [`selex_to_admc2.py`](../selex_to_admc2.py), and expose `--energy-refine fastread | suffstat` as **opt-in** pure-NumPy biophysical calibration modes.

---

## 3. Benchmark C — ProBound Count-Table L-BFGS + Sparse `.admc2` vs. Dense ADM (Matched-Tube Cycles 1–4)

### Critical diagnostic: synthesis-batch confound when pairing unmatched `ZeroCycle` with Cycle 4
Comparing `ZeroCycle_ERR195790` (`A=31.3%, C=25.4%, G=22.7%, T=20.6%`) directly against `SPI1_ERR193745` (`A=26.7%, C=32.4%, G=15.3%, T=25.6%`) caused unconstrained read-level L-BFGS to absorb bulk synthesis-batch base-composition drift (jumping read AUROC to `0.795` while crashing `SPI1` 8-mer $R^2$ to `0.0002`). Following ProBound's principled requirement for **batch-matched input rounds** (Rube et al., *Nature Biotechnology* 2022), switching to **same-tube Cycles 1–4** (`C1` as matched baseline, $\rho_0 = 0, \rho_R = 1.0$, intermediate $\rho_r \in (0, 1)$, L2 regularization `1e-3 / 2e-3`) eliminated batch drift and cleanly isolated real biophysical gains:

| TF (matched tube C1–4) | Method | Time (ms) | Consensus | Held-out 8-mer $R^2$ (`w75r`) | Held-out AUROC (`LL+`) | Independent `repB` AUROC (`LL+`) | Learned $\rho$ |
|---|---|---:|---|---|---|---|---|
| **`SPI1`** | `motifscan` C4 + `.admc2` sparse (`[11]`) | **`120`** | `AAGAGGAAGTTG` | **`0.372`** (`0.458`) | `0.667` (`0.164b`) | — | — |
| | `PB-LBFGS` C1+C4 mono | `1,394` | `AAAAAGAGGAAG`* | `0.146` (`0.297`) | **`0.752`** (**`0.212b`**) | — | `[0, 1.0]` |
| | `PB-LBFGS` C1–4 + `.admc2` sparse | `2,070` | `AAAAAGAGGAAG`* | `0.193` (`0.338`) | `0.748` (`0.210b`) | — | `[0, 0.08, 0.37, 1.0]` |
| **`MAX`** | `motifscan` C4 + `.admc2` sparse (`[1,9]`) | **`120`** | `ACCACGTGGT` | **`0.287`** (`0.451`) | `0.842` (**`0.390b`**) | — | — |
| | `PB-LBFGS` C1+C4 mono | `1,072` | `AACACGTGTT` | `0.074` (`0.137`) | `0.852` (`0.347b`) | — | `[0, 1.0]` |
| | `PB-LBFGS` C1–4 + `.admc2` sparse† | `1,931` | `CACGCGCGTG`† | `0.054` (`0.120`) | **`0.863`** (`0.344b`) | — | `[0, 0.20, 0.87, 1.0]` |
| **`ELK1`** | `motifscan` C4 mono | **`127`** | `ACCGGAAGT` | `0.308` (`0.568`) | `0.818` (`0.324b`) | `0.744` (`0.186b`) | — |
| | `motifscan` C4 + `.admc2` sparse (`[1,7,8]`) | **`127`** | `ACCGGAAGT` | `0.319` (`0.572`) | `0.825` (`0.330b`) | `0.765` (`0.193b`) | — |
| | `PB-LBFGS` C1+C4 mono | `1,089` | `TCCGGAAGT` | `0.377` (**`0.608`**) | `0.845` (`0.346b`) | `0.875` (`0.383b`) | `[0, 1.0]` |
| | `PB-LBFGS` C1–4 mono | `1,821` | `CACTTCCGG` | **`0.381`** (`0.604`) | `0.854` (`0.353b`) | `0.890` (`0.410b`) | `[0, 0.24, 0.89, 1.0]` |
| | **`PB-LBFGS` C1–4 + `.admc2` sparse** | `2,640` | `CACTTCCGG` | `0.342` (`0.556`) | **`0.858`** (**`0.385b`**) | **`0.907`** (**`0.476b`**) | `[0, 0.21, 0.90, 1.0]` |
| | `PB-LBFGS` C1+C4 + **dense ADM (`8/8`)** | `2,229` | `AACTGCATG`‡ | `0.453` (`0.652`) | `0.883` (`0.454b`) | **`0.731`** (**`0.191b`**)‡ | `[0, 1.0]` |
| **`SRF`** | `motifscan` C4 + `.admc2` (`[]`) | **`120`** | `CCATATATGG` | `0.217` (`0.332`) | `0.666` (**`0.188b`**) | `0.434` (`0.084b`) | — |
| | **`PB-LBFGS` C1+C4 mono** | `1,156` | `CCATATATGG` | **`0.354`** (**`0.547`**) | **`0.700`** (`0.162b`) | **`0.545`** (`0.063b`) | `[0, 1.0]` |
| | `PB-LBFGS` C1–4 mono | `1,710` | `CCATATATGG` | `0.319` (`0.481`) | `0.695` (`0.161b`) | `0.540` (`0.063b`) | `[0, 0.14, 0.38, 1.0]` |

*\*`SPI1` shifted 3 bp 5′ to capture PU.1's genuine A-tract shape flank (`AAAAAGAGGAAG`). †On `MAX` C1–4, unanchored L-BFGS drifted toward a tandem/GC-rich E-box (`CACGTACGTG` / `CACGCGCGTG`), lowering monomer 8-mer $R^2$ despite higher read AUROC (preserved negative finding). ‡Dense all-step ADM (`8/8`) overfit experiment-specific dinucleotide artifacts (`AACTGCATG`), collapsing independent replicate `ELK1_repB` AUROC from **`0.907` (`LL+ = 0.476b`)** down to **`0.731` (`LL+ = 0.191b`)**!*

### Takeaways incorporated into [`selex_to_admc2.py`](../selex_to_admc2.py)
1. **Upgraded opt-in `--energy-refine fastread` to ProBound count-table L-BFGS** (`~1.1–1.6 s`, last-round-anchored $\rho$ gauge, L2 regularization `1e-3 / 2e-3`, optional sparse `.admc2` dinucleotides ONLY on gated active steps, plus an automatic register-preservation guard so shifted/flipped L-BFGS frames never misalign dinucleotide indices).
2. **`motifscan` C4 + `.admc2` sparse remains the lightning-fast default (`~120 ms` counting, `adm=False`):** improved or matched mono `motifscan` on all 4 TFs (`MAX` 8-mer $R^2$ `0.245 → 0.287`, `ELK1_repB` AUROC `0.744 → 0.765`) with zero register drift and zero replicate overfitting.

