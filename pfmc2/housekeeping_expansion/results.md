# Housekeeping & Open-Chromatin Border TF Expansion (`TFin3D` Tier-4 Boltz-2 + JASPAR 2024)

- **Non-redundant missing housekeeping/border PFMs added (`housekeeping_13tf_pfms.json`):** `13` (`160 → 173` human TFs).
- **Boltz-2 Tier-4 3D Co-Folding (`8` monomeric DBDs × true/shuffled = `16` structures, `202s` RTX 3060 GPU inference, `0` failed examples):** **`1/8`** passed all 4 Tier-4 gates (`ZBTB33` / Kaiso: `conf=0.956, pLDDT=0.974, Δconf=+0.144, ΔpLDDT=+0.193, groove=0.80`, validated `.pfmc2` v0.3 with `0` errors).

| TF | Family | DBD (aa) | `Zn2+` | `conf_true` | `pLDDT_true` | `Δconf` | `ΔpLDDT` | Groove | Gate Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `SP1` | C2H2_ZF | 93 | 3 | 0.962 | 0.964 | +0.015 | +0.022 | 1.00 | REJECT (`failed_shuffled_control(dconf=+0.015,dpLDDT=+0.022)`) |
| `SP3` | C2H2_ZF | 93 | 3 | 0.960 | 0.962 | +0.005 | +0.001 | 0.91 | REJECT (`failed_shuffled_control(dconf=+0.005,dpLDDT=+0.001)`) |
| `KLF5` | C2H2_ZF | 89 | 3 | 0.974 | 0.978 | -0.004 | -0.005 | 1.00 | REJECT (`failed_shuffled_control(dconf=-0.004,dpLDDT=-0.005)`) |
| `KLF9` | C2H2_ZF | 93 | 3 | 0.973 | 0.975 | -0.005 | -0.006 | 0.91 | REJECT (`failed_shuffled_control(dconf=-0.005,dpLDDT=-0.006)`) |
| `ZBTB33` | C2H2_ZF | 90 | 3 | 0.956 | 0.974 | +0.144 | +0.193 | 0.80 | **PASS** |
| `REST` | C2H2_ZF | 264 | 8 | 0.795 | 0.765 | +0.101 | +0.098 | 0.80 | REJECT (`low_conf(conf=0.795,pLDDT=0.766)`) |
| `GABPA` | ETS | 96 | 0 | 0.969 | 0.971 | -0.002 | -0.003 | 0.60 | REJECT (`failed_shuffled_control(dconf=-0.002,dpLDDT=-0.003)`) |
| `E2F1` | E2F | 84 | 0 | 0.886 | 0.874 | -0.045 | -0.048 | 0.67 | REJECT (`low_conf(conf=0.886,pLDDT=0.874); failed_shuffled_control(dconf=-0.045,dpLDDT=-0.047)`) |

## Honest Biophysical Analysis of Rejections (Preserved Transparently)

- **`ZBTB33` (Kaiso, 3-ZF C2H2 + `3 Zn2+`):** Passed all 4 Tier-4 gates cleanly (`conf=0.956`, `pLDDT=0.974`, `Δconf=+0.144`, `ΔpLDDT=+0.193`, `groove=0.80`) with validated `tier4_pfmc2/ZBTB33_MA0527_2_boltz2.pfmc2` (`0` validation errors).
- **`SP1`, `SP3`, `KLF5`, `KLF9` (high-confidence 3-ZF C2H2, `conf=0.960–0.974`, `groove=0.91–1.00`):** Rejected strictly by Gate 2 (composition-preserving shuffled DNA control), exposing a real methodological edge case: for low-complexity GC-box motifs (`GGGGCGGGG` -> `GGGGGGCGG`, `GCCCCGCCC` -> `CGCCCCGCC`), a composition-preserving permutation still contains an intact SP/KLF GC-box, so Boltz-2 docks onto the shuffled duplex with equally high confidence (`0.95–0.98`). Future Tier-4 gating of homopolymeric/GC-box TFs requires an A/T-rich or motif-disrupting negative control alongside composition-matched shuffles.
- **`GABPA` (ETS, `conf=0.969`, `Δconf=-0.002`):** Composition-preserving shuffle (`TTCCTGCCAC`) retained the exact 4-bp ETS core (`TTCC` = RC of `GGAA`), yielding equal binding confidence on the control duplex.
- **`REST` (8-ZF C2H2, 264 aa + `8 Zn2+`):** Passed the shuffled specificity gate (`Δconf=+0.101`, `ΔpLDDT=+0.098`, `groove=0.80`), but fell below the strict `conf >= 0.90` / `pLDDT >= 0.90` floor (`0.795` / `0.765`) due to long 8-finger inter-ZF linker flexibility.
- **`E2F1` (84 aa monomer):** Failed both confidence (`0.886`) and specificity (`Δconf=-0.045`), consistent with E2F1 requiring its obligate `DP1` (`TFDP1`) heterodimer partner for high-affinity DNA binding.
- **Note on downstream 173-TF PWM bank:** All `13` non-redundant JASPAR 2024 PFMs (`housekeeping_13tf_pfms.json`) are experimentally measured PFMs (not Boltz-2 derived) and are valid sequence-level raw-`ΔΔG` priors; only `ZBTB33` is promoted to a Tier-4 3D `.pfmc2` structural footprint here.
