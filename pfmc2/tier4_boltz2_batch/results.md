# Track A: Tier-4 Boltz-2 GPU Batch & Erythroid Expansion Results

## Summary
- **Boltz-2 GPU batch (`gpu`):** `186` structures (`88` C2H2 ZF true+shuffled pairs + `5` POU+T-box CAP-SELEX dimer true+shuffled pairs) completed in **`48.46 min`** (`15.63 s/structure`).
- **C2H2 ZF 4-Gate Pass Rate:** **`25 / 88`** motifs passed all 4 automated Tier-4 gates (**`23` unique human C2H2 ZF TFs** promoted to `pfmc2/atlas_v03/tier4/` with Row 26 `body_sec6` and `0` validation errors).
- **Rejection Breakdown (`63` motifs rejected transparently):** `failed_shuffled_control: 54`, `low_conf: 26`, `off_motif_docking: 10`, `oom_12gb_vram: 4`.
- **Erythroid Monomers Added:** **`TAL1`** (`2YPA` 2.80 Å & `2YPB` 2.87 Å, exact human Tier-1 `MA0091.2`, `emp_p = 0.0050`) and **`GATA1`** (`3VD6` 1.98 Å & `3VEK` 2.63 Å, Tier-2 verified mouse ortholog 98.96% DBD id, `ID-1392`, `emp_p = 0.0348`).
- **Updated `pfmc2/atlas_v03/` Totals:** **`497` validated `.pfmc2` v0.3 files** across **`160` unique human TFs** (`Tier 1: 282`, `Tier 2: 33`, `Tier 3: 157`, `Tier 4: 25`), validation errors = **`0`**.

## Promoted Tier-4 C2H2 ZF Motifs (All 4 Gates Passed)

| TF | Motif ID | `n_zf` | `conf_true` | `pLDDT_true` | `Δconf` vs shuf | `ΔpLDDT` vs shuf | Groove Frac | `pos` | `phi (°)` | `r (Å)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BCL6B` | `ID-3924` | `5` | `0.955` | `0.953` | `+0.048` | `+0.056` | `0.88` | `6.88` | `132.8` | `6.0` |
| `GLI2` | `ID-0010` | `4` | `0.957` | `0.959` | `+0.060` | `+0.079` | `0.93` | `8.53` | `108.0` | `10.8` |
| `KLF17` | `ID-3819` | `3` | `0.976` | `0.976` | `+0.074` | `+0.086` | `0.73` | `6.98` | `185.7` | `2.2` |
| `OVOL1` | `ID-3879` | `4` | `0.971` | `0.972` | `+0.110` | `+0.122` | `0.57` | `6.96` | `8.1` | `5.8` |
| `SCRT1` | `ID-0026` | `4` | `0.975` | `0.979` | `+0.201` | `+0.235` | `0.73` | `7.29` | `150.7` | `1.9` |
| `ZBTB12` | `ID-3916` | `4` | `0.954` | `0.957` | `+0.073` | `+0.084` | `0.71` | `4.34` | `90.9` | `7.4` |
| `ZBTB18` | `ID-3929` | `4` | `0.960` | `0.960` | `+0.086` | `+0.104` | `0.85` | `7.92` | `178.4` | `4.2` |
| `ZBTB26` | `ID-3754` | `4` | `0.974` | `0.978` | `+0.066` | `+0.080` | `0.67` | `6.19` | `95.4` | `7.5` |
| `ZBTB7A` | `ID-0037` | `3` | `0.944` | `0.944` | `+0.059` | `+0.056` | `0.67` | `7.66` | `8.5` | `2.7` |
| `ZNF143` | `ID-0043` | `7` | `0.974` | `0.976` | `+0.061` | `+0.071` | `1.00` | `8.72` | `115.6` | `2.1` |
| `ZNF282` | `ID-0746` | `5` | `0.971` | `0.972` | `+0.132` | `+0.160` | `0.88` | `7.32` | `94.2` | `6.4` |
| `ZNF282` | `ID-3896` | `5` | `0.975` | `0.979` | `+0.077` | `+0.093` | `1.00` | `6.27` | `81.1` | `5.8` |
| `ZNF435` | `ID-0747` | `4` | `0.957` | `0.957` | `+0.203` | `+0.246` | `0.83` | `9.19` | `155.0` | `1.2` |
| `ZNF444` | `ID-3775` | `4` | `0.931` | `0.927` | `+0.133` | `+0.162` | `0.81` | `9.56` | `111.3` | `1.1` |
| `ZNF449` | `ID-3767` | `7` | `0.954` | `0.952` | `+0.131` | `+0.161` | `1.00` | `8.34` | `122.4` | `5.3` |
| `ZNF449` | `ID-3768` | `7` | `0.914` | `0.923` | `+0.081` | `+0.110` | `1.00` | `8.08` | `128.9` | `3.6` |
| `ZNF684` | `ID-3910` | `8` | `0.928` | `0.926` | `+0.074` | `+0.091` | `0.89` | `6.49` | `19.9` | `2.4` |
| `ZNF713` | `ID-3894` | `5` | `0.950` | `0.946` | `+0.088` | `+0.107` | `0.90` | `8.94` | `169.5` | `3.1` |
| `ZNF75A` | `ID-0052` | `5` | `0.947` | `0.942` | `+0.101` | `+0.114` | `1.00` | `3.77` | `38.4` | `5.4` |
| `ZNF771` | `ID-3737` | `8` | `0.916` | `0.915` | `+0.116` | `+0.150` | `1.00` | `4.82` | `112.0` | `4.3` |
| `ZNF787` | `ID-3747` | `5` | `0.966` | `0.969` | `+0.149` | `+0.170` | `1.00` | `9.22` | `133.5` | `5.9` |
| `ZSCAN16` | `ID-3762` | `4` | `0.962` | `0.965` | `+0.070` | `+0.088` | `0.79` | `10.11` | `355.0` | `1.8` |
| `ZSCAN23` | `ID-3761` | `5` | `0.970` | `0.970` | `+0.062` | `+0.073` | `0.95` | `9.93` | `145.9` | `3.6` |
| `ZSCAN5A` | `ID-3759` | `5` | `0.953` | `0.957` | `+0.082` | `+0.107` | `0.78` | `10.74` | `195.4` | `3.7` |
| `ZSCAN9` | `ID-3760` | `5` | `0.943` | `0.936` | `+0.066` | `+0.072` | `0.80` | `10.10` | `159.8` | `0.8` |

## Rejected C2H2 ZF Candidates (Negative Findings — Preserved Transparently)

| TF | Motif ID | `n_zf` | `conf_true` | `pLDDT_true` | `Δconf` | `ΔpLDDT` | Groove Frac | Rejection Reason(s) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `BCL11B` | `ID-3732` | `3` | `0.967` | `0.970` | `-0.005` | `-0.005` | `0.47` | `failed_shuffled_control(dconf=-0.005,dpLDDT=-0.005); off_motif_docking(grv_frac=0.47)` |
| `BCL6B` | `ID-0001` | `5` | `0.970` | `0.972` | `+0.026` | `+0.029` | `0.77` | `failed_shuffled_control(dconf=+0.026,dpLDDT=+0.029)` |
| `BCL6B` | `ID-3925` | `5` | `0.962` | `0.964` | `+0.028` | `+0.036` | `0.62` | `failed_shuffled_control(dconf=+0.028,dpLDDT=+0.036)` |
| `GFI1B` | `ID-3724` | `6` | `0.881` | `0.864` | `-0.051` | `-0.062` | `0.67` | `low_conf(conf=0.881,pLDDT=0.864); failed_shuffled_control(dconf=-0.051,dpLDDT=-0.063)` |
| `GLI2` | `ID-0011` | `4` | `0.964` | `0.966` | `+0.009` | `+0.011` | `0.92` | `failed_shuffled_control(dconf=+0.009,dpLDDT=+0.011)` |
| `GLIS1` | `ID-0012` | `4` | `0.967` | `0.971` | `+0.016` | `+0.021` | `0.88` | `failed_shuffled_control(dconf=+0.016,dpLDDT=+0.021)` |
| `GLIS1` | `ID-3837` | `4` | `0.971` | `0.974` | `+0.006` | `+0.005` | `1.00` | `failed_shuffled_control(dconf=+0.006,dpLDDT=+0.005)` |
| `HIC1` | `ID-3932` | `4` | `0.898` | `0.882` | `-0.066` | `-0.081` | `0.70` | `low_conf(conf=0.898,pLDDT=0.883); failed_shuffled_control(dconf=-0.066,dpLDDT=-0.081)` |
| `KLF10` | `ID-3807` | `3` | `0.962` | `0.974` | `+0.007` | `+0.003` | `0.50` | `failed_shuffled_control(dconf=+0.007,dpLDDT=+0.003)` |
| `KLF13` | `ID-0021` | `3` | `0.971` | `0.973` | `+0.030` | `+0.026` | `0.56` | `failed_shuffled_control(dconf=+0.030,dpLDDT=+0.026)` |
| `KLF13` | `ID-3813` | `3` | `0.976` | `0.981` | `+0.013` | `+0.009` | `0.77` | `failed_shuffled_control(dconf=+0.013,dpLDDT=+0.009)` |
| `OSR1` | `ID-3720` | `3` | `0.970` | `0.973` | `-0.007` | `-0.007` | `0.90` | `failed_shuffled_control(dconf=-0.007,dpLDDT=-0.007)` |
| `PRDM1` | `ID-0025` | `4` | `0.967` | `0.967` | `+0.004` | `+0.006` | `0.87` | `failed_shuffled_control(dconf=+0.004,dpLDDT=+0.006)` |
| `PRDM1` | `ID-3859` | `4` | `0.976` | `0.979` | `+0.006` | `+0.006` | `0.83` | `failed_shuffled_control(dconf=+0.006,dpLDDT=+0.006)` |
| `PRDM4` | `ID-0743` | `6` | `0.880` | `0.862` | `-0.054` | `-0.064` | `0.69` | `low_conf(conf=0.880,pLDDT=0.862); failed_shuffled_control(dconf=-0.054,dpLDDT=-0.064)` |
| `SP2` | `ID-3791` | `3` | `0.973` | `0.973` | `+0.041` | `+0.023` | `0.59` | `failed_shuffled_control(dconf=+0.040,dpLDDT=+0.023)` |
| `YY1` | `ID-3884` | `4` | `0.968` | `0.975` | `-0.004` | `-0.002` | `0.43` | `failed_shuffled_control(dconf=-0.004,dpLDDT=-0.002); off_motif_docking(grv_frac=0.43)` |
| `YY2` | `ID-0034` | `4` | `0.977` | `0.980` | `+0.009` | `+0.010` | `0.91` | `failed_shuffled_control(dconf=+0.009,dpLDDT=+0.010)` |
| `ZBTB12` | `ID-3917` | `4` | `0.870` | `0.857` | `+0.116` | `+0.144` | `0.71` | `low_conf(conf=0.870,pLDDT=0.857)` |
| `ZBTB14` | `ID-3913` | `5` | `0.955` | `0.955` | `+0.024` | `+0.029` | `0.81` | `failed_shuffled_control(dconf=+0.024,dpLDDT=+0.029)` |
| `ZBTB32` | `ID-3914` | `3` | `0.859` | `0.840` | `-0.082` | `-0.101` | `0.42` | `low_conf(conf=0.859,pLDDT=0.840); failed_shuffled_control(dconf=-0.082,dpLDDT=-0.101); off_motif_docking(grv_frac=0.42)` |
| `ZBTB37` | `ID-3931` | `3` | `0.966` | `0.967` | `+0.025` | `+0.031` | `0.47` | `failed_shuffled_control(dconf=+0.025,dpLDDT=+0.031); off_motif_docking(grv_frac=0.47)` |
| `ZBTB49` | `ID-0744` | `7` | `0.963` | `0.965` | `-0.006` | `-0.006` | `0.94` | `failed_shuffled_control(dconf=-0.006,dpLDDT=-0.006)` |
| `ZFP1` | `ID-3898` | `8` | `0.901` | `0.899` | `+0.008` | `+0.007` | `0.80` | `low_conf(conf=0.901,pLDDT=0.899); failed_shuffled_control(dconf=+0.008,dpLDDT=+0.007)` |
| `ZFP41` | `ID-3728` | `4` | `0.924` | `0.915` | `-0.022` | `-0.026` | `1.00` | `failed_shuffled_control(dconf=-0.022,dpLDDT=-0.026)` |
| `ZIC1` | `ID-3842` | `3` | `0.955` | `0.955` | `+0.001` | `-0.001` | `0.53` | `failed_shuffled_control(dconf=+0.001,dpLDDT=-0.000)` |
| `ZNF12` | `ID-3904` | `12` | `0.871` | `0.871` | `+0.048` | `+0.062` | `0.95` | `low_conf(conf=0.871,pLDDT=0.871)` |
| `ZNF140` | `ID-3897` | `10` | `0.000` | `0.000` | `+0.000` | `+0.000` | `0.00` | `oom_12gb_vram` |
| `ZNF174` | `ID-3765` | `3` | `0.952` | `0.958` | `-0.010` | `-0.006` | `0.62` | `failed_shuffled_control(dconf=-0.010,dpLDDT=-0.006)` |
| `ZNF177` | `ID-3906` | `7` | `0.854` | `0.837` | `-0.030` | `-0.038` | `0.96` | `low_conf(conf=0.854,pLDDT=0.837); failed_shuffled_control(dconf=-0.030,dpLDDT=-0.038)` |
| `ZNF23` | `ID-3902` | `12` | `0.771` | `0.741` | `-0.019` | `-0.030` | `0.95` | `low_conf(conf=0.771,pLDDT=0.741); failed_shuffled_control(dconf=-0.019,dpLDDT=-0.030)` |
| `ZNF232` | `ID-0745` | `5` | `0.875` | `0.881` | `+0.162` | `+0.218` | `0.68` | `low_conf(conf=0.875,pLDDT=0.881)` |
| `ZNF250` | `ID-3890` | `12` | `0.693` | `0.685` | `-0.020` | `-0.024` | `0.90` | `low_conf(conf=0.693,pLDDT=0.686); failed_shuffled_control(dconf=-0.020,dpLDDT=-0.024)` |
| `ZNF263` | `ID-3766` | `9` | `0.000` | `0.000` | `+0.000` | `+0.000` | `0.00` | `oom_12gb_vram` |
| `ZNF274` | `ID-3777` | `5` | `0.756` | `0.718` | `-0.189` | `-0.226` | `0.81` | `low_conf(conf=0.756,pLDDT=0.718); failed_shuffled_control(dconf=-0.189,dpLDDT=-0.226)` |
| `ZNF276` | `ID-3742` | `5` | `0.792` | `0.776` | `-0.086` | `-0.104` | `0.40` | `low_conf(conf=0.792,pLDDT=0.776); failed_shuffled_control(dconf=-0.086,dpLDDT=-0.104); off_motif_docking(grv_frac=0.40)` |
| `ZNF281` | `ID-3722` | `3` | `0.970` | `0.977` | `+0.012` | `+0.019` | `0.92` | `failed_shuffled_control(dconf=+0.012,dpLDDT=+0.019)` |
| `ZNF296` | `ID-3735` | `3` | `0.960` | `0.959` | `+0.002` | `+0.001` | `0.73` | `failed_shuffled_control(dconf=+0.002,dpLDDT=+0.001)` |
| `ZNF306` | `ID-0046` | `7` | `0.875` | `0.852` | `+0.021` | `+0.024` | `1.00` | `low_conf(conf=0.875,pLDDT=0.852); failed_shuffled_control(dconf=+0.021,dpLDDT=+0.024)` |
| `ZNF32` | `ID-3730` | `6` | `0.958` | `0.957` | `+0.004` | `+0.006` | `1.00` | `failed_shuffled_control(dconf=+0.004,dpLDDT=+0.006)` |
| `ZNF343` | `ID-3900` | `12` | `0.869` | `0.876` | `+0.139` | `+0.171` | `1.00` | `low_conf(conf=0.869,pLDDT=0.876)` |
| `ZNF345` | `ID-3734` | `12` | `0.850` | `0.836` | `+0.003` | `+0.002` | `1.00` | `low_conf(conf=0.850,pLDDT=0.836); failed_shuffled_control(dconf=+0.003,dpLDDT=+0.002)` |
| `ZNF384` | `ID-3731` | `8` | `0.854` | `0.832` | `-0.029` | `-0.036` | `0.86` | `low_conf(conf=0.854,pLDDT=0.832); failed_shuffled_control(dconf=-0.029,dpLDDT=-0.036)` |
| `ZNF396` | `ID-3771` | `3` | `0.915` | `0.910` | `-0.055` | `-0.062` | `0.55` | `failed_shuffled_control(dconf=-0.055,dpLDDT=-0.062)` |
| `ZNF454` | `ID-3888` | `12` | `0.631` | `0.624` | `-0.115` | `-0.095` | `1.00` | `low_conf(conf=0.631,pLDDT=0.624); failed_shuffled_control(dconf=-0.115,dpLDDT=-0.095)` |
| `ZNF454` | `ID-3889` | `12` | `0.677` | `0.668` | `-0.038` | `-0.010` | `1.00` | `low_conf(conf=0.677,pLDDT=0.668); failed_shuffled_control(dconf=-0.038,dpLDDT=-0.010)` |
| `ZNF460` | `ID-3911` | `11` | `0.000` | `0.000` | `+0.000` | `+0.000` | `0.00` | `oom_12gb_vram` |
| `ZNF501` | `ID-3743` | `9` | `0.914` | `0.909` | `+0.041` | `+0.050` | `1.00` | `failed_shuffled_control(dconf=+0.041,dpLDDT=+0.050)` |
| `ZNF524` | `ID-0048` | `4` | `0.930` | `0.927` | `-0.014` | `-0.012` | `1.00` | `failed_shuffled_control(dconf=-0.014,dpLDDT=-0.012)` |
| `ZNF524` | `ID-0049` | `4` | `0.957` | `0.960` | `+0.000` | `+0.004` | `0.86` | `failed_shuffled_control(dconf=+0.000,dpLDDT=+0.004)` |
| `ZNF580` | `ID-3715` | `3` | `0.857` | `0.850` | `-0.051` | `-0.059` | `0.44` | `low_conf(conf=0.857,pLDDT=0.850); failed_shuffled_control(dconf=-0.051,dpLDDT=-0.059); off_motif_docking(grv_frac=0.44)` |
| `ZNF580` | `ID-3716` | `3` | `0.919` | `0.912` | `+0.018` | `+0.019` | `0.42` | `failed_shuffled_control(dconf=+0.018,dpLDDT=+0.019); off_motif_docking(grv_frac=0.42)` |
| `ZNF580` | `ID-3717` | `3` | `0.913` | `0.905` | `+0.104` | `+0.110` | `0.35` | `off_motif_docking(grv_frac=0.35)` |
| `ZNF660` | `ID-3748` | `10` | `0.000` | `0.000` | `+0.000` | `+0.000` | `0.00` | `oom_12gb_vram` |
| `ZNF713` | `ID-0748` | `5` | `0.835` | `0.804` | `-0.002` | `-0.011` | `0.82` | `low_conf(conf=0.835,pLDDT=0.804); failed_shuffled_control(dconf=-0.002,dpLDDT=-0.011)` |
| `ZNF713` | `ID-3895` | `5` | `0.904` | `0.893` | `-0.035` | `-0.044` | `0.79` | `low_conf(conf=0.904,pLDDT=0.893); failed_shuffled_control(dconf=-0.035,dpLDDT=-0.044)` |
| `ZNF740` | `ID-0050` | `2` | `0.962` | `0.962` | `-0.010` | `-0.013` | `0.80` | `failed_shuffled_control(dconf=-0.010,dpLDDT=-0.013)` |
| `ZNF784` | `ID-3745` | `3` | `0.913` | `0.903` | `+0.025` | `+0.032` | `0.55` | `failed_shuffled_control(dconf=+0.025,dpLDDT=+0.032)` |
| `ZNF787` | `ID-3746` | `5` | `0.822` | `0.819` | `-0.138` | `-0.146` | `0.90` | `low_conf(conf=0.822,pLDDT=0.819); failed_shuffled_control(dconf=-0.138,dpLDDT=-0.146)` |
| `ZNF821` | `ID-3751` | `2` | `0.803` | `0.769` | `-0.096` | `-0.114` | `0.20` | `low_conf(conf=0.803,pLDDT=0.769); failed_shuffled_control(dconf=-0.095,dpLDDT=-0.114); off_motif_docking(grv_frac=0.20)` |
| `ZSCAN1` | `ID-3756` | `3` | `0.663` | `0.625` | `+0.003` | `+0.019` | `0.23` | `low_conf(conf=0.663,pLDDT=0.625); failed_shuffled_control(dconf=+0.003,dpLDDT=+0.019); off_motif_docking(grv_frac=0.24)` |
| `ZSCAN29` | `ID-3773` | `6` | `0.721` | `0.707` | `-0.044` | `-0.018` | `0.75` | `low_conf(conf=0.720,pLDDT=0.707); failed_shuffled_control(dconf=-0.044,dpLDDT=-0.018)` |
| `ZSCAN31` | `ID-3770` | `6` | `0.918` | `0.911` | `+0.012` | `+0.013` | `0.95` | `failed_shuffled_control(dconf=+0.012,dpLDDT=+0.013)` |

## Flagged POU + T-box CAP-SELEX Composite Dimers (Ternary Boltz-2 Co-Folding)

| Dimer | Motif ID | `conf_true` | `pLDDT_true` | `ipTM_true` | `Δconf` vs shuf | DNA Bend (°) | `axis_rms (Å)` | Clashes `<2.5Å` | PPI `<4.5Å` | POU/TBX DNA Contacts | Resolved? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `POU2F1_EOMES` | `ID-1026` | `0.918` | `0.909` | `0.954` | `+0.003` | `13.4` | `3.09` | `2` | `64` | `123 / 90` | `NO` |
| `POU2F1_TBX21` | `ID-1036` | `0.786` | `0.791` | `0.768` | `-0.077` | `15.7` | `3.92` | `1` | `49` | `121 / 92` | `NO` |
| `POU2F1_TBX21` | `ID-1037` | `0.884` | `0.867` | `0.949` | `+0.089` | `17.7` | `3.20` | `0` | `16` | `136 / 91` | `YES` |
| `POU4F1_TBX21` | `ID-2367` | `0.911` | `0.904` | `0.941` | `+0.046` | `13.1` | `3.19` | `0` | `30` | `102 / 84` | `YES` |
| `POU2F2_TBX21` | `ID-2740` | `0.934` | `0.928` | `0.957` | `+0.200` | `8.8` | `3.71` | `0` | `0` | `127 / 74` | `YES` |
