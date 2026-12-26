# GPU CLI Thread Handoff — `jutaipal/TFin3D` (`pfmc2-footprint`)

## 1. Repository & Branch State
- **Repo / Branch:** `jutaipal/TFin3D`, branch `pfmc2-footprint` (do **not** modify `main`, which stays at `3afc7bb`).
- **Verified baseline before handoff:**
  - `44/44` unit tests pass (`42` ok, `2` optional skips, zero warnings):
    ```bash
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m unittest discover -s pfmc2 -p "test_*.py" -v
    ```
  - Validated `pfmc2/atlas_v03/`: **`468` `.pfmc2` v0.3 files across `135` unique human TFs** (`0` validation errors; includes `body_sec6` provenance + optional Row 26 support and standalone CLI `pfmc2/scan_cooccupancy.py`).
  - Real human lentiMPRA CPU pilot (`Agarwal et al., Nature 2025`, `HepG2` & `K562`, `rev == 0`, stripped `200 bp` CREs, chromosome-disjoint `fold 10` `N_test = 4,000`, `K = 36` TFs, 3 seeds):
    - `pwm_boltz_v03_anchored` (`3,359` params) wins `#1` across all `6/6` `(cell, N ∈ {500, 2000, 5000})` regimes (`0.5927` HepG2 / `0.6071` K562 at `N = 5,000`, vs `0.5200` / `0.5834` for `denovo_res_cnn` with `62,833` params).
    - Controlled `N = 5,000` ablation (`lentimpra_pilot/ablation_results.md`): `pwm_boltz_v03_anchored` beats `pwm_additive_anchored` on **`6/6` seeds** by **`+0.0088`** (HepG2) and **`+0.0083`** (K562), splitting ~50/50 between generic Boltzmann competition (`+0.0049` / `+0.0041`) and **true TF-specific `.pfmc2` v0.3 geometry** (`+0.0039` / `+0.0042` over `pwm_boltz_shuffled_3d_anchored`, `5/6` seeds).
    - `O(R·L)` RC-invariant `pair_coop_rank=4` (`torch_footprint.py`) is implemented and unit-tested (`< 1e-12` RC invariance), but underperforms slightly at `N = 5,000` (`-0.0054` HepG2, `-0.0017` K562) because `+296` pair params are underdetermined on 5k random genomic CREs — ready to test at full GPU scale (`~98k–157k` CREs).

---

## 2. Priority GPU Track A — Tier-4 Boltz-2 C2H2 ZF & Composite Heterodimer Atlas (~25 min on 1 GPU)

Fills our largest remaining structural coverage blind spot (`88` unmodeled human C2H2 zinc fingers -> jumps human TF coverage from `135` to `~200+` TFs) plus `5` flagged `POU + T-box` CAP-SELEX DNA-bending composite heterodimers.

1. **Prerequisites:** `boltz` (`2.2.1+`) with GPU CUDA PyTorch and MSA/CCD cache.
2. **Note on `.pfmc2_cache`:** Local download caches are not committed to git. Either reuse an existing catalogue cache or run `batch_tier4_boltz2.py` with a fresh `--cache` directory (downloads only the needed UniProt/HT-SELEX metadata).
3. **Commands (from `pfmc2/`):**
   ```bash
   # Verify dry-run manifest & regenerate all 176 YAMLs (88 true + 88 shuffled-DNA controls + Zn2+)
   python3 batch_tier4_boltz2.py --cache .tier4_cache --out tier4_boltz2_batch --dry-run

   # Run GPU co-folding (single GPU ~22 min, or shard across GPUs with --shard i/N)
   python3 batch_tier4_boltz2.py --cache .tier4_cache --out tier4_boltz2_batch --accelerator gpu
   ```
4. **Acceptance gates (already enforced by `evaluate_tier4_gates`):**
   - `complex_pLDDT >= 0.90` AND `confidence_score >= 0.90`
   - Shuffled-DNA specificity delta: `(conf_true - conf_shuf >= +0.05)` OR `(pLDDT_true - pLDDT_shuf >= +0.05)`
   - `>= 50%` of motif columns contacting Major/Minor groove base atoms (`<= 4.5 Å`)
   - Strict Tier-4 provenance: `evidence_flag = 4`, `com_scope_flag = 1`, all 12 experimental contact rows `ND`, plus Row 26 `body_sec6`.
5. **Promote passing Tier-4 `.pfmc2` files** into `pfmc2/atlas_v03/tier4/`, validate all files with `audit_tiered_atlas.py`, and also add missing key erythroid Tier-1 monomers **`GATA1`** and **`TAL1`** (relevant to K562 Top-5% active enhancers).

---

## 3. Priority GPU Track B — Full-Scale Human lentiMPRA Benchmark (`Agarwal et al. 2025`, HepG2 & K562)

Test the core `AGENTS.md` hypothesis across the **full sample-efficiency curve (`N = 500 → 2,000 → 5,000 → 20,000 → full ~98k / 157k`)** with full atlas coverage (`K = 135+` TFs, or `200+` after Track A):

1. **Download raw datasets (DO NOT commit raw TSVs):**
   - `HepG2_averaged.tsv` (`122,926` unique `rev == 0`) & `K562_averaged.tsv` (`196,664` unique `rev == 0`) from `https://github.com/autosome-ru/human_legnet`.
   - **Mandatory leakage controls (preserve from `benchmark_lentimpra.py`):**
     - Filter strictly to `rev == 0` (eliminates RC duplicates).
     - Strip constant 15-bp 5'/3' vector adaptors (`seq[15:215]`, removing the ETS-like `CCGGAT` vector motif!).
     - Use exact pre-assigned chromosome-disjoint folds (`Train ⊆ folds 1..8`, `Val = fold 9`, `Test = fold 10` — evaluate on the full `fold 10` test sets `12,298` HepG2 / `19,670` K562 on GPU!).
2. **Models to compare (add CUDA `.to(device)` to `benchmark_lentimpra.py` / `benchmark_lentimpra_ablation.py`):**
   - `pwm_additive` (frozen PWMs, additive)
   - `pwm_additive_anchored` (prior-anchored fine-tuned PWMs, zero 3D layer — **critical control!**)
   - `pwm_boltz_shuffled_3d_anchored` (permuted 3D footprints — isolates generic spatial competition)
   - `pwm_boltz_v03_anchored` (true `.pfmc2` v0.3 footprints + opp-BB clamping + optional outer-shell electrostatics `init_charge_kernels`)
   - `pwm_boltz_v03_paircoop_anchored` (`pair_coop_rank ∈ {4, 8}` — test whether full `~100k` data unlocks genuine positive pair-specific 3D synergy where `N = 5,000` overfit!)
   - **Hybrid residual architecture (high-upside experiment):** `PFMC2 v0.3 Boltzmann` prior branch + compact de novo residual CNN branch (`DeNovoResCNN` / `LegNet`) to combine low-`N` sample efficiency with full-`N` de novo expressiveness.
   - Strong de novo baselines: `DeNovoResCNN` AND full published `HumanLegNet` architecture (`autosome-ru/human_legnet`).
3. **Diagnostic subset evaluation (high scientific value):**
   - In addition to overall `fold 10` Pearson `r`, Spearman `ρ`, `R²`, Top-5% active-enhancer RMSE, and CatErr `> 1`, stratify `fold 10` CREs into **close-spaced multi-TFBS enhancers** (`>= 2` strong hits within `<= 12 bp`, where 3D steric/opposite-side rules actually fire!) vs **widely spaced enhancers** (`> 12 bp`) to measure the exact 3D gain where physical interactions occur.

---

## 4. Scientific & Provenance Rules to Preserve
- Keep `main` untouched; commit code, exact seeds, raw JSON metrics, negative findings, and Markdown reports incrementally to `pfmc2-footprint` (or a child branch off `pfmc2-footprint`).
- Record verbatim user prompts in `pfmc2/PROMPTS.md`.
- Preserve native PyTorch execution and verify GAME-style Native vs Local HTTP numerical equivalence (`max |diff| < 1e-5`) on the final GPU checkpoint via `pfmc2/game_adapter.py`.
- Re-run `python3 -m unittest discover -s pfmc2 -p "test_*.py" -v` before every push.
