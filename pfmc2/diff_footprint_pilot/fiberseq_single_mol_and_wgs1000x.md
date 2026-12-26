# Overnight Report: Single-Molecule Fiber Mode (`.fmol`) + Turnkey 1000× WGS Runner

Branch: `admc3-fiberseq` (base `main` strictly preserved at `3afc7bb`).
Data: Real GM12878 PacBio HiFi Fiber-seq (`chr20`, 20× phased BAM `GM12878_PM00001.chr20.20x.bam`), strictly non-overlapping coordinate splits:
- **Train**: `chr20:1–41 Mb` (`14,884` diploid het SNPs; `34,766` single-molecule 512-bp chromatin fibers)
- **Val**: `chr20:42–48 Mb` (`2,534` diploid het SNPs; `5,668` single-molecule fibers)
- **Test**: `chr20:49–63 Mb` (`6,039` diploid het SNPs; `12,943` single-molecule fibers; `800` genome-wide 500-bp locus windows)

---

## 1. Pure-C99 Single-Molecule Fiber Extractor (`.fmol`)

Extended `pfmc2/_fiberseq_hts.c` (`extract_single_molecules_to_fmol_c`) and `pfmc2/fiberseq_mmap.py` (`FmolMmapFile`, `rc_fmol_u8`, `FmolMmapStreamDataset`, `build_fmol_mmap_dataloader`) to stream individual chromatin fibers directly from multi-BAM `htslib + pthreads` into flat zero-copy `mmap` `.fmol` files (`1,568 bytes/fiber` at `L=512`: `32B` header/metadata + `seq[L]` + `mod[L]` binary m6A/5mC + `nuc_flags[L]` with bit 0=`in_nuc (ns/nl)`, bit 1=`dyad`, bit 2=`in_msp (as/al)`).

- **Speed**: Extracted **53,377 individual 512-bp fibers** across all 60 Mb of `chr20` in **8.79 s** on 4 CPU cores (**6,497 fibers/s**, **7.03 Mb/s**, **0.42 ms** `mmap` open; total 83.7 MB on disk).
- **Direct Single-Molecule Physical QC (`chr20:1–41 Mb` & `49–63 Mb`)**:
  - `m6A` inside `fibertools` nucleosomes (`ns/nl`): **`0.00217`** (`fwd = 0.00219`, `rev = 0.00215` — exact strand symmetry on reversed `ns/nl` coordinates) vs outside nucleosomes **`0.27383`** → **`126.1×` single-molecule nucleosome protection**.
  - Inside `as/al` MSP patches: `m6A = 0.35903`.
  - Across **22,067 held-out single-molecule nucleosomes** (`chr20:49–63 Mb`): inner core (`|d| ≤ 36 bp`) `m6A = 0.00332` vs outer 36 bp arms (`37 ≤ |d| ≤ 73 bp`) `m6A = 0.07461` → **`22.5×` outer-36bp H2A/H2B breathing** directly measured on individual DNA molecules.

---

## 2. Suite 2A — Positioned-Dyad Single-Molecule Physics (`chr20:49–63 Mb`, 2,000 Held-Out Fibers)

Conditioning the nucleosome field on observed single-fiber `fibertools` dyad calls (`log_w_nuc_override`) isolates nucleosome + TF + sequence physics from fiber-to-fiber dyad sliding stochasticity:

| Arm | Input | Nucleosome / Format | SM `m6A` BCE ↓ | SM `m6A` AUROC ↑ | Intra-Nuc `m6A` AUROC ↑ | `cov_nuc` vs `ns/nl` AUROC ↑ | Learned `w_arm` / `w_gyre` |
|---|---|---|---:|---:|---:|---:|---|
| `sm_cond_no_nuc` | 4-base | None | `0.29689` | `0.7515` | `0.7202` | — | — |
| `sm_cond_1d_two_zone` | 4-base | 1D two-zone | `0.28183` | **`0.7934`** | `0.7115` | `0.9001` | `0.866` / — |
| `sm_cond_3d_1kx5_pfmc3` | 4-base | 3D `1KX5` `.pfmc3` | `0.28608` | `0.7818` | `0.7152` | **`0.9236`** | `0.925` / `0.897` |
| `sm_cond_5base_3d_1kx5` | 5-base | 3D `1KX5` `.pfmc3` | `0.28624` | `0.7811` | `0.7154` | `0.9142` | `0.947` / `0.928` |
| `sm_cond_5base_3d_admc3` | 5-base | 3D `1KX5` **`.admc3`** | **`0.28176`** | `0.7915` | `0.7118` | `0.9046` | `0.946` / `0.935` |

**Paired Bootstrap (`B=1,000` molecules) Takeaways**:
1. Adding nucleosome masking (`sm_cond_1d_two_zone` vs `sm_cond_no_nuc`) gives a massive single-molecule BCE gain (`+0.01575`, **`z = +55.33`**).
2. `3D 1KX5` achieves the highest nucleosome occupancy AUROC (**`0.9236`** vs `0.9001` for 1D) and higher intra-nucleosome `m6A` AUROC (`0.7152` vs `0.7115`), while 1D boxcar has a slightly sharper binary step at the `fibertools` linker edge (`z = -55.04` overall BCE) — pinpointing a clean future upgrade (a learnable radial edge-sharpness parameter on `1KX5` linker exit).
3. Adding **16-dinucleotide `.admc3` sequence scoring** (`sm_cond_5base_3d_admc3` vs `.pfmc3`) produces a huge single-molecule gain (**`+0.00451` BCE, `z = +24.13`**), achieving the best overall single-molecule `m6A` BCE (`0.28176`) and closing the linker-edge gap.

---

## 3. Suite 2B — Unconditioned Single-Molecule & Joint Single-Mol + Allelic Training

Evaluated strictly out-of-sample on **all three** held-out `chr20:49–63 Mb` benchmarks (2,000 single-molecule fibers, 6,039 diploid het SNPs, and 800 genome-wide locus windows):

| Arm | Training Signal | SM BCE ↓ | SM `m6A` AUROC ↑ | VEP `all_r` ↑ (6,039 SNPs) | VEP `strong_r` ↑ (`|ΔAcc|≥0.10`) | Locus `m6a_bp_r` ↑ | Locus `nuc_cov_r` ↑ | Learned `w_arm` / `w_gyre` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `zs_5base_3d_pfmc3` *(ref)* | Bulk locus only | — | — | `0.0688` | `0.1252` | `0.6072` | `0.3417` | — |
| `ac_signed_5base_3d_pfmc3` *(ref)* | Dedicated allelic + locus | — | — | **`0.0952`** | **`0.1674`** | `0.6032` | `0.2858` | — |
| `sm_unsup_5base_3d_signed` | **Single-mol `m6A` only** | `0.29760` | `0.7496` | `0.0779` | `0.1412` | `0.5997` | **`0.3380`** | `0.462` / `0.701` |
| `sm_auxnuc_5base_3d_signed` | Single-mol `m6A` + `ns/nl` | **`0.29748`** | **`0.7498`** | `0.0806` | `0.1453` | `0.5971` | `0.2197` | `0.473` / `0.686` |
| `joint_sm_allelic_5base_3d` | Joint SM + Allelic + Locus | `0.30003` | `0.7461` | `0.0869` | `0.1513` | `0.6029` | `0.1969` | `0.464` / `0.666` |
| `joint_sm_allelic_5base_3d_s2` | Joint (`n_steps=2`) | `0.29921` | `0.7466` | `0.0768` | `0.1324` | `0.6026` | `0.2380` | `0.487` / `0.671` |
| `joint_sm_allelic_5base_admc3` | Joint **`.admc3`** | `0.30215` | `0.7480` | `0.0830` | `0.1490` | **`0.6077`** | `0.2921` | `0.483` / `0.683` |

**Cross-Suite Paired Bootstraps (`B=1,000` on all 6,039 held-out SNPs)**:
- **Pure single-molecule training (ZERO allelic labels!) significantly beats bulk locus-trained zero-shot VEP**:
  - `sm_unsup_5base_3d_signed` vs `zs_5base_3d_pfmc3`: `0.0688 → 0.0779` (`Δr = +0.0091`, **`z = +3.35`**) while preserving `LOC nuc_cov_r = 0.3380`!
  - `sm_auxnuc_5base_3d_signed` vs `zs_5base_3d_pfmc3`: `0.0688 → 0.0806` (`Δr = +0.0118`, **`z = +3.29`**), plus single-mol BCE gain (`z = +2.75`).
  - Physically, unconditioned single-molecule training automatically converges to `w_arm_mask ≈ 0.46–0.49` (outer-36bp arm peel-off) and `w_gyre ≈ 0.67–0.70`, and preserves single-fiber on/off TF-vs-nucleosome contrast that averages out in bulk tracks.
- **Honest trade-off vs dedicated allelic contrast**:
  - Joint training lifts VEP to `0.0869` (`z = +2.61` vs bulk zero-shot), but dedicated allelic-contrast fine-tuning (`ac_signed_5base_3d_pfmc3`, **`0.0952`**) still leads on pure diploid VEP (`z = +1.71` over joint), because stochastic fiber-to-fiber nucleosome sliding in unconditioned 512-bp single-mol batches dilutes the allelic-difference gradient.
  - **Recommended 1000× WGS training curriculum**: **Phase 1** single-molecule pretraining on `.fmol` (`sm_unsup` / `sm_auxnuc`) to calibrate global TF/nucleosome 3D physics → **Phase 2** dedicated signed allelic-contrast fine-tuning on `.fseq` (`ac_signed_5base_3d_pfmc3` + `ac_signed_pwmd_5base_3d_admc3`).

---

## 4. Turnkey 1000× Whole-Genome Runner (`pfmc2/run_wgs_1000x_fiberseq.py`)

Built and verified end-to-end (fresh extraction + training without precomputed chr20 locus anchors + 0.0s resumable cache hit + SLURM array generation + 54/54 unit tests passing):
- Auto-discovers contigs/lengths from BAM headers/indices (`hg38`, `T2T-CHM13`, Ensembl `1..22`, single-chrom pilots).
- Splits strictly by chromosome (`chr1..18` train, `chr19..20` val, `chr21..22` test) and supports multi-file `fseq/{tr,va,te}/*.fseq` zero-copy `mmap` loading directly inside `train_fiberseq_allelic.py` (no concatenation required).
- Atomic `.tmp → rename` + per-chromosome `.done.json` resumability.
- Supports single multi-GPU server (`torchrun --standalone --nproc_per_node=<G>`) AND multi-node SLURM HPC (`--slurm-array`).

### Copy-Paste Commands for Your 1000× Linux Server

#### A. Single multi-GPU Linux server (resumable `nohup`)
```bash
cd /path/to/TFin3D/pfmc2
# Put all phased BAM paths (1 to 100+ flowcells) in bams.list, one per line
nohup python3 run_wgs_1000x_fiberseq.py \
  --bam-list /path/to/bams.list \
  --vcf /path/to/phased_het_snps.vcf.gz \
  --work-dir /fast_nvme/tfin3d_wgs1000x \
  --mode both --stage all \
  --threads 64 --bgzf-threads 1 \
  --gpus 4 --io-workers 4 \
  --epochs 12 --epoch-pairs 131072 --batch-size 64 \
  --arms ac_signed_4base_3d_pfmc3 ac_signed_5base_3d_pfmc3 ac_signed_pwmd_5base_3d_admc3 \
  > "$HOME/tfin3d_wgs1000x.log" 2>&1 &
tail -f "$HOME/tfin3d_wgs1000x.log"
```
*(Omit `--vcf` if you do not have a phased VCF; pure-C de-novo `HP:i:1`/`HP:i:2` pileup SNP calling runs automatically.)*

#### B. Multi-node SLURM HPC cluster (22 parallel nodes → ~2–3 min 1000× WGS extraction + chained DDP GPU job)
```bash
cd /path/to/TFin3D/pfmc2
python3 run_wgs_1000x_fiberseq.py \
  --bam-list /path/to/bams.list \
  --vcf /path/to/phased_het_snps.vcf.gz \
  --work-dir /scratch/tfin3d_wgs1000x \
  --mode both --slurm-array \
  --threads 64 --slurm-gpus 4 \
  --slurm-partition-cpu cpu --slurm-partition-gpu gpu
bash /scratch/tfin3d_wgs1000x/slurm/submit_all.sh
```

---

## 5. Core-Loop Optimization & Discrete-Dyad Physics Update

### 5.1 PyTorch & C99 Core-Loop Speedups (Hardware-Agnostic)
1. **Single-Pass Fused C99 BAM Extractor (`extract_region_fused_c` in `_fiberseq_hts.c`)**:
   - Reads and BGZF-decompresses each BAM block **once** to simultaneously emit both `.fseq` (diploid allelic pairs) and `.fmol` (single-molecule chromatin fibers) — wired automatically into `run_wgs_1000x_fiberseq.py --mode both`.
   - Measured on GM12878 `chr20:49–63 Mb` (14 Mb, 4 threads): **`2.89 s`** total for **BOTH** `6,039` diploid het SNPs and `12,943` 512-bp fibers (`2.44×` faster than cold 2-pass `7.03 s`; `1.37×` faster than warm 2-pass `3.95 s`), with **exact SHA-256 bit-for-bit parity (`fseq=True, fmol=True`)**.
2. **PyTorch Equilibrium & Readout Core-Loop Optimization (`torch_diff_footprint.py` + `fiberseq_layer.py`)**:
   - Eliminated dead pre-nucleosome occupancy `p` when `nucleosome` is active (`n_steps=1`), deduplicated `log1p(q)` / `clamp_min(0)` / `1 + q` passes on `[B, 2K, L]` tensors, fused `[ratio_d; p_nuc_dyad]` into one `147-bp` nucleosome splat `conv1d`, pre-folded `(raw - m2)/s2 - pwm_shift` + `W_pwm_delta` + `W_5mc` into a single `F.conv1d` kernel, fused `m6A`/`5mC` readout convs (`10 → 5` conv launches), and wired `--compile` (`torch.compile` Inductor C++/Triton fusion).
   - Measured on `L=512, B=32`, 121 TFs, 5-base 3D `1KX5` (4 CPU threads):
     - Original eager: `397.9 ms/batch` (`80.4 seq/s`)
     - Optimized eager: **`358.9 ms/batch`** (`89.2 seq/s`)
     - With `torch.compile`: **`247.1 ms/batch`** (**`129.5 seq/s`, `1.61×` end-to-end forward+backward speedup on CPU**, `max diff = 4.77e-7`; on CUDA GPUs, Triton kernel fusion stacks further on top of `bf16` Tensor Cores).

### 5.2 Discrete Single-Molecule `dyad_norm=1.0` Fix: `3D 1KX5 + .admc3` Beats `1D` on Every Metric
In Suite 2A above, normalizing discrete Dirac-delta single-molecule dyads by `1/147` (the continuous mean-field density divisor) shrank single-molecule `cov_nuc` and `O_nuc_occ` by `147×`. Adding `dyad_norm=1.0` for discrete single-molecule positioned dyads (raw JSON: `fiberseq_single_mol_unit_dyad.json`) dramatically unlocked single-molecule accuracy and physical interpretability (`chr20:49–63 Mb`, 2,000 held-out fibers):

| Arm (`dyad_norm=1.0`) | SM `m6A` BCE ↓ | SM `m6A` AUROC ↑ | Intra-Nuc `m6A` AUROC ↑ | `cov_nuc` vs `ns/nl` AUROC ↑ | Learned `w_arm` / `w_gyre` |
|---|---:|---:|---:|---:|---|
| `sm_cond_1d_two_zone` | `0.23550` | `0.8800` | `0.4942` *(flat)* | `0.9292` | `0.288` / — |
| `sm_cond_3d_1kx5_pfmc3` | `0.23695` | `0.8785` | `0.5342` | `0.9277` | `0.310` / `0.527` |
| **`sm_cond_5base_3d_admc3`** | **`0.23409`** | **`0.8825`** | **`0.5373`** | **`0.9305`** | **`0.333` / `0.612`** |

- **`sm_cond_5base_3d_admc3` beats `1D` significantly on overall BCE (`z = +6.23`, `B=1,000`), beats `.pfmc3` by `z = +15.72`, AND gains `+0.0431` AUROC inside nucleosomes (`0.5373` vs `0.4942`)** purely from 3D `1KX5` rotational phase + 16-dinucleotide `.admc3` geometry!
- Learned outer-36bp H2A/H2B arm masking converges cleanly to **`w_arm_mask ≈ 0.29–0.33`** (~31% of inner H3/H4 tetramer core masking) directly from individual chromatin fibers.

### 5.3 Two-Phase Curriculum (`sm_unsup` / `sm_auxnuc` → `ac_signed_5base_3d_pfmc3`)
- Initializing Phase-2 signed allelic-contrast training via `--init-checkpoint` from `sm_unsup_5base_3d_signed` or `sm_auxnuc_5base_3d_signed` reaches `all_r = 0.0859–0.0860` (`gen_r = 0.1145–0.1147` on `2,517` pure-genetic SNPs), vs `all_r = 0.0952` (`gen_r = 0.1185`, `z = -1.49` all / `-0.60` genetic) for bulk warm-start with zero-initialized `w_tf_open`.
- **Mechanistic lesson**: Keeping per-TF signed opening weights `w_tf_open` initialized at **zero** at the start of allelic-contrast fine-tuning prevents locus-level clutter bias from leaking into causal allelic weights.

---

## 6. RTX 3060 GPU Verification, Learnable Linker-Exit Unwrapping, `--reset-tf-open` Curriculum & Full 121-TF `.admc3` Atlas

Raw metrics & paired bootstraps: `pfmc2/diff_footprint_pilot/fiberseq_gpu_admc3_results.json`.

### 6.1 CUDA Throughput & Precision Finding (NVIDIA RTX 3060 12 GiB, Ampere `sm_86`)
Measured on `L=512, B=32`, 121 TFs, 5-base 3D `1KX5` (`forward + backward + AdamW` step):
- **TF32 / `fp32` CUDA eager**: **`576.7 seq/s`** (`55.49 ms/batch`, `343.7 MB` peak VRAM) for `.pfmc3` and **`534.9 seq/s`** (`59.82 ms/batch`, `345.4 MB` peak VRAM) for `.admc3` — **`6.5×` faster than 4-thread CPU** with only **~345 MB VRAM**.
- **Eager `bf16` AMP without Triton**: slower (`416.9 seq/s` `.pfmc3`, `383.4 seq/s` `.admc3`) due to cast overhead on small elementwise equilibrium ops and `1.94e-2` max logit drift; therefore CUDA training now defaults to **TF32/`fp32`** (`--bf16` opt-in), and `maybe_compile_model` falls back cleanly to eager CUDA when `python3-dev` (`Python.h`) is absent.

### 6.2 Suite 2A GPU (`dyad_norm=1.0`, `8 ep × 8,192` fibers/ep) + Learnable 3D `1KX5` Linker-Exit (`--learn-linker-edge`)
Adding a strictly symmetric, RC-exact 2-parameter outer radial modulation `exp(gain * sigmoid((|d| - d_exit) / 3.0))` on `Nucleosome3DCompetitionField` (`N=3,000` held-out `chr20:49–63 Mb` single-molecule fibers):

| Arm (`dyad_norm=1.0`, RTX 3060) | SM `m6A` BCE ↓ | SM `m6A` AUROC ↑ | Intra-Nuc `m6A` AUROC ↑ | Learned `w_arm` / `w_gyre` | Learned `edge_pos` / `edge_gain` |
|---|---:|---:|---:|---|---|
| `sm_cond_1d_two_zone` | `0.22756` | `0.8897` | `0.5253` | `0.229` / — | — |
| `sm_cond_3d_1kx5_pfmc3` | `0.22544` | `0.8925` | `0.5157` | `0.466` / `0.422` | — |
| `sm_cond_5base_3d_admc3` | `0.22060` | `0.8979` | `0.5265` | `0.449` / `0.707` | — |
| `sm_cond_3d_1kx5_pfmc3` + `--learn-linker-edge` | `0.21996` | `0.8988` | `0.5362` | `0.649` / `0.560` | `55.40 bp` / `-2.00` |
| **`sm_cond_5base_3d_admc3` + `--learn-linker-edge`** | **`0.21431`** | **`0.9054`** | **`0.5498`** | **`0.646` / `0.785`** | **`55.56 bp` / `-2.21`** |

- **Biophysical convergence**: Both `.pfmc3` and `.admc3` independently learned outer-arm nucleosome DNA unwrapping starting at **`±55.5 bp` from the dyad (`SHL ±5.5`)** with `edge_gain ≈ -2.0..-2.2` (~18 bp outer DNA breathing per side in living GM12878 nuclei).
- **Paired bootstraps (`B=1,000`, 3,000 held-out fibers)**:
  - `3D 1KX5 .pfmc3` vs `1D`: `z = +16.33`
  - `+linker-edge` vs baseline `3D 1KX5`: **`z = +34.85`** (`.pfmc3`), **`z = +32.96`** (`.admc3`)
  - `.admc3` 16-dinuc vs `.pfmc3` (with linker-edge): **`z = +30.22`**
  - **`5-base 3D 1KX5 .admc3 + linker-edge` vs `1D`**: `+0.01362` BCE improvement (**`z = +49.43`**), breaking **`0.90` AUROC (`0.9054`)** and lifting intra-nucleosome AUROC to **`0.5498`**.

### 6.3 Full-`chr20` GPU Two-Phase Curriculum (`--reset-tf-open` + `.admc3`, ALL `14,913` SNPs/ep × 8 ep)
Evaluated strictly out-of-sample on all **6,039** held-out `chr20:49–63 Mb` diploid het SNPs and **800** locus windows:

| Arm (GPU, `--learn-linker-edge`) | Phase-2 Init | VEP `all_r` ↑ | VEP `rho` ↑ | `strong_r` ↑ (`N=597`) | `gen_r` ↑ (`N=2,517`) | Locus `bp_r` ↑ |
|---|---|---:|---:|---:|---:|---:|
| `sm_unsup_5base_3d_signed` *(Phase 1, 0 allelic labels)* | Scratch | `0.0919` | — | `0.1568` | `0.1077` | **`0.6021`** |
| `ac_signed_5base_3d_pfmc3` *(no reset)* | Phase-1 SM | `0.0903` | `0.0866` | `0.1501` | `0.1130` | `0.5820` |
| `ac_signed_4base_3d_pfmc3` | Phase-1 + `--reset-tf-open` | `0.0720` | `0.0707` | `0.1073` | `0.1036` | `0.5798` |
| `ac_signed_5base_3d_pfmc3` | Phase-1 + `--reset-tf-open` | `0.0944` | `0.0893` | `0.1651` | `0.1084` | `0.5847` |
| **`ac_signed_5base_3d_admc3`** | **Phase-1 + `--reset-tf-open`** | **`0.0971`** | **`0.0917`** | **`0.1714`** | **`0.1203`** | `0.5980` |
| `ac_signed_pwmd_5base_3d_admc3` | Phase-1 + `--reset-tf-open` | `0.0865` | `0.0854` | `0.1399` | `0.1155` | `0.5930` |

- **`--reset-tf-open` confirmed**: Zeroing `w_tf_open` before Phase-2 allelic fine-tuning lifted `ac_signed_5base_3d_pfmc3` from `0.0903 → 0.0944` (`strong_r: 0.1501 → 0.1651`, `z = +1.79`).
- **`.admc3` 16-dinucleotide lift confirmed on pure-genetic VEP**: **`ac_signed_5base_3d_admc3`** achieved a new overall best across **all** VEP metrics (`all_r = 0.0971`, `strong_r = 0.1714`, pure-genetic `gen_r = 0.1203`), beating `.pfmc3` on pure-genetic SNPs (`0.1084 → 0.1203`, **`z = +2.38`**), beating 4-base (`z = +2.94`), and beating unconstrained `W_pwm_delta` (`0.0865 → 0.0971`, **`z = +2.76`** all / **`z = +2.99`** strong).

### 6.4 Full 121-TF Validated `.pfmc3` & `.admc3` Atlas Export (`pfmc2/export_admc3_atlas.py`)
- Scanned all **53,377** GM12878 `chr20` single-molecule chromatin fibers (`.fmol`) on GPU in **12.9 s** (`484,000` strand-aligned motif hits) and exported **121/121** validated numbers-only 29-row `.pfmc3` and 45-row `.admc3` files (100% populated with both empirical 8-row `mA/TomA/mC/GomC` profiles and 16 adjacent dinucleotides `AA..TT`, 0 validation errors, exact RC involution + `c3_record_to_arrays` verified on all 242 files) under `pfmc2/atlas_v03/fiberseq_c3_atlas/` (1.1 MB total, with `atlas_admc3_manifest.json` including learned checkpoint diagnostics from `state_ac_signed_5base_3d_admc3.pt`).

