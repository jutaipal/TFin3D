# Tier-4 Negative DNA Control Audit (`housekeeping_13tf_pfms.json`)

Addresses the Gate 2 shuffled-control artifact documented in [results.md](results.md): legacy `make_consensus_and_shuffled` minimized only unshifted Hamming matches under strict mononucleotide preservation, leaving intact GC-box / ETS motifs in the "shuffled" duplexes for `SP1`, `SP3`, `KLF5`, `KLF9`, and `GABPA` (`conf_shuf = 0.947–0.978`).

## Upgraded Negative Control (`make_consensus_and_control(..., mode="auto")`)
1. Minimizes maximum sliding-window PFM log-odds (`pseudocount=0.10`) across the full flanked duplex on both strands (fixing shifted core hits like `GABPA` purely within `composition_shuffle`).
2. Automatically falls back to a non-homopolymeric (`max_run <= 3`) `motif_disrupted_control` of identical duplex length when composition-preserving shuffles cannot eliminate the motif (`pfm_retention > 0.45`, `sliding_identity >= 0.65`, `cons_entropy < 1.15 bits`, or `homopolymer_run >= 5`).

## Before vs. After Across All 13 Housekeeping / Border TFs

| TF | Family | Consensus | `H` (bits) | Legacy Shuf PFM Ret. | Legacy Sliding ID | New Control Type | New Control PFM Ret. | New Sliding ID | New Control Duplex |
|---|---|---|---:|---:|---:|---|---:|---:|---|
| `SP1` | C2H2_ZF | `GGGGCGGGG` | 0.50 | `+0.828` | `0.889` | `motif_disrupted_control` | **`-0.67`** | `0.11` | `CGATATATATATCGA` |
| `SP3` | C2H2_ZF | `GCCACGCCCAC` | 1.31 | `+0.404` | `0.636` | `motif_disrupted_control` | **`-0.54`** | `0.27` | `CGATATTTATTATGCGA` |
| `KLF5` | C2H2_ZF | `GCCCCGCCCC` | 0.72 | `+0.814` | `0.900` | `motif_disrupted_control` | **`-0.62`** | `0.10` | `CGATATATATATACGA` |
| `KLF9` | C2H2_ZF | `GCCACACCCAC` | 1.24 | `+0.775` | `0.818` | `motif_disrupted_control` | **`-0.43`** | `0.27` | `CGATTAATTAGATGCGA` |
| `GABPA` | ETS | `CACTTCCTGT` | 1.72 | `+0.615` | `0.700` | `composition_shuffle` | **`-0.17`** | `0.30` | `CGATTTTGCCCACCGA` |
| `ZBTB33` | C2H2_ZF | `TCTCGCGAGA` | 1.97 | `-0.006` | `0.500` | `composition_shuffle` | **`-0.44`** | `0.30` | `CGAGGGACCTTACCGA` |
| `REST` | C2H2_ZF | `TCAGCACCATGGACAGCGCC` | 1.86 | `-0.122` | `0.400` | `composition_shuffle` | **`-0.26`** | `0.30` | `CGACCGCATAGCAGCCCCGTAGACGA` |
| `E2F1` | E2F | `TTTGGCGCCAAA` | 2.00 | `-0.450` | `0.167` | `composition_shuffle` | **`-0.49`** | `0.25` | `CGACCACGTATGGTACGA` |
| `E2F4` | E2F | `TTTTGGCGCCATT` | 1.78 | — | — | `composition_shuffle` | **`-0.44`** | `0.31` | `CGACGTCCTTTGGTTACGA` |
| `NFYA` | NFY | `CCAATCAG` | 1.81 | — | — | `composition_shuffle` | **`-0.20`** | `0.38` | `CGAAGATACCCCGA` |
| `NFYB` | NFY | `TCATTGGCC` | 1.89 | — | — | `composition_shuffle` | **`-0.26`** | `0.44` | `CGATCTCGACGTCGA` |
| `THAP11` | THAP | `ACTACAATTCCCAG` | 1.81 | — | — | `composition_shuffle` | **`-0.28`** | `0.36` | `CGATCCCTCAGCAAATACGA` |
| `ATF1` | bZIP | `ATGACGTA` | 1.91 | — | — | `composition_shuffle` | **`-0.30`** | `0.38` | `CGATAATCGGACGA` |

Raw JSON: [null_control_audit.json](null_control_audit.json). Ready to re-run `python3 pfmc2/expand_housekeeping_tier4_boltz2.py --control-mode auto` on a GPU node (only the 5 updated negative-control YAMLs need re-folding; true structures already reached `conf = 0.960–0.974`).
