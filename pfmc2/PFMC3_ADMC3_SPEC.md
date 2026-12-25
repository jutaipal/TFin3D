# PFMC3 and ADMC3 Motif Format Specification (Revision 0.4)

Numbers-only, positional tab-separated extensions of PFMC2 (v0.3) adding the four Fiber-seq /
epigenetic base-modification rows (`mA`, `TomA`, `mC`, `GomC`) and, in `.admc3`, the 16 adjacent
dinucleotide transition rows (`AA`..`TT`).

**No text headers, row labels, or comments appear inside `.pfmc3` or `.admc3` files.**
Row meaning is defined strictly by 1-based line number below. `ND` denotes not determined /
unobserved; never substitute `0` for `ND`.

---

## Common 8-Row Sequence + Modification Block (Rows 1–8, width `W`)

All columns are aligned in motif 5'→3' orientation on the forward (`+`) strand. Modification rows
use **additive encoding** (base identity stays in rows 1–4; rows 5–8 record modification counts,
probabilities, or log-odds weights at positions where the corresponding base is `A`, `T`, `C`, or
`G`, respectively, or `ND` when unmeasured).

| Row | Symbol | Meaning on motif forward (`+`) strand | Reverse-complement partner |
|---:|---|---|---|
| 1 | `A` | Adenine frequency / count | `T` (Row 4) |
| 2 | `C` | Cytosine frequency / count | `G` (Row 3) |
| 3 | `G` | Guanine frequency / count | `C` (Row 2) |
| 4 | `T` | Thymine frequency / count | `A` (Row 1) |
| 5 | `mA` | `6mA` on `+` strand (exogenous Hia5 / EcoGII accessibility) | `TomA` (Row 6) |
| 6 | `TomA` | `T` on `+` strand opposite `6mA` on `-` strand | `mA` (Row 5) |
| 7 | `mC` | `5mC` on `+` strand (endogenous CpG / exogenous GpC) | `GomC` (Row 8) |
| 8 | `GomC` | `G` on `+` strand opposite `5mC` on `-` strand | `mC` (Row 7) |

Reverse-complement permutation of rows 1–8 (0-indexed): `RC_PERM_8 = [3, 2, 1, 0, 5, 4, 7, 6]`
combined with column reversal `col -> W - 1 - col`.

---

## `.pfmc3` Layout (29 positional tab-separated rows, no header)

| Rows | Width | Content |
|---:|---|---|
| 1–4 | `W` | `A, C, G, T` PFM counts / frequencies |
| 5–8 | `W` | `mA, TomA, mC, GomC` modification frequencies, counts, or `ND` |
| 9–10 | `W` | Forward major / minor phosphate H-bond counts (or `ND`) |
| 11–12 | `W` | Forward major / minor sugar H-bond counts (or `ND`) |
| 13–14 | `W` | Forward major / minor base H-bond counts (or `ND`) |
| 15–16 | `W` | Reverse minor / major base H-bond counts (or `ND`) |
| 17–18 | `W` | Reverse minor / major sugar H-bond counts (or `ND`) |
| 19–20 | `W` | Reverse minor / major phosphate H-bond counts (or `ND`) |
| 21 | 4 | Continuous PFM position, azimuth (deg), radial (Å), axial (Å) |
| 22 | 4 | Motif-source PMID, structure-primary PMID, PDB ID, motif collection ID |
| 23 | 2 | Geometry program, version |
| 24 | 2 | Contact program, version |
| 25 | 9 | Format version (`0.4`), PDB model, motif DNA chain, partner DNA chain, protein chain, signed anchor step offset, evidence flag, fractional-position flag, COM scope flag |
| 26 | 6 | Structural fit audit stats (matching PFMC2 v0.3 Row 22) |
| 27 | 7 | Structural geometry audit stats (matching PFMC2 v0.3 Row 23) |
| 28 | 8 | Dual-shell 3D cylindrical envelope (`dna_pos_min, dna_pos_max, body_pos_min, body_pos_max, phi_start, phi_span, r_min_A, r_max_A`) |
| 29 | `W` | Per-column chemical groove/backbone occupancy bitmask (`0..15` or `ND`: `+1` major, `+2` minor, `+4` fwd backbone, `+8` rev backbone) |

---

## `.admc3` Layout (45 positional tab-separated rows, no header)

Inserts the 16 adjacent dinucleotide rows (`AA`..`TT`, width `W - 1`, capturing dinucleotide
dependencies such as CpG methylation context and nucleosome helical dinucleotide steps) between
the 8 base+modification rows and the 21 structural C2/C3 rows.

| Rows | Width | Content |
|---:|---|---|
| 1–8 | `W` | `A, C, G, T, mA, TomA, mC, GomC` (identical to `.pfmc3` Rows 1–8) |
| 9–24 | `W - 1` | 16 adjacent dinucleotides for steps `(j, j+1)` in lexicographic order: `AA, AC, AG, AT, CA, CC, CG, CT, GA, GC, GG, GT, TA, TC, TG, TT` (counts/probabilities or `ND`) |
| 25–36 | `W` | 12 Jolma 2015 H-bond contact rows (identical to `.pfmc3` Rows 9–20) |
| 37–45 | fixed / `W` | 9 structural, provenance, audit, envelope, and footprint bitmask rows (identical to `.pfmc3` Rows 21–29; Row 41 format version = `0.4`, Row 44 envelope, Row 45 bitmask) |

Reverse-complement permutation of the 16 dinucleotide rows (0-indexed):
`RC_PERM_16 = [15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0]`
combined with step reversal `j -> (W - 2) - j`.
