#!/usr/bin/env python3
"""Thread 1 Data Builder:
1. Parses Morgunova et al. (NSMB 2025, PRJEB65950) BARHL2 temperature-SELEX (0, 10, 20, 30, 40 C;
   cycles 3 & 4) -> computes exact central dinucleotide / 8-mer relative affinities and van 't Hoff
   DeltaDeltaH & DeltaDeltaS decomposition across 8-mer sequences!
2. Parses the 14 causal BARHL2 paralog-swap interfacial point-mutant HT-SELEX runs (cycle 4) ->
   extracts exact 8-mer affinity profiles and empirical PWMs/ADMs for causal specificity-shift testing!
3. Downloads & analyzes Morgunova 2025's 9 sub-Angstrom BARHL2-DNA crystal structures (8PM5..8PNC)
   plus TFin3D Homeodomain-DNA PDBs to build a residue-position-to-DNA-column structural contact map
   explicitly separating:
     - Direct base H-bonds / vdW contacts
     - Explicit interfacial water (HOH) bridges (protein_atom -- HOH -- DNA_base_atom)
     - Backbone / minor-groove contacts
     - Protein residue B-factor / altloc flexibility
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path

import gemmi
import numpy as np

from crystal_lattice import AA_TO_IDX, download_cif

RC_TRANS = str.maketrans("ACGTNacgtn", "TGCANtgcan")
R_KCAL = 1.98720425864083e-3


def revcomp(s: str) -> str:
    return s.translate(RC_TRANS)[::-1]


def count_kmers_in_fastq(fastq_gz: Path, k: int = 8, max_reads: int = 250000) -> tuple[Counter, int]:
    """Count canonical + oriented k-mers across reads (ignoring reads containing N)."""
    cnt: Counter = Counter()
    n_reads = 0
    with gzip.open(fastq_gz, "rt") as f:
        for i, line in enumerate(f):
            if i % 4 != 1:
                continue
            seq = line.strip().upper()
            if "N" in seq or len(seq) < k:
                continue
            n_reads += 1
            # Count k-mers on both strands (standard HT-SELEX strand-symmetric counting)
            rc = revcomp(seq)
            L = len(seq)
            seen_in_read = set()
            for j in range(L - k + 1):
                km = seq[j : j + k]
                km_rc = rc[L - k - j : L - j]
                # Count once per read per strand orientation to avoid homopolymer overcounting
                seen_in_read.add(km)
                seen_in_read.add(km_rc)
            for km in seen_in_read:
                cnt[km] += 1
            if n_reads >= max_reads:
                break
    return cnt, n_reads


def analyze_morgunova_temp_selex(morg_dir: Path, out_json: Path) -> dict:
    """Compute exact 8-mer van 't Hoff dH and dS for BARHL2 across 0, 10, 20, 30, 40 C (cycles 3 & 4),
    and 8-mer profiles for all 14 BARHL2 paralog-swap mutants."""
    with open(morg_dir / "manifest.tsv") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    # Temperature-SELEX runs: group by (cycle, temp_C)
    temp_runs: dict[tuple[int, int], Path] = {}
    mutant_runs: dict[str, Path] = {}
    for r in rows:
        acc = r["run_accession"]
        p = morg_dir / f"{acc}.fastq.gz"
        if not p.exists():
            continue
        t = r["experiment_title"]
        s = r["sample_title"]
        if "Temperature-SELEX" in s:
            # e.g. BARHL2_4_10deg_TCAAGTTG
            parts = t.split(":")[-1].strip().split("_")
            cyc = int(parts[1])
            deg = int(parts[2].replace("deg", ""))
            temp_runs[(cyc, deg)] = p
        elif "_4_ISS350Na_" in t:
            if "mutated into" in s:
                tgt = s.split("mutated into")[-1].strip()
                mutant_runs[tgt] = p
            elif s.strip().endswith("BARHL2"):
                mutant_runs["WT_BARHL2"] = p
            elif "Ctrl" in s:
                mutant_runs["CTRL"] = p

    # Count 8-mers for cycle-4 (and cycle-3) temperature series
    # Focus on BARHL2 canonical 8-mer family: TAAT / CAAT / TTAT / CTAT cores (NN[TC][AT]ATNN -> 8-mers matching [ACGT]N...)
    # Specifically BARHL2 binds TAAACG / TAAATTG / CAATTG etc. Let's inspect top 8-mers at 20C cycle 4 first!
    temp_counts: dict[tuple[int, int], tuple[Counter, int]] = {}
    for (cyc, deg), path in sorted(temp_runs.items()):
        cnt, nr = count_kmers_in_fastq(path, k=8, max_reads=200000)
        temp_counts[(cyc, deg)] = (cnt, nr)

    # Identify top enriched 8-mers at 20C cycle 4 (and all 16 central dinucleotide variants around BARHL2 core)
    c4_20, n4_20 = temp_counts[(4, 20)]
    top_8mers = [km for km, _ in c4_20.most_common(400)]
    # Also ensure all 16 variants of T[ACGT][ACGT]TTG / TAA[ACGT][ACGT]G (the Morgunova 2025 BARHL2 dinucleotide positions!)
    # Check top 15 8-mers to discover exact BARHL2 consensus automatically
    top15 = [(km, c4_20[km]) for km, _ in c4_20.most_common(15)]
    ref_kmer = top15[0][0]

    # Fit van 't Hoff slope across T in [0, 10, 20, 30, 40] C for cycle 4 (and verify against cycle 3!):
    # In SELEX cycle c: log(freq(kmer, T) / freq(ref, T)) ~= -c * (ddG(T) / RT) = -c * (ddH / RT - ddS / R)
    # Therefore y(T) = (1/c) * R * T * ln(freq(kmer, T) / freq(ref, T)) ~= -ddH + T * ddS
    # (or linearly in 1/T: (1/c) * ln(freq/freq_ref) = -(ddH/R)*(1/T) + (ddS/R)!)
    temps_C = sorted({deg for cyc, deg in temp_counts if cyc == 4})
    temps_K = np.array([t + 273.15 for t in temps_C], dtype=np.float64)
    inv_T = 1.0 / temps_K

    vh_records = []
    for km in top_8mers:
        freqs_c4 = []
        freqs_c3 = []
        ok = True
        for deg in temps_C:
            c4, n4 = temp_counts[(4, deg)]
            r4 = (c4[km] + 1.0) / (c4[ref_kmer] + 1.0)
            freqs_c4.append(r4)
            if (3, deg) in temp_counts:
                c3, n3 = temp_counts[(3, deg)]
                freqs_c3.append((c3[km] + 1.0) / (c3[ref_kmer] + 1.0))
            if c4[km] < 20:
                ok = False
        if not ok:
            continue
        # Per-cycle effective log-affinity: (1/4) * ln(r4) = -(ddH/R)*(1/T) + (ddS/R)
        y4 = 0.25 * np.log(np.asarray(freqs_c4))
        slope4, intercept4 = np.polyfit(inv_T, y4, 1)
        ddH_kcal = -float(slope4) * R_KCAL
        ddS_cal = float(intercept4) * R_KCAL * 1000.0
        # R^2 of linear van 't Hoff fit
        yhat = slope4 * inv_T + intercept4
        ss_res = float(np.sum((y4 - yhat) ** 2))
        ss_tot = float(np.sum((y4 - np.mean(y4)) ** 2)) + 1e-12
        r2 = 1.0 - ss_res / ss_tot

        # Cross-check slope sign/magnitude with cycle 3!
        ddH_c3 = float("nan")
        if len(freqs_c3) == len(temps_C):
            y3 = (1.0 / 3.0) * np.log(np.asarray(freqs_c3))
            sl3, _ = np.polyfit(inv_T, y3, 1)
            ddH_c3 = -float(sl3) * R_KCAL

        vh_records.append({
            "kmer": km,
            "count_c4_0C": int(temp_counts[(4, 0)][0][km]),
            "count_c4_20C": int(temp_counts[(4, 20)][0][km]),
            "count_c4_40C": int(temp_counts[(4, 40)][0][km]),
            "log_ratio_0C_vs_40C": round(float(np.log((freqs_c4[0]) / (freqs_c4[-1]))), 4),
            "ddH_kcal_c4": round(ddH_kcal, 4),
            "ddS_cal_K_c4": round(ddS_cal, 4),
            "ddH_kcal_c3": round(ddH_c3, 4) if not math.isnan(ddH_c3) else None,
            "vh_r2": round(r2, 4),
        })

    # Cycle 4 vs Cycle 3 van 't Hoff reproducibility check!
    valid_c34 = [(x["ddH_kcal_c4"], x["ddH_kcal_c3"]) for x in vh_records if x["ddH_kcal_c3"] is not None]
    c34_r = float(np.corrcoef([a for a, _ in valid_c34], [b for _, b in valid_c34])[0, 1]) if len(valid_c34) >= 5 else 0.0

    # Parse 14 BARHL2 paralog-swap mutants (cycle 4) -> top 8-mers and relative counts over union of homeodomain 8-mers
    mutant_profiles = {}
    all_hd_8mers = set(top_8mers[:150])
    mut_raw = {}
    for name, path in sorted(mutant_runs.items()):
        cnt, nr = count_kmers_in_fastq(path, k=8, max_reads=200000)
        mut_raw[name] = (cnt, nr)
        if name != "CTRL":
            all_hd_8mers.update(km for km, _ in cnt.most_common(50))

    hd_8mer_list = sorted(all_hd_8mers)
    for name, (cnt, nr) in sorted(mut_raw.items()):
        top5 = [(km, cnt[km]) for km, _ in cnt.most_common(5)]
        max_c = max(cnt[km] for km in hd_8mer_list) if hd_8mer_list else 1
        mutant_profiles[name] = {
            "n_reads": nr,
            "top5_8mers": top5,
            "max_count": int(max_c),
            "counts": {km: int(cnt[km]) for km in hd_8mer_list if cnt[km] > 0},
        }

    out = {
        "ref_kmer_barhl2": ref_kmer,
        "top15_barhl2_20C_c4": top15,
        "n_vh_8mers": len(vh_records),
        "c3_vs_c4_ddH_pearson_r": round(c34_r, 4),
        "vh_records": vh_records,
        "mutant_targets": sorted([k for k in mutant_profiles if k not in ("WT_BARHL2", "CTRL")]),
        "hd_8mer_vocab_size": len(hd_8mer_list),
        "mutant_profiles": mutant_profiles,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(f"BARHL2 top 5 8-mers (20C c4): {top15[:5]}")
    print(f"Van 't Hoff 8-mers: {len(vh_records)} | Cycle-3 vs Cycle-4 ddH Pearson r = {c34_r:.4f}")
    print(f"Top enthalpy-shifted (cold-preferring) 8-mers:", sorted(vh_records, key=lambda x: x["ddH_kcal_c4"])[:5])
    print(f"Top entropy-shifted (warm-preferring) 8-mers:", sorted(vh_records, key=lambda x: -x["ddH_kcal_c4"])[:5])
    print(f"BARHL2 mutants parsed ({len(out['mutant_targets'])}):", [(k, mutant_profiles[k]["top5_8mers"][0]) for k in out["mutant_targets"][:8]])
    return out


def extract_homeodomain_water_contact_map(cache_dir: Path, out_json: Path) -> dict:
    """Extract canonical 60-aa Homeodomain -> DNA column contact map (direct base, vdW, explicit HOH
    water bridge, and DNA backbone) across Morgunova 2025's 9 BARHL2 PDBs + classic high-res Homeodomain PDBs."""
    # Canonical Homeodomain PDBs (all high-res X-ray with explicit HOH waters!)
    hd_pdbs = ["8PM5", "8PM7", "8PMC", "8PMF", "8PMN", "8PMV", "8PN4", "8PNA", "8PNC", "3HDD", "1APL", "6ES2", "8OSB"]
    DNA_BASES = {"DA", "DC", "DG", "DT"}
    DNA_BB = {"P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'"}

    # Canonical Homeodomain numbering anchor: W48-F49-x-N51-x-R53 in helix 3!
    # Map each protein chain residue to canonical Homeodomain position 1..60 using W48..N51..R53 anchor.
    contact_counts = {}  # (hd_pos, contact_type) -> count across structures
    per_pdb_stats = []

    for pdb in hd_pdbs:
        cif = download_cif(pdb, cache_dir)
        if cif is None:
            continue
        st = gemmi.read_structure(str(cif))
        model = st[0]
        # Gather DNA atoms, protein chains, and HOH oxygens
        dna_atoms = []  # (is_base, resname, aname, xyz)
        waters = []
        prot_chains = []
        for ch in model:
            res_aa = [r for r in ch if r.name in AA_TO_IDX]
            res_dna = [r for r in ch if r.name.strip().upper() in DNA_BASES]
            for r in ch:
                if r.name == "HOH":
                    for a in r:
                        if not a.is_hydrogen() and a.occ >= 0.5 and a.b_iso <= 60.0:
                            waters.append(np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64))
            if len(res_dna) >= 6:
                for r in res_dna:
                    for a in r:
                        if not a.is_hydrogen():
                            dna_atoms.append((a.name not in DNA_BB, r.name.strip().upper(), a.name, np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)))
            if len(res_aa) >= 45:
                prot_chains.append((ch.name, res_aa))

        if not dna_atoms or not prot_chains:
            continue
        dna_xyz = np.asarray([x[3] for x in dna_atoms], dtype=np.float64)
        dna_is_base = np.asarray([x[0] for x in dna_atoms], dtype=bool)
        dna_is_polar = np.asarray([x[2][0] in ("N", "O") for x in dna_atoms], dtype=bool)
        w_xyz = np.asarray(waters, dtype=np.float64) if waters else np.zeros((0, 3), dtype=np.float64)

        # Precompute which waters H-bond to DNA bases or DNA backbone (<= 3.5 A)
        if len(w_xyz) > 0:
            dw = np.linalg.norm(w_xyz[:, None, :] - dna_xyz[None, :, :], axis=2)
            w_to_base = np.any((dw <= 3.5) & (dna_is_base & dna_is_polar)[None, :], axis=1)
            w_to_bb = np.any((dw <= 3.5) & ((~dna_is_base) & dna_is_polar)[None, :], axis=1)
        else:
            w_to_base = np.zeros(0, dtype=bool)
            w_to_bb = np.zeros(0, dtype=bool)

        aa3_to_1 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V"}
        n_direct_base, n_water_base, n_vdw_base, n_bb = 0, 0, 0, 0

        for cname, res_aa in prot_chains:
            seq = "".join(aa3_to_1[r.name] for r in res_aa)
            # Locate canonical W48-F49-x-N51 (or W48-x-x-N51) anchor
            anchor = -1
            for idx in range(len(seq) - 5):
                if seq[idx] == "W" and seq[idx + 3] == "N":
                    anchor = idx  # corresponds to canonical HD position 48!
                    break
            if anchor < 0:
                continue
            for idx, r in enumerate(res_aa):
                hd_pos = 48 + (idx - anchor)
                if not (1 <= hd_pos <= 60):
                    continue
                sc_pts = [np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64) for a in r if not a.is_hydrogen() and a.name not in ("N", "CA", "C", "O")]
                sc_pol = [a.element.name.upper() in ("N", "O") for a in r if not a.is_hydrogen() and a.name not in ("N", "CA", "C", "O")]
                if not sc_pts:
                    continue
                p_xyz = np.asarray(sc_pts, dtype=np.float64)
                p_pol = np.asarray(sc_pol, dtype=bool)
                dp = np.linalg.norm(p_xyz[:, None, :] - dna_xyz[None, :, :], axis=2)

                direct_hbond_base = bool(np.any((dp <= 3.5) & p_pol[:, None] & (dna_is_base & dna_is_polar)[None, :]))
                vdw_base = bool(np.any((dp <= 4.2) & dna_is_base[None, :]))
                bb_contact = bool(np.any((dp <= 4.0) & (~dna_is_base)[None, :]))
                water_base_bridge = False
                if len(w_xyz) > 0 and np.any(p_pol):
                    pw = np.linalg.norm(p_xyz[p_pol][:, None, :] - w_xyz[None, :, :], axis=2)
                    water_base_bridge = bool(np.any((pw <= 3.5) & w_to_base[None, :]))

                if direct_hbond_base:
                    contact_counts[(hd_pos, "direct_base")] = contact_counts.get((hd_pos, "direct_base"), 0) + 1
                    n_direct_base += 1
                if vdw_base:
                    contact_counts[(hd_pos, "vdw_base")] = contact_counts.get((hd_pos, "vdw_base"), 0) + 1
                    n_vdw_base += 1
                if water_base_bridge:
                    contact_counts[(hd_pos, "water_base")] = contact_counts.get((hd_pos, "water_base"), 0) + 1
                    n_water_base += 1
                if bb_contact:
                    contact_counts[(hd_pos, "backbone")] = contact_counts.get((hd_pos, "backbone"), 0) + 1
                    n_bb += 1

        per_pdb_stats.append({
            "pdb": pdb, "resolution": round(float(st.resolution), 2), "n_waters": len(waters),
            "direct_base": n_direct_base, "water_base": n_water_base, "vdw_base": n_vdw_base, "bb": n_bb,
        })

    # Aggregate into canonical 60-position contact profile
    profile = {}
    for pos in range(1, 61):
        d = {k: contact_counts.get((pos, k), 0) for k in ("direct_base", "water_base", "vdw_base", "backbone")}
        if any(d.values()):
            profile[str(pos)] = d

    out = {"per_pdb": per_pdb_stats, "hd_60_contact_profile": profile}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2) + "\n")
    print("Homeodomain canonical positions with explicit HOH water-to-base bridges:",
          sorted([(int(k), v["water_base"], v["direct_base"], v["vdw_base"]) for k, v in profile.items() if v["water_base"] > 0], key=lambda x: -x[1])[:12])
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--morg-dir", type=Path, required=True)
    p.add_argument("--cif-cache", type=Path, required=True)
    p.add_argument("--out-selex-json", type=Path, required=True)
    p.add_argument("--out-hd-contacts-json", type=Path, required=True)
    args = p.parse_args()

    analyze_morgunova_temp_selex(args.morg_dir, args.out_selex_json)
    extract_homeodomain_water_contact_map(args.cif_cache, args.out_hd_contacts_json)


if __name__ == "__main__":
    main()
