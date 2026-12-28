#!/usr/bin/env python3
"""Multi-Family Thread 1 Benchmark: Protein Sequence -> PWM / ADM across 3 additional major
crystal-rich DBD families (bHLH, ETS, bZIP) using Osmala S2A + high-res PDB explicit HOH contact maps.

For each family:
  1. Gaplessly aligns DBD sequences using canonical structural anchor motifs (verified against PDB).
  2. Extracts high-resolution PDB residue-to-DNA contact maps (direct base H-bond, vdW, explicit HOH
     water-bridge, backbone) directly from RCSB mmCIFs (including Morgunova 2025 MYF5 7Z5I/7Z5K for bHLH).
  3. Runs strict <=65% DBD seq-id single-linkage 5-fold leave-cluster-out CV comparing:
       - B0_moods_oracle_pwm (within-motif additive upper bound)
       - B1_nearest_homolog_pwm / adm (mandatory anti-overfitting bar)
       - M1_fullseq_mono_pwm (full aligned DBD -> mono PWM)
       - M2_contact_water_mono (PDB direct+vdW+HOH contact positions -> mono PWM)
       - M3_contact_water_adm (PDB direct+vdW+HOH contact positions -> full dinucleotide ADM)
       - M4_shuffled_null (null control)
"""
from __future__ import annotations

import argparse
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import gemmi
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

from audit_datasets import read_xlsx_sheet
from crystal_lattice import AA_TO_IDX, download_cif
from thread1_protein_to_adm import (
    AA1_TO_IDX,
    BASE_TO_IDX,
    ContactFactorizedThermoADM,
    cluster_sequences_greedy,
    encode_8mer_features,
    pairwise_rank_and_mse_loss,
    revcomp,
    seq_identity,
)

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
DNA_BASES = {"DA", "DC", "DG", "DT"}
DNA_BB = {"P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'"}


# Family definitions: canonical structural anchor regex (anchor_offset = 0-based pos of match start inside window),
# window length, canonical 8-bp DNA core scorer, and representative high-res PDBs with HOH waters.
FAMILY_CONFIGS = {
    "bHLH": {
        "anchor_patterns": [
            r"[RK][RK][EQDN][RK]R",           # basic region H-E-R-x-R (e.g. MYF5/ASCL/ATOH/MYOD)
            r"E[RK].R[RK].{3,6}[ILMVA]",      # canonical E9-R10-x-R12 basic helix
            r"[HKR][NEQ][AILMV].E[RK].R",     # CLOCK/ARNT/MAX/USF (H-N-x-x-E-R-x-R)
        ],
        "anchor_pos": 10,  # align regex match start near pos 10 of 50-aa basic+helix1 window
        "win_len": 50,
        "pdbs": ["7Z5I", "7Z5K", "1AM9", "1AN2", "1NKP", "4H10", "2QL2"],  # MYF5 (Morgunova 2025!), SREBP, USF, MAX, CLOCK, NEUROD
        "dna_scorer": lambda w: (
            (2.5 if w[1] == "C" else 0.0)
            + (2.5 if w[2] == "A" else 0.0)
            + (2.5 if w[5] == "T" else 0.0)
            + (2.5 if w[6] == "G" else 0.0)
            + (0.4 if w[3] in "CGAT" else 0.0)
            + (0.4 if w[4] in "CGAT" else 0.0)
        ),  # 8-bp frame: N C A N N T G N (E-box at cols 1..6!)
        "min_dna_score": 7.5,
    },
    "Ets": {
        "anchor_patterns": [
            r"W[QKRE][FY]L[LVIM]",            # canonical W-Q-F-L-L in helix 1 of ETS domain!
            r"[FY]L[LVIM][EQK][LVIM][LVIM]",  # fallback L-L-E-L-L
        ],
        "anchor_pos": 5,
        "win_len": 80,
        "pdbs": ["8E3K", "1PUE", "1DUX", "2NNY", "3MFK", "4BNC", "5YBD"],  # SPI1, ELK1, ETS1, ERG
        "dna_scorer": lambda w: (
            (2.5 if w[2] == "G" else 0.0)
            + (2.5 if w[3] == "G" else 0.0)
            + (2.5 if w[4] == "A" else 0.0)
            + (2.0 if w[5] in "AT" else 0.0)
            + (0.6 if w[1] in "CG" else 0.0)
            + (0.6 if w[6] in "GT" else 0.0)
        ),  # 8-bp frame: N C G G A [AT] G N (GGAA/T at cols 2..5!)
        "min_dna_score": 8.0,
    },
    "bZIP": {
        "anchor_patterns": [
            r"N.{2}[AS][ACSTV].{2}[RK]",      # canonical N-x-x-A-A-x-x-R basic motif
            r"[KR].{2}N.{2}[AS].{2}[RK]",     # R/K-x-x-N-x-x-A/S-x-x-R/K
        ],
        "anchor_pos": 10,
        "win_len": 40,
        "pdbs": ["5ZKO", "1FOS", "1YSA", "1NWQ", "2H7H", "1GTW"],  # CREB1, FOS/JUN, GCN4, CEBP, MAF
        "dna_scorer": lambda w: (
            (2.2 if w[0] == "T" else 0.0)
            + (2.2 if w[1] == "G" else 0.0)
            + (2.2 if w[2] == "A" else 0.0)
            + (1.8 if w[3] in "CTAG" else 0.0)
            + (1.8 if w[4] in "GATC" else 0.0)
            + (1.8 if w[5] in "TCA" else 0.0)
            + (1.8 if w[6] in "CAT" else 0.0)
        ),  # 8-bp frame: T G A C G T C A / T G A C T C A N / T T A C G T A A (CEBP/CREB/AP-1/PAR)
        "min_dna_score": 6.0,
    },
}


def align_family_dbd(seq: str, cfg: dict) -> str | None:
    s = (seq or "").strip().upper().replace("*", "")
    if len(s) < 30:
        return None
    match_idx = -1
    for pat in cfg["anchor_patterns"]:
        m = re.search(pat, s)
        if m is not None:
            match_idx = m.start()
            break
    if match_idx < 0:
        return None
    start = match_idx - cfg["anchor_pos"]
    L = cfg["win_len"]
    out = [s[start + i] if (0 <= start + i < len(s) and s[start + i] in AA1_TO_IDX) else "-" for i in range(L)]
    if sum(1 for c in out if c != "-") < int(0.65 * L):
        return None
    return "".join(out)


def extract_family_water_contacts(cfg: dict, cif_cache: Path) -> tuple[list[int], list[int], dict]:
    """Extract 1-based canonical contact positions (direct+vdW+HOH water-bridge) from family PDBs."""
    counts: dict[tuple[int, str], int] = {}
    n_pdbs_used = 0
    for pdb in cfg["pdbs"]:
        cif = download_cif(pdb, cif_cache)
        if cif is None:
            continue
        try:
            st = gemmi.read_structure(str(cif))
            model = st[0]
        except Exception:
            continue
        dna_atoms, waters, prot_chains = [], [], []
        for ch in model:
            res_aa = [r for r in ch if r.name in AA_TO_IDX]
            res_dna = [r for r in ch if r.name.strip().upper() in DNA_BASES]
            for r in ch:
                if r.name == "HOH":
                    for a in r:
                        if not a.is_hydrogen() and a.occ >= 0.5 and a.b_iso <= 60.0:
                            waters.append([a.pos.x, a.pos.y, a.pos.z])
            if len(res_dna) >= 6:
                for r in res_dna:
                    for a in r:
                        if not a.is_hydrogen():
                            dna_atoms.append((a.name not in DNA_BB, a.name[0] in ("N", "O"), [a.pos.x, a.pos.y, a.pos.z]))
            if len(res_aa) >= 30:
                prot_chains.append(res_aa)
        if not dna_atoms or not prot_chains:
            continue
        dna_xyz = np.asarray([x[2] for x in dna_atoms], dtype=np.float64)
        dna_is_base = np.asarray([x[0] for x in dna_atoms], dtype=bool)
        dna_is_polar = np.asarray([x[1] for x in dna_atoms], dtype=bool)
        w_xyz = np.asarray(waters, dtype=np.float64) if waters else np.zeros((0, 3), dtype=np.float64)
        w_to_base = (
            np.any((np.linalg.norm(w_xyz[:, None, :] - dna_xyz[None, :, :], axis=2) <= 3.5) & (dna_is_base & dna_is_polar)[None, :], axis=1)
            if len(w_xyz) > 0 else np.zeros(0, dtype=bool)
        )
        matched_any = False
        for res_aa in prot_chains:
            seq = "".join(AA3_TO_1[r.name] for r in res_aa)
            m_idx = -1
            for pat in cfg["anchor_patterns"]:
                m = re.search(pat, seq)
                if m is not None:
                    m_idx = m.start()
                    break
            if m_idx < 0:
                continue
            matched_any = True
            start = m_idx - cfg["anchor_pos"]
            for i, r in enumerate(res_aa):
                pos1 = i - start + 1
                if not (1 <= pos1 <= cfg["win_len"]):
                    continue
                sc_pts = [[a.pos.x, a.pos.y, a.pos.z] for a in r if not a.is_hydrogen() and a.name not in ("N", "CA", "C", "O")]
                sc_pol = [a.element.name.upper() in ("N", "O") for a in r if not a.is_hydrogen() and a.name not in ("N", "CA", "C", "O")]
                if not sc_pts:
                    continue
                pxyz = np.asarray(sc_pts, dtype=np.float64)
                ppol = np.asarray(sc_pol, dtype=bool)
                dp = np.linalg.norm(pxyz[:, None, :] - dna_xyz[None, :, :], axis=2)
                if np.any((dp <= 4.2) & dna_is_base[None, :]):
                    counts[(pos1, "base")] = counts.get((pos1, "base"), 0) + 1
                if len(w_xyz) > 0 and np.any(ppol):
                    pw = np.linalg.norm(pxyz[ppol][:, None, :] - w_xyz[None, :, :], axis=2)
                    if np.any((pw <= 3.5) & w_to_base[None, :]):
                        counts[(pos1, "water")] = counts.get((pos1, "water"), 0) + 1
                if np.any((dp <= 4.0) & (~dna_is_base)[None, :]):
                    counts[(pos1, "bb")] = counts.get((pos1, "bb"), 0) + 1
        if matched_any:
            n_pdbs_used += 1

    base_water_pos = sorted({pos for (pos, k), v in counts.items() if k in ("base", "water") and v > 0})
    all_dna_pos = sorted({pos for (pos, k), v in counts.items() if v > 0})
    water_only_detail = {str(pos): counts.get((pos, "water"), 0) for pos in base_water_pos if counts.get((pos, "water"), 0) > 0}
    return base_water_pos, all_dna_pos, {"n_pdbs_used": n_pdbs_used, "water_bridge_positions": water_only_detail}


def run_family(fam: str, s4_rows: list[dict], s2a_zip: Path, cif_cache: Path, seed: int = 42) -> dict:
    cfg = FAMILY_CONFIGS[fam]
    base_water_pos, all_dna_pos, pdb_info = extract_family_water_contacts(cfg, cif_cache)
    all_pos = list(range(1, cfg["win_len"] + 1))

    # Gather single-TF S2A motifs for this family (prefer monomeric for ETS, dimeric for bHLH/bZIP)
    by_gene: dict[str, list[dict]] = defaultdict(list)
    for d in s4_rows:
        if d.get("included_in_S2A") != "yes" or d.get("TF2", "NA") not in ("", "NA", "None"):
            continue
        if d.get("TF1_family") != fam or d.get("type") == "ssDNA binding":
            continue
        aln = align_family_dbd(d.get("TF1_dbd_clean", ""), cfg)
        if aln is None:
            aln = align_family_dbd(d.get("TF1_protein_sequence", ""), cfg)
        if aln is None:
            continue
        by_gene[d["TF1"].upper()].append({
            "motif_ID": d["motif_ID"], "tf": d["TF1"].upper(), "organism": d["organism"],
            "type": d["type"], "dbd": aln, "representative": d.get("representative", "no"),
            "ic": float(d["IC"]) if d.get("IC") not in ("", "NA") else 0.0,
        })

    selected = []
    for g, items in sorted(by_gene.items()):
        # Prefer monomeric for Ets, dimeric for bHLH/bZIP, then representative, human, IC
        pref_type = "monomeric" if fam == "Ets" else "dimeric"
        best = max(items, key=lambda x: (x["type"] == pref_type, x["representative"] == "yes", x["organism"] == "Homo_sapiens", x["ic"]))
        selected.append(best)

    # Load and align 8-mers from Osmala zip
    scorer = cfg["dna_scorer"]
    dataset = []
    with zipfile.ZipFile(s2a_zip) as z:
        avail = {Path(n).stem: n for n in z.namelist()
                 if "separate_without_protein_sequences/" in n and not n.endswith("/") and "__MACOSX" not in n}
        for item in selected:
            mid = item["motif_ID"]
            if mid not in avail:
                continue
            kmers, scores, moods = [], [], []
            with z.open(avail[mid]) as f:
                f.readline()
                for line in f:
                    parts = line.decode().strip().split("\t")
                    if len(parts) < 5:
                        continue
                    km = parts[0].strip().upper().strip("N")
                    if len(km) < 6:
                        continue
                    kmers.append(km)
                    scores.append(float(parts[2]))
                    moods.append(float(parts[4]))
                    if len(kmers) >= 600:
                        break
            if len(kmers) < 20:
                continue

            best_aln = None
            for strand in (0, 1):
                s_top = kmers[0] if strand == 0 else revcomp(kmers[0])
                padded = "NNN" + s_top + "NNN"
                for off in range(len(padded) - 7):
                    w = padded[off : off + 8]
                    sc = scorer(w) + 0.05 * sum(1 for ch in w if ch != "N")
                    if best_aln is None or sc > best_aln[0]:
                        best_aln = (sc, strand, off, w)
            if best_aln is None or best_aln[0] < cfg["min_dna_score"]:
                continue
            _, strand, off, top_w8 = best_aln

            w8_map: dict[str, tuple[float, float]] = {}
            for km, cs, ms in zip(kmers, scores, moods):
                s = km if strand == 0 else revcomp(km)
                padded = "NNN" + s + "NNN"
                if off + 8 > len(padded):
                    continue
                w = padded[off : off + 8]
                if sum(1 for ch in w if ch in BASE_TO_IDX) < 5:
                    continue
                prev = w8_map.get(w)
                if prev is None or cs > prev[0]:
                    w8_map[w] = (cs, ms)
            if len(w8_map) < 20:
                continue

            aks = sorted(w8_map.keys(), key=lambda k: -w8_map[k][0])
            cs_arr = np.asarray([w8_map[k][0] for k in aks], dtype=np.float32)
            ms_arr = np.asarray([w8_map[k][1] for k in aks], dtype=np.float32)
            wts = np.maximum(cs_arr, 1e-4); wts /= wts.sum()
            pwm = np.full((8, 4), 1e-3, dtype=np.float64)
            adm = np.full((7, 16), 1e-4, dtype=np.float64)
            for w, wt in zip(aks, wts):
                for j in range(8):
                    if w[j] in BASE_TO_IDX: pwm[j, BASE_TO_IDX[w[j]]] += wt
                for j in range(7):
                    if w[j] in BASE_TO_IDX and w[j+1] in BASE_TO_IDX:
                        adm[j, BASE_TO_IDX[w[j]]*4 + BASE_TO_IDX[w[j+1]]] += wt
            pwm /= pwm.sum(axis=1, keepdims=True)
            adm /= adm.sum(axis=1, keepdims=True)
            item.update({
                "top_w8": top_w8, "kmers_8": aks, "moods": ms_arr,
                "log_aff": np.log(np.maximum(cs_arr, 1e-3)).astype(np.float32),
                "pwm": pwm.astype(np.float32), "adm": adm.astype(np.float32),
            })
            dataset.append(item)

    seqs_map = {d["tf"]: d["dbd"] for d in dataset}
    clusters = cluster_sequences_greedy(seqs_map, threshold=0.65)
    n_cl = len(set(clusters.values()))
    n_folds = min(5, max(2, n_cl))
    cl_members = defaultdict(list)
    for i, d in enumerate(dataset):
        cl_members[clusters[d["tf"]]].append(i)
    fold_of, fcnt = {}, [0] * n_folds
    for cid, mems in sorted(cl_members.items(), key=lambda kv: -len(kv[1])):
        fb = int(np.argmin(fcnt))
        fold_of[cid] = fb
        fcnt[fb] += len(mems)
    folds = np.asarray([fold_of[clusters[d["tf"]]] for d in dataset], dtype=np.int64)

    device = torch.device("cpu")
    kmer_tensors = []
    for d in dataset:
        xm, xd = encode_8mer_features(d["kmers_8"])
        kmer_tensors.append((torch.from_numpy(xm), torch.from_numpy(xd), torch.from_numpy(d["log_aff"])))

    def eval_p(d, scores):
        sp = float(spearmanr(scores, d["log_aff"]).statistic)
        pr = float(pearsonr(scores, d["log_aff"]).statistic)
        tk = max(5, len(scores) // 10)
        t10 = len(set(np.argsort(-d["log_aff"])[:tk]) & set(np.argsort(-scores)[:tk])) / tk
        return {"spearman": sp, "pearson": pr, "top10_recall": t10}

    res = {}
    res["B0_moods_oracle"] = {k: round(float(np.mean([eval_p(d, d["moods"])[k] for d in dataset])), 4) for k in ("spearman", "pearson", "top10_recall")}

    nn_m, nn_a = [], []
    for i, d_te in enumerate(dataset):
        bj = max((j for j in range(len(dataset)) if folds[j] != folds[i]), key=lambda j: seq_identity(d_te["dbd"], dataset[j]["dbd"]))
        lp = np.log(dataset[bj]["pwm"] + 1e-4)
        la = np.log(dataset[bj]["adm"] + 1e-5)
        sm = np.array([sum(lp[j, BASE_TO_IDX[c]] for j, c in enumerate(km) if c in BASE_TO_IDX) for km in d_te["kmers_8"]])
        sa = np.array([sum(la[j, BASE_TO_IDX[km[j]]*4 + BASE_TO_IDX[km[j+1]]] for j in range(7) if km[j] in BASE_TO_IDX and km[j+1] in BASE_TO_IDX) for km in d_te["kmers_8"]])
        nn_m.append(eval_p(d_te, sm))
        nn_a.append(eval_p(d_te, sa))
    res["B1_nearest_homolog_pwm"] = {k: round(float(np.mean([x[k] for x in nn_m])), 4) for k in ("spearman", "pearson", "top10_recall")}
    res["B1_nearest_homolog_adm"] = {k: round(float(np.mean([x[k] for x in nn_a])), 4) for k in ("spearman", "pearson", "top10_recall")}

    def enc_pos(seq, pos_l):
        o = np.zeros((len(pos_l), 20), dtype=np.float32)
        for idx, p1 in enumerate(pos_l):
            c = seq[p1 - 1]
            if c in AA1_TO_IDX: o[idx, AA1_TO_IDX[c]] = 1.0
        return o.reshape(-1)

    specs = [
        ("M1_fullseq_mono", all_pos, False, False),
        ("M2_contact_water_mono", base_water_pos if len(base_water_pos) >= 3 else all_dna_pos, False, False),
        ("M3_contact_water_adm", base_water_pos if len(base_water_pos) >= 3 else all_dna_pos, True, False),
        ("M3b_all_dna_contact_adm", all_dna_pos if len(all_dna_pos) >= 4 else all_pos, True, False),
        ("M4_shuffled_null", base_water_pos if len(base_water_pos) >= 3 else all_dna_pos, True, True),
    ]
    for name, plist, use_adm, is_null in specs:
        Xp = np.stack([enc_pos(d["dbd"], plist) for d in dataset], axis=0)
        if is_null:
            Xp = Xp[np.random.default_rng(seed + 99).permutation(len(Xp))]
        Xp_t = torch.from_numpy(Xp)
        oof, tr_m = [], []
        for f in range(n_folds):
            tr = np.nonzero(folds != f)[0]
            te = np.nonzero(folds == f)[0]
            torch.manual_seed(seed + f * 17)
            model = ContactFactorizedThermoADM(Xp.shape[1], use_adm=use_adm, thermo_split=False, hidden=32)
            opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=2.5e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=70)
            for _ in range(70):
                model.train()
                opt.zero_grad(set_to_none=True)
                eh, _ = model.predict_tables(Xp_t[tr])
                loss = torch.zeros(())
                for lk, idx in enumerate(tr):
                    xm, xd, yl = kmer_tensors[idx]
                    xdna = torch.cat([xm, xd], dim=-1) if use_adm else xm
                    loss = loss + pairwise_rank_and_mse_loss(xdna @ eh[lk], yl)
                (loss / len(tr)).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
            model.eval()
            with torch.no_grad():
                eh_all, _ = model.predict_tables(Xp_t)
                for idx in te:
                    xm, xd, _ = kmer_tensors[idx]
                    xdna = torch.cat([xm, xd], dim=-1) if use_adm else xm
                    oof.append(eval_p(dataset[idx], (xdna @ eh_all[idx]).numpy()))
                for idx in tr[:15]:
                    xm, xd, _ = kmer_tensors[idx]
                    xdna = torch.cat([xm, xd], dim=-1) if use_adm else xm
                    tr_m.append(eval_p(dataset[idx], (xdna @ eh_all[idx]).numpy()))
        res[name] = {
            "n_pos": len(plist),
            "test_spearman": round(float(np.mean([x["spearman"] for x in oof])), 4),
            "test_pearson": round(float(np.mean([x["pearson"] for x in oof])), 4),
            "test_top10_recall": round(float(np.mean([x["top10_recall"] for x in oof])), 4),
            "train_spearman": round(float(np.mean([x["spearman"] for x in tr_m])), 4),
            "overfit_gap": round(float(np.mean([x["spearman"] for x in tr_m]) - np.mean([x["spearman"] for x in oof])), 4),
        }

    out = {
        "family": fam,
        "n_genes": len(dataset),
        "n_clusters_65pct": n_cl,
        "fold_sizes": fcnt,
        "base_water_positions": base_water_pos,
        "all_dna_positions": all_dna_pos,
        "pdb_info": pdb_info,
        "models": res,
    }
    print(f"\n=== FAMILY {fam} (n_genes={len(dataset)}, clusters={n_cl}, water_pos={base_water_pos}) ===")
    for k, v in res.items():
        print(f"  {k:26s}: {v}")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--osmala-xlsx", type=Path, required=True)
    p.add_argument("--s2a-zip", type=Path, required=True)
    p.add_argument("--cif-cache", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    s4 = read_xlsx_sheet(args.osmala_xlsx, 4)
    hdr = s4[0]
    s4_rows = [dict(zip(hdr, r + [""] * (len(hdr) - len(r)))) for r in s4[1:] if any(r)]

    all_res = {}
    for fam in ("bHLH", "Ets", "bZIP"):
        all_res[fam] = run_family(fam, s4_rows, args.s2a_zip, args.cif_cache, seed=args.seed)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(all_res, indent=2) + "\n")


if __name__ == "__main__":
    main()
