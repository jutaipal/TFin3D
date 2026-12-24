#!/usr/bin/env python3
"""Real biological heterodimer benchmark: validate independent single-TF PFMC2 v0.3 footprints
and differentiable C=10 / Boltzmann kernels against 9 iconic TF-TF-DNA heterodimer crystal
complexes (zero PDB leakage: single-TF footprints come from separate PDB structures!).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmark_footprint_cooccupancy import _count_clashes, _screw_transform_coords
from diff_footprint import continuous_pair_clash_score
from dna_motif_vector import pwm_from_pfm, read_pfm, unit
from footprint import _heavy_atom_coords, read_pfmc2_footprint, score_pair_cooccupancy
from generate_pfmc2 import BASES, RCSB, _all_dna_strand, _detect_pdb_duplexes, fetch, get_json, read_cif
from partial_alignment import partial_hits

# 8 iconic TF-TF-DNA heterodimer complexes, each paired with INDEPENDENT MONOMER single-TF v0.3 footprints!
# Every single-TF footprint comes from a DIFFERENT PDB than the heterodimer crystal!
HETERODIMER_PANEL = [
    dict(
        name="SOX2+POU2F1 (FGF4)",
        pdb="1GT0",
        tf_a="SOX4", pfmc2_a="atlas_v03/tier2/SOX4_ID-3423/SOX4_3U2B_t2.pfmc2",
        tf_b="POU2F3", pfmc2_b="atlas_v03/tier1/POU2F3_ID-3615/POU2F3_9PFN.pfmc2",
        kw_a=("SOX", "HMG", "SRY"), kw_b=("POU", "OCT", "HOMEOBOX"),
    ),
    dict(
        name="SOX2+POU5F1 (UTF1)",
        pdb="6HT5",
        tf_a="SOX4", pfmc2_a="atlas_v03/tier2/SOX4_ID-3423/SOX4_3U2B_t2.pfmc2",
        tf_b="POU2F3", pfmc2_b="atlas_v03/tier1/POU2F3_ID-3615/POU2F3_9PFN.pfmc2",
        kw_a=("SOX", "HMG", "SRY"), kw_b=("POU", "OCT", "HOMEOBOX"),
    ),
    dict(
        name="FOXO1+ETS1",
        pdb="4LG0",
        tf_a="FOXJ2", pfmc2_a="atlas_v03/tier3/FOXJ2_ID-0418/FOXJ2_8BZM_t3.pfmc2",
        tf_b="ELK1", pfmc2_b="atlas_v03/tier1/ELK1_ID-0088/ELK1_1DUX_mode01.pfmc2",
        kw_a=("FOX", "FORKHEAD"), kw_b=("ETS", "C-ETS"),
    ),
    dict(
        name="NFAT+FOS/JUN (ARRE2)",
        pdb="1A02",
        tf_a="NFATC3", pfmc2_a="atlas_v03/tier3/NFATC3_ID-3680/NFATC3_1IMH_t3.pfmc2",
        tf_b="MAFG", pfmc2_b="atlas_v03/tier1/MAFG_ID-3266/MAFG_7X5E.pfmc2",
        kw_a=("NFAT", "NUCLEAR FACTOR OF ACTIVATED"), kw_b=("FOS", "JUN", "AP-1"),
    ),
    dict(
        name="PBX1+HOXA9",
        pdb="1PUF",
        tf_a="PBX1", pfmc2_a="atlas_v03/tier1/PBX1_ID-3090/PBX1_1B72.pfmc2",
        tf_b="CDX2", pfmc2_b="atlas_v03/tier1/CDX2_ID-2972/CDX2_6ES2.pfmc2",
        kw_a=("PBX", "PRE-B-CELL"), kw_b=("HOX", "HOMEOBOX"),
    ),
    dict(
        name="RXRA+RARA (DR5)",
        pdb="1DSZ",
        tf_a="NR2C2", pfmc2_a="atlas_v03/tier1/NR2C2_ID-3519/NR2C2_7XV6_mode02.pfmc2",
        tf_b="RARA", pfmc2_b="atlas_v03/tier1/RARA_ID-3538/RARA_6XWG.pfmc2",
        kw_a=("RXR", "RETINOID X"), kw_b=("RAR", "RETINOIC ACID"),
    ),
    dict(
        name="RXRA+THRB (DR4)",
        pdb="2NLL",
        tf_a="NR2C2", pfmc2_a="atlas_v03/tier1/NR2C2_ID-3519/NR2C2_7XV6_mode02.pfmc2",
        tf_b="RARA", pfmc2_b="atlas_v03/tier1/RARA_ID-3538/RARA_6XWG.pfmc2",
        kw_a=("RXR", "RETINOID X", "RETINOIC ACID"), kw_b=("THYROID", "THR"),
    ),
]


def _read_pfm_from_pfmc2(path):
    lines = Path(path).read_text().splitlines()
    return np.array([[float(x) for x in lines[r].split("\t")] for r in range(4)], dtype=float)


def _find_entity_chains(pdb, cache, keywords):
    """Find auth_asym_ids for polymer entities whose description/gene matches any keyword."""
    entry = get_json(RCSB + f"entry/{pdb}", cache / f"{pdb}_entry.json")
    n_ent = int(entry.get("rcsb_entry_info", {}).get("polymer_entity_count", 0))
    matched_chains = []
    for eid in range(1, n_ent + 1):
        ej = get_json(RCSB + f"polymer_entity/{pdb}/{eid}", cache / f"{pdb}_{eid}.json")
        if ej.get("entity_poly", {}).get("type") != "polypeptide(L)":
            continue
        desc = (ej.get("rcsb_polymer_entity", {}).get("pdbx_description") or "").upper()
        genes = " ".join(
            (g.get("value") or "").upper()
            for o in (ej.get("rcsb_entity_source_organism") or [])
            for g in (o.get("rcsb_gene_name") or [])
        )
        blob = desc + " " + genes
        if any(kw in blob for kw in keywords):
            matched_chains.extend(ej["rcsb_polymer_entity_container_identifiers"]["auth_asym_ids"])
    return matched_chains


def _locate_tf_on_duplex(chains, dup, prot_cid, pfm):
    """Locate (g_start_1based, strand, score, contact_bp_com) of a TF chain on duplex (chain1, chain2).

    Picks the highest-scoring PFM alignment on chain1 ('+') or chain2 ('-') whose 3D motif window
    is physically contacted by prot_cid (heavy-atom distance <= 5.0 A and closest to protein COM!).
    """
    pwm = pwm_from_pfm(pfm)
    w = pfm.shape[1]
    prot_xyz = _heavy_atom_coords(chains[prot_cid])
    prot_com = prot_xyz.mean(axis=0)

    c1_id, c2_id = dup["chain1"], dup["chain2"]
    s1 = _all_dna_strand(chains, c1_id)  # list of (key, res, atoms) 5'->3'
    s2 = _all_dna_strand(chains, c2_id)
    n1 = dup["strand1_nucs"]
    n2 = dup["strand2_nucs"]
    seq1 = dup["seq1"]
    seq2 = dup["seq2"]
    idx1_by_nid = {nid: i for i, nid in enumerate(n1)}
    idx2_by_nid = {nid: i for i, nid in enumerate(n2)}

    # Build paired C1' midpoints along strand1 (g = 1..L_dup)
    pairs = [(idx1_by_nid[a], idx2_by_nid[b]) for a, b, _ in dup["pairs"] if a in idx1_by_nid and b in idx2_by_nid]
    bp = np.array([(s1[i1][2]["C1'"][0] + s2[i2][2]["C1'"][0]) / 2.0 for i1, i2 in pairs])
    # PCA helical axis oriented 5'->3' along strand1
    _, _, vt = np.linalg.svd(bp - bp.mean(axis=0))
    ez = unit(vt[0])
    if np.dot(bp[-1] - bp[0], ez) < 0:
        ez = -ez

    # Map strand1 indices i1 -> 1-based genomic index g (1..n_pairs), and strand2 i2 -> same g!
    i1_to_g = {i1: g + 1 for g, (i1, _) in enumerate(pairs)}
    i2_to_g = {i2: g + 1 for g, (_, i2) in enumerate(pairs)}

    # Also find protein COM projection onto bp (expected genomic center of binding!)
    z_bp = (bp - bp[0]) @ ez
    z_com = float((prot_com - bp[0]) @ ez)
    g_com = float(np.interp(z_com, z_bp, np.arange(1, len(bp) + 1)))

    cands = []
    for strand, seq, sres, idx_to_g in [("+", seq1, s1, i1_to_g), ("-", seq2, s2, i2_to_g)]:
        hits = partial_hits([(strand, seq)], pwm, min_overlap=min(6, w), min_information_fraction=0.6)
        for h in hits:
            off = h["offset"]
            # Collect DNA heavy atoms in matched window + compute genomic window start on '+' strand
            gs = []
            win_pts = []
            for mcol in range(w):
                si = off + mcol
                if 0 <= si < len(sres):
                    if si in idx_to_g:
                        gs.append((mcol + 1, idx_to_g[si]))
                    for _, v in sres[si][2].items():
                        if v[1] != "H":
                            win_pts.append(v[0])
            if not gs or not win_pts:
                continue
            win_arr = np.asarray(win_pts, dtype=float)
            min_d = float(np.linalg.norm(prot_xyz[:, None, :] - win_arr[None, :, :], axis=2).min())
            if min_d > 5.0:
                continue
            # Infer 1-based '+' strand genomic start g_start of the W-bp window
            if strand == "+":
                # mcol (1..w) sits at g = g_start + (mcol - 1)
                g_start = float(np.median([g - (mc - 1) for mc, g in gs]))
            else:
                # mcol (1..w) sits at g = g_start + (w - mcol)
                g_start = float(np.median([g - (w - mc) for mc, g in gs]))
            g_center = g_start + 0.5 * (w - 1.0)
            dist_com = abs(g_center - g_com)
            if dist_com > 7.0:
                continue
            # Rank primarily by PWM score (within physical proximity of protein COM!)
            cands.append((h["score"] - 0.5 * dist_com, h["score"], dist_com, g_start, strand, h["matched"], min_d))

    if not cands:
        return None
    cands.sort(key=lambda x: -x[0])
    _, score, dist_com, g_start, strand, matched, min_d = cands[0]
    return dict(
        g_start=g_start, strand=strand, score_bits=round(score, 2),
        dist_com_bp=round(dist_com, 2), g_com=round(g_com, 2),
        matched=matched, min_d=round(min_d, 2), ez=ez, p_axis=bp.mean(axis=0),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("diff_footprint_pilot"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    shifts = [0, -6, -4, -3, -2, -1, 1, 2, 3, 4, 6]
    all_records = []
    native_summary = []

    print(f"{'Heterodimer':24s} {'PDB':4s} {'Chains':7s} {'dG_ctr':>6s} {'Str':4s} | {'AtomCl':>6s} | {'PFM_ov':>6s} | {'v03_bal':>14s} | {'v03_str':>14s} | {'DiffC6':>6s} {'DiffC10':>7s}")
    print("-" * 116)

    for item in HETERODIMER_PANEL:
        pdb = item["pdb"]
        cif_path = args.cache / f"{pdb}.cif"
        if not cif_path.exists():
            fetch(f"https://files.rcsb.org/download/{pdb}.cif", cif_path)
        chains = read_cif(cif_path)
        duplexes = _detect_pdb_duplexes(chains)
        if not duplexes:
            print(f"SKIP {item['name']} ({pdb}): no duplex detected")
            continue

        cands_a = _find_entity_chains(pdb, args.cache, item["kw_a"])
        cands_b = _find_entity_chains(pdb, args.cache, item["kw_b"])
        # Pick duplex + distinct contacting chain pair (pa in cands_a, pb in cands_b) closest to each other
        best_setup = None
        for dup in duplexes:
            dna_pts = np.vstack([_heavy_atom_coords(chains[dup["chain1"]]), _heavy_atom_coords(chains[dup["chain2"]])])
            for pa in cands_a:
                if pa not in chains:
                    continue
                pts_a = _heavy_atom_coords(chains[pa])
                if len(pts_a) == 0:
                    continue
                da = float(np.linalg.norm(pts_a[:, None, :] - dna_pts[None, :, :], axis=2).min())
                if da > 4.5:
                    continue
                for pb in cands_b:
                    if pb == pa or pb not in chains:
                        continue
                    pts_b = _heavy_atom_coords(chains[pb])
                    if len(pts_b) == 0:
                        continue
                    db = float(np.linalg.norm(pts_b[:, None, :] - dna_pts[None, :, :], axis=2).min())
                    if db > 4.5:
                        continue
                    d_ab = float(np.linalg.norm(pts_a.mean(axis=0) - pts_b.mean(axis=0)))
                    if best_setup is None or d_ab < best_setup[0]:
                        best_setup = (d_ab, dup, pa, pb, pts_a, pts_b)

        if best_setup is None:
            print(f"SKIP {item['name']} ({pdb}): no contacting chain pair found (a={cands_a}, b={cands_b})")
            continue
        _, dup, pa, pb, pts_a, pts_b = best_setup

        pfm_a = _read_pfm_from_pfmc2(item["pfmc2_a"])
        pfm_b = _read_pfm_from_pfmc2(item["pfmc2_b"])
        fp_a = read_pfmc2_footprint(item["pfmc2_a"])
        fp_b = read_pfmc2_footprint(item["pfmc2_b"])

        loc_a = _locate_tf_on_duplex(chains, dup, pa, pfm_a)
        loc_b = _locate_tf_on_duplex(chains, dup, pb, pfm_b)
        if loc_a is None or loc_b is None:
            print(f"SKIP {item['name']} ({pdb}): could not map single-TF PFM (loc_a={loc_a is not None}, loc_b={loc_b is not None})")
            continue

        wa, wb = fp_a["width"], fp_b["width"]
        ga0, sa = loc_a["g_start"], loc_a["strand"]
        gb0, sb = loc_b["g_start"], loc_b["strand"]
        dg_ctr = (gb0 + 0.5 * (wb - 1.0)) - (ga0 + 0.5 * (wa - 1.0))

        for sh in shifts:
            pts_b_sh = pts_b if sh == 0 else _screw_transform_coords(pts_b, loc_a["p_axis"], loc_a["ez"], sh)
            n_cl = _count_clashes(pts_a, pts_b_sh, cut_A=2.5)
            gb = gb0 + sh
            sc_bal = score_pair_cooccupancy(fp_a, ga0, sa, fp_b, gb, sb, mode="balanced")
            sc_str = score_pair_cooccupancy(fp_a, ga0, sa, fp_b, gb, sb, mode="strict")
            sc_diff = continuous_pair_clash_score(fp_a, ga0, sa, fp_b, gb, sb, half_window=12)
            pfm_ov = max(0.0, min(ga0 + wa - 1.0, gb + wb - 1.0) - max(ga0, gb) + 1.0)
            rec = dict(
                name=item["name"], pdb=pdb, chains=f"{pa}-{pb}", tf_a=item["tf_a"], tf_b=item["tf_b"],
                shift=sh, dg_ctr=round(dg_ctr + sh, 1), strands=f"{sa}/{sb}",
                n_atomic_clashes=n_cl, pfm_ov=round(pfm_ov, 1),
                bal_clash=sc_bal["is_clash"], bal_status=sc_bal["status"],
                str_clash=sc_str["is_clash"], str_status=sc_str["status"],
                opp_grv_bp=sc_bal["opposite_groove_bp"], grv_cl_bp=sc_bal["groove_clash_bp"],
                dna_ov=sc_bal["dna_overlap_bp"], phi_ov=sc_bal["phi_overlap_deg"],
                diff_c6=round(sc_diff["body_overlap"], 3),
                diff_c10=round(sc_diff["clash_energy"], 3),
            )
            all_records.append(rec)
            if sh == 0:
                native_summary.append(rec)
                print(
                    f"{item['name']:24s} {pdb:4s} {pa+'-'+pb:7s} {dg_ctr:+6.1f} {sa+'/'+sb:4s} | "
                    f"{n_cl:6d} | {pfm_ov:6.1f} | {sc_bal['status']:>14s} | {sc_str['status']:>14s} | "
                    f"{sc_diff['body_overlap']:6.2f} {sc_diff['clash_energy']:7.2f}"
                )

    pos = [r for r in all_records if r["n_atomic_clashes"] >= 10]
    neg = [r for r in all_records if r["n_atomic_clashes"] == 0]
    nat = native_summary

    def auroc(sp, sn):
        sp, sn = np.asarray(sp), np.asarray(sn)
        return float(np.mean(sp[:, None] > sn[None, :]) + 0.5 * np.mean(sp[:, None] == sn[None, :]))

    def report(fn, label):
        tp = sum(1 for r in pos if fn(r))
        tn = sum(1 for r in neg if not fn(r))
        nk = sum(1 for r in nat if not fn(r))
        sens = 100.0 * tp / max(1, len(pos))
        spec = 100.0 * tn / max(1, len(neg))
        prec = 100.0 * tp / max(1, tp + len(neg) - tn)
        f1 = 2 * sens * prec / max(1e-9, sens + prec)
        print(f"  {label:38s} | Sens={sens:5.1f}% ({tp:2d}/{len(pos):2d}) | Spec={spec:5.1f}% ({tn:2d}/{len(neg):2d}) | NativeHetOK={100*nk/max(1,len(nat)):5.1f}% ({nk}/{len(nat)}) | F1={f1:5.1f}%")
        return dict(name=label, sens=round(sens, 2), spec=round(spec, 2), nat_ok=nk, nat=len(nat), f1=round(f1, 2))

    print(f"\n=== HETERODIMER BENCHMARK (n_complexes={len(nat)}, pos={len(pos)}, neg={len(neg)}) ===")
    metrics = [
        report(lambda r: r["pfm_ov"] >= 1.0, "Baseline 1a: 1D PFM overlap >=1bp"),
        report(lambda r: r["pfm_ov"] >= 3.0, "Baseline 1b: 1D PFM overlap >=3bp"),
        report(lambda r: r["dna_ov"] >= 2.0, "Baseline 2:  1D DNA-contact >=2bp"),
        report(lambda r: r["bal_clash"], "PFMC2 v0.3 Hybrid (balanced)"),
        report(lambda r: r["str_clash"], "PFMC2 v0.3 Hybrid (strict)"),
    ]
    auc_c6 = auroc([r["diff_c6"] for r in pos], [r["diff_c6"] for r in neg])
    auc_c10 = auroc([r["diff_c10"] for r in pos], [r["diff_c10"] for r in neg])
    print(f"  Continuous differentiable AUROC: Diff C=6 body = {auc_c6:.3f}, Diff C=10 dual-shell = {auc_c10:.3f}")

    (args.out / "heterodimer_benchmark.json").write_text(
        json.dumps(dict(metrics=metrics, auroc_c6=round(auc_c6, 4), auroc_c10=round(auc_c10, 4), native=native_summary, records=all_records), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
