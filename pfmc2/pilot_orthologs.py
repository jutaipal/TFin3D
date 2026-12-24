#!/usr/bin/env python3
"""Inexpensive Tier-2 (ortholog, evidence=2) pilot on known validation pairs and missing human TFs.

Verifies DBD sequence identity against the human UniProt protein, runs the exact DNAproDB-first
PFMC2 geometry + contact extraction on the mammalian ortholog PDB, and compares against human
experimental ground truth where available.
"""
import argparse
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
from Bio.Align import PairwiseAligner, substitution_matrices

from dna_motif_vector import calculate_paired_geometry, pwm_from_pfm, read_pfm
from dnaprodb_inventory import extract_interface_duplexes, inventory, parse_dnaprodb_id
from generate_pfmc2 import (
    BASES,
    RCSB,
    _heavy_atom_distance,
    _lookup_residue,
    _protein_residues,
    choose_motif,
    contact_rows_dnaprodb,
    get_json,
    load_coordinates,
    load_dnaprodb,
    resolve_human_uniprot,
)
from homology_transfer import AA3_TO_1, circular_diff_deg
from partial_alignment import calibrate_with_shuffled_pfms, partial_hits


def fetch_human_uniprot_seq(acc, cache):
    import os, threading, time
    from urllib.error import HTTPError
    p = cache / f"uniprot_seq_{acc}.fasta"
    if not p.exists():
        url = f"https://rest.uniprot.org/uniprotkb/{acc}.fasta"
        for attempt in range(5):
            try:
                data = urlopen(url, timeout=30).read()
                tmp = p.with_name(f".{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
                tmp.write_bytes(data)
                os.replace(tmp, p)
                break
            except HTTPError as ex:
                if ex.code in (429, 500, 502, 503) and attempt < 4:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise
    lines = [l.strip() for l in p.read_text().splitlines() if l.strip() and not l.startswith(">")]
    return "".join(lines)


def dbd_identity_to_human(human_seq, chain_dict):
    """Local BLOSUM62 sequence identity of observed PDB protein chain against full human UniProt."""
    obs = [AA3_TO_1[res] for _, (res, ats) in chain_dict.items() if res in AA3_TO_1 and "CA" in ats]
    obs_seq = "".join(obs)
    if len(obs_seq) < 15:
        return 0.0, 0
    aligner = PairwiseAligner()
    aligner.mode = "local"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5
    best = aligner.align(human_seq, obs_seq)[0]
    hb, ob = best.aligned
    matched = ident = 0
    for (hs, he), (os_, oe) in zip(hb, ob):
        for hi, oi in zip(range(hs, he), range(os_, oe)):
            matched += 1
            if human_seq[hi] == obs_seq[oi]:
                ident += 1
    return (ident / matched if matched else 0.0), matched


def evaluate_ortholog(tf, motif_id, ortho_pdb, entity_num, cache, human_ref=None):
    motif, pfm_path = choose_motif(tf, cache, motif_id)
    matrix = read_pfm(pfm_path)
    pwm = pwm_from_pfm(matrix)
    width = matrix.shape[1]
    accs = resolve_human_uniprot(tf, cache)
    human_seq = fetch_human_uniprot_seq(accs[0], cache)

    eid = f"{ortho_pdb}_{entity_num}"
    e_json = get_json(RCSB + f"polymer_entity/{ortho_pdb}/{entity_num}", cache / f"{eid}.json")
    orgs = [(o.get("ncbi_taxonomy_id"), o.get("ncbi_scientific_name")) for o in e_json.get("rcsb_entity_source_organism") or []]
    auth_prots = list(e_json["rcsb_polymer_entity_container_identifiers"]["auth_asym_ids"])

    db, _, db_err = load_dnaprodb(ortho_pdb, cache)
    if db is None:
        return dict(tf=tf, motif_id=motif_id, ortho_pdb=ortho_pdb, status=f"no_dnaprodb:{db_err}")
    inv = inventory(db)
    chains, coord_src, resolved, coord_err = load_coordinates(ortho_pdb, cache, db=db)
    ac = db["meta_data"]["assembly_chains"]
    target_prots = {pch for pch, auth in ac.items() if auth in auth_prots}

    best_mode = None
    for iface in inv["interfaces"]:
        if iface["model"] != 1 or not (set(iface["protein_chains"]) & target_prots):
            continue
        for dup in extract_interface_duplexes(db, iface):
            def build_s(dch):
                c_obj = next(c for c in db["dna"]["chains"] if c["id"] == dch)
                nids = list(c_obj["nucleotide_ids"])
                nb = {n["id"]: n for n in db["dna"]["nucleotides"]}
                acid = resolved["dna_map"].get(dch)
                ad = chains.get(acid, {}) if acid else {}
                seq = "".join(BASES.get(nb.get(nid, {}).get("name", ""), "N") for nid in nids)
                sres = []
                for nid in nids:
                    _, k = parse_dnaprodb_id(nid)
                    fk, ev = _lookup_residue(ad, k)
                    sres.append((fk, ev[0], ev[1]) if ev else (k, nb.get(nid, {}).get("name", ""), {}))
                return nids, seq, sres

            nids1, seq1, sres1 = build_s(dup["chain1"])
            nids2, seq2, sres2 = build_s(dup["chain2"])
            idx1 = {n: i for i, n in enumerate(nids1)}
            idx2 = {n: i for i, n in enumerate(nids2)}
            pf1 = {p1: (p2, m) for p1, p2, m in dup["pairs"]}
            pf2 = {p2: (p1, m) for p1, p2, m in dup["pairs"]}
            seqs = [(dup["chain1"], seq1), (dup["chain2"], seq2)]
            hits = partial_hits(seqs, pwm, min_overlap=6, min_information_fraction=0.7)
            if not hits:
                continue
            for pch in sorted(set(iface["protein_chains"]) & target_prots):
                apch = resolved["protein_map"].get(pch)
                if not apch:
                    continue
                prot_res = _protein_residues(chains, apch)
                seq_id, aln_len = dbd_identity_to_human(human_seq, chains[apch])
                for h in hits:
                    if h["score"] < 0:
                        break
                    h["width"] = width
                    is_c1 = h["chain"] == dup["chain1"]
                    m_nids, m_sres, p_sres = (nids1, sres1, sres2) if is_c1 else (nids2, sres2, sres1)
                    p_idx, p_lookup = (idx2, pf1) if is_c1 else (idx1, pf2)
                    ws, we = h["offset"] + h["motif_start"], h["offset"] + h["motif_end"]
                    wres = list(m_sres[ws:we])
                    for nid in m_nids[ws:we]:
                        if nid in p_lookup and p_lookup[nid][0] in p_idx:
                            wres.append(p_sres[p_idx[p_lookup[nid][0]]])
                    if _heavy_atom_distance(prot_res, wres) > 4.0:
                        continue
                    paired = []
                    for im, fnid in enumerate(m_nids):
                        if fnid in p_lookup and p_lookup[fnid][0] in p_idx:
                            rnid = p_lookup[fnid][0]
                            fk, fr, fa = m_sres[im]
                            rk, rr, ra = p_sres[p_idx[rnid]]
                            paired.append((im, fk, fr, fa, rk, rr, ra))
                    g = calculate_paired_geometry(
                        m_sres, paired, prot_res,
                        chain_id=h["chain"], partner_chain_id=dup["chain2"] if is_c1 else dup["chain1"],
                        offset=h["offset"], width=width, motif_start=h["motif_start"], motif_end=h["motif_end"],
                        matched=h["matched"], matched_padded=h["matched_padded"], score=h["score"],
                    )
                    rows, _, _, _ = contact_rows_dnaprodb(db, dup, h, m_nids, p_lookup, pch, iface)
                    known_base = sum(1 for r in (4, 5, 6, 7) for x in rows[r] if x != "ND")
                    hb = sum(int(x) for r in (4, 5, 6, 7) for x in rows[r] if x != "ND")
                    cal = calibrate_with_shuffled_pfms(h["score"], seqs, matrix, n_shuffles=200, seed=42)
                    cand = dict(
                        tf=tf, motif_id=motif_id, ortho_pdb=ortho_pdb, organism=orgs[0][1] if orgs else "ND",
                        dbd_seq_id_to_human=round(seq_id, 4), dbd_aligned_len=aln_len,
                        score_bits=round(h["score"], 3), empirical_p=round(cal["empirical_p"], 4),
                        is_partial=h["is_partial"], matched=h["matched_padded"],
                        pfm_position=round(g["pfm_position"], 3), phi=round(g["phi"], 2),
                        r=round(g["r"], 2), axis_rms_A=round(g["axis_rms_A"], 2),
                        anchor_offset_bp=g["extrapolated_bp"], known_base_cells=known_base,
                        possible_base_cells=4 * width, direct_base_hbonds=hb,
                        status="mapped",
                    )
                    if best_mode is None or (cand["score_bits"], cand["direct_base_hbonds"]) > (best_mode["score_bits"], best_mode["direct_base_hbonds"]):
                        best_mode = cand
                    break
    if best_mode is None:
        return dict(tf=tf, motif_id=motif_id, ortho_pdb=ortho_pdb, status="unmapped")
    if human_ref is not None:
        # Compare against closest human mode
        ref_best = min(
            human_ref,
            key=lambda rm: abs(rm[0] - best_mode["pfm_position"]) * 34.3 + circular_diff_deg(rm[1], best_mode["phi"]),
        )
        best_mode["human_ref_pos"] = ref_best[0]
        best_mode["human_ref_phi"] = ref_best[1]
        best_mode["d_pos_vs_human"] = round(abs(best_mode["pfm_position"] - ref_best[0]), 3)
        best_mode["d_phi_vs_human"] = round(circular_diff_deg(best_mode["phi"], ref_best[1]), 2)
    return best_mode


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--out", default="pfmc2/homology_pilot/ortholog_pilot.json")
    a = p.parse_args()
    cache = Path(a.cache_dir)
    cases = [
        # Known human TFs (validation against human experimental truth from catalogue_v4)
        ("SPI1",  "ID-0123", "1PUE", 3, [(8.837, 349.96)]),
        ("NFKB1", "ID-0189", "1LE5", 4, [(8.968, 29.87), (5.032, 199.71)]),
        ("GATA3", "ID-3823", "3DFV", 3, [(5.17, 130.5)]),  # will check exact human 4HCA below
        # Missing / modified-only human TFs from 20-TF pilot
        ("SOX4",  "ID-3423", "3U2B", 3, None),
        ("TBX21", "ID-0276", "5T1J", 1, None),
        ("EGR1",  "ID-0003", "1AAY", 3, None),
    ]
    # Load exact human ground truth from catalogue_v4 where available
    summary = json.loads(Path("pfmc2/catalogue_v4/run/summary.json").read_text())
    ref_map = {}
    for r in summary:
        pts = []
        for st in (r.get("summary") or {}).get("structures") or []:
            for m in st.get("modes") or []:
                if m.get("geometry_status") == "ok" and m.get("empirical_p") is not None and m["empirical_p"] <= 0.05 and 1 <= m["pfm_position"] <= (r.get("summary") or {}).get("motif_width", 0):
                    pts.append((m["pfm_position"], m["phi"]))
        if pts:
            ref_map[(r["tf"], r["motif_id"])] = pts

    out = []
    for tf, mid, pdb, ent, fallback_ref in cases:
        href = ref_map.get((tf, mid), fallback_ref)
        res = evaluate_ortholog(tf, mid, pdb, ent, cache, human_ref=href)
        out.append(res)
        print(json.dumps(res))
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
