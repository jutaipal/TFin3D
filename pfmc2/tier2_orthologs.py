#!/usr/bin/env python3
"""Tier-2 mammalian/vertebrate ortholog (evidence_flag=2) PFMC2 v0.2 extractor.

Searches RCSB by sequence similarity (>=90% identity) against reviewed human UniProt
sequences for human HT-SELEX motifs lacking a clean calibrated Tier-1 human structure.
Enforces strict ortholog verification (non-human organism, >=90% DBD identity and gene-name
agreement, or >=95% identity without conflicting paralog gene names) so paralogs are not
mislabeled as orthologs. Emits validated 23-row PFMC2 v0.2 files with evidence_flag=2.
"""
import argparse
import csv
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import Bio
import numpy as np

from dna_motif_vector import BASES, calculate_paired_geometry, pwm_from_pfm, read_pfm
from dnaprodb_inventory import extract_interface_duplexes, inventory, parse_dnaprodb_id
from footprint import compute_structural_footprint
from generate_pfmc2 import (
    FORMAT_VERSION,
    RCSB,
    ROOT,
    VERSION,
    _atomic_write_bytes,
    _build_nucleotide_mapping,
    _classify_ambiguity,
    _cluster_symmetry_modes,
    _heavy_atom_distance,
    _lookup_residue,
    _protein_residues,
    _select_orientations,
    _write_pfmc2,
    choose_motif,
    contact_rows_dnaprodb,
    get_json,
    load_coordinates,
    load_dnaprodb,
    resolve_human_uniprot,
)
from homology_transfer import AA3_TO_1
from partial_alignment import calibrate_with_shuffled_pfms, partial_hits
from pilot_orthologs import dbd_identity_to_human, fetch_human_uniprot_seq


def _norm_gene(name):
    return re.sub(r"[^A-Z0-9]", "", (name or "").upper())


def search_ortholog_entities(tf, human_seq, cache):
    """RCSB POST sequence search (>=90% identity, DNA>0), cached per human TF."""
    path = cache / f"seqsearch_ortho_{tf}.json"
    miss = path.with_suffix(".json.miss")
    if path.exists():
        data = json.loads(path.read_text())
        return [r["identifier"] for r in data.get("result_set", [])]
    if miss.exists():
        return []
    q = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "sequence",
                    "parameters": {
                        "evalue_cutoff": 1e-5,
                        "identity_cutoff": 0.90,
                        "sequence_type": "protein",
                        "value": human_seq,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.polymer_entity_count_DNA",
                        "operator": "greater",
                        "value": 0,
                    },
                },
            ],
        },
        "return_type": "polymer_entity",
        "request_options": {"paginate": {"start": 0, "rows": 25}},
    }
    req = Request(
        "https://search.rcsb.org/rcsbsearch/v2/query",
        data=json.dumps(q).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(req, timeout=35) as resp:
            raw = resp.read()
        if not raw or not raw.strip():
            _atomic_write_bytes(miss, b"empty\n")
            return []
        _atomic_write_bytes(path, raw)
        return [r["identifier"] for r in json.loads(raw).get("result_set", [])]
    except HTTPError as ex:
        if ex.code in (204, 404):
            _atomic_write_bytes(miss, f"HTTP {ex.code}\n".encode())
            return []
        raise


def verify_ortholog_entity(e_json, tf, known_tf_symbols):
    """Verify entity is a non-human organism and not a conflicting paralog gene."""
    orgs = e_json.get("rcsb_entity_source_organism") or []
    if not orgs:
        return False, "no_organism", None, False
    if any(o.get("ncbi_taxonomy_id") == 9606 for o in orgs):
        return False, "human_entity_not_tier2", None, False
    tf_norm = _norm_gene(tf)
    gene_norms = []
    for o in orgs:
        for g in o.get("rcsb_gene_name") or []:
            gn = _norm_gene(g.get("value"))
            if gn:
                gene_norms.append(gn)
    gene_match = tf_norm in gene_norms
    # Detect explicit paralog conflict (e.g. querying SOX10 but entity says SOX9; querying RUNX2 but entity says RUNX1)
    conflicting = [
        gn for gn in gene_norms
        if gn != tf_norm and (gn in known_tf_symbols or re.fullmatch(r"[A-Z]{2,6}\d+[A-Z]?", gn))
    ]
    if not gene_match and conflicting:
        return False, f"paralog_gene_conflict:{conflicting[:3]}", orgs[0], False
    return True, ("ortholog_gene_match" if gene_match else "ortholog_seq_only"), orgs[0], gene_match


def process_ortholog_motif(row, cache, out_root, known_tf_symbols, args):
    tf = row["tf"].upper()
    mid = row["motif_id"]
    out = out_root / f"{tf}_{mid}"
    out.mkdir(parents=True, exist_ok=True)
    motif, pfm_path = choose_motif(tf, cache, mid)
    matrix = read_pfm(pfm_path)
    pwm = pwm_from_pfm(matrix)
    width = matrix.shape[1]

    accs = resolve_human_uniprot(tf, cache)
    if not accs:
        summary = dict(tf=tf, motif_id=mid, family=row.get("family", ""), tier=2, status="no_uniprot", structures=[])
        (out / f"{tf}_{mid}_tier2.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary
    try:
        human_seq = fetch_human_uniprot_seq(accs[0], cache)
    except Exception as ex:
        summary = dict(tf=tf, motif_id=mid, family=row.get("family", ""), tier=2, status=f"uniprot_fasta_err:{ex}", structures=[])
        (out / f"{tf}_{mid}_tier2.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary

    candidates = search_ortholog_entities(tf, human_seq, cache)
    retained = []
    seen_pdbs = set()
    for eid in candidates:
        if len(retained) >= args.max_candidates:
            break
        pdb, ent = eid.split("_")
        if pdb in seen_pdbs:
            continue
        try:
            e_json = get_json(RCSB + f"polymer_entity/{pdb}/{ent}", cache / f"{eid}.json")
            ok_org, org_reason, org0, gene_match = verify_ortholog_entity(e_json, tf, known_tf_symbols)
            if not ok_org:
                continue
            entry = get_json(RCSB + f"entry/{pdb}", cache / f"{pdb}_entry.json")
            pmid = entry.get("rcsb_primary_citation", {}).get("pdbx_database_id_PubMed") or "ND"
            resolution = entry.get("rcsb_entry_info", {}).get("resolution_combined")
            res_A = (
                float(resolution[0])
                if isinstance(resolution, list) and resolution and resolution[0] is not None
                else None
            )
            auth_prots = list(e_json["rcsb_polymer_entity_container_identifiers"]["auth_asym_ids"])

            db, db_source, db_err = load_dnaprodb(pdb, cache)
            inv = inventory(db) if db is not None else None
            chains, coord_source, resolved, coord_err = load_coordinates(pdb, cache, db=db)
            if chains is None or db is None or inv is None:
                continue

            ac = db["meta_data"]["assembly_chains"]
            sym_flag = int(any(k != v for k, v in ac.items()))
            target_db_prots = {pch for pch, auth in ac.items() if auth in auth_prots}

            # Verify actual observed DBD sequence identity against human UniProt!
            chain_ids_by_prot = {}
            for pch in target_db_prots:
                apch = resolved["protein_map"].get(pch) if resolved else None
                if apch and apch in chains:
                    sid, alen = dbd_identity_to_human(human_seq, chains[apch])
                    min_id = 0.90 if gene_match else 0.95
                    if alen >= 40 and sid >= min_id:
                        chain_ids_by_prot[pch] = (apch, sid, alen)
            if not chain_ids_by_prot:
                continue

            seen_pdbs.add(pdb)
            m1_ifaces = [
                i for i in inv["interfaces"]
                if i["model"] == 1 and (set(i["protein_chains"]) & set(chain_ids_by_prot))
            ]
            modes = []
            for iface in m1_ifaces:
                for dup in extract_interface_duplexes(db, iface):
                    def build_s(dch):
                        c_obj = next((c for c in db["dna"]["chains"] if c["id"] == dch), None)
                        nids = list(c_obj["nucleotide_ids"]) if c_obj else []
                        nb = {n["id"]: n for n in db["dna"]["nucleotides"]}
                        acid = resolved["dna_map"].get(dch)
                        ad = chains.get(acid, {}) if acid else {}
                        seq = "".join(BASES.get(nb.get(nid, {}).get("name", ""), "N") for nid in nids)
                        sres = []
                        for nid in nids:
                            _, k = parse_dnaprodb_id(nid)
                            fk, ev = _lookup_residue(ad, k)
                            sres.append((fk, ev[0], ev[1]) if ev else (k, nb.get(nid, {}).get("name", ""), {}))
                        return nids, seq, sres, acid

                    nids1, seq1, sres1, asm_c1 = build_s(dup["chain1"])
                    nids2, seq2, sres2, asm_c2 = build_s(dup["chain2"])
                    if not nids1 or not nids2:
                        continue
                    idx1 = {n: i for i, n in enumerate(nids1)}
                    idx2 = {n: i for i, n in enumerate(nids2)}
                    pf1 = {p1: (p2, m) for p1, p2, m in dup["pairs"]}
                    pf2 = {p2: (p1, m) for p1, p2, m in dup["pairs"]}
                    seqs = [(dup["chain1"], seq1), (dup["chain2"], seq2)]
                    all_hits = partial_hits(seqs, pwm, min_overlap=6, min_information_fraction=0.7)
                    above = [h for h in all_hits if h["score"] >= -1e-9]
                    if not above:
                        continue
                    iface_nucs = {}
                    for inter in iface["source_interface"].get("nucleotide-residue_interactions", []):
                        iface_nucs.setdefault(inter["res_chain"], set()).add(inter["nuc_id"])
                    cal_cache = {}
                    distinct_scores = sorted({round(x["score"], 9) for x in all_hits}, reverse=True)
                    for pch in sorted(set(iface["protein_chains"]) & set(chain_ids_by_prot)):
                        apch, seq_id, aln_len = chain_ids_by_prot[pch]
                        prot_res = _protein_residues(chains, apch)
                        db_nucs = iface_nucs.get(pch, set())
                        contacting = []
                        for h in above:
                            h["width"] = width
                            is_c1 = h["chain"] == dup["chain1"]
                            m_nids, m_sres, p_sres = (nids1, sres1, sres2) if is_c1 else (nids2, sres2, sres1)
                            p_idx, p_lookup = (idx2, pf1) if is_c1 else (idx1, pf2)
                            ws, we = h["offset"] + h["motif_start"], h["offset"] + h["motif_end"]
                            win_nids = set(m_nids[ws:we])
                            win_pnids = {p_lookup[n][0] for n in win_nids if n in p_lookup}
                            dbc = len(db_nucs & (win_nids | win_pnids))
                            wres = list(m_sres[ws:we]) + [p_sres[p_idx[pn]] for pn in win_pnids if pn in p_idx]
                            md = _heavy_atom_distance(prot_res, wres) if prot_res and wres else float("inf")
                            if dbc > 0 or md <= 4.0:
                                contacting.append(dict(hit=h, db_contact_nucs=dbc, min_heavy_dist_A=md if np.isfinite(md) else None))
                        for sel in _select_orientations(contacting, 0.5):
                            h = sel["hit"]
                            is_c1 = h["chain"] == dup["chain1"]
                            m_chain = dup["chain1"] if is_c1 else dup["chain2"]
                            p_chain = dup["chain2"] if is_c1 else dup["chain1"]
                            m_nids, m_sres, p_sres = (nids1, sres1, sres2) if is_c1 else (nids2, sres2, sres1)
                            p_idx, p_lookup = (idx2, pf1) if is_c1 else (idx1, pf2)
                            paired = []
                            for im, fnid in enumerate(m_nids):
                                if fnid in p_lookup and p_lookup[fnid][0] in p_idx:
                                    rnid = p_lookup[fnid][0]
                                    fk, fr, fa = m_sres[im]
                                    rk, rr, ra = p_sres[p_idx[rnid]]
                                    paired.append((im, fk, fr, fa, rk, rr, ra))
                            geom = None
                            geom_status = "ok"
                            try:
                                geom = calculate_paired_geometry(
                                    m_sres, paired, prot_res,
                                    chain_id=m_chain, partner_chain_id=p_chain,
                                    offset=h["offset"], width=width, motif_start=h["motif_start"],
                                    motif_end=h["motif_end"], matched=h["matched"],
                                    matched_padded=h["matched_padded"], score=h["score"],
                                )
                            except Exception:
                                geom_status = "failed"
                            rows, sidecar, bonds, ann_status = contact_rows_dnaprodb(db, dup, h, m_nids, p_lookup, pch, iface)
                            hb = sum(int(x) for r in (4, 5, 6, 7) for x in rows[r] if x != "ND")
                            known_base = sum(1 for r in (4, 5, 6, 7) for x in rows[r] if x != "ND")
                            # Bystander filter
                            if geom is not None and (geom["pfm_position"] < 0.5 or geom["pfm_position"] > width + 0.5) and hb == 0:
                                continue
                            sk = round(h["score"], 8)
                            if sk not in cal_cache:
                                cal_cache[sk] = calibrate_with_shuffled_pfms(h["score"], seqs, matrix, n_shuffles=200, seed=42)
                            cal = cal_cache[sk]
                            next_s = next((s for s in distinct_scores if s < round(h["score"], 9) - 1e-9), None)
                            gap = float(h["score"] - next_s) if next_s is not None else None
                            modes.append(
                                dict(
                                    motif_chain=m_chain, partner_chain=p_chain, protein_chain=pch,
                                    asm_motif_chain=asm_c1 if is_c1 else asm_c2,
                                    asm_partner_chain=asm_c2 if is_c1 else asm_c1,
                                    asm_protein_chain=apch,
                                    author_protein_chain=ac.get(pch, pch),
                                    dbd_seq_id=seq_id, dbd_aln_len=aln_len,
                                    hit=h, score_gap_bits=gap, cal=cal,
                                    min_heavy_dist_A=sel["min_heavy_dist_A"],
                                    geometry=({k: float(geom[k]) if np.isfinite(geom[k]) else None for k in ("pfm_position", "phi", "r", "z", "z_DNA")} if geom else None),
                                    geom_obj=geom, geom_status=geom_status,
                                    rows=rows, sidecar=sidecar, bonds=bonds, ann_status=ann_status,
                                    known_base_cells=known_base, direct_base_hbonds=hb,
                                    nucleotide_mapping=_build_nucleotide_mapping(m_nids, p_lookup, h["offset"], width),
                                )
                            )

            modes.sort(key=lambda m: (-m["hit"]["score"], m["hit"]["is_partial"], m["protein_chain"], m["motif_chain"], m["hit"]["offset"]))
            n_clusters = _cluster_symmetry_modes(modes)
            hbplus_ver = db["meta_data"].get("program_versions", {}).get("hbplus", "ND")
            contact_prog_line = f"DNAproDB/HBPLUS\t{hbplus_ver}"

            mode_sums = []
            for idx, m in enumerate(modes, 1):
                suffix = "" if len(modes) == 1 else f"_mode{idx:02d}"
                prefix = out / f"{tf}_{pdb}_t2{suffix}"
                geom = m["geom_obj"]
                mf = dict(
                    score_bits=m["hit"]["score"], score_gap_bits=m["score_gap_bits"],
                    empirical_p=m["cal"]["empirical_p"], motif_start=int(m["hit"]["motif_start"]) + 1,
                    overlap_bp=int(m["hit"]["overlap_bp"]), min_heavy_dist_A=m["min_heavy_dist_A"],
                )
                sf = dict(
                    resolution_A=res_A,
                    n_paired_bp=int(geom["n_paired_bp"]) if geom else None,
                    axis_rms_A=float(geom["axis_rms_A"]) if geom and np.isfinite(geom["axis_rms_A"]) else None,
                    mean_rise_A=float(geom["mean_rise_A"]) if geom and np.isfinite(geom["mean_rise_A"]) else None,
                    symmetry_flag=sym_flag, total_modes=len(modes),
                    symmetry_group_size=m["symmetry_group_size"],
                )
                fp_obj = None
                if geom is not None and m["asm_motif_chain"] in chains and m["asm_partner_chain"] in chains and m["asm_protein_chain"] in chains:
                    try:
                        fp_obj = compute_structural_footprint(
                            geom["bp"], geom["c1"], geom["c2"], geom["basis"][2], geom["paired_columns"],
                            chains[m["asm_motif_chain"]], chains[m["asm_partner_chain"]], chains[m["asm_protein_chain"]],
                            width,
                        )
                    except Exception:
                        fp_obj = None
                _write_pfmc2(
                    prefix.with_suffix(".pfmc2"), matrix, m["rows"], m["geometry"], motif, pmid, pdb,
                    contact_prog_line, 1, m["motif_chain"], m["partner_chain"], m["protein_chain"],
                    int(geom["extrapolated_bp"]) if geom else "ND",
                    2,  # evidence_flag = 2 (ortholog!)
                    int(geom["pfm_position_reference"] != "observed_interpolation") if geom else "ND",
                    0,
                    geom_prog_line=f"dna_motif_vector\t{VERSION}" if geom else "ND\tND",
                    motif_fit=mf, struct_fit=sf, footprint=fp_obj,
                )
                prov = {
                    "tier": 2, "evidence_flag": 2, "motif": motif, "motif_source": ROOT,
                    "run_date": date.today().isoformat(), "PDB_entity": eid,
                    "ortholog_organism": org0.get("ncbi_scientific_name"),
                    "ortholog_taxonomy_id": org0.get("ncbi_taxonomy_id"),
                    "ortholog_verification": org_reason,
                    "dbd_seq_id_to_human": round(m["dbd_seq_id"], 4),
                    "dbd_aligned_len": m["dbd_aln_len"],
                    "uniprot_accessions": accs, "resolution_A": res_A,
                    "coordinate_source": coord_source, "symmetry_remapped": bool(sym_flag),
                    "annotation_source": "DNAproDB", "annotation_status": m["ann_status"],
                    "match": m["hit"]["matched"], "match_padded": m["hit"]["matched_padded"],
                    "score_bits": m["hit"]["score"], "score_gap_bits": m["score_gap_bits"],
                    "shuffled_calibration": m["cal"], "geometry_status": m["geom_status"],
                    "fit_stats": {"motif_fit": mf, "struct_fit": sf},
                    "footprint": fp_obj,
                    "chains": {
                        "motif_chain": m["motif_chain"], "partner_chain": m["partner_chain"],
                        "protein_chain": m["protein_chain"], "author_protein_chain": m["author_protein_chain"],
                        "asm_motif_chain": m["asm_motif_chain"], "asm_partner_chain": m["asm_partner_chain"],
                        "asm_protein_chain": m["asm_protein_chain"],
                    },
                    "pfmc2_format_version": FORMAT_VERSION, "geometry_version": VERSION,
                }
                prefix.with_name(prefix.name + "_provenance.json").write_text(json.dumps(prov, indent=2, allow_nan=False) + "\n")
                mapping_ext = {
                    "schema_version": "0.2", "generator_version": VERSION, "structure_id": pdb.lower(),
                    "model": 1, "protein_chain": m["protein_chain"], "asm_protein_chain": m["asm_protein_chain"],
                    "motif_chain": m["motif_chain"], "partner_chain": m["partner_chain"],
                    "asm_motif_chain": m["asm_motif_chain"], "asm_partner_chain": m["asm_partner_chain"],
                    "coordinate_source": coord_source, "annotation_source": "DNAproDB",
                    "geometry_status": m["geom_status"], "motif_id": mid,
                    "motif_match": m["hit"]["matched"], "motif_start_0based": m["hit"]["motif_start"],
                    "motif_end_0based": m["hit"]["motif_end"],
                    "nucleotide_mapping": m["nucleotide_mapping"], "geometry": m["geometry"],
                    "origin_A": geom["origin"].tolist() if geom else None,
                    "com_A": geom["com"].tolist() if geom else None,
                    "basis": geom["basis"].tolist() if geom else None,
                    "anchor_offset_bp": int(geom["extrapolated_bp"]) if geom else None,
                    "dnaprodb_source": db_source,
                    "symmetry_group_id": m["symmetry_group_id"],
                    "symmetry_group_size": m["symmetry_group_size"],
                    "is_symmetry_representative": m["is_symmetry_representative"],
                    "direct_hbonds": [{"nucleotide": k[0], "residue": k[1], "nucleotide_atom": k[2], "protein_atom": k[3], "moiety": v} for k, v in sorted(m["bonds"].items())],
                }
                prefix.with_name(prefix.name + "_motif_mapping.json").write_text(json.dumps(mapping_ext, indent=2, allow_nan=False) + "\n")
                mode_sums.append(
                    dict(
                        pfmc2_file=prefix.with_suffix(".pfmc2").name,
                        pdb=pdb, organism=org0.get("ncbi_scientific_name"),
                        dbd_seq_id=round(m["dbd_seq_id"], 4), dbd_aln_len=m["dbd_aln_len"],
                        protein_chain=m["protein_chain"], motif_chain=m["motif_chain"], partner_chain=m["partner_chain"],
                        score_bits=m["hit"]["score"], empirical_p=m["cal"]["empirical_p"],
                        is_partial=m["hit"]["is_partial"], geometry_status=m["geom_status"],
                        pfm_position=m["geometry"]["pfm_position"] if m["geometry"] else None,
                        phi=m["geometry"]["phi"] if m["geometry"] else None,
                        r=m["geometry"]["r"] if m["geometry"] else None,
                        z=m["geometry"]["z"] if m["geometry"] else None,
                        resolution_A=res_A, axis_rms_A=sf["axis_rms_A"], mean_rise_A=sf["mean_rise_A"],
                        known_base_cells=m["known_base_cells"], possible_base_cells=4 * width,
                        direct_base_hbonds=m["direct_base_hbonds"],
                        symmetry_group_id=m["symmetry_group_id"], symmetry_group_size=m["symmetry_group_size"],
                        is_symmetry_representative=m["is_symmetry_representative"],
                    )
                )

            retained.append(
                dict(
                    entity_id=eid, pdb=pdb, organism=org0.get("ncbi_scientific_name"),
                    coordinate_source=coord_source, symmetry_remapped=bool(sym_flag),
                    mapped=bool(modes), n_modes=len(modes), n_clusters=n_clusters,
                    any_calibrated_sig=any(m["empirical_p"] is not None and m["empirical_p"] <= 0.05 for m in mode_sums),
                    any_geometry_ok=any(m["geometry_status"] == "ok" for m in mode_sums),
                    modes=mode_sums,
                )
            )
        except Exception as ex:
            continue

    summary = dict(
        tf=tf, motif_id=mid, family=row.get("family", ""), motif_width=width,
        uniprot_accessions=accs, tier=2,
        status="mapped" if any(s["mapped"] for s in retained) else ("retrieved_unmapped" if retained else "no_ortholog_structures"),
        structures_retained=len(retained),
        any_calibrated_sig=any(s["any_calibrated_sig"] for s in retained),
        structures=retained,
    )
    (out / f"{tf}_{mid}_tier2.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("pfmc2/catalogue_v4/manifest.tsv"))
    p.add_argument("--tier1-summary", type=Path, default=Path("pfmc2/catalogue_v4/run/summary.json"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("pfmc2/tiered_atlas/tier2"))
    p.add_argument("--max-candidates", type=int, default=3)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    a.cache.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(a.manifest.open(), delimiter="\t"))
    known_tfs = {_norm_gene(r["tf"]) for r in rows}

    # Determine which (tf, motif_id) already have a clean calibrated Tier-1 human structure.
    t1 = json.loads(a.tier1_summary.read_text())
    t1_clean = set()
    for r in t1:
        s = r.get("summary") or {}
        w = int(s.get("motif_width", 0))
        for st in s.get("structures") or []:
            for m in st.get("modes") or []:
                if (
                    m.get("geometry_status") == "ok"
                    and m.get("empirical_p") is not None
                    and m["empirical_p"] <= 0.05
                    and 1.0 <= m["pfm_position"] <= w
                    and m.get("direct_base_hbonds", 0) >= 1
                ):
                    t1_clean.add((r["tf"].upper(), r["motif_id"]))

    todo = [r for r in rows if (r["tf"].upper(), r["motif_id"]) not in t1_clean]
    print(f"Tier-1 clean calibrated motifs: {len(t1_clean)}/{len(rows)}; querying Tier-2 orthologs for {len(todo)} motifs...", flush=True)

    results = []
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(process_ortholog_motif, r, a.cache, a.out, known_tfs, a): r for r in todo}
        for fut in as_completed(futs):
            r = futs[fut]
            try:
                res = fut.result()
            except Exception as ex:
                res = dict(tf=r["tf"], motif_id=r["motif_id"], tier=2, status=f"error:{type(ex).__name__}: {ex}", structures=[])
            results.append(res)
            if len(results) % 25 == 0 or res.get("any_calibrated_sig"):
                print(f"  {len(results)}/{len(todo)} {res['tf']} {res['motif_id']}: {res['status']} (sig={res.get('any_calibrated_sig')})", flush=True)

    results.sort(key=lambda x: (x["tf"], x["motif_id"]))
    (a.out / "tier2_summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    n_ret = sum(1 for r in results if r.get("structures_retained", 0) > 0)
    n_map = sum(1 for r in results if r["status"] == "mapped")
    n_sig = sum(1 for r in results if r.get("any_calibrated_sig"))
    tfs_sig = sorted({r["tf"] for r in results if r.get("any_calibrated_sig")})
    print(f"Tier-2 complete in {time.monotonic()-t0:.1f}s: retrieved={n_ret}, mapped={n_map}, calibrated_sig={n_sig} motifs across {len(tfs_sig)} TFs: {tfs_sig}")


if __name__ == "__main__":
    main()
