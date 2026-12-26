#!/usr/bin/env python3
"""Human TF -> PFMC2 generator with DNAproDB-first annotation and PDB fallback.

Retains all retrieved exact-human TF-DNA structures (including mapping, geometry,
or annotation failures, using ND for unknowns). Supports symmetry-generated
biological assembly duplexes, ungapped partial PFM matches preserving PFM base 1
as coordinate origin, alternative multimeric binding orientations with symmetry
clustering, and shuffled-PFM empirical calibration.
"""
import argparse
import csv
import gzip
import io
import itertools
import json
import os
import re
import sys
import threading
from datetime import date
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import Bio
import numpy as np
from Bio.PDB import MMCIFParser

from dna_motif_vector import (
    AA,
    BASES,
    calculate_paired_geometry,
    plot,
    pwm_from_pfm,
    rc,
    read_pfm,
    strand,
)
from dnaprodb_inventory import (
    extract_interface_duplexes,
    format_dnaprodb_id,
    inventory,
    parse_dnaprodb_id,
    resolve_assembly_chains,
)
from dnaprodb_io import load_local, select_record
from footprint import compute_structural_footprint
from partial_alignment import (
    calibrate_with_shuffled_pfms,
    partial_hits,
    shuffle_pfm_columns,
)

VERSION = "0.5.0"
FORMAT_VERSION = "0.3"
ROOT = "https://raw.githubusercontent.com/MariaOsmala/TFBS/main/"
RCSB = "https://data.rcsb.org/rest/v1/core/"
UNIPROT = "https://rest.uniprot.org/uniprotkb/search"
PMIDS = {"Jolma2013": "23332764"}
WC_PAIRS = {("A", "T"), ("T", "A"), ("C", "G"), ("G", "C")}


def _atomic_write_bytes(path, data):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def fetch(url, path):
    if not path.exists():
        print("GET", url, file=sys.stderr)
        with urlopen(url, timeout=45) as response:
            data = response.read()
        if not data:
            raise ValueError(f"Empty response: {url}")
        _atomic_write_bytes(path, data)
    return path


def fetch_optional(url, path):
    """Fetch URL into cache atomically; cache negative sentinel if HTTP 404/204/empty."""
    miss = path.with_suffix(path.suffix + ".miss")
    if path.exists():
        return path
    if miss.exists():
        return None
    try:
        print("GET", url, file=sys.stderr)
        with urlopen(url, timeout=45) as response:
            data = response.read()
        if not data:
            _atomic_write_bytes(miss, b"empty\n")
            return None
        _atomic_write_bytes(path, data)
        return path
    except HTTPError as ex:
        if ex.code in (204, 404, 410):
            _atomic_write_bytes(miss, f"HTTP {ex.code}\n".encode())
            return None
        raise


def get_json(url, path):
    return json.loads(fetch(url, path).read_text())


def choose_motif(tf, cache, motif_id):
    p = fetch(ROOT + "Data/SELEX-motif-collection/metadata_final.tsv", cache / "metadata.tsv")
    with p.open() as f:
        rows = [
            r
            for r in csv.DictReader(f, delimiter="\t")
            if r["symbol"].upper() == tf
            and r["organism"] == "Homo_sapiens"
            and r["experiment"] == "HT-SELEX"
        ]
    if motif_id:
        rows = [r for r in rows if motif_id in (r["ID"], r["motif_ID"])]
    else:
        rows = [r for r in rows if r["representative"] == "YES"]
    if len(rows) != 1:
        raise ValueError(
            f"Expected one representative human motif; candidates: {[r['motif_ID'] for r in rows]}; use --motif-id"
        )
    r = rows[0]
    name = Path(r["filename"]).name
    p = fetch(ROOT + "Data/PWMs/pfms_tab/" + name, cache / name)
    return r, p


def resolve_human_uniprot(tf, cache, taxon_ids=(9606,)):
    """Resolve gene symbol to reviewed UniProt primary accessions for target taxonomy ID(s)."""
    tax_tag = "_".join(str(t) for t in taxon_ids)
    path = cache / f"uniprot_{tf}_{tax_tag}.json"
    tax_expr = " OR ".join(f"organism_id:{t}" for t in taxon_ids)
    if len(taxon_ids) > 1:
        tax_expr = f"({tax_expr})"
    url = UNIPROT + "?" + urlencode(
        {
            "query": f"gene_exact:{tf} AND {tax_expr} AND reviewed:true",
            "format": "json",
            "fields": "accession,gene_names,organism_id",
            "size": 10,
        }
    )
    try:
        data = get_json(url, path)
    except (HTTPError, URLError, OSError, ValueError) as ex:
        print(f"UniProt lookup failed for {tf}: {ex}", file=sys.stderr)
        return []
    accs = []
    for item in data.get("results", []):
        acc = item.get("primaryAccession")
        if acc and acc not in accs:
            accs.append(acc)
    return accs


def _rcsb_query_entities(q, path):
    url = "https://search.rcsb.org/rcsbsearch/v2/query?" + urlencode({"json": json.dumps(q)})
    p = fetch_optional(url, path)
    if p is None:
        return []
    text = p.read_text().strip()
    if not text:
        return []
    return [r["identifier"] for r in json.loads(text).get("result_set", [])]


def search_human_entities(tf, uniprot_accs, cache, organism_name="Homo sapiens"):
    """Search RCSB for target-organism TF-DNA polymer entities via UniProt and gene symbol."""
    found = []
    seen = set()
    dna_node = {
        "type": "terminal",
        "service": "text",
        "parameters": {
            "attribute": "rcsb_entry_info.polymer_entity_count_DNA",
            "operator": "greater",
            "value": 0,
        },
    }
    if uniprot_accs:
        q_uni = {
            "query": {
                "type": "group",
                "logical_operator": "and",
                "nodes": [
                    {
                        "type": "terminal",
                        "service": "text",
                        "parameters": {
                            "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
                            "operator": "in",
                            "value": uniprot_accs,
                        },
                    },
                    {
                        "type": "terminal",
                        "service": "text",
                        "parameters": {
                            "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_name",
                            "operator": "exact_match",
                            "value": "UniProt",
                        },
                    },
                    dna_node,
                ],
            },
            "return_type": "polymer_entity",
            "request_options": {"paginate": {"start": 0, "rows": 100}},
        }
        for eid in _rcsb_query_entities(q_uni, cache / f"search_uniprot_{tf}.json"):
            if eid not in seen:
                seen.add(eid)
                found.append(eid)

    org_tag = organism_name.replace(" ", "_")
    q_gene = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entity_source_organism.ncbi_scientific_name",
                        "operator": "contains_phrase",
                        "value": organism_name,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entity_source_organism.rcsb_gene_name.value",
                        "operator": "exact_match",
                        "value": tf,
                    },
                },
                dna_node,
            ],
        },
        "return_type": "polymer_entity",
        "request_options": {"paginate": {"start": 0, "rows": 100}},
    }
    for eid in _rcsb_query_entities(q_gene, cache / f"search_gene_{tf}_{org_tag}.json"):
        if eid not in seen:
            seen.add(eid)
            found.append(eid)
    return found


def verify_human_entity(entity_json, tf, uniprot_accs, taxon_ids=(9606,)):
    """Verify exact target-organism TF identity (taxonomy ID + UniProt or exact gene name)."""
    tax_set = set(taxon_ids)
    orgs = entity_json.get("rcsb_entity_source_organism") or []
    matching_orgs = [o for o in orgs if o.get("ncbi_taxonomy_id") in tax_set]
    if not matching_orgs:
        return False, "non_target_organism"
    refs = (
        entity_json.get("rcsb_polymer_entity_container_identifiers", {}).get(
            "reference_sequence_identifiers"
        )
        or []
    )
    ent_uniprots = {
        r.get("database_accession")
        for r in refs
        if r.get("database_name") == "UniProt" and r.get("database_accession")
    }
    if uniprot_accs and (ent_uniprots & set(uniprot_accs)):
        return True, "uniprot_exact_organism"
    for o in matching_orgs:
        if any((g.get("value") or "").upper() == tf for g in o.get("rcsb_gene_name") or []):
            return True, "gene_symbol_exact_human"
    return False, "human_but_unverified_identity"


def read_cif(path):
    """Parse model 0 of an mmCIF or gzipped mmCIF file, retaining canonical and modified DNA + AA."""
    path = Path(path)
    parser = MMCIFParser(QUIET=True)
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as handle:
            structure = parser.get_structure("complex", handle)
    else:
        structure = parser.get_structure("complex", str(path))
    model = next(iter(structure))
    chains = {}
    for ch in model:
        residues = {}
        for r in ch:
            atom_names = {a.name for a in r.get_unpacked_list()}
            is_protein = r.resname in AA
            is_dna = r.resname in BASES or (
                "C1'" in atom_names and "O2'" not in atom_names and r.id[0] != "W"
            )
            if not (is_protein or is_dna):
                continue
            atoms = {}
            for a in r.get_unpacked_list():
                occ = a.occupancy if a.occupancy is not None else 0.0
                atom = (a.coord.astype(float), a.element.upper(), occ, a.altloc)
                old = atoms.get(a.name)
                if old is None or (occ, a.altloc in " A") > (old[2], old[3] in " A"):
                    atoms[a.name] = atom
            residues[r.id[1:]] = (r.resname, atoms)
        chains[ch.id] = residues
    return chains


def nuc_id(cid, key):
    return format_dnaprodb_id(cid, key)


def load_dnaprodb(pdb, cache, local_path=None):
    """Load DNAproDB JSON record; return (record, source_label, error_message)."""
    if local_path:
        try:
            rec = load_local(local_path, pdb)
            return rec, str(local_path), None
        except (ValueError, KeyError, OSError, json.JSONDecodeError) as ex:
            return None, str(local_path), f"{type(ex).__name__}: {ex}"
    url = f"https://dnaprodb.usc.edu/cgi-bin/request-data?pdbid={pdb.lower()}"
    path = cache / f"{pdb}_dnaprodb.json"
    try:
        p = fetch_optional(url, path)
        if p is None:
            return None, "API/cache", "DNAproDB empty or HTTP 404"
        raw = p.read_text().strip()
        if not raw:
            return None, "API/cache", "DNAproDB empty body"
        data = json.loads(raw)
        rec = select_record(data, pdb)
        return rec, "API/cache", None
    except (HTTPError, URLError, ValueError, KeyError, OSError, json.JSONDecodeError) as ex:
        return None, "API/cache", f"{type(ex).__name__}: {ex}"


def load_coordinates(pdb, cache, db=None):
    """Load mmCIF coordinates, using biological assembly 1 when symmetry chains exist.

    Returns (chains, coord_source, resolved_map_or_None, coord_error_or_None).
    """
    remapped = False
    if db is not None:
        ac = db["meta_data"].get("assembly_chains") or {}
        remapped = any(k != v for k, v in ac.items())

    def try_asu():
        p = fetch_optional(f"https://files.rcsb.org/download/{pdb}.cif", cache / f"{pdb}.cif")
        if p is None:
            return None
        return read_cif(p)

    def try_asm(asm_id=1):
        p = fetch_optional(
            f"https://files.rcsb.org/download/{pdb}-assembly{asm_id}.cif.gz",
            cache / f"{pdb}-assembly{asm_id}.cif.gz",
        )
        if p is None:
            return None
        return read_cif(p)

    if db is not None:
        order = [("rcsb_assembly1_cif", lambda: try_asm(1)), ("rcsb_asu_cif", try_asu), ("rcsb_assembly2_cif", lambda: try_asm(2))] if remapped else [("rcsb_asu_cif", try_asu), ("rcsb_assembly1_cif", lambda: try_asm(1))]
        best_fallback = None
        for label, loader in order:
            try:
                chains = loader()
            except Exception:
                continue
            if chains is None:
                continue
            resolved = resolve_assembly_chains(db, chains, model_idx=0)
            if not resolved["unresolved"]:
                return chains, label, resolved, None
            if best_fallback is None or len(resolved["unresolved"]) < len(best_fallback[2]["unresolved"]):
                best_fallback = (chains, label, resolved, f"unresolved chains: {resolved['unresolved']}")
        if best_fallback is not None:
            return best_fallback
        return None, "ND", None, "Failed to download or parse mmCIF coordinates"

    # PDB fallback mode: prefer assembly1 so symmetry-generated duplexes are included.
    for label, loader in [("rcsb_assembly1_cif", lambda: try_asm(1)), ("rcsb_asu_cif", try_asu)]:
        try:
            chains = loader()
        except Exception:
            continue
        if chains is not None:
            return chains, label, None, None
    return None, "ND", None, "Failed to download or parse mmCIF coordinates"


def _protein_residues(chains, cid):
    return [(k, res, ats) for k, (res, ats) in chains.get(cid, {}).items() if res in AA]


def _lookup_residue(chain_dict, key):
    if key in chain_dict:
        return key, chain_dict[key]
    for k, v in chain_dict.items():
        if k[0] == key[0]:
            return k, v
    return None, None


def _heavy_atom_distance(prot_res, nuc_res_list):
    pa = [a[0] for _, _, ats in prot_res for a in ats.values() if a[1] != "H"]
    da = [a[0] for _, _, ats in nuc_res_list for a in ats.values() if a[1] != "H"]
    if not pa or not da:
        return float("inf")
    pa = np.asarray(pa, float)
    da = np.asarray(da, float)
    return float(np.sqrt(np.min(np.sum((pa[:, None] - da[None, :]) ** 2, axis=2))))


def _select_orientations(contacting_hits, orientation_gap_bits):
    """Retain best hit, all exact ties, and competing opposite-strand / non-overlapping modes."""
    if not contacting_hits:
        return []
    contacting_hits.sort(
        key=lambda item: (
            -item["hit"]["score"],
            item["hit"]["is_partial"],
            item["hit"]["chain"],
            item["hit"]["offset"],
        )
    )
    best_score = contacting_hits[0]["hit"]["score"]
    selected = []
    seen_strand_loci = []
    for item in contacting_hits:
        h = item["hit"]
        if h["score"] < best_score - orientation_gap_bits - 1e-9:
            break
        exact_tie = abs(h["score"] - best_score) <= 1e-9
        if exact_tie:
            selected.append(item)
            seen_strand_loci.append((h["chain"], h["offset"], h["motif_end"] - h["motif_start"]))
            continue
        # For near-ties: skip minor 1-2 bp shifts on the same strand that overlap a better hit.
        same_strand_overlap = any(
            ch == h["chain"] and abs(off - h["offset"]) < max(3, ov // 2)
            for ch, off, ov in seen_strand_loci
        )
        if not same_strand_overlap:
            selected.append(item)
            seen_strand_loci.append((h["chain"], h["offset"], h["motif_end"] - h["motif_start"]))
    return selected


def contact_rows_dnaprodb(db, dup, hit, motif_nuc_ids, pair_lookup, protein_dnaprodb_chain, inv_entry):
    """Conservative DNAproDB groove-resolved base H-bond rows for full or partial PFM matches.

    Unobserved partial-match columns, unpaired overhangs, mismatched pairs, and all eight
    backbone groove rows remain ND. Never fills missing data with zero.
    """
    m = hit["width"]
    rows = [["ND"] * m for _ in range(12)]
    nuc_by_id = {r["id"]: r for r in db["dna"].get("nucleotides", [])}
    interfaces = [
        v
        for v in db["interfaces"]["models"][0]
        if protein_dnaprodb_chain in v.get("protein_chains", [])
        and v.get("dna_entity_id") == inv_entry.get("dna_entity_id")
    ]
    if not interfaces:
        return rows, [], {}, "dnaprodb_no_interface"
    records = {}
    for interface in interfaces:
        for v in interface.get("nucleotide-residue_interactions", []):
            if v.get("res_chain") != protein_dnaprodb_chain:
                continue
            for b in v.get("hbonds", []):
                if b.get("water_id") != "NA":
                    continue
                key = (v["nuc_id"], v["res_id"], b["nuc_atom"], b["res_atom"])
                moiety = b.get("nuc_moiety") or "ND"
                if key in records and records[key] != moiety:
                    raise ValueError("Conflicting bond annotation")
                records[key] = moiety

    entity = inv_entry.get("dna_entity") or {}
    entity_nucs = set(entity.get("nucleotides", []))
    if not entity_nucs:
        for pid in entity.get("pairs", []):
            entity_nucs.update(pid.split("@"))

    sidecar = []
    offset = hit["offset"]
    for col in range(m):
        s_idx = offset + col
        if not (0 <= s_idx < len(motif_nuc_ids)):
            continue
        f_nid = motif_nuc_ids[s_idx]
        pair_info = pair_lookup.get(f_nid)
        if pair_info is None:
            continue
        b_nid, is_mismatched = pair_info
        if is_mismatched:
            continue
        for nid, major, minor in ((f_nid, 4, 5), (b_nid, 7, 6)):
            if nid not in nuc_by_id:
                continue
            fasa = nuc_by_id[nid].get("fasa")
            if not fasa or not {"wg", "sg"} <= set(fasa[0].keys()):
                continue
            if nid not in entity_nucs:
                continue
            bonds = {k: mo for k, mo in records.items() if k[0] == nid}
            if not any(mo in ("bs", "ND") for mo in bonds.values()):
                rows[major][col] = str(sum(mo == "wg" for mo in bonds.values()))
                rows[minor][col] = str(sum(mo == "sg" for mo in bonds.values()))
            sidecar.append(
                (
                    col + 1,
                    nid,
                    sum(mo == "pp" for mo in bonds.values()),
                    sum(mo == "sr" for mo in bonds.values()),
                )
            )
    known = sum(1 for r in (4, 5, 6, 7) for x in rows[r] if x != "ND")
    status = "dnaprodb_annotated" if known > 0 else "dnaprodb_no_groove_cells"
    return rows, sidecar, records, status


def _build_nucleotide_mapping(motif_nuc_ids, pair_lookup, offset, width):
    out = []
    for col in range(width):
        s_idx = offset + col
        if not (0 <= s_idx < len(motif_nuc_ids)):
            out.append(
                dict(
                    column=col + 1,
                    forward=None,
                    reverse=None,
                    observed=False,
                    paired=False,
                    mismatched=False,
                )
            )
            continue
        f_nid = motif_nuc_ids[s_idx]
        pair_info = pair_lookup.get(f_nid)
        if pair_info is None:
            out.append(
                dict(
                    column=col + 1,
                    forward=f_nid,
                    reverse=None,
                    observed=True,
                    paired=False,
                    mismatched=False,
                )
            )
        else:
            b_nid, is_mismatched = pair_info
            out.append(
                dict(
                    column=col + 1,
                    forward=f_nid,
                    reverse=b_nid,
                    observed=True,
                    paired=not is_mismatched,
                    mismatched=bool(is_mismatched),
                )
            )
    return out


def _all_dna_strand(chains, cid):
    """Return all DNA residues (canonical and modified with C1') in chain order."""
    return [
        (key, res, atoms)
        for key, (res, atoms) in chains.get(cid, {}).items()
        if res not in AA and (res in BASES or "C1'" in atoms)
    ]


def _detect_pdb_duplexes(chains):
    """Detect complementary (including symmetry-generated) duplexes directly from mmCIF."""
    dna_chains = []
    for cid in sorted(chains):
        s = _all_dna_strand(chains, cid)
        if len(s) >= 2:
            dna_chains.append((cid, s))
    duplexes = []
    for (c1, a), (c2, b) in itertools.combinations(dna_chains, 2):
        seq_a = "".join(BASES.get(r, "N") for _, r, _ in a)
        rev_b = b[::-1]
        candidates = []
        for offset in range(-len(a) + 2, len(rev_b) - 1):
            ia = max(0, -offset)
            ib = ia + offset
            n = min(len(a) - ia, len(rev_b) - ib)
            if n < 2:
                continue
            sa = a[ia : ia + n]
            sb = rev_b[ib : ib + n]
            wc = [(BASES.get(x[1], "N"), BASES.get(y[1], "N")) in WC_PAIRS for x, y in zip(sa, sb)]
            n_mism = wc.count(False)
            if n_mism > 1 or (n - n_mism) / n < 0.8:
                continue
            # Trim terminal pairs missing C1'.
            p_sa, p_sb, p_wc = list(sa), list(sb), list(wc)
            p_ia = ia
            while p_sa and ("C1'" not in p_sa[0][2] or "C1'" not in p_sb[0][2]):
                p_sa, p_sb, p_wc = p_sa[1:], p_sb[1:], p_wc[1:]
                p_ia += 1
            while p_sa and ("C1'" not in p_sa[-1][2] or "C1'" not in p_sb[-1][2]):
                p_sa, p_sb, p_wc = p_sa[:-1], p_sb[:-1], p_wc[:-1]
            if len(p_sa) < 2 or any("C1'" not in x[2] for x in p_sa + p_sb):
                continue
            c1_xyz = np.array([x[2]["C1'"][0] for x in p_sa])
            c2_xyz = np.array([x[2]["C1'"][0] for x in p_sb])
            d = np.linalg.norm(c1_xyz - c2_xyz, axis=1)
            if np.all((d > 6.0) & (d < 15.0)):
                candidates.append((len(p_sa) - 2 * p_wc.count(False), len(p_sa), p_ia, p_sa, p_sb, p_wc))
        if not candidates:
            continue
        candidates.sort(key=lambda t: (t[0], t[1]), reverse=True)
        _, _, p_ia, p_sa, p_sb, p_wc = candidates[0]
        pairs = [
            (nuc_id(c1, x[0]), nuc_id(c2, y[0]), not is_wc)
            for x, y, is_wc in zip(p_sa, p_sb, p_wc)
        ]
        duplexes.append(
            dict(
                dna_entity_id=f"{c1}@{c2}",
                entity_type="pdb_fallback_duplex",
                chain1=c1,
                chain2=c2,
                strand1_nucs=[nuc_id(c1, x[0]) for x in a],
                strand2_nucs=[nuc_id(c2, x[0]) for x in b],
                seq1=seq_a,
                seq2="".join(BASES.get(r, "N") for _, r, _ in b),
                pairs=pairs,
                n_pairs=len(pairs),
                n_mismatched=sum(1 for x in pairs if x[2]),
                antiparallel=True,
                chemical_modifications={},
            )
        )
    return duplexes


def _circular_diff_deg(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _cluster_symmetry_modes(modes):
    """Cluster geometrically equivalent binding modes so symmetry copies are not double-counted."""
    clusters = []
    for mode in modes:
        g = mode.get("geometry")
        if not g or g.get("pfm_position") is None:
            mode["symmetry_group_id"] = None
            mode["symmetry_group_size"] = 1
            mode["is_symmetry_representative"] = True
            continue
        assigned = None
        for idx, rep in enumerate(clusters, 1):
            rg = rep["geometry"]
            pos_ok = abs(g["pfm_position"] - rg["pfm_position"]) <= 0.35
            r_ok = abs(g["r"] - rg["r"]) <= 1.2
            z_ok = abs(g["z"] - rg["z"]) <= 1.2
            if g["phi"] is None and rg["phi"] is None:
                phi_ok = True
            elif g["phi"] is not None and rg["phi"] is not None:
                phi_ok = _circular_diff_deg(g["phi"], rg["phi"]) <= 12.0
            else:
                phi_ok = False
            if pos_ok and r_ok and z_ok and phi_ok:
                assigned = idx
                break
        if assigned is None:
            clusters.append(mode)
            assigned = len(clusters)
            mode["is_symmetry_representative"] = True
        else:
            mode["is_symmetry_representative"] = False
        mode["symmetry_group_id"] = assigned
    counts = {}
    for mode in modes:
        gid = mode["symmetry_group_id"]
        if gid is not None:
            counts[gid] = counts.get(gid, 0) + 1
    for mode in modes:
        gid = mode["symmetry_group_id"]
        if gid is not None:
            mode["symmetry_group_size"] = counts[gid]
    return len(clusters)


def _classify_ambiguity(modes, n_clusters):
    if not modes:
        return "unmapped"
    if len(modes) == 1:
        return "unique"
    prots = {m["protein_chain"] for m in modes}
    if len(prots) == 1:
        return "palindromic_or_strand_tie"
    if n_clusters == 1:
        return "symmetry_equivalent_multimer"
    return "multimer_multiple_orientations"


def _fmt_num(val, digits=4):
    if val is None:
        return "ND"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    f = float(val)
    if not np.isfinite(f):
        return "ND"
    return f"{f:.{digits}f}"


def _write_pfmc2(
    path,
    matrix,
    rows,
    geom,
    motif,
    pmid,
    pdb,
    contact_prog_line,
    model_num,
    motif_chain,
    partner_chain,
    protein_chain,
    anchor_offset,
    evidence_flag,
    frac_flag,
    com_flag,
    geom_prog_line=None,
    motif_fit=None,
    struct_fit=None,
    footprint=None,
):
    width = matrix.shape[1]
    lines = ["\t".join(f"{x:g}" for x in row) for row in matrix]
    lines += ["\t".join(row) for row in rows]
    if geom is not None:
        g_line = "\t".join(
            f"{geom[k]:.6f}" if geom.get(k) is not None and np.isfinite(geom[k]) else "ND"
            for k in ("pfm_position", "phi", "r", "z")
        )
    else:
        g_line = "ND\tND\tND\tND"
    mf = motif_fit or {}
    sf = struct_fit or {}
    fp = footprint or {}
    env = fp.get("envelope") or {}
    col_masks = fp.get("col_masks")
    row22 = "\t".join(
        (
            _fmt_num(mf.get("score_bits"), 4),
            _fmt_num(mf.get("score_gap_bits"), 4),
            _fmt_num(mf.get("empirical_p"), 4),
            _fmt_num(mf.get("motif_start"), 0),
            _fmt_num(mf.get("overlap_bp"), 0),
            _fmt_num(mf.get("min_heavy_dist_A"), 3),
        )
    )
    row23 = "\t".join(
        (
            _fmt_num(sf.get("resolution_A"), 2),
            _fmt_num(sf.get("n_paired_bp"), 0),
            _fmt_num(sf.get("axis_rms_A"), 4),
            _fmt_num(sf.get("mean_rise_A"), 4),
            _fmt_num(sf.get("symmetry_flag"), 0),
            _fmt_num(sf.get("total_modes"), 0),
            _fmt_num(sf.get("symmetry_group_size"), 0),
        )
    )
    row24 = "\t".join(
        (
            _fmt_num(env.get("dna_pos_min"), 2),
            _fmt_num(env.get("dna_pos_max"), 2),
            _fmt_num(env.get("body_pos_min"), 2),
            _fmt_num(env.get("body_pos_max"), 2),
            _fmt_num(env.get("phi_start"), 2),
            _fmt_num(env.get("phi_span"), 2),
            _fmt_num(env.get("r_min_A"), 2),
            _fmt_num(env.get("r_max_A"), 2),
        )
    )
    if col_masks is not None and len(col_masks) == width:
        row25 = "\t".join("ND" if x == "ND" or x is None else str(int(x)) for x in col_masks)
    else:
        row25 = "\t".join(["ND"] * width)
    lines += [
        g_line,
        "\t".join(map(str, (PMIDS.get(motif["study"], "ND"), pmid, pdb, motif["motif_ID"]))),
        geom_prog_line if geom_prog_line is not None else f"dna_motif_vector\t{VERSION}",
        contact_prog_line,
        "\t".join(
            map(
                str,
                (
                    FORMAT_VERSION,
                    model_num,
                    motif_chain,
                    partner_chain,
                    protein_chain,
                    anchor_offset,
                    evidence_flag,
                    frac_flag,
                    com_flag,
                ),
            )
        ),
        row22,
        row23,
        row24,
        row25,
    ]
    path.write_text("\n".join(lines) + "\n")


def _filter_bystander_modes(modes, width):
    """Filter out bystander grazing contacts (COM outside motif window with 0 direct base H bonds)."""
    if not modes:
        return [], 0
    non_bystander = []
    n_bystander = 0
    for m in modes:
        g = m.get("geometry")
        pos = g.get("pfm_position") if g else None
        is_bystander = (
            pos is not None
            and (pos < 0.5 or pos > width + 0.5)
            and m.get("annotation_source") == "DNAproDB"
            and m.get("direct_base_hbonds", 0) == 0
        )
        if is_bystander:
            n_bystander += 1
        else:
            non_bystander.append(m)
    return non_bystander, n_bystander


def _process_structure(
    eid,
    tf,
    uniprot_accs,
    motif,
    matrix,
    pwm,
    cache,
    out,
    args,
):
    pdb, entity = eid.split("_")
    width = matrix.shape[1]
    e_json = get_json(RCSB + f"polymer_entity/{pdb}/{entity}", cache / f"{eid}.json")
    taxon_ids = tuple(int(x) for x in str(getattr(args, "taxon_id", "9606")).split(",") if x.strip())
    verified, identity_method = verify_human_entity(e_json, tf, uniprot_accs, taxon_ids=taxon_ids)
    if not verified:
        return dict(
            entity_id=eid,
            pdb=pdb,
            retrieved=False,
            identity_status=identity_method,
            modes=[],
        )

    entry = get_json(RCSB + f"entry/{pdb}", cache / f"{pdb}_entry.json")
    pmid = entry.get("rcsb_primary_citation", {}).get("pdbx_database_id_PubMed") or "ND"
    resolution = entry.get("rcsb_entry_info", {}).get("resolution_combined")
    auth_protein_chains = list(
        e_json["rcsb_polymer_entity_container_identifiers"]["auth_asym_ids"]
    )

    # 1. DNAproDB primary lookup.
    db, db_source, db_err = load_dnaprodb(pdb, cache, args.dnaprodb_json)
    inv = None
    if db is not None:
        try:
            inv = inventory(db)
        except Exception as ex:
            db_err = f"DNAproDB inventory failed: {type(ex).__name__}: {ex}"
            db = None

    # 2. Load 3D coordinates (biological assembly 1 when symmetry-remapped or PDB fallback).
    chains, coord_source, resolved_map, coord_err = load_coordinates(pdb, cache, db=db)

    annotation_source = "DNAproDB" if db is not None else "PDB_fallback"
    dnaprodb_status = "available" if db is not None else f"unavailable: {db_err}"
    symmetry_remapped = bool(
        db is not None
        and any(k != v for k, v in (db["meta_data"].get("assembly_chains") or {}).items())
    )
    if db is None and chains is not None:
        symmetry_remapped = any("-" in cid for cid in chains)

    failure_reasons = []
    if db_err:
        failure_reasons.append(f"dnaprodb:{db_err}")
    if coord_err:
        failure_reasons.append(f"coordinates:{coord_err}")

    modes = []
    best_rejected_score = None
    best_rejected_cal = None
    duplexes_inspected = 0
    chemical_modifications_seen = []

    def build_dnaprodb_strand(dch):
        c_obj = next(
            (c for c in db["dna"].get("chains", []) if isinstance(c, dict) and c["id"] == dch),
            None,
        )
        nuc_ids = list(c_obj.get("nucleotide_ids", [])) if c_obj else []
        nuc_by_id = {n["id"]: n for n in db["dna"].get("nucleotides", [])}
        asm_cid = resolved_map["dna_map"].get(dch) if resolved_map else None
        asm_dict = chains.get(asm_cid, {}) if (chains and asm_cid) else {}
        seq_chars = []
        strand_res = []
        for nid in nuc_ids:
            info = nuc_by_id.get(nid, {})
            rname = info.get("name", "")
            seq_chars.append(BASES.get(rname, "N"))
            _, key = parse_dnaprodb_id(nid)
            found_key, entry_val = _lookup_residue(asm_dict, key)
            if entry_val is not None:
                strand_res.append((found_key, entry_val[0], entry_val[1]))
            else:
                strand_res.append((key, rname, {}))
        return nuc_ids, "".join(seq_chars), strand_res, asm_cid

    # Try DNAproDB-primary interface enumeration first.
    used_dnaprodb_interfaces = False
    if db is not None and inv is not None:
        ac = db["meta_data"]["assembly_chains"]
        target_db_prots = {pch for pch, auth in ac.items() if auth in auth_protein_chains}
        m1_ifaces = [
            entry_i
            for entry_i in inv["interfaces"]
            if entry_i["model"] == 1
            and (set(entry_i["protein_chains"]) & target_db_prots)
        ]
        if not m1_ifaces:
            failure_reasons.append("dnaprodb:no_target_tf_interface")
            annotation_source = "PDB_fallback"
            dnaprodb_status = "no_target_interface_fallback_pdb"
        else:
            used_dnaprodb_interfaces = True
            for iface_entry in m1_ifaces:
                duplexes = extract_interface_duplexes(db, iface_entry)
                if not duplexes:
                    failure_reasons.append(
                        f"dnaprodb:no_duplex_in_entity_{iface_entry.get('dna_entity_id')}"
                    )
                    continue
                target_prots = sorted(set(iface_entry["protein_chains"]) & target_db_prots)
                cofactor_prots = sorted(set(iface_entry["protein_chains"]) - target_db_prots)
                # Build DNAproDB contact nucleotide lookup per protein chain.
                iface_nucs_by_prot = {}
                for inter in iface_entry["source_interface"].get(
                    "nucleotide-residue_interactions", []
                ):
                    iface_nucs_by_prot.setdefault(inter["res_chain"], set()).add(
                        inter["nuc_id"]
                    )
                for dup in duplexes:
                    duplexes_inspected += 1
                    if any(dup["chemical_modifications"].values()):
                        chemical_modifications_seen.append(dup["chemical_modifications"])
                    nids1, seq1, sres1, asm_c1 = build_dnaprodb_strand(dup["chain1"])
                    nids2, seq2, sres2, asm_c2 = build_dnaprodb_strand(dup["chain2"])
                    if not nids1 or not nids2:
                        continue
                    idx1 = {nid: i for i, nid in enumerate(nids1)}
                    idx2 = {nid: i for i, nid in enumerate(nids2)}
                    pair_fwd_1 = {p1: (p2, mism) for p1, p2, mism in dup["pairs"]}
                    pair_fwd_2 = {p2: (p1, mism) for p1, p2, mism in dup["pairs"]}
                    seqs = [(dup["chain1"], seq1), (dup["chain2"], seq2)]
                    all_hits = partial_hits(
                        seqs,
                        pwm,
                        min_overlap=args.min_overlap,
                        min_information_fraction=args.min_info_fraction,
                    )
                    if not all_hits:
                        failure_reasons.append(
                            f"mapping:no_valid_window_{dup['dna_entity_id']}"
                        )
                        continue
                    top_any = all_hits[0]
                    if best_rejected_score is None or top_any["score"] > best_rejected_score:
                        best_rejected_score = top_any["score"]
                    above = [h for h in all_hits if h["score"] >= args.min_score - 1e-9]
                    if not above:
                        failure_reasons.append(
                            f"mapping:best_score_{top_any['score']:.3f}_below_{args.min_score}"
                        )
                        continue

                    cal_cache = {}
                    for pch in target_prots:
                        asm_pch = resolved_map["protein_map"].get(pch) if resolved_map else None
                        prot_res = _protein_residues(chains, asm_pch) if (chains and asm_pch) else []
                        db_contact_nucs = iface_nucs_by_prot.get(pch, set())
                        contacting = []
                        for h in above:
                            h["width"] = width
                            is_c1 = h["chain"] == dup["chain1"]
                            m_nids = nids1 if is_c1 else nids2
                            m_sres = sres1 if is_c1 else sres2
                            p_sres = sres2 if is_c1 else sres1
                            p_idx = idx2 if is_c1 else idx1
                            p_lookup = pair_fwd_1 if is_c1 else pair_fwd_2
                            win_start = h["offset"] + h["motif_start"]
                            win_end = h["offset"] + h["motif_end"]
                            win_nids = set(m_nids[win_start:win_end])
                            win_partner_nids = {
                                p_lookup[nid][0] for nid in win_nids if nid in p_lookup
                            }
                            db_contacts = len(db_contact_nucs & (win_nids | win_partner_nids))
                            win_res = list(m_sres[win_start:win_end])
                            for pnid in win_partner_nids:
                                if pnid in p_idx:
                                    win_res.append(p_sres[p_idx[pnid]])
                            min_d = (
                                _heavy_atom_distance(prot_res, win_res)
                                if prot_res and win_res
                                else float("inf")
                            )
                            if db_contacts > 0 or min_d <= 4.0:
                                contacting.append(
                                    dict(
                                        hit=h,
                                        db_contact_nucs=db_contacts,
                                        min_heavy_dist_A=min_d if np.isfinite(min_d) else None,
                                    )
                                )
                        if not contacting:
                            failure_reasons.append(f"mapping:no_contacting_hit_{pch}")
                            continue
                        selected = _select_orientations(contacting, args.orientation_gap_bits)
                        # Next-best distinct score on duplex for gap reporting.
                        distinct_scores = sorted(
                            {round(x["score"], 9) for x in all_hits}, reverse=True
                        )
                        for sel in selected:
                            h = sel["hit"]
                            is_c1 = h["chain"] == dup["chain1"]
                            m_chain = dup["chain1"] if is_c1 else dup["chain2"]
                            p_chain = dup["chain2"] if is_c1 else dup["chain1"]
                            m_nids = nids1 if is_c1 else nids2
                            m_sres = sres1 if is_c1 else sres2
                            p_sres = sres2 if is_c1 else sres1
                            m_idx = idx1 if is_c1 else idx2
                            p_idx = idx2 if is_c1 else idx1
                            p_lookup = pair_fwd_1 if is_c1 else pair_fwd_2
                            # Build paired entries ordered 5' -> 3' along motif strand.
                            paired_entries = []
                            for idx_m, fnid in enumerate(m_nids):
                                pinfo = p_lookup.get(fnid)
                                if pinfo is None:
                                    continue
                                rnid, _ = pinfo
                                if rnid not in p_idx:
                                    continue
                                fk, fr, fa = m_sres[idx_m]
                                rk, rr, ra = p_sres[p_idx[rnid]]
                                paired_entries.append((idx_m, fk, fr, fa, rk, rr, ra))

                            geom = None
                            geom_status = "ok"
                            geom_err = None
                            if not prot_res:
                                geom_status = "failed"
                                geom_err = f"Unresolved protein coordinates for {pch}"
                            elif not asm_c1 or not asm_c2:
                                geom_status = "failed"
                                geom_err = f"Unresolved DNA coordinates for {m_chain}/{p_chain}"
                            else:
                                try:
                                    geom = calculate_paired_geometry(
                                        m_sres,
                                        paired_entries,
                                        prot_res,
                                        chain_id=m_chain,
                                        partner_chain_id=p_chain,
                                        offset=h["offset"],
                                        width=width,
                                        motif_start=h["motif_start"],
                                        motif_end=h["motif_end"],
                                        matched=h["matched"],
                                        matched_padded=h["matched_padded"],
                                        score=h["score"],
                                    )
                                except Exception as ex:
                                    geom_status = "failed"
                                    geom_err = f"{type(ex).__name__}: {ex}"

                            try:
                                rows, sidecar, bonds, ann_status = contact_rows_dnaprodb(
                                    db, dup, h, m_nids, p_lookup, pch, iface_entry
                                )
                            except Exception as ex:
                                rows = [["ND"] * width for _ in range(12)]
                                sidecar, bonds = [], {}
                                ann_status = f"dnaprodb_error:{type(ex).__name__}: {ex}"

                            sk = round(h["score"], 8)
                            if sk not in cal_cache:
                                cal_cache[sk] = calibrate_with_shuffled_pfms(
                                    h["score"],
                                    seqs,
                                    matrix,
                                    min_overlap=args.min_overlap,
                                    min_information_fraction=args.min_info_fraction,
                                    n_shuffles=args.shuffles,
                                    seed=args.shuffle_seed,
                                )
                            cal = cal_cache[sk]
                            next_score = next(
                                (s for s in distinct_scores if s < round(h["score"], 9) - 1e-9),
                                None,
                            )
                            gap = (
                                float(h["score"] - next_score) if next_score is not None else None
                            )
                            known_base = sum(
                                1 for r in (4, 5, 6, 7) for x in rows[r] if x != "ND"
                            )
                            pos_hb = sum(
                                int(x) for r in (4, 5, 6, 7) for x in rows[r] if x != "ND"
                            )
                            modes.append(
                                dict(
                                    annotation_source="DNAproDB",
                                    annotation_status=ann_status,
                                    geometry_status=geom_status,
                                    geometry_error=geom_err,
                                    dna_entity_id=dup["dna_entity_id"],
                                    entity_type=dup["entity_type"],
                                    motif_chain=m_chain,
                                    partner_chain=p_chain,
                                    protein_chain=pch,
                                    author_motif_chain=ac.get(m_chain, m_chain),
                                    author_partner_chain=ac.get(p_chain, p_chain),
                                    author_protein_chain=ac.get(pch, pch),
                                    asm_motif_chain=asm_c1 if is_c1 else asm_c2,
                                    asm_partner_chain=asm_c2 if is_c1 else asm_c1,
                                    asm_protein_chain=asm_pch,
                                    multimer_chain_count=len(target_prots),
                                    target_interface_chains=target_prots,
                                    cofactor_chains=cofactor_prots,
                                    hit=h,
                                    score_gap_bits=gap,
                                    shuffled_calibration=cal,
                                    db_contact_nucs=sel["db_contact_nucs"],
                                    min_heavy_dist_A=sel["min_heavy_dist_A"],
                                    geometry=(
                                        {
                                            k: (
                                                float(geom[k])
                                                if np.isfinite(geom[k])
                                                else None
                                            )
                                            for k in ("pfm_position", "phi", "r", "z", "z_DNA")
                                        }
                                        if geom is not None
                                        else None
                                    ),
                                    geom_obj=geom,
                                    rows=rows,
                                    sidecar=sidecar,
                                    bonds=bonds,
                                    known_base_cells=known_base,
                                    possible_base_cells=4 * width,
                                    direct_base_hbonds=pos_hb,
                                    nucleotide_mapping=_build_nucleotide_mapping(
                                        m_nids, p_lookup, h["offset"], width
                                    ),
                                    n_pairs=dup["n_pairs"],
                                    n_mismatched_pairs=dup["n_mismatched"],
                                    chemical_modifications=dup["chemical_modifications"],
                                )
                            )

    # PDB fallback path if DNAproDB was unavailable or lacked a target TF interface.
    if not used_dnaprodb_interfaces and chains is not None:
        annotation_source = "PDB_fallback"
        # Ensure we use assembly1 coordinates when available in PDB fallback mode.
        if db is not None:
            fb_chains, fb_source, _, _ = load_coordinates(pdb, cache, db=None)
            if fb_chains is not None:
                chains, coord_source = fb_chains, fb_source
        target_asm_prots = sorted(
            cid
            for cid in chains
            if any(cid == a or cid.startswith(a + "-") for a in auth_protein_chains)
            and _protein_residues(chains, cid)
        )
        duplexes = _detect_pdb_duplexes(chains)
        if not duplexes:
            failure_reasons.append("pdb_fallback:no_duplex_detected")
        for dup in duplexes:
            duplexes_inspected += 1
            s1 = _all_dna_strand(chains, dup["chain1"])
            s2 = _all_dna_strand(chains, dup["chain2"])
            nids1 = dup["strand1_nucs"]
            nids2 = dup["strand2_nucs"]
            idx1 = {nid: i for i, nid in enumerate(nids1)}
            idx2 = {nid: i for i, nid in enumerate(nids2)}
            pair_fwd_1 = {p1: (p2, mism) for p1, p2, mism in dup["pairs"]}
            pair_fwd_2 = {p2: (p1, mism) for p1, p2, mism in dup["pairs"]}
            seqs = [(dup["chain1"], dup["seq1"]), (dup["chain2"], dup["seq2"])]
            all_hits = partial_hits(
                seqs,
                pwm,
                min_overlap=args.min_overlap,
                min_information_fraction=args.min_info_fraction,
            )
            if not all_hits:
                failure_reasons.append(f"pdb_fallback:no_valid_window_{dup['dna_entity_id']}")
                continue
            top_any = all_hits[0]
            if best_rejected_score is None or top_any["score"] > best_rejected_score:
                best_rejected_score = top_any["score"]
            above = [h for h in all_hits if h["score"] >= args.min_score - 1e-9]
            if not above:
                failure_reasons.append(
                    f"pdb_fallback:best_score_{top_any['score']:.3f}_below_{args.min_score}"
                )
                continue
            cal_cache = {}
            contacting_prots = []
            for pch in target_asm_prots:
                prot_res = _protein_residues(chains, pch)
                if _heavy_atom_distance(prot_res, s1 + s2) <= 4.0:
                    contacting_prots.append(pch)
            for pch in contacting_prots:
                prot_res = _protein_residues(chains, pch)
                contacting = []
                for h in above:
                    h["width"] = width
                    is_c1 = h["chain"] == dup["chain1"]
                    m_nids = nids1 if is_c1 else nids2
                    m_sres = s1 if is_c1 else s2
                    p_sres = s2 if is_c1 else s1
                    p_idx = idx2 if is_c1 else idx1
                    p_lookup = pair_fwd_1 if is_c1 else pair_fwd_2
                    win_start = h["offset"] + h["motif_start"]
                    win_end = h["offset"] + h["motif_end"]
                    win_res = list(m_sres[win_start:win_end])
                    for nid in m_nids[win_start:win_end]:
                        if nid in p_lookup and p_lookup[nid][0] in p_idx:
                            win_res.append(p_sres[p_idx[p_lookup[nid][0]]])
                    min_d = _heavy_atom_distance(prot_res, win_res)
                    if min_d <= 4.0:
                        contacting.append(
                            dict(hit=h, db_contact_nucs=0, min_heavy_dist_A=min_d)
                        )
                if not contacting:
                    continue
                selected = _select_orientations(contacting, args.orientation_gap_bits)
                distinct_scores = sorted(
                    {round(x["score"], 9) for x in all_hits}, reverse=True
                )
                for sel in selected:
                    h = sel["hit"]
                    is_c1 = h["chain"] == dup["chain1"]
                    m_chain = dup["chain1"] if is_c1 else dup["chain2"]
                    p_chain = dup["chain2"] if is_c1 else dup["chain1"]
                    m_nids = nids1 if is_c1 else nids2
                    m_sres = s1 if is_c1 else s2
                    p_sres = s2 if is_c1 else s1
                    p_idx = idx2 if is_c1 else idx1
                    p_lookup = pair_fwd_1 if is_c1 else pair_fwd_2
                    paired_entries = []
                    for idx_m, fnid in enumerate(m_nids):
                        pinfo = p_lookup.get(fnid)
                        if pinfo is None:
                            continue
                        rnid, _ = pinfo
                        if rnid not in p_idx:
                            continue
                        fk, fr, fa = m_sres[idx_m]
                        rk, rr, ra = p_sres[p_idx[rnid]]
                        paired_entries.append((idx_m, fk, fr, fa, rk, rr, ra))
                    geom = None
                    geom_status = "ok"
                    geom_err = None
                    try:
                        geom = calculate_paired_geometry(
                            m_sres,
                            paired_entries,
                            prot_res,
                            chain_id=m_chain,
                            partner_chain_id=p_chain,
                            offset=h["offset"],
                            width=width,
                            motif_start=h["motif_start"],
                            motif_end=h["motif_end"],
                            matched=h["matched"],
                            matched_padded=h["matched_padded"],
                            score=h["score"],
                        )
                    except Exception as ex:
                        geom_status = "failed"
                        geom_err = f"{type(ex).__name__}: {ex}"
                    sk = round(h["score"], 8)
                    if sk not in cal_cache:
                        cal_cache[sk] = calibrate_with_shuffled_pfms(
                            h["score"],
                            seqs,
                            matrix,
                            min_overlap=args.min_overlap,
                            min_information_fraction=args.min_info_fraction,
                            n_shuffles=args.shuffles,
                            seed=args.shuffle_seed,
                        )
                    next_score = next(
                        (s for s in distinct_scores if s < round(h["score"], 9) - 1e-9),
                        None,
                    )
                    gap = float(h["score"] - next_score) if next_score is not None else None
                    rows = [["ND"] * width for _ in range(12)]
                    modes.append(
                        dict(
                            annotation_source="PDB_fallback",
                            annotation_status="pdb_fallback_no_contacts",
                            geometry_status=geom_status,
                            geometry_error=geom_err,
                            dna_entity_id=dup["dna_entity_id"],
                            entity_type=dup["entity_type"],
                            motif_chain=m_chain,
                            partner_chain=p_chain,
                            protein_chain=pch,
                            author_motif_chain=m_chain.split("-")[0],
                            author_partner_chain=p_chain.split("-")[0],
                            author_protein_chain=pch.split("-")[0],
                            asm_motif_chain=m_chain,
                            asm_partner_chain=p_chain,
                            asm_protein_chain=pch,
                            multimer_chain_count=len(contacting_prots),
                            target_interface_chains=contacting_prots,
                            cofactor_chains=[],
                            hit=h,
                            score_gap_bits=gap,
                            shuffled_calibration=cal_cache[sk],
                            db_contact_nucs=0,
                            min_heavy_dist_A=sel["min_heavy_dist_A"],
                            geometry=(
                                {
                                    k: (float(geom[k]) if np.isfinite(geom[k]) else None)
                                    for k in ("pfm_position", "phi", "r", "z", "z_DNA")
                                }
                                if geom is not None
                                else None
                            ),
                            geom_obj=geom,
                            rows=rows,
                            sidecar=[],
                            bonds={},
                            known_base_cells=0,
                            possible_base_cells=4 * width,
                            direct_base_hbonds=0,
                            nucleotide_mapping=_build_nucleotide_mapping(
                                m_nids, p_lookup, h["offset"], width
                            ),
                            n_pairs=dup["n_pairs"],
                            n_mismatched_pairs=dup["n_mismatched"],
                            chemical_modifications={},
                        )
                    )

    # Filter out bystander grazing contacts (COM outside motif window with 0 direct base H bonds).
    modes, n_bystander = _filter_bystander_modes(modes, width)
    if n_bystander:
        failure_reasons.append(f"mapping:filtered_{n_bystander}_bystander_out_of_motif_0hb")

    # Sort modes deterministically and cluster symmetry-equivalent binding modes.
    modes.sort(
        key=lambda m: (
            -m["hit"]["score"],
            m["hit"]["is_partial"],
            m["protein_chain"],
            m["motif_chain"],
            m["hit"]["offset"],
        )
    )
    n_clusters = _cluster_symmetry_modes(modes)
    ambiguity = _classify_ambiguity(modes, n_clusters)

    hbplus_ver = (
        db["meta_data"]["program_versions"]["hbplus"]
        if db is not None and "hbplus" in db["meta_data"].get("program_versions", {})
        else "ND"
    )
    contact_prog_line = (
        f"DNAproDB/HBPLUS\t{hbplus_ver}"
        if annotation_source == "DNAproDB" and db is not None
        else "PDB_fallback\tND"
    )

    res_A = (
        float(resolution[0])
        if isinstance(resolution, list) and resolution and resolution[0] is not None
        else (float(resolution) if isinstance(resolution, (int, float)) else None)
    )
    sym_flag = int(bool(symmetry_remapped))

    written_files = []
    mode_summaries = []
    if modes:
        for idx, m in enumerate(modes, 1):
            suffix = "" if len(modes) == 1 else f"_mode{idx:02d}"
            prefix = out / f"{tf}_{pdb}{suffix}"
            geom = m["geom_obj"]
            anchor_offset = int(geom["extrapolated_bp"]) if geom is not None else "ND"
            frac_flag = (
                int(geom["pfm_position_reference"] != "observed_interpolation")
                if geom is not None
                else "ND"
            )
            n_paired_bp = int(geom["n_paired_bp"]) if geom is not None else None
            axis_rms_A = (
                float(geom["axis_rms_A"])
                if geom is not None and np.isfinite(geom["axis_rms_A"])
                else None
            )
            mean_rise_A = (
                float(geom["mean_rise_A"])
                if geom is not None and np.isfinite(geom["mean_rise_A"])
                else None
            )
            motif_fit = dict(
                score_bits=m["hit"]["score"],
                score_gap_bits=m["score_gap_bits"],
                empirical_p=m["shuffled_calibration"]["empirical_p"],
                motif_start=int(m["hit"]["motif_start"]) + 1,
                overlap_bp=int(m["hit"]["overlap_bp"]),
                min_heavy_dist_A=m["min_heavy_dist_A"],
            )
            struct_fit = dict(
                resolution_A=res_A,
                n_paired_bp=n_paired_bp,
                axis_rms_A=axis_rms_A,
                mean_rise_A=mean_rise_A,
                symmetry_flag=sym_flag,
                total_modes=len(modes),
                symmetry_group_size=m["symmetry_group_size"],
            )
            fp_obj = None
            if (
                geom is not None
                and chains is not None
                and m.get("asm_motif_chain") in chains
                and m.get("asm_partner_chain") in chains
                and m.get("asm_protein_chain") in chains
            ):
                try:
                    fp_obj = compute_structural_footprint(
                        geom["bp"],
                        geom["c1"],
                        geom["c2"],
                        geom["basis"][2],
                        geom["paired_columns"],
                        chains[m["asm_motif_chain"]],
                        chains[m["asm_partner_chain"]],
                        chains[m["asm_protein_chain"]],
                        width,
                    )
                except Exception:
                    fp_obj = None
            _write_pfmc2(
                prefix.with_suffix(".pfmc2"),
                matrix,
                m["rows"],
                m["geometry"],
                motif,
                pmid,
                pdb,
                contact_prog_line,
                1,
                m["motif_chain"],
                m["partner_chain"],
                m["protein_chain"],
                anchor_offset,
                1,
                frac_flag,
                0,
                geom_prog_line=f"dna_motif_vector\t{VERSION}" if geom is not None else "ND\tND",
                motif_fit=motif_fit,
                struct_fit=struct_fit,
                footprint=fp_obj,
            )
            with prefix.with_name(prefix.name + "_backbone.tsv").open("w") as f:
                f.write("column\tnucleotide\tphosphate_hbonds\tsugar_hbonds\n")
                for b in m["sidecar"]:
                    f.write("\t".join(map(str, b)) + "\n")
            with prefix.with_name(prefix.name + "_hbonds.tsv").open("w") as f:
                f.write("nucleotide\tresidue\tnucleotide_atom\tprotein_atom\tmoiety\n")
                for key, v in sorted(m["bonds"].items()):
                    f.write("\t".join((*key, v)) + "\n")
            prov = {
                "motif": motif,
                "motif_source": ROOT,
                "run_date": date.today().isoformat(),
                "PDB_revision": entry.get("rcsb_accession_info", {}),
                "numpy": np.__version__,
                "biopython": Bio.__version__,
                "PDB_entity": eid,
                "identity_verification": identity_method,
                "uniprot_accessions": uniprot_accs,
                "resolution": resolution,
                "resolution_A": res_A,
                "coordinate_source": coord_source,
                "symmetry_remapped": symmetry_remapped,
                "annotation_source": m["annotation_source"],
                "annotation_status": m["annotation_status"],
                "dnaprodb_status": dnaprodb_status,
                "DNAproDB_processed_date": db["meta_data"]["processed_date"] if db else "ND",
                "program_versions": db["meta_data"]["program_versions"] if db else {},
                "num_models": db["num_models"] if db else 1,
                "mode_index": idx,
                "total_modes_in_structure": len(modes),
                "distinct_orientation_clusters": n_clusters,
                "orientation_ambiguity": ambiguity,
                "symmetry_group_id": m["symmetry_group_id"],
                "symmetry_group_size": m["symmetry_group_size"],
                "is_symmetry_representative": m["is_symmetry_representative"],
                "multimer_chain_count": m["multimer_chain_count"],
                "target_interface_chains": m["target_interface_chains"],
                "cofactor_chains": m["cofactor_chains"],
                "match": m["hit"]["matched"],
                "match_padded": m["hit"]["matched_padded"],
                "is_partial_match": m["hit"]["is_partial"],
                "motif_start_0based": m["hit"]["motif_start"],
                "motif_end_0based": m["hit"]["motif_end"],
                "overlap_bp": m["hit"]["overlap_bp"],
                "information_fraction": m["hit"]["information_fraction"],
                "score_bits": m["hit"]["score"],
                "max_overlap_bits": m["hit"]["max_overlap_bits"],
                "score_gap_bits": m["score_gap_bits"],
                "min_score": args.min_score,
                "shuffled_pfm_control": args.shuffle_pfm_seed is not None,
                "shuffle_pfm_seed": args.shuffle_pfm_seed,
                "shuffled_calibration": m["shuffled_calibration"],
                "minimum_heavy_atom_distance_A": m["min_heavy_dist_A"],
                "dnaprodb_contact_nucleotides": m["db_contact_nucs"],
                "geometry_status": m["geometry_status"],
                "geometry_error": m["geometry_error"],
                "fit_stats": {"motif_fit": motif_fit, "struct_fit": struct_fit},
                "footprint": fp_obj,
                "structure_Pmid": pmid,
                "geometry_version": VERSION,
                "pfmc2_format_version": FORMAT_VERSION,
                "chains": {
                    "motif_chain": m["motif_chain"],
                    "partner_chain": m["partner_chain"],
                    "protein_chain": m["protein_chain"],
                    "author_motif_chain": m["author_motif_chain"],
                    "author_partner_chain": m["author_partner_chain"],
                    "author_protein_chain": m["author_protein_chain"],
                    "asm_motif_chain": m["asm_motif_chain"],
                    "asm_partner_chain": m["asm_partner_chain"],
                    "asm_protein_chain": m["asm_protein_chain"],
                },
                "chemical_modifications": m["chemical_modifications"],
                "n_pairs": m["n_pairs"],
                "n_mismatched_pairs": m["n_mismatched_pairs"],
            }
            prefix.with_name(prefix.name + "_provenance.json").write_text(
                json.dumps(prov, indent=2, allow_nan=False) + "\n"
            )
            extension = {
                "schema_version": "0.2",
                "generator_version": VERSION,
                "structure_id": pdb.lower(),
                "model": 1,
                "protein_chain": m["protein_chain"],
                "asm_protein_chain": m["asm_protein_chain"],
                "motif_chain": m["motif_chain"],
                "partner_chain": m["partner_chain"],
                "asm_motif_chain": m["asm_motif_chain"],
                "asm_partner_chain": m["asm_partner_chain"],
                "coordinate_source": coord_source,
                "annotation_source": m["annotation_source"],
                "annotation_status": m["annotation_status"],
                "geometry_status": m["geometry_status"],
                "motif_id": motif["motif_ID"],
                "motif_match": m["hit"]["matched"],
                "motif_match_padded": m["hit"]["matched_padded"],
                "is_partial_match": m["hit"]["is_partial"],
                "motif_offset": m["hit"]["offset"],
                "motif_start_0based": m["hit"]["motif_start"],
                "motif_end_0based": m["hit"]["motif_end"],
                "information_fraction": m["hit"]["information_fraction"],
                "nucleotide_mapping": m["nucleotide_mapping"],
                "geometry": m["geometry"],
                "fit_stats": {"motif_fit": motif_fit, "struct_fit": struct_fit},
                "origin_A": geom["origin"].tolist() if geom is not None else None,
                "com_A": geom["com"].tolist() if geom is not None else None,
                "basis": geom["basis"].tolist() if geom is not None else None,
                "anchor_offset_bp": int(geom["extrapolated_bp"]) if geom is not None else None,
                "dnaprodb_processed_date": db["meta_data"]["processed_date"] if db else "ND",
                "dnaprodb_program_versions": db["meta_data"]["program_versions"] if db else {},
                "dnaprodb_source": db_source if db else "ND",
                "dnaprodb_release": args.dnaprodb_release,
                "assembly_chain_resolution": resolved_map["diagnostics"] if resolved_map else None,
                "symmetry_group_id": m["symmetry_group_id"],
                "symmetry_group_size": m["symmetry_group_size"],
                "is_symmetry_representative": m["is_symmetry_representative"],
                "direct_hbonds": [
                    {
                        "nucleotide": k[0],
                        "residue": k[1],
                        "nucleotide_atom": k[2],
                        "protein_atom": k[3],
                        "moiety": v,
                    }
                    for k, v in sorted(m["bonds"].items())
                ],
            }
            prefix.with_name(prefix.name + "_motif_mapping.json").write_text(
                json.dumps(extension, indent=2, allow_nan=False) + "\n"
            )
            if args.plot and geom is not None:
                plot(geom, str(prefix))
            written_files.append(str(prefix.with_suffix(".pfmc2")))
            mode_summaries.append(
                dict(
                    pfmc2_file=prefix.with_suffix(".pfmc2").name,
                    mode_index=idx,
                    protein_chain=m["protein_chain"],
                    motif_chain=m["motif_chain"],
                    partner_chain=m["partner_chain"],
                    offset=m["hit"]["offset"],
                    is_partial=m["hit"]["is_partial"],
                    overlap_bp=m["hit"]["overlap_bp"],
                    information_fraction=m["hit"]["information_fraction"],
                    matched=m["hit"]["matched"],
                    matched_padded=m["hit"]["matched_padded"],
                    score_bits=m["hit"]["score"],
                    score_gap_bits=m["score_gap_bits"],
                    empirical_p=m["shuffled_calibration"]["empirical_p"],
                    score_z=m["shuffled_calibration"]["score_z"],
                    min_heavy_dist_A=m["min_heavy_dist_A"],
                    geometry_status=m["geometry_status"],
                    geometry_error=m["geometry_error"],
                    pfm_position=m["geometry"]["pfm_position"] if m["geometry"] else None,
                    phi=m["geometry"]["phi"] if m["geometry"] else None,
                    r=m["geometry"]["r"] if m["geometry"] else None,
                    z=m["geometry"]["z"] if m["geometry"] else None,
                    anchor_offset_bp=int(geom["extrapolated_bp"]) if geom is not None else None,
                    n_paired_bp=n_paired_bp,
                    axis_rms_A=axis_rms_A,
                    mean_rise_A=mean_rise_A,
                    resolution_A=res_A,
                    annotation_source=m["annotation_source"],
                    annotation_status=m["annotation_status"],
                    known_base_cells=m["known_base_cells"],
                    possible_base_cells=m["possible_base_cells"],
                    direct_base_hbonds=m["direct_base_hbonds"],
                    symmetry_group_id=m["symmetry_group_id"],
                    symmetry_group_size=m["symmetry_group_size"],
                    is_symmetry_representative=m["is_symmetry_representative"],
                    multimer_chain_count=m["multimer_chain_count"],
                )
            )
    else:
        # Retain TF-DNA structure even when mapping or annotation failed; use ND for unknowns.
        prefix = out / f"{tf}_{pdb}_retained"
        rows = [["ND"] * width for _ in range(12)]
        motif_fit = dict(
            score_bits=best_rejected_score,
            score_gap_bits=None,
            empirical_p=None,
            motif_start=None,
            overlap_bp=None,
            min_heavy_dist_A=None,
        )
        struct_fit = dict(
            resolution_A=res_A,
            n_paired_bp=None,
            axis_rms_A=None,
            mean_rise_A=None,
            symmetry_flag=sym_flag,
            total_modes=0,
            symmetry_group_size=None,
        )
        _write_pfmc2(
            prefix.with_suffix(".pfmc2"),
            matrix,
            rows,
            None,
            motif,
            pmid,
            pdb,
            contact_prog_line,
            1,
            "ND",
            "ND",
            "ND",
            "ND",
            1,
            "ND",
            0,
            geom_prog_line="ND\tND",
            motif_fit=motif_fit,
            struct_fit=struct_fit,
        )
        prov = {
            "retained_failure": True,
            "motif": motif,
            "motif_source": ROOT,
            "run_date": date.today().isoformat(),
            "PDB_revision": entry.get("rcsb_accession_info", {}),
            "numpy": np.__version__,
            "biopython": Bio.__version__,
            "PDB_entity": eid,
            "identity_verification": identity_method,
            "uniprot_accessions": uniprot_accs,
            "resolution": resolution,
            "resolution_A": res_A,
            "coordinate_source": coord_source,
            "symmetry_remapped": symmetry_remapped,
            "annotation_source": annotation_source,
            "dnaprodb_status": dnaprodb_status,
            "DNAproDB_processed_date": db["meta_data"]["processed_date"] if db else "ND",
            "program_versions": db["meta_data"]["program_versions"] if db else {},
            "duplexes_inspected": duplexes_inspected,
            "best_unmapped_score_bits": best_rejected_score,
            "min_score": args.min_score,
            "shuffled_pfm_control": args.shuffle_pfm_seed is not None,
            "shuffle_pfm_seed": args.shuffle_pfm_seed,
            "failure_reasons": sorted(set(failure_reasons)),
            "chemical_modifications_seen": chemical_modifications_seen,
            "fit_stats": {"motif_fit": motif_fit, "struct_fit": struct_fit},
            "structure_Pmid": pmid,
            "geometry_version": VERSION,
            "pfmc2_format_version": FORMAT_VERSION,
        }
        prefix.with_name(prefix.name + "_provenance.json").write_text(
            json.dumps(prov, indent=2, allow_nan=False) + "\n"
        )
        written_files.append(str(prefix.with_suffix(".pfmc2")))

    if inv is not None:
        inv_compact = {
            "structure_id": inv["structure_id"],
            "status": inv["status"],
            "interface_count": len(inv["interfaces"]),
            "interfaces": [
                {
                    "model": i["model"],
                    "interface_index": i["interface_index"],
                    "protein_chains": i["protein_chains"],
                    "dna_entity_id": i["dna_entity_id"],
                    "pair_count": len(i["pairs"]),
                    "pair_status": i["pair_status"],
                }
                for i in inv["interfaces"]
            ],
            "assembly_chains": db["meta_data"]["assembly_chains"],
            "assembly_chain_resolution": resolved_map["diagnostics"] if resolved_map else None,
            "unresolved_assembly_chains": resolved_map["unresolved"] if resolved_map else None,
        }
        (out / f"{tf}_{pdb}_inventory.json").write_text(
            json.dumps(inv_compact, indent=2, allow_nan=False) + "\n"
        )

    return dict(
        entity_id=eid,
        pdb=pdb,
        retrieved=True,
        identity_status=identity_method,
        resolution=resolution,
        coordinate_source=coord_source,
        symmetry_remapped=symmetry_remapped,
        dnaprodb_available=(db is not None),
        dnaprodb_status=dnaprodb_status,
        annotation_source=annotation_source,
        duplexes_inspected=duplexes_inspected,
        mapped=(len(modes) > 0),
        n_modes=len(modes),
        n_distinct_orientations=n_clusters,
        orientation_ambiguity=ambiguity,
        any_partial=any(m["is_partial"] for m in mode_summaries),
        any_geometry_ok=any(m["geometry_status"] == "ok" for m in mode_summaries),
        any_annotated=any(m["known_base_cells"] > 0 for m in mode_summaries),
        any_calibrated_sig=any(
            m["empirical_p"] is not None and m["empirical_p"] <= 0.05
            for m in mode_summaries
        ),
        best_score_bits=(
            mode_summaries[0]["score_bits"] if mode_summaries else best_rejected_score
        ),
        failure_reasons=sorted(set(failure_reasons)),
        written_files=written_files,
        modes=mode_summaries,
    )


def run(a):
    tf = a.tf.upper()
    if not re.fullmatch(r"[A-Z0-9_-]+", tf):
        raise ValueError("Use a human gene symbol (letters, digits, hyphen, underscore)")
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if getattr(a, "pfm_file", None):
        pfm_path = Path(a.pfm_file)
        mid = a.motif_id or pfm_path.stem
        motif = {
            "motif_ID": mid,
            "ID": mid,
            "symbol": tf,
            "organism": getattr(a, "organism_name", "Homo sapiens").replace(" ", "_"),
            "experiment": "local_pfm",
            "study": "local",
            "filename": pfm_path.name,
        }
    else:
        motif, pfm_path = choose_motif(tf, cache, a.motif_id)
    matrix = read_pfm(pfm_path)
    if a.shuffle_pfm_seed is not None:
        matrix = shuffle_pfm_columns(matrix, seed=a.shuffle_pfm_seed)
    pwm = pwm_from_pfm(matrix)

    taxon_ids = tuple(int(x) for x in str(getattr(a, "taxon_id", "9606")).split(",") if x.strip())
    organism_name = getattr(a, "organism_name", "Homo sapiens")
    uniprot_accs = resolve_human_uniprot(tf, cache, taxon_ids=taxon_ids)
    candidates = search_human_entities(tf, uniprot_accs, cache, organism_name=organism_name)
    if a.pdb:
        candidates = [x for x in candidates if x.split("_")[0] == a.pdb.upper()]
        if not candidates:
            # Explicit --pdb override: inspect entry's entities directly if search missed it.
            try:
                entry = get_json(RCSB + f"entry/{a.pdb.upper()}", cache / f"{a.pdb.upper()}_entry.json")
                n_ent = entry.get("rcsb_entry_info", {}).get("polymer_entity_count", 0)
                candidates = [f"{a.pdb.upper()}_{i}" for i in range(1, n_ent + 1)]
            except Exception:
                pass

    print(
        f"TF {tf} motif {motif['motif_ID']} (width={matrix.shape[1]}); "
        f"UniProt={uniprot_accs}; {len(candidates)} candidate entities",
        file=sys.stderr,
    )

    retained_structures = []
    skipped_non_human = []
    seen_pdbs = set()
    for eid in candidates:
        if len(retained_structures) >= a.max_candidates:
            break
        pdb = eid.split("_")[0]
        if pdb in seen_pdbs:
            continue
        try:
            res = _process_structure(eid, tf, uniprot_accs, motif, matrix, pwm, cache, out, a)
        except (HTTPError, URLError, ValueError, KeyError, OSError) as ex:
            print(f"Error processing {eid}: {ex}", file=sys.stderr)
            retained_structures.append(
                dict(
                    entity_id=eid,
                    pdb=pdb,
                    retrieved=True,
                    mapped=False,
                    n_modes=0,
                    n_distinct_orientations=0,
                    dnaprodb_available=False,
                    annotation_source="ND",
                    any_geometry_ok=False,
                    any_annotated=False,
                    any_calibrated_sig=False,
                    failure_reasons=[f"error:{type(ex).__name__}: {ex}"],
                    written_files=[],
                    modes=[],
                )
            )
            seen_pdbs.add(pdb)
            continue
        if not res["retrieved"]:
            skipped_non_human.append(res)
            continue
        seen_pdbs.add(pdb)
        retained_structures.append(res)
        for wf in res["written_files"]:
            print(wf)

    summary = dict(
        tf=tf,
        motif_id=motif["motif_ID"],
        motif_width=int(matrix.shape[1]),
        uniprot_accessions=uniprot_accs,
        generator_version=VERSION,
        shuffled_pfm_control=(a.shuffle_pfm_seed is not None),
        shuffle_pfm_seed=a.shuffle_pfm_seed,
        min_score=a.min_score,
        min_overlap=a.min_overlap,
        min_info_fraction=a.min_info_fraction,
        orientation_gap_bits=a.orientation_gap_bits,
        candidate_entities_total=len(candidates),
        structures_retained=len(retained_structures),
        skipped_non_human_count=len(skipped_non_human),
        retrieval_status=(
            "retrieved" if retained_structures else "no_human_tf_dna_structures"
        ),
        structures=retained_structures,
    )
    summary_path = out / f"{tf}_{motif['motif_ID']}_structures.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tf")
    p.add_argument("--motif-id")
    p.add_argument("--pfm-file", default=None, help="Local 4xW tab-separated PFM file (bypasses human SELEX catalogue)")
    p.add_argument("--taxon-id", default="9606", help="Comma-separated NCBI taxonomy ID(s) (e.g. '559292,4932' for S. cerevisiae)")
    p.add_argument("--organism-name", default="Homo sapiens", help="Scientific organism name for RCSB search")
    p.add_argument("--pdb")
    p.add_argument("--cache", default=".pfmc2_cache")
    p.add_argument("--out", default="results")
    p.add_argument("--max-candidates", type=int, default=3)
    p.add_argument("--min-score", type=float, default=0.0)
    p.add_argument("--min-overlap", type=int, default=6)
    p.add_argument("--min-info-fraction", type=float, default=0.7)
    p.add_argument("--orientation-gap-bits", type=float, default=0.5)
    p.add_argument("--shuffles", type=int, default=200)
    p.add_argument("--shuffle-seed", type=int, default=42)
    p.add_argument(
        "--shuffle-pfm-seed",
        type=int,
        default=None,
        help="Run with a deterministically column-shuffled negative-control PFM",
    )
    p.add_argument(
        "--dnaprodb-json",
        help="Local DNAproDB JSON record, array, or directory of per-PDB JSON files",
    )
    p.add_argument(
        "--dnaprodb-release",
        default="ND",
        help="Known source database release; do not guess",
    )
    p.add_argument("--plot", action="store_true")
    run(p.parse_args())