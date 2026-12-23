"""DNAproDB-first interface inventory and 3D-verified assembly chain mapping.

No geometry-based exclusion: every annotated interface and pair is preserved verbatim.
"""
from collections import defaultdict
import numpy as np


def parse_dnaprodb_id(item_id):
    """Parse DNAproDB nucleotide/residue ID like 'C.3. ' or 'B.-10.A' -> (chain, (num, icode))."""
    parts = item_id.split(".")
    if len(parts) < 3:
        raise ValueError(f"Malformed DNAproDB ID: {item_id!r}")
    chain = parts[0]
    num = int(parts[1])
    icode = parts[2] if parts[2] else " "
    if len(icode) != 1:
        icode = icode[0]
    return chain, (num, icode)


def format_dnaprodb_id(chain, key):
    """Format (chain, (num, icode)) into canonical DNAproDB ID 'C.3. '."""
    icode = key[1] if key[1] else " "
    return f"{chain}.{key[0]}.{icode}"


def inventory(record):
    """Preserve every annotated protein/DNA interface in every model.

    Pair IDs are retained verbatim, including mismatches and assembly chains.
    No assumption that author chain IDs equal assembly chain IDs.
    """
    dna_models = record["dna"]["models"]
    interface_models = record["interfaces"]["models"]
    if len(dna_models) != len(interface_models):
        raise ValueError("DNA and interface model counts differ")
    mapping = record["meta_data"]["assembly_chains"]
    result = []
    for model, (dna, interfaces) in enumerate(zip(dna_models, interface_models), 1):
        pairs = list(dna.get("pairs", []))
        entities = {e["id"]: e for e in dna.get("entities", [])}
        for index, interface in enumerate(interfaces):
            entity_id = interface.get("dna_entity_id")
            entity = entities.get(entity_id)
            ids = set(entity.get("pairs", [])) if entity is not None else set()
            selected = [
                p
                for p in pairs
                if p.get("id") in ids
                or (p["id1"] + "@" + p["id2"]) in ids
                or (p["id2"] + "@" + p["id1"]) in ids
            ]
            result.append(
                dict(
                    model=model,
                    interface_index=index,
                    protein_chains=list(interface.get("protein_chains", [])),
                    dna_entity_id=entity_id,
                    dna_entity=entity,
                    pairs=selected,
                    assembly_chains=mapping,
                    pair_status="mapped" if selected else "unresolved",
                    geometry_status="not_calculated",
                    source_interface=interface,
                )
            )
    return dict(
        structure_id=record["structure_id"],
        interfaces=result,
        status="retained",
        source_record=record,
    )


def _base_centroid(atoms):
    """Centroid of base heavy atoms (fallback to C1' or all heavy atoms)."""
    skip = {"P", "OP1", "OP2", "OP3", "O5'", "O3'"}
    pts = [
        a[0]
        for name, a in atoms.items()
        if a[1] != "H" and "'" not in name and name not in skip
    ]
    if not pts and "C1'" in atoms:
        pts = [atoms["C1'"][0]]
    if not pts:
        pts = [a[0] for a in atoms.values() if a[1] != "H"]
    return np.mean(pts, axis=0) if pts else None


def _candidate_asm_chains(asm_chains, auth_chain):
    """Return mmCIF assembly chains derived from author chain ID (e.g. 'B', 'B-2')."""
    out = []
    for cid in asm_chains:
        if cid == auth_chain or cid.startswith(auth_chain + "-"):
            out.append(cid)
    return sorted(out, key=lambda c: (c != auth_chain, c))


def resolve_assembly_chains(record, asm_chains, model_idx=0):
    """Verify and map DNAproDB assembly chain IDs to mmCIF (assembly or ASU) chain IDs.

    DNA chains are matched via 3D distance between DNAproDB nucleotide base origins and
    mmCIF base heavy-atom centroids. Protein chains are matched via 3D verification of
    DNAproDB direct H-bond distances (and fallback min-contact distances) to mapped DNA.
    Never silently guesses when symmetry copies are ambiguous.
    """
    mapping = record["meta_data"]["assembly_chains"]
    dna_map = {}
    prot_map = {}
    diagnostics = {}
    unresolved = []

    # 1. Resolve DNA chains by nucleotide base-origin coordinates.
    nucs_by_chain = defaultdict(list)
    for nuc in record["dna"].get("nucleotides", []):
        nucs_by_chain[nuc["chain"]].append(nuc)

    used_dna_asm = set()
    for dch_obj in record["dna"].get("chains", []):
        dch = dch_obj["id"] if isinstance(dch_obj, dict) else dch_obj
        auth = mapping.get(dch, dch)
        cands = _candidate_asm_chains(asm_chains, auth)
        nucs = nucs_by_chain.get(dch, [])
        scored = []
        for cid in cands:
            residues = asm_chains[cid]
            dists = []
            for nuc in nucs:
                origins = nuc.get("origin")
                if not origins or model_idx >= len(origins) or origins[model_idx] is None:
                    continue
                _, key = parse_dnaprodb_id(nuc["id"])
                entry = residues.get(key)
                if entry is None:
                    # Fallback on matching residue number ignoring ins_code whitespace quirk
                    entry = next((v for k, v in residues.items() if k[0] == key[0]), None)
                if entry is None:
                    continue
                cent = _base_centroid(entry[1])
                if cent is None:
                    continue
                dists.append(float(np.linalg.norm(cent - np.asarray(origins[model_idx], float))))
                if len(dists) >= 8:
                    break
            if dists:
                scored.append((float(np.mean(dists)), cid, len(dists)))
        scored.sort()
        if not scored:
            unresolved.append((dch, f"no coordinate overlap with candidates {cands}"))
            continue
        best_dist, best_cid, n_pts = scored[0]
        ambiguous = len(scored) > 1 and (scored[1][0] - best_dist) < 1.0
        if best_dist > 5.0 or ambiguous:
            unresolved.append(
                (dch, f"DNA coordinate match failed/ambiguous: {scored[:3]}")
            )
            continue
        dna_map[dch] = best_cid
        used_dna_asm.add(best_cid)
        diagnostics[dch] = dict(
            kind="dna",
            auth_chain=auth,
            asm_chain=best_cid,
            mean_origin_dist_A=round(best_dist, 4),
            n_checked=n_pts,
            verified_by="nucleotide_origin",
        )

    # 2. Collect interactions per protein chain from interfaces in model_idx.
    inters_by_prot = defaultdict(list)
    if model_idx < len(record["interfaces"].get("models", [])):
        for iface in record["interfaces"]["models"][model_idx]:
            for inter in iface.get("nucleotide-residue_interactions", []):
                inters_by_prot[inter["res_chain"]].append(inter)

    prot_chain_ids = [
        (c["id"] if isinstance(c, dict) else c)
        for c in record.get("protein", {}).get("chains", [])
    ]
    for iface in (
        record["interfaces"]["models"][model_idx]
        if model_idx < len(record["interfaces"].get("models", []))
        else []
    ):
        for pch in iface.get("protein_chains", []):
            if pch not in prot_chain_ids:
                prot_chain_ids.append(pch)

    for pch in prot_chain_ids:
        auth = mapping.get(pch, pch)
        cands = _candidate_asm_chains(asm_chains, auth)
        inters = inters_by_prot.get(pch, [])
        hb_scored = []
        dist_scored = []
        for cid in cands:
            p_residues = asm_chains[cid]
            hb_errs = []
            min_errs = []
            for inter in inters:
                dch = inter.get("nuc_chain")
                asm_dch = dna_map.get(dch)
                if not asm_dch:
                    continue
                _, n_key = parse_dnaprodb_id(inter["nuc_id"])
                _, r_key = parse_dnaprodb_id(inter["res_id"])
                n_entry = asm_chains[asm_dch].get(n_key)
                if n_entry is None:
                    n_entry = next(
                        (v for k, v in asm_chains[asm_dch].items() if k[0] == n_key[0]),
                        None,
                    )
                p_entry = p_residues.get(r_key)
                if p_entry is None:
                    p_entry = next(
                        (v for k, v in p_residues.items() if k[0] == r_key[0]), None
                    )
                if n_entry is None or p_entry is None:
                    continue
                for hb in inter.get("hbonds", []):
                    if hb.get("water_id") != "NA":
                        continue
                    na = n_entry[1].get(hb.get("nuc_atom"))
                    pa = p_entry[1].get(hb.get("res_atom"))
                    if na is not None and pa is not None and hb.get("distance") is not None:
                        d = float(np.linalg.norm(na[0] - pa[0]))
                        hb_errs.append(abs(d - float(hb["distance"])))
                if len(min_errs) < 12 and inter.get("min_distance") is not None:
                    n_pts = [a[0] for a in n_entry[1].values() if a[1] != "H"]
                    p_pts = [a[0] for a in p_entry[1].values() if a[1] != "H"]
                    if n_pts and p_pts:
                        na = np.asarray(n_pts, float)
                        pa = np.asarray(p_pts, float)
                        md = float(
                            np.sqrt(np.min(np.sum((pa[:, None] - na[None, :]) ** 2, axis=2)))
                        )
                        min_errs.append(abs(md - float(inter["min_distance"])))
                if len(hb_errs) >= 12:
                    break
            if hb_errs:
                hb_scored.append((float(np.mean(hb_errs)), cid, len(hb_errs)))
            if min_errs:
                dist_scored.append((float(np.mean(min_errs)), cid, len(min_errs)))

        if hb_scored:
            hb_scored.sort()
            best_err, best_cid, n_pts = hb_scored[0]
            ambiguous = len(hb_scored) > 1 and (hb_scored[1][0] - best_err) < 0.25
            if best_err <= 0.35 and not ambiguous:
                prot_map[pch] = best_cid
                diagnostics[pch] = dict(
                    kind="protein",
                    auth_chain=auth,
                    asm_chain=best_cid,
                    mean_hbond_err_A=round(best_err, 5),
                    n_checked=n_pts,
                    verified_by="hbond_distance",
                )
                continue
        if dist_scored:
            dist_scored.sort()
            best_err, best_cid, n_pts = dist_scored[0]
            ambiguous = len(dist_scored) > 1 and (dist_scored[1][0] - best_err) < 0.5
            if best_err <= 0.75 and not ambiguous:
                prot_map[pch] = best_cid
                diagnostics[pch] = dict(
                    kind="protein",
                    auth_chain=auth,
                    asm_chain=best_cid,
                    mean_contact_err_A=round(best_err, 4),
                    n_checked=n_pts,
                    verified_by="contact_min_distance",
                )
                continue
        if len(cands) == 1:
            prot_map[pch] = cands[0]
            diagnostics[pch] = dict(
                kind="protein",
                auth_chain=auth,
                asm_chain=cands[0],
                verified_by="unique_author_chain",
            )
        else:
            unresolved.append(
                (pch, f"protein coordinate match unresolved for auth={auth}, cands={cands}")
            )

    chain_map = {}
    chain_map.update(dna_map)
    chain_map.update(prot_map)
    return dict(
        chain_map=chain_map,
        dna_map=dna_map,
        protein_map=prot_map,
        diagnostics=diagnostics,
        unresolved=unresolved,
    )


def extract_interface_duplexes(record, inv_entry):
    """Extract oriented two-chain DNA duplexes from a DNAproDB inventory entry.

    Handles canonical helices, imperfect helices with mismatches, and nicked strands
    whose segments belong to the same DNAproDB chain (e.g. 4R2A B1@B2@C1).
    Returns a list of duplex dicts with ordered nucleotide IDs and pair mappings.
    """
    pairs = inv_entry.get("pairs", [])
    if not pairs:
        return []
    chain_nucs = {
        c["id"]: list(c.get("nucleotide_ids", []))
        for c in record["dna"].get("chains", [])
        if isinstance(c, dict)
    }
    by_chain_pair = defaultdict(list)
    for p in pairs:
        c1, _ = parse_dnaprodb_id(p["id1"])
        c2, _ = parse_dnaprodb_id(p["id2"])
        if c1 == c2:
            continue
        key = tuple(sorted((c1, c2)))
        if c1 == key[0]:
            by_chain_pair[key].append((p["id1"], p["id2"], bool(p.get("mismatched", False))))
        else:
            by_chain_pair[key].append((p["id2"], p["id1"], bool(p.get("mismatched", False))))

    duplexes = []
    entity = inv_entry.get("dna_entity") or {}
    chem_mod = entity.get("chemical_modifications") or {}
    for (c1, c2), plist in sorted(by_chain_pair.items()):
        if len(plist) < 2:
            continue
        order1 = {nid: idx for idx, nid in enumerate(chain_nucs.get(c1, []))}
        order2 = {nid: idx for idx, nid in enumerate(chain_nucs.get(c2, []))}
        # Order pairs along chain c1 in 5' -> 3' order.
        plist_sorted = sorted(
            plist,
            key=lambda x: order1.get(x[0], parse_dnaprodb_id(x[0])[1][0]),
        )
        # Verify antiparallel ordering along c2 (decreasing index along c2) when indices exist.
        idx2 = [order2.get(x[1]) for x in plist_sorted]
        antiparallel = True
        if all(v is not None for v in idx2) and len(idx2) >= 2:
            diffs = [idx2[k + 1] - idx2[k] for k in range(len(idx2) - 1)]
            antiparallel = all(d < 0 for d in diffs)
        duplexes.append(
            dict(
                dna_entity_id=inv_entry.get("dna_entity_id"),
                entity_type=entity.get("type", "unknown"),
                chain1=c1,
                chain2=c2,
                pairs=plist_sorted,
                n_pairs=len(plist_sorted),
                n_mismatched=sum(1 for x in plist_sorted if x[2]),
                antiparallel=antiparallel,
                chemical_modifications=chem_mod,
            )
        )
    return duplexes


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    from dnaprodb_io import load_local

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdb")
    p.add_argument("json")
    p.add_argument("output")
    a = p.parse_args()
    result = inventory(load_local(a.json, a.pdb))
    Path(a.output).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
