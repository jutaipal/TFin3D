#!/usr/bin/env python3
"""Bounded, resumable PFMC2 batch runner with shuffled-PFM controls and separate coverage reports."""
import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from dna_motif_vector import AA, BASES, MASS, pwm_from_pfm, read_pfm
from dnaprodb_io import load_local, select_record
from generate_pfmc2 import ROOT, VERSION, fetch, read_cif
from partial_alignment import shuffle_pfm_columns

HERE = Path(__file__).resolve().parent


def manifest(path):
    with open(path) as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    keys = set()
    for r in rows:
        for field in ("tf", "motif_id"):
            if not re.fullmatch(r"[A-Za-z0-9_-]+", r[field]):
                raise ValueError(f"Invalid {field}: {r[field]}")
        if r.get("pdb") and not re.fullmatch(r"[A-Za-z0-9]{4}", r["pdb"]):
            raise ValueError(f"Invalid PDB: {r['pdb']}")
        key = (r["tf"], r["motif_id"])
        if key in keys:
            raise ValueError(f"Duplicate job: {key}")
        keys.add(key)
    return rows


def _load_cached_chains(cache, pdb, coord_source):
    if coord_source == "rcsb_assembly1_cif" and (cache / f"{pdb}-assembly1.cif.gz").exists():
        return read_cif(cache / f"{pdb}-assembly1.cif.gz")
    if coord_source == "rcsb_assembly2_cif" and (cache / f"{pdb}-assembly2.cif.gz").exists():
        return read_cif(cache / f"{pdb}-assembly2.cif.gz")
    if (cache / f"{pdb}.cif").exists():
        return read_cif(cache / f"{pdb}.cif")
    if (cache / f"{pdb}-assembly1.cif.gz").exists():
        return read_cif(cache / f"{pdb}-assembly1.cif.gz")
    raise ValueError(f"Missing cached coordinates for {pdb} ({coord_source})")


def validate(pf, cache):
    """Validate a PFMC2 record (mapped mode or retained failure) against source cache."""
    pf = Path(pf)
    cache = Path(cache)

    def require(ok, message):
        if not ok:
            raise ValueError(message)

    rows = [x.split("\t") for x in pf.read_text().splitlines()]
    require(len(rows) in (21, 23, 25) and len(rows[0]) > 0, "Wrong PFMC2 dimensions")
    fmt_ver = rows[20][0] if len(rows) >= 21 and rows[20] else ""
    if fmt_ver in ("0.2", "0.3"):
        exp_rows = 25 if fmt_ver == "0.3" else 23
        require(len(rows) == exp_rows, f"PFMC2 {fmt_ver} requires {exp_rows} rows")
        require(len(rows[21]) == 6, "Row 22 requires 6 numeric fields")
        require(len(rows[22]) == 7, "Row 23 requires 7 numeric fields")
        num_rows = (21, 22, 23) if fmt_ver == "0.3" else (21, 22)
        if fmt_ver == "0.3":
            require(len(rows[23]) == 8, "Row 24 requires 8 numeric fields")
            require(len(rows[24]) == len(rows[0]), "Row 25 width mismatch")
            for val in rows[24]:
                if val != "ND":
                    try:
                        iv = int(val)
                        require(0 <= iv <= 15, f"Row 25 bitmask out of 0..15: {val}")
                    except ValueError:
                        raise ValueError(f"Non-integer value {val!r} in row 25")
        for r_idx in num_rows:
            for val in rows[r_idx]:
                if val != "ND":
                    try:
                        fval = float(val)
                        require(np.isfinite(fval), f"Non-finite value in row {r_idx+1}")
                    except ValueError:
                        raise ValueError(f"Non-numeric value {val!r} in row {r_idx+1}")
    else:
        require(len(rows) == 21, "PFMC2 0.1 requires 21 rows")
    m = len(rows[0])
    require(all(len(x) == m for x in rows[:16]), "Unequal matrix widths")
    prefix = pf.with_suffix("")
    prov_path = Path(str(prefix) + "_provenance.json")
    require(prov_path.exists(), "Missing provenance JSON")
    prov = json.loads(prov_path.read_text())
    motif = prov["motif"]
    require(
        motif["organism"] == "Homo_sapiens" and motif["experiment"] == "HT-SELEX",
        "Wrong motif source",
    )
    matrix = read_pfm(cache / Path(motif["filename"]).name)
    if prov.get("shuffled_pfm_control"):
        matrix = shuffle_pfm_columns(matrix, seed=prov["shuffle_pfm_seed"])
    require(np.allclose(np.array(rows[:4], float), matrix, rtol=5e-6, atol=1e-8), "PFM mismatch")
    pdb = rows[17][2]
    require(rows[17][3] == motif["motif_ID"], "Motif ID mismatch")

    if fmt_ver in ("0.2", "0.3") and "fit_stats" in prov:
        mf = prov["fit_stats"]["motif_fit"]
        sf = prov["fit_stats"]["struct_fit"]
        r22_keys = ("score_bits", "score_gap_bits", "empirical_p", "motif_start", "overlap_bp", "min_heavy_dist_A")
        r23_keys = ("resolution_A", "n_paired_bp", "axis_rms_A", "mean_rise_A", "symmetry_flag", "total_modes", "symmetry_group_size")
        for cell, k in zip(rows[21], r22_keys):
            v = mf.get(k)
            if v is None:
                require(cell == "ND", f"Row 22 {k} expected ND, got {cell}")
            else:
                require(cell != "ND" and abs(float(cell) - float(v)) < 1e-2, f"Row 22 {k} mismatch")
        for cell, k in zip(rows[22], r23_keys):
            v = sf.get(k)
            if v is None:
                require(cell == "ND", f"Row 23 {k} expected ND, got {cell}")
            else:
                require(cell != "ND" and abs(float(cell) - float(v)) < 1e-2, f"Row 23 {k} mismatch")
    if fmt_ver == "0.3" and prov.get("footprint"):
        env = prov["footprint"].get("envelope") or {}
        r24_keys = ("dna_pos_min", "dna_pos_max", "body_pos_min", "body_pos_max", "phi_start", "phi_span", "r_min_A", "r_max_A")
        for cell, k in zip(rows[23], r24_keys):
            v = env.get(k)
            if v is None:
                require(cell == "ND", f"Row 24 {k} expected ND, got {cell}")
            else:
                require(cell != "ND" and abs(float(cell) - float(v)) < 0.02, f"Row 24 {k} mismatch")
        cm = prov["footprint"].get("col_masks") or []
        if len(cm) == m:
            for cell, exp in zip(rows[24], cm):
                require(cell == ("ND" if exp == "ND" or exp is None else str(int(exp))), "Row 25 mismatch")

    # Verify exact human TF entity identity from cached polymer entity JSON.
    entity = json.loads((cache / f"{prov['PDB_entity']}.json").read_text())
    orgs = entity.get("rcsb_entity_source_organism") or []
    human_orgs = [o for o in orgs if o.get("ncbi_taxonomy_id") == 9606]
    require(bool(human_orgs), "Protein identity mismatch: non-human organism")
    uniprots = set(prov.get("uniprot_accessions") or [])
    ent_refs = {
        r.get("database_accession")
        for r in (
            entity.get("rcsb_polymer_entity_container_identifiers", {}).get(
                "reference_sequence_identifiers"
            )
            or []
        )
        if r.get("database_name") == "UniProt"
    }
    gene_ok = any(
        any((g.get("value") or "").upper() == motif["symbol"].upper() for g in o.get("rcsb_gene_name") or [])
        for o in human_orgs
    )
    uni_ok = bool(uniprots and (ent_refs & uniprots))
    require(gene_ok or uni_ok, "Protein identity mismatch")

    # Retained unmapped / failure record validation.
    if prov.get("retained_failure"):
        require(all(x == "ND" for row in rows[4:16] for x in row), "Retained failure must use ND for contacts")
        require(rows[16] == ["ND", "ND", "ND", "ND"], "Retained failure must use ND for geometry")
        require(rows[20][2:6] == ["ND", "ND", "ND", "ND"], "Retained failure must use ND for unknown chains/offset")
        return dict(
            pdb=pdb,
            width=m,
            retained_failure=True,
            known_base_cells=0,
            possible_base_cells=4 * m,
            direct_base_hbonds=0,
        )

    # Mapped mode validation (supports v0.2 legacy and v0.3 extended mapping JSON).
    mapping_path = Path(str(prefix) + "_motif_mapping.json")
    require(mapping_path.exists(), "Missing motif_mapping JSON")
    mapping = json.loads(mapping_path.read_text())
    require(mapping["motif_id"] == motif["motif_ID"], "Mapping motif ID mismatch")
    require(mapping["structure_id"].upper() == pdb, "PDB ID mismatch")
    require(mapping["protein_chain"] == rows[20][4], "Protein chain mismatch")

    # Verify protein chain maps back to an exact author chain of the verified entity.
    auth_asym = set(entity["rcsb_polymer_entity_container_identifiers"]["auth_asym_ids"])
    chains_meta = prov.get("chains") or {}
    author_prot = chains_meta.get("author_protein_chain", rows[20][4])
    require(author_prot in auth_asym, f"Protein entity chain mismatch: {author_prot} not in {auth_asym}")

    nuc = mapping["nucleotide_mapping"]
    require([n["column"] for n in nuc] == list(range(1, m + 1)), "Mapping column mismatch")

    # Verify PWM score on observed motif columns.
    pwm = pwm_from_pfm(matrix)
    word = prov["match"]
    require(word == mapping["motif_match"], "Motif sequence mismatch")
    lo = int(mapping.get("motif_start_0based", 0))
    hi = int(mapping.get("motif_end_0based", m))
    require(hi - lo == len(word), "Motif span length mismatch")
    score = float(pwm[["ACGT".index(b) for b in word], np.arange(lo, hi)].sum())
    require(abs(score - prov["score_bits"]) < 1e-6, "PWM score mismatch")

    # Verify observed vs unobserved column consistency with partial alignment bounds.
    for col_idx, n in enumerate(nuc):
        if lo <= col_idx < hi:
            require(n["forward"] is not None, f"Expected observed nucleotide at column {col_idx+1}")
        else:
            require(n["forward"] is None and n["reverse"] is None, f"Unobserved overhang column {col_idx+1} must be None")
            require(all(rows[r][col_idx] == "ND" for r in range(4, 16)), f"Unobserved overhang column {col_idx+1} must have ND contacts")

    # Verify 3D coordinates & geometry when geometry succeeded.
    coord_source = mapping.get("coordinate_source", "rcsb_asu_cif")
    geom_status = mapping.get("geometry_status", "ok")
    g = mapping.get("geometry")
    if geom_status == "ok" and g is not None:
        chains = _load_cached_chains(cache, pdb, coord_source)
        asm_prot = mapping.get("asm_protein_chain", rows[20][4])
        require(asm_prot in chains, f"Missing assembly protein chain {asm_prot} in {coord_source}")
        atoms = [
            a
            for res, ats in chains[asm_prot].values()
            if res in AA
            for a in ats.values()
            if a[1] in MASS
        ]
        com = np.average([a[0] for a in atoms], axis=0, weights=[MASS[a[1]] for a in atoms])
        require(np.allclose(com, mapping["com_A"], atol=1e-6, rtol=0), "COM differs from observed atoms")
        basis = np.asarray(mapping["basis"], dtype=float)
        v = basis @ (np.asarray(mapping["com_A"], float) - np.asarray(mapping["origin_A"], float))
        require(
            np.allclose(basis @ basis.T, np.eye(3), atol=1e-6) and np.linalg.det(basis) > 0,
            "Invalid frame",
        )
        require(
            abs(np.hypot(*v[:2]) - g["r"]) < 1e-6 and abs(v[2] - g["z"]) < 1e-6,
            "Incorrect cylindrical projection",
        )
        if g["phi"] is not None:
            require(
                abs((np.degrees(np.arctan2(v[1], v[0])) - g["phi"] + 180) % 360 - 180) < 1e-6,
                "Incorrect azimuth",
            )
        require(
            all(
                (x == "ND" and g[k] is None) or abs(float(x) - g[k]) < 1e-5
                for x, k in zip(rows[16], ("pfm_position", "phi", "r", "z"))
            ),
            "Geometry export mismatch",
        )
    else:
        require(rows[16] == ["ND", "ND", "ND", "ND"], "Failed geometry must export ND")

    # Verify contact rows against DNAproDB or PDB fallback rules.
    ann_source = mapping.get("annotation_source", "DNAproDB")
    bonds = mapping.get("direct_hbonds", [])
    require(
        len({(b["nucleotide"], b["residue"], b["nucleotide_atom"], b["protein_atom"]) for b in bonds})
        == len(bonds),
        "Duplicate bonds",
    )
    # All 8 backbone groove rows must remain ND.
    for r_idx in (4, 5, 6, 7, 12, 13, 14, 15):
        require(all(x == "ND" for x in rows[r_idx]), f"Backbone groove row {r_idx+1} must remain ND")

    known = positives = 0
    if ann_source == "DNAproDB":
        source = mapping["dnaprodb_source"]
        db = (
            select_record(json.loads((cache / f"{pdb}_dnaprodb.json").read_text()), pdb)
            if source == "API/cache"
            else load_local(source, pdb)
        )
        pairs = {
            frozenset((p["id1"], p["id2"]))
            for p in db["dna"]["models"][0]["pairs"]
            if not p["mismatched"]
        }
        for i, n in enumerate(nuc):
            for r, key, groove in (
                (8, "forward", "wg"),
                (9, "forward", "sg"),
                (10, "reverse", "sg"),
                (11, "reverse", "wg"),
            ):
                x = rows[r][i]
                if x == "ND":
                    continue
                require(
                    n["forward"] is not None
                    and n["reverse"] is not None
                    and frozenset((n["forward"], n["reverse"])) in pairs,
                    "Evaluated cell lacks non-mismatched DNAproDB pair",
                )
                expected = sum(
                    b["nucleotide"] == n[key] and b["moiety"] == groove for b in bonds
                )
                require(int(x) == expected, "Contact count mismatch")
                known += 1
                positives += expected
    else:
        require(
            all(x == "ND" for row in rows[4:16] for x in row),
            "PDB fallback must use ND for all contact rows",
        )

    return dict(
        pdb=pdb,
        width=m,
        retained_failure=False,
        is_partial=bool(mapping.get("is_partial_match", False)),
        score_bits=score,
        score_max_bits=float(pwm.max(axis=0).sum()),
        score_gap_bits=prov.get("score_gap_bits"),
        annotation_source=ann_source,
        geometry_status=geom_status,
        known_base_cells=known,
        possible_base_cells=4 * m,
        direct_base_hbonds=positives,
        position=g["pfm_position"] if g else None,
        azimuth=g["phi"] if g else None,
        radial_A=g["r"] if g else None,
        axial_A=g["z"] if g else None,
        anchor_offset_bp=mapping.get("anchor_offset_bp"),
    )


def _run_generator_and_validate(row, out, cache, args, shuffle_pfm_seed=None):
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-u",
        str(HERE / "generate_pfmc2.py"),
        row["tf"],
        "--motif-id",
        row["motif_id"],
        "--cache",
        str(cache),
        "--out",
        str(out),
        "--max-candidates",
        str(args.max_candidates),
        "--min-score",
        str(args.min_score),
        "--min-overlap",
        str(args.min_overlap),
        "--min-info-fraction",
        str(args.min_info_fraction),
        "--orientation-gap-bits",
        str(args.orientation_gap_bits),
        "--shuffles",
        str(args.shuffles),
        "--shuffle-seed",
        str(args.shuffle_seed),
    ]
    if row.get("pdb"):
        cmd += ["--pdb", row["pdb"]]
    if args.dnaprodb_json:
        cmd += ["--dnaprodb-json", args.dnaprodb_json]
    if shuffle_pfm_seed is not None:
        cmd += ["--shuffle-pfm-seed", str(shuffle_pfm_seed)]

    start = time.monotonic()
    with (out / "run.log").open("w") as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
    elapsed = round(time.monotonic() - start, 2)
    if result.returncode != 0:
        return dict(
            status="generation_failed",
            returncode=result.returncode,
            error="See run.log",
            elapsed_s=elapsed,
            structures=[],
            validated_pfmc2=0,
        )
    summary_file = out / f"{row['tf'].upper()}_{row['motif_id']}_structures.json"
    if not summary_file.exists():
        return dict(
            status="generation_failed",
            returncode=result.returncode,
            error="Missing structures.json",
            elapsed_s=elapsed,
            structures=[],
            validated_pfmc2=0,
        )
    sdata = json.loads(summary_file.read_text())
    pfmc2_files = sorted(out.glob("*.pfmc2"))
    validated = 0
    val_errors = []
    for pf in pfmc2_files:
        try:
            validate(pf, cache)
            validated += 1
        except Exception as ex:
            val_errors.append(f"{pf.name}: {type(ex).__name__}: {ex}")
    status = "validation_failed" if val_errors else "validated"
    return dict(
        status=status,
        returncode=0,
        elapsed_s=elapsed,
        validated_pfmc2=validated,
        total_pfmc2=len(pfmc2_files),
        validation_errors=val_errors,
        summary=sdata,
    )


def job(row, args, metadata):
    name = row["tf"] + "_" + row["motif_id"]
    out = args.out / name
    cache = args.cache
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    status_path = out / "status.json"
    config = dict(
        row=row,
        max_candidates=args.max_candidates,
        min_score=args.min_score,
        min_overlap=args.min_overlap,
        min_info_fraction=args.min_info_fraction,
        orientation_gap_bits=args.orientation_gap_bits,
        shuffles=args.shuffles,
        shuffle_seed=args.shuffle_seed,
        shuffled_controls=args.shuffled_controls,
        dnaprodb_json=args.dnaprodb_json,
        generator_version=VERSION,
    )
    if status_path.exists() and not args.retry_success:
        previous = json.loads(status_path.read_text())
        if previous.get("status") == "validated" and previous.get("config") == config:
            return previous

    record = dict(
        tf=row["tf"],
        motif_id=row["motif_id"],
        family=row.get("family", ""),
        config=config,
    )
    try:
        real_res = _run_generator_and_validate(row, out, cache, args, shuffle_pfm_seed=None)
        record.update(real_res)
    except subprocess.TimeoutExpired:
        record.update(status="timeout", error=f"Exceeded {args.timeout}s")
    except Exception as ex:
        record.update(status="validation_failed", error=f"{type(ex).__name__}: {ex}")

    # Run deterministic end-to-end shuffled-PFM controls reusing the exact same structure cache.
    ctrl_results = []
    if args.shuffled_controls > 0 and record.get("status") == "validated":
        for rep in range(args.shuffled_controls):
            seed = args.control_seed_base + rep * 1009 + sum(ord(c) for c in row["tf"])
            ctrl_out = args.out / "shuffled_controls" / name / f"rep_{rep+1:02d}"
            try:
                cres = _run_generator_and_validate(
                    row, ctrl_out, cache, args, shuffle_pfm_seed=seed
                )
                csum = cres.get("summary") or {}
                cstructs = csum.get("structures") or []
                ctrl_results.append(
                    dict(
                        rep=rep + 1,
                        seed=seed,
                        status=cres["status"],
                        structures_retained=len(cstructs),
                        structures_mapped=sum(1 for s in cstructs if s.get("mapped")),
                        structures_calibrated_sig=sum(
                            1 for s in cstructs if s.get("any_calibrated_sig")
                        ),
                        structures_annotated=sum(1 for s in cstructs if s.get("any_annotated")),
                        modes_total=sum(s.get("n_modes", 0) for s in cstructs),
                        best_score_bits=max(
                            (
                                s["best_score_bits"]
                                for s in cstructs
                                if s.get("best_score_bits") is not None
                            ),
                            default=None,
                        ),
                    )
                )
            except Exception as ex:
                ctrl_results.append(
                    dict(rep=rep + 1, seed=seed, status="error", error=f"{type(ex).__name__}: {ex}")
                )
    record["shuffled_controls"] = ctrl_results

    tmp = status_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(status_path)
    return record


def write_coverage_tables(records, out_dir):
    """Emit separate retrieval, mapping, annotation, and shuffled-control coverage TSVs."""
    records = sorted(records, key=lambda x: (x["tf"], x["motif_id"]))

    # 1. Retrieval coverage (TF level).
    ret_fields = [
        "tf",
        "motif_id",
        "family",
        "uniprot_accessions",
        "candidate_entities_total",
        "structures_retained",
        "dnaprodb_available",
        "pdb_fallback_only",
        "symmetry_remapped",
        "retrieval_status",
    ]
    with (out_dir / "retrieval_coverage.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ret_fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in records:
            s = r.get("summary") or {}
            structs = s.get("structures") or []
            w.writerow(
                dict(
                    tf=r["tf"],
                    motif_id=r["motif_id"],
                    family=r.get("family", ""),
                    uniprot_accessions=",".join(s.get("uniprot_accessions") or []) or "ND",
                    candidate_entities_total=s.get("candidate_entities_total", "ND"),
                    structures_retained=len(structs),
                    dnaprodb_available=sum(1 for x in structs if x.get("dnaprodb_available")),
                    pdb_fallback_only=sum(
                        1 for x in structs if not x.get("dnaprodb_available")
                    ),
                    symmetry_remapped=sum(1 for x in structs if x.get("symmetry_remapped")),
                    retrieval_status=s.get("retrieval_status", r.get("status")),
                )
            )

    # 2. Mapping coverage (structure level).
    map_fields = [
        "tf",
        "motif_id",
        "pdb",
        "coordinate_source",
        "symmetry_remapped",
        "mapped",
        "n_modes",
        "n_distinct_orientations",
        "orientation_ambiguity",
        "any_partial",
        "any_geometry_ok",
        "best_score_bits",
        "best_empirical_p",
        "any_calibrated_sig",
        "failure_reasons",
    ]
    with (out_dir / "mapping_coverage.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=map_fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in records:
            s = r.get("summary") or {}
            structs = s.get("structures") or []
            if not structs:
                w.writerow(
                    dict(
                        tf=r["tf"],
                        motif_id=r["motif_id"],
                        pdb="ND",
                        coordinate_source="ND",
                        symmetry_remapped="ND",
                        mapped=False,
                        n_modes=0,
                        n_distinct_orientations=0,
                        orientation_ambiguity="no_structures",
                        any_partial=False,
                        any_geometry_ok=False,
                        best_score_bits="ND",
                        best_empirical_p="ND",
                        any_calibrated_sig=False,
                        failure_reasons=s.get("retrieval_status", r.get("status")),
                    )
                )
                continue
            for st in structs:
                pvals = [
                    m["empirical_p"]
                    for m in st.get("modes", [])
                    if m.get("empirical_p") is not None
                ]
                w.writerow(
                    dict(
                        tf=r["tf"],
                        motif_id=r["motif_id"],
                        pdb=st["pdb"],
                        coordinate_source=st.get("coordinate_source", "ND"),
                        symmetry_remapped=st.get("symmetry_remapped", False),
                        mapped=st.get("mapped", False),
                        n_modes=st.get("n_modes", 0),
                        n_distinct_orientations=st.get("n_distinct_orientations", 0),
                        orientation_ambiguity=st.get("orientation_ambiguity", "ND"),
                        any_partial=st.get("any_partial", False),
                        any_geometry_ok=st.get("any_geometry_ok", False),
                        best_score_bits=(
                            f"{st['best_score_bits']:.4f}"
                            if st.get("best_score_bits") is not None
                            else "ND"
                        ),
                        best_empirical_p=f"{min(pvals):.4f}" if pvals else "ND",
                        any_calibrated_sig=st.get("any_calibrated_sig", False),
                        failure_reasons="; ".join(st.get("failure_reasons") or []),
                    )
                )

    # 3. Annotation coverage (mode / retained structure level).
    ann_fields = [
        "tf",
        "motif_id",
        "pdb",
        "mode_index",
        "protein_chain",
        "motif_chain",
        "partner_chain",
        "is_partial",
        "information_fraction",
        "geometry_status",
        "pfm_position",
        "phi",
        "r",
        "z",
        "anchor_offset_bp",
        "resolution_A",
        "n_paired_bp",
        "axis_rms_A",
        "mean_rise_A",
        "symmetry_group_id",
        "symmetry_group_size",
        "is_symmetry_representative",
        "annotation_source",
        "annotation_status",
        "known_base_cells",
        "possible_base_cells",
        "direct_base_hbonds",
    ]
    with (out_dir / "annotation_coverage.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ann_fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in records:
            s = r.get("summary") or {}
            for st in s.get("structures") or []:
                modes = st.get("modes") or []
                if not modes:
                    res_val = st.get("resolution")
                    res_num = (
                        f"{float(res_val[0]):.2f}"
                        if isinstance(res_val, list) and res_val and res_val[0] is not None
                        else "ND"
                    )
                    w.writerow(
                        dict(
                            tf=r["tf"],
                            motif_id=r["motif_id"],
                            pdb=st["pdb"],
                            mode_index="ND",
                            protein_chain="ND",
                            motif_chain="ND",
                            partner_chain="ND",
                            is_partial="ND",
                            information_fraction="ND",
                            geometry_status="unmapped",
                            pfm_position="ND",
                            phi="ND",
                            r="ND",
                            z="ND",
                            anchor_offset_bp="ND",
                            resolution_A=res_num,
                            n_paired_bp="ND",
                            axis_rms_A="ND",
                            mean_rise_A="ND",
                            symmetry_group_id="ND",
                            symmetry_group_size="ND",
                            is_symmetry_representative="ND",
                            annotation_source=st.get("annotation_source", "ND"),
                            annotation_status="retained_unmapped",
                            known_base_cells=0,
                            possible_base_cells=4 * s.get("motif_width", 0),
                            direct_base_hbonds=0,
                        )
                    )
                    continue
                for m in modes:
                    w.writerow(
                        dict(
                            tf=r["tf"],
                            motif_id=r["motif_id"],
                            pdb=st["pdb"],
                            mode_index=m["mode_index"],
                            protein_chain=m["protein_chain"],
                            motif_chain=m["motif_chain"],
                            partner_chain=m["partner_chain"],
                            is_partial=m["is_partial"],
                            information_fraction=f"{m['information_fraction']:.4f}",
                            geometry_status=m["geometry_status"],
                            pfm_position=(
                                f"{m['pfm_position']:.4f}"
                                if m.get("pfm_position") is not None
                                else "ND"
                            ),
                            phi=f"{m['phi']:.4f}" if m.get("phi") is not None else "ND",
                            r=f"{m['r']:.4f}" if m.get("r") is not None else "ND",
                            z=f"{m['z']:.4f}" if m.get("z") is not None else "ND",
                            anchor_offset_bp=(
                                m["anchor_offset_bp"]
                                if m.get("anchor_offset_bp") is not None
                                else "ND"
                            ),
                            resolution_A=(
                                f"{m['resolution_A']:.2f}"
                                if m.get("resolution_A") is not None
                                else "ND"
                            ),
                            n_paired_bp=(
                                m["n_paired_bp"]
                                if m.get("n_paired_bp") is not None
                                else "ND"
                            ),
                            axis_rms_A=(
                                f"{m['axis_rms_A']:.4f}"
                                if m.get("axis_rms_A") is not None
                                else "ND"
                            ),
                            mean_rise_A=(
                                f"{m['mean_rise_A']:.4f}"
                                if m.get("mean_rise_A") is not None
                                else "ND"
                            ),
                            symmetry_group_id=(
                                m["symmetry_group_id"]
                                if m.get("symmetry_group_id") is not None
                                else "ND"
                            ),
                            symmetry_group_size=m.get("symmetry_group_size", "ND"),
                            is_symmetry_representative=m.get(
                                "is_symmetry_representative", "ND"
                            ),
                            annotation_source=m["annotation_source"],
                            annotation_status=m["annotation_status"],
                            known_base_cells=m["known_base_cells"],
                            possible_base_cells=m["possible_base_cells"],
                            direct_base_hbonds=m["direct_base_hbonds"],
                        )
                    )

    # 4. Shuffled-PFM control comparison (TF level).
    ctrl_fields = [
        "tf",
        "motif_id",
        "structures_retained",
        "real_structures_mapped",
        "real_structures_sig_p05",
        "real_best_score_bits",
        "control_replicates",
        "ctrl_mean_mapped_structures",
        "ctrl_mean_sig_p05_structures",
        "ctrl_any_mapped_reps",
        "ctrl_any_sig_p05_reps",
        "ctrl_max_score_bits",
    ]
    with (out_dir / "shuffled_controls.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ctrl_fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in records:
            s = r.get("summary") or {}
            structs = s.get("structures") or []
            ctrls = r.get("shuffled_controls") or []
            real_scores = [
                st["best_score_bits"]
                for st in structs
                if st.get("best_score_bits") is not None
            ]
            ctrl_scores = [
                c["best_score_bits"]
                for c in ctrls
                if c.get("best_score_bits") is not None
            ]
            w.writerow(
                dict(
                    tf=r["tf"],
                    motif_id=r["motif_id"],
                    structures_retained=len(structs),
                    real_structures_mapped=sum(1 for x in structs if x.get("mapped")),
                    real_structures_sig_p05=sum(
                        1 for x in structs if x.get("any_calibrated_sig")
                    ),
                    real_best_score_bits=(
                        f"{max(real_scores):.4f}" if real_scores else "ND"
                    ),
                    control_replicates=len(ctrls),
                    ctrl_mean_mapped_structures=(
                        f"{np.mean([c['structures_mapped'] for c in ctrls]):.3f}"
                        if ctrls
                        else "ND"
                    ),
                    ctrl_mean_sig_p05_structures=(
                        f"{np.mean([c['structures_calibrated_sig'] for c in ctrls]):.3f}"
                        if ctrls
                        else "ND"
                    ),
                    ctrl_any_mapped_reps=(
                        sum(1 for c in ctrls if c.get("structures_mapped", 0) > 0)
                        if ctrls
                        else "ND"
                    ),
                    ctrl_any_sig_p05_reps=(
                        sum(1 for c in ctrls if c.get("structures_calibrated_sig", 0) > 0)
                        if ctrls
                        else "ND"
                    ),
                    ctrl_max_score_bits=(
                        f"{max(ctrl_scores):.4f}" if ctrl_scores else "ND"
                    ),
                )
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--cache", type=Path, default=Path(".batch_cache"))
    p.add_argument("--out", type=Path, default=Path("batch_results"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-candidates", type=int, default=3)
    p.add_argument("--timeout", type=int, default=240)
    p.add_argument("--min-score", type=float, default=0.0)
    p.add_argument("--min-overlap", type=int, default=6)
    p.add_argument("--min-info-fraction", type=float, default=0.7)
    p.add_argument("--orientation-gap-bits", type=float, default=0.5)
    p.add_argument("--shuffles", type=int, default=200)
    p.add_argument("--shuffle-seed", type=int, default=42)
    p.add_argument("--shuffled-controls", type=int, default=0)
    p.add_argument("--control-seed-base", type=int, default=1000)
    p.add_argument("--dnaprodb-json")
    p.add_argument(
        "--retry-success",
        action="store_true",
        help="Re-run even if a matching validated status.json exists",
    )
    a = p.parse_args()
    if a.workers < 1 or a.max_candidates < 1 or a.timeout < 1 or not np.isfinite(a.min_score):
        p.error("Invalid limits")
    rows = manifest(a.manifest)
    a.cache.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    metadata = fetch(ROOT + "Data/SELEX-motif-collection/metadata_final.tsv", a.cache / "metadata.tsv")
    records = []
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = {pool.submit(job, r, a, metadata): r for r in rows}
        for future in as_completed(futures):
            r = futures[future]
            try:
                record = future.result()
            except Exception as ex:
                record = dict(
                    tf=r["tf"],
                    motif_id=r["motif_id"],
                    status="job_failed",
                    error=f"{type(ex).__name__}: {ex}",
                )
            records.append(record)
            s = record.get("summary") or {}
            n_st = len(s.get("structures") or [])
            n_mp = sum(1 for x in (s.get("structures") or []) if x.get("mapped"))
            print(
                f"{len(records)}/{len(rows)} {record['tf']}: {record['status']} "
                f"(retrieved={n_st}, mapped={n_mp})",
                flush=True,
            )
            tmp = a.out / "summary.tmp"
            tmp.write_text(
                json.dumps(
                    sorted(records, key=lambda x: (x["tf"], x["motif_id"])),
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
            tmp.replace(a.out / "summary.json")
    write_coverage_tables(records, a.out)
    return int(any(r["status"] != "validated" for r in records))


if __name__ == "__main__":
    raise SystemExit(main())
