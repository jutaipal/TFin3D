#!/usr/bin/env python3
"""Reproducible Step-0 dataset audit for TFin3D sequence-to-affinity & weak-PPI modelling.

Parses Osmala Zenodo Supplementary_Tables_S1-S6.xlsx (stdlib XML/zipfile; no openpyxl required),
cross-references against TFin3D's Tier 1-3 PFMC2 v0.3 atlas, and audits SKEMPI 2.0 and SAbDab
metadata tables. Emits a compact JSON summary for provenance.
"""
from __future__ import annotations

import argparse
import csv
import json
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


def read_xlsx_sheet(xlsx_path: Path, sheet_num: int) -> list[list[str]]:
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path) as z:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", ns):
                shared_strings.append("".join(t.text or "" for t in si.findall(".//m:t", ns)))
        rows: list[list[str]] = []
        root = ET.fromstring(z.read(f"xl/worksheets/sheet{sheet_num}.xml"))
        for row_el in root.findall(".//m:sheetData/m:row", ns):
            row: dict[int, str] = {}
            max_c = -1
            for c in row_el.findall("m:c", ns):
                ref = c.attrib.get("r", "")
                col_idx = 0
                for ch in ref:
                    if ch.isalpha():
                        col_idx = col_idx * 26 + (ord(ch.upper()) - ord("A") + 1)
                    else:
                        break
                col_idx -= 1
                t = c.attrib.get("t", "")
                v_el = c.find("m:v", ns)
                if t == "s" and v_el is not None and v_el.text is not None:
                    val = shared_strings[int(v_el.text)]
                elif t == "inlineStr":
                    val = "".join(x.text or "" for x in c.findall(".//m:t", ns))
                elif v_el is not None:
                    val = v_el.text or ""
                else:
                    val = ""
                row[col_idx] = val
                if col_idx > max_c:
                    max_c = col_idx
            rows.append([row.get(i, "") for i in range(max_c + 1)])
    return rows


def audit_osmala(xlsx_path: Path, atlas_index_path: Path) -> dict:
    s4_rows = read_xlsx_sheet(xlsx_path, 4)
    hdr = s4_rows[0]
    records = [dict(zip(hdr, r + [""] * (len(hdr) - len(r)))) for r in s4_rows[1:] if any(r)]

    with open(atlas_index_path, encoding="utf-8") as f:
        atlas = list(csv.DictReader(f, delimiter="\t"))
    atlas_mids = {r["motif_id"] for r in atlas}
    atlas_tfs = {r["tf"].upper() for r in atlas}
    atlas_t1 = {r["tf"].upper() for r in atlas if r["tier"] == "1"}

    s2a = [d for d in records if d.get("included_in_S2A") == "yes"]
    s2a_ds = [d for d in s2a if d.get("type") != "ssDNA binding"]
    s2a_single = [d for d in s2a_ds if d.get("TF2", "NA") in ("", "NA", "None")]
    s2a_pairs = [d for d in s2a_ds if d.get("TF2", "NA") not in ("", "NA", "None")]

    single_tf_syms = {d["TF1"].upper() for d in s2a_single}
    hs_syms = {d["TF1"].upper() for d in s2a_single if d["organism"] == "Homo_sapiens"}
    mm_syms = {d["TF1"].upper() for d in s2a_single if d["organism"] == "Mus_musculus"}

    fam_single: dict[str, dict] = {}
    fam_tmp = defaultdict(lambda: [0, 0, set()])
    for d in s2a_single:
        fam = d["TF1_family"]
        fam_tmp[fam][0] += 1
        if d["type"] == "monomeric":
            fam_tmp[fam][1] += 1
        fam_tmp[fam][2].add(d["TF1"].upper())
    for fam, (tot, mono, syms) in sorted(fam_tmp.items(), key=lambda x: -x[1][0])[:20]:
        fam_single[fam] = {"motifs": tot, "monomeric": mono, "gene_groups": len(syms)}

    pair_fams = Counter(
        tuple(sorted([d["TF1_family"], d["TF2_family"]])) for d in s2a_pairs
    )

    return {
        "total_motifs_S4": len(records),
        "studies_S4": dict(Counter(d["study"] for d in records)),
        "experiments_S4": dict(Counter(d["experiment"] for d in records)),
        "methyl_selex_S4": dict(Counter(d["Methyl.SELEX.Motif.Category"] for d in records)),
        "s2a_total": len(s2a),
        "s2a_ssdna_excluded": len(s2a) - len(s2a_ds),
        "s2a_experiments": dict(Counter(d["experiment"] for d in s2a)),
        "s2a_types": dict(Counter(d["type"] for d in s2a)),
        "s2a_organisms": dict(Counter(d["organism"] for d in s2a)),
        "s2a_ds_single": {
            "motifs": len(s2a_single),
            "unique_tf1_symbols": len({d["TF1"] for d in s2a_single}),
            "unique_ortholog_groups": len(single_tf_syms),
            "human_gene_groups": len(hs_syms),
            "mouse_gene_groups": len(mm_syms),
            "human_mouse_overlap": len(hs_syms & mm_syms),
            "unique_dbd_clean": len({d["TF1_dbd_clean"] for d in s2a_single}),
            "with_dbd_clean": sum(1 for d in s2a_single if d["TF1_dbd_clean"] not in ("", "NA")),
            "gene_groups_in_tfin3d_t1_3": len(single_tf_syms & atlas_tfs),
            "gene_groups_in_tfin3d_t1": len(single_tf_syms & atlas_t1),
            "top_families": fam_single,
        },
        "s2a_ds_pairs": {
            "motifs": len(s2a_pairs),
            "unique_tf_pairs": len({(d["TF1"], d["TF2"]) for d in s2a_pairs}),
            "composite": sum(1 for d in s2a_pairs if d["type"] == "composite"),
            "spacing": sum(1 for d in s2a_pairs if d["type"] == "spacing"),
            "both_have_dbd_clean": sum(
                1 for d in s2a_pairs
                if d["TF1_dbd_clean"] not in ("", "NA") and d["TF2_dbd_clean"] not in ("", "NA")
            ),
            "both_have_single_s2a_motif": sum(
                1 for d in s2a_pairs
                if d["TF1"].upper() in single_tf_syms and d["TF2"].upper() in single_tf_syms
            ),
            "both_in_tfin3d_t1_3": sum(
                1 for d in s2a_pairs
                if d["TF1"].upper() in atlas_tfs and d["TF2"].upper() in atlas_tfs
            ),
            "both_in_tfin3d_t1": sum(
                1 for d in s2a_pairs
                if d["TF1"].upper() in atlas_t1 and d["TF2"].upper() in atlas_t1
            ),
            "top_family_pairs": {f"{a} + {b}": n for (a, b), n in pair_fams.most_common(15)},
        },
        "tfin3d_motif_ids_in_S4": len(atlas_mids & {d["motif_ID"] for d in records}),
        "tfin3d_total_motif_ids": len(atlas_mids),
    }


def audit_skempi(skempi_path: Path) -> dict:
    with open(skempi_path, encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    has_ddg = [r for r in rows if r.get("Affinity_mut_parsed", "").strip() and r.get("Affinity_wt_parsed", "").strip()]
    has_dh = [r for r in rows if r.get("dH_mut (kcal mol^(-1))", "").strip() and r.get("dH_wt (kcal mol^(-1))", "").strip()]
    has_ds = [r for r in rows if r.get("dS_mut (cal mol^(-1) K^(-1))", "").strip() and r.get("dS_wt (cal mol^(-1) K^(-1))", "").strip()]
    return {
        "total_mutations": len(rows),
        "unique_pdbs": len({r["#Pdb"].split("_")[0] for r in rows}),
        "parsed_ddg_mutations": len(has_ddg),
        "parsed_ddg_pdbs": len({r["#Pdb"].split("_")[0] for r in has_ddg}),
        "explicit_dH_mutations": len(has_dh),
        "explicit_dH_pdbs": len({r["#Pdb"].split("_")[0] for r in has_dh}),
        "explicit_dS_mutations": len(has_ds),
        "explicit_dS_pdbs": len({r["#Pdb"].split("_")[0] for r in has_ds}),
        "hold_out_types": dict(Counter(r.get("Hold_out_type", "").strip() for r in rows).most_common(10)),
    }


def audit_sabdab(sabdab_path: Path) -> dict:
    with open(sabdab_path, encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    x20, x22, aff, dg = [], [], [], []
    for r in rows:
        m = r.get("method", "")
        at = r.get("antigen_type", "")
        try:
            res = float(r.get("resolution", ""))
        except ValueError:
            res = 999.0
        if "X-RAY" in m and ("protein" in at or "peptide" in at):
            if res <= 2.0:
                x20.append(r)
            if res <= 2.2:
                x22.append(r)
        if r.get("affinity", "").strip() not in ("", "None", "NA"):
            aff.append(r)
        if r.get("delta_g", "").strip() not in ("", "None", "NA"):
            dg.append(r)
    return {
        "total_rows": len(rows),
        "unique_pdbs": len({r["pdb"] for r in rows}),
        "xray_le_2p0A_prot_pep_rows": len(x20),
        "xray_le_2p0A_prot_pep_pdbs": len({r["pdb"] for r in x20}),
        "xray_le_2p2A_prot_pep_rows": len(x22),
        "xray_le_2p2A_prot_pep_pdbs": len({r["pdb"] for r in x22}),
        "with_affinity_rows": len(aff),
        "with_affinity_pdbs": len({r["pdb"] for r in aff}),
        "with_delta_g_rows": len(dg),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--osmala-xlsx", type=Path, required=True)
    p.add_argument("--atlas-index", type=Path, required=True)
    p.add_argument("--skempi-csv", type=Path, required=True)
    p.add_argument("--sabdab-tsv", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()

    summary = {
        "osmala": audit_osmala(args.osmala_xlsx, args.atlas_index),
        "skempi2": audit_skempi(args.skempi_csv),
        "sabdab": audit_sabdab(args.sabdab_tsv),
        "rcsb_counts_2026_12_27": {
            "xray_le_2p0A_protein_with_solvent": 104988,
            "xray_le_2p2A_protein_dna_with_solvent": 2721,
            "xray_le_2p5A_protein_dna": 3982,
        },
        "morgunova_2025_ena_PRJEB65950": {
            "doi": "10.1038/s41594-024-01449-6",
            "total_runs": 50,
            "temperature_selex_runs": 10,
            "temperatures_C": [0, 10, 20, 30, 40],
            "cycles": [3, 4],
            "barhl2_paralog_swap_mutant_runs": 30,
            "mutant_targets": [
                "ALX4", "CDX1", "DLX1", "EMX1", "HMX3", "HOXA3", "HOXB13",
                "LBX1", "MEOX2", "NANOG", "NKX1-2", "PBX1", "PKNOX1", "SIX6",
            ],
            "methyl_selex_runs": 4,
            "pdb_ids": [
                "7Z5I", "7Z5K",
                "8PM5", "8PM7", "8PMC", "8PMF", "8PMN", "8PMV", "8PN4", "8PNA", "8PNC",
            ],
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_json}")


if __name__ == "__main__":
    main()
