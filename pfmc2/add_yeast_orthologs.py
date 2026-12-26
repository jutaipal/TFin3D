#!/usr/bin/env python3
"""
Add fungal-ortholog & explicit-PDB S. cerevisiae GRF 3D `.pfmc2` (v0.3) entries
(REB1/5EYB, GCN4/1DGC+1YSA, CBF1/8OVW, SPT15/1RM1, SWI4/4UX5, HSF1/3HTS)
into `pfmc2/yeast_atlas/` and rebuild `yeast_atlas_manifest.tsv`.
"""

from __future__ import annotations

import csv
import json
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import generate_pfmc2 as gen  # noqa: E402
from build_yeast_pfmc2_atlas import (  # noqa: E402
    JASPAR_LIST_URL,
    fetch_json,
    parse_pfmc2_footprint,
    write_jaspar_pfm_tab,
)

# (yeast_tf, pdb_id, taxon_id, organism_name, evidence_tier, target_gene_symbol_for_rcsb)
ORTHOLOG_TARGETS = [
    ("REB1",  "5EYB", "284812", "Schizosaccharomyces pombe", "tier2_fungal_ortholog", "REB1"),
    ("GCN4",  "1DGC", "4932,559292", "Saccharomyces cerevisiae", "tier1_scer", "GCN4"),
    ("GCN4",  "1YSA", "4932,559292", "Saccharomyces cerevisiae", "tier1_scer", "GCN4"),
    ("CBF1",  "8OVW", "4932,559292", "Saccharomyces cerevisiae", "tier1_scer", "CBF1"),
    ("SPT15", "1RM1", "4932,559292", "Saccharomyces cerevisiae", "tier1_scer", "SPT15"),
    ("SWI4",  "4UX5", "318829", "Pyricularia oryzae", "tier2_fungal_ortholog", "MBP1"),
    ("HSF1",  "3HTS", "28985",  "Kluyveromyces lactis", "tier2_fungal_ortholog", "HSF1"),
]


def main() -> None:
    cache = Path("/tmp/yeast_pfmc2_cache")
    pfm_dir = cache / "pfms"
    out_dir = THIS_DIR / "yeast_atlas"
    pfm_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    jaspar_list = fetch_json(JASPAR_LIST_URL, cache / "jaspar_yeast_list.json")
    motifs_by_tf = {}
    for item in jaspar_list.get("results", []):
        name = item["name"].upper().strip()
        if name not in motifs_by_tf:
            motifs_by_tf[name] = item

    # Load existing manifest rows
    manifest_path = out_dir / "yeast_atlas_manifest.tsv"
    existing = {}
    if manifest_path.exists():
        with manifest_path.open() as f:
            for row in csv.DictReader(f, delimiter="\t"):
                row.setdefault("evidence_tier", "tier1_scer")
                existing[row["tf"]] = row

    # Temporarily relax verify_human_entity when --pdb is explicitly verified as fungal ortholog
    orig_verify = gen.verify_human_entity

    def _verify_with_ortholog(entity_json, tf, uniprot_accs, taxon_ids=(9606,)):
        ok, reason = orig_verify(entity_json, tf, uniprot_accs, taxon_ids=taxon_ids)
        if ok:
            return ok, reason
        # Accept polymer protein entity matching requested fungal taxon_id (e.g. 4UX5/3HTS where rcsb_gene_name is empty)
        tax_set = set(taxon_ids)
        orgs = entity_json.get("rcsb_entity_source_organism") or []
        poly_type = entity_json.get("entity_poly", {}).get("type", "")
        if "polypeptide" in poly_type and any(o.get("ncbi_taxonomy_id") in tax_set for o in orgs):
            return True, "fungal_ortholog_explicit_pdb"
        return False, reason

    gen.verify_human_entity = _verify_with_ortholog

    for tf, pdb_id, tax_str, org_name, tier, _ in ORTHOLOG_TARGETS:
        if tf in existing and existing[tf]["pdb"] == pdb_id:
            continue
        if tf not in motifs_by_tf:
            print(f"  [SKIP] {tf} not in JASPAR tax_id=4932", flush=True)
            continue
        mid = motifs_by_tf[tf]["matrix_id"]
        detail = fetch_json(
            f"https://jaspar.elixir.no/api/v1/matrix/{mid}/?format=json",
            cache / f"jaspar_{mid}.json",
        )
        pfm_path = pfm_dir / f"{tf}_{mid}.pfm"
        write_jaspar_pfm_tab(detail["pfm"], pfm_path)

        print(f"  [ORTHOLOG EXTRACT] {tf} ({mid}) via PDB {pdb_id} ({org_name}, tax={tax_str})", flush=True)
        ns = SimpleNamespace(
            tf=tf,
            motif_id=mid,
            pfm_file=str(pfm_path),
            taxon_id=tax_str,
            organism_name=org_name,
            pdb=pdb_id,
            cache=str(cache),
            out=str(out_dir),
            max_candidates=4,
            min_score=0.0,
            min_overlap=5,
            min_info_fraction=0.6,
            orientation_gap_bits=0.5,
            shuffles=100,
            shuffle_seed=42,
            shuffle_pfm_seed=None,
            dnaprodb_json=None,
            dnaprodb_release="ND",
            plot=False,
        )
        try:
            summary = gen.run(ns)
        except Exception as ex:
            print(f"    [WARN] {tf}/{pdb_id} failed: {ex}", flush=True)
            continue

        written = []
        for st in summary.get("structures", []):
            for wf in st.get("written_files", []):
                if wf.endswith(".pfmc2"):
                    written.append((st["pdb"], st.get("best_score_bits", 0.0), Path(wf)))
        if written:
            written.sort(key=lambda x: -(x[1] or 0.0))
            best_pdb, best_bits, best_path = written[0]
            fp = parse_pfmc2_footprint(best_path)
            if fp and (tf not in existing or float(best_bits or 0) > float(existing[tf].get("score_bits") or 0)):
                existing[tf] = {
                    "tf": tf,
                    "motif_id": mid,
                    "pdb": best_pdb,
                    "score_bits": f"{best_bits:.3f}" if best_bits is not None else "ND",
                    "pfmc2_file": best_path.name,
                    "evidence_tier": tier,
                    **fp,
                }
                print(
                    f"    [OK] {tf} ({best_pdb}, {tier}) -> {best_path.name} "
                    f"(body=[{fp['body_pos_min']},{fp['body_pos_max']}], phi={fp['phi_start']}+{fp['phi_span']}deg)",
                    flush=True,
                )

    cols = [
        "tf", "motif_id", "pdb", "score_bits", "pfmc2_file", "evidence_tier", "format_version",
        "motif_width", "dna_pos_min", "dna_pos_max", "body_pos_min", "body_pos_max",
        "phi_start", "phi_span", "r_min_A", "r_max_A",
    ]
    with manifest_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for row in existing.values():
            row.setdefault("evidence_tier", "tier1_scer")
            w.writerow(row)
    print("=" * 88, flush=True)
    print(f"Updated Yeast 3D PFMC2 Atlas: {len(existing)} TFs -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
