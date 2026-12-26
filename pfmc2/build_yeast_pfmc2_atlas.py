#!/usr/bin/env python3
"""
Build the *Saccharomyces cerevisiae* 3D PFMC2 (v0.3) Atlas from JASPAR CORE Fungi PFMs
+ RCSB PDB experimental TF-DNA structures via `generate_pfmc2.py`.

Keeps all large mmCIF/JSON caches in `/tmp/yeast_pfmc2_cache/` (outside git) and writes
compact verified `.pfmc2` files + `yeast_atlas_manifest.tsv` to `pfmc2/yeast_atlas/`.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import generate_pfmc2 as gen  # noqa: E402

JASPAR_LIST_URL = "https://jaspar.elixir.no/api/v1/matrix/?collection=CORE&tax_id=4932&page_size=500"
RCSB_YEAST_DNA_QUERY = {
    "query": {
        "type": "group",
        "logical_operator": "and",
        "nodes": [
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_entity_source_organism.ncbi_taxonomy_id",
                    "operator": "in",
                    "value": [559292, 4932],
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
    "request_options": {"paginate": {"start": 0, "rows": 2000}},
}


def fetch_json(url: str, cache_path: Path) -> dict:
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "TFin3D-yeast-atlas/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    cache_path.write_bytes(data)
    return json.loads(data.decode("utf-8"))


def write_jaspar_pfm_tab(pfm_dict: Dict[str, List[float]], out_path: Path) -> None:
    """Write 4xW tab-separated A/C/G/T count matrix compatible with `read_pfm`."""
    lines = []
    for base in ("A", "C", "G", "T"):
        vals = [f"{float(v):.6g}" for v in pfm_dict[base]]
        lines.append("\t".join(vals))
    out_path.write_text("\n".join(lines) + "\n")


def parse_pfmc2_footprint(path: Path) -> Dict[str, str]:
    """Read key v0.3 metadata & Row 24 dual-shell 3D cylindrical footprint from a .pfmc2 file."""
    rows = [line.rstrip("\n").split("\t") for line in path.read_text().splitlines() if line.strip()]
    if len(rows) < 25:
        return {}
    r21 = rows[20]
    r24 = rows[23]
    if len(r24) < 8 or r24[0] == "ND":
        return {}
    return {
        "format_version": r21[0],
        "dna_pos_min": r24[0],
        "dna_pos_max": r24[1],
        "body_pos_min": r24[2],
        "body_pos_max": r24[3],
        "phi_start": r24[4],
        "phi_span": r24[5],
        "r_min_A": r24[6],
        "r_max_A": r24[7],
        "motif_width": str(len(rows[0])),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("/tmp/yeast_pfmc2_cache"))
    ap.add_argument("--out", type=Path, default=THIS_DIR / "yeast_atlas")
    ap.add_argument("--max-tfs", type=int, default=40)
    ap.add_argument("--max-candidates", type=int, default=2)
    args = ap.parse_args()

    args.cache.mkdir(parents=True, exist_ok=True)
    pfm_dir = args.cache / "pfms"
    pfm_dir.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. Fetch all JASPAR CORE S. cerevisiae motifs
    jaspar_list = fetch_json(JASPAR_LIST_URL, args.cache / "jaspar_yeast_list.json")
    motifs_by_tf: Dict[str, dict] = {}
    for item in jaspar_list.get("results", []):
        name = item["name"].upper().strip()
        # Keep clean single-gene symbols (skip complexes like 'AFT1::AFT2' for now)
        if not name.replace("-", "").isalnum():
            continue
        if name not in motifs_by_tf:
            motifs_by_tf[name] = item
    print(f"[JASPAR] Loaded {len(motifs_by_tf)} unique S. cerevisiae CORE TFs", flush=True)

    # 2. Check which yeast TFs have experimental RCSB TF-DNA structures via UniProt + RCSB search
    # Prioritize key well-known yeast promoter TFs first, then scan the rest
    priority_tfs = [
        "REB1", "RAP1", "ABF1", "GAL4", "GCN4", "MCM1", "PHO4", "SPT15", "TBP",
        "NDT80", "HAP1", "PUT3", "LEU3", "PPR1", "MATALPHA2", "CBF1", "RSC3",
        "RSC30", "TBF1", "SWI4", "MBP1", "SUM1", "STE12", "ROX1", "MIG1", "HSF1",
        "YAP1", "ADR1", "ACE2", "SWI5", "BAS1", "MET31", "MET32", "RPN4", "MSN2",
        "MSN4", "FHL1", "HMO1", "DOT6", "TOD6", "STB3", "INO2", "INO4", "GLN3",
        "GAT1", "DAL80", "AFT1", "AFT2", "CUP2", "ZAP1", "CRZ1", "SKO1", "PHD1",
        "SOK2", "ASH1", "ARG80", "PDR3", "UPC2", "HAC1", "RTG3", "TYE7", "NRG1",
        "MOT3", "RIM101", "GIS1", "RPH1", "OAF1", "PIP2", "CAT8", "STB5", "YRR1",
    ]
    ordered_tfs = [t for t in priority_tfs if t in motifs_by_tf] + [
        t for t in sorted(motifs_by_tf) if t not in priority_tfs
    ]

    manifest_rows = []
    n_success = 0
    for tf in ordered_tfs:
        if n_success >= args.max_tfs:
            break
        # Quick pre-check: does RCSB have any S. cerevisiae TF-DNA entity for this TF?
        uniprot_accs = gen.resolve_human_uniprot(tf, args.cache, taxon_ids=(559292, 4932))
        cands = gen.search_human_entities(tf, uniprot_accs, args.cache, organism_name="Saccharomyces cerevisiae")
        if not cands:
            continue

        # Fetch full JASPAR PFM JSON and save tab-separated .pfm
        mid = motifs_by_tf[tf]["matrix_id"]
        detail = fetch_json(
            f"https://jaspar.elixir.no/api/v1/matrix/{mid}/?format=json",
            args.cache / f"jaspar_{mid}.json",
        )
        pfm_path = pfm_dir / f"{tf}_{mid}.pfm"
        write_jaspar_pfm_tab(detail["pfm"], pfm_path)

        print(f"  [EXTRACT] {tf} ({mid}) | UniProt={uniprot_accs} | {len(cands)} RCSB entities", flush=True)
        ns = SimpleNamespace(
            tf=tf,
            motif_id=mid,
            pfm_file=str(pfm_path),
            taxon_id="559292,4932",
            organism_name="Saccharomyces cerevisiae",
            pdb=None,
            cache=str(args.cache),
            out=str(args.out),
            max_candidates=args.max_candidates,
            min_score=0.0,
            min_overlap=6,
            min_info_fraction=0.7,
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
            print(f"    [WARN] {tf} failed: {ex}", file=sys.stderr, flush=True)
            continue

        # Find best written .pfmc2 file with valid 3D footprint
        written_pfmc2 = []
        for st in summary.get("structures", []):
            for wf in st.get("written_files", []):
                if wf.endswith(".pfmc2"):
                    written_pfmc2.append((st["pdb"], st.get("best_score_bits", 0.0), Path(wf)))
        if written_pfmc2:
            written_pfmc2.sort(key=lambda x: -(x[1] or 0.0))
            best_pdb, best_bits, best_path = written_pfmc2[0]
            fp = parse_pfmc2_footprint(best_path)
            if fp:
                n_success += 1
                manifest_rows.append(
                    {
                        "tf": tf,
                        "motif_id": mid,
                        "pdb": best_pdb,
                        "score_bits": f"{best_bits:.3f}" if best_bits is not None else "ND",
                        "pfmc2_file": best_path.name,
                        **fp,
                    }
                )
                print(
                    f"    [OK #{n_success}] {tf} ({best_pdb}) -> {best_path.name} "
                    f"(body=[{fp['body_pos_min']},{fp['body_pos_max']}], phi={fp['phi_start']}+{fp['phi_span']}deg, r=[{fp['r_min_A']},{fp['r_max_A']}]A)",
                    flush=True,
                )

    manifest_path = args.out / "yeast_atlas_manifest.tsv"
    cols = [
        "tf", "motif_id", "pdb", "score_bits", "pfmc2_file", "format_version",
        "motif_width", "dna_pos_min", "dna_pos_max", "body_pos_min", "body_pos_max",
        "phi_start", "phi_span", "r_min_A", "r_max_A",
    ]
    with manifest_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
        w.writeheader()
        w.writerows(manifest_rows)
    print("=" * 88, flush=True)
    print(f"Yeast 3D PFMC2 Atlas complete: {len(manifest_rows)} TFs with 3D footprints -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
