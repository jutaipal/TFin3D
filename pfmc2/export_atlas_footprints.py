#!/usr/bin/env python3
"""Export one compact single-file PFMC2 v0.3 motif+footprint table from atlas_v03/.

Selects one deterministic representative per unique motif_id (preferring lowest evidence tier
1 < 2 < 3, highest PWM score / lowest resolution tiebreak) and writes a compact JSON containing
PFM counts (4 x W), Row 24 cylindrical envelope, Row 25 groove/backbone masks, and provenance.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from footprint import read_pfmc2_footprint


def parse_pfm_counts(path: Path) -> list[list[float]]:
    lines = path.read_text().splitlines()
    return [[float(x) for x in lines[r].split("\t")] for r in range(4)]


def export_compact_atlas(atlas_dir: Path, out_json: Path) -> dict:
    index_path = atlas_dir / "atlas_v03_index.tsv"
    if not index_path.exists():
        raise FileNotFoundError(f"Missing {index_path}")

    by_motif: dict[str, list[dict]] = {}
    with index_path.open("r", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            mid = row["motif_id"]
            by_motif.setdefault(mid, []).append(row)

    entries = []
    for mid in sorted(by_motif.keys()):
        cands = by_motif[mid]
        # Prefer lowest tier (1 < 2 < 3), then highest score_bits, then deterministic filename.
        def sort_key(r):
            tier = int(r.get("tier", 9))
            sym_rep = 0 if str(r.get("is_sym_rep", "0")) == "1" else 1
            rel = r.get("pfmc2_relpath", "")
            return (tier, sym_rep, rel)

        best = sorted(cands, key=sort_key)[0]
        rel_path = best["pfmc2_relpath"]
        fp_path = atlas_dir / rel_path
        fp = read_pfmc2_footprint(fp_path)
        pfm = parse_pfm_counts(fp_path)
        entries.append(dict(
            motif_id=mid,
            tf=best["tf"],
            family=best.get("family", "unknown"),
            tier=int(best["tier"]),
            pdb_id=best.get("pdb", ""),
            source_file=str(fp_path.relative_to(atlas_dir.parent)),
            width=fp["width"],
            pfm=pfm,
            footprint=fp,
        ))

    payload = dict(
        format="pfmc2_v03_compact_atlas",
        n_motifs=len(entries),
        n_unique_tfs=len({e["tf"] for e in entries}),
        tier_counts={
            str(t): sum(1 for e in entries if e["tier"] == t)
            for t in (1, 2, 3, 4)
        },
        entries=entries,
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--atlas", type=Path, default=Path("atlas_v03"))
    ap.add_argument("--out", type=Path, default=Path("atlas_v03/atlas_v03_compact.json"))
    args = ap.parse_args()
    payload = export_compact_atlas(args.atlas, args.out)
    print(f"Exported {payload['n_motifs']} motifs ({payload['tier_counts']}) -> {args.out}")


if __name__ == "__main__":
    main()
