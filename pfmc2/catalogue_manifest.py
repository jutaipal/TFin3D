#!/usr/bin/env python3
"""List every representative human HT-SELEX motif; no structure searches."""
import argparse
import csv
from pathlib import Path

def catalogue(metadata):
    with open(metadata) as f:
        rows = [r for r in csv.DictReader(f,delimiter="\t")
                if r["organism"]=="Homo_sapiens" and r["experiment"]=="HT-SELEX"
                and r["representative"]=="YES"]
    result = {}
    for r in rows:
        k=(r["symbol"].upper(),r["motif_ID"])
        if k in result:
            raise ValueError(f"Duplicate representative entry: {k}")
        result[k]=dict(tf=k[0],motif_id=k[1],family=r["family"],pdb="")
    return [result[k] for k in sorted(result)]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("metadata",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    rows=catalogue(a.metadata)
    with a.output.open("x") as f:
        w=csv.DictWriter(f,fieldnames=["tf","motif_id","family","pdb"],delimiter="\t",lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} representative motifs; {len({r['tf'] for r in rows})} human TF symbols")

if __name__=="__main__": main()
