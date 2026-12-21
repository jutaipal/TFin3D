#!/usr/bin/env python3
"""Bounded, resumable PFMC2 pilot; one independent job per manifest row."""
import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from dna_motif_vector import read_pfm, pwm_from_pfm, strand, sequence, MASS, AA
from dnaprodb_io import select_record, load_local
from generate_pfmc2 import ROOT, fetch, read_cif, VERSION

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

def validate(pf, cache):
    """Check consistency with source PFM, structure and exported mapping/bonds."""
    def require(ok, message):
        if not ok:
            raise ValueError(message)
    rows = [x.split("\t") for x in pf.read_text().splitlines()]
    require(len(rows) == 21 and len(rows[0]) > 0, "Wrong PFMC2 dimensions")
    m = len(rows[0])
    require(all(len(x) == m for x in rows[:16]), "Unequal matrix widths")
    prefix = pf.with_suffix("")
    prov = json.loads(Path(str(prefix)+"_provenance.json").read_text())
    mapping = json.loads(Path(str(prefix)+"_motif_mapping.json").read_text())
    motif = prov["motif"]
    require(motif["organism"]=="Homo_sapiens" and motif["experiment"]=="HT-SELEX", "Wrong motif source")
    matrix = read_pfm(cache / Path(motif["filename"]).name)
    require(np.allclose(np.array(rows[:4],float),matrix,rtol=5e-6,atol=1e-8), "PFM mismatch")
    pdb = rows[17][2]
    require(rows[17][3]==motif["motif_ID"]==mapping["motif_id"], "Motif ID mismatch")
    require(mapping["structure_id"].upper()==pdb, "PDB ID mismatch")
    require(mapping["protein_chain"]==rows[20][4], "Protein chain mismatch")
    chains = read_cif(cache/f"{pdb}.cif")
    entity = json.loads((cache/f"{prov['PDB_entity']}.json").read_text())
    require(rows[20][4] in entity["rcsb_polymer_entity_container_identifiers"]["auth_asym_ids"], "Protein entity chain mismatch")
    require(any(o.get("ncbi_taxonomy_id")==9606 and any(g["value"].upper()==motif["symbol"].upper() for g in o.get("rcsb_gene_name",[])) for o in entity["rcsb_entity_source_organism"]), "Protein identity mismatch")
    nuc = mapping["nucleotide_mapping"]
    require([n["column"] for n in nuc]==list(range(1,m+1)), "Mapping column mismatch")
    def ids(cid):
        return {f"{cid}.{k[0]}.{k[1]}":b for k,b,_ in strand(chains,cid)}
    forward = ids(rows[20][2]); reverse = ids(rows[20][3])
    require(all(n["forward"] in forward and (n["reverse"] is None or n["reverse"] in reverse) for n in nuc), "Unmapped nucleotide")
    # Reconstruct contiguous structural window directly from the chain.
    from dna_motif_vector import BASES
    word = "".join(BASES[forward[n["forward"]]] for n in nuc)
    word_ids = [n["forward"] for n in nuc]
    start = list(forward).index(word_ids[0])
    require(list(forward)[start:start+m]==word_ids, "Noncontiguous motif mapping")
    require(word==prov["match"]==mapping["motif_match"], "Motif sequence mismatch")
    pwm = pwm_from_pfm(matrix)
    score = float(pwm[["ACGT".index(b) for b in word],np.arange(m)].sum())
    require(abs(score-prov["score_bits"])<1e-7, "PWM score mismatch")
    scores = []
    for cid in rows[20][2:4]:
        seq = sequence(strand(chains,cid))
        scores.extend(float(pwm[["ACGT".index(b) for b in seq[j:j+m]],np.arange(m)].sum()) for j in range(len(seq)-m+1))
    require(abs(max(scores)-score)<1e-7, "Not best duplex PWM window")
    atoms = [a for res, ats in chains[rows[20][4]].values() if res in AA for a in ats.values()]
    com = np.average([a[0] for a in atoms], axis=0, weights=[MASS[a[1]] for a in atoms])
    require(np.allclose(com,mapping["com_A"],atol=1e-7,rtol=0), "COM differs from observed atoms")
    basis = np.asarray(mapping["basis"]); v = basis @ (np.asarray(mapping["com_A"])-np.asarray(mapping["origin_A"]))
    require(np.allclose(basis@basis.T,np.eye(3),atol=1e-7) and np.linalg.det(basis)>0, "Invalid frame")
    g = mapping["geometry"]
    require(abs(np.hypot(*v[:2])-g["r"])<1e-7 and abs(v[2]-g["z"])<1e-7, "Incorrect cylindrical projection")
    if g["phi"] is not None:
        require(abs((np.degrees(np.arctan2(v[1],v[0]))-g["phi"]+180)%360-180)<1e-7, "Incorrect azimuth")
    require(all((x=="ND" and g[k] is None) or abs(float(x)-g[k])<1e-5 for x,k in zip(rows[16],("pfm_position","phi","r","z"))), "Geometry export mismatch")
    # Counts are checked independently against exported distinct direct atom pairs.
    bonds = mapping["direct_hbonds"]
    require(len({(b["nucleotide"],b["residue"],b["nucleotide_atom"],b["protein_atom"]) for b in bonds})==len(bonds), "Duplicate bonds")
    source = mapping["dnaprodb_source"]
    db = (select_record(json.loads((cache/f"{pdb}_dnaprodb.json").read_text()),pdb)
          if source=="API/cache" else load_local(source,pdb))
    interfaces = [v for v in db["interfaces"]["models"][0] if rows[20][4] in v["protein_chains"]]
    source_bonds = {(v["nuc_id"],v["res_id"],b["nuc_atom"],b["res_atom"],b["nuc_moiety"])
                    for interface in interfaces for v in interface["nucleotide-residue_interactions"]
                    if v["res_chain"]==rows[20][4] for b in v["hbonds"] if b["water_id"]=="NA"}
    require(source_bonds=={(b["nucleotide"],b["residue"],b["nucleotide_atom"],b["protein_atom"],b["moiety"]) for b in bonds},
            "Direct H bonds differ from DNAproDB source")
    pairs = {frozenset((p["id1"],p["id2"])) for p in db["dna"]["models"][0]["pairs"] if not p["mismatched"]}
    known = positives = 0
    for i,n in enumerate(nuc):
        for r,key,groove in ((8,"forward","wg"),(9,"forward","sg"),(10,"reverse","sg"),(11,"reverse","wg")):
            x = rows[r][i]
            if x=="ND": continue
            require(frozenset((n["forward"],n["reverse"])) in pairs, "Evaluated cell lacks DNAproDB pair")
            expected=sum(b["nucleotide"]==n[key] and b["moiety"]==groove for b in bonds)
            require(int(x)==expected, "Contact count mismatch")
            known+=1; positives+=expected
    require(known>0, "No evaluated groove cells")
    return dict(pdb=pdb, width=m, score_bits=score, score_max_bits=float(pwm.max(axis=0).sum()),
                score_gap_bits=score-sorted(scores,reverse=True)[1] if len(scores)>1 else None,
                known_base_cells=known, possible_base_cells=4*m, direct_base_hbonds=positives,
                position=g["pfm_position"], azimuth=g["phi"], radial_A=g["r"],
                axial_A=g["z"], anchor_offset_bp=mapping["anchor_offset_bp"])

def job(row, args, metadata):
    name = row["tf"]+"_"+row["motif_id"]
    out = args.out/name
    cache = args.cache/name
    out.mkdir(parents=True,exist_ok=True); cache.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(metadata,cache/"metadata.tsv")
    status = out/"status.json"
    config = dict(row=row, max_candidates=args.max_candidates, min_score=args.min_score,
                  dnaprodb_json=args.dnaprodb_json, generator_version=VERSION)
    if status.exists() and not args.retry_success:
        previous = json.loads(status.read_text())
        if previous["status"]=="validated" and previous["config"]==config:
            files = list(out.glob("*.pfmc2"))
            if len(files)==1:
                try:
                    validate(files[0],cache)
                    return previous
                except (ValueError, KeyError, OSError, TypeError) as ex:
                    print(f"Revalidating {name} failed: {ex}",file=sys.stderr)
    cmd = [sys.executable,"-u",str(HERE/"generate_pfmc2.py"),row["tf"],"--motif-id",row["motif_id"],
           "--cache",str(cache),"--out",str(out),"--max-candidates",str(args.max_candidates),
           "--min-score",str(args.min_score)]
    if row.get("pdb"): cmd+=["--pdb",row["pdb"]]
    if args.dnaprodb_json: cmd+=["--dnaprodb-json",args.dnaprodb_json]
    # Do not overwrite old scientific outputs under a different configuration.
    if any(out.glob("*.pfmc2")):
        raise ValueError(f"Existing output in {out}; use a new --out directory for reruns")
    start = time.monotonic()
    record = dict(tf=row["tf"],motif_id=row["motif_id"],family=row.get("family",""),config=config)
    with (out/"run.log").open("w") as log:
        try:
            result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=args.timeout)
            record["returncode"]=result.returncode
            if result.returncode:
                record.update(status="generation_failed",error="See run.log")
            else:
                files=list(out.glob("*.pfmc2"))
                if len(files)!=1: raise ValueError("Expected exactly one PFMC2")
                record.update(validate(files[0],cache))
                record["status"]="validated"
        except subprocess.TimeoutExpired:
            record.update(status="timeout",error=f"Exceeded {args.timeout}s")
        except Exception as ex:
            record.update(status="validation_failed",error=f"{type(ex).__name__}: {ex}")
    record["elapsed_s"]=round(time.monotonic()-start,2)
    tmp=status.with_suffix(".tmp")
    tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n"); tmp.replace(status)
    return record

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("--cache",type=Path,default=Path(".batch_cache"))
    p.add_argument("--out",type=Path,default=Path("batch_results"))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--max-candidates",type=int,default=3)
    p.add_argument("--timeout",type=int,default=240)
    p.add_argument("--min-score",type=float,default=0.)
    p.add_argument("--dnaprodb-json")
    p.add_argument("--retry-success",action="store_true",help="Refuse to reuse existing successful outputs; use new --out")
    a=p.parse_args()
    if a.workers<1 or a.max_candidates<1 or a.timeout<1 or not np.isfinite(a.min_score): p.error("Invalid limits")
    rows=manifest(a.manifest)
    a.cache.mkdir(parents=True,exist_ok=True); a.out.mkdir(parents=True,exist_ok=True)
    metadata=fetch(ROOT+"Data/SELEX-motif-collection/metadata_final.tsv",a.cache/"metadata.tsv")
    records=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures={pool.submit(job,r,a,metadata):r for r in rows}
        for future in as_completed(futures):
            r=futures[future]
            try: record=future.result()
            except Exception as ex:
                record=dict(tf=r["tf"],motif_id=r["motif_id"],status="job_failed",error=f"{type(ex).__name__}: {ex}")
            records.append(record)
            print(f'{len(records)}/{len(rows)} {record["tf"]}: {record["status"]}',flush=True)
            tmp=a.out/"summary.tmp"
            tmp.write_text(json.dumps(sorted(records,key=lambda x:(x["tf"],x["motif_id"])),indent=2,allow_nan=False)+"\n")
            tmp.replace(a.out/"summary.json")
    return int(any(r["status"]!="validated" for r in records))

if __name__=="__main__":
    raise SystemExit(main())
