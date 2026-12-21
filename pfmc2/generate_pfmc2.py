#!/usr/bin/env python3
"""Experimental human TF -> PFMC2, from public SELEX, PDB and DNAproDB."""
import argparse
import csv
import itertools
import re
import json
import sys
from datetime import date
import Bio
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import HTTPError
import numpy as np
from Bio.PDB import MMCIFParser
from dna_motif_vector import BASES, AA, strand, read_pfm, pwm_from_pfm, calculate, plot

from dnaprodb_io import load_local, select_record, motif_mapping

VERSION = "0.2.0"
ROOT = "https://raw.githubusercontent.com/MariaOsmala/TFBS/main/"
RCSB = "https://data.rcsb.org/rest/v1/core/"
PMIDS = {"Jolma2013": "23332764"}

def fetch(url, path):
    if not path.exists():
        print("GET", url, file=sys.stderr)
        with urlopen(url, timeout=45) as response:
            data = response.read()
        if not data:
            raise ValueError(f"Empty response: {url}")
        path.write_bytes(data)
    return path

def get_json(url, path):
    return json.loads(fetch(url, path).read_text())

def choose_motif(tf, cache, motif_id):
    p = fetch(ROOT+"Data/SELEX-motif-collection/metadata_final.tsv", cache/"metadata.tsv")
    with p.open() as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t")
                if r["symbol"].upper()==tf and r["organism"]=="Homo_sapiens"
                and r["experiment"]=="HT-SELEX"]
    if motif_id:
        rows = [r for r in rows if motif_id in (r["ID"],r["motif_ID"])]
    else:
        rows = [r for r in rows if r["representative"]=="YES"]
    if len(rows)!=1:
        raise ValueError(f"Expected one representative human motif; candidates: {[r['motif_ID'] for r in rows]}; use --motif-id")
    r=rows[0]
    name=Path(r["filename"]).name
    p=fetch(ROOT+"Data/PWMs/pfms_tab/"+name,cache/name)
    return r,p

def search(tf, cache):
    nodes=[{"type":"terminal","service":"text","parameters":{
        "attribute":"rcsb_entity_source_organism.rcsb_gene_name.value",
        "operator":"exact_match","value":tf}},
        {"type":"terminal","service":"text","parameters":{
        "attribute":"rcsb_entry_info.polymer_entity_count_DNA","operator":"greater","value":0}}]
    q={"query":{"type":"group","logical_operator":"and","nodes":nodes},
       "return_type":"polymer_entity","request_options":{"paginate":{"start":0,"rows":50}}}
    url="https://search.rcsb.org/rcsbsearch/v2/query?"+urlencode({"json":json.dumps(q)})
    return [r["identifier"] for r in get_json(url,cache/f"search_{tf}.json")["result_set"]]

def read_cif(path):
    model=MMCIFParser(QUIET=True).get_structure("complex",str(path))[0]
    chains={}
    for ch in model:
        residues={}
        for r in ch:
            if r.resname not in BASES and r.resname not in AA: continue
            atoms={}
            for a in r.get_unpacked_list():
                occ=a.occupancy if a.occupancy is not None else 0.
                atom=(a.coord.astype(float),a.element.upper(),occ,a.altloc)
                old=atoms.get(a.name)
                if old is None or (occ,a.altloc in " A")>(old[2],old[3] in " A"):
                    atoms[a.name]=atom
            residues[r.id[1:]]=(r.resname,atoms)
        chains[ch.id]=residues
    return chains

def nuc_id(cid,key):
    return f"{cid}.{key[0]}.{key[1]}"

def contact_rows(db, chains, h, partner, protein):
    """Conservative partial PFMC: paired base H bonds only; backbone split unknown."""
    rows=[["ND"]*h["m"] for _ in range(12)]
    meta=db["meta_data"]
    mapping=meta["assembly_chains"]
    if any(mapping.get(c)!=c for c in (h["chain"],partner,protein)):
        raise ValueError("DNAproDB assembly chains remapped; cannot match safely")
    if db["num_models"]!=1:
        raise ValueError("DNAproDB multi-model structure not supported")
    n={r["id"]:r for r in db["dna"]["nucleotides"]}
    pairset={frozenset((p["id1"],p["id2"])) for p in db["dna"]["models"][0]["pairs"] if not p["mismatched"]}
    interfaces=[v for v in db["interfaces"]["models"][0] if protein in v["protein_chains"]]
    if not interfaces: raise ValueError("No DNAproDB interface for selected chain")
    records={}
    for interface in interfaces:
        for v in interface["nucleotide-residue_interactions"]:
            if v["res_chain"]!=protein: continue
            for b in v["hbonds"]:
                if b["water_id"]!="NA": continue
                key=(v["nuc_id"],v["res_id"],b["nuc_atom"],b["res_atom"])
                if key in records and records[key]!=b["nuc_moiety"]:
                    raise ValueError("Conflicting bond annotation")
                records[key]=b["nuc_moiety"]
    s=strand(chains,h["chain"]); t=strand(chains,partner)
    rev={tuple(a["C1'"][0]):(k,r) for k,r,a in t if "C1'" in a}
    sidecar=[]
    for col in range(h["m"]):
        k,r,_=s[h["start"]-1+col]; f=nuc_id(h["chain"],k)
        j=col+h["i"]
        if not 0<=j<len(h["c2"]): continue
        pk,pr=rev[tuple(h["c2"][j])]; b=nuc_id(partner,pk)
        if frozenset((f,b)) not in pairset: continue
        for nid,res,major,minor in ((f,r,4,5),(b,pr,7,6)):
            if nid not in n or n[nid]["name"]!=res: continue
            if not {"wg","sg"}<=n[nid]["fasa"][0].keys(): continue
            # Require an evaluated DNA entity for this nucleotide, not simply no bonds.
            entities=[e for e in db["dna"]["models"][0]["entities"] if nid in e.get("nucleotides",[])]
            # Some versions do not expose nucleotide membership; pair IDs provide membership.
            if not entities:
                entities=[e for e in db["dna"]["models"][0]["entities"]
                          if any(nid in pid.split("@") for pid in e.get("pairs",[]))]
            if not any(e.get("id")==v["dna_entity_id"] for e in entities for v in interfaces):
                continue
            bonds={key:moiety for key,moiety in records.items() if key[0]==nid}
            if not any(m=="bs" for m in bonds.values()):
                rows[major][col]=str(sum(m=="wg" for m in bonds.values()))
                rows[minor][col]=str(sum(m=="sg" for m in bonds.values()))
            sidecar.append((col+1,nid,sum(m=="pp" for m in bonds.values()),sum(m=="sr" for m in bonds.values())))
    return rows,sidecar,records

def run(a):
    tf=a.tf.upper()
    if not re.fullmatch(r"[A-Z0-9_-]+",tf): raise ValueError("Use a human gene symbol (letters, digits, hyphen, underscore)")
    cache=Path(a.cache);cache.mkdir(parents=True,exist_ok=True)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    motif,pfm=choose_motif(tf,cache,a.motif_id)
    matrix=read_pfm(pfm);pwm=pwm_from_pfm(matrix)
    candidates=search(tf,cache)
    if a.pdb: candidates=[x for x in candidates if x.split("_")[0]==a.pdb.upper()]
    print(f"Motif {motif['motif_ID']}; {len(candidates)} candidate entities",file=sys.stderr)
    for eid in candidates[:a.max_candidates]:
        pdb,entity=eid.split("_")
        try:
            e=get_json(RCSB+f"polymer_entity/{pdb}/{entity}",cache/f"{eid}.json")
            if not any(o.get("ncbi_taxonomy_id")==9606 and
                       any(g["value"].upper()==tf for g in o.get("rcsb_gene_name",[]))
                       for o in e["rcsb_entity_source_organism"]):
                raise ValueError("Not verified human gene")
            entry=get_json(RCSB+f"entry/{pdb}",cache/f"{pdb}_entry.json")
            chains=read_cif(fetch(f"https://files.rcsb.org/download/{pdb}.cif",cache/f"{pdb}.cif"))
            dna=[c for c in chains if len(strand(chains,c))>=2]
            hits=[]
            for protein in e["rcsb_polymer_entity_container_identifiers"]["auth_asym_ids"]:
                if protein not in chains: continue
                for pair in itertools.combinations(dna,2):
                    try:
                        hh=list(calculate(chains,pair,[protein],pwm=pwm,min_score=a.min_score))
                    except (ValueError,KeyError) as ex:
                        print(f"  {pair}/{protein}: {ex}",file=sys.stderr);continue
                    for h in hh:
                        partner=next(c for c in pair if c!=h["chain"])
                        pa=np.array([x[0] for _,_,ats in h["protein_res"] for x in ats.values() if x[1]!="H"])
                        s=strand(chains,h["chain"])[h["start"]-1:h["start"]-1+h["m"]]
                        da=np.array([x[0] for _,_,ats in s for x in ats.values() if x[1]!="H"])
                        d=float(np.sqrt(np.min(np.sum((pa[:,None]-da[None,:])**2,axis=2))))
                        if d<=4.: hits.append((h,partner,protein,d))
            if not hits: raise ValueError("No suitable DNA duplex with a contacting motif hit")
            hits.sort(key=lambda t:t[0]["score"],reverse=True)
            if len(hits)>1 and np.isclose(hits[0][0]["score"],hits[1][0]["score"],atol=1e-9,rtol=0):
                raise ValueError("Tied motif/chain assignments; manual review required")
            h,partner,protein,d=hits[0]
            db = load_local(a.dnaprodb_json, pdb) if a.dnaprodb_json else select_record(get_json(f"https://dnaprodb.usc.edu/cgi-bin/request-data?pdbid={pdb.lower()}",cache/f"{pdb}_dnaprodb.json"), pdb)
            rows,backbone,bonds=contact_rows(db,chains,h,partner,protein)
            if all(x=="ND" for row in rows for x in row):
                raise ValueError("No confidently mapped groove-resolved contacts")
        except (HTTPError,ValueError,KeyError, OSError) as ex:
            print(f"Rejected {eid}: {ex}",file=sys.stderr);continue
        pmid=entry.get("rcsb_primary_citation",{}).get("pdbx_database_id_PubMed") or "ND"
        prefix=out/f"{tf}_{pdb}"
        lines=["\t".join(f"{x:g}" for x in row) for row in matrix]
        lines+=["\t".join(row) for row in rows]
        lines+=["\t".join(f"{h[k]:.6f}" if np.isfinite(h[k]) else "ND" for k in ("pfm_position","phi","r","z")),
                "\t".join(map(str,(PMIDS.get(motif["study"],"ND"),pmid,pdb,motif["motif_ID"]))),
                f"dna_motif_vector\t{VERSION}",
                "DNAproDB/HBPLUS\t"+db["meta_data"]["program_versions"]["hbplus"],
                "\t".join(map(str,("0.1",1,h["chain"],partner,protein,h["extrapolated_bp"],1,
                     int(h["pfm_position_reference"]!="observed_interpolation"),0)))]
        prefix.with_suffix(".pfmc2").write_text("\n".join(lines)+"\n")
        with prefix.with_name(prefix.name+"_backbone.tsv").open("w") as f:
            f.write("column\tnucleotide\tphosphate_hbonds\tsugar_hbonds\n")
            for b in backbone: f.write("\t".join(map(str,b))+"\n")
        with prefix.with_name(prefix.name+"_hbonds.tsv").open("w") as f:
            f.write("nucleotide\tresidue\tnucleotide_atom\tprotein_atom\tmoiety\n")
            for key,v in sorted(bonds.items()):f.write("\t".join((*key,v))+"\n")
        (out/f"{tf}_{pdb}_provenance.json").write_text(json.dumps({
            "motif":motif,"motif_source":ROOT,"run_date":date.today().isoformat(),
            "PDB_revision":entry.get("rcsb_accession_info",{}),"numpy":np.__version__,"biopython":Bio.__version__,"PDB_entity":eid,"resolution":entry.get("rcsb_entry_info",{}).get("resolution_combined"),
            "DNAproDB_processed_date":db["meta_data"]["processed_date"],"program_versions":db["meta_data"]["program_versions"],
            "match":h["matched"],"score_bits":h["score"],"min_score":a.min_score,
            "minimum_heavy_atom_distance_A":d,"structure_Pmid":pmid,"geometry_version":VERSION,
            "candidate_order":candidates[:a.max_candidates]},indent=2)+"\n")
        # Separate extension document, not a native DNAproDB upload format.
        extension = {"schema_version":"0.1", "generator_version":VERSION,
            "structure_id":pdb.lower(), "model":1, "protein_chain":protein,
            "motif_id":motif["motif_ID"], "motif_match":h["matched"],
            "nucleotide_mapping":motif_mapping(chains,h,partner,strand,nuc_id),
            "geometry":{k:float(h[k]) if np.isfinite(h[k]) else None for k in ("pfm_position","phi","r","z","z_DNA")},
            "origin_A":h["origin"].tolist(), "com_A":h["com"].tolist(),
            "basis":h["basis"].tolist(), "anchor_offset_bp":int(h["extrapolated_bp"]),
            "dnaprodb_processed_date":db["meta_data"]["processed_date"],
            "dnaprodb_program_versions":db["meta_data"]["program_versions"],
            "dnaprodb_source":str(a.dnaprodb_json) if a.dnaprodb_json else "API/cache",
            "dnaprodb_release":a.dnaprodb_release,
            "direct_hbonds":[{"nucleotide":k[0],"residue":k[1],"nucleotide_atom":k[2],"protein_atom":k[3],"moiety":v} for k,v in sorted(bonds.items())]}
        prefix.with_name(prefix.name+"_motif_mapping.json").write_text(json.dumps(extension,indent=2,allow_nan=False)+"\n")
        if a.plot:plot(h,str(prefix))
        print(prefix.with_suffix(".pfmc2"));return
    raise SystemExit("No usable structure among searched candidates; no PFMC2 written.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tf");p.add_argument("--motif-id");p.add_argument("--pdb")
    p.add_argument("--cache",default=".pfmc2_cache");p.add_argument("--out",default="results")
    p.add_argument("--max-candidates",type=int,default=10);p.add_argument("--min-score",type=float,default=0.)
    p.add_argument("--dnaprodb-json",help="Local DNAproDB JSON record, array, or directory of per-PDB JSON files")
    p.add_argument("--dnaprodb-release",default="ND",help="Known source database release; do not guess")
    p.add_argument("--plot",action="store_true")
    run(p.parse_args())