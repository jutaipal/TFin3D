"""DNAproDB-first interface inventory. No geometry-based exclusion."""
from collections import defaultdict

def inventory(record):
    """Preserve every annotated protein/DNA interface in every model.
    Pair IDs are retained verbatim, including mismatches and assembly chains.
    No assumption that author chain IDs equal assembly chain IDs.
    """
    dna_models=record["dna"]["models"]
    interface_models=record["interfaces"]["models"]
    if len(dna_models)!=len(interface_models):
        raise ValueError("DNA and interface model counts differ")
    mapping=record["meta_data"]["assembly_chains"]
    result=[]
    for model,(dna,interfaces) in enumerate(zip(dna_models,interface_models),1):
        pairs=list(dna.get("pairs",[]))
        entities={e["id"]:e for e in dna.get("entities",[])}
        for index,interface in enumerate(interfaces):
            entity_id=interface.get("dna_entity_id")
            entity=entities.get(entity_id)
            ids=set(entity.get("pairs",[])) if entity is not None else set()
            selected=[p for p in pairs if p.get("id") in ids or
                      (p["id1"]+"@"+p["id2"]) in ids or
                      (p["id2"]+"@"+p["id1"]) in ids]
            result.append(dict(model=model,interface_index=index,
                protein_chains=interface.get("protein_chains",[]),
                dna_entity_id=entity_id,dna_entity=entity,
                pairs=selected,assembly_chains=mapping,
                pair_status="mapped" if selected else "unresolved",
                geometry_status="not_calculated",
                source_interface=interface))
    return dict(structure_id=record["structure_id"],interfaces=result,
                status="retained",source_record=record)

if __name__=="__main__":
    import argparse,json
    from pathlib import Path
    from dnaprodb_io import load_local
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdb");p.add_argument("json");p.add_argument("output")
    a=p.parse_args()
    result=inventory(load_local(a.json,a.pdb))
    Path(a.output).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
