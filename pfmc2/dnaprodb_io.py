"""Explicit DNAproDB input adapter; never modifies source records."""
import json
from pathlib import Path

def select_record(data, pdb):
    records = data if isinstance(data, list) else [data]
    matches = [r for r in records if isinstance(r, dict) and str(r.get('structure_id','')).lower() == pdb.lower()]
    if len(matches) != 1:
        raise ValueError(f'Expected one DNAproDB record for {pdb}; found {len(matches)}')
    record = matches[0]
    for key in ('dna','interfaces','meta_data','num_models'):
        if key not in record: raise ValueError(f'DNAproDB missing {key}')
    return record

def load_local(path, pdb):
    path = Path(path)
    if path.is_dir():
        candidates = [p for p in (path/f'{pdb.lower()}.json',path/f'{pdb.upper()}.json',path/f'{pdb.upper()}_dnaprodb.json') if p.is_file()]
        if len(candidates)!=1: raise ValueError(f'Expected one local JSON for {pdb}')
        path=candidates[0]
    return select_record(json.loads(path.read_text()),pdb)

def motif_mapping(chains, h, partner, strand, nuc_id):
    s=strand(chains,h['chain']); t=strand(chains,partner)
    rev={tuple(a["C1'"][0]):k for k,r,a in t if "C1'" in a}
    return [{'column':col+1,'forward':nuc_id(h['chain'],s[h['start']-1+col][0]),
             'reverse':nuc_id(partner,rev[tuple(h['c2'][col+h['i']])]) if 0<=col+h['i']<len(h['c2']) else None}
            for col in range(h['m'])]