#!/usr/bin/env python3
"""Gated Tier-3 paralog (evidence_flag=3, com_scope_flag=1) PFMC2 v0.2 transfer.

Transfers DBD-core cylindrical coordinates (pfm_position, phi, r, z) from clean calibrated
Tier-1 (human) and Tier-2 (ortholog) experimental templates to missing non-C2H2 human TFs
using strict leak-free gates validated by the leave-one-TF-out benchmark:
  - Exclude variable C2H2 zinc-finger families (require co-folding / Tier 4)
  - Clean templates only: empirical_p <= 0.05, 1 <= pos <= width, direct_base_hbonds >= 1
  - DBD local BLOSUM62 sequence identity >= 0.40 over >= 35 aa
  - PFM-to-PFM alignment score >= 0.65 and 200-shuffle p <= 0.05
  - In-aligned-window guard: template protein COM must lie within the aligned template
    columns and transfer inside the query motif (prevents DR4/DR5 repeat-register shifts)
  - All 12 contact rows (rows 5-16) kept ND (never copy paralog base H bonds)
Also runs an end-to-end column-shuffled PFM negative control across all eligible motifs.
"""
import argparse
import csv
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
from Bio.Align import PairwiseAligner, substitution_matrices

from batch_pfmc2 import _load_cached_chains
from benchmark_paralog_transfer import _project_com_in_mapping_frame, _reconstruct_duplex_geom
from dna_motif_vector import B_RISE, B_TWIST, read_pfm
from footprint import compute_structural_footprint
from generate_pfmc2 import (
    FORMAT_VERSION,
    ROOT,
    VERSION,
    _cluster_symmetry_modes,
    _write_pfmc2,
    choose_motif,
    resolve_human_uniprot,
)
from homology_transfer import (
    AA3_TO_1,
    _ca_residues,
    align_pfms,
    calibrate_pfm_alignment,
    mass_weighted_com,
    transfer_cylindrical_formula,
    transfer_from_template_duplex,
)
from partial_alignment import shuffle_pfm_columns
from pilot_orthologs import fetch_human_uniprot_seq


def align_query_seq_to_template_chain(query_seq, t_chain_dict):
    """Align full human query UniProt sequence to observed template PDB chain.

    Returns (seq_identity, aligned_len, t_dbd_core_com, t_full_com, core_res_keys).
    """
    t_res = _ca_residues(t_chain_dict)
    if len(t_res) < 20 or len(query_seq) < 20:
        return 0.0, 0, None, None, []
    t_seq = "".join(r[2] for r in t_res)
    aligner = PairwiseAligner()
    aligner.mode = "local"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5
    alns = aligner.align(query_seq, t_seq)
    if not len(alns):
        return 0.0, 0, None, None, []
    best = alns[0]
    qb, tb = best.aligned
    matched = ident = 0
    t_idx = []
    for (qs, qe), (ts, te) in zip(qb, tb):
        for qi, ti in zip(range(qs, qe), range(ts, te)):
            matched += 1
            t_idx.append(ti)
            if query_seq[qi] == t_seq[ti]:
                ident += 1
    if matched < 20:
        return 0.0, matched, None, None, []
    core_res = [t_res[i] for i in sorted(set(t_idx))]
    core_keys = [r[0] for r in core_res]
    return float(ident / matched), int(matched), mass_weighted_com(core_res), mass_weighted_com(t_res), core_keys


def load_clean_templates(tier1_run, tier2_dir, cache_dir):
    """Load clean calibrated Tier-1 and Tier-2 non-C2H2 experimental templates."""
    tier1_run = Path(tier1_run)
    tier2_dir = Path(tier2_dir)
    cache_dir = Path(cache_dir)
    chain_cache = {}

    def get_chains(pdb, coord_source):
        key = (pdb, coord_source)
        if key not in chain_cache:
            chain_cache[key] = _load_cached_chains(cache_dir, pdb, coord_source)
        return chain_cache[key]

    templates = []

    # 1. Clean Tier-1 templates
    t1_sum = json.loads((tier1_run / "summary.json").read_text())
    for r in t1_sum:
        if r.get("status") != "validated":
            continue
        fam = (r.get("family") or "NA").replace("_", " ")
        if "C2H2" in fam:
            continue
        tf, mid = r["tf"].upper(), r["motif_id"]
        sdata = r.get("summary") or {}
        width = int(sdata.get("motif_width", 0))
        jdir = tier1_run / f"{tf}_{mid}"
        for st in sdata.get("structures") or []:
            pdb = st["pdb"]
            valid = [
                m for m in (st.get("modes") or [])
                if m.get("geometry_status") == "ok"
                and m.get("is_symmetry_representative", True)
                and m.get("empirical_p") is not None
                and m["empirical_p"] <= 0.05
                and m.get("phi") is not None
                and 1.0 <= m["pfm_position"] <= width
                and m.get("direct_base_hbonds", 0) >= 1
            ]
            if not valid:
                continue
            cs = st.get("coordinate_source", "rcsb_asu_cif")
            chains = get_chains(pdb, cs)
            mode_objs = []
            pfm = None
            pmid = "ND"
            for m in valid:
                pf = jdir / m["pfmc2_file"]
                pref = pf.with_suffix("")
                mapping = json.loads(Path(str(pref) + "_motif_mapping.json").read_text())
                prov = json.loads(Path(str(pref) + "_provenance.json").read_text())
                if pfm is None:
                    pfm = read_pfm(cache_dir / Path(prov["motif"]["filename"]).name)
                    pmid = prov.get("structure_Pmid", "ND")
                aprot = mapping["asm_protein_chain"]
                mode_objs.append(
                    dict(
                        meta=m, mapping=mapping, prov=prov,
                        prot_chain_dict=chains[aprot],
                        dna_fwd_chain=chains.get(mapping["asm_motif_chain"]),
                        dna_rev_chain=chains.get(mapping["asm_partner_chain"]),
                        duplex_geom=_reconstruct_duplex_geom(mapping, chains),
                    )
                )
            templates.append(
                dict(
                    tier=1, family=fam, tf=tf, motif_id=mid, pdb=pdb, pmid=pmid,
                    width=width, resolution_A=valid[0].get("resolution_A"),
                    symmetry_flag=int(bool(st.get("symmetry_remapped"))),
                    pfm=pfm, modes=mode_objs,
                )
            )

    # 2. Clean Tier-2 ortholog templates (seeds HMG/SOX, CUT, EBF, etc.!)
    t2_sum_path = tier2_dir / "tier2_summary.json"
    if t2_sum_path.exists():
        for r in json.loads(t2_sum_path.read_text()):
            fam = (r.get("family") or "NA").replace("_", " ")
            if "C2H2" in fam:
                continue
            tf, mid = r["tf"].upper(), r["motif_id"]
            width = int(r.get("motif_width", 0))
            jdir = tier2_dir / f"{tf}_{mid}"
            for st in r.get("structures") or []:
                pdb = st["pdb"]
                valid = [
                    m for m in (st.get("modes") or [])
                    if m.get("geometry_status") == "ok"
                    and m.get("is_symmetry_representative", True)
                    and m.get("empirical_p") is not None
                    and m["empirical_p"] <= 0.05
                    and m.get("phi") is not None
                    and 1.0 <= m["pfm_position"] <= width
                    and m.get("direct_base_hbonds", 0) >= 1
                ]
                if not valid:
                    continue
                cs = st.get("coordinate_source", "rcsb_asu_cif")
                chains = get_chains(pdb, cs)
                mode_objs = []
                pfm = None
                pmid = "ND"
                for m in valid:
                    pf = jdir / m["pfmc2_file"]
                    pref = pf.with_suffix("")
                    mapping = json.loads(Path(str(pref) + "_motif_mapping.json").read_text())
                    prov = json.loads(Path(str(pref) + "_provenance.json").read_text())
                    if pfm is None:
                        pfm = read_pfm(cache_dir / Path(prov["motif"]["filename"]).name)
                        # Extract structure PMID from row 18 of PFMC2
                        pmid = pf.read_text().splitlines()[17].split("\t")[1]
                    aprot = mapping["asm_protein_chain"]
                    mode_objs.append(
                        dict(
                            meta=m, mapping=mapping, prov=prov,
                            prot_chain_dict=chains[aprot],
                            dna_fwd_chain=chains.get(mapping["asm_motif_chain"]),
                            dna_rev_chain=chains.get(mapping["asm_partner_chain"]),
                            duplex_geom=_reconstruct_duplex_geom(mapping, chains),
                        )
                    )
                templates.append(
                    dict(
                        tier=2, family=fam, tf=tf, motif_id=mid, pdb=pdb, pmid=pmid,
                        width=width, resolution_A=valid[0].get("resolution_A"),
                        symmetry_flag=int(bool(st.get("symmetry_remapped"))),
                        pfm=pfm, modes=mode_objs,
                    )
                )
    return templates


def transfer_one_motif(
    row,
    templates,
    cache,
    out_root,
    *,
    min_pfm_score=0.65,
    max_pfm_p=0.05,
    min_dbd_id=0.40,
    min_dbd_len=35,
    shuffle_seed=None,
):
    tf = row["tf"].upper()
    mid = row["motif_id"]
    fam = (row.get("family") or "NA").replace("_", " ")
    if "C2H2" in fam:
        return dict(tf=tf, motif_id=mid, family=fam, tier=3, status="excluded_c2h2_zf", n_modes=0)

    motif, pfm_path = choose_motif(tf, cache, mid)
    q_pfm = read_pfm(pfm_path)
    if shuffle_seed is not None:
        q_pfm = shuffle_pfm_columns(q_pfm, seed=shuffle_seed)
    q_width = q_pfm.shape[1]

    accs = resolve_human_uniprot(tf, cache)
    if not accs:
        return dict(tf=tf, motif_id=mid, family=fam, tier=3, status="no_uniprot", n_modes=0)
    try:
        q_seq = fetch_human_uniprot_seq(accs[0], cache)
    except Exception as ex:
        return dict(tf=tf, motif_id=mid, family=fam, tier=3, status=f"uniprot_err:{ex}", n_modes=0)

    # Pre-filter templates by DBD local sequence identity >= min_dbd_id over >= min_dbd_len!
    # Cache sequence alignment per (template_pdb, template_prot_chain) to stay super fast.
    seq_cache = {}
    cands = []
    for t in templates:
        if t["tf"] == tf:
            continue
        tm0 = t["modes"][0]
        skey = (t["pdb"], tm0["mapping"]["asm_protein_chain"])
        if skey not in seq_cache:
            seq_cache[skey] = align_query_seq_to_template_chain(q_seq, tm0["prot_chain_dict"])
        seq_id, aln_len, _, _, _ = seq_cache[skey]
        if aln_len < min_dbd_len or seq_id < min_dbd_id:
            continue
        alns = align_pfms(q_pfm, t["pfm"], min_overlap=5, min_ic_fraction=0.5)
        if not alns or alns[0]["score"] < min_pfm_score:
            continue
        best_aln = alns[0]
        # Check in-aligned-window guard: at least one template mode must sit inside aligned template columns!
        t_lo = max(0, best_aln["offset"])
        t_hi = min(t["width"], best_aln["offset"] + q_width)
        valid_tmodes = []
        for tm in t["modes"]:
            tpos = tm["meta"]["pfm_position"]
            if (t_lo + 0.5) <= tpos <= (t_hi + 0.5):
                valid_tmodes.append(tm)
        if not valid_tmodes:
            continue
        cands.append((best_aln["score"], seq_id, -t["tier"], -(t["resolution_A"] or 99.0), t, best_aln, alns, valid_tmodes))

    if not cands:
        return dict(tf=tf, motif_id=mid, family=fam, tier=3, status="no_gated_template", n_modes=0)

    cands.sort(key=lambda x: (-x[0], -x[1], -x[2], -x[3], x[4]["tf"], x[4]["pdb"]))

    # Find top candidate passing 200-shuffle PFM alignment empirical p <= max_pfm_p
    chosen = None
    for item in cands[:5]:
        _, seq_id, _, _, t, best_aln, alns, valid_tmodes = item
        emp_p = calibrate_pfm_alignment(q_pfm, t["pfm"], best_aln["score"], n_shuffles=200, seed=42)
        if emp_p is not None and emp_p <= max_pfm_p:
            chosen = (t, best_aln, alns, valid_tmodes, seq_id, emp_p)
            break

    if chosen is None:
        return dict(
            tf=tf, motif_id=mid, family=fam, tier=3, status="failed_pfm_calibration",
            best_pfm_score=round(cands[0][0], 4), best_dbd_id=round(cands[0][1], 4), n_modes=0,
        )

    t, best_aln, alns, valid_tmodes, seq_id, emp_p = chosen

    # Include near-tied palindrome alignment (gap <= 0.03) if present
    aln_set = [best_aln]
    for a2 in alns[1:]:
        if best_aln["score"] - a2["score"] <= 0.03:
            aln_set.append(a2)
        else:
            break

    transferred = []
    for tm in valid_tmodes:
        sid_m, aln_len_m, t_dbd_com, _, core_keys_m = align_query_seq_to_template_chain(q_seq, tm["prot_chain_dict"])
        if t_dbd_com is None:
            continue
        t_dbd_proj = _project_com_in_mapping_frame(tm["mapping"], t_dbd_com, tm["duplex_geom"])
        for a_use in aln_set:
            t_lo = max(0, a_use["offset"])
            t_hi = min(t["width"], a_use["offset"] + q_width)
            if not ((t_lo + 0.5) <= tm["meta"]["pfm_position"] <= (t_hi + 0.5)):
                continue
            if tm["duplex_geom"] is not None:
                try:
                    pred = transfer_from_template_duplex(*tm["duplex_geom"], t_dbd_com, a_use)
                except Exception:
                    pred = transfer_cylindrical_formula(
                        t_dbd_proj["pfm_position"], t_dbd_proj["phi"], t_dbd_proj["r"], t_dbd_proj["z"], a_use
                    )
                    pred["anchor_offset_bp"] = int(round(-a_use["offset"])) if a_use["strand"] == "+" else 0
            else:
                pred = transfer_cylindrical_formula(
                    t_dbd_proj["pfm_position"], t_dbd_proj["phi"], t_dbd_proj["r"], t_dbd_proj["z"], a_use
                )
                pred["anchor_offset_bp"] = 0
            if not (0.5 <= pred["pfm_position"] <= q_width + 0.5):
                continue
            q_lo = max(0, -a_use["offset"]) if a_use["strand"] == "+" else max(0, (a_use["offset"] + q_width) - t["width"])
            transferred.append(
                dict(
                    tm=tm, aln=a_use, seq_id=sid_m, aln_len=aln_len_m, core_res_keys=core_keys_m,
                    q_start_1based=int(q_lo) + 1,
                    geometry={k: float(pred[k]) if np.isfinite(pred[k]) else None for k in ("pfm_position", "phi", "r", "z")},
                    anchor_offset_bp=int(pred.get("anchor_offset_bp", 0)),
                )
            )

    if not transferred:
        return dict(tf=tf, motif_id=mid, family=fam, tier=3, status="no_in_motif_transferred_mode", n_modes=0)

    n_clusters = _cluster_symmetry_modes(transferred)
    # Emit validated PFMC2 v0.3 files (only for real runs, not shuffled controls!)
    mode_summaries = []
    if shuffle_seed is None and out_root is not None:
        out = out_root / f"{tf}_{mid}"
        out.mkdir(parents=True, exist_ok=True)
        for idx, item in enumerate(transferred, 1):
            tm = item["tm"]
            a_use = item["aln"]
            suffix = "" if len(transferred) == 1 else f"_mode{idx:02d}"
            prefix = out / f"{tf}_{t['pdb']}_t3{suffix}"
            rows = [["ND"] * q_width for _ in range(12)]  # Always ND for paralog base/backbone contacts!
            t_mf = tm["prov"].get("fit_stats", {}).get("motif_fit", {})
            t_sf = tm["prov"].get("fit_stats", {}).get("struct_fit", {})
            mf = dict(
                score_bits=a_use["score"],
                score_gap_bits=a_use.get("top_gap"),
                empirical_p=emp_p,
                motif_start=item["q_start_1based"],
                overlap_bp=int(a_use["overlap_bp"]),
                min_heavy_dist_A=t_mf.get("min_heavy_dist_A"),
            )
            sf = dict(
                resolution_A=t["resolution_A"],
                n_paired_bp=t_sf.get("n_paired_bp"),
                axis_rms_A=t_sf.get("axis_rms_A"),
                mean_rise_A=t_sf.get("mean_rise_A"),
                symmetry_flag=t["symmetry_flag"],
                total_modes=len(transferred),
                symmetry_group_size=item["symmetry_group_size"],
            )
            fp_obj = None
            if tm["duplex_geom"] is not None and tm.get("dna_fwd_chain") and tm.get("dna_rev_chain"):
                try:
                    fp_obj = compute_structural_footprint(
                        *tm["duplex_geom"],
                        tm["dna_fwd_chain"],
                        tm["dna_rev_chain"],
                        tm["prot_chain_dict"],
                        q_width,
                        prot_res_keys=item["core_res_keys"],
                        q_aln=a_use,
                    )
                except Exception:
                    fp_obj = None
            _write_pfmc2(
                prefix.with_suffix(".pfmc2"),
                q_pfm,
                rows,
                item["geometry"],
                motif,
                t["pmid"],
                t["pdb"],
                "ND\tND",
                1,
                tm["meta"]["motif_chain"],
                tm["meta"]["partner_chain"],
                tm["meta"]["protein_chain"],
                item["anchor_offset_bp"],
                3,  # evidence_flag = 3 (paralog transfer!)
                0,
                1,  # com_scope_flag = 1 (standardized conserved DBD core!)
                geom_prog_line=f"homology_transfer\t{VERSION}",
                motif_fit=mf,
                struct_fit=sf,
                footprint=fp_obj,
            )
            prov = {
                "tier": 3,
                "evidence_flag": 3,
                "com_scope_flag": 1,
                "motif": motif,
                "motif_source": ROOT,
                "run_date": date.today().isoformat(),
                "uniprot_accessions": accs,
                "template_tier": t["tier"],
                "template_tf": t["tf"],
                "template_motif_id": t["motif_id"],
                "template_pdb": t["pdb"],
                "template_entity": tm["prov"].get("PDB_entity"),
                "dbd_seq_id": round(item["seq_id"], 4),
                "dbd_aligned_len": item["aln_len"],
                "pfm_alignment": a_use,
                "pfm_alignment_emp_p": round(emp_p, 4),
                "symmetry_group_id": item["symmetry_group_id"],
                "symmetry_group_size": item["symmetry_group_size"],
                "is_symmetry_representative": item["is_symmetry_representative"],
                "fit_stats": {"motif_fit": mf, "struct_fit": sf},
                "footprint": fp_obj,
                "pfmc2_format_version": FORMAT_VERSION,
                "geometry_version": VERSION,
            }
            prefix.with_name(prefix.name + "_provenance.json").write_text(
                json.dumps(prov, indent=2, allow_nan=False) + "\n"
            )
            mode_summaries.append(
                dict(
                    pfmc2_file=prefix.with_suffix(".pfmc2").name,
                    template_tf=t["tf"], template_tier=t["tier"], template_pdb=t["pdb"],
                    dbd_seq_id=round(item["seq_id"], 4), dbd_aligned_len=item["aln_len"],
                    pfm_aln_score=round(a_use["score"], 4), pfm_emp_p=round(emp_p, 4),
                    pfm_strand=a_use["strand"], pfm_offset=a_use["offset"],
                    pfm_position=round(item["geometry"]["pfm_position"], 4),
                    phi=round(item["geometry"]["phi"], 4),
                    r=round(item["geometry"]["r"], 4),
                    z=round(item["geometry"]["z"], 4),
                    symmetry_group_id=item["symmetry_group_id"],
                    symmetry_group_size=item["symmetry_group_size"],
                    is_symmetry_representative=item["is_symmetry_representative"],
                )
            )

    return dict(
        tf=tf, motif_id=mid, family=fam, tier=3, status="transferred",
        template_tf=t["tf"], template_tier=t["tier"], template_pdb=t["pdb"],
        dbd_seq_id=round(seq_id, 4), pfm_aln_score=round(best_aln["score"], 4),
        pfm_emp_p=round(emp_p, 4), n_modes=len(transferred), n_clusters=n_clusters,
        modes=mode_summaries,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("pfmc2/catalogue_v4/manifest.tsv"))
    p.add_argument("--tier1-run", type=Path, default=Path("pfmc2/catalogue_v4/run"))
    p.add_argument("--tier2-dir", type=Path, default=Path("pfmc2/tiered_atlas/tier2"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("pfmc2/tiered_atlas/tier3"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    templates = load_clean_templates(a.tier1_run, a.tier2_dir, a.cache)
    print(f"Loaded {len(templates)} clean Tier-1/Tier-2 non-C2H2 experimental templates across {len({t['tf'] for t in templates})} TFs.", flush=True)

    # Determine already covered (clean calibrated Tier 1 or Tier 2)
    covered = set()
    for r in json.loads((a.tier1_run / "summary.json").read_text()):
        s = r.get("summary") or {}
        w = int(s.get("motif_width", 0))
        for st in s.get("structures") or []:
            for m in st.get("modes") or []:
                if m.get("geometry_status") == "ok" and m.get("empirical_p") is not None and m["empirical_p"] <= 0.05 and 1.0 <= m["pfm_position"] <= w and m.get("direct_base_hbonds", 0) >= 1:
                    covered.add((r["tf"].upper(), r["motif_id"]))
    t2_path = a.tier2_dir / "tier2_summary.json"
    if t2_path.exists():
        for r in json.loads(t2_path.read_text()):
            if r.get("any_calibrated_sig"):
                covered.add((r["tf"].upper(), r["motif_id"]))

    rows = list(csv.DictReader(a.manifest.open(), delimiter="\t"))
    todo = [r for r in rows if (r["tf"].upper(), r["motif_id"]) not in covered]
    print(f"Already covered (Tier 1+2 clean): {len(covered)}/{len(rows)}; running gated Tier 3 on {len(todo)} motifs...", flush=True)

    results = []
    ctrl_results = []
    for idx, row in enumerate(todo, 1):
        res = transfer_one_motif(row, templates, a.cache, a.out, shuffle_seed=None)
        results.append(res)
        # End-to-end shuffled-PFM negative control on every non-C2H2 motif!
        if res["status"] != "excluded_c2h2_zf":
            seed = 7000 + idx
            cres = transfer_one_motif(row, templates, a.cache, None, shuffle_seed=seed)
            ctrl_results.append(cres)
        if idx % 40 == 0 or res["status"] == "transferred":
            print(f"  {idx}/{len(todo)} {res['tf']:8s} {res['motif_id']}: {res['status']}" + (f" <- {res['template_tf']}({res['template_pdb']}, T{res['template_tier']}, pfm={res['pfm_aln_score']}, id={res['dbd_seq_id']})" if res["status"] == "transferred" else ""), flush=True)

    (a.out / "tier3_summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    (a.out / "tier3_shuffled_controls.json").write_text(json.dumps(ctrl_results, indent=2, allow_nan=False) + "\n")

    n_tr = sum(1 for r in results if r["status"] == "transferred")
    tfs_tr = sorted({r["tf"] for r in results if r["status"] == "transferred"})
    n_c2h2 = sum(1 for r in results if r["status"] == "excluded_c2h2_zf")
    n_ctrl_fp = sum(1 for c in ctrl_results if c["status"] == "transferred")
    print(f"Tier-3 complete in {time.monotonic()-t0:.1f}s: transferred={n_tr}/{len(todo)} motifs across {len(tfs_tr)} TFs (excluded C2H2={n_c2h2}); shuffled-PFM FP={n_ctrl_fp}/{len(ctrl_results)} ({100*n_ctrl_fp/max(1,len(ctrl_results)):.2f}%)")


if __name__ == "__main__":
    main()
