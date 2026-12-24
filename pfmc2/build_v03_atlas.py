#!/usr/bin/env python3
"""Build and validate the unified Tier-1 + Tier-2 + Tier-3 PFMC2 v0.3 (25-row) atlas with
dual-shell 3D structural footprints (Row 24 cylindrical envelope + Row 25 per-column groove
occupancy) directly from cached experimental coordinates.
"""
import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from audit_tiered_atlas import validate_pfmc2_file
from batch_pfmc2 import _load_cached_chains
from benchmark_paralog_transfer import _reconstruct_duplex_geom
from footprint import compute_structural_footprint, read_pfmc2_footprint
from generate_pfmc2 import FORMAT_VERSION, VERSION, _fmt_num
from pilot_orthologs import fetch_human_uniprot_seq
from tier3_paralogs import align_query_seq_to_template_chain


def _upgrade_pfmc2_text_v03(v02_lines, fp_obj):
    """Upgrade a 23-line PFMC2 v0.2 record to 25-line PFMC2 v0.3 by updating Row 21 version and appending Rows 24-25."""
    assert len(v02_lines) == 23
    lines = list(v02_lines)
    width = len(lines[0].split("\t"))
    r21 = lines[20].split("\t")
    r21[0] = FORMAT_VERSION
    lines[20] = "\t".join(r21)

    env = (fp_obj or {}).get("envelope") or {}
    col_masks = (fp_obj or {}).get("col_masks")
    row24 = "\t".join(
        (
            _fmt_num(env.get("dna_pos_min"), 2),
            _fmt_num(env.get("dna_pos_max"), 2),
            _fmt_num(env.get("body_pos_min"), 2),
            _fmt_num(env.get("body_pos_max"), 2),
            _fmt_num(env.get("phi_start"), 2),
            _fmt_num(env.get("phi_span"), 2),
            _fmt_num(env.get("r_min_A"), 2),
            _fmt_num(env.get("r_max_A"), 2),
        )
    )
    if col_masks is not None and len(col_masks) == width:
        row25 = "\t".join("ND" if x == "ND" or x is None else str(int(x)) for x in col_masks)
    else:
        row25 = "\t".join(["ND"] * width)
    lines.extend([row24, row25])
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=Path("catalogue_v4/manifest.tsv"))
    ap.add_argument("--tier1-run", type=Path, default=Path("catalogue_v4/run"))
    ap.add_argument("--tier2-dir", type=Path, default=Path("tiered_atlas/tier2"))
    ap.add_argument("--tier3-dir", type=Path, default=Path("tiered_atlas/tier3"))
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("atlas_v03"))
    args = ap.parse_args()

    t0 = time.monotonic()
    for sub in ("tier1", "tier2", "tier3"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    chain_cache = {}

    def get_chains(pdb, cs):
        key = (pdb, cs)
        if key not in chain_cache:
            chain_cache[key] = _load_cached_chains(args.cache, pdb, cs)
        return chain_cache[key]

    # Index template mappings/chains for Tier-3 lookup: (tier, tf, motif_id, pdb, protein_chain, motif_chain) -> info
    tpl_lookup = {}
    index_rows = []
    val_errs = {}
    stats = Counter()
    fam_fp_stats = defaultdict(list)

    # ---- 1. Tier 1 clean human structures ----
    t1_sum = json.loads((args.tier1_run / "summary.json").read_text())
    t1_covered = set()
    for r in t1_sum:
        if r.get("status") != "validated":
            continue
        tf, mid = r["tf"].upper(), r["motif_id"]
        fam = (r.get("family") or "NA").replace("_", " ")
        s = r.get("summary") or {}
        w = int(s.get("motif_width", 0))
        jdir = args.tier1_run / f"{tf}_{mid}"
        for st in s.get("structures") or []:
            pdb = st["pdb"]
            cs = st.get("coordinate_source", "rcsb_asu_cif")
            valid = [
                m for m in (st.get("modes") or [])
                if m.get("geometry_status") == "ok"
                and m.get("empirical_p") is not None
                and m["empirical_p"] <= 0.05
                and m.get("phi") is not None
                and 1.0 <= m["pfm_position"] <= w
                and m.get("direct_base_hbonds", 0) >= 1
            ]
            if not valid:
                continue
            t1_covered.add((tf, mid))
            chains = get_chains(pdb, cs)
            odir = args.out / "tier1" / f"{tf}_{mid}"
            odir.mkdir(parents=True, exist_ok=True)
            for m in valid:
                pf_in = jdir / m["pfmc2_file"]
                pref_in = pf_in.with_suffix("")
                mapping = json.loads(Path(str(pref_in) + "_motif_mapping.json").read_text())
                prov = json.loads(Path(str(pref_in) + "_provenance.json").read_text())
                geom = _reconstruct_duplex_geom(mapping, chains)
                fp_obj = compute_structural_footprint(
                    *geom,
                    chains[mapping["asm_motif_chain"]],
                    chains[mapping["asm_partner_chain"]],
                    chains[mapping["asm_protein_chain"]],
                    w,
                )
                # Cache for Tier-3 lookup
                tpl_lookup[(1, tf, mid, pdb, m["protein_chain"], m["motif_chain"])] = (mapping, chains, geom)

                pf_out = odir / pf_in.name
                pf_out.write_text(_upgrade_pfmc2_text_v03(pf_in.read_text().splitlines(), fp_obj))
                prov_out = dict(prov)
                prov_out["pfmc2_format_version"] = FORMAT_VERSION
                prov_out["footprint_version"] = VERSION
                prov_out["footprint"] = fp_obj
                Path(str(pf_out.with_suffix("")) + "_provenance.json").write_text(
                    json.dumps(prov_out, indent=2, allow_nan=False) + "\n"
                )
                errs = validate_pfmc2_file(pf_out, 1, args.cache)
                if errs:
                    val_errs[str(pf_out)] = errs
                stats["tier1_files"] += 1
                env = fp_obj["envelope"]
                if m.get("is_symmetry_representative", True):
                    fam_fp_stats[fam].append((1, w, env, fp_obj["col_masks"]))
                index_rows.append(dict(
                    tier=1, tf=tf, motif_id=mid, family=fam, pdb=pdb, width=w,
                    is_sym_rep=int(bool(m.get("is_symmetry_representative", True))),
                    pfmc2_relpath=str(pf_out.relative_to(args.out)),
                    dna_pos_min=_fmt_num(env["dna_pos_min"], 2), dna_pos_max=_fmt_num(env["dna_pos_max"], 2),
                    body_pos_min=_fmt_num(env["body_pos_min"], 2), body_pos_max=_fmt_num(env["body_pos_max"], 2),
                    phi_start=_fmt_num(env["phi_start"], 2), phi_span=_fmt_num(env["phi_span"], 2),
                    r_min_A=_fmt_num(env["r_min_A"], 2), r_max_A=_fmt_num(env["r_max_A"], 2),
                    overhang_5p=int(env["dna_pos_min"] is not None and env["dna_pos_min"] < 0.75),
                    overhang_3p=int(env["dna_pos_max"] is not None and env["dna_pos_max"] > w + 0.25),
                    n_major_cols=sum(1 for x in fp_obj["col_masks"] if x != "ND" and (int(x) & 1)),
                    n_minor_cols=sum(1 for x in fp_obj["col_masks"] if x != "ND" and (int(x) & 2)),
                ))

    # ---- 2. Tier 2 clean ortholog structures ----
    t2_sum = json.loads((args.tier2_dir / "tier2_summary.json").read_text())
    t2_covered = set()
    for r in t2_sum:
        tf, mid = r["tf"].upper(), r["motif_id"]
        if (tf, mid) in t1_covered:
            continue
        fam = (r.get("family") or "NA").replace("_", " ")
        w = int(r.get("motif_width", 0))
        jdir = args.tier2_dir / f"{tf}_{mid}"
        for st in r.get("structures") or []:
            pdb = st["pdb"]
            cs = st.get("coordinate_source", "rcsb_asu_cif")
            valid = [
                m for m in (st.get("modes") or [])
                if m.get("geometry_status") == "ok"
                and m.get("empirical_p") is not None
                and m["empirical_p"] <= 0.05
                and m.get("phi") is not None
                and 1.0 <= m["pfm_position"] <= w
                and m.get("direct_base_hbonds", 0) >= 1
            ]
            if not valid:
                continue
            t2_covered.add((tf, mid))
            chains = get_chains(pdb, cs)
            odir = args.out / "tier2" / f"{tf}_{mid}"
            odir.mkdir(parents=True, exist_ok=True)
            for m in valid:
                pf_in = jdir / m["pfmc2_file"]
                pref_in = pf_in.with_suffix("")
                mapping = json.loads(Path(str(pref_in) + "_motif_mapping.json").read_text())
                prov = json.loads(Path(str(pref_in) + "_provenance.json").read_text())
                geom = _reconstruct_duplex_geom(mapping, chains)
                fp_obj = compute_structural_footprint(
                    *geom,
                    chains[mapping["asm_motif_chain"]],
                    chains[mapping["asm_partner_chain"]],
                    chains[mapping["asm_protein_chain"]],
                    w,
                )
                tpl_lookup[(2, tf, mid, pdb, m["protein_chain"], m["motif_chain"])] = (mapping, chains, geom)

                pf_out = odir / pf_in.name
                pf_out.write_text(_upgrade_pfmc2_text_v03(pf_in.read_text().splitlines(), fp_obj))
                prov_out = dict(prov)
                prov_out["pfmc2_format_version"] = FORMAT_VERSION
                prov_out["footprint_version"] = VERSION
                prov_out["footprint"] = fp_obj
                Path(str(pf_out.with_suffix("")) + "_provenance.json").write_text(
                    json.dumps(prov_out, indent=2, allow_nan=False) + "\n"
                )
                errs = validate_pfmc2_file(pf_out, 2, args.cache)
                if errs:
                    val_errs[str(pf_out)] = errs
                stats["tier2_files"] += 1
                env = fp_obj["envelope"]
                if m.get("is_symmetry_representative", True):
                    fam_fp_stats[fam].append((2, w, env, fp_obj["col_masks"]))
                index_rows.append(dict(
                    tier=2, tf=tf, motif_id=mid, family=fam, pdb=pdb, width=w,
                    is_sym_rep=int(bool(m.get("is_symmetry_representative", True))),
                    pfmc2_relpath=str(pf_out.relative_to(args.out)),
                    dna_pos_min=_fmt_num(env["dna_pos_min"], 2), dna_pos_max=_fmt_num(env["dna_pos_max"], 2),
                    body_pos_min=_fmt_num(env["body_pos_min"], 2), body_pos_max=_fmt_num(env["body_pos_max"], 2),
                    phi_start=_fmt_num(env["phi_start"], 2), phi_span=_fmt_num(env["phi_span"], 2),
                    r_min_A=_fmt_num(env["r_min_A"], 2), r_max_A=_fmt_num(env["r_max_A"], 2),
                    overhang_5p=int(env["dna_pos_min"] is not None and env["dna_pos_min"] < 0.75),
                    overhang_3p=int(env["dna_pos_max"] is not None and env["dna_pos_max"] > w + 0.25),
                    n_major_cols=sum(1 for x in fp_obj["col_masks"] if x != "ND" and (int(x) & 1)),
                    n_minor_cols=sum(1 for x in fp_obj["col_masks"] if x != "ND" and (int(x) & 2)),
                ))

    # ---- 3. Tier 3 gated paralog DBD-core structures ----
    t3_sum = json.loads((args.tier3_dir / "tier3_summary.json").read_text())
    t3_covered = set()
    for r in t3_sum:
        if r.get("status") != "transferred":
            continue
        tf, mid = r["tf"].upper(), r["motif_id"]
        fam = (r.get("family") or "NA").replace("_", " ")
        t3_covered.add((tf, mid))
        jdir = args.tier3_dir / f"{tf}_{mid}"
        odir = args.out / "tier3" / f"{tf}_{mid}"
        odir.mkdir(parents=True, exist_ok=True)
        for m in r.get("modes") or []:
            pf_in = jdir / m["pfmc2_file"]
            pref_in = pf_in.with_suffix("")
            prov = json.loads(Path(str(pref_in) + "_provenance.json").read_text())
            v02_lines = pf_in.read_text().splitlines()
            w = len(v02_lines[0].split("\t"))
            r21 = v02_lines[20].split("\t")
            m_chain, p_chain, prot_chain = r21[2], r21[3], r21[4]
            tkey = (prov["template_tier"], prov["template_tf"], prov["template_motif_id"], prov["template_pdb"], prot_chain, m_chain)
            mapping, chains, geom = tpl_lookup[tkey]
            q_seq = fetch_human_uniprot_seq(prov["uniprot_accessions"][0], args.cache)
            _, _, _, _, core_keys = align_query_seq_to_template_chain(q_seq, chains[mapping["asm_protein_chain"]])
            fp_obj = compute_structural_footprint(
                *geom,
                chains[mapping["asm_motif_chain"]],
                chains[mapping["asm_partner_chain"]],
                chains[mapping["asm_protein_chain"]],
                w,
                prot_res_keys=core_keys,
                q_aln=prov["pfm_alignment"],
            )
            pf_out = odir / pf_in.name
            pf_out.write_text(_upgrade_pfmc2_text_v03(v02_lines, fp_obj))
            prov_out = dict(prov)
            prov_out["pfmc2_format_version"] = FORMAT_VERSION
            prov_out["footprint_version"] = VERSION
            prov_out["footprint"] = fp_obj
            Path(str(pf_out.with_suffix("")) + "_provenance.json").write_text(
                json.dumps(prov_out, indent=2, allow_nan=False) + "\n"
            )
            errs = validate_pfmc2_file(pf_out, 3, args.cache)
            if errs:
                val_errs[str(pf_out)] = errs
            # Also smoke-test read_pfmc2_footprint parser on EVERY single emitted file!
            parsed = read_pfmc2_footprint(pf_out)
            assert parsed["width"] == w and parsed["version"] == FORMAT_VERSION
            stats["tier3_files"] += 1
            env = fp_obj["envelope"]
            if m.get("is_symmetry_representative", True):
                fam_fp_stats[fam].append((3, w, env, fp_obj["col_masks"]))
            index_rows.append(dict(
                tier=3, tf=tf, motif_id=mid, family=fam, pdb=prov["template_pdb"], width=w,
                is_sym_rep=int(bool(m.get("is_symmetry_representative", True))),
                pfmc2_relpath=str(pf_out.relative_to(args.out)),
                dna_pos_min=_fmt_num(env["dna_pos_min"], 2), dna_pos_max=_fmt_num(env["dna_pos_max"], 2),
                body_pos_min=_fmt_num(env["body_pos_min"], 2), body_pos_max=_fmt_num(env["body_pos_max"], 2),
                phi_start=_fmt_num(env["phi_start"], 2), phi_span=_fmt_num(env["phi_span"], 2),
                r_min_A=_fmt_num(env["r_min_A"], 2), r_max_A=_fmt_num(env["r_max_A"], 2),
                overhang_5p=int(env["dna_pos_min"] is not None and env["dna_pos_min"] < 0.75),
                overhang_3p=int(env["dna_pos_max"] is not None and env["dna_pos_max"] > w + 0.25),
                n_major_cols=sum(1 for x in fp_obj["col_masks"] if x != "ND" and (int(x) & 1)),
                n_minor_cols=sum(1 for x in fp_obj["col_masks"] if x != "ND" and (int(x) & 2)),
            ))

    # Write unified v0.3 index TSV
    idx_tsv = args.out / "atlas_v03_index.tsv"
    cols = [
        "tier", "tf", "motif_id", "family", "pdb", "width", "is_sym_rep", "pfmc2_relpath",
        "dna_pos_min", "dna_pos_max", "body_pos_min", "body_pos_max",
        "phi_start", "phi_span", "r_min_A", "r_max_A",
        "overhang_5p", "overhang_3p", "n_major_cols", "n_minor_cols",
    ]
    with idx_tsv.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
        wr.writeheader()
        wr.writerows(index_rows)

    # Compute summary stats across symmetry reps
    reps = [x for x in index_rows if x["is_sym_rep"] == 1]
    dna_spans = [float(x["dna_pos_max"]) - float(x["dna_pos_min"]) for x in reps if x["dna_pos_min"] != "ND"]
    body_spans = [float(x["body_pos_max"]) - float(x["body_pos_min"]) for x in reps if x["body_pos_min"] != "ND"]
    phi_spans = [float(x["phi_span"]) for x in reps if x["phi_span"] != "ND"]
    r_maxs = [float(x["r_max_A"]) for x in reps if x["r_max_A"] != "ND"]
    any_overhang = sum(1 for x in reps if x["overhang_5p"] or x["overhang_3p"])

    fam_summary = {}
    for fam, items in sorted(fam_fp_stats.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        d_sp = [e["dna_pos_max"] - e["dna_pos_min"] for _, _, e, _ in items if e["dna_pos_min"] is not None]
        p_sp = [e["phi_span"] for _, _, e, _ in items if e["phi_span"] is not None]
        maj_c = [sum(1 for x in cm if x != "ND" and (int(x) & 1)) for _, _, _, cm in items]
        min_c = [sum(1 for x in cm if x != "ND" and (int(x) & 2)) for _, _, _, cm in items]
        fam_summary[fam] = dict(
            n_reps=len(items),
            med_dna_span_bp=round(float(np.median(d_sp)), 2) if d_sp else None,
            med_phi_span_deg=round(float(np.median(p_sp)), 1) if p_sp else None,
            med_major_cols=round(float(np.median(maj_c)), 1),
            med_minor_cols=round(float(np.median(min_c)), 1),
        )

    audit = dict(
        elapsed_s=round(time.monotonic() - t0, 2),
        motifs_covered=dict(tier1=len(t1_covered), tier2=len(t2_covered), tier3=len(t3_covered), total=len(t1_covered) + len(t2_covered) + len(t3_covered)),
        files_emitted=dict(tier1=stats["tier1_files"], tier2=stats["tier2_files"], tier3=stats["tier3_files"], total=len(index_rows)),
        validation_errors=len(val_errs),
        validation_error_sample=list(val_errs.items())[:5],
        rep_footprint_summary=dict(
            n_reps=len(reps),
            med_dna_span_bp=round(float(np.median(dna_spans)), 2),
            med_body_span_bp=round(float(np.median(body_spans)), 2),
            med_phi_span_deg=round(float(np.median(phi_spans)), 1),
            med_r_max_A=round(float(np.median(r_maxs)), 1),
            overhang_beyond_pfm_reps=any_overhang,
            overhang_beyond_pfm_pct=round(100.0 * any_overhang / max(1, len(reps)), 1),
        ),
        family_footprint_summary=fam_summary,
    )
    (args.out / "audit_v03.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Built PFMC2 v0.3 atlas in {audit['elapsed_s']}s: {audit['files_emitted']} files across {audit['motifs_covered']} motifs; validation errors = {audit['validation_errors']}")
    print("Rep footprint summary:", json.dumps(audit["rep_footprint_summary"], indent=2))
    print("\nTop families (median DNA contact span, azimuth span, major vs minor groove cols):")
    for fam, d in list(fam_summary.items())[:14]:
        print(f"  {fam:22s}: n={d['n_reps']:3d} | dna_span={d['med_dna_span_bp']:4.1f} bp | phi_span={d['med_phi_span_deg']:5.1f} deg | major_cols={d['med_major_cols']:4.1f} | minor_cols={d['med_minor_cols']:4.1f}")


if __name__ == "__main__":
    main()
