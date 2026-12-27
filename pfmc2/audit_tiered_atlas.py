#!/usr/bin/env python3
"""Validate all Tier-2 and Tier-3 PFMC2 v0.2 files, audit combined Tier 1+2+3 atlas
coverage across the 401-motif (297-TF) human catalogue, and run 360-deg / groove-phase
sanity checks.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from dna_motif_vector import B_TWIST, read_pfm
from generate_pfmc2 import FORMAT_VERSION


def _is_num_or_nd(tok):
    if tok == "ND":
        return True
    try:
        v = float(tok)
        return math.isfinite(v)
    except ValueError:
        return False


def _fmt_check(tok, val, places):
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return tok == "ND"
    exp = f"{int(round(val))}" if places == 0 else f"{float(val):.{places}f}"
    return tok == exp


def validate_pfmc2_file(pf_path, expected_tier, cache_dir):
    """Validate a single Tier-2 or Tier-3 PFMC2 v0.2 file against its provenance sidecar."""
    errors = []
    pf_path = Path(pf_path)
    pref = pf_path.with_suffix("")
    prov_path = Path(str(pref) + "_provenance.json")
    if not prov_path.exists():
        return [f"{pf_path.name}: missing provenance JSON"]
    prov = json.loads(prov_path.read_text())

    lines = pf_path.read_text().splitlines()
    if len(lines) not in (23, 25, 26):
        return [f"{pf_path.name}: expected 23 (v0.2) or 25/26 (v0.3) lines, got {len(lines)}"]
    fmt_ver = lines[20].split("\t")[0] if len(lines) >= 21 else ""
    if fmt_ver == "0.3" and len(lines) not in (25, 26):
        return [f"{pf_path.name}: v0.3 requires 25 or 26 lines, got {len(lines)}"]
    if fmt_ver == "0.2" and len(lines) != 23:
        return [f"{pf_path.name}: v0.2 requires 23 lines, got {len(lines)}"]

    # Check PFM rows 1-4 against cached PFM file
    pfm_file = cache_dir / Path(prov["motif"]["filename"]).name
    if pfm_file.exists():
        exp_pfm = read_pfm(pfm_file)
        width = exp_pfm.shape[1]
        for r in range(4):
            toks = lines[r].split("\t")
            if len(toks) != width:
                errors.append(f"row {r+1}: width {len(toks)} != {width}")
            else:
                vals = np.array([float(x) for x in toks])
                if not np.allclose(vals, exp_pfm[r], rtol=1e-5, atol=1e-5):
                    errors.append(f"row {r+1}: PFM mismatch")
    else:
        width = len(lines[0].split("\t"))

    # Check contact rows 5-16
    for r in range(4, 16):
        toks = lines[r].split("\t")
        if len(toks) != width:
            errors.append(f"row {r+1}: width {len(toks)} != {width}")
            continue
        if expected_tier in (3, 4):
            if any(t != "ND" for t in toks):
                errors.append(f"row {r+1}: Tier-{expected_tier} contact row must be all ND")
        else:
            for t in toks:
                if t != "ND":
                    try:
                        iv = int(t)
                        if iv < 0:
                            errors.append(f"row {r+1}: negative contact count {t}")
                    except ValueError:
                        errors.append(f"row {r+1}: non-integer contact token {t}")

    # Row 17: geometry
    g_toks = lines[16].split("\t")
    if len(g_toks) != 4 or not all(_is_num_or_nd(t) for t in g_toks):
        errors.append(f"row 17: malformed geometry '{lines[16]}'")
    elif g_toks[0] != "ND":
        pos, phi, rad, z = (float(x) for x in g_toks)
        if not (0.0 <= phi < 360.0):
            errors.append(f"row 17: phi out of [0,360): {phi}")
        if rad < 0.0:
            errors.append(f"row 17: negative r: {rad}")
        if expected_tier == 3 and not (0.5 <= pos <= width + 0.5):
            errors.append(f"row 17: Tier-3 pos {pos} outside [0.5, {width+0.5}]")

    # Row 21: metadata
    r21 = lines[20].split("\t")
    if len(r21) != 9:
        errors.append(f"row 21: expected 9 fields, got {len(r21)}")
    else:
        if r21[0] not in ("0.2", "0.3"):
            errors.append(f"row 21: unsupported version {r21[0]}")
        if int(r21[6]) != expected_tier:
            errors.append(f"row 21: evidence_flag {r21[6]} != {expected_tier}")
        exp_com = 1 if expected_tier in (3, 4) else 0
        if int(r21[8]) != exp_com:
            errors.append(f"row 21: com_scope_flag {r21[8]} != {exp_com}")

    # Row 22 (6 numbers) & Row 23 (7 numbers)
    r22 = lines[21].split("\t")
    r23 = lines[22].split("\t")
    if len(r22) != 6 or not all(_is_num_or_nd(t) for t in r22):
        errors.append(f"row 22: expected 6 numeric/ND fields, got '{lines[21]}'")
    if len(r23) != 7 or not all(_is_num_or_nd(t) for t in r23):
        errors.append(f"row 23: expected 7 numeric/ND fields, got '{lines[22]}'")

    mf = (prov.get("fit_stats") or {}).get("motif_fit") or {}
    sf = (prov.get("fit_stats") or {}).get("struct_fit") or {}
    if len(r22) == 6:
        checks22 = [
            ("score_bits", 4),
            ("score_gap_bits", 4),
            ("empirical_p", 4),
            ("motif_start", 0),
            ("overlap_bp", 0),
            ("min_heavy_dist_A", 3),
        ]
        for idx, (k, pl) in enumerate(checks22):
            if not _fmt_check(r22[idx], mf.get(k), pl):
                errors.append(f"row 22[{idx}] ({k}): '{r22[idx]}' != prov {mf.get(k)}")
    if len(r23) == 7:
        checks23 = [
            ("resolution_A", 2),
            ("n_paired_bp", 0),
            ("axis_rms_A", 4),
            ("mean_rise_A", 4),
            ("symmetry_flag", 0),
            ("total_modes", 0),
            ("symmetry_group_size", 0),
        ]
        for idx, (k, pl) in enumerate(checks23):
            if not _fmt_check(r23[idx], sf.get(k), pl):
                errors.append(f"row 23[{idx}] ({k}): '{r23[idx]}' != prov {sf.get(k)}")

    # Row 24 (8-number cylindrical footprint envelope) & Row 25 (W-column 4-bit groove occupancy) for v0.3
    if fmt_ver == "0.3":
        r24 = lines[23].split("\t")
        r25 = lines[24].split("\t")
        if len(r24) != 8 or not all(_is_num_or_nd(t) for t in r24):
            errors.append(f"row 24: expected 8 numeric/ND fields, got '{lines[23]}'")
        else:
            if r24[0] != "ND" and r24[1] != "ND" and float(r24[0]) > float(r24[1]) + 1e-6:
                errors.append(f"row 24: dna_pos_min > dna_pos_max ({r24[0]} > {r24[1]})")
            if r24[2] != "ND" and r24[3] != "ND" and float(r24[2]) > float(r24[3]) + 1e-6:
                errors.append(f"row 24: body_pos_min > body_pos_max ({r24[2]} > {r24[3]})")
            if r24[4] != "ND" and not (0.0 <= float(r24[4]) <= 360.0):
                errors.append(f"row 24: phi_start out of [0,360]: {r24[4]}")
            if r24[5] != "ND" and not (0.0 <= float(r24[5]) <= 360.0):
                errors.append(f"row 24: phi_span out of [0,360]: {r24[5]}")
            if r24[6] != "ND" and r24[7] != "ND" and (float(r24[6]) < 0.0 or float(r24[6]) > float(r24[7]) + 1e-6):
                errors.append(f"row 24: invalid radial bounds ({r24[6]}, {r24[7]})")
            fp_prov = prov.get("footprint") or {}
            env = fp_prov.get("envelope") or {}
            if env:
                r24_keys = ("dna_pos_min", "dna_pos_max", "body_pos_min", "body_pos_max", "phi_start", "phi_span", "r_min_A", "r_max_A")
                for idx, k in enumerate(r24_keys):
                    if not _fmt_check(r24[idx], env.get(k), 2):
                        errors.append(f"row 24[{idx}] ({k}): '{r24[idx]}' != prov {env.get(k)}")
        if len(r25) != width:
            errors.append(f"row 25: width {len(r25)} != {width}")
        else:
            for t in r25:
                if t != "ND":
                    try:
                        iv = int(t)
                        if not (0 <= iv <= 15):
                            errors.append(f"row 25: bitmask out of [0,15]: {t}")
                    except ValueError:
                        errors.append(f"row 25: non-integer token {t}")
            cm = (prov.get("footprint") or {}).get("col_masks")
            if cm is not None and len(cm) == width:
                for idx, (t, exp) in enumerate(zip(r25, cm)):
                    exp_s = "ND" if exp == "ND" or exp is None else str(int(exp))
                    if t != exp_s:
                        errors.append(f"row 25[{idx}]: '{t}' != prov '{exp_s}'")
        if len(lines) == 26 and lines[25].strip() != "ND":
            r26 = lines[25].split("\t")
            if len(r26) < 2:
                errors.append(f"row 26: malformed body_sec6 '{lines[25]}'")
            else:
                try:
                    int(r26[0])
                    for tok in r26[1:]:
                        iv = int(tok)
                        if not (0 <= iv <= 63):
                            errors.append(f"row 26: 6-bit mask out of [0,63]: {tok}")
                except ValueError:
                    errors.append(f"row 26: non-integer body_sec6 token in '{lines[25]}'")

    # Tier-specific provenance checks
    if expected_tier == 2:
        if prov.get("ortholog_taxonomy_id") == 9606:
            errors.append("Tier-2 record has human taxonomy 9606")
        if (prov.get("dbd_seq_id_to_human") or 0) < 0.90:
            errors.append(f"Tier-2 dbd_seq_id {prov.get('dbd_seq_id_to_human')} < 0.90")
    elif expected_tier == 3:
        if (prov.get("dbd_seq_id") or 0) < 0.40:
            errors.append(f"Tier-3 dbd_seq_id {prov.get('dbd_seq_id')} < 0.40")
        if (prov.get("dbd_aligned_len") or 0) < 35:
            errors.append(f"Tier-3 dbd_aligned_len {prov.get('dbd_aligned_len')} < 35")
        aln_obj = prov.get("pfm_alignment") or {}
        aln_sc = aln_obj.get("score", 0.0)
        aln_gap = aln_obj.get("top_gap")
        if aln_sc < 0.65 and not (aln_gap is not None and aln_gap <= 0.03 + 1e-9 and aln_sc + aln_gap >= 0.65 - 1e-9):
            errors.append(f"Tier-3 pfm_alignment score {aln_sc} failed gate (>=0.65 or within 0.03 of top>=0.65)")
        if (prov.get("pfm_alignment_emp_p") or 1.0) > 0.05:
            errors.append("Tier-3 pfm_alignment_emp_p > 0.05")
        if lines[19].strip() != "ND\tND":
            errors.append(f"row 20: Tier-3 contact program should be ND\\tND, got '{lines[19]}'")
    elif expected_tier == 4:
        if lines[19].strip() != "ND\tND":
            errors.append(f"row 20: Tier-4 contact program should be ND\\tND, got '{lines[19]}'")
        gate = prov.get("tier4_gate") or {}
        if not gate.get("passed"):
            errors.append(f"Tier-4 gate did not pass: {gate}")
        if (gate.get("conf_true") or 0.0) < 0.90 or (gate.get("plddt_true") or 0.0) < 0.90:
            errors.append(f"Tier-4 confidence/pLDDT below 0.90: {gate}")
        if (gate.get("groove_frac") or 0.0) < 0.50:
            errors.append(f"Tier-4 groove_frac below 0.50: {gate}")

    return errors


def circular_stats(angles_deg):
    if not angles_deg:
        return dict(n=0, mean_deg=None, R=None)
    rad = np.deg2rad(angles_deg)
    c = float(np.mean(np.cos(rad)))
    s = float(np.mean(np.sin(rad)))
    mean_deg = float(np.rad2deg(np.arctan2(s, c)) % 360.0)
    R = float(np.hypot(c, s))
    return dict(n=len(angles_deg), mean_deg=round(mean_deg, 2), R=round(R, 4))


def angular_sanity(records, label):
    """Compute 360-deg coverage, circular twist slope, and per-family groove-phase stats."""
    phis = [r["phi"] for r in records]
    pos = [r["pfm_position"] for r in records]
    bins = [0] * 12
    for p in phis:
        bins[min(11, int(p // 30))] += 1

    # Circular slope optimization: maximize resultant length of phi - slope * (pos - 1)
    best_slope = None
    best_R = -1.0
    if len(records) >= 5:
        pos_arr = np.array(pos) - 1.0
        phi_arr = np.array(phis)
        for sl in np.linspace(25.0, 45.0, 401):
            ang = np.deg2rad(phi_arr - sl * pos_arr)
            R = float(np.hypot(np.mean(np.cos(ang)), np.mean(np.sin(ang))))
            if R > best_R:
                best_R = R
                best_slope = float(sl)

    by_fam = defaultdict(list)
    for r in records:
        phi_loc = (r["phi"] - B_TWIST * (r["pfm_position"] - 1.0)) % 360.0
        by_fam[r["family"]].append(phi_loc)

    fam_stats = {
        fam: circular_stats(angs)
        for fam, angs in sorted(by_fam.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    }
    return dict(
        label=label,
        n_modes=len(records),
        phi_min=round(min(phis), 2) if phis else None,
        phi_max=round(max(phis), 2) if phis else None,
        bins_30deg=bins,
        n_nonzero_bins=sum(1 for b in bins if b > 0),
        circular_slope_deg_per_bp=round(best_slope, 2) if best_slope is not None else None,
        circular_slope_R=round(best_R, 4) if best_slope is not None else None,
        family_phi_local=fam_stats,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=Path("pfmc2/catalogue_v4/manifest.tsv"))
    ap.add_argument("--tier1-run", type=Path, default=Path("pfmc2/catalogue_v4/run"))
    ap.add_argument("--tier2-dir", type=Path, default=Path("pfmc2/tiered_atlas/tier2"))
    ap.add_argument("--tier3-dir", type=Path, default=Path("pfmc2/tiered_atlas/tier3"))
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("pfmc2/tiered_atlas"))
    args = ap.parse_args()

    # 1. Validate ALL Tier-2 and Tier-3 PFMC2 v0.2 files
    t2_files = sorted(args.tier2_dir.glob("*/*.pfmc2"))
    t3_files = sorted(args.tier3_dir.glob("*/*.pfmc2"))
    t2_errs = {}
    for f in t2_files:
        e = validate_pfmc2_file(f, 2, args.cache)
        if e:
            t2_errs[str(f)] = e
    t3_errs = {}
    for f in t3_files:
        e = validate_pfmc2_file(f, 3, args.cache)
        if e:
            t3_errs[str(f)] = e
    print(f"Validation: Tier-2 {len(t2_files)-len(t2_errs)}/{len(t2_files)} OK; Tier-3 {len(t3_files)-len(t3_errs)}/{len(t3_files)} OK")
    if t2_errs:
        print("  Tier-2 errors sample:", list(t2_errs.items())[:5])
    if t3_errs:
        print("  Tier-3 errors sample:", list(t3_errs.items())[:5])

    # 2. Load Tier 1, Tier 2, Tier 3 summaries
    manifest = list(csv.DictReader(args.manifest.open(), delimiter="\t"))
    t1_by_key = {}
    t1_modes_clean = []
    for r in json.loads((args.tier1_run / "summary.json").read_text()):
        key = (r["tf"].upper(), r["motif_id"])
        fam = (r.get("family") or "NA").replace("_", " ")
        s = r.get("summary") or {}
        w = int(s.get("motif_width", 0))
        clean_modes = []
        any_mapped = False
        any_cal = False
        for st in s.get("structures") or []:
            for m in st.get("modes") or []:
                any_mapped = True
                if m.get("empirical_p") is not None and m["empirical_p"] <= 0.05:
                    any_cal = True
                if (
                    m.get("geometry_status") == "ok"
                    and m.get("empirical_p") is not None
                    and m["empirical_p"] <= 0.05
                    and m.get("phi") is not None
                    and 1.0 <= m["pfm_position"] <= w
                    and m.get("direct_base_hbonds", 0) >= 1
                ):
                    clean_modes.append((st["pdb"], m))
                    if m.get("is_symmetry_representative", True):
                        t1_modes_clean.append(dict(tf=key[0], motif_id=key[1], family=fam, pdb=st["pdb"], pfm_position=m["pfm_position"], phi=m["phi"], r=m["r"]))
        t1_by_key[key] = dict(
            retrieved=bool(s.get("structures")),
            mapped=any_mapped,
            calibrated=any_cal,
            clean_modes=clean_modes,
        )

    t2_by_key = {}
    t2_modes_clean = []
    for r in json.loads((args.tier2_dir / "tier2_summary.json").read_text()):
        key = (r["tf"].upper(), r["motif_id"])
        fam = (r.get("family") or "NA").replace("_", " ")
        w = int(r.get("motif_width", 0))
        clean_modes = []
        for st in r.get("structures") or []:
            for m in st.get("modes") or []:
                if (
                    m.get("geometry_status") == "ok"
                    and m.get("empirical_p") is not None
                    and m["empirical_p"] <= 0.05
                    and m.get("phi") is not None
                    and 1.0 <= m["pfm_position"] <= w
                    and m.get("direct_base_hbonds", 0) >= 1
                ):
                    clean_modes.append((st["pdb"], st.get("organism"), m))
                    if m.get("is_symmetry_representative", True):
                        t2_modes_clean.append(dict(tf=key[0], motif_id=key[1], family=fam, pdb=st["pdb"], pfm_position=m["pfm_position"], phi=m["phi"], r=m["r"]))
        t2_by_key[key] = dict(record=r, clean_modes=clean_modes)

    t3_by_key = {}
    t3_modes = []
    for r in json.loads((args.tier3_dir / "tier3_summary.json").read_text()):
        key = (r["tf"].upper(), r["motif_id"])
        fam = (r.get("family") or "NA").replace("_", " ")
        t3_by_key[key] = r
        if r.get("status") == "transferred":
            for m in r.get("modes") or []:
                if m.get("is_symmetry_representative", True):
                    t3_modes.append(dict(tf=key[0], motif_id=key[1], family=fam, pdb=m["template_pdb"], template_tf=m["template_tf"], pfm_position=m["pfm_position"], phi=m["phi"], r=m["r"]))

    t3_ctrl = json.loads((args.tier3_dir / "tier3_shuffled_controls.json").read_text())
    n_ctrl_fp = sum(1 for c in t3_ctrl if c.get("status") == "transferred")

    # 3. Unified per-motif table across all 401 representative motifs
    cov_rows = []
    tier_counts = Counter()
    tf_best_tier = {}
    tier_rank = {
        "tier1_human_clean": 1,
        "tier2_ortholog_clean": 2,
        "tier3_paralog_dbd": 3,
        "tier1_2_uncalibrated_or_partial": 4,
        "excluded_c2h2_zf": 5,
        "uncovered_non_c2h2": 6,
    }
    fam_totals = Counter()
    fam_by_tier = defaultdict(Counter)

    for row in manifest:
        tf = row["tf"].upper()
        mid = row["motif_id"]
        fam = (row.get("family") or "NA").replace("_", " ")
        key = (tf, mid)
        fam_totals[fam] += 1

        t1 = t1_by_key.get(key, {})
        t2 = t2_by_key.get(key, {})
        t3 = t3_by_key.get(key, {})

        if t1.get("clean_modes"):
            cat = "tier1_human_clean"
            ev = 1
            src = t1["clean_modes"][0][0]
            detail = f"n_clean={len(t1['clean_modes'])}"
        elif t2.get("clean_modes"):
            cat = "tier2_ortholog_clean"
            ev = 2
            pdb2, org2, m2 = t2["clean_modes"][0]
            src = pdb2
            detail = f"org={org2};id={m2.get('dbd_seq_id')};p={m2.get('empirical_p')}"
        elif t3.get("status") == "transferred":
            cat = "tier3_paralog_dbd"
            ev = 3
            src = f"{t3['template_tf']}:{t3['template_pdb']}(T{t3['template_tier']})"
            detail = f"pfm={t3['pfm_aln_score']};p={t3['pfm_emp_p']};id={t3['dbd_seq_id']};modes={t3['n_modes']}"
        elif "C2H2" in fam:
            cat = "excluded_c2h2_zf"
            ev = 0
            src = "ND"
            detail = "tier4_cofolding_needed"
        elif t1.get("mapped") or (t2.get("record") or {}).get("any_mapped"):
            cat = "tier1_2_uncalibrated_or_partial"
            ev = 0
            src = "ND"
            detail = f"t3={t3.get('status', 'none')}"
        else:
            cat = "uncovered_non_c2h2"
            ev = 0
            src = "ND"
            detail = f"t3={t3.get('status', 'none')}"

        tier_counts[cat] += 1
        fam_by_tier[fam][cat] += 1
        if tf not in tf_best_tier or tier_rank[cat] < tier_rank[tf_best_tier[tf]]:
            tf_best_tier[tf] = cat

        cov_rows.append(dict(tf=tf, motif_id=mid, family=fam, tier_category=cat, evidence_flag=ev, primary_source=src, detail=detail))

    cov_tsv = args.out / "atlas_coverage.tsv"
    with cov_tsv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["tf", "motif_id", "family", "tier_category", "evidence_flag", "primary_source", "detail"], delimiter="\t")
        w.writeheader()
        w.writerows(cov_rows)

    tf_counts = Counter(tf_best_tier.values())
    non_c2h2_motifs = [r for r in cov_rows if "C2H2" not in r["family"]]
    non_c2h2_tfs = {r["tf"] for r in non_c2h2_motifs}
    non_c2h2_covered_motifs = sum(1 for r in non_c2h2_motifs if r["evidence_flag"] in (1, 2, 3))
    non_c2h2_covered_tfs = sum(1 for tf in non_c2h2_tfs if tf_best_tier[tf] in ("tier1_human_clean", "tier2_ortholog_clean", "tier3_paralog_dbd"))

    # 4. 360-deg & groove-phase sanity checks
    ang_t1 = angular_sanity(t1_modes_clean, "tier1_human_clean_reps")
    ang_t2 = angular_sanity(t2_modes_clean, "tier2_ortholog_clean_reps")
    ang_t3 = angular_sanity(t3_modes, "tier3_paralog_dbd_reps")
    ang_all = angular_sanity(t1_modes_clean + t2_modes_clean + t3_modes, "all_tiered_clean_reps")

    summary = dict(
        validation=dict(
            tier2_files=len(t2_files),
            tier2_errors=len(t2_errs),
            tier3_files=len(t3_files),
            tier3_errors=len(t3_errs),
        ),
        motif_coverage=dict(
            total=len(cov_rows),
            by_category=dict(tier_counts),
            clean_total=tier_counts["tier1_human_clean"] + tier_counts["tier2_ortholog_clean"] + tier_counts["tier3_paralog_dbd"],
            non_c2h2_total=len(non_c2h2_motifs),
            non_c2h2_clean_covered=non_c2h2_covered_motifs,
        ),
        tf_coverage=dict(
            total=len(tf_best_tier),
            by_best_category=dict(tf_counts),
            clean_total=tf_counts["tier1_human_clean"] + tf_counts["tier2_ortholog_clean"] + tf_counts["tier3_paralog_dbd"],
            non_c2h2_total=len(non_c2h2_tfs),
            non_c2h2_clean_covered=non_c2h2_covered_tfs,
        ),
        tier3_shuffled_control=dict(
            tested_non_c2h2_motifs=len(t3_ctrl),
            false_positives=n_ctrl_fp,
            fp_rate_pct=round(100.0 * n_ctrl_fp / max(1, len(t3_ctrl)), 2),
        ),
        family_breakdown={
            fam: dict(total=fam_totals[fam], **dict(fam_by_tier[fam]))
            for fam in sorted(fam_totals, key=lambda f: (-fam_totals[f], f))
        },
        angular_sanity=dict(
            tier1=ang_t1,
            tier2=ang_t2,
            tier3=ang_t3,
            combined=ang_all,
        ),
    )
    (args.out / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== UNIFIED ATLAS COVERAGE (401 motifs / 297 TFs) ===")
    print("Motifs:", json.dumps(summary["motif_coverage"], indent=2))
    print("TFs:   ", json.dumps(summary["tf_coverage"], indent=2))
    print("Tier-3 shuffled-PFM control:", summary["tier3_shuffled_control"])
    print("\n=== ANGULAR SANITY ===")
    for k, a in summary["angular_sanity"].items():
        print(f"  {k:10s}: n={a['n_modes']:3d}, phi=[{a['phi_min']}, {a['phi_max']}], bins={a['n_nonzero_bins']}/12, slope={a['circular_slope_deg_per_bp']} deg/bp (R={a['circular_slope_R']})")
    print("\n=== TOP FAMILIES (combined phi_local) ===")
    for fam, st in list(ang_all["family_phi_local"].items())[:12]:
        print(f"  {fam:22s}: n={st['n']:3d}, mean_phi_local={st['mean_deg']:6.2f} deg, R={st['R']:.3f}")


if __name__ == "__main__":
    main()
