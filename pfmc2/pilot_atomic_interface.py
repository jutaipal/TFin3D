#!/usr/bin/env python3
"""All-atom grazing-zone side-chain repacking + experimental DNA phosphate-backbone
deformation diagnostic pilot on:
  1. 80 real experimental CAP-SELEX heterodimer motifs (63 unique TF pairs, 0 shared PDB),
  2. 7 real multi-family crystal heterodimers (independent single-TF PDBs),
  3. Classic DNA-mediated opposite-side cooperativity crystals:
     - ETS1 + RUNX1 (AML1) ternary complex (PDB: 3WU1, 4L0Y; Shiina 2015 / Shrivastava 2014),
     - FLI1 + ERG ternary complex (PDB: 31CY; Morgunova, Popov, Taipale).

Directly tests two mechanistic hypotheses:
  (H1) Grazing-zone side-chain physics (2-5 A): What fraction of CAP-SELEX motifs fall in
       backbone clash vs side-chain grazing vs non-contacting regimes, and does local
       chi1 rotamer repacking + electrostatics/hydrophobic scoring beat coarse PFMC2 v0.3?
  (H2) Opposite-side DNA-mediated phosphate movement: Extracting each TF's experimental
       3D DNA phosphate displacement (Delta-P) and minor/major groove width deformation
       (Delta-W_min, Delta-W_maj, Delta-D_PP) from single-TF crystals alone, does elastic
       deformation concordance (Delta-P1 . Delta-P2 > 0) predict DNA-mediated cooperativity
       when two TFs do not touch directly?
"""
import argparse
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser

from benchmark_capselex import _load_best_monomer_footprints, auroc_score, exact_sign_perm_pvalue
from benchmark_footprint_cooccupancy import _load_cached_chains, _reconstruct_duplex_geom
from dna_motif_vector import B_RISE, B_TWIST, unit
from footprint import _build_origin_frame, read_pfmc2_footprint
from tier3_paralogs import align_query_seq_to_template_chain
from pilot_orthologs import fetch_human_uniprot_seq

BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O", "OXT"})
POLAR_ELEMENTS = frozenset({"N", "O"})
NONPOLAR_ELEMENTS = frozenset({"C", "S"})
NO_CHI1_RES = frozenset({"GLY", "ALA", "PRO"})

# Formal/tip side-chain partial charges for screened Coulomb scoring
TIP_CHARGES = {
    ("ARG", "NH1"): 0.5, ("ARG", "NH2"): 0.5, ("ARG", "NE"): 0.2,
    ("LYS", "NZ"): 1.0,
    ("ASP", "OD1"): -0.5, ("ASP", "OD2"): -0.5,
    ("GLU", "OE1"): -0.5, ("GLU", "OE2"): -0.5,
    ("HIS", "ND1"): 0.15, ("HIS", "NE2"): 0.15,
}


def _atom_element(atom_name):
    s = atom_name.strip()
    if s and s[0].isdigit() and len(s) > 1:
        return s[1].upper()
    return s[0].upper() if s else "C"


def _resolve_mapping_and_prov(pfmc2_path, atlas_dir):
    """Locate the exact provenance JSON and template motif_mapping JSON for any Tier 1/2/3 atlas_v03 file."""
    pf = Path(pfmc2_path)
    prov_p = Path(str(pf.with_suffix("")) + "_provenance.json")
    prov = json.loads(prov_p.read_text())
    lines = pf.read_text().splitlines()
    r21 = lines[20].split("\t")
    m_chain, p_chain, prot_chain = r21[2], r21[3], r21[4]
    ev_flag = int(r21[6])

    if ev_flag == 1:
        mp = Path("catalogue_v4/run") / pf.parent.name / (pf.stem + "_motif_mapping.json")
        return prov, json.loads(mp.read_text()), None, 1
    if ev_flag == 2:
        mp = Path("tiered_atlas/tier2") / pf.parent.name / (pf.stem + "_motif_mapping.json")
        return prov, json.loads(mp.read_text()), None, 2

    # Tier 3: match exact template PDB + protein/motif chains
    tt = int(prov["template_tier"])
    tdir = Path("catalogue_v4/run") if tt == 1 else Path("tiered_atlas/tier2")
    tname = f"{prov['template_tf']}_{prov['template_motif_id']}"
    tpdb = prov["template_pdb"].upper()
    best_mp = None
    for cand in sorted((tdir / tname).glob(f"*{tpdb}*_motif_mapping.json")):
        m = json.loads(cand.read_text())
        if m.get("protein_chain") == prot_chain and m.get("motif_chain") == m_chain:
            best_mp = m
            break
    if best_mp is None:
        hits = sorted((tdir / tname).glob(f"*{tpdb}*_motif_mapping.json"))
        best_mp = json.loads(hits[0].read_text())
    q_aln = prov.get("pfm_alignment")
    if q_aln is not None:
        q_aln = dict(q_aln)
        q_aln["q_width"] = len(lines[0].split("\t"))
    return prov, best_mp, q_aln, 3


def _to_base1_local(coords, p0, ex0, ey0, ez0):
    rel = np.asarray(coords, dtype=float) - p0[None, :]
    return np.column_stack([rel @ ex0, rel @ ey0, rel @ ez0])


def extract_tf_atomic_model(pfmc2_path, atlas_dir, cache_dir, *, chain_cache=None, body_dna_cutoff_A=20.0):
    """Extract DBD heavy atoms + experimental DNA phosphates in the canonical PFM base-1 local frame."""
    if chain_cache is None:
        chain_cache = {}
    pf = Path(pfmc2_path)
    fp = read_pfmc2_footprint(pf)
    prov, mapping, q_aln, tier = _resolve_mapping_and_prov(pf, atlas_dir)
    row18_pdb = pf.read_text().splitlines()[17].split("\t")[2].strip()
    pdb = (prov.get("template_pdb") if tier == 3 else (prov.get("pdb") or prov.get("pdb_id") or row18_pdb)).upper()
    cs = mapping.get("coordinate_source", prov.get("coordinate_source", "rcsb_asu_cif"))
    ckey = (pdb, cs)
    if ckey not in chain_cache:
        chain_cache[ckey] = _load_cached_chains(cache_dir, pdb, cs)
    chains = chain_cache[ckey]
    geom = _reconstruct_duplex_geom(mapping, chains)
    bp, c1, c2, ez, t_cols = geom
    p0, ex0, ey0, ez0, z_bp, q_cols, bp_use, c1_use, c2_use = _build_origin_frame(bp, c1, c2, ez, t_cols, q_aln=q_aln)

    prot_chain = chains[mapping["asm_protein_chain"]]
    dna_m_chain = chains[mapping["asm_motif_chain"]]
    dna_p_chain = chains[mapping["asm_partner_chain"]]

    from dna_motif_vector import axial_to_pfm

    # DNA heavy atoms (for DBD <= 20 A scoping and intra-chain repacking clash guard)
    dna_coords_raw = []
    for dc in (dna_m_chain, dna_p_chain):
        for _rname, amap in dc.values():
            for _an, v in amap.items():
                if v[1] != "H":
                    dna_coords_raw.append(v[0])
    dna_coords_raw = np.asarray(dna_coords_raw, dtype=float)
    dna_local = _to_base1_local(dna_coords_raw, p0, ex0, ey0, ez0)

    # For Tier-3 paralog transfer, restrict to aligned DBD core residues just like build_v03_atlas.py
    core_keys = None
    if tier == 3 and prov.get("uniprot_accessions"):
        try:
            q_seq = fetch_human_uniprot_seq(prov["uniprot_accessions"][0], cache_dir)
            _, _, _, _, core_keys = align_query_seq_to_template_chain(q_seq, prot_chain)
        except Exception:
            core_keys = None

    # Extract DBD-scoped protein heavy atoms grouped by residue
    atom_coords = []
    atom_is_bb = []
    atom_elem = []
    atom_charge = []
    atom_res_idx = []
    atom_names = []
    residues = []

    res_items = sorted(prot_chain.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    for rkey, (rname_raw, amap) in res_items:
        if core_keys is not None and rkey not in core_keys:
            continue
        rname = (rname_raw or "").upper()
        pts = [(an, np.asarray(v[0], dtype=float), v[1]) for an, v in amap.items() if v[1] != "H"]
        if not pts:
            continue
        r_arr = np.asarray([p[1] for p in pts], dtype=float)
        # DBD scope: keep residues with at least one heavy atom <= body_dna_cutoff_A from DNA
        if body_dna_cutoff_A is not None:
            d_min = float(np.sqrt(((r_arr[:, None, :] - dna_coords_raw[None, :, :]) ** 2).sum(-1)).min())
            if d_min > body_dna_cutoff_A:
                continue
        r_idx = len(residues)
        start_a = len(atom_coords)
        ca_idx = None
        cb_idx = None
        for an, xyz, elem in pts:
            ai = len(atom_coords)
            atom_coords.append(xyz)
            atom_is_bb.append(an in BACKBONE_ATOMS)
            atom_elem.append((elem or _atom_element(an)).upper())
            atom_charge.append(float(TIP_CHARGES.get((rname, an), 0.0)))
            atom_res_idx.append(r_idx)
            atom_names.append(an)
            if an == "CA":
                ca_idx = ai
            elif an == "CB":
                cb_idx = ai
        end_a = len(atom_coords)
        sc_indices = [
            ai for ai in range(start_a, end_a)
            if (not atom_is_bb[ai]) and atom_names[ai] != "CB"
        ]
        residues.append(dict(
            res_idx=r_idx, resname=rname, ca_idx=ca_idx, cb_idx=cb_idx,
            start=start_a, end=end_a, sc_indices=sc_indices,
        ))

    coords_local = _to_base1_local(np.asarray(atom_coords, dtype=float), p0, ex0, ey0, ez0)

    # Extract ALL experimental DNA phosphate (P) atoms in BOTH PFM-base-1 frame AND local bp-j frame (bend-free!),
    # plus record which fwd/rev phosphates are directly contacted by the protein (<= 5.5 A) for opposite-strand clamping!
    strand_flip = q_aln is not None and q_aln["strand"] == "-"
    fwd_chain = dna_p_chain if strand_flip else dna_m_chain
    rev_chain = dna_m_chain if strand_flip else dna_p_chain
    prot_raw = np.asarray(atom_coords, dtype=float)

    # Map paired bp frames by integer motif column j (using bp_use, c1_use, c2_use, ez0 from _build_origin_frame)
    bp_frame_by_j = {}
    for k_idx, qc in enumerate(q_cols):
        j = int(round(float(qc)))
        if abs(float(qc) - j) <= 0.45:
            # Local helical tangent at bp k_idx (immune to global DNA bending!)
            if 0 < k_idx < len(bp_use) - 1:
                ez_loc = unit(bp_use[k_idx + 1] - bp_use[k_idx - 1])
            elif k_idx + 1 < len(bp_use):
                ez_loc = unit(bp_use[k_idx + 1] - bp_use[k_idx])
            elif k_idx > 0:
                ez_loc = unit(bp_use[k_idx] - bp_use[k_idx - 1])
            else:
                ez_loc = ez0
            v_c1 = c2_use[k_idx] - c1_use[k_idx]
            ex_loc = unit(v_c1 - np.dot(v_c1, ez_loc) * ez_loc)
            ey_loc = unit(np.cross(ez_loc, ex_loc))
            bp_frame_by_j[j] = (bp_use[k_idx], ex_loc, ey_loc, ez_loc)

    p_fwd_by_j, p_rev_by_j = {}, {}
    p_fwd_loc_by_j, p_rev_loc_by_j = {}, {}
    p_fwd_contact_j, p_rev_contact_j = set(), set()

    for is_fwd, ch, dst_cyl, dst_loc, dst_ct in (
        (True, fwd_chain, p_fwd_by_j, p_fwd_loc_by_j, p_fwd_contact_j),
        (False, rev_chain, p_rev_by_j, p_rev_loc_by_j, p_rev_contact_j),
    ):
        for _rkey, (_rn, amap) in ch.items():
            if "P" not in amap:
                continue
            p_xyz = np.asarray(amap["P"][0], dtype=float)
            loc = _to_base1_local([p_xyz], p0, ex0, ey0, ez0)[0]
            anchor_xyz = np.asarray(amap["C1'"][0], dtype=float) if "C1'" in amap else p_xyz
            z_anc = float(np.dot(anchor_xyz - p0, ez0))
            col = float(axial_to_pfm(z_anc, z_bp, q_cols))
            j = int(round(col))
            if abs(col - j) <= 0.45 and -4 <= j <= int(fp["width"]) + 5:
                dst_cyl[j] = loc
                if j in bp_frame_by_j:
                    oj, exj, eyj, ezj = bp_frame_by_j[j]
                    relj = p_xyz - oj
                    dst_loc[j] = np.array([float(np.dot(relj, exj)), float(np.dot(relj, eyj)), float(np.dot(relj, ezj))])
                if len(prot_raw) and float(np.linalg.norm(prot_raw - p_xyz[None, :], axis=1).min()) <= 5.5:
                    dst_ct.add(j)

    return dict(
        width=int(fp["width"]),
        pdb=pdb,
        tier=tier,
        coords_local=coords_local,
        dna_local=dna_local,
        is_bb=np.asarray(atom_is_bb, dtype=bool),
        elem=atom_elem,
        charge=np.asarray(atom_charge, dtype=float),
        res_idx=np.asarray(atom_res_idx, dtype=int),
        residues=residues,
        p_fwd_by_j=p_fwd_by_j,
        p_rev_by_j=p_rev_by_j,
        p_fwd_loc_by_j=p_fwd_loc_by_j,
        p_rev_loc_by_j=p_rev_loc_by_j,
        p_fwd_contact_j=p_fwd_contact_j,
        p_rev_contact_j=p_rev_contact_j,
        com_local=coords_local.mean(axis=0),
    )


def compute_empirical_bdna_phosphate_ref(tf_models):
    """Compute empirical median ideal B-DNA phosphate positions in bp-j local helical frame & groove widths."""
    fwd_bp1, rev_bp1 = [], []
    fwd_loc_all, rev_loc_all = [], []
    w_min_vals, w_maj_vals, d_pp_vals = [], [], []
    for m in tf_models.values():
        pf, pr = m["p_fwd_by_j"], m["p_rev_by_j"]
        for j, xyz in pf.items():
            th = -math.radians((j - 1) * B_TWIST)
            c, s = math.cos(th), math.sin(th)
            x1 = xyz[0] * c - xyz[1] * s
            y1 = xyz[0] * s + xyz[1] * c
            z1 = xyz[2] - (j - 1) * B_RISE
            if 5.0 < math.hypot(x1, y1) < 14.0 and abs(z1) < 5.0:
                fwd_bp1.append([x1, y1, z1])
        for j, xyz in pr.items():
            th = -math.radians((j - 1) * B_TWIST)
            c, s = math.cos(th), math.sin(th)
            x1 = xyz[0] * c - xyz[1] * s
            y1 = xyz[0] * s + xyz[1] * c
            z1 = xyz[2] - (j - 1) * B_RISE
            if 5.0 < math.hypot(x1, y1) < 14.0 and abs(z1) < 5.0:
                rev_bp1.append([x1, y1, z1])
        for v in m["p_fwd_loc_by_j"].values():
            if 5.0 < math.hypot(v[0], v[1]) < 14.0 and abs(v[2]) < 5.0:
                fwd_loc_all.append(v)
        for v in m["p_rev_loc_by_j"].values():
            if 5.0 < math.hypot(v[0], v[1]) < 14.0 and abs(v[2]) < 5.0:
                rev_loc_all.append(v)
        for j in pf:
            if (j - 3) in pr:
                w_min_vals.append(float(np.linalg.norm(pf[j] - pr[j - 3])))
            if (j + 4) in pr:
                w_maj_vals.append(float(np.linalg.norm(pf[j] - pr[j + 4])))
            if j in pr:
                d_pp_vals.append(float(np.linalg.norm(pf[j] - pr[j])))
    return dict(
        p_fwd_ideal=np.median(np.asarray(fwd_bp1, dtype=float), axis=0),
        p_rev_ideal=np.median(np.asarray(rev_bp1, dtype=float), axis=0),
        p_fwd_loc_ideal=np.median(np.asarray(fwd_loc_all, dtype=float), axis=0),
        p_rev_loc_ideal=np.median(np.asarray(rev_loc_all, dtype=float), axis=0),
        w_min_ideal=float(np.median(w_min_vals)),
        w_maj_ideal=float(np.median(w_maj_vals)),
        d_pp_ideal=float(np.median(d_pp_vals)),
        n_bp_samples=len(fwd_bp1),
    )


def attach_phosphate_deformations(tf_model, bdna_ref):
    """Attach bend-free local bp-frame phosphate shifts + invariant groove/diameter deformations."""
    pf, pr = tf_model["p_fwd_by_j"], tf_model["p_rev_by_j"]
    p_fl_ref = bdna_ref["p_fwd_loc_ideal"]
    p_rl_ref = bdna_ref["p_rev_loc_ideal"]

    # Local bp-j frame phosphate shifts (immune to global DNA bend / crystal axis tilt!)
    dp_fwd = {}
    dp_rev = {}
    for j, v in tf_model["p_fwd_loc_by_j"].items():
        d = v - p_fl_ref
        if np.linalg.norm(d) < 4.5:
            # Rotate local bp-j shift into PFM base-1 frame so _transform_vec_to_bdna maps it cleanly
            th = math.radians((j - 1) * B_TWIST)
            c, s = math.cos(th), math.sin(th)
            dp_fwd[j] = np.array([d[0] * c - d[1] * s, d[0] * s + d[1] * c, d[2]])
    for j, v in tf_model["p_rev_loc_by_j"].items():
        d = v - p_rl_ref
        if np.linalg.norm(d) < 4.5:
            th = math.radians((j - 1) * B_TWIST)
            c, s = math.cos(th), math.sin(th)
            dp_rev[j] = np.array([d[0] * c - d[1] * s, d[0] * s + d[1] * c, d[2]])

    dw_min, dw_maj, dd_pp = {}, {}, {}
    for j in pf:
        if (j - 3) in pr:
            dw_min[j] = float(np.linalg.norm(pf[j] - pr[j - 3])) - bdna_ref["w_min_ideal"]
        if (j + 4) in pr:
            dw_maj[j] = float(np.linalg.norm(pf[j] - pr[j + 4])) - bdna_ref["w_maj_ideal"]
        if j in pr:
            dd_pp[j] = float(np.linalg.norm(pf[j] - pr[j])) - bdna_ref["d_pp_ideal"]

    tf_model["dp_fwd"] = dp_fwd
    tf_model["dp_rev"] = dp_rev
    tf_model["dw_min"] = dw_min
    tf_model["dw_maj"] = dw_maj
    tf_model["dd_pp"] = dd_pp


def _transform_points_to_bdna(pts, width, g_start, strand):
    """Proper SO(3) rigid-body transform from PFM base-1 frame to shared ideal B-DNA frame."""
    pts = np.asarray(pts, dtype=float)
    if strand == "+":
        th = math.radians((float(g_start) - 1.0) * B_TWIST)
        c, s = math.cos(th), math.sin(th)
        X = pts[:, 0] * c - pts[:, 1] * s
        Y = pts[:, 0] * s + pts[:, 1] * c
        Z = (float(g_start) - 1.0) * B_RISE + pts[:, 2]
        return np.column_stack([X, Y, Z])
    # Strand '-': proper dyad rotation matching footprint.py phi_genome = 180 - phi_PFM + (g0 + W - 2)*B_TWIST
    g_anchor = float(g_start) + float(width) - 2.0
    th = math.radians(g_anchor * B_TWIST)
    c, s = math.cos(th), math.sin(th)
    X = -pts[:, 0] * c - pts[:, 1] * s
    Y = -pts[:, 0] * s + pts[:, 1] * c
    Z = g_anchor * B_RISE - pts[:, 2]
    return np.column_stack([X, Y, Z])


def _transform_vec_to_bdna(vec, width, g_start, strand):
    """Rotate a 3D displacement vector (no translation) into shared ideal B-DNA frame."""
    v = np.asarray(vec, dtype=float)
    if strand == "+":
        th = math.radians((float(g_start) - 1.0) * B_TWIST)
        c, s = math.cos(th), math.sin(th)
        return np.array([v[0] * c - v[1] * s, v[0] * s + v[1] * c, v[2]])
    th = math.radians((float(g_start) + float(width) - 2.0) * B_TWIST)
    c, s = math.cos(th), math.sin(th)
    return np.array([-v[0] * c - v[1] * s, -v[0] * s + v[1] * c, -v[2]])


def place_tf_on_bdna(tf_model, g_start, strand):
    coords = _transform_points_to_bdna(tf_model["coords_local"], tf_model["width"], g_start, strand)
    dna = _transform_points_to_bdna(tf_model["dna_local"], tf_model["width"], g_start, strand)
    com = _transform_points_to_bdna(tf_model["com_local"][None, :], tf_model["width"], g_start, strand)[0]
    return dict(
        coords=coords,
        dna=dna,
        com=com,
        is_bb=tf_model["is_bb"],
        elem=tf_model["elem"],
        charge=tf_model["charge"],
        res_idx=tf_model["res_idx"],
        residues=tf_model["residues"],
        g_start=float(g_start),
        strand=strand,
        width=tf_model["width"],
    )


def _rodrigues_rotate(pts, origin, axis_unit, angle_rad):
    """Rotate points around an axis through origin by angle_rad."""
    v = pts - origin[None, :]
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    k = axis_unit
    cross = np.cross(k[None, :], v)
    dot = (v @ k)[:, None]
    return origin[None, :] + v * c + cross * s + k[None, :] * dot * (1.0 - c)


def _pair_energy_terms(c1, bb1, el1, q1, c2, bb2, el2, q2):
    """Compute decomposed atomic interface energy terms between two placed DBDs."""
    diff = c1[:, None, :] - c2[None, :, :]
    d2 = (diff * diff).sum(axis=-1)
    d = np.sqrt(np.maximum(d2, 1e-12))

    min_heavy = float(d.min())
    bb_mask = np.outer(bb1, bb2)
    min_bb = float(d[bb_mask].min()) if np.any(bb_mask) else 99.0

    # Soft-core steric clash (cutoff 3.2 A, normalized by 0.8 A)
    ov = np.maximum(0.0, (3.2 - d) / 0.8)
    ov2 = ov * ov
    e_bb_clash = float(ov2[bb_mask].sum())
    e_sc_clash = float(ov2[~bb_mask].sum())
    e_clash = e_bb_clash + e_sc_clash

    # Screened Coulomb electrostatics (negative = attractive salt bridge, positive = repulsion)
    i_q = np.nonzero(np.abs(q1) > 1e-6)[0]
    j_q = np.nonzero(np.abs(q2) > 1e-6)[0]
    e_elec = 0.0
    if len(i_q) and len(j_q):
        dq = d[np.ix_(i_q, j_q)]
        qq = np.outer(q1[i_q], q2[j_q])
        mask_e = dq < 12.0
        if np.any(mask_e):
            dm = dq[mask_e]
            e_elec = float((qq[mask_e] * np.exp(-dm / 8.0) / (dm + 1.5)).sum())

    # Hydrophobic packing (C/S-C/S in 3.4..5.0 A) & polar H-bond contacts (N/O-N/O in 2.6..3.6 A)
    np1 = np.array([e in NONPOLAR_ELEMENTS for e in el1], dtype=bool)
    np2 = np.array([e in NONPOLAR_ELEMENTS for e in el2], dtype=bool)
    po1 = np.array([e in POLAR_ELEMENTS for e in el1], dtype=bool)
    po2 = np.array([e in POLAR_ELEMENTS for e in el2], dtype=bool)

    m_hp = np.outer(np1, np2) & (d >= 3.4) & (d <= 5.0)
    m_hb = np.outer(po1, po2) & (d >= 2.6) & (d <= 3.6)
    n_hp = int(m_hp.sum())
    n_hb = int(m_hb.sum())
    e_hphob = -0.15 * n_hp
    e_hbond = -0.40 * n_hb

    return dict(
        min_heavy=min_heavy,
        min_bb=min_bb,
        e_bb_clash=e_bb_clash,
        e_sc_clash=e_sc_clash,
        e_clash=e_clash,
        e_elec=e_elec,
        e_hphob=e_hphob,
        e_hbond=e_hbond,
        n_hp=n_hp,
        n_hb=n_hb,
    )


def repack_interface_sidechains(p1, p2, *, interface_cutoff=5.0, n_angles=12, n_sweeps=2):
    """Fast local chi1 side-chain rotamer repacking for interfacial residues guarding intra-protein & DNA clashes."""
    c1 = p1["coords"].copy()
    c2 = p2["coords"].copy()
    angles = [2.0 * math.pi * k / n_angles for k in range(n_angles)]
    n_repacked = 0

    for _sweep in range(n_sweeps):
        for side in (0, 1):
            me = p1 if side == 0 else p2
            other = p2 if side == 0 else p1
            cm = c1 if side == 0 else c2
            co = c2 if side == 0 else c1
            qm = me["charge"]
            qo = other["charge"]
            dna_m = me["dna"]

            # Pre-filter interfacial residues whose heavy atoms come within interface_cutoff of partner
            d_all = np.sqrt(((cm[:, None, :] - co[None, :, :]) ** 2).sum(axis=-1))
            min_to_other = d_all.min(axis=1)

            for r in me["residues"]:
                if r["resname"] in NO_CHI1_RES or r["ca_idx"] is None or r["cb_idx"] is None or not r["sc_indices"]:
                    continue
                sc_idx = r["sc_indices"]
                if float(min_to_other[sc_idx].min()) > interface_cutoff:
                    continue

                ca = cm[r["ca_idx"]]
                cb = cm[r["cb_idx"]]
                axis = unit(cb - ca)
                orig_sc = cm[sc_idx].copy()

                # Intra-chain neighbors (exclude own residue) + DNA atoms within 10 A of CB
                own_mask = me["res_idx"] != r["res_idx"]
                intra_cand = cm[own_mask]
                intra_near = intra_cand[np.linalg.norm(intra_cand - cb[None, :], axis=1) < 10.0]
                dna_near = dna_m[np.linalg.norm(dna_m - cb[None, :], axis=1) < 10.0]
                other_mask = np.linalg.norm(co - cb[None, :], axis=1) < 12.0
                other_near = co[other_mask]
                qo_near = qo[other_mask]
                q_sc = qm[sc_idx]

                best_e = None
                best_pts = orig_sc
                best_ang = 0.0
                for ang in angles:
                    cand = orig_sc if ang == 0.0 else _rodrigues_rotate(orig_sc, cb, axis, ang)
                    # Inter-chain steric clash
                    do = np.sqrt(np.maximum(((cand[:, None, :] - other_near[None, :, :]) ** 2).sum(-1), 1e-12))
                    e_inter = float((np.maximum(0.0, (3.2 - do) / 0.8) ** 2).sum())
                    # Intra-chain & DNA clash guard (cutoff 2.7 A so side chain cannot fold into core/DNA)
                    e_intra = 0.0
                    if len(intra_near):
                        di = np.sqrt(np.maximum(((cand[:, None, :] - intra_near[None, :, :]) ** 2).sum(-1), 1e-12))
                        e_intra += float((np.maximum(0.0, (2.7 - di) / 0.6) ** 2).sum())
                    if len(dna_near):
                        dd = np.sqrt(np.maximum(((cand[:, None, :] - dna_near[None, :, :]) ** 2).sum(-1), 1e-12))
                        e_intra += float((np.maximum(0.0, (2.7 - dd) / 0.6) ** 2).sum())
                    # Mild screened electrostatics + rotamer prior favoring native chi1 (0.05 penalty if moved)
                    e_el = 0.0
                    if np.any(np.abs(q_sc) > 1e-6) and np.any(np.abs(qo_near) > 1e-6):
                        qq = np.outer(q_sc, qo_near)
                        e_el = float((qq * np.exp(-do / 8.0) / (do + 1.5)).sum())
                    e_tot = e_inter + 1.5 * e_intra + 0.5 * e_el + (0.0 if ang == 0.0 else 0.05)
                    if best_e is None or e_tot < best_e:
                        best_e = e_tot
                        best_pts = cand
                        best_ang = ang
                if best_ang != 0.0:
                    cm[sc_idx] = best_pts
                    n_repacked += 1
    return c1, c2, n_repacked


def score_atomic_interface(p1, p2, *, do_repack=True):
    """Score rigid and side-chain-repacked all-atom interface physics + contact regime."""
    ca1 = np.array([p1["coords"][r["ca_idx"]] for r in p1["residues"] if r["ca_idx"] is not None], dtype=float)
    ca2 = np.array([p2["coords"][r["ca_idx"]] for r in p2["residues"] if r["ca_idx"] is not None], dtype=float)
    min_ca = float(np.sqrt(((ca1[:, None, :] - ca2[None, :, :]) ** 2).sum(-1)).min())

    # Helical azimuthal separation around DNA axis (0 = same side, 180 = exact opposite side)
    phi1 = math.degrees(math.atan2(p1["com"][1], p1["com"][0]))
    phi2 = math.degrees(math.atan2(p2["com"][1], p2["com"][0]))
    dphi = abs((phi1 - phi2 + 180.0) % 360.0 - 180.0)

    rig = _pair_energy_terms(
        p1["coords"], p1["is_bb"], p1["elem"], p1["charge"],
        p2["coords"], p2["is_bb"], p2["elem"], p2["charge"],
    )
    if min_ca < 4.5 or rig["min_bb"] < 3.5:
        regime = "backbone_clash"
    elif rig["min_heavy"] < 5.0:
        regime = "sidechain_grazing"
    else:
        regime = "non_contacting"

    if do_repack and rig["min_heavy"] < 6.0 and min_ca >= 2.5:
        c1_r, c2_r, n_rep = repack_interface_sidechains(p1, p2)
        rep = _pair_energy_terms(
            c1_r, p1["is_bb"], p1["elem"], p1["charge"],
            c2_r, p2["is_bb"], p2["elem"], p2["charge"],
        )
    else:
        rep = dict(rig)
        n_rep = 0

    relief = (rig["e_sc_clash"] - rep["e_sc_clash"]) / max(1e-6, rig["e_sc_clash"]) if rig["e_sc_clash"] > 1e-3 else 0.0
    # Composite atomic compatibility score (higher = more compatible / favorable)
    s_rigid_clash = -rig["e_clash"]
    s_repack_clash = -rep["e_clash"]
    s_repack_clash_elec = -(rep["e_clash"] + 2.0 * rep["e_elec"])
    s_repack_phys = -(rep["e_clash"] + 1.5 * rep["e_elec"] + rep["e_hphob"] + rep["e_hbond"])
    s_chem_only = -(1.5 * rep["e_elec"] + rep["e_hphob"] + rep["e_hbond"])

    return dict(
        regime=regime,
        min_ca=round(min_ca, 3),
        min_bb=round(rig["min_bb"], 3),
        min_heavy_rigid=round(rig["min_heavy"], 3),
        min_heavy_repack=round(rep["min_heavy"], 3),
        delta_phi_deg=round(dphi, 1),
        opposite_side=bool(dphi >= 90.0),
        e_bb_clash=round(rig["e_bb_clash"], 3),
        e_sc_clash_rigid=round(rig["e_sc_clash"], 3),
        e_sc_clash_repack=round(rep["e_sc_clash"], 3),
        clash_relief_frac=round(relief, 3),
        n_repacked_res=int(n_rep),
        e_elec_repack=round(rep["e_elec"], 4),
        e_hphob_repack=round(rep["e_hphob"], 4),
        e_hbond_repack=round(rep["e_hbond"], 4),
        s_rigid_clash=round(s_rigid_clash, 4),
        s_repack_clash=round(s_repack_clash, 4),
        s_repack_clash_elec=round(s_repack_clash_elec, 4),
        s_repack_phys=round(s_repack_phys, 4),
        s_chem_only=round(s_chem_only, 4),
    )


def _map_deformations_to_genome(tf_model, g_start, strand):
    """Map experimental 3D phosphate shift vectors, groove widths & strand-specific P contacts to genome."""
    w = tf_model["width"]
    g0 = float(g_start)
    dp_gen_plus = {}
    dp_gen_minus = {}

    for j, dvec in tf_model["dp_fwd"].items():
        v_g = _transform_vec_to_bdna(dvec, w, g0, strand)
        if strand == "+":
            jg = int(round(g0 + (j - 1)))
            dp_gen_plus[jg] = v_g
        else:
            jg = int(round(g0 + w - j))
            dp_gen_minus[jg] = v_g
    for j, dvec in tf_model["dp_rev"].items():
        v_g = _transform_vec_to_bdna(dvec, w, g0, strand)
        if strand == "+":
            jg = int(round(g0 + (j - 1)))
            dp_gen_minus[jg] = v_g
        else:
            jg = int(round(g0 + w - j))
            dp_gen_plus[jg] = v_g

    dw_min_g, dw_maj_g, dd_pp_g = {}, {}, {}
    for src, dst in ((tf_model["dw_min"], dw_min_g), (tf_model["dw_maj"], dw_maj_g), (tf_model["dd_pp"], dd_pp_g)):
        for j, val in src.items():
            jg = int(round(g0 + (j - 1))) if strand == "+" else int(round(g0 + w - j))
            dst[jg] = float(val)

    # Strand-specific protein-phosphate contact sets on genome '+' and '-' strands
    ct_plus, ct_minus = set(), set()
    for j in tf_model.get("p_fwd_contact_j", ()):
        if strand == "+":
            ct_plus.add(int(round(g0 + (j - 1))))
        else:
            ct_minus.add(int(round(g0 + w - j)))
    for j in tf_model.get("p_rev_contact_j", ()):
        if strand == "+":
            ct_minus.add(int(round(g0 + (j - 1))))
        else:
            ct_plus.add(int(round(g0 + w - j)))

    return dp_gen_plus, dp_gen_minus, dw_min_g, dw_maj_g, dd_pp_g, ct_plus, ct_minus


def score_phosphate_concordance(tf1, g1, s1, tf2, g2, s2):
    """Score bend-free local DNA phosphate shift concordance, groove concordance & opposite-strand P clamping."""
    p1p, p1m, wm1, wM1, dpp1, c1p, c1m = _map_deformations_to_genome(tf1, g1, s1)
    p2p, p2m, wm2, wM2, dpp2, c2p, c2m = _map_deformations_to_genome(tf2, g2, s2)

    dot_sum = 0.0
    n1_sq, n2_sq = 0.0, 0.0
    n_shared_p = 0
    for d1, d2 in ((p1p, p2p), (p1m, p2m)):
        for jg in set(d1.keys()) & set(d2.keys()):
            v1, v2 = d1[jg], d2[jg]
            dot_sum += float(np.dot(v1, v2))
            n1_sq += float(np.dot(v1, v1))
            n2_sq += float(np.dot(v2, v2))
            n_shared_p += 1
    cos_sim = dot_sum / math.sqrt(n1_sq * n2_sq) if (n1_sq > 1e-9 and n2_sq > 1e-9) else 0.0

    # Groove-width & opposite-strand phosphate diameter concordance (rigid-body invariant!)
    g_dot = 0.0
    n_grv = 0
    for a, b in ((wm1, wm2), (wM1, wM2)):
        for jg in set(a.keys()) & set(b.keys()):
            g_dot += a[jg] * b[jg]
            n_grv += 1
    dpp_dot = sum(dpp1[jg] * dpp2[jg] for jg in set(dpp1.keys()) & set(dpp2.keys()))

    # Opposite-strand phosphate clamping (3WU1 / 31CY motif: TF1 grips '+' P while TF2 grips '-' P at same bp!)
    opp_bb = len(c1p & c2m) + len(c1m & c2p)
    same_bb = len(c1p & c2p) + len(c1m & c2m)

    return dict(
        n_shared_phosphates=int(n_shared_p),
        s_phos_dot=round(dot_sum, 4),
        s_phos_cos=round(cos_sim, 4),
        s_groove_dot=round(g_dot, 4),
        s_dpp_dot=round(dpp_dot, 4),
        n_shared_grooves=int(n_grv),
        opp_bb_clamp=int(opp_bb),
        same_bb_ov=int(same_bb),
        s_bb_net=float(opp_bb - same_bb),
    )


def analyze_classic_crystal_case(cif_path, name, chain_a, chain_b, dna_c1, dna_c2, tf_model_a, g_a, s_a, tf_model_b, g_b, s_b):
    """Compare true crystal (e.g. 3WU1 ETS1+RUNX1 or 31CY FLI1+ERG) against independent single-TF models."""
    parser = MMCIFParser(QUIET=True)
    st = parser.get_structure(name, str(cif_path))
    model = next(st.get_models())
    ca_a = np.array([r["CA"].coord for r in model[chain_a] if r.id[0] == " " and "CA" in r])
    ca_b = np.array([r["CA"].coord for r in model[chain_b] if r.id[0] == " " and "CA" in r])
    ha_a = np.array([a.coord for r in model[chain_a] if r.id[0] == " " for a in r if a.element != "H"])
    ha_b = np.array([a.coord for r in model[chain_b] if r.id[0] == " " for a in r if a.element != "H"])
    true_min_ca = float(np.sqrt(((ca_a[:, None, :] - ca_b[None, :, :]) ** 2).sum(-1)).min())
    true_min_heavy = float(np.sqrt(((ha_a[:, None, :] - ha_b[None, :, :]) ** 2).sum(-1)).min())

    # Evaluate independent single-TF superposition + phosphate concordance at true vs flipped orientations
    pa = place_tf_on_bdna(tf_model_a, g_a, s_a)
    pb = place_tf_on_bdna(tf_model_b, g_b, s_b)
    at_obs = score_atomic_interface(pa, pb, do_repack=True)
    ph_obs = score_phosphate_concordance(tf_model_a, g_a, s_a, tf_model_b, g_b, s_b)

    flip_phos = []
    flip_grv = []
    for fs1, fs2 in (("+", "+"), ("+", "-"), ("-", "+"), ("-", "-")):
        if (fs1, fs2) == (s_a, s_b):
            continue
        # Keep centers fixed while flipping strand
        ph_f = score_phosphate_concordance(tf_model_a, g_a, fs1, tf_model_b, g_b, fs2)
        flip_phos.append(ph_f["s_phos_dot"])
        flip_grv.append(ph_f["s_groove_dot"])

    return dict(
        name=name,
        true_crystal_min_ca=round(true_min_ca, 2),
        true_crystal_min_heavy=round(true_min_heavy, 2),
        pred_min_ca=at_obs["min_ca"],
        pred_min_heavy=at_obs["min_heavy_rigid"],
        delta_phi_deg=at_obs["delta_phi_deg"],
        opposite_side=at_obs["opposite_side"],
        regime=at_obs["regime"],
        obs_phos=ph_obs,
        flip_phos_dot_mean=round(float(np.mean(flip_phos)), 4),
        flip_groove_dot_mean=round(float(np.mean(flip_grv)), 4),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--atlas", type=Path, default=Path("atlas_v03"))
    ap.add_argument("--capselex-json", type=Path, default=Path("capselex_pilot/capselex_benchmark.json"))
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("atomic_interface_pilot"))
    args = ap.parse_args()

    t0 = time.monotonic()
    best_fps = _load_best_monomer_footprints(args.atlas, args.cache / "metadata.tsv")
    cap = json.loads(args.capselex_json.read_text())
    aligned = cap["aligned_motifs"]
    used_tfs = sorted({m["tf1"] for m in aligned} | {m["tf2"] for m in aligned})

    # Also include ETS1/ELK1/ERG/FLI1/RUNX1 for classic crystal checks if available
    extra_tfs = [t for t in ("ETS1", "ELK1", "ERG", "FLI1", "RUNX1", "RUNX2", "RUNX3") if t in best_fps]
    all_tfs = sorted(set(used_tfs) | set(extra_tfs))

    chain_cache = {}
    tf_models = {}
    for tf in all_tfs:
        fp = best_fps[tf]
        pf = args.atlas / fp["relpath"]
        tf_models[tf] = extract_tf_atomic_model(pf, args.atlas, args.cache, chain_cache=chain_cache)

    bdna_ref = compute_empirical_bdna_phosphate_ref(tf_models)
    for m in tf_models.values():
        attach_phosphate_deformations(m, bdna_ref)

    print(
        f"Loaded {len(tf_models)} TF atomic+phosphate models in {time.monotonic()-t0:.1f}s "
        f"(empirical B-DNA W_min={bdna_ref['w_min_ideal']:.2f}A, W_maj={bdna_ref['w_maj_ideal']:.2f}A, "
        f"D_PP={bdna_ref['d_pp_ideal']:.2f}A over {bdna_ref['n_bp_samples']} bp)",
        flush=True,
    )

    # ---- 1. Direct crystal inspection of classic opposite-side DNA-mediated complexes (3WU1, 31CY) ----
    def inspect_ternary_crystal_phosphates(cif_path, name, ch_a, ch_b, ch_f, ch_r):
        parser = MMCIFParser(QUIET=True)
        st = parser.get_structure(name, str(cif_path))
        m = next(st.get_models())
        ca_a = np.array([r["CA"].coord for r in m[ch_a] if r.id[0] == " " and "CA" in r])
        ca_b = np.array([r["CA"].coord for r in m[ch_b] if r.id[0] == " " and "CA" in r])
        ha_a = np.array([a.coord for r in m[ch_a] if r.id[0] == " " for a in r if a.element != "H"])
        ha_b = np.array([a.coord for r in m[ch_b] if r.id[0] == " " for a in r if a.element != "H"])
        min_ca = float(np.sqrt(((ca_a[:, None, :] - ca_b[None, :, :]) ** 2).sum(-1)).min())
        min_ha = float(np.sqrt(((ha_a[:, None, :] - ha_b[None, :, :]) ** 2).sum(-1)).min())

        rf = [r for r in m[ch_f] if r.id[0] == " " and "C1'" in r]
        rr = [r for r in m[ch_r] if r.id[0] == " " and "C1'" in r][::-1]
        pairs = []
        for a in rf:
            c1a = a["C1'"].coord
            ds = [float(np.linalg.norm(c1a - b["C1'"].coord)) for b in rr]
            j = int(np.argmin(ds))
            if ds[j] < 12.0:
                pairs.append((a, rr[j]))
        # Measure helical angle separation around DNA axis and opposite-strand phosphate clamping (<= 5.5 A)
        bps = np.array([0.5 * (a["C1'"].coord + b["C1'"].coord) for a, b in pairs])
        ez = unit(bps[-1] - bps[0])
        v_a = ha_a.mean(axis=0) - bps.mean(axis=0)
        v_b = ha_b.mean(axis=0) - bps.mean(axis=0)
        v_a_p = unit(v_a - np.dot(v_a, ez) * ez)
        v_b_p = unit(v_b - np.dot(v_b, ez) * ez)
        dphi = float(math.degrees(math.acos(np.clip(np.dot(v_a_p, v_b_p), -1.0, 1.0))))

        opp_clamp_bps, w_mins = [], []
        for k, (a, b) in enumerate(pairs):
            pf = a["P"].coord if "P" in a else None
            pr = b["P"].coord if "P" in b else None
            if k >= 3 and pf is not None and "P" in pairs[k - 3][1]:
                w_mins.append(float(np.linalg.norm(pf - pairs[k - 3][1]["P"].coord)))
            if pf is not None and pr is not None:
                da_f = float(np.linalg.norm(ha_a - pf, axis=1).min())
                db_f = float(np.linalg.norm(ha_b - pf, axis=1).min())
                da_r = float(np.linalg.norm(ha_a - pr, axis=1).min())
                db_r = float(np.linalg.norm(ha_b - pr, axis=1).min())
                if (da_f <= 5.5 and db_r <= 5.5) or (db_f <= 5.5 and da_r <= 5.5):
                    opp_clamp_bps.append(k + 1)
        return dict(
            name=name,
            min_ca_A=round(min_ca, 2),
            min_heavy_A=round(min_ha, 2),
            delta_phi_deg=round(dphi, 1),
            opposite_side=bool(dphi >= 90.0),
            n_opp_strand_p_clamp_bp=len(opp_clamp_bps),
            opp_clamp_bps=opp_clamp_bps,
            w_min_min_A=round(min(w_mins), 2) if w_mins else None,
            w_min_max_A=round(max(w_mins), 2) if w_mins else None,
        )

    crystal_cases = []
    if (args.cache / "3WU1.cif").exists():
        crystal_cases.append(inspect_ternary_crystal_phosphates(args.cache / "3WU1.cif", "3WU1_ETS1+RUNX1(AML1)", "A", "B", "C", "D"))
    if (args.cache / "31CY.cif").exists():
        crystal_cases.append(inspect_ternary_crystal_phosphates(args.cache / "31CY.cif", "31CY_FLI1+ERG(Morgunova)", "A", "D", "B", "C"))

    # ---- 2. All 80 real CAP-SELEX motifs: regime breakdown + matched-spacing orientation AUROC ----
    def _full_g_start(sub_g, full_w, cr, st):
        c_lo, c_hi = cr
        return float(sub_g - (c_lo - 1)) if st == "+" else float(sub_g - (full_w - c_hi))

    per_motif = []
    metrics = [
        "coarse_diff_c10", "rigid_clash", "repack_clash", "repack_clash_elec", "repack_phys",
        "elec_only", "comb_c10_elec", "phos_dot", "phos_cos", "groove_dot", "dpp_dot",
        "opp_bb_clamp", "bb_net", "comb_c10_elec_bb",
    ]
    paired_wins = {k: [] for k in metrics}
    all_labels = []
    all_scores = {k: [] for k in metrics}
    all_regimes_obs = []
    # Strictly orientation-invariant (unbiased!) strata
    unbiased_strata_wins = defaultdict(lambda: {k: [] for k in metrics})

    for idx, it in enumerate(aligned):
        tf1, tf2 = it["tf1"], it["tf2"]
        m1, m2 = tf_models[tf1], tf_models[tf2]
        w1, w2 = it["w1"], it["w2"]
        cr1, cr2 = it["cr1"], it["cr2"]
        sg1, sg2 = it["sub_g1"], it["sub_g2"]
        s1_obs, s2_obs = it["s1"], it["s2"]

        def _eval_config(s1, s2):
            g1 = _full_g_start(sg1, w1, cr1, s1)
            g2 = _full_g_start(sg2, w2, cr2, s2)
            p1 = place_tf_on_bdna(m1, g1, s1)
            p2 = place_tf_on_bdna(m2, g2, s2)
            at = score_atomic_interface(p1, p2, do_repack=True)
            ph = score_phosphate_concordance(m1, g1, s1, m2, g2, s2)
            return at, ph

        at_obs, ph_obs = _eval_config(s1_obs, s2_obs)
        flips = []
        for fs1, fs2 in (("+", "+"), ("+", "-"), ("-", "+"), ("-", "-")):
            if (fs1, fs2) == (s1_obs, s2_obs):
                continue
            flips.append(_eval_config(fs1, fs2))

        def _extract_scores(at, ph, c10_val):
            return dict(
                coarse_diff_c10=-float(c10_val),
                rigid_clash=at["s_rigid_clash"],
                repack_clash=at["s_repack_clash"],
                repack_clash_elec=at["s_repack_clash_elec"],
                repack_phys=at["s_repack_phys"],
                elec_only=-at["e_elec_repack"],
                comb_c10_elec=-float(c10_val) - 2.0 * at["e_elec_repack"],
                phos_dot=ph["s_phos_dot"],
                phos_cos=ph["s_phos_cos"],
                groove_dot=ph["s_groove_dot"],
                dpp_dot=ph["s_dpp_dot"],
                opp_bb_clamp=float(ph["opp_bb_clamp"]),
                bb_net=float(ph["s_bb_net"]),
                comb_c10_elec_bb=-float(c10_val) - 2.0 * at["e_elec_repack"] + 0.15 * float(ph["s_bb_net"]),
            )

        sc_obs = _extract_scores(at_obs, ph_obs, it["obs_c10"])
        sc_flips = [_extract_scores(af, pf, it["flip_c10_mean"]) for af, pf in flips]

        # Orientation-invariant strata (computed symmetrically over ALL 4 orientations -> zero selection bias!)
        all4_at = [at_obs] + [af for af, _ in flips]
        all4_ph = [ph_obs] + [pf for _, pf in flips]
        min_heavy_any4 = min(a["min_heavy_rigid"] for a in all4_at)
        min_ca_any4 = min(a["min_ca"] for a in all4_at)
        max_shared_p_any4 = max(p["n_shared_phosphates"] for p in all4_ph)

        reg = at_obs["regime"]
        all_regimes_obs.append(reg)
        all_labels.append(1)
        for k in metrics:
            all_scores[k].append(sc_obs[k])
        for sf in sc_flips:
            all_labels.append(0)
            for k in metrics:
                all_scores[k].append(sf[k])

        for k in metrics:
            fvals = [sf[k] for sf in sc_flips]
            w_rate = float(np.mean([1.0 if sc_obs[k] > fv else (0.5 if sc_obs[k] == fv else 0.0) for fv in fvals]))
            paired_wins[k].append(w_rate)
            if min_heavy_any4 < 5.0:
                unbiased_strata_wins["tight_any4(<5A)"][k].append(w_rate)
            else:
                unbiased_strata_wins["far_any4(>=5A)"][k].append(w_rate)
            if min_heavy_any4 < 5.0 and min_ca_any4 >= 3.0:
                unbiased_strata_wins["grazing_band_any4"][k].append(w_rate)
            if it["pfm_ov"] >= 2:
                unbiased_strata_wins["pfm_overlap>=2bp"][k].append(w_rate)
            if max_shared_p_any4 >= 2:
                unbiased_strata_wins["shared_P_any4>=2"][k].append(w_rate)

        per_motif.append(dict(
            motif_id=it["motif_id"],
            symbol=it["symbol"],
            fam_pair=it["fam_pair"],
            pfm_ov=it["pfm_ov"],
            min_heavy_any4=round(min_heavy_any4, 2),
            obs_atomic=at_obs,
            obs_phos=ph_obs,
            flip_min_heavy_mean=round(float(np.mean([af["min_heavy_rigid"] for af, _ in flips])), 2),
            flip_elec_mean=round(float(np.mean([af["e_elec_repack"] for af, _ in flips])), 4),
            flip_phos_dot_mean=round(float(np.mean([pf["s_phos_dot"] for _, pf in flips])), 4),
            flip_bb_net_mean=round(float(np.mean([pf["s_bb_net"] for _, pf in flips])), 2),
        ))

    regime_counts = {r: all_regimes_obs.count(r) for r in ("backbone_clash", "sidechain_grazing", "non_contacting")}
    n_opp_side = sum(1 for x in per_motif if x["obs_atomic"]["opposite_side"])
    n_shared_p = sum(1 for x in per_motif if x["obs_phos"]["n_shared_phosphates"] >= 2)
    n_opp_bb = sum(1 for x in per_motif if x["obs_phos"]["opp_bb_clamp"] >= 1)
    grazing_relief = [
        x["obs_atomic"]["clash_relief_frac"]
        for x in per_motif
        if x["obs_atomic"]["regime"] == "sidechain_grazing" and x["obs_atomic"]["e_sc_clash_rigid"] > 0.1
    ]

    overall_table = {}
    for k in metrics:
        pw = paired_wins[k]
        overall_table[k] = dict(
            within_motif_auroc=round(float(np.mean(pw)), 4),
            sign_perm_p=round(exact_sign_perm_pvalue([w - 0.5 for w in pw]), 4),
            pooled_auroc=round(float(auroc_score(all_labels, all_scores[k])), 4),
        )

    strat_cols = (
        "coarse_diff_c10", "rigid_clash", "repack_clash", "repack_clash_elec",
        "elec_only", "comb_c10_elec", "phos_dot", "groove_dot", "dpp_dot", "bb_net", "comb_c10_elec_bb",
    )
    stratified_table = {}
    for rname, d in unbiased_strata_wins.items():
        stratified_table[rname] = dict(n=len(d["coarse_diff_c10"]))
        for k in strat_cols:
            vals = d[k]
            stratified_table[rname][k] = dict(
                auroc=round(float(np.mean(vals)), 4) if vals else None,
                p=round(exact_sign_perm_pvalue([v - 0.5 for v in vals]), 4) if len(vals) >= 4 else None,
            )

    payload = dict(
        elapsed_s=round(time.monotonic() - t0, 2),
        n_motifs=len(per_motif),
        n_tfs=len(tf_models),
        bdna_ref={k: (v.tolist() if isinstance(v, np.ndarray) else round(v, 3)) for k, v in bdna_ref.items()},
        regime_counts=regime_counts,
        n_opposite_side=n_opp_side,
        n_shared_phosphates_ge2=n_shared_p,
        n_opp_bb_clamp_ge1=n_opp_bb,
        grazing_mean_clash_relief=round(float(np.mean(grazing_relief)), 3) if grazing_relief else 0.0,
        crystal_controls=crystal_cases,
        overall_orientation_benchmark=overall_table,
        unbiased_stratified_benchmark=stratified_table,
        per_motif=per_motif,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "atomic_interface_pilot.json").write_text(json.dumps(payload, indent=2) + "\n")
    _write_markdown(args.out / "results.md", payload, strat_cols)
    print("\n=== REGIME BREAKDOWN (80 CAP-SELEX motifs) ===")
    print(json.dumps(regime_counts), f"opposite_side={n_opp_side}/80, shared_P>=2={n_shared_p}/80, opp_bb_clamp>=1={n_opp_bb}/80, grazing_relief={payload['grazing_mean_clash_relief']}")
    print("\n=== CRYSTAL CONTROLS (3WU1, 31CY) ===")
    print(json.dumps(crystal_cases, indent=2))
    print("\n=== OVERALL MATCHED-SPACING ORIENTATION AUROC (1D baseline = 0.500) ===")
    for k, v in overall_table.items():
        print(f"  {k:20s}: paired_AUROC={v['within_motif_auroc']:.4f} (p={v['sign_perm_p']:.4f}) | pooled={v['pooled_auroc']:.4f}")
    print("\n=== UNBIASED ORIENTATION-INVARIANT STRATA ===")
    for rn, rv in stratified_table.items():
        row_s = " | ".join(
            f"{k}={rv[k]['auroc']:.3f}(p={rv[k]['p']})"
            for k in ("coarse_diff_c10", "repack_clash_elec", "elec_only", "comb_c10_elec", "phos_dot", "bb_net", "comb_c10_elec_bb")
            if rv[k]["auroc"] is not None
        )
        print(f"  {rn:20s} (n={rv['n']:2d}): {row_s}")


def _write_markdown(md_path, p, strat_cols):
    rc = p["regime_counts"]
    n = p["n_motifs"]
    lines = [
        "# All-Atom Grazing-Zone Interface & DNA Phosphate-Deformation Diagnostic Pilot",
        "",
        "## 1. All-Atom Physical Regime Breakdown (80 Real CAP-SELEX Motifs, 0 Shared PDB)",
        f"- **Hard backbone overlap (`min Cα–Cα < 4.5 Å` or `bb < 3.5 Å`):** `{rc['backbone_clash']}/{n}` (`{100*rc['backbone_clash']/n:.1f}%`) — requires DNA bending / domain rearrangement.",
        f"- **Side-chain grazing zone (`Cα >= 4.5 Å`, `heavy < 5.0 Å`):** `{rc['sidechain_grazing']}/{n}` (`{100*rc['sidechain_grazing']/n:.1f}%`) — local `χ1` side-chain repacking relieves **`{100*p['grazing_mean_clash_relief']:.1f}%`** of rigid side-chain steric clash energy on clashing grazing cases.",
        f"- **Non-contacting DBDs (`min heavy >= 5.0 Å`):** `{rc['non_contacting']}/{n}` (`{100*rc['non_contacting']/n:.1f}%`) — zero direct DBD–DBD atomic contact; cooperativity must be DNA-mediated (phosphate/groove deformation), long-range electrostatic, or via unobserved flexible tails.",
        f"- **Opposite-side helical placement (`90° <= Δφ <= 180°`):** **`{p['n_opposite_side']}/{n}` (`{100*p['n_opposite_side']/n:.1f}%`)**; shared overlapping experimental DNA phosphates (`>= 2`): `{p['n_shared_phosphates_ge2']}/{n}`; opposite-strand phosphate clamping (`>= 1` shared bp): `{p['n_opp_bb_clamp_ge1']}/{n}`.",
        "",
        "## 2. Classic Opposite-Side DNA-Mediated Crystal Controls (`3WU1`, `31CY`)",
        "",
        "| Crystal Complex | `min Cα` (Å) | `min heavy` (Å) | `Δφ` (°) | Opposite-Side? | Opposite-Strand P-Clamp BPs (`<= 5.5 Å`) | Minor Groove `W_min` Range (Å) |",
        "|---|---:|---:|---:|---|---:|---:|",
    ]
    for c in p["crystal_controls"]:
        lines.append(
            f"| `{c['name']}` | `{c['min_ca_A']}` | `{c['min_heavy_A']}` | `{c['delta_phi_deg']}°` | `{c['opposite_side']}` | "
            f"`{c['n_opp_strand_p_clamp_bp']}` (`bp {c['opp_clamp_bps']}`) | `{c['w_min_min_A']}–{c['w_min_max_A']}` |"
        )

    lines.extend([
        "",
        "## 3. Matched-Spacing Orientation Control Benchmark (80 CAP-SELEX Motifs, 1D Baseline = `0.500`)",
        "",
        "| Physics Score | Within-Motif Paired AUROC | Sign-Flip `p` | Pooled AUROC |",
        "|---|---:|---:|---:|",
    ])
    for k, v in p["overall_orientation_benchmark"].items():
        lines.append(f"| `{k}` | **`{v['within_motif_auroc']:.4f}`** | `{v['sign_perm_p']:.4f}` | `{v['pooled_auroc']:.4f}` |")

    lines.extend([
        "",
        "## 4. Strictly Unbiased (Orientation-Invariant) Stratified Paired AUROC",
        "",
        "| Orientation-Invariant Stratum | `n` | " + " | ".join(f"`{c}`" for c in strat_cols) + " |",
        "|---|---:|" + "|".join(["---:"] * len(strat_cols)) + "|",
    ])
    for rn, rv in p["unbiased_stratified_benchmark"].items():
        vals = " | ".join(
            f"`{rv[c]['auroc']:.3f}`" + (f" (`p={rv[c]['p']:.3f}`)" if rv[c]["p"] is not None and rv[c]["p"] <= 0.10 else "")
            for c in strat_cols
        )
        lines.append(f"| `{rn}` | {rv['n']} | {vals} |")

    lines.extend([
        "",
        "## Limitations & Mechanistic Notes",
        "- Rigid ideal B-DNA superposition ignores global DNA bending (`SOX`, `TBP`) and flexible N/C-terminal tails absent from DBD crystal structures.",
        "- Single-TF crystal local phosphate shifts (`ΔP_local`) mix protein-induced deformation with DNA sequence-intrinsic shape and crystal packing forces from different oligonucleotides; by contrast, strand-specific backbone clamping (`opp_bb_clamp` / `bb_net`) and screened electrostatics (`elec_only`) are less sensitive to crystallization oligo noise.",
        "",
    ])
    md_path.write_text("\n".join(lines))


if __name__ == "__main__":
    main()

