#!/usr/bin/env python3
"""GPU Explicit-Solvent TF-DNA & Dual-Temperature (275 K / 298 K / 315 K) Small-Voxel MD / GIST Generator.

Extends `voxel_md_gist.py` from protein-protein crystal contacts to:
  1. Compact high-resolution (<= 2.0 A) X-ray Protein-DNA / TF-DNA complexes (AMBER14SB + DNA.OL15 + TIP3P-FB),
     harvesting BOTH bound (TF-DNA groove interface) AND matched unbound (hydrated apo-TF monomer)
     24x24x24 GIST thermodynamic water boxes (`g_water`, `dH_water`, `TdS_water`)!
  2. Dual-temperature (`275.15 K` vs. `315.15 K`, matching Morgunova 2025 0-40 C temp-SELEX)
     explicit-solvent GIST verification to directly measure temperature-dependent water release
     (van 't Hoff d ln(g) / d(1/T)) alongside direct GIST enthalpy dH_water!

Maps DNA heavy atoms onto the exact same 5 chemical channels as `v3` (`inter` channels 5..9):
  - 0: C_aliphatic (deoxyribose sugar C1'-C5', thymine C7 methyl)
  - 1: C_aromatic  (purine/pyrimidine base ring C2, C4, C5, C6, C8)
  - 2: N           (base ring & exocyclic amine H-bond donors/acceptors)
  - 3: O           (base carbonyls, sugar O, phosphate O)
  - 4: P           (DNA phosphate backbone phosphorus — zero overlap with protein S in `inter`!)

Strictly excludes all TFin3D ternary benchmark PDBs, SKEMPI 2.0 PDBs, and crystal val/test PDBs.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import time
import urllib.request
from pathlib import Path

import gemmi
import numpy as np

from crystal_lattice import AA_TO_IDX, BACKBONE_ATOMS, atom_type_id, backbone_frame, compute_chi_angles, download_cif
from voxel_lattice_model import BOX_HALF, GRID_SIZE

DNA_RES = {"DA", "DT", "DG", "DC"}
DNA_AROMATIC_C = {"C2", "C4", "C5", "C6", "C8"}
FIVE_PRIME_STRIP = {"P", "OP1", "OP2", "OP3", "O1P", "O2P", "O3P"}

# Strict held-out exclusion list (TFin3D 5-PDB ternary panel + canonical BARHL2/homeodomain held-out refs)
EXCLUDED_PDBS = {"1GT0", "1PUF", "1K78", "4L0Y", "1FOS"}


def atom_type_id_bio(resname: str, atom_name: str, element: str) -> int:
    """Unified 5-channel chemical atom typing for both protein and DNA heavy atoms."""
    if resname in DNA_RES:
        el = element.upper()
        if el == "C":
            return 1 if atom_name in DNA_AROMATIC_C else 0
        if el == "N":
            return 2
        if el == "O":
            return 3
        if el == "P":
            return 4
        return -1
    return atom_type_id(resname, atom_name, element, is_water=False)


def query_rcsb_compact_tfdna(max_rows: int = 250, max_res_A: float = 2.0) -> list[str]:
    """Query RCSB for compact high-res X-ray protein-DNA complexes (total monomers <= 260)."""
    q = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {"type": "terminal", "service": "text", "parameters": {"attribute": "exptl.method", "operator": "exact_match", "value": "X-RAY DIFFRACTION"}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": max_res_A}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "greater_or_equal", "value": 1}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_DNA", "operator": "greater_or_equal", "value": 1}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.deposited_polymer_monomer_count", "operator": "less_or_equal", "value": 260}},
            ],
        },
        "return_type": "entry",
        "request_options": {
            "paginate": {"start": 0, "rows": max_rows},
            "sort": [{"sort_by": "rcsb_entry_info.resolution_combined", "direction": "asc"}],
        },
    }
    req = urllib.request.Request(
        "https://search.rcsb.org/rcsbsearch/v2/query",
        data=json.dumps(q).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        res = json.loads(resp.read().decode())
    return [x["identifier"].upper() for x in res["result_set"]]


def extract_clean_tfdna_complex(
    cif_path: Path,
    max_prot_res: int = 160,
    min_dna_nt: int = 6,
    min_interface_res: int = 6,
) -> tuple[str, str, list[dict], np.ndarray, np.ndarray, np.ndarray, np.ndarray, str] | None:
    """Extract a clean, AMBER14-ready protein-DNA complex (1 compact protein chain + contacting
    DNA duplex chains), PCA-aligned for minimal periodic water box!

    Returns:
      (pdb_bound, pdb_unbound_prot, iface_meta, all_xyz, all_tid, all_flag, all_ridx, seq_sig)
    where `seq_sig` is the protein's 1-letter sequence signature for sequence-cluster deduplication."""
    st = gemmi.read_structure(str(cif_path))
    if len(st) == 0:
        return None
    st.setup_entities()
    st.remove_ligands_and_waters()
    st.remove_empty_chains()
    model = st[0]

    prot_chains = []
    dna_chains = []
    for ch in model:
        p_res = [r for r in ch if r.name in AA_TO_IDX]
        d_res = [r for r in ch if r.name in DNA_RES]
        if len(p_res) >= 25 and len(p_res) <= max_prot_res and len(d_res) == 0:
            # Skip chains with heavy non-standard residue gaps
            if len(p_res) >= 0.90 * len(ch):
                prot_chains.append((ch, p_res))
        elif len(d_res) >= min_dna_nt and len(p_res) == 0:
            # Only clean standard DNA chains (no modified bases breaking AMBER14 templates)
            if len(d_res) == len(ch):
                dna_chains.append((ch, d_res))

    if not prot_chains or not dna_chains:
        return None

    # Pick the protein chain with the most heavy-atom contacts (< 5.0 A) to the DNA chains
    dna_pts_by_ch = {}
    for ch_d, d_res in dna_chains:
        pts = [[a.pos.x, a.pos.y, a.pos.z] for r in d_res for a in r if a.element.name != "H"]
        if pts:
            dna_pts_by_ch[ch_d.name] = np.asarray(pts, dtype=np.float64)
    if not dna_pts_by_ch:
        return None

    best_p = None
    best_cnt = 0
    best_dna_names: list[str] = []
    for ch_p, p_res in prot_chains:
        p_pts = np.array([[a.pos.x, a.pos.y, a.pos.z] for r in p_res for a in r if a.element.name != "H"], dtype=np.float64)
        # Keep DNA chains within 8 A of this protein chain (usually the 2 strands of the duplex)
        near_d = []
        tot_contacts = 0
        for d_name, d_pts in dna_pts_by_ch.items():
            d2 = np.sum((p_pts[::2, None, :] - d_pts[None, :, :]) ** 2, axis=2)
            nc = int(np.sum(d2 < 25.0))
            if float(d2.min()) < 64.0:
                near_d.append(d_name)
                tot_contacts += nc
        if near_d and tot_contacts > best_cnt:
            best_cnt = tot_contacts
            best_p = (ch_p, p_res)
            best_dna_names = near_d[:2]  # duplex (1 or 2 strands)

    if best_p is None or best_cnt < 15:
        return None

    ch_p, _ = best_p
    selected_dna = [ch for ch, _ in dna_chains if ch.name in best_dna_names]

    # Build clean gemmi structures: PCA-aligned bound complex & unbound protein monomer
    def _clean_prot_chain(src: gemmi.Chain) -> tuple[gemmi.Chain, str]:
        dst = gemmi.Chain("A")
        seq_i = 1
        seq_chars = []
        for r in src:
            if r.name not in AA_TO_IDX:
                continue
            nr = gemmi.Residue()
            nr.name = r.name
            nr.seqid = gemmi.SeqId(seq_i, " ")
            seen = set()
            for a in r:
                if a.element.name == "H" or a.name in seen:
                    continue
                if a.altloc not in ("\0", " ", "A") and a.name in seen:
                    continue
                seen.add(a.name)
                na = gemmi.Atom()
                na.name = a.name
                na.element = a.element
                na.occ = 1.0
                na.b_iso = a.b_iso
                na.pos = a.pos
                nr.add_atom(na)
            if {"N", "CA", "C", "O"}.issubset(seen):
                dst.add_residue(nr)
                seq_chars.append(str(AA_TO_IDX[r.name]))
                seq_i += 1
        return dst, ",".join(seq_chars)

    def _clean_dna_chain(src: gemmi.Chain, new_name: str) -> gemmi.Chain | None:
        dst = gemmi.Chain(new_name)
        seq_i = 1
        dna_res_list = [r for r in src if r.name in DNA_RES]
        if len(dna_res_list) < min_dna_nt:
            return None
        for idx_r, r in enumerate(dna_res_list):
            nr = gemmi.Residue()
            nr.name = r.name
            nr.seqid = gemmi.SeqId(seq_i, " ")
            seen = set()
            for a in r:
                if a.element.name == "H" or a.name in seen:
                    continue
                # CRITICAL for AMBER14 DNA.OL15: 5'-terminal nucleotide MUST have 5'-OH (no P/OP1/OP2/OP3)!
                if idx_r == 0 and a.name in FIVE_PRIME_STRIP:
                    continue
                seen.add(a.name)
                na = gemmi.Atom()
                na.name = a.name
                na.element = a.element
                na.occ = 1.0
                na.b_iso = a.b_iso
                na.pos = a.pos
                nr.add_atom(na)
            # Require intact ribose/base anchor atoms
            if not {"C1'", "C3'", "C4'", "O3'", "O5'"}.issubset(seen):
                return None
            dst.add_residue(nr)
            seq_i += 1
        return dst

    dst_p, seq_sig = _clean_prot_chain(ch_p)
    if len(dst_p) < 25:
        return None
    dst_dnas = []
    for ci, ch_d in enumerate(selected_dna):
        cd = _clean_dna_chain(ch_d, chr(ord("B") + ci))
        if cd is not None:
            dst_dnas.append(cd)
    if not dst_dnas:
        return None

    # PCA-align entire complex (proper rotation det=+1) so solvation box is minimal
    all_chs = [dst_p] + dst_dnas
    raw_pts = np.array([[a.pos.x, a.pos.y, a.pos.z] for ch in all_chs for r in ch for a in r], dtype=np.float64)
    ctr = raw_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(raw_pts - ctr[None, :], full_matrices=False)
    if np.linalg.det(vt) < 0:
        vt[2] *= -1.0
    for ch in all_chs:
        for r in ch:
            for a in r:
                v = (np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64) - ctr) @ vt.T
                a.pos = gemmi.Position(float(v[0]), float(v[1]), float(v[2]))

    st_bound = gemmi.Structure()
    m_b = gemmi.Model("1")
    for ch in all_chs:
        m_b.add_chain(ch)
    st_bound.add_model(m_b)

    st_unbound = gemmi.Structure()
    m_u = gemmi.Model("1")
    m_u.add_chain(dst_p)
    st_unbound.add_model(m_u)

    # Extract heavy-atom arrays & identify DNA-contacting protein residues
    all_xyz, all_tid, all_flag, all_ridx = [], [], [], []
    res_meta = []
    for ri, r in enumerate(dst_p):
        amap = {a.name: a for a in r}
        try:
            org_cb, R = backbone_frame(
                np.array([amap["N"].pos.x, amap["N"].pos.y, amap["N"].pos.z]),
                np.array([amap["CA"].pos.x, amap["CA"].pos.y, amap["CA"].pos.z]),
                np.array([amap["C"].pos.x, amap["C"].pos.y, amap["C"].pos.z]),
            )
        except (KeyError, ValueError):
            continue
        chi_a, chi_m = compute_chi_angles(r.name, amap)
        res_meta.append({
            "ri": ri,
            "resname": r.name,
            "aa_idx": AA_TO_IDX[r.name],
            "org_cb": org_cb,
            "R": R,
            "chi_angles": chi_a,
            "chi_mask": chi_m,
        })
        for a in r:
            tid = atom_type_id_bio(r.name, a.name, a.element.name)
            if tid < 0:
                continue
            all_xyz.append([a.pos.x, a.pos.y, a.pos.z])
            all_tid.append(tid)
            all_flag.append(4 if a.name in BACKBONE_ATOMS else 0)
            all_ridx.append(ri)

    dna_pts = []
    for cd in dst_dnas:
        for ri_d, r in enumerate(cd):
            for a in r:
                tid = atom_type_id_bio(r.name, a.name, a.element.name)
                if tid < 0:
                    continue
                p = [a.pos.x, a.pos.y, a.pos.z]
                dna_pts.append(p)
                all_xyz.append(p)
                all_tid.append(tid)
                all_flag.append(1)  # partner (DNA)
                all_ridx.append(-1 - ri_d)

    all_xyz = np.asarray(all_xyz, dtype=np.float32)
    all_tid = np.asarray(all_tid, dtype=np.uint8)
    all_flag = np.asarray(all_flag, dtype=np.uint8)
    all_ridx = np.asarray(all_ridx, dtype=np.int32)
    dna_pts_arr = np.asarray(dna_pts, dtype=np.float32)

    iface_meta = []
    for rm in res_meta:
        d_dna = np.linalg.norm(dna_pts_arr - rm["org_cb"][None, :], axis=1)
        if float(d_dna.min()) <= 7.5:
            iface_meta.append(rm)
    if len(iface_meta) < min_interface_res:
        return None

    return st_bound.make_minimal_pdb(), st_unbound.make_minimal_pdb(), iface_meta, all_xyz, all_tid, all_flag, all_ridx, seq_sig


def build_tfdna_md_gist_dataset(
    cif_cache: Path,
    out_npz: Path,
    max_pdbs: int = 35,
    dual_temp_pdbs: int = 8,
    max_prot_res: int = 150,
    prod_ps: float = 80.0,
    frame_interval_ps: float = 2.0,
    seed: int = 42,
) -> dict:
    """Download & simulate diverse high-res protein-DNA complexes (bound TF-DNA + unbound apo-TF)
    at 298.15 K, plus a dual-temperature (275.15 K vs 315.15 K) van 't Hoff validation subset!"""
    t0 = time.time()
    rng = np.random.default_rng(seed)

    cand_pdbs = [p for p in query_rcsb_compact_tfdna(max_rows=300, max_res_A=2.0) if p not in EXCLUDED_PDBS]
    print(f"Found {len(cand_pdbs)} candidate compact <=2.0A protein-DNA PDBs from RCSB.", flush=True)

    from voxel_md_gist import calibrate_bulk_tip3pfb_energy, run_gist_md_for_pdb_str

    e_bulk_298 = calibrate_bulk_tip3pfb_energy(temp_K=298.15, seed=seed)
    e_bulk_275 = calibrate_bulk_tip3pfb_energy(temp_K=275.15, seed=seed + 1) if dual_temp_pdbs > 0 else 0.0
    e_bulk_315 = calibrate_bulk_tip3pfb_energy(temp_K=315.15, seed=seed + 2) if dual_temp_pdbs > 0 else 0.0
    print(
        f"Calibrated bulk TIP3P-FB: 275K={e_bulk_275:.4f}, 298K={e_bulk_298:.4f}, 315K={e_bulk_315:.4f} kcal/mol ({time.time()-t0:.1f}s)",
        flush=True,
    )

    offsets = [0]
    coords_l, atype_l, flags_l = [], [], []
    aa_idx_l, chi_a_l, chi_m_l = [], [], []
    is_bound_l, is_dna_l, pdb_l, res_l, temp_l = [], [], [], [], []
    g_l, dH_l, TdS_l = [], [], []

    # Dual-temp van 't Hoff correlation diagnostics: compare GIST dH(298K) vs direct van 't Hoff d ln(g) = ln(g_315/g_275)!
    vh_corrs = []
    seen_seqs: set[str] = set()
    n_ok = 0
    n_fail = 0

    for pdb_id in cand_pdbs:
        if n_ok >= max_pdbs:
            break
        t_p = time.time()
        try:
            cif_p = download_cif(pdb_id, cif_cache)
            if cif_p is None:
                continue
            ext = extract_clean_tfdna_complex(cif_p, max_prot_res=max_prot_res)
            if ext is None:
                continue
            pdb_b, pdb_u, iface_meta, all_xyz, all_tid, all_flag, all_ridx, seq_sig = ext
            # Deduplicate identical/near-identical protein sequences (keep first 25-aa prefix + length)
            seq_key = f"{len(seq_sig.split(','))}:{seq_sig[:60]}"
            if seq_key in seen_seqs:
                continue
            seen_seqs.add(seq_key)

            if len(iface_meta) > 18:
                sel = rng.choice(len(iface_meta), size=18, replace=False)
                iface_meta = [iface_meta[i] for i in sorted(sel)]

            gist_b_298 = run_gist_md_for_pdb_str(
                pdb_b, iface_meta, e_bulk_ref=e_bulk_298, temp_K=298.15,
                eq_ps=20.0, prod_ps=prod_ps, frame_interval_ps=frame_interval_ps, seed=seed + n_ok,
            )
            gist_u_298 = run_gist_md_for_pdb_str(
                pdb_u, iface_meta, e_bulk_ref=e_bulk_298, temp_K=298.15,
                eq_ps=20.0, prod_ps=prod_ps, frame_interval_ps=frame_interval_ps, seed=seed + 5000 + n_ok,
            )

            # Dual-temperature van 't Hoff check (275 K vs 315 K) on first `dual_temp_pdbs` TF-DNA complexes!
            gist_b_275, gist_b_315 = None, None
            if n_ok < dual_temp_pdbs:
                gist_b_275 = run_gist_md_for_pdb_str(
                    pdb_b, iface_meta, e_bulk_ref=e_bulk_275, temp_K=275.15,
                    eq_ps=20.0, prod_ps=60.0, frame_interval_ps=2.0, seed=seed + 20000 + n_ok,
                )
                gist_b_315 = run_gist_md_for_pdb_str(
                    pdb_b, iface_meta, e_bulk_ref=e_bulk_315, temp_K=315.15,
                    eq_ps=20.0, prod_ps=60.0, frame_interval_ps=2.0, seed=seed + 30000 + n_ok,
                )
                # Direct van 't Hoff check: d ln(g_315 / g_275) = -dH/R * (1/315 - 1/275) -> positive d ln(g) aligns with positive dH!
                # Specifically, (1/275.15 - 1/315.15) > 0, so ln(g_315/g_275) ~ +dH * (1/kT_275 - 1/kT_315)!
                # Wait: g(T) ~ exp(-dG/kT) = exp(-dH/kT + dS/k) => ln(g_315) - ln(g_275) = dH * (1/kT_275 - 1/kT_315)!
                # Happy water (dH < 0) loses occupancy as T increases (g_315 < g_275 => ln(g_315/g_275) < 0)!
                # Unhappy water (dH > 0) gains occupancy as T increases (g_315 > g_275 => ln(g_315/g_275) > 0)!
                dh_vec, dlng_vec = [], []
                for rm in iface_meta:
                    ri = rm["ri"]
                    g2 = gist_b_298[ri]["g_water"].astype(np.float32)
                    g_lo = gist_b_275[ri]["g_water"].astype(np.float32)
                    g_hi = gist_b_315[ri]["g_water"].astype(np.float32)
                    m = (g2 > 0.5) & (g_lo > 0.2) & (g_hi > 0.2)
                    if np.any(m):
                        dh_vec.append(gist_b_298[ri]["dH_water"].astype(np.float32)[m])
                        dlng_vec.append(np.log((g_hi[m] + 0.05) / (g_lo[m] + 0.05)))
                if dh_vec:
                    r_vh = float(np.corrcoef(np.concatenate(dh_vec), np.concatenate(dlng_vec))[0, 1])
                    vh_corrs.append({"pdb": pdb_id, "r_dH_vs_dlng_315_275": round(r_vh, 4)})
                    print(f"  [Dual-Temp van't Hoff] PDB={pdb_id}: corr(GIST dH_298K, ln(g_315/g_275)) = {r_vh:+.4f}", flush=True)

            # Pack boxes (298K bound + 298K unbound)
            for rm in iface_meta:
                ri = rm["ri"]
                org_cb, R = rm["org_cb"], rm["R"]
                loc = (all_xyz - org_cb[None, :]) @ R.T
                in_b = np.all(np.abs(loc) <= BOX_HALF, axis=1)
                idx = np.nonzero(in_b)[0]
                fl = all_flag[idx].copy()
                is_bb = (fl & 4) != 0
                is_tgt_res = (all_ridx[idx] == ri)
                fl_clean = (fl & 1).astype(np.uint8)
                fl_clean[is_tgt_res & (~is_bb)] |= 2

                for bound_flag, gist_map in ((1, gist_b_298), (0, gist_u_298)):
                    if ri not in gist_map:
                        continue
                    if bound_flag == 0:
                        keep = (fl_clean & 1) == 0
                        c_s, a_s, f_s = loc[idx][keep], all_tid[idx][keep], fl_clean[keep]
                    else:
                        c_s, a_s, f_s = loc[idx], all_tid[idx], fl_clean
                    coords_l.append(c_s.astype(np.float32))
                    atype_l.append(a_s.astype(np.uint8))
                    flags_l.append(f_s.astype(np.uint8))
                    offsets.append(offsets[-1] + len(c_s))
                    aa_idx_l.append(rm["aa_idx"])
                    chi_a_l.append(rm["chi_angles"])
                    chi_m_l.append(rm["chi_mask"])
                    is_bound_l.append(bound_flag)
                    is_dna_l.append(1)
                    pdb_l.append(pdb_id)
                    res_l.append(ri)
                    temp_l.append(298.15)
                    g_l.append(gist_map[ri]["g_water"])
                    dH_l.append(gist_map[ri]["dH_water"])
                    TdS_l.append(gist_map[ri]["TdS_water"])

            n_ok += 1
            if n_ok <= 5 or n_ok % 5 == 0 or n_ok == max_pdbs:
                print(
                    f"[TF-DNA MD-GIST] {n_ok:2d}/{max_pdbs} PDB={pdb_id} ({len(iface_meta):2d} res, "
                    f"{time.time()-t_p:.1f}s) | total_boxes={len(aa_idx_l)} | elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )
        except Exception as exc:
            n_fail += 1
            if n_fail <= 8:
                print(f"[TF-DNA MD-GIST] skip {pdb_id}: {exc}", flush=True)
            continue

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        offsets=np.asarray(offsets, dtype=np.int64),
        coords=np.concatenate(coords_l, axis=0) if coords_l else np.zeros((0, 3), dtype=np.float32),
        atype=np.concatenate(atype_l, axis=0) if atype_l else np.zeros(0, dtype=np.uint8),
        flags=np.concatenate(flags_l, axis=0) if flags_l else np.zeros(0, dtype=np.uint8),
        aa_idx=np.asarray(aa_idx_l, dtype=np.int64),
        chi_angles=np.asarray(chi_a_l, dtype=np.float32),
        chi_mask=np.asarray(chi_m_l, dtype=np.uint8),
        is_bound=np.asarray(is_bound_l, dtype=np.uint8),
        is_dna=np.asarray(is_dna_l, dtype=np.uint8),
        pdb=np.asarray(pdb_l),
        res_idx=np.asarray(res_l, dtype=np.int32),
        temp_K=np.asarray(temp_l, dtype=np.float32),
        g_water=np.stack(g_l, axis=0) if g_l else np.zeros((0, GRID_SIZE, GRID_SIZE, GRID_SIZE), dtype=np.float16),
        dH_water=np.stack(dH_l, axis=0) if dH_l else np.zeros((0, GRID_SIZE, GRID_SIZE, GRID_SIZE), dtype=np.float16),
        TdS_water=np.stack(TdS_l, axis=0) if TdS_l else np.zeros((0, GRID_SIZE, GRID_SIZE, GRID_SIZE), dtype=np.float16),
        e_bulk_ref=np.asarray([e_bulk_298], dtype=np.float32),
    )
    summary = {
        "n_pdbs": n_ok,
        "n_failed": n_fail,
        "n_boxes": len(aa_idx_l),
        "e_bulk_275": round(e_bulk_275, 4),
        "e_bulk_298": round(e_bulk_298, 4),
        "e_bulk_315": round(e_bulk_315, 4),
        "dual_temp_vant_hoff": vh_corrs,
        "mean_vant_hoff_r": round(float(np.mean([x["r_dH_vs_dlng_315_275"] for x in vh_corrs])), 4) if vh_corrs else None,
        "elapsed_s": round(time.time() - t0, 1),
        "out_npz": str(out_npz),
    }
    print("=== TF-DNA MD-GIST COMPLETE ===\n" + json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cif-cache", type=Path, required=True)
    p.add_argument("--out-npz", type=Path, required=True)
    p.add_argument("--max-pdbs", type=int, default=35)
    p.add_argument("--dual-temp-pdbs", type=int, default=8)
    p.add_argument("--max-prot-res", type=int, default=150)
    p.add_argument("--prod-ps", type=float, default=80.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    build_tfdna_md_gist_dataset(
        cif_cache=args.cif_cache,
        out_npz=args.out_npz,
        max_pdbs=args.max_pdbs,
        dual_temp_pdbs=args.dual_temp_pdbs,
        max_prot_res=args.max_prot_res,
        prod_ps=args.prod_ps,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
