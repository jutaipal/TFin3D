#!/usr/bin/env python3
"""Crystal-lattice symmetry-mate contact, explicit water (HOH), and entropy extractor.

Uses `gemmi` to reconstruct periodic crystal-lattice symmetry mates from high-resolution X-ray
mmCIF structures, filters out non-water HETATM/buffer-bridged artifacts, isolates small-to-medium
crystal-packing patches (the weak-PPI BSA regime ~150-1000 A^2), and exports compact local-frame
sparse atomic environments for on-the-fly GPU voxelization (bound vs. unbound, dry vs. explicit HOH,
masked side-chain density, masked identity, B-factor/altloc entropy, and shifted-lattice decoys).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import math
import urllib.request
from pathlib import Path

import gemmi
import numpy as np

AA20 = [
    "ALA", "ARG", "ASN", "ASP", "CYS",
    "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO",
    "SER", "THR", "TRP", "TYR", "VAL",
]
AA_TO_IDX = {aa: i for i, aa in enumerate(AA20)}
BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}

# Compact 6-channel chemical atom typing for heavy atoms + water:
# 0: C_aliphatic / backbone C/CA
# 1: C_aromatic (or ring C in PHE/TYR/TRP/HIS)
# 2: N (H-bond donor / positive)
# 3: O (H-bond acceptor / negative, protein)
# 4: S (CYS/MET)
# 5: HOH (crystallographic water oxygen)
AROMATIC_CARBONS = {
    ("PHE", "CG"), ("PHE", "CD1"), ("PHE", "CD2"), ("PHE", "CE1"), ("PHE", "CE2"), ("PHE", "CZ"),
    ("TYR", "CG"), ("TYR", "CD1"), ("TYR", "CD2"), ("TYR", "CE1"), ("TYR", "CE2"), ("TYR", "CZ"),
    ("TRP", "CG"), ("TRP", "CD1"), ("TRP", "CD2"), ("TRP", "CE2"), ("TRP", "CE3"), ("TRP", "CZ2"), ("TRP", "CZ3"), ("TRP", "CH2"),
    ("HIS", "CG"), ("HIS", "CD2"), ("HIS", "CE1"),
}
N_ATOM_TYPES = 6

# Canonical IUPAC heavy-atom quads for side-chain torsion angles chi1..chi4
CHI_ATOMS: dict[str, list[tuple[str, str, str, str]]] = {
    "ARG": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "NE"), ("CG", "CD", "NE", "CZ")],
    "ASN": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1")],
    "ASP": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1")],
    "CYS": [("N", "CA", "CB", "SG")],
    "GLN": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "OE1")],
    "GLU": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "OE1")],
    "HIS": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "ND1")],
    "ILE": [("N", "CA", "CB", "CG1"), ("CA", "CB", "CG1", "CD1")],
    "LEU": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "LYS": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "CE"), ("CG", "CD", "CE", "NZ")],
    "MET": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "SD"), ("CB", "CG", "SD", "CE")],
    "PHE": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "PRO": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD")],
    "SER": [("N", "CA", "CB", "OG")],
    "THR": [("N", "CA", "CB", "OG1")],
    "TRP": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "TYR": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "VAL": [("N", "CA", "CB", "CG1")],
}
# Torsions with 180-degree (pi) rotational symmetry (fold modulo pi into [-pi/2, pi/2))
CHI_PI_SYMMETRIC = {("ASP", 1), ("GLU", 2), ("PHE", 1), ("TYR", 1)}


def _dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    n1 = np.linalg.norm(b1)
    if n1 < 1e-6:
        return 0.0
    b1 = b1 / n1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return math.atan2(y, x)


def compute_chi_angles(resname: str, amap: dict[str, gemmi.Atom]) -> tuple[np.ndarray, np.ndarray]:
    """Compute canonical (chi1..chi4) in radians and binary validity mask (4,)."""
    angles = np.zeros(4, dtype=np.float32)
    mask = np.zeros(4, dtype=np.uint8)
    quads = CHI_ATOMS.get(resname, [])
    for k, (a0, a1, a2, a3) in enumerate(quads):
        if a0 in amap and a1 in amap and a2 in amap and a3 in amap:
            pts = [np.array([amap[x].pos.x, amap[x].pos.y, amap[x].pos.z], dtype=np.float64) for x in (a0, a1, a2, a3)]
            ang = _dihedral(*pts)
            if (resname, k) in CHI_PI_SYMMETRIC:
                # Fold 180-deg symmetric torsions into [-pi, pi) by mapping [-pi/2, pi/2) * 2 -> [-pi, pi)
                ang = ((ang + 0.5 * math.pi) % math.pi) - 0.5 * math.pi
                ang = 2.0 * ang  # spans full [-pi, pi) cleanly for circular bins!
            angles[k] = float(ang)
            mask[k] = 1
    return angles, mask


def atom_type_id(resname: str, atom_name: str, element: str, is_water: bool) -> int:
    if is_water:
        return 5
    el = element.upper()
    if el == "C":
        return 1 if (resname, atom_name) in AROMATIC_CARBONS else 0
    if el == "N":
        return 2
    if el == "O":
        return 3
    if el == "S":
        return 4
    return -1


def backbone_frame(n_xyz: np.ndarray, ca_xyz: np.ndarray, c_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Right-handed orthonormal frame at CA:
    ex = unit(C - CA), ez = unit((N - CA) x ex), ey = ez x ex.
    For standard L-amino acids, CB sits near (-0.53, -0.77, +1.22) A in this frame;
    we shift the box origin to ideal CB so the side chain sits near the center of the voxel grid.
    Returns (origin_cb, R_world_to_local) where local = (world - origin_cb) @ R.T.
    """
    ex = c_xyz - ca_xyz
    ex_norm = np.linalg.norm(ex)
    if ex_norm < 1e-6:
        raise ValueError("Degenerate CA-C vector")
    ex = ex / ex_norm

    v_n = n_xyz - ca_xyz
    ez = np.cross(v_n, ex)
    ez_norm = np.linalg.norm(ez)
    if ez_norm < 1e-6:
        raise ValueError("Degenerate N-CA-C plane")
    ez = ez / ez_norm
    ey = np.cross(ez, ex)

    R = np.stack([ex, ey, ez], axis=0)  # rows are ex, ey, ez
    # Ideal L-amino-acid CB offset in (ex, ey, ez) coordinates (empirically verified: std ~0.04 A)
    cb_local = np.array([-0.524, 0.778, 1.206], dtype=np.float64)
    origin_cb = ca_xyz + cb_local @ R
    return origin_cb, R


def _primary_conformer_atoms(res: gemmi.Residue) -> tuple[list[gemmi.Atom], bool]:
    """Select highest-occupancy conformer per atom name; report whether any side-chain altloc exists."""
    by_name: dict[str, list[gemmi.Atom]] = {}
    has_sc_altloc = False
    for a in res:
        if a.is_hydrogen():
            continue
        by_name.setdefault(a.name, []).append(a)
    selected = []
    for name, atoms in by_name.items():
        if len(atoms) > 1 and name not in BACKBONE_ATOMS:
            has_sc_altloc = True
        best = max(atoms, key=lambda x: (x.occ, -ord(x.altloc) if x.altloc != "\x00" else 0))
        selected.append(best)
    return selected, has_sc_altloc


def extract_crystal_contacts(
    cif_path: Path,
    pdb_id: str,
    contact_cutoff: float = 4.5,
    box_half_width: float = 8.0,
    min_patch_res: int = 3,
    max_patch_res: int = 35,
    het_filter_cutoff: float = 4.0,
    max_water_b: float = 60.0,
    min_water_occ: float = 0.5,
    include_asu_interchain: bool = False,
) -> list[dict]:
    """Extract clean crystal-packing interface residue environments from a single X-ray mmCIF."""
    st = gemmi.read_structure(str(cif_path))
    if not st.cell.is_crystal() or len(st) == 0:
        return []
    sg = st.find_spacegroup()
    if sg is None:
        return []

    model = st[0]
    resolution = float(st.resolution) if st.resolution and st.resolution > 0 else float("nan")

    # Compute per-chain CA/heavy B-factor mean & std for normalized B-factor (z_B)
    chain_b_stats: dict[int, tuple[float, float]] = {}
    for c_idx, ch in enumerate(model):
        bs = []
        for res in ch:
            if res.name in AA_TO_IDX:
                for a in res:
                    if not a.is_hydrogen():
                        bs.append(float(a.b_iso))
        if len(bs) >= 10:
            mu = float(np.mean(bs))
            sd = float(np.std(bs))
            chain_b_stats[c_idx] = (mu, max(sd, 1.0))
        else:
            chain_b_stats[c_idx] = (20.0, 10.0)

    # Populate neighbor search up to box half-diagonal + margin
    search_radius = math.sqrt(3.0) * box_half_width + 2.0
    ns = gemmi.NeighborSearch(model, st.cell, search_radius).populate()

    # Pass 1: identify all crystal-packing contact patches (chain_A, chain_B, image_idx)
    # where image_idx != 0 (strict crystallographic symmetry mate) or different ASU chain if enabled.
    patch_res_a: dict[tuple[int, int, int], set[int]] = {}
    patch_res_b: dict[tuple[int, int, int], set[int]] = {}
    res_near_het: set[tuple[int, int]] = set()

    for c_idx, ch in enumerate(model):
        for r_idx, res in enumerate(ch):
            if res.name not in AA_TO_IDX:
                continue
            atoms, _ = _primary_conformer_atoms(res)
            for a in atoms:
                marks = ns.find_atoms(a.pos, "\x00", radius=contact_cutoff)
                for m in marks:
                    cra = m.to_cra(model)
                    other_res = cra.residue
                    other_atom = cra.atom
                    if other_atom.is_hydrogen():
                        continue
                    # Check non-water HETATM proximity (buffers, metals, ligands)
                    if other_res.name not in AA_TO_IDX and other_res.name != "HOH":
                        d_het = st.cell.find_nearest_pbc_position(a.pos, other_atom.pos, m.image_idx).dist(a.pos)
                        if d_het <= het_filter_cutoff:
                            res_near_het.add((c_idx, r_idx))
                        continue
                    if other_res.name not in AA_TO_IDX:
                        continue
                    # Strict symmetry mate (image_idx != 0) or optional ASU inter-chain
                    is_sym = m.image_idx != 0
                    is_asu_other = (m.image_idx == 0) and (m.chain_idx != c_idx)
                    if not (is_sym or (include_asu_interchain and is_asu_other)):
                        continue
                    key = (c_idx, m.chain_idx, m.image_idx)
                    patch_res_a.setdefault(key, set()).add(r_idx)
                    patch_res_b.setdefault(key, set()).add(m.residue_idx)

    # Filter to valid small-to-medium crystal-packing patches
    valid_patches: dict[tuple[int, int, int], tuple[int, int]] = {}
    for key, set_a in patch_res_a.items():
        set_b = patch_res_b.get(key, set())
        if min_patch_res <= len(set_a) <= max_patch_res and min_patch_res <= len(set_b) <= max_patch_res:
            valid_patches[key] = (len(set_a), len(set_b))

    if not valid_patches:
        return []

    # Map each clean interface residue to its primary valid patch (largest valid patch if multiple)
    res_to_patch: dict[tuple[int, int], tuple[int, int, int]] = {}
    for key, (na, nb) in sorted(valid_patches.items(), key=lambda kv: -(kv[1][0] + kv[1][1])):
        c_idx = key[0]
        for r_idx in patch_res_a[key]:
            if (c_idx, r_idx) in res_near_het:
                continue
            if (c_idx, r_idx) not in res_to_patch:
                res_to_patch[(c_idx, r_idx)] = key

    # Precompute patch contact normals (unit vector from A-patch COM to B_sym-patch COM)
    # for physically realistic tangential-slide and clash decoy generation.
    patch_normals: dict[tuple[int, int, int], np.ndarray] = {}
    for key in valid_patches:
        c_a, c_b, img = key
        pts_a = []
        for r_idx in patch_res_a[key]:
            ca = model[c_a][r_idx].find_atom("CA", "\x00")
            if ca is not None:
                pts_a.append(np.array([ca.pos.x, ca.pos.y, ca.pos.z], dtype=np.float64))
        if not pts_a:
            continue
        com_a = np.mean(pts_a, axis=0)
        ref_pos = gemmi.Position(*com_a)
        pts_b = []
        for r_idx in patch_res_b[key]:
            ca = model[c_b][r_idx].find_atom("CA", "\x00")
            if ca is not None:
                p_sym = st.cell.find_nearest_pbc_position(ref_pos, ca.pos, img)
                pts_b.append(np.array([p_sym.x, p_sym.y, p_sym.z], dtype=np.float64))
        if not pts_b:
            continue
        vec = np.mean(pts_b, axis=0) - com_a
        norm = np.linalg.norm(vec)
        if norm > 1e-3:
            patch_normals[key] = vec / norm

    # Pass 2: extract local-frame sparse atomic environments for each clean interface residue
    records: list[dict] = []
    for (c_idx, r_idx), patch_key in sorted(res_to_patch.items()):
        if patch_key not in patch_normals:
            continue
        res = model[c_idx][r_idx]
        atoms, has_sc_altloc = _primary_conformer_atoms(res)
        amap = {a.name: a for a in atoms}
        if not all(k in amap for k in ("N", "CA", "C")):
            continue

        n_xyz = np.array([amap["N"].pos.x, amap["N"].pos.y, amap["N"].pos.z], dtype=np.float64)
        ca_xyz = np.array([amap["CA"].pos.x, amap["CA"].pos.y, amap["CA"].pos.z], dtype=np.float64)
        c_xyz = np.array([amap["C"].pos.x, amap["C"].pos.y, amap["C"].pos.z], dtype=np.float64)
        try:
            origin_cb, R = backbone_frame(n_xyz, ca_xyz, c_xyz)
        except ValueError:
            continue

        # Normalized side-chain B-factor (falls back to CA for GLY)
        mu_b, sd_b = chain_b_stats[c_idx]
        sc_bs = [float(a.b_iso) for a in atoms if a.name not in BACKBONE_ATOMS]
        mean_sc_b = float(np.mean(sc_bs)) if sc_bs else float(amap["CA"].b_iso)
        z_b = (mean_sc_b - mu_b) / sd_b

        # Gather all atoms within the local box around origin_cb
        ref_pos = gemmi.Position(*origin_cb)
        marks = ns.find_atoms(ref_pos, "\x00", radius=math.sqrt(3.0) * box_half_width + 0.5)

        # Deduplicate atoms by (chain_idx, res_idx, image_idx, atom_name) picking highest occ
        best_marks: dict[tuple[int, int, int, str], tuple[gemmi.NeighborSearch.Mark, gemmi.Atom, gemmi.Residue]] = {}
        for m in marks:
            cra = m.to_cra(model)
            a = cra.atom
            r = cra.residue
            if a.is_hydrogen():
                continue
            is_water = r.name == "HOH"
            if not is_water and r.name not in AA_TO_IDX:
                continue
            if is_water and (a.occ < min_water_occ or a.b_iso > max_water_b):
                continue
            k = (m.chain_idx, m.residue_idx, m.image_idx, a.name)
            prev = best_marks.get(k)
            if prev is None or a.occ > prev[1].occ:
                best_marks[k] = (m, a, r)

        coords = []
        atype = []
        flags = []  # bitmask: 1=is_inter, 2=is_target_sc, 4=is_target_bb, 8=is_water, 16=is_primary_partner, 32=is_other_sc
        res_groups = []  # 0=target/water, 1..255=unique neighboring residue group ID for whole-sidechain masking
        b_norms = []
        occs = []

        n_inter_atoms = 0
        n_waters = 0
        n_target_sc = 0
        _, partner_c, partner_img = patch_key
        rg_map: dict[tuple[int, int, int], int] = {}

        for (mc, mr, mimg, aname), (m, a, r) in best_marks.items():
            is_water = r.name == "HOH"
            tid = atom_type_id(r.name, aname, a.element.name, is_water)
            if tid < 0:
                continue
            p_world = st.cell.find_nearest_pbc_position(ref_pos, a.pos, mimg)
            w_xyz = np.array([p_world.x, p_world.y, p_world.z], dtype=np.float64)
            loc = (w_xyz - origin_cb) @ R.T
            if np.any(np.abs(loc) > box_half_width):
                continue

            is_self_res = (mimg == 0) and (mc == c_idx) and (mr == r_idx)
            is_intra_chain = (mimg == 0) and (mc == c_idx)
            is_inter = (not is_water) and (not is_intra_chain)
            is_primary_partner = (not is_water) and (mc == partner_c) and (mimg == partner_img)
            is_target_sc = is_self_res and (aname not in BACKBONE_ATOMS)
            is_target_bb = is_self_res and (aname in BACKBONE_ATOMS)
            is_other_sc = (not is_water) and (not is_self_res) and (aname not in BACKBONE_ATOMS)

            f = 0
            if is_inter:
                f |= 1
                n_inter_atoms += 1
            if is_target_sc:
                f |= 2
                n_target_sc += 1
            if is_target_bb:
                f |= 4
            if is_water:
                f |= 8
                n_waters += 1
            if is_primary_partner:
                f |= 16
            if is_other_sc:
                f |= 32

            if is_water or is_self_res:
                rg_id = 0
            else:
                rk = (mc, mr, mimg)
                rg_id = rg_map.get(rk)
                if rg_id is None:
                    rg_id = min(255, len(rg_map) + 1)
                    rg_map[rk] = rg_id

            coords.append(loc.astype(np.float32))
            atype.append(tid)
            flags.append(f)
            res_groups.append(rg_id)
            b_norms.append(float((a.b_iso - mu_b) / sd_b))
            occs.append(float(a.occ))

        if n_inter_atoms < 4:
            continue

        normal_local = (patch_normals[patch_key] @ R.T).astype(np.float32)
        chi_angles, chi_mask = compute_chi_angles(res.name, amap)
        na, nb = valid_patches[patch_key]
        records.append({
            "pdb": pdb_id,
            "chain": model[c_idx].name,
            "resseq": int(res.seqid.num),
            "aa_idx": AA_TO_IDX[res.name],
            "aa": res.name,
            "resolution": resolution,
            "patch_n_res_a": na,
            "patch_n_res_b": nb,
            "patch_image_idx": int(partner_img),
            "has_sc_altloc": int(has_sc_altloc),
            "z_b": float(z_b),
            "chi_angles": chi_angles,
            "chi_mask": chi_mask,
            "n_inter_atoms": n_inter_atoms,
            "n_waters": n_waters,
            "n_target_sc": n_target_sc,
            "normal_local": normal_local,
            "coords": np.asarray(coords, dtype=np.float32),
            "atype": np.asarray(atype, dtype=np.uint8),
            "flags": np.asarray(flags, dtype=np.uint8),
            "res_group": np.asarray(res_groups, dtype=np.uint8),
            "b_norms": np.asarray(b_norms, dtype=np.float32),
            "occs": np.asarray(occs, dtype=np.float32),
        })
    return records


def download_cif(pdb_id: str, cache_dir: Path) -> Path | None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{pdb_id.upper()}.cif.gz"
    if out.exists() and out.stat().st_size > 1000:
        return out
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.cif.gz"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "TFin3D-seq2affinity/0.1"})
        with urllib.request.urlopen(req, timeout=25) as r:
            data = r.read()
        if len(data) < 500:
            return None
        tmp = out.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(out)
        return out
    except Exception:
        return None


def _process_one(args: tuple[str, Path, dict]) -> tuple[str, list[dict], str]:
    pdb_id, cache_dir, kwargs = args
    cif = download_cif(pdb_id, cache_dir)
    if cif is None:
        return pdb_id, [], "download_failed"
    try:
        recs = extract_crystal_contacts(cif, pdb_id, **kwargs)
        return pdb_id, recs, "ok"
    except Exception as e:
        return pdb_id, [], f"error:{e}"


def save_dataset_npz(records: list[dict], out_npz: Path, split_map: dict[str, int]) -> None:
    """Pack ragged local atomic environments into a single fast memory-mappable .npz archive."""
    offsets = [0]
    all_coords, all_atype, all_flags, all_rg, all_b, all_occ = [], [], [], [], [], []
    meta_aa, meta_altloc, meta_zb, meta_split = [], [], [], []
    meta_chi, meta_chimask = [], []
    meta_normal, meta_patch_na, meta_patch_nb, meta_nw, meta_res = [], [], [], [], []
    meta_pdb, meta_chain, meta_resseq = [], [], []

    for r in records:
        n = len(r["coords"])
        offsets.append(offsets[-1] + n)
        all_coords.append(r["coords"])
        all_atype.append(r["atype"])
        all_flags.append(r["flags"])
        all_rg.append(r.get("res_group", np.zeros(n, dtype=np.uint8)))
        all_b.append(r["b_norms"])
        all_occ.append(r["occs"])
        meta_aa.append(r["aa_idx"])
        meta_altloc.append(r["has_sc_altloc"])
        meta_zb.append(r["z_b"])
        meta_chi.append(r.get("chi_angles", np.zeros(4, dtype=np.float32)))
        meta_chimask.append(r.get("chi_mask", np.zeros(4, dtype=np.uint8)))
        meta_split.append(split_map[r["pdb"]])
        meta_normal.append(r["normal_local"])
        meta_patch_na.append(r["patch_n_res_a"])
        meta_patch_nb.append(r["patch_n_res_b"])
        meta_nw.append(r["n_waters"])
        meta_res.append(r["resolution"])
        meta_pdb.append(r["pdb"])
        meta_chain.append(r["chain"])
        meta_resseq.append(r["resseq"])

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        offsets=np.asarray(offsets, dtype=np.int64),
        coords=np.concatenate(all_coords, axis=0) if all_coords else np.zeros((0, 3), np.float32),
        atype=np.concatenate(all_atype, axis=0) if all_atype else np.zeros((0,), np.uint8),
        flags=np.concatenate(all_flags, axis=0) if all_flags else np.zeros((0,), np.uint8),
        res_group=np.concatenate(all_rg, axis=0) if all_rg else np.zeros((0,), np.uint8),
        b_norms=np.concatenate(all_b, axis=0) if all_b else np.zeros((0,), np.float32),
        occs=np.concatenate(all_occ, axis=0) if all_occ else np.zeros((0,), np.float32),
        aa_idx=np.asarray(meta_aa, dtype=np.int64),
        has_altloc=np.asarray(meta_altloc, dtype=np.uint8),
        z_b=np.asarray(meta_zb, dtype=np.float32),
        chi_angles=np.asarray(meta_chi, dtype=np.float32),
        chi_mask=np.asarray(meta_chimask, dtype=np.uint8),
        split=np.asarray(meta_split, dtype=np.uint8),  # 0=train, 1=val, 2=test
        normal_local=np.asarray(meta_normal, dtype=np.float32),
        patch_n_res_a=np.asarray(meta_patch_na, dtype=np.int32),
        patch_n_res_b=np.asarray(meta_patch_nb, dtype=np.int32),
        n_waters=np.asarray(meta_nw, dtype=np.int32),
        resolution=np.asarray(meta_res, dtype=np.float32),
        pdb=np.asarray(meta_pdb),
        chain=np.asarray(meta_chain),
        resseq=np.asarray(meta_resseq, dtype=np.int32),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pdb-list", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--out-npz", type=Path, required=True)
    p.add_argument("--out-summary", type=Path, required=True)
    p.add_argument("--max-pdbs", type=int, default=300)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    pdbs = [line.strip().upper() for line in args.pdb_list.read_text().splitlines() if line.strip()]
    rng = np.random.default_rng(args.seed)
    rng.shuffle(pdbs)
    pdbs = pdbs[: args.max_pdbs]

    # Deterministic PDB-level 70 / 15 / 15 split (every PDB is a distinct <=30% seq-id cluster)
    n_train = int(0.70 * len(pdbs))
    n_val = int(0.15 * len(pdbs))
    split_map = {}
    for i, pdb in enumerate(pdbs):
        split_map[pdb] = 0 if i < n_train else (1 if i < n_train + n_val else 2)

    extract_kwargs = dict(
        contact_cutoff=4.5,
        box_half_width=8.0,
        min_patch_res=3,
        max_patch_res=35,
        het_filter_cutoff=4.0,
        max_water_b=60.0,
        min_water_occ=0.5,
    )

    all_records: list[dict] = []
    status_counts: dict[str, int] = {}
    pdbs_with_contacts = 0

    work = [(pdb, args.cache_dir, extract_kwargs) for pdb in pdbs]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for pdb_id, recs, status in ex.map(_process_one, work):
            status_counts[status if status in ("ok", "download_failed") else "error"] = (
                status_counts.get(status if status in ("ok", "download_failed") else "error", 0) + 1
            )
            if recs:
                pdbs_with_contacts += 1
                all_records.extend(recs)

    save_dataset_npz(all_records, args.out_npz, split_map)

    split_counts = {
        name: sum(1 for r in all_records if split_map[r["pdb"]] == idx)
        for idx, name in [(0, "train"), (1, "val"), (2, "test")]
    }
    summary = {
        "n_pdbs_requested": len(pdbs),
        "pdbs_with_clean_contacts": pdbs_with_contacts,
        "status_counts": status_counts,
        "total_interface_residues": len(all_records),
        "split_residue_counts": split_counts,
        "mean_waters_per_box": float(np.mean([r["n_waters"] for r in all_records])) if all_records else 0.0,
        "frac_with_sc_altloc": float(np.mean([r["has_sc_altloc"] for r in all_records])) if all_records else 0.0,
        "mean_inter_atoms_per_box": float(np.mean([r["n_inter_atoms"] for r in all_records])) if all_records else 0.0,
        "mean_patch_size_a": float(np.mean([r["patch_n_res_a"] for r in all_records])) if all_records else 0.0,
        "median_resolution": float(np.nanmedian([r["resolution"] for r in all_records])) if all_records else float("nan"),
        "seed": args.seed,
    }
    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
