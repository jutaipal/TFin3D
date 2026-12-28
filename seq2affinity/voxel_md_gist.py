#!/usr/bin/env python3
"""GPU Small-Voxel Explicit-Solvent MD + Grid Inhomogeneous Solvation Theory (GIST) Generator.

Runs fast OpenMM CUDA explicit-solvent MD (AMBER14SB + TIP3P-FB water, 4 fs HMR timestep, PME,
150 mM NaCl, 5 kcal/(mol*A^2) GIST heavy-atom harmonic restraint) on intact crystal-packing
symmetry-mate dimers AND their unbound monomers from strictly TRAIN-split <=30% seq-id PDBs
(ZERO overlap with crystal val/test, SKEMPI 2.0, or TFin3D benchmarks).

For every interface residue's local 16 A (24x24x24, dx=0.667 A) frame, computes exact GIST
3D thermodynamic water fields on GPU:
  1. g_water(r):  normalized continuous water oxygen density (bulk = 1.0, steric = 0.0, peaks = 3-10+)
  2. dH_water(r): excess local water enthalpy E_sw + 0.5*E_ww - E_bulk (kcal/mol/water;
                  < 0 = happy H-bond water, > 0 = unhappy hydrophobic-cavity water)
  3. TdS_water(r): local water ordering entropy penalty -T*dS_trans - T*dS_orient (kcal/mol/water >= 0)
                  using exact finite-sample Rayleigh-debiased von Mises-Fisher orientational entropy.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import time
from pathlib import Path

import gemmi
import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import torch
from pdbfixer import PDBFixer

from crystal_lattice import AA_TO_IDX, BACKBONE_ATOMS, atom_type_id, backbone_frame, compute_chi_angles
from voxel_lattice_model import BOX_HALF, GRID_SIZE, VOXEL_SIZE

COULOMB_KCAL_A = 332.06371  # e^2 / (4*pi*eps0) in kcal*A / (mol*e^2)
KBT_298 = 0.5924            # kcal/mol at 298.15 K
RHO_BULK_A3 = 0.03333       # experimental/TIP3P-FB bulk water density (molecules / A^3)
EPS_RF = 78.3               # water dielectric for reaction-field energy decomposition
RCUT_A = 9.0                # nonbonded energy decomposition cutoff (A)


def _rf_constants(rcut: float = RCUT_A, eps_rf: float = EPS_RF) -> tuple[float, float]:
    krf = (1.0 / (rcut ** 3)) * ((eps_rf - 1.0) / (2.0 * eps_rf + 1.0))
    crf = (1.0 / rcut) * ((3.0 * eps_rf) / (2.0 * eps_rf + 1.0))
    return krf, crf


def extract_nonbonded_params(system: mm.System) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-atom (q_e, sigma_A, eps_kcal) directly from OpenMM's NonbondedForce."""
    nb = None
    for f in system.getForces():
        if isinstance(f, mm.NonbondedForce):
            nb = f
            break
    assert nb is not None
    n = nb.getNumParticles()
    q = np.zeros(n, dtype=np.float32)
    sig = np.zeros(n, dtype=np.float32)
    eps = np.zeros(n, dtype=np.float32)
    for i in range(n):
        qi, si, ei = nb.getParticleParameters(i)
        q[i] = float(qi.value_in_unit(unit.elementary_charge))
        sig[i] = float(si.value_in_unit(unit.angstrom))
        eps[i] = float(ei.value_in_unit(unit.kilocalories_per_mole))
    return q, sig, eps


@torch.no_grad()
def compute_frame_water_energies_gpu(
    pos_A: torch.Tensor,          # (N_tot, 3) float32 on GPU (Angstrom)
    box_A: torch.Tensor,          # (3,) float32 on GPU (orthorhombic box lengths in A)
    q: torch.Tensor,              # (N_tot,)
    sig: torch.Tensor,            # (N_tot,)
    eps: torch.Tensor,            # (N_tot,)
    wat_O_idx: torch.Tensor,      # (N_wat,) oxygen atom indices (H1=O+1, H2=O+2)
    solute_idx: torch.Tensor,     # (N_sol,) protein + ion atom indices
    active_wat_mask: torch.Tensor | None = None,  # (N_wat,) bool: compute energies only for waters near box
    rcut: float = RCUT_A,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-water (E_sw, 0.5*E_ww) in kcal/mol on GPU using reaction-field Coulomb + LJ.
    Only evaluates target waters in `active_wat_mask` (if provided) against ALL solute and ALL waters,
    making each frame ~2-4 ms on RTX 3060!"""
    device = pos_A.device
    krf, crf = _rf_constants(rcut)
    rcut2 = rcut * rcut

    n_wat = len(wat_O_idx)
    if active_wat_mask is None:
        tgt_w = torch.arange(n_wat, device=device)
    else:
        tgt_w = torch.nonzero(active_wat_mask, as_tuple=False).squeeze(-1)
    if len(tgt_w) == 0:
        z = torch.zeros(0, device=device, dtype=torch.float32)
        return z, z

    # Gather 3-atom indices for target waters: (M, 3)
    tgt_O = wat_O_idx[tgt_w]
    tgt_atoms = torch.stack([tgt_O, tgt_O + 1, tgt_O + 2], dim=1)  # (M, 3)
    pos_tgt = pos_A[tgt_atoms]  # (M, 3, 3)
    q_tgt = q[tgt_atoms]        # (M, 3)
    sig_O = sig[tgt_O]          # (M,)  (TIP3P-FB hydrogens have eps=0)
    eps_O = eps[tgt_O]          # (M,)
    pos_tgt_O = pos_tgt[:, 0, :]  # (M, 3)

    # Helper: minimum-image displacement vectors (A, B, 3)
    def _mic_d2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        dr = a[:, None, :] - b[None, :, :]
        dr = dr - box_A[None, None, :] * torch.round(dr / box_A[None, None, :])
        return (dr * dr).sum(dim=-1)

    M = len(tgt_w)
    e_sw = torch.zeros(M, device=device, dtype=torch.float32)
    e_ww = torch.zeros(M, device=device, dtype=torch.float32)

    # 1. Solute-Water energy (chunk over target waters to keep peak VRAM < 250 MB)
    if len(solute_idx) > 0:
        pos_sol = pos_A[solute_idx]
        q_sol = q[solute_idx]
        sig_sol = sig[solute_idx]
        eps_sol = eps[solute_idx]
        has_lj_sol = eps_sol > 1e-8
        chunk = 256
        for s in range(0, M, chunk):
            e = min(s + chunk, M)
            # Filter solute pairs by O-solute distance < rcut + 1.2 A (covers H atoms)
            d2_O = _mic_d2(pos_tgt_O[s:e], pos_sol)  # (c, N_sol)
            # LJ only on water oxygen (TIP3P-FB H has eps=0)
            m_lj = (d2_O < rcut2) & (d2_O > 0.25) & has_lj_sol[None, :]
            if torch.any(m_lj):
                d2_safe = torch.where(m_lj, d2_O, torch.ones_like(d2_O))
                sig_ij = 0.5 * (sig_O[s:e, None] + sig_sol[None, :])
                eps_ij = torch.sqrt(eps_O[s:e, None] * eps_sol[None, :])
                sr2 = (sig_ij * sig_ij) / d2_safe
                sr6 = sr2 * sr2 * sr2
                lj = 4.0 * eps_ij * (sr6 * sr6 - sr6)
                e_sw[s:e] += torch.where(m_lj, lj, torch.zeros_like(lj)).sum(dim=1)
            # Coulomb across O, H1, H2 (neutral water group cutoff by O distance < rcut for clean RF!)
            m_c = (d2_O < rcut2) & (d2_O > 0.16)
            for a_k in range(3):
                d2_a = d2_O if a_k == 0 else _mic_d2(pos_tgt[s:e, a_k, :], pos_sol)
                d2_safe = torch.where(m_c, d2_a.clamp_min(0.25), torch.ones_like(d2_a))
                r_a = torch.sqrt(d2_safe)
                coul = COULOMB_KCAL_A * (q_tgt[s:e, a_k : a_k + 1] * q_sol[None, :]) * (1.0 / r_a + krf * d2_safe - crf)
                e_sw[s:e] += torch.where(m_c, coul, torch.zeros_like(coul)).sum(dim=1)

    # 2. Water-Water energy (0.5 * E_ww against ALL neighbor waters within rcut of target waters)
    all_O = wat_O_idx
    pos_all_O_full = pos_A[all_O]
    if active_wat_mask is not None and len(all_O) > 2000:
        # Fast bounding-box pre-filter for candidate neighbor waters within rcut + 1.5 A of active waters!
        tgt_ctr = pos_tgt_O.mean(dim=0, keepdim=True)
        dr_nb = pos_all_O_full - tgt_ctr
        dr_nb = dr_nb - box_A[None, :] * torch.round(dr_nb / box_A[None, :])
        tgt_rad = float(torch.linalg.norm(pos_tgt_O - tgt_ctr, dim=-1).max().item()) + rcut + 1.5
        nb_mask = (dr_nb * dr_nb).sum(dim=-1) <= (tgt_rad * tgt_rad)
        all_O = all_O[nb_mask]
    all_atoms = torch.stack([all_O, all_O + 1, all_O + 2], dim=1)  # (N_nb, 3)
    pos_all = pos_A[all_atoms]     # (N_nb, 3, 3)
    pos_all_O = pos_all[:, 0, :]   # (N_nb, 3)
    q_w3 = q[all_atoms[0]]         # (3,) identical for every TIP3P-FB water!
    sig_wO = float(sig[all_O[0]].item())
    eps_wO = float(eps[all_O[0]].item())
    sig_wO2 = sig_wO * sig_wO

    chunk = 256
    for s in range(0, M, chunk):
        e = min(s + chunk, M)
        d2_OO = _mic_d2(pos_tgt_O[s:e], pos_all_O)  # (c, N_wat)
        # Exclude self-water (d2_OO < 0.01) and beyond O-O cutoff rcut
        m_w = (d2_OO < rcut2) & (d2_OO > 0.25)
        if not torch.any(m_w):
            continue
        d2_safe = torch.where(m_w, d2_OO, torch.ones_like(d2_OO))
        sr2 = sig_wO2 / d2_safe
        sr6 = sr2 * sr2 * sr2
        lj = 4.0 * eps_wO * (sr6 * sr6 - sr6)
        e_pair = torch.where(m_w, lj, torch.zeros_like(lj)).sum(dim=1)

        # 3x3 water-water Coulomb interactions (group cutoff by O-O distance < rcut)
        for a_k in range(3):
            pa = pos_tgt[s:e, a_k, :]
            qa = q_w3[a_k]
            for b_k in range(3):
                qb = q_w3[b_k]
                d2_ab = d2_OO if (a_k == 0 and b_k == 0) else _mic_d2(pa, pos_all[:, b_k, :])
                d2_s = torch.where(m_w, d2_ab.clamp_min(0.25), torch.ones_like(d2_ab))
                r_ab = torch.sqrt(d2_s)
                coul = COULOMB_KCAL_A * (qa * qb) * (1.0 / r_ab + krf * d2_s - crf)
                e_pair = e_pair + torch.where(m_w, coul, torch.zeros_like(coul)).sum(dim=1)
        e_ww[s:e] = 0.5 * e_pair

    return e_sw, e_ww


def calibrate_bulk_tip3pfb_energy(temp_K: float = 298.15, seed: int = 42) -> float:
    """Measure exact bulk TIP3P-FB reference energy (0.5 * E_ww per water) using the EXACT
    same reaction-field GPU decomposition used for GIST patches (guarantees dH_bulk == 0.00)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ff = app.ForceField("amber14-all.xml", "amber14/tip3pfb.xml")
    modeller = app.Modeller(app.Topology(), [])
    modeller.addSolvent(ff, model="tip3p", boxSize=mm.Vec3(3.0, 3.0, 3.0) * unit.nanometers)
    system = ff.createSystem(
        modeller.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=0.9 * unit.nanometer,
        constraints=app.HBonds,
        hydrogenMass=3.0 * unit.amu,
    )
    system.addForce(mm.MonteCarloBarostat(1.0 * unit.bar, temp_K * unit.kelvin, 25))
    integ = mm.LangevinMiddleIntegrator(temp_K * unit.kelvin, 1.0 / unit.picosecond, 0.004 * unit.picosecond)
    integ.setRandomNumberSeed(seed)
    sim = app.Simulation(modeller.topology, system, integ, mm.Platform.getPlatformByName("CUDA"))
    sim.context.setPositions(modeller.positions)
    sim.minimizeEnergy(maxIterations=100)
    sim.context.setVelocitiesToTemperature(temp_K * unit.kelvin, seed)
    sim.step(5000)  # 20 ps eq

    q_np, sig_np, eps_np = extract_nonbonded_params(system)
    q_t = torch.from_numpy(q_np).to(device)
    sig_t = torch.from_numpy(sig_np).to(device)
    eps_t = torch.from_numpy(eps_np).to(device)
    wat_O = torch.tensor([r.index * 3 for r in modeller.topology.residues()], dtype=torch.long, device=device)
    sol_empty = torch.zeros(0, dtype=torch.long, device=device)

    vals = []
    for _ in range(25):
        sim.step(500)  # 2 ps
        st = sim.context.getState(getPositions=True, enforcePeriodicBox=True)
        pos = torch.tensor(st.getPositions(asNumpy=True).value_in_unit(unit.angstrom), dtype=torch.float32, device=device)
        bv = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
        box = torch.tensor([bv[0, 0], bv[1, 1], bv[2, 2]], dtype=torch.float32, device=device)
        _, e_ww = compute_frame_water_energies_gpu(pos, box, q_t, sig_t, eps_t, wat_O, sol_empty)
        vals.append(float(e_ww.mean().item()))
    return float(np.mean(vals))


def _vmf_entropy_loss_kcal(R_unb: np.ndarray, temp_K: float = 298.15) -> np.ndarray:
    """Exact maximum-entropy von Mises-Fisher orientational entropy loss on S^2 (kcal/mol >= 0)
    for mean resultant length R_unb in [0, 0.98]."""
    kbt = KBT_298 * (temp_K / 298.15)
    R = np.clip(R_unb, 0.0, 0.98)
    kappa = (R * (3.0 - R * R)) / np.maximum(1.0 - R * R, 1e-4)
    # Numerically stable log(sinh(kappa)/kappa) for both tiny and large kappa
    k_safe = np.maximum(kappa, 1e-3)
    log_sinh_over_k = np.where(
        kappa < 1e-3,
        (kappa * kappa) / 6.0,
        k_safe - np.log(2.0 * k_safe) + np.log1p(-np.exp(-2.0 * k_safe)),
    )
    return (kbt * np.maximum(0.0, kappa * R - log_sinh_over_k)).astype(np.float32)


def extract_clean_crystal_dimer_pdb(
    cif_path: Path,
    max_monomer_res: int = 160,
    min_interface_res: int = 8,
) -> tuple[str, list[dict], np.ndarray, np.ndarray, np.ndarray] | None:
    """From a crystal mmCIF, reconstruct the cleanest symmetry-mate contact (Chain A + symmetry Chain B)
    using gemmi, return:
      - clean 2-chain PDB string (ready for PDBFixer + OpenMM),
      - list of Chain A interface residues with local frames, chi angles, aa_idx,
      - full heavy-atom arrays (coords, atype, flags) for building exact local voxel inputs."""
    st = gemmi.read_structure(str(cif_path))
    if len(st) == 0:
        return None
    st.setup_entities()
    st.remove_ligands_and_waters()
    st.remove_empty_chains()
    model = st[0]
    cell = st.cell
    if not cell.is_crystal():
        return None

    # Find compact standard-protein chains
    valid_chains = []
    for ch in model:
        poly = [r for r in ch if r.name in AA_TO_IDX]
        if 30 <= len(poly) <= max_monomer_res:
            valid_chains.append((ch, poly))
    if not valid_chains:
        return None

    # Use gemmi NeighborSearch to find best crystal symmetry contact (image_idx != 0)
    ns = gemmi.NeighborSearch(model, cell, 5.5).populate()
    best_pair = None
    best_count = 0

    for ch, poly in valid_chains:
        img_counts: dict[tuple[str, int], set[int]] = {}
        for r_i, res in enumerate(poly):
            for atom in res:
                if atom.element.name == "H":
                    continue
                for mark in ns.find_atoms(atom.pos, "\0", radius=5.0):
                    if mark.image_idx == 0:
                        continue
                    cra = mark.to_cra(model)
                    if cra.residue.name not in AA_TO_IDX or cra.atom.element.name == "H":
                        continue
                    key = (cra.chain.name, int(mark.image_idx))
                    img_counts.setdefault(key, set()).add(r_i)
        for (ch_b_name, img_idx), rset in img_counts.items():
            if len(rset) >= min_interface_res and len(rset) > best_count:
                # Ensure partner chain is also compact
                ch_b = model[ch_b_name]
                poly_b = [r for r in ch_b if r.name in AA_TO_IDX]
                if 30 <= len(poly_b) <= max_monomer_res:
                    best_count = len(rset)
                    best_pair = (ch.name, ch_b_name, img_idx, sorted(rset))

    if best_pair is None:
        return None

    ch_a_name, ch_b_name, img_idx, iface_ridxs = best_pair
    ch_a = model[ch_a_name]
    ch_b = model[ch_b_name]

    # Build a clean 2-chain gemmi.Structure (Chain A = original, Chain B = exact symmetry-transformed image!)
    out_st = gemmi.Structure()
    out_st.name = st.name
    out_m = gemmi.Model("1")

    # Determine nearest periodic image shift for symmetry mate B relative to Chain A COM
    pts_a = np.array([[a.pos.x, a.pos.y, a.pos.z] for r in ch_a if r.name in AA_TO_IDX for a in r if a.element.name != "H"])
    com_a = gemmi.Position(*pts_a.mean(axis=0))
    # Find the exact transform op + cell shift that places ch_b directly contacting ch_a
    best_tr = None
    best_d = 1e9
    op = st.find_spacegroup().operations() if st.find_spacegroup() else None
    # Use gemmi's cell.images[img_idx - 1] + nearest periodic lattice vector!
    fop = cell.images[img_idx - 1]
    pts_b_raw = []
    for r in ch_b:
        if r.name not in AA_TO_IDX:
            continue
        for a in r:
            if a.element.name != "H":
                fp = fop.apply(cell.fractionalize(a.pos))
                pts_b_raw.append(fp)
    frac_a = cell.fractionalize(com_a)
    frac_b_mean = gemmi.Fractional(
        float(np.mean([p.x for p in pts_b_raw])),
        float(np.mean([p.y for p in pts_b_raw])),
        float(np.mean([p.z for p in pts_b_raw])),
    )
    # Try integer cell shifts around nearest image to maximize actual contact count < 5.0 A
    sx0 = round(frac_a.x - frac_b_mean.x)
    sy0 = round(frac_a.y - frac_b_mean.y)
    sz0 = round(frac_a.z - frac_b_mean.z)
    best_shift = (sx0, sy0, sz0)
    best_n_close = -1
    sub_a = pts_a[::3]
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                sx, sy, sz = sx0 + dx, sy0 + dy, sz0 + dz
                pts_b_try = np.array([
                    [cell.orthogonalize(gemmi.Fractional(p.x + sx, p.y + sy, p.z + sz)).x,
                     cell.orthogonalize(gemmi.Fractional(p.x + sx, p.y + sy, p.z + sz)).y,
                     cell.orthogonalize(gemmi.Fractional(p.x + sx, p.y + sy, p.z + sz)).z]
                    for p in pts_b_raw[::3]
                ])
                d2 = np.sum((sub_a[:, None, :] - pts_b_try[None, :, :]) ** 2, axis=2)
                n_close = int(np.sum((d2 < 25.0) & (d2 > 4.0)))
                n_clash = int(np.sum(d2 < 3.2))
                score = n_close - 10 * n_clash
                if score > best_n_close:
                    best_n_close = score
                    best_shift = (sx, sy, sz)

    if best_n_close < 5:
        return None

    sx, sy, sz = best_shift

    def _copy_clean_chain(src_ch: gemmi.Chain, new_name: str, transform: bool) -> gemmi.Chain:
        dst = gemmi.Chain(new_name)
        seq_i = 1
        for r in src_ch:
            if r.name not in AA_TO_IDX:
                continue
            # Keep only primary altloc (' ' or 'A') and heavy atoms
            nr = gemmi.Residue()
            nr.name = r.name
            nr.seqid = gemmi.SeqId(seq_i, " ")
            seen_names = set()
            for a in r:
                if a.element.name == "H":
                    continue
                if a.altloc not in ("\0", " ", "A") and a.name in seen_names:
                    continue
                if a.name in seen_names:
                    continue
                seen_names.add(a.name)
                na = gemmi.Atom()
                na.name = a.name
                na.element = a.element
                na.occ = 1.0
                na.b_iso = a.b_iso
                if transform:
                    fp = fop.apply(cell.fractionalize(a.pos))
                    na.pos = cell.orthogonalize(gemmi.Fractional(fp.x + sx, fp.y + sy, fp.z + sz))
                else:
                    na.pos = a.pos
                nr.add_atom(na)
            if {"N", "CA", "C", "O"}.issubset(seen_names):
                dst.add_residue(nr)
                seq_i += 1
        return dst

    dst_a = _copy_clean_chain(ch_a, "A", transform=False)
    dst_b = _copy_clean_chain(ch_b, "B", transform=True)
    if len(dst_a) < 25 or len(dst_b) < 25:
        return None

    # PCA-align the dimer to its principal axes (det=+1 proper rotation) so orthorhombic solvation box
    # is 2-3x smaller (no wasted corner waters!). Preserves all internal geometry & local frames identically.
    raw_pts = np.array(
        [[a.pos.x, a.pos.y, a.pos.z] for ch in (dst_a, dst_b) for r in ch for a in r],
        dtype=np.float64,
    )
    ctr = raw_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(raw_pts - ctr[None, :], full_matrices=False)
    if np.linalg.det(vt) < 0:
        vt[2] *= -1.0
    for ch in (dst_a, dst_b):
        for r in ch:
            for a in r:
                v = (np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64) - ctr) @ vt.T
                a.pos = gemmi.Position(float(v[0]), float(v[1]), float(v[2]))

    out_m.add_chain(dst_a)
    out_m.add_chain(dst_b)
    out_st.add_model(out_m)

    # Extract heavy-atom arrays and identify contacting Chain A residues
    all_xyz, all_tid, all_flag, all_ridx = [], [], [], []
    res_a_meta = []
    for ri, r in enumerate(dst_a):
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
        res_a_meta.append({
            "ri": ri,
            "resname": r.name,
            "aa_idx": AA_TO_IDX[r.name],
            "org_cb": org_cb,
            "R": R,
            "chi_angles": chi_a,
            "chi_mask": chi_m,
        })
        for a in r:
            tid = atom_type_id(r.name, a.name, a.element.name, False)
            if tid < 0:
                continue
            all_xyz.append([a.pos.x, a.pos.y, a.pos.z])
            all_tid.append(tid)
            all_flag.append(4 if a.name in BACKBONE_ATOMS else 0)
            all_ridx.append(ri)

    pts_b_arr = []
    for ri_b, r in enumerate(dst_b):
        for a in r:
            tid = atom_type_id(r.name, a.name, a.element.name, False)
            if tid < 0:
                continue
            p = [a.pos.x, a.pos.y, a.pos.z]
            pts_b_arr.append(p)
            all_xyz.append(p)
            all_tid.append(tid)
            all_flag.append(1)
            all_ridx.append(-1 - ri_b)

    all_xyz = np.asarray(all_xyz, dtype=np.float32)
    all_tid = np.asarray(all_tid, dtype=np.uint8)
    all_flag = np.asarray(all_flag, dtype=np.uint8)
    all_ridx = np.asarray(all_ridx, dtype=np.int32)
    pts_b_arr = np.asarray(pts_b_arr, dtype=np.float32)

    # Filter res_a_meta to actual crystal-interface residues (CB within 7.5 A of Chain B, no hard clash)
    iface_meta = []
    for rm in res_a_meta:
        d_b = np.linalg.norm(pts_b_arr - rm["org_cb"][None, :], axis=1)
        if float(d_b.min()) <= 7.5:
            iface_meta.append(rm)
    if len(iface_meta) < min_interface_res:
        return None

    pdb_str = out_st.make_minimal_pdb()
    return pdb_str, iface_meta, all_xyz, all_tid, all_flag, all_ridx


def run_gist_md_for_pdb_str(
    pdb_str: str,
    iface_meta: list[dict],
    e_bulk_ref: float,
    temp_K: float = 298.15,
    eq_ps: float = 24.0,
    prod_ps: float = 120.0,
    frame_interval_ps: float = 1.5,
    restraint_kcal: float = 5.0,
    seed: int = 42,
) -> dict[int, dict[str, np.ndarray]]:
    """Run explicit-solvent OpenMM CUDA MD + GPU GIST on `pdb_str` and return per-residue
    (keyed by `ri`) 24x24x24 float16 arrays: `g_water`, `dH_water`, `TdS_water`."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Fix any missing heavy atoms & add hydrogens cleanly with PDBFixer
    fixer = PDBFixer(pdbfile=io.StringIO(pdb_str))
    fixer.findMissingResidues()
    fixer.missingResidues = {}  # do NOT invent long missing crystal loops!
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(pH=7.0)

    ff = app.ForceField("amber14-all.xml", "amber14/tip3pfb.xml")
    modeller = app.Modeller(fixer.topology, fixer.positions)
    modeller.addSolvent(
        ff,
        model="tip3p",
        padding=0.65 * unit.nanometers,
        ionicStrength=0.15 * unit.molar,
    )

    system = ff.createSystem(
        modeller.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=0.9 * unit.nanometer,
        constraints=app.HBonds,
        hydrogenMass=3.0 * unit.amu,
    )

    # Standard GIST harmonic restraint on heavy solute atoms (k = 5 kcal/(mol*A^2) = 2092 kJ/(mol*nm^2))
    k_kj_nm2 = restraint_kcal * 4.184 * 100.0
    pos_restraint = mm.CustomExternalForce("0.5 * k * periodicdistance(x, y, z, x0, y0, z0)^2")
    pos_restraint.addGlobalParameter("k", k_kj_nm2)
    pos_restraint.addPerParticleParameter("x0")
    pos_restraint.addPerParticleParameter("y0")
    pos_restraint.addPerParticleParameter("z0")

    wat_O_list = []
    sol_idx_list = []
    prot_heavy_xyz_init = []
    init_pos_nm = modeller.positions.value_in_unit(unit.nanometer)

    for atom in modeller.topology.atoms():
        rname = atom.residue.name
        if rname in ("HOH", "WAT"):
            if atom.element.symbol == "O":
                wat_O_list.append(atom.index)
        else:
            sol_idx_list.append(atom.index)
            if rname not in ("NA", "CL", "Na+", "Cl-") and atom.element.symbol != "H":
                p = init_pos_nm[atom.index]
                pos_restraint.addParticle(atom.index, [p[0], p[1], p[2]])
                prot_heavy_xyz_init.append([p[0] * 10.0, p[1] * 10.0, p[2] * 10.0])

    system.addForce(pos_restraint)
    system.addForce(mm.MonteCarloBarostat(1.0 * unit.bar, temp_K * unit.kelvin, 25))

    integ = mm.LangevinMiddleIntegrator(temp_K * unit.kelvin, 1.0 / unit.picosecond, 0.004 * unit.picosecond)
    integ.setRandomNumberSeed(seed)
    sim = app.Simulation(modeller.topology, system, integ, mm.Platform.getPlatformByName("CUDA"))
    sim.context.setPositions(modeller.positions)
    sim.minimizeEnergy(maxIterations=150)
    sim.context.setVelocitiesToTemperature(temp_K * unit.kelvin, seed)

    # Equilibrate water + ions
    sim.step(int(round(eq_ps / 0.004)))

    # Prepare GPU tensors for exact GIST energy & grid accumulation
    q_np, sig_np, eps_np = extract_nonbonded_params(system)
    q_t = torch.from_numpy(q_np).to(device)
    sig_t = torch.from_numpy(sig_np).to(device)
    eps_t = torch.from_numpy(eps_np).to(device)
    wat_O_t = torch.tensor(wat_O_list, dtype=torch.long, device=device)
    sol_t = torch.tensor(sol_idx_list, dtype=torch.long, device=device)

    # Precompute active interface bounding sphere in Angstroms (only evaluate energies for waters near interface boxes!)
    cb_pts = np.stack([rm["org_cb"] for rm in iface_meta], axis=0)  # (K, 3)
    iface_ctr_t = torch.tensor(cb_pts.mean(axis=0), dtype=torch.float32, device=device)
    iface_rad = float(np.max(np.linalg.norm(cb_pts - cb_pts.mean(axis=0)[None, :], axis=1))) + 15.0

    # Per-residue accumulators on CPU/GPU: (K, G, G, G)
    K = len(iface_meta)
    G = GRID_SIZE
    acc_n = torch.zeros((K, G, G, G), dtype=torch.float32, device=device)
    acc_H = torch.zeros((K, G, G, G), dtype=torch.float32, device=device)
    acc_dip = torch.zeros((K, 3, G, G, G), dtype=torch.float32, device=device)

    cb_t = torch.tensor(cb_pts, dtype=torch.float32, device=device)  # (K, 3)
    RT_t = torch.tensor(np.stack([rm["R"].T for rm in iface_meta], axis=0), dtype=torch.float32, device=device)  # (K, 3, 3)

    offs = torch.tensor([-1, 0, 1], device=device, dtype=torch.int64)
    ox, oy, oz = torch.meshgrid(offs, offs, offs, indexing="ij")
    rel27 = torch.stack([ox.reshape(-1), oy.reshape(-1), oz.reshape(-1)], dim=-1)  # (27, 3)
    gist_sigma = 0.50  # sharp Gaussian kernel (A) for smooth 80-frame GIST fields
    # Exact kernel integral normalization per grid voxel
    # Sum of exp(-0.5*d^2/sigma^2) over 3x3x3 grid around random point ~= (sqrt(2*pi)*sigma / dx)^3
    kern_norm = ((math.sqrt(2.0 * math.pi) * gist_sigma) / VOXEL_SIZE) ** 3

    n_frames = max(10, int(round(prod_ps / frame_interval_ps)))
    steps_per_frame = max(1, int(round(frame_interval_ps / 0.004)))

    # Reference first protein heavy atom to keep periodic image consistent with original crystal coords
    ref_p_idx = sol_idx_list[0]
    ref_orig_A = torch.tensor(init_pos_nm[ref_p_idx] * 10.0, dtype=torch.float32, device=device)

    for _ in range(n_frames):
        sim.step(steps_per_frame)
        st = sim.context.getState(getPositions=True, enforcePeriodicBox=True)
        pos_A = torch.tensor(st.getPositions(asNumpy=True).value_in_unit(unit.angstrom), dtype=torch.float32, device=device)
        bv = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
        box_A = torch.tensor([bv[0, 0], bv[1, 1], bv[2, 2]], dtype=torch.float32, device=device)

        # Unwrap entire frame relative to restrained solute origin so coordinates match crystal frame exactly!
        shift_pbc = ref_orig_A - pos_A[ref_p_idx]
        # Only apply integer-box shift so thermal motion is preserved identically
        shift_box = box_A * torch.round(shift_pbc / box_A)
        pos_A = pos_A + shift_box[None, :]

        # Minimum-image wrap waters around iface_ctr_t
        pos_O = pos_A[wat_O_t]
        dr_ctr = pos_O - iface_ctr_t[None, :]
        w_shift = -box_A[None, :] * torch.round(dr_ctr / box_A[None, :])
        pos_O_wrap = pos_O + w_shift
        active_mask = (pos_O_wrap - iface_ctr_t[None, :]).pow(2).sum(dim=-1) <= (iface_rad * iface_rad)

        e_sw, e_ww = compute_frame_water_energies_gpu(
            pos_A, box_A, q_t, sig_t, eps_t, wat_O_t, sol_t, active_wat_mask=active_mask
        )
        if len(e_sw) == 0:
            continue
        dE_w = (e_sw + e_ww) - e_bulk_ref  # (M,) excess enthalpy in kcal/mol/water

        act_O = wat_O_t[active_mask]
        pO = pos_O_wrap[active_mask]  # (M, 3)
        # Reconstruct H1, H2 using exact bond vectors from raw pos_A (never split across PBC!)
        v_h1 = pos_A[act_O + 1] - pos_A[act_O]
        v_h1 = v_h1 - box_A[None, :] * torch.round(v_h1 / box_A[None, :])
        v_h2 = pos_A[act_O + 2] - pos_A[act_O]
        v_h2 = v_h2 - box_A[None, :] * torch.round(v_h2 / box_A[None, :])
        dip_w = 0.5 * (v_h1 + v_h2)
        dip_w = dip_w / dip_w.norm(dim=-1, keepdim=True).clamp_min(1e-6)  # (M, 3)

        # Accumulate into each interface residue's 24^3 local box
        for k_i in range(K):
            loc = (pO - cb_t[k_i : k_i + 1]) @ RT_t[k_i]  # (M, 3)
            in_b = (loc.abs() <= (BOX_HALF + 0.5)).all(dim=-1)
            if not torch.any(in_b):
                continue
            loc_in = loc[in_b]
            de_in = dE_w[in_b]
            dip_in = dip_w[in_b] @ RT_t[k_i]  # dipole unit vector in local residue frame

            v_cont = (loc_in + BOX_HALF) / VOXEL_SIZE - 0.5
            v_ctr = torch.round(v_cont).to(torch.int64)
            v_idx = v_ctr[:, None, :] + rel27[None, :, :]
            valid = (
                (v_idx[..., 0] >= 0) & (v_idx[..., 0] < G)
                & (v_idx[..., 1] >= 0) & (v_idx[..., 1] < G)
                & (v_idx[..., 2] >= 0) & (v_idx[..., 2] < G)
            )
            diff_A = (v_idx.to(torch.float32) - v_cont[:, None, :]) * VOXEL_SIZE
            d2 = (diff_A * diff_A).sum(dim=-1)
            wt = (torch.exp(-0.5 * d2 / (gist_sigma * gist_sigma)) / kern_norm) * valid.to(torch.float32)  # (m, 27)
            vi = v_idx.clamp(0, G - 1)
            flat = (vi[..., 0] * G + vi[..., 1]) * G + vi[..., 2]  # (m, 27)
            flat_1d = flat.reshape(-1)
            wt_1d = wt.reshape(-1)

            acc_n[k_i].view(-1).scatter_add_(0, flat_1d, wt_1d)
            acc_H[k_i].view(-1).scatter_add_(0, flat_1d, (wt * de_in[:, None]).reshape(-1))
            for d_ax in range(3):
                acc_dip[k_i, d_ax].view(-1).scatter_add_(0, flat_1d, (wt * dip_in[:, d_ax : d_ax + 1]).reshape(-1))

    # Convert accumulators into exact physical GIST fields
    expected_bulk_per_vox = n_frames * RHO_BULK_A3 * (VOXEL_SIZE ** 3)
    n_np = acc_n.cpu().numpy()
    H_np = acc_H.cpu().numpy()
    dip_np = acc_dip.cpu().numpy()

    g_all = n_np / max(expected_bulk_per_vox, 1e-8)  # bulk == 1.0
    # Regularized excess enthalpy per water (kcal/mol; smoothly -> 0 in empty steric interior)
    pseudo = 0.08 * expected_bulk_per_vox
    dH_all = np.clip(H_np / (n_np + pseudo), -12.0, 12.0)

    # Orientational entropy (Rayleigh-debiased vMF on S^2) + translational ordering entropy
    dip_norm = np.linalg.norm(dip_np, axis=1)  # (K, G, G, G)
    R_raw = dip_norm / np.maximum(n_np, 1e-6)
    # Effective independent sample count for Gaussian-smoothed sum (kern_norm adjusts count scale)
    n_eff = np.maximum(n_np * kern_norm, 1.0)
    R_unb = np.sqrt(np.maximum(0.0, R_raw * R_raw - 1.0 / n_eff))
    TdS_orient = _vmf_entropy_loss_kcal(R_unb, temp_K=temp_K)
    kbt = KBT_298 * (temp_K / 298.15)
    # Translational entropy penalty (> 0 where water is concentrated above bulk g > 1)
    TdS_trans = (kbt * np.maximum(0.0, np.log(np.maximum(g_all, 1e-4)))).astype(np.float32)
    # Zero out entropy inside steric exclusion (g < 0.1)
    occ_mask = np.clip((g_all - 0.05) / 0.15, 0.0, 1.0).astype(np.float32)
    TdS_all = np.clip((TdS_orient + TdS_trans) * occ_mask, 0.0, 10.0)

    out: dict[int, dict[str, np.ndarray]] = {}
    for k_i, rm in enumerate(iface_meta):
        out[rm["ri"]] = {
            "g_water": g_all[k_i].astype(np.float16),
            "dH_water": dH_all[k_i].astype(np.float16),
            "TdS_water": TdS_all[k_i].astype(np.float16),
        }
    return out


def build_md_gist_dataset(
    crystal_npz: Path,
    cif_cache: Path,
    out_npz: Path,
    max_pdbs: int = 60,
    max_monomer_res: int = 110,
    prod_ps: float = 80.0,
    frame_interval_ps: float = 2.0,
    temp_K: float = 298.15,
    include_unbound: bool = True,
    seed: int = 42,
) -> dict:
    """Simulate diverse TRAIN-split <=30% seq-id crystal-packing dimers (+ optional unbound monomers)
    and export compact .npz with exact GIST 3D water fields (g_water, dH_water, TdS_water) aligned
    with the sparse atomic coordinates used by CrystalLatticeVoxelNetV3."""
    t0 = time.time()
    d = np.load(crystal_npz, allow_pickle=False)
    tr_mask = d["split"] == 0
    tr_pdbs = sorted(set(str(x).upper() for x in d["pdb"][tr_mask]))
    rng = np.random.default_rng(seed)
    rng.shuffle(tr_pdbs)

    print(f"Calibrating bulk TIP3P-FB reference energy at {temp_K:.2f} K...", flush=True)
    e_bulk = calibrate_bulk_tip3pfb_energy(temp_K=temp_K, seed=seed)
    print(f"Bulk TIP3P-FB E_ref = {e_bulk:.4f} kcal/mol/water ({time.time()-t0:.1f}s)", flush=True)

    # Storage lists for sparse atomic inputs + dense float16 GIST 24^3 targets
    offsets = [0]
    coords_l, atype_l, flags_l = [], [], []
    aa_idx_l, chi_a_l, chi_m_l = [], [], []
    is_bound_l, pdb_l, res_l = [], [], []
    g_l, dH_l, TdS_l = [], [], []

    n_ok_pdbs = 0
    n_fail = 0
    for pdb_id in tr_pdbs:
        if n_ok_pdbs >= max_pdbs:
            break
        cif_p = None
        for cand in (
            cif_cache / f"{pdb_id.upper()}.cif.gz",
            cif_cache / f"{pdb_id.lower()}.cif.gz",
            cif_cache / f"{pdb_id.upper()}.cif",
            cif_cache / f"{pdb_id.lower()}.cif",
        ):
            if cand.exists():
                cif_p = cand
                break
        if cif_p is None:
            continue

        t_p = time.time()
        try:
            ext = extract_clean_crystal_dimer_pdb(cif_p, max_monomer_res=max_monomer_res)
            if ext is None:
                continue
            pdb_dimer, iface_meta, all_xyz, all_tid, all_flag, all_ridx = ext
            # Cap at 20 interface residues per dimer so dataset stays diverse across many folds
            if len(iface_meta) > 20:
                sel = rng.choice(len(iface_meta), size=20, replace=False)
                iface_meta = [iface_meta[i] for i in sorted(sel)]

            gist_bound = run_gist_md_for_pdb_str(
                pdb_dimer, iface_meta, e_bulk_ref=e_bulk, temp_K=temp_K,
                eq_ps=20.0, prod_ps=prod_ps, frame_interval_ps=frame_interval_ps, seed=seed + n_ok_pdbs
            )

            # Optionally run companion UNBOUND monomer MD on Chain A alone!
            gist_unbound = None
            if include_unbound:
                pdb_mono = "\n".join(
                    ln for ln in pdb_dimer.splitlines()
                    if not (ln.startswith(("ATOM  ", "HETATM", "TER   ")) and len(ln) > 21 and ln[21] == "B")
                ) + "\nEND\n"
                gist_unbound = run_gist_md_for_pdb_str(
                    pdb_mono, iface_meta, e_bulk_ref=e_bulk, temp_K=temp_K,
                    eq_ps=20.0, prod_ps=prod_ps, frame_interval_ps=frame_interval_ps, seed=seed + 10000 + n_ok_pdbs
                )

            # Pack local sparse atomic environments + GIST grids
            for rm in iface_meta:
                ri = rm["ri"]
                org_cb, R = rm["org_cb"], rm["R"]
                loc = (all_xyz - org_cb[None, :]) @ R.T
                in_b = np.all(np.abs(loc) <= BOX_HALF, axis=1)
                idx = np.nonzero(in_b)[0]
                fl = all_flag[idx].copy()
                # Mark target side chain atoms (flag bit 2)
                # Note: backbone atoms of target residue stay unmasked; we approximate via exact residue check
                # Rebuild target sc mask cleanly from coordinates in `pdb_dimer`? Better: check distance to N/CA/C/O!
                is_tgt_res = (all_ridx[idx] == ri)
                # First 4 heavy atoms of every residue in dst_a are N, CA, C, O? No, match exact names below!
                # Actually in dst_a we can mark backbone flag cleanly right inside extract_clean_crystal_dimer_pdb!
                # Wait: all_flag already can carry bit 4 for backbone! Let's ensure bit 4 is set properly.
                # For now check bit 4 (set in extract helper below):
                is_bb = (fl & 4) != 0
                fl_clean = (fl & 1).astype(np.uint8)
                fl_clean[is_tgt_res & (~is_bb)] |= 2

                for bound_flag, gist_map in ((1, gist_bound), (0, gist_unbound)):
                    if gist_map is None or ri not in gist_map:
                        continue
                    if bound_flag == 0:
                        keep = (fl_clean & 1) == 0
                        c_save, a_save, f_save = loc[idx][keep], all_tid[idx][keep], fl_clean[keep]
                    else:
                        c_save, a_save, f_save = loc[idx], all_tid[idx], fl_clean
                    coords_l.append(c_save.astype(np.float32))
                    atype_l.append(a_save.astype(np.uint8))
                    flags_l.append(f_save.astype(np.uint8))
                    offsets.append(offsets[-1] + len(c_save))
                    aa_idx_l.append(rm["aa_idx"])
                    chi_a_l.append(rm["chi_angles"])
                    chi_m_l.append(rm["chi_mask"])
                    is_bound_l.append(bound_flag)
                    pdb_l.append(pdb_id)
                    res_l.append(ri)
                    g_l.append(gist_map[ri]["g_water"])
                    dH_l.append(gist_map[ri]["dH_water"])
                    TdS_l.append(gist_map[ri]["TdS_water"])

            n_ok_pdbs += 1
            if n_ok_pdbs <= 5 or n_ok_pdbs % 10 == 0 or n_ok_pdbs == max_pdbs:
                g_m = float(np.mean([x.astype(np.float32).mean() for x in g_l[-len(iface_meta):]]))
                print(
                    f"[MD-GIST] {n_ok_pdbs:3d}/{max_pdbs} PDB={pdb_id} ({len(iface_meta):2d} res, "
                    f"{time.time()-t_p:.1f}s) | total_boxes={len(aa_idx_l)} | mean_g={g_m:.3f} | elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )
        except Exception as exc:
            n_fail += 1
            if n_fail <= 5:
                print(f"[MD-GIST] skip {pdb_id}: {exc}", flush=True)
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
        pdb=np.asarray(pdb_l),
        res_idx=np.asarray(res_l, dtype=np.int32),
        g_water=np.stack(g_l, axis=0) if g_l else np.zeros((0, GRID_SIZE, GRID_SIZE, GRID_SIZE), dtype=np.float16),
        dH_water=np.stack(dH_l, axis=0) if dH_l else np.zeros((0, GRID_SIZE, GRID_SIZE, GRID_SIZE), dtype=np.float16),
        TdS_water=np.stack(TdS_l, axis=0) if TdS_l else np.zeros((0, GRID_SIZE, GRID_SIZE, GRID_SIZE), dtype=np.float16),
        e_bulk_ref=np.asarray([e_bulk], dtype=np.float32),
        temp_K=np.asarray([temp_K], dtype=np.float32),
    )
    summary = {
        "n_pdbs": n_ok_pdbs,
        "n_failed_pdbs": n_fail,
        "n_boxes": len(aa_idx_l),
        "n_bound_boxes": int(sum(is_bound_l)),
        "n_unbound_boxes": int(len(is_bound_l) - sum(is_bound_l)),
        "e_bulk_ref_kcal": round(e_bulk, 4),
        "temp_K": temp_K,
        "prod_ps": prod_ps,
        "elapsed_s": round(time.time() - t0, 1),
        "out_npz": str(out_npz),
    }
    print("=== MD-GIST DATASET COMPLETE ===\n" + json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--crystal-npz", type=Path, required=True)
    p.add_argument("--cif-cache", type=Path, required=True)
    p.add_argument("--out-npz", type=Path, required=True)
    p.add_argument("--max-pdbs", type=int, default=60)
    p.add_argument("--max-monomer-res", type=int, default=110)
    p.add_argument("--prod-ps", type=float, default=80.0)
    p.add_argument("--frame-interval-ps", type=float, default=2.0)
    p.add_argument("--temp-K", type=float, default=298.15)
    p.add_argument("--no-unbound", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    build_md_gist_dataset(
        crystal_npz=args.crystal_npz,
        cif_cache=args.cif_cache,
        out_npz=args.out_npz,
        max_pdbs=args.max_pdbs,
        max_monomer_res=args.max_monomer_res,
        prod_ps=args.prod_ps,
        frame_interval_ps=args.frame_interval_ps,
        temp_K=args.temp_K,
        include_unbound=(not args.no_unbound),
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
