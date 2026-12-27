#!/usr/bin/env python3
"""Crystal-derived 3D C=10 structural nucleosome footprint & 159-TF clash atlas for TFin3D.

Extracts the 3D steric occupancy of a nucleosome core particle directly from an mmCIF crystal
structure (default: PDB 1KX5, 1.9 A X-ray structure of the 147-bp nucleosome core particle,
Davey et al. 2002, PMID 12054822) in the EXACT local base-pair cylindrical C=10 coordinate
frame used by pfmc2/footprint.py, pfmc2/diff_footprint.py, and pfmc2/torch_diff_footprint.py:

  Channels 0..3 (inner DNA-surface shell, <= 4.5 A heavy-atom contact):
    0: Major-groove base atoms
    1: Minor-groove base atoms
    2: Forward-strand sugar-phosphate backbone
    3: Reverse-strand sugar-phosphate backbone
  Channels 4..9 (outer body shell, 6 azimuthal 60-deg sectors in local base-pair frame):
    4: 0 deg, 5: 60 deg, 6: 120 deg, 7: 180 deg, 8: 240 deg, 9: 300 deg
    (0 deg = C1'_fwd -> C1'_rev perpendicular to local helical axis ez(d); right-handed).

Separates the nucleosome into three biophysically distinct [10, 147] steric layers across
dyad-centered positions d in [-73, +73]:
  - F_core : Histone H3/H4 tetrasome core (chains A, B, E, F in 1KX5)
  - F_arm  : Histone H2A/H2B outer dimers (chains C, D, G, H in 1KX5; outer ~36-bp peelable wrap)
  - F_gyre : Neighboring DNA superhelical gyre (|d_atom - d| >= 40 bp, within 28 A in 3D space)

Because the DNA helix twists ~34.3 deg/bp while the histone octamer stays on the inside of
the superhelix, the projected [10, 147] footprint automatically captures:
  1. Exact 10.5-bp inward minor-groove contacts at SHL +/-0.5..+/-6.5,
  2. Open solvent-exposed outer sectors (~180 deg) permitting periodic pioneer TF binding,
  3. The physical core-vs-arm boundary near |d| ~= 36 bp (H3/H4 vs H2A/H2B),
  4. The second-gyre steric wall inside the central wrap that clears near the outer ends.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from diff_footprint import (
    N_CHANNELS,
    N_GROOVE_CH,
    N_SECTOR_CH,
    RC_PERM_10,
    SECTOR_ANGLES_DEG,
    params_from_pfmc2_footprint,
    render_kernels_forward_and_cache,
)
from dna_motif_vector import B_RISE, B_TWIST, unit
from footprint import BB_ATOMS, MAJ_PUR, MAJ_PYR, MIN_PUR, MIN_PYR, PURINES

# Standard 1KX5 chain assignments (Davey et al. 2002, J Mol Biol 319:1097-1113, PMID 12054822).
DEFAULT_1KX5_CHAINS = {
    "dna_fwd": "I",
    "dna_rev": "J",
    "core_histones": ("A", "B", "E", "F"),  # H3 (A, E) + H4 (B, F) tetrasome
    "arm_histones": ("C", "D", "G", "H"),   # H2A (C, G) + H2B (D, H) dimers
}

# Globular histone fold + structured core residue ranges in 1KX5 (excludes disordered terminal tails).
HISTONE_FOLD_RANGES_1KX5 = {
    "A": (37, 135), "E": (37, 135),  # H3 (tail 1..36)
    "B": (20, 102), "F": (20, 102),  # H4 (tail 1..19)
    "C": (14, 118), "G": (14, 118),  # H2A (N-tail 1..13, C-tail 119..128)
    "D": (28, 122), "H": (28, 122),  # H2B (tail 1..27)
}


def parse_mmcif_atoms(cif_path: Path, model_num: str = "1") -> dict[str, dict[int, tuple[str, dict[str, np.ndarray]]]]:
    """Lightweight pure-Python mmCIF _atom_site parser (heavy ATOM records only, altloc '.'/'A')."""
    chains: dict[str, dict[int, tuple[str, dict[str, np.ndarray]]]] = defaultdict(dict)
    lines = cif_path.read_text().splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip() == "loop_":
            i += 1
            hdr = []
            while i < len(lines) and lines[i].strip().startswith("_"):
                hdr.append(lines[i].strip())
                i += 1
            if hdr and hdr[0].startswith("_atom_site."):
                idx = {h: k for k, h in enumerate(hdr)}
                g_i = idx["_atom_site.group_PDB"]
                el_i = idx["_atom_site.type_symbol"]
                at_i = idx["_atom_site.label_atom_id"]
                alt_i = idx["_atom_site.label_alt_id"]
                res_i = idx["_atom_site.label_comp_id"]
                ch_i = idx["_atom_site.auth_asym_id"]
                seq_i = idx["_atom_site.auth_seq_id"]
                x_i, y_i, z_i = idx["_atom_site.Cartn_x"], idx["_atom_site.Cartn_y"], idx["_atom_site.Cartn_z"]
                mod_i = idx["_atom_site.pdbx_PDB_model_num"]
                while i < len(lines):
                    s = lines[i].strip()
                    if not s or s.startswith("#") or s.startswith("loop_") or s.startswith("_"):
                        break
                    toks = s.split()
                    if len(toks) >= len(hdr) and toks[mod_i] == model_num and toks[g_i] == "ATOM":
                        if toks[alt_i] in (".", "A", "?") and toks[el_i] != "H":
                            ch = toks[ch_i]
                            sq = int(toks[seq_i])
                            rn = toks[res_i].upper()
                            at = toks[at_i].strip('"')
                            xyz = np.array([float(toks[x_i]), float(toks[y_i]), float(toks[z_i])], dtype=np.float64)
                            if sq not in chains[ch]:
                                chains[ch][sq] = (rn, {})
                            chains[ch][sq][1][at] = xyz
                    i += 1
                continue
        i += 1
    return dict(chains)


def _split_nt_atoms(res_name: str, amap: dict[str, np.ndarray]):
    is_pur = res_name in PURINES
    maj_set = MAJ_PUR if is_pur else MAJ_PYR
    min_set = MIN_PUR if is_pur else MIN_PYR
    maj = np.array([xyz for an, xyz in amap.items() if an in maj_set], dtype=np.float64).reshape(-1, 3)
    mn = np.array([xyz for an, xyz in amap.items() if an in min_set], dtype=np.float64).reshape(-1, 3)
    bb = np.array([xyz for an, xyz in amap.items() if an in BB_ATOMS], dtype=np.float64).reshape(-1, 3)
    return maj, mn, bb


def _collect_chain_coords(
    chains: dict,
    chain_ids: tuple[str, ...],
    fold_ranges: dict[str, tuple[int, int]] | None = None,
) -> np.ndarray:
    pts = []
    for ch in chain_ids:
        if ch not in chains:
            continue
        rlim = fold_ranges.get(ch) if fold_ranges is not None else None
        for sq, (_, amap) in chains[ch].items():
            if rlim is not None and not (rlim[0] <= sq <= rlim[1]):
                continue
            for xyz in amap.values():
                pts.append(xyz)
    return np.asarray(pts, dtype=np.float64).reshape(-1, 3)


def _project_component_to_c10(
    pts: np.ndarray,
    bp_origins: np.ndarray,
    ex: np.ndarray,
    ey: np.ndarray,
    ez: np.ndarray,
    dna_groups: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    contact_cutoff_A: float = 4.5,
    slab_half_z_A: float = 2.5,
    r_min_body_A: float = 4.0,
    r_max_body_A: float = 28.0,
    sector_sat_atoms: float = 3.0,
    per_bp_pts: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Project a set of 3D heavy atoms into the local C=10 cylindrical frame across L base pairs."""
    L = len(bp_origins)
    F_raw = np.zeros((N_CHANNELS, L), dtype=np.float64)
    sec_rad = np.deg2rad(SECTOR_ANGLES_DEG)
    sec_cos = np.cos(sec_rad)
    sec_sin = np.sin(sec_rad)
    # 60-deg sector half-width = 30 deg -> cos(30 deg) = 0.866, smoothed over ~10 deg edge
    cos_half = math.cos(math.radians(30.0))

    for i in range(L):
        p_use = per_bp_pts[i] if per_bp_pts is not None else pts
        if len(p_use) == 0:
            continue
        # Fast bounding-box prefilter around bp_origins[i]
        rel = p_use - bp_origins[i]
        d2 = np.einsum("ij,ij->i", rel, rel)
        near = p_use[d2 <= (r_max_body_A + 12.0) ** 2]
        if len(near) == 0:
            continue

        # 1) Inner groove & backbone shell (<= contact_cutoff_A to DNA moiety atoms)
        maj_a, min_a, fbb_a, rbb_a = dna_groups[i]
        for ch_idx, grp in enumerate((maj_a, min_a, fbb_a, rbb_a)):
            if len(grp) == 0:
                continue
            # Minimum distance from any moiety atom to any component heavy atom
            diff = grp[:, None, :] - near[None, :, :]
            min_d = float(np.sqrt(np.min(np.einsum("ijk,ijk->ij", diff, diff))))
            if min_d <= contact_cutoff_A:
                F_raw[ch_idx, i] = 1.0
            elif min_d < contact_cutoff_A + 1.5:
                # Smooth 1.5 A falloff for near-contact steric boundary
                F_raw[ch_idx, i] = float(max(0.0, 1.0 - (min_d - contact_cutoff_A) / 1.5))

        # 2) Outer protein/DNA body shell in 6 local azimuthal sectors
        rel_n = near - bp_origins[i]
        zl = rel_n @ ez[i]
        xl = rel_n @ ex[i]
        yl = rel_n @ ey[i]
        rl = np.sqrt(xl * xl + yl * yl)
        in_slab = (np.abs(zl) <= slab_half_z_A) & (rl >= r_min_body_A) & (rl <= r_max_body_A)
        if not np.any(in_slab):
            continue
        ux = xl[in_slab] / rl[in_slab]
        uy = yl[in_slab] / rl[in_slab]
        # Soft sector membership per atom: dot >= cos(30 deg) -> inside sector
        dots = ux[:, None] * sec_cos[None, :] + uy[:, None] * sec_sin[None, :]  # [N_slab, 6]
        w_sec = 1.0 / (1.0 + np.exp(-np.clip((dots - cos_half) / 0.08, -30.0, 30.0)))
        # Saturating density occupancy in [0, 1] per sector (3+ heavy atoms -> ~0.63..1.0)
        counts = w_sec.sum(axis=0)
        F_raw[N_GROOVE_CH:, i] = 1.0 - np.exp(-counts / float(sector_sat_atoms))

    return F_raw


def rc_symmetrize_c10(F: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return (0.5*(F + rc(F)), raw_rc_corr, raw_rc_mad) for a [10, L] kernel."""
    F_rc = F[RC_PERM_10, ::-1]
    corr = float(np.corrcoef(F.ravel(), F_rc.ravel())[0, 1]) if F.std() > 1e-12 else 1.0
    mad = float(np.mean(np.abs(F - F_rc)))
    return 0.5 * (F + F_rc), corr, mad


def extract_1kx5_nucleosome_footprint(
    cif_path: Path,
    *,
    globular_core_only: bool = True,
    gyre_seq_sep_bp: int = 40,
    contact_cutoff_A: float = 4.5,
    r_max_body_A: float = 28.0,
) -> dict:
    """Extract [10, 147] crystal nucleosome footprint layers (F_core, F_arm, F_gyre) from PDB 1KX5."""
    chains = parse_mmcif_atoms(cif_path)
    ch_i = chains[DEFAULT_1KX5_CHAINS["dna_fwd"]]
    ch_j = chains[DEFAULT_1KX5_CHAINS["dna_rev"]]

    # Verify all 147 dyad-centered base pairs d = -73..+73 (I[d] paired with antiparallel J[-d]).
    dyad_offsets = list(range(-73, 74))
    L = len(dyad_offsets)
    assert L == 147
    c1_fwd = np.zeros((L, 3), dtype=np.float64)
    c1_rev = np.zeros((L, 3), dtype=np.float64)
    dna_groups = []
    dna_all_per_bp = []
    seq_fwd = []
    c1_dists = []

    for idx, d in enumerate(dyad_offsets):
        rn_f, am_f = ch_i[d]
        rn_r, am_r = ch_j[-d]
        c1_fwd[idx] = am_f["C1'"]
        c1_rev[idx] = am_r["C1'"]
        c1_dists.append(float(np.linalg.norm(c1_rev[idx] - c1_fwd[idx])))
        seq_fwd.append(rn_f[-1])  # DA->A, DC->C, DG->G, DT->T
        maj_f, min_f, bb_f = _split_nt_atoms(rn_f, am_f)
        maj_r, min_r, bb_r = _split_nt_atoms(rn_r, am_r)
        maj = np.vstack([maj_f, maj_r]) if (len(maj_f) or len(maj_r)) else np.zeros((0, 3))
        mn = np.vstack([min_f, min_r]) if (len(min_f) or len(min_r)) else np.zeros((0, 3))
        dna_groups.append((maj, mn, bb_f, bb_r))
        dna_all_per_bp.append(np.vstack([np.array(list(am_f.values())), np.array(list(am_r.values()))]))

    # Local curved B-DNA helical frame at every bp d in [-73, +73]
    bp = 0.5 * (c1_fwd + c1_rev)  # [147, 3]
    ez = np.zeros((L, 3), dtype=np.float64)
    ex = np.zeros((L, 3), dtype=np.float64)
    ey = np.zeros((L, 3), dtype=np.float64)
    for i in range(L):
        lo = max(0, i - 1)
        hi = min(L - 1, i + 1)
        ez[i] = unit(bp[hi] - bp[lo])
        v = c1_rev[i] - c1_fwd[i]
        ex[i] = unit(v - np.dot(v, ez[i]) * ez[i])
        ey[i] = unit(np.cross(ez[i], ex[i]))

    fold_ranges = HISTONE_FOLD_RANGES_1KX5 if globular_core_only else None
    pts_core = _collect_chain_coords(chains, DEFAULT_1KX5_CHAINS["core_histones"], fold_ranges=fold_ranges)
    pts_arm = _collect_chain_coords(chains, DEFAULT_1KX5_CHAINS["arm_histones"], fold_ranges=fold_ranges)

    # Second-gyre DNA atoms: all DNA heavy atoms >= gyre_seq_sep_bp away along the 147-bp chain
    gyre_pts_per_bp = []
    for i in range(L):
        far = [dna_all_per_bp[j] for j in range(L) if abs(j - i) >= gyre_seq_sep_bp]
        gyre_pts_per_bp.append(np.vstack(far) if far else np.zeros((0, 3)))

    F_core_raw = _project_component_to_c10(
        pts_core, bp, ex, ey, ez, dna_groups,
        contact_cutoff_A=contact_cutoff_A, r_max_body_A=r_max_body_A,
    )
    F_arm_raw = _project_component_to_c10(
        pts_arm, bp, ex, ey, ez, dna_groups,
        contact_cutoff_A=contact_cutoff_A, r_max_body_A=r_max_body_A,
    )
    F_gyre_raw = _project_component_to_c10(
        np.zeros((0, 3)), bp, ex, ey, ez, dna_groups,
        contact_cutoff_A=contact_cutoff_A, r_max_body_A=r_max_body_A,
        per_bp_pts=gyre_pts_per_bp,
    )

    F_core, corr_core, mad_core = rc_symmetrize_c10(F_core_raw)
    F_arm, corr_arm, mad_arm = rc_symmetrize_c10(F_arm_raw)
    F_gyre, corr_gyre, mad_gyre = rc_symmetrize_c10(F_gyre_raw)

    # Diagnostic biophysical summaries directly from 1KX5!
    d_arr = np.array(dyad_offsets)
    m_inner = np.abs(d_arr) <= 36
    m_outer = np.abs(d_arr) > 36
    hist_min = np.maximum(F_core[1], F_arm[1])
    fft_min = np.abs(np.fft.rfft(hist_min - hist_min.mean()))
    freqs = np.fft.rfftfreq(L, d=1.0)
    top_k = int(np.argmax(fft_min[1:]) + 1)
    dom_period_min = float(1.0 / freqs[top_k])

    summary = {
        "n_bp": L,
        "c1_pair_dist_A_mean": round(float(np.mean(c1_dists)), 3),
        "c1_pair_dist_A_range": [round(float(np.min(c1_dists)), 3), round(float(np.max(c1_dists)), 3)],
        "globular_core_only": globular_core_only,
        "raw_rc_dyad_corr": {"core": round(corr_core, 4), "arm": round(corr_arm, 4), "gyre": round(corr_gyre, 4)},
        "raw_rc_dyad_mad": {"core": round(mad_core, 4), "arm": round(mad_arm, 4), "gyre": round(mad_gyre, 4)},
        "h3h4_core_body_mean_inner36_vs_outer36": [round(float(F_core[4:, m_inner].mean()), 4), round(float(F_core[4:, m_outer].mean()), 4)],
        "h2ah2b_arm_body_mean_inner36_vs_outer36": [round(float(F_arm[4:, m_inner].mean()), 4), round(float(F_arm[4:, m_outer].mean()), 4)],
        "gyre_body_mean_inner36_vs_outer36": [round(float(F_gyre[4:, m_inner].mean()), 4), round(float(F_gyre[4:, m_outer].mean()), 4)],
        "histone_minor_groove_dominant_period_bp": round(dom_period_min, 2),
        "histone_minor_groove_contact_bp_count": int((hist_min >= 0.5).sum()),
        "histone_major_groove_contact_bp_count": int((np.maximum(F_core[0], F_arm[0]) >= 0.5).sum()),
        "solvent_exposed_sector_fraction_mean": round(float((np.maximum(F_core[4:], F_arm[4:]) < 0.25).mean()), 4),
    }

    return {
        "schema_version": "pfmc2-nucleosome-3d-v0.1",
        "pdb_id": "1KX5",
        "primary_pmid": "12054822",
        "resolution_A": 1.9,
        "description": "Crystal-derived 147-bp nucleosome core particle C=10 3D footprint (H3/H4 core, H2A/H2B arms, second-gyre DNA wall)",
        "dna_sequence_fwd": "".join(seq_fwd),
        "dyad_offsets": dyad_offsets,
        "channels": ["Major", "Minor", "FwdBB", "RevBB", "Sec0", "Sec60", "Sec120", "Sec180", "Sec240", "Sec300"],
        "rc_perm_10": RC_PERM_10.tolist(),
        "summary": summary,
        "F_core": np.round(F_core, 5).tolist(),
        "F_arm": np.round(F_arm, 5).tolist(),
        "F_gyre": np.round(F_gyre, 5).tolist(),
    }


def score_159tf_clash_atlas(nuc_data: dict, atlas_compact_path: Path, half_window: int = 10) -> list[dict]:
    """Compute zero-parameter 3D C=10 TF-vs-nucleosome clash profiles for all TFs in atlas_v03."""
    atlas = json.loads(atlas_compact_path.read_text())
    entries = atlas["entries"]
    F_core = np.asarray(nuc_data["F_core"], dtype=np.float64)  # [10, 147]
    F_arm = np.asarray(nuc_data["F_arm"], dtype=np.float64)
    F_gyre = np.asarray(nuc_data["F_gyre"], dtype=np.float64)
    F_oct = np.clip(F_core + F_arm, 0.0, 1.0)
    F_tot = np.clip(F_core + F_arm + 0.7 * F_gyre, 0.0, 1.0)

    # Channel weights matching TFin3D Boltzmann clash scale (groove + body)
    ch_w = np.array([1.0, 1.0, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    L_nuc = F_tot.shape[1]  # 147
    d_grid = np.arange(-73, 74)
    m_inner = np.abs(d_grid) <= 36
    m_outer = (np.abs(d_grid) > 36) & (np.abs(d_grid) <= 66)  # stay inside 147-bp margin

    def corr_1d(F_tf_10: np.ndarray, F_n_10: np.ndarray) -> np.ndarray:
        """Normalized overlap <F_tf, F_n>(d) / sum(w * F_tf) in [0, 1] at every dyad offset d."""
        denom = float(np.sum(ch_w[:, None] * F_tf_10)) + 1e-8
        klen = F_tf_10.shape[1]
        hw = klen // 2
        F_pad = np.pad(F_n_10, ((0, 0), (hw, hw)), mode="constant")
        out = np.zeros(L_nuc, dtype=np.float64)
        for d in range(L_nuc):
            win = F_pad[:, d : d + klen]
            out[d] = float(np.sum(ch_w[:, None] * F_tf_10 * win)) / denom
        return out

    rows = []
    for e in entries:
        fp = e["footprint"]
        p = params_from_pfmc2_footprint(fp, half_window=half_window)
        F_full, _ = render_kernels_forward_and_cache(
            p["groove_logits"][None, ...],
            np.array([p["body_d_min"]]),
            np.array([p["body_d_max"]]),
            np.array([p["phi_cos"]]),
            np.array([p["phi_sin"]]),
            np.array([p["logit_h"]]),
            half_window=half_window,
        )
        c_tot = np.minimum(corr_1d(F_full[0], F_tot), corr_1d(F_full[1], F_tot))
        c_gyr = np.minimum(corr_1d(F_full[0], F_gyre), corr_1d(F_full[1], F_gyre))
        c_arm_peel = np.minimum(corr_1d(F_full[0], F_core), corr_1d(F_full[1], F_core))  # clash if outer H2A/H2B peels off!

        inner_vals = c_tot[m_inner]
        outer_vals = c_tot[m_outer]
        min_core = float(np.min(inner_vals))
        max_core = float(np.max(inner_vals))
        rot_amp = float(np.percentile(inner_vals, 90) - np.percentile(inner_vals, 10))
        mean_core = float(np.mean(inner_vals))
        mean_arm = float(np.mean(outer_vals))
        mean_arm_peeled = float(np.mean(c_arm_peel[m_outer]))
        mean_gyre_core = float(np.mean(c_gyr[m_inner]))
        phi_span = float(fp["envelope"].get("phi_span") or 120.0)

        # Structural accessibility classification (zero free parameters)
        if min_core <= 0.12 and rot_amp >= 0.25:
            sclass = "solvent_face_periodic"
        elif min_core <= 0.22:
            sclass = "partial_or_end_accessible"
        else:
            sclass = "sterically_excluded_wrapper"

        rows.append(dict(
            tf=e["tf"],
            motif_id=e["motif_id"],
            tier=e["tier"],
            phi_span_deg=round(phi_span, 1),
            mean_clash_core=round(mean_core, 4),
            min_clash_core=round(min_core, 4),
            max_clash_core=round(max_core, 4),
            rot_mod_10p5bp=round(rot_amp, 4),
            mean_clash_arm=round(mean_arm, 4),
            mean_clash_arm_peeled=round(mean_arm_peeled, 4),
            mean_gyre_clash_core=round(mean_gyre_core, 4),
            peel_relief_outer36=round(mean_core - mean_arm_peeled, 4),
            structural_class=sclass,
        ))
    rows.sort(key=lambda r: (r["min_clash_core"], r["mean_clash_core"]))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cif", type=Path, default=None, help="Path to 1KX5.cif (optional if --nuc-json exists)")
    ap.add_argument("--nuc-json", type=Path, default=None, help="Existing nucleosome_1kx5_footprint.json to reuse")
    ap.add_argument("--atlas", type=Path, default=Path("pfmc2/atlas_v03/atlas_v03_compact.json"))
    ap.add_argument("--out-nuc", type=Path, default=Path("pfmc2/atlas_v03/nucleosome_1kx5_footprint.json"))
    ap.add_argument("--out-clash-tsv", type=Path, default=Path("pfmc2/atlas_v03/nucleosome_159tf_clash_atlas.tsv"))
    ap.add_argument("--out-clash-json", type=Path, default=Path("pfmc2/atlas_v03/nucleosome_159tf_clash_atlas.json"))
    args = ap.parse_args()

    if args.nuc_json is not None and args.nuc_json.exists():
        nuc = json.loads(args.nuc_json.read_text())
    else:
        if args.cif is None:
            raise ValueError("Provide either --cif or an existing --nuc-json")
        nuc = extract_1kx5_nucleosome_footprint(args.cif, globular_core_only=True)
        args.out_nuc.parent.mkdir(parents=True, exist_ok=True)
        args.out_nuc.write_text(json.dumps(nuc, indent=2) + "\n")
    print("1KX5 3D C=10 Nucleosome Footprint Summary:")
    print(json.dumps(nuc["summary"], indent=2))

    rows = score_159tf_clash_atlas(nuc, args.atlas)
    n_unique_tfs = len({r["tf"] for r in rows})
    args.out_clash_json.write_text(
        json.dumps({"pdb_id": "1KX5", "n_tfs": len(rows), "n_unique_tfs": n_unique_tfs, "entries": rows}, indent=2) + "\n"
    )
    with args.out_clash_tsv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    from collections import Counter
    print("\n159-TF Structural Nucleosome Clash Atlas Classes:", Counter(r["structural_class"] for r in rows))
    print("\nTop 12 most solvent-face accessible (lowest min_clash_core):")
    for r in rows[:12]:
        print(f"  {r['tf']:10s} (T{r['tier']}, span={r['phi_span_deg']:5.1f}°) | min_core={r['min_clash_core']:.3f} rot_mod={r['rot_mod_10p5bp']:.3f} | core={r['mean_clash_core']:.3f} arm_peeled={r['mean_clash_arm_peeled']:.3f} gyre={r['mean_gyre_clash_core']:.3f} | {r['structural_class']}")
    print("\nTop 12 most sterically excluded / wrapping (highest min_clash_core):")
    for r in rows[-12:][::-1]:
        print(f"  {r['tf']:10s} (T{r['tier']}, span={r['phi_span_deg']:5.1f}°) | min_core={r['min_clash_core']:.3f} rot_mod={r['rot_mod_10p5bp']:.3f} | core={r['mean_clash_core']:.3f} arm_peeled={r['mean_clash_arm_peeled']:.3f} gyre={r['mean_gyre_clash_core']:.3f} | {r['structural_class']}")


if __name__ == "__main__":
    main()
