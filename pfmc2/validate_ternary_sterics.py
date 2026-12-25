"""Experimental structural validation of PFMC2 v0.3 steric envelopes on real PDB ternary co-crystals.

Evaluates five experimentally solved TF-TF-DNA ternary crystal structures from RCSB:
  - 1GT0: OCT1 (POU) + SOX2 (HMG, minor groove) on FGF4 DNA
  - 1PUF: HOXA9 (Homeodomain) + PBX1 (TALE Homeodomain) on composite Hox-PBC DNA
  - 1K78: PAX5 (Paired) + ETS1 (Ets) on mb-1 promoter DNA
  - 4L0Y: RUNX1 (Runt) + ETS1 (Ets) on TCR-alpha enhancer DNA
  - 1FOS: c-FOS + c-JUN (bZIP heterodimer) on AP-1 DNA

For each complex:
  1. Computes standalone PFMC2 v0.3 Row 17 COM, Row 24 measured DBD 3D steric envelope, and
     Rows 25-27 per-column groove/backbone occlusion directly from observed heavy atoms.
  2. Slides Protein 2 rigidly along the B-DNA helix (screw motion: +3.4 A/bp rise, +360/10.5 deg/bp
     twist) across shifts delta in [-10, +10] bp and measures exact 3D heavy-atom steric collisions
     (atomic pairs < 2.2 A) as physical ground truth.
  3. Compares `naive_1d`, `v02_sphere`, and `v03_envelope` on:
     - False-clash rate on the 5 experimentally observed co-bound complexes (delta == 0),
     - AUROC and accuracy against exact 3D heavy-atom steric clashes across all shifted offsets,
     - Self-flank clash recall (sliding each protein onto itself by |delta| = 1..3 bp).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import urllib.request
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser

from dna_motif_vector import AA, BASES, B_RISE, B_TWIST, MASS, axial_to_pfm, base_frame, unit
from steric_envelope import compute_groove_occlusion, compute_steric_envelope
from steric_kernel import Pfmc2Record, pairwise_steric_clearance

TERNARY_PANEL = [
    dict(pdb='1GT0', dna=('A', 'B'), p1=('C', 'OCT1_POU', 'POU'), p2=('D', 'SOX2_HMG', 'HMG'), window_w=10),
    dict(pdb='1PUF', dna=('D', 'E'), p1=('A', 'HOXA9', 'Homeodomain'), p2=('B', 'PBX1', 'Homeodomain'), window_w=10),
    dict(pdb='1K78', dna=('C', 'D'), p1=('A', 'PAX5', 'PAX'), p2=('B', 'ETS1', 'Ets'), window_w=10),
    dict(pdb='4L0Y', dna=('C', 'D'), p1=('A', 'RUNX1', 'Runt'), p2=('B', 'ETS1', 'Ets'), window_w=10),
    dict(pdb='1FOS', dna=('A', 'B'), p1=('E', 'FOS', 'bZIP'), p2=('F', 'JUN', 'bZIP'), window_w=10),
]


def _extract_chain_residues(model, cid: str, allowed_res: set[str]):
    out = []
    for res in model[cid]:
        rn = res.get_resname().strip().upper()
        if rn not in allowed_res:
            continue
        atoms = {}
        for atom in res:
            el = (atom.element or atom.get_name()[0]).strip().upper()
            if el == 'H':
                continue
            atoms[atom.get_name().strip().upper()] = (
                np.asarray(atom.get_coord(), dtype=np.float64),
                el,
            )
        if atoms:
            out.append((res.get_id(), rn, atoms))
    return out


def _pair_duplex(s_a, s_b):
    """Find best antiparallel paired duplex register using C1'-C1' distance in (6, 15) A."""
    rev = s_b[::-1]
    best = None
    for offset in range(-len(s_a) + 2, len(rev) - 1):
        ia = max(0, -offset)
        ib = ia + offset
        n = min(len(s_a) - ia, len(rev) - ib)
        if n < 6:
            continue
        sa, sb = s_a[ia:ia + n], rev[ib:ib + n]
        if any("C1'" not in a[2] or "C1'" not in b[2] for a, b in zip(sa, sb)):
            continue
        c1 = np.array([a[2]["C1'"][0] for a in sa])
        c2 = np.array([b[2]["C1'"][0] for b in sb])
        d = np.linalg.norm(c1 - c2, axis=1)
        if np.all((d > 6.0) & (d < 15.0)):
            cand = (n, ia, ib, sa, sb, c1, c2)
            if best is None or cand[0] > best[0]:
                best = cand
    if best is None:
        raise ValueError('No complementary paired DNA register found')
    return best


def _protein_heavy_xyz_and_com(prot_res):
    pts, weights = [], []
    for _, _, atoms in prot_res:
        for xyz, el in atoms.values():
            pts.append(xyz)
            weights.append(MASS.get(el, 12.011))
    arr = np.asarray(pts, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    return arr, np.average(arr, axis=0, weights=w)


def _rotate_translate_helix(pts: np.ndarray, origin: np.ndarray, ez: np.ndarray, delta_bp: int) -> np.ndarray:
    """Rigid-body ideal B-DNA screw motion of protein heavy atoms by delta_bp steps along ez."""
    theta = math.radians(delta_bp * B_TWIST)
    c, s = math.cos(theta), math.sin(theta)
    k = unit(ez)
    rel = pts - origin[None, :]
    # Rodrigues' rotation formula around axis k + axial rise delta_bp * B_RISE * k.
    rot = (
        rel * c
        + np.cross(k[None, :], rel) * s
        + np.outer(rel @ k, k) * (1.0 - c)
    )
    return origin[None, :] + rot + (delta_bp * B_RISE) * k[None, :]


def _atomic_clash_stats(pts1: np.ndarray, pts2: np.ndarray, cutoff_A: float = 2.2) -> tuple[float, int]:
    """Exact minimum heavy-atom distance (A) and count of clashing atom pairs < cutoff_A."""
    # Chunked pairwise distance to keep peak memory tiny.
    min_d2 = float('inf')
    n_clash = 0
    cut2 = cutoff_A * cutoff_A
    for i in range(0, len(pts1), 256):
        sub = pts1[i:i + 256]
        d2 = np.sum((sub[:, None, :] - pts2[None, :, :]) ** 2, axis=-1)
        min_d2 = min(min_d2, float(d2.min()))
        n_clash += int(np.sum(d2 < cut2))
    return math.sqrt(max(0.0, min_d2)), n_clash


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind='mergesort')
    sa = s[order]
    ranks = np.empty(s.size, dtype=np.float64)
    i = 0
    while i < s.size:
        j = i + 1
        while j < s.size and sa[j] == sa[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _build_record_for_chain(
    name: str,
    family: str,
    prot_xyz: np.ndarray,
    prot_com: np.ndarray,
    sa,
    sb,
    bp: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    ez: np.ndarray,
    window_w: int,
) -> tuple[Pfmc2Record, int]:
    """Place a window_w-bp frame centered on the protein's axial projection and build its PFMC2 v0.3 record."""
    n_bp = len(bp)
    proj_bp = (bp - bp[0]) @ ez
    proj_com = float((prot_com - bp[0]) @ ez)
    center_idx = int(np.argmin(np.abs(proj_bp - proj_com)))
    start_idx = max(0, min(n_bp - window_w, center_idx - window_w // 2))

    origin, basis, _, _ = base_frame(bp, c1, c2, ez, start_idx)
    v = basis @ (prot_com - origin)
    r_A = float(np.hypot(v[0], v[1]))
    phi_deg = float(np.degrees(np.arctan2(v[1], v[0])) % 360.0) if r_A > 1e-8 else 0.0
    paired_z = (bp - origin) @ ez
    paired_cols = 1.0 + np.arange(n_bp) - start_idx
    monotonic = bool(np.all(np.diff(paired_z) > 0))
    if monotonic:
        pfm_pos = float(axial_to_pfm(v[2], paired_z, paired_cols))
        env = compute_steric_envelope(
            prot_xyz, origin, basis, com_phi_deg=phi_deg, paired_z=paired_z, paired_columns=paired_cols
        )
    else:
        pfm_pos = float(1.0 + v[2] / B_RISE)
        env = compute_steric_envelope(
            prot_xyz, origin, basis, com_phi_deg=phi_deg, paired_z=None, paired_columns=None
        )
    col_res = {}
    for col in range(1, window_w + 1):
        idx = start_idx + col - 1
        if 0 <= idx < n_bp:
            a_rn, a_atoms = sa[idx][1], {k: v[0] for k, v in sa[idx][2].items()}
            b_rn, b_atoms = sb[idx][1], {k: v[0] for k, v in sb[idx][2].items()}
            col_res[col] = [(a_rn, a_atoms), (b_rn, b_atoms)]
    occ = compute_groove_occlusion(prot_xyz, window_w, col_res)

    rec = Pfmc2Record(
        name=name,
        counts=np.ones((4, window_w), dtype=np.float64),
        width=window_w,
        pfm_position=pfm_pos,
        phi_deg=phi_deg,
        r_A=r_A,
        z_A=float(v[2]),
        major_base_hb=(occ.major_min_dist_A <= 3.5).astype(np.float64),
        minor_base_hb=(occ.minor_min_dist_A <= 3.5).astype(np.float64),
        format_version='0.3',
        envelope=env,
        occlusion=occ,
        family=family,
    )
    return rec, start_idx


def main() -> None:
    p = argparse.ArgumentParser(description='Validate PFMC2 v0.3 steric envelopes on real PDB ternary co-crystals')
    p.add_argument('--cache-dir', type=Path, default=Path('/tmp/ternary_pdb_cache'))
    p.add_argument('--out-dir', type=Path, default=Path(__file__).resolve().parent / 'steric_validation')
    p.add_argument('--clash-atoms-thr', type=int, default=15, help='Heavy-atom pairs < 2.2 A defining true steric clash')
    args = p.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    parser = MMCIFParser(QUIET=True)
    all_rows = []
    cobound_rows = []
    envelopes_out = []

    for spec in TERNARY_PANEL:
        pid = spec['pdb']
        cif_path = args.cache_dir / f'{pid}.cif'
        if not cif_path.exists():
            urllib.request.urlretrieve(f'https://files.rcsb.org/download/{pid}.cif', cif_path)
        model = parser.get_structure(pid, str(cif_path))[0]
        sa_full = _extract_chain_residues(model, spec['dna'][0], set(BASES.keys()))
        sb_full = _extract_chain_residues(model, spec['dna'][1], set(BASES.keys()))
        n_bp, _, _, sa, sb, c1, c2 = _pair_duplex(sa_full, sb_full)
        bp = 0.5 * (c1 + c2)
        _, _, vh = np.linalg.svd(bp - bp.mean(axis=0), full_matrices=False)
        ez = vh[0]
        if ez @ (bp[-1] - bp[0]) < 0:
            ez = -ez

        p1_res = _extract_chain_residues(model, spec['p1'][0], AA)
        p2_res = _extract_chain_residues(model, spec['p2'][0], AA)
        xyz1, com1 = _protein_heavy_xyz_and_com(p1_res)
        xyz2, com2 = _protein_heavy_xyz_and_com(p2_res)

        rec1, start1 = _build_record_for_chain(spec['p1'][1], spec['p1'][2], xyz1, com1, sa, sb, bp, c1, c2, ez, spec['window_w'])
        rec2, start2 = _build_record_for_chain(spec['p2'][1], spec['p2'][2], xyz2, com2, sa, sb, bp, c1, c2, ez, spec['window_w'])
        dp_obs = start2 - start1
        axis_origin = bp[0]

        for rec, tag in ((rec1, 'p1'), (rec2, 'p2')):
            envelopes_out.append(dict(
                pdb=pid, role=tag, name=rec.name, family=rec.family,
                pfm_position=round(rec.pfm_position, 3), phi_deg=round(rec.phi_deg, 2), r_A=round(rec.r_A, 2),
                row24=rec.envelope.to_row24(),
                major_min_A=round(float(np.nanmin(rec.occlusion.major_min_dist_A)), 2),
                minor_min_A=round(float(np.nanmin(rec.occlusion.minor_min_dist_A)), 2),
                backbone_min_A=round(float(np.nanmin(rec.occlusion.backbone_min_dist_A)), 2),
            ))

        # Slide protein 2 rigidly along B-DNA helix across delta in [-10, +10] bp relative to observed co-bound pose.
        for delta in range(-10, 11):
            xyz2_shift = _rotate_translate_helix(xyz2, axis_origin, ez, delta)
            min_d, n_cl = _atomic_clash_stats(xyz1, xyz2_shift, cutoff_A=2.2)
            true_clash = int(n_cl >= args.clash_atoms_thr)
            dp_eval = dp_obs + delta

            r_1d = pairwise_steric_clearance(rec1, 0, rec2, 0, dp_eval, mode='naive_1d')
            r_v2 = pairwise_steric_clearance(rec1, 0, rec2, 0, dp_eval, mode='v02_sphere')
            r_v3 = pairwise_steric_clearance(rec1, 0, rec2, 0, dp_eval, mode='v03_envelope')

            row = dict(
                pdb=pid,
                pair=f'{rec1.name}+{rec2.name}',
                kind='cross_tf',
                delta_bp=delta,
                dp_eval=dp_eval,
                is_observed_cobound=int(delta == 0),
                exp_min_heavy_dist_A=round(min_d, 3),
                exp_clashing_atom_pairs=n_cl,
                true_atomic_clash=true_clash,
                naive_1d_clash=round(float(r_1d['clash']), 4),
                v02_sphere_clash=round(float(r_v2['clash']), 4),
                v03_envelope_clash=round(float(r_v3['clash']), 4),
                v03_clearance_A=round(float(r_v3['clearance_A']), 3),
                v03_groove_clash=int(bool(r_v3['groove_clash'])),
                v03_grazing=round(float(r_v3['grazing']), 4),
            )
            all_rows.append(row)
            if delta == 0:
                cobound_rows.append(row)

        # Also test self-flank exclusion (sliding protein 1 onto itself by |delta| = 1..3 bp).
        for delta in (-3, -2, -1, 1, 2, 3):
            xyz1_shift = _rotate_translate_helix(xyz1, axis_origin, ez, delta)
            min_d, n_cl = _atomic_clash_stats(xyz1, xyz1_shift, cutoff_A=2.2)
            true_clash = int(n_cl >= args.clash_atoms_thr)
            r_1d = pairwise_steric_clearance(rec1, 0, rec1, 0, delta, mode='naive_1d')
            r_v2 = pairwise_steric_clearance(rec1, 0, rec1, 0, delta, mode='v02_sphere')
            r_v3 = pairwise_steric_clearance(rec1, 0, rec1, 0, delta, mode='v03_envelope')
            all_rows.append(dict(
                pdb=pid,
                pair=f'{rec1.name}_self',
                kind='self_flank',
                delta_bp=delta,
                dp_eval=delta,
                is_observed_cobound=0,
                exp_min_heavy_dist_A=round(min_d, 3),
                exp_clashing_atom_pairs=n_cl,
                true_atomic_clash=true_clash,
                naive_1d_clash=round(float(r_1d['clash']), 4),
                v02_sphere_clash=round(float(r_v2['clash']), 4),
                v03_envelope_clash=round(float(r_v3['clash']), 4),
                v03_clearance_A=round(float(r_v3['clearance_A']), 3),
                v03_groove_clash=int(bool(r_v3['groove_clash'])),
                v03_grazing=round(float(r_v3['grazing']), 4),
            ))

    # Summarize metrics across all 105 cross-TF placements, 5 observed co-bound crystals, and 30 self-flanks.
    cross = [r for r in all_rows if r['kind'] == 'cross_tf']
    self_f = [r for r in all_rows if r['kind'] == 'self_flank']
    y_all = np.array([r['true_atomic_clash'] for r in all_rows], dtype=int)
    y_cross = np.array([r['true_atomic_clash'] for r in cross], dtype=int)
    y_self = np.array([r['true_atomic_clash'] for r in self_f], dtype=int)

    summary = dict(
        n_complexes=len(TERNARY_PANEL),
        n_cross_tf_placements=len(cross),
        n_cross_tf_true_clashes=int(y_cross.sum()),
        n_self_flank_placements=len(self_f),
        n_self_flank_true_clashes=int(y_self.sum()),
        methods={},
    )
    for col_k, label in [
        ('naive_1d_clash', 'naive_1d'),
        ('v02_sphere_clash', 'v02_sphere'),
        ('v03_envelope_clash', 'v03_envelope'),
    ]:
        s_all = np.array([r[col_k] for r in all_rows], dtype=np.float64)
        s_cross = np.array([r[col_k] for r in cross], dtype=np.float64)
        s_self = np.array([r[col_k] for r in self_f], dtype=np.float64)
        cb_fp = sum(1 for r in cobound_rows if r[col_k] >= 0.5)
        summary['methods'][label] = dict(
            cobound_false_clashes=f'{cb_fp}/{len(cobound_rows)}',
            cobound_false_clash_rate=round(cb_fp / len(cobound_rows), 4),
            cross_tf_auroc=round(_auroc(y_cross, s_cross) or 0.0, 4),
            cross_tf_acc=round(float(np.mean((s_cross >= 0.5) == y_cross)), 4),
            all_auroc=round(_auroc(y_all, s_all) or 0.0, 4),
            all_acc=round(float(np.mean((s_all >= 0.5) == y_all)), 4),
            self_flank_recall=round(float(np.mean(s_self[y_self == 1] >= 0.5)), 4) if (y_self == 1).any() else None,
        )

    with (args.out_dir / 'ternary_validation.tsv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()), delimiter='\t')
        w.writeheader()
        w.writerows(all_rows)
    (args.out_dir / 'ternary_summary.json').write_text(json.dumps(dict(
        summary=summary, observed_cobound=cobound_rows, measured_envelopes=envelopes_out
    ), indent=2))

    print('=== Observed co-bound ternary PDB crystals (delta == 0, true_atomic_clash == 0) ===')
    for r in cobound_rows:
        print(f"  {r['pdb']} {r['pair']:18s} dp={r['dp_eval']:+2d} exp_min_d={r['exp_min_heavy_dist_A']:5.2f}A "
              f"1D={r['naive_1d_clash']:.2f} v02_sph={r['v02_sphere_clash']:.2f} "
              f"v03_env={r['v03_envelope_clash']:.2f} (clear={r['v03_clearance_A']:+5.2f}A groove={r['v03_groove_clash']} graz={r['v03_grazing']:.2f})")
    print('\n=== Summary across 5 ternary PDB complexes (105 cross-TF + 30 self-flank placements) ===')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
