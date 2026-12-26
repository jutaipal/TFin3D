"""PFMC2 v0.3 measured 3D DBD steric envelope (Row 24) and per-column groove occlusion (Rows 25-27).

Computes steric hindrance descriptors directly from observed protein & DNA heavy-atom coordinates
in the exact motif B-DNA cylindrical frame (origin, basis) established by `dna_motif_vector.py`:

  Row 24 (8 tab-separated numbers, or ND):
    n_heavy_atoms, rg_A, r90_A, z_min_bp, z_max_bp, r_min_A, r_max_A, phi_half_span_deg

  Row 25 (W tab-separated numbers, or ND):
    per-column min protein heavy-atom distance (A) to major-groove base atoms (fwd + rev paired nt)
  Row 26 (W tab-separated numbers, or ND):
    per-column min protein heavy-atom distance (A) to minor-groove base atoms (fwd + rev paired nt)
  Row 27 (W tab-separated numbers, or ND):
    per-column min protein heavy-atom distance (A) to sugar-phosphate backbone atoms (fwd + rev paired nt)

Pure NumPy (no PyTorch dependency); strictly additive to PFMC2 v0.2 rows 1-23.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np

B_RISE = 3.4
B_TWIST = 360.0 / 10.5

# Standard DNA heavy-atom groove classification (following Olson/DNAproDB/Jolma conventions).
MAJOR_GROOVE_ATOMS: dict[str, frozenset[str]] = {
    'DA': frozenset({'N6', 'N7', 'C8', 'C6', 'C5'}),
    'DG': frozenset({'O6', 'N7', 'C8', 'C6', 'C5'}),
    'DC': frozenset({'N4', 'C5', 'C6', 'C4'}),
    'DT': frozenset({'O4', 'C7', 'C5M', 'C5', 'C6', 'C4'}),
    'A': frozenset({'N6', 'N7', 'C8', 'C6', 'C5'}),
    'G': frozenset({'O6', 'N7', 'C8', 'C6', 'C5'}),
    'C': frozenset({'N4', 'C5', 'C6', 'C4'}),
    'T': frozenset({'O4', 'C7', 'C5M', 'C5', 'C6', 'C4'}),
}
MINOR_GROOVE_ATOMS: dict[str, frozenset[str]] = {
    'DA': frozenset({'N3', 'C2', 'N1', 'C4'}),
    'DG': frozenset({'N2', 'N3', 'C2', 'C4'}),
    'DC': frozenset({'O2', 'N3', 'C2'}),
    'DT': frozenset({'O2', 'C2', 'N3'}),
    'A': frozenset({'N3', 'C2', 'N1', 'C4'}),
    'G': frozenset({'N2', 'N3', 'C2', 'C4'}),
    'C': frozenset({'O2', 'N3', 'C2'}),
    'T': frozenset({'O2', 'C2', 'N3'}),
}
BACKBONE_ATOMS: frozenset[str] = frozenset({
    'P', 'OP1', 'OP2', 'O1P', 'O2P', "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'",
})


@dataclass(frozen=True)
class StericEnvelope:
    n_heavy_atoms: int
    rg_A: float
    r90_A: float
    z_min_bp: float
    z_max_bp: float
    r_min_A: float
    r_max_A: float
    phi_half_span_deg: float

    def to_row24(self) -> str:
        vals = [
            str(int(self.n_heavy_atoms)),
            f'{self.rg_A:.4f}',
            f'{self.r90_A:.4f}',
            f'{self.z_min_bp:.4f}',
            f'{self.z_max_bp:.4f}',
            f'{self.r_min_A:.4f}',
            f'{self.r_max_A:.4f}',
            f'{self.phi_half_span_deg:.4f}',
        ]
        return '\t'.join(vals)

    @classmethod
    def from_row24(cls, line: str) -> StericEnvelope | None:
        toks = line.strip().split('\t')
        if len(toks) < 8 or any(t == 'ND' for t in toks[:8]):
            return None
        return cls(
            n_heavy_atoms=int(round(float(toks[0]))),
            rg_A=float(toks[1]),
            r90_A=float(toks[2]),
            z_min_bp=float(toks[3]),
            z_max_bp=float(toks[4]),
            r_min_A=float(toks[5]),
            r_max_A=float(toks[6]),
            phi_half_span_deg=float(toks[7]),
        )


@dataclass(frozen=True)
class GrooveOcclusion:
    major_min_dist_A: np.ndarray     # (W,) float64 (NaN = unobserved/ND)
    minor_min_dist_A: np.ndarray     # (W,) float64 (NaN = unobserved/ND)
    backbone_min_dist_A: np.ndarray  # (W,) float64 (NaN = unobserved/ND)

    def to_rows25_27(self) -> list[str]:
        def _fmt(arr: np.ndarray) -> str:
            return '\t'.join('ND' if not np.isfinite(v) else f'{float(v):.3f}' for v in arr)
        return [_fmt(self.major_min_dist_A), _fmt(self.minor_min_dist_A), _fmt(self.backbone_min_dist_A)]

    @classmethod
    def from_rows25_27(cls, lines: list[str], width: int) -> GrooveOcclusion | None:
        if len(lines) < 3:
            return None

        def _parse(line: str) -> np.ndarray:
            toks = line.strip().split('\t')
            out = np.full(width, np.nan, dtype=np.float64)
            for j, tok in enumerate(toks[:width]):
                if tok != 'ND':
                    out[j] = float(tok)
            return out

        return cls(
            major_min_dist_A=_parse(lines[0]),
            minor_min_dist_A=_parse(lines[1]),
            backbone_min_dist_A=_parse(lines[2]),
        )


def _circular_diff_deg(a: np.ndarray, b: float) -> np.ndarray:
    return (a - b + 180.0) % 360.0 - 180.0


def compute_steric_envelope(
    protein_heavy_xyz: np.ndarray,
    origin: np.ndarray,
    basis: np.ndarray,
    com_phi_deg: float | None = None,
    paired_z: np.ndarray | None = None,
    paired_columns: np.ndarray | None = None,
) -> StericEnvelope:
    """Compute Row 24 DBD 3D steric envelope in the motif B-DNA cylindrical frame.

    Args:
      protein_heavy_xyz: (N, 3) heavy-atom Cartesian coordinates (Å) of the contacting protein chain.
      origin:            (3,) B-DNA motif base-1 origin (Å).
      basis:             (3, 3) orthonormal rows [ex, ey, ez] from `base_frame`.
      com_phi_deg:       optional reference azimuth (deg) from Row 17; if None, computed from mean xy.
      paired_z:          optional paired bp z-projections for exact piecewise-linear axial_to_pfm.
      paired_columns:    optional paired 1-based PFM column indices corresponding to paired_z.
    """
    pts = np.asarray(protein_heavy_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError('protein_heavy_xyz must be a non-empty (N, 3) array')

    local = (pts - np.asarray(origin, dtype=np.float64)) @ np.asarray(basis, dtype=np.float64).T
    com_loc = local.mean(axis=0)
    dists_com = np.linalg.norm(local - com_loc[None, :], axis=1)
    rg_A = float(np.sqrt(np.mean(dists_com ** 2)))
    r90_A = float(np.percentile(dists_com, 90.0))

    r_vals = np.hypot(local[:, 0], local[:, 1])
    z_vals = local[:, 2]
    if paired_z is not None and paired_columns is not None and len(paired_z) >= 2:
        pz = np.asarray(paired_z, dtype=np.float64)
        pc = np.asarray(paired_columns, dtype=np.float64)
        z_bp = np.interp(z_vals, pz, pc)
        z_bp = np.where(z_vals < pz[0], pc[0] + (z_vals - pz[0]) / B_RISE, z_bp)
        z_bp = np.where(z_vals > pz[-1], pc[-1] + (z_vals - pz[-1]) / B_RISE, z_bp)
    else:
        z_bp = 1.0 + z_vals / B_RISE

    z_min_bp = float(np.percentile(z_bp, 5.0))
    z_max_bp = float(np.percentile(z_bp, 95.0))
    r_min_A = float(np.percentile(r_vals, 5.0))
    r_max_A = float(np.percentile(r_vals, 95.0))

    # Angular half-span around reference azimuth (using atoms with r > 1.0 A so angle is well-defined).
    if com_phi_deg is None or not math.isfinite(com_phi_deg):
        com_phi_deg = float(np.degrees(np.arctan2(com_loc[1], com_loc[0])) % 360.0)
    valid_r = r_vals > 1.0
    if np.any(valid_r):
        phis = np.degrees(np.arctan2(local[valid_r, 1], local[valid_r, 0])) % 360.0
        dphi = np.abs(_circular_diff_deg(phis, com_phi_deg))
        phi_half_span = float(np.percentile(dphi, 90.0))
    else:
        phi_half_span = 180.0

    return StericEnvelope(
        n_heavy_atoms=int(len(pts)),
        rg_A=rg_A,
        r90_A=r90_A,
        z_min_bp=z_min_bp,
        z_max_bp=z_max_bp,
        r_min_A=r_min_A,
        r_max_A=r_max_A,
        phi_half_span_deg=min(180.0, max(5.0, phi_half_span)),
    )


def compute_groove_occlusion(
    protein_heavy_xyz: np.ndarray,
    motif_width: int,
    column_residues: dict[int, list[tuple[str, dict[str, np.ndarray]]]],
) -> GrooveOcclusion:
    """Compute Rows 25-27 per-column min heavy-atom distance (A) to major, minor, and backbone DNA atoms.

    Args:
      protein_heavy_xyz: (N, 3) protein heavy atoms (A).
      motif_width:       PFM width W.
      column_residues:   mapping 1-based motif column c in 1..W -> list of (resname, {atom_name: xyz})
                         for the observed forward and/or paired reverse nucleotides at column c.
    """
    pts = np.asarray(protein_heavy_xyz, dtype=np.float64)
    maj = np.full(motif_width, np.nan, dtype=np.float64)
    min_g = np.full(motif_width, np.nan, dtype=np.float64)
    bb = np.full(motif_width, np.nan, dtype=np.float64)

    def _min_dist(atom_coords: list[np.ndarray]) -> float:
        if not atom_coords or len(pts) == 0:
            return float('nan')
        arr = np.asarray(atom_coords, dtype=np.float64)
        diff = arr[:, None, :] - pts[None, :, :]
        return float(np.sqrt(np.min(np.sum(diff * diff, axis=-1))))

    for col_1based in range(1, motif_width + 1):
        entries = column_residues.get(col_1based, [])
        if not entries:
            continue
        maj_pts, min_pts, bb_pts = [], [], []
        for resname, atom_map in entries:
            rn = resname.strip().upper()
            maj_set = MAJOR_GROOVE_ATOMS.get(rn, frozenset())
            min_set = MINOR_GROOVE_ATOMS.get(rn, frozenset())
            for aname, xyz in atom_map.items():
                an = aname.strip().upper()
                if an in maj_set:
                    maj_pts.append(xyz)
                elif an in min_set:
                    min_pts.append(xyz)
                elif an in BACKBONE_ATOMS:
                    bb_pts.append(xyz)
        maj[col_1based - 1] = _min_dist(maj_pts)
        min_g[col_1based - 1] = _min_dist(min_pts)
        bb[col_1based - 1] = _min_dist(bb_pts)

    return GrooveOcclusion(major_min_dist_A=maj, minor_min_dist_A=min_g, backbone_min_dist_A=bb)
