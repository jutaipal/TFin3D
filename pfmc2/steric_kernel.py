"""Pure-NumPy 3D B-DNA steric clash & grazing-contact kernel engine for PFMC2 v0.1/v0.2/v0.3.

Reads `.pfmc2` records (supporting v0.1 21-row, v0.2 23-row, and v0.3 27-row steric-envelope files)
and computes translation-invariant pairwise B-DNA tensors:
  - clash_kernel C[c1, c2, dp + max_dp] in [0, 1]   (steric exclusion probability)
  - grazing_kernel G[c1, c2, dp + max_dp] in [0, 1] (non-clashing grazing-contact / dimer window)
  - clearance_A D[c1, c2, dp + max_dp] in A         (signed surface clearance; <0 = penetration)

Channels are indexed c = strand * M + motif_idx (strand 0='+', strand 1='-'), matching standard
PyTorch/NumPy 1D convolution layout (2*M, 2*M, 2*max_dp + 1).
Zero PyTorch dependency; designed to be imported by downstream sequence models such as
jutaipal/self-abstracting-networks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from admc2 import Admc2DinucBlock
from steric_envelope import B_RISE, B_TWIST, GrooveOcclusion, StericEnvelope

DEFAULT_FAMILY_RG_A: dict[str, float] = {
    'Homeodomain': 10.5,
    'Ets': 11.5,
    'Forkhead': 11.5,
    'HMG': 10.0,
    'Nuclear receptor': 11.5,
    'POU': 12.0,
    'bZIP': 11.5,
    'IRF': 11.5,
    'TBX': 12.5,
    'E2F': 11.0,
    'bHLH': 11.5,
    'C2H2 ZF': 11.0,
}
DEFAULT_RG_A = 11.0


@dataclass(frozen=True)
class Pfmc2Record:
    name: str
    counts: np.ndarray                 # (4, W) float64
    width: int
    pfm_position: float
    phi_deg: float
    r_A: float
    z_A: float
    major_base_hb: np.ndarray          # (W,) float64
    minor_base_hb: np.ndarray          # (W,) float64
    format_version: str
    envelope: StericEnvelope | None = None
    occlusion: GrooveOcclusion | None = None
    dinuc: Admc2DinucBlock | None = None
    family: str = ''


def parse_pfmc2_file(path: Path | str, name: str | None = None, family: str = '') -> Pfmc2Record:
    p = Path(path)
    return parse_pfmc2_lines(p.read_text().splitlines(), name=name or p.stem, family=family)


def parse_pfmc2_lines(raw_lines: list[str], name: str = 'motif', family: str = '') -> Pfmc2Record:
    lines = [ln.rstrip('\r\n') for ln in raw_lines if ln.strip()]
    if len(lines) < 21:
        raise ValueError(f'{name}: expected >=21 PFMC2 rows, got {len(lines)}')
    counts = np.array([[float(x) for x in lines[r].split('\t')] for r in range(4)], dtype=np.float64)
    w = counts.shape[1]

    def _hb(idx: int) -> np.ndarray:
        toks = lines[idx].split('\t')
        out = np.zeros(w, dtype=np.float64)
        for j, tok in enumerate(toks[:w]):
            if tok != 'ND':
                out[j] = float(tok)
        return out

    major_hb = _hb(8) + _hb(11)
    minor_hb = _hb(9) + _hb(10)

    r17 = lines[16].split('\t')
    if any(t == 'ND' for t in r17[:3]):
        raise ValueError(f'{name}: Row 17 geometry contains ND')
    pfm_pos = float(r17[0])
    phi_deg = float(r17[1]) % 360.0
    r_A = float(r17[2])
    z_A = float(r17[3]) if len(r17) > 3 and r17[3] != 'ND' else (pfm_pos - 1.0) * B_RISE
    fmt_ver = lines[20].split('\t')[0].strip()

    env = StericEnvelope.from_row24(lines[23]) if len(lines) >= 24 else None
    occ = GrooveOcclusion.from_rows25_27(lines[24:27], w) if len(lines) >= 27 else None
    dinuc = Admc2DinucBlock.from_rows28_44(lines[27:44], w) if len(lines) >= 44 else None

    return Pfmc2Record(
        name=name,
        counts=counts,
        width=w,
        pfm_position=pfm_pos,
        phi_deg=phi_deg,
        r_A=r_A,
        z_A=z_A,
        major_base_hb=major_hb,
        minor_base_hb=minor_hb,
        format_version=fmt_ver,
        envelope=env,
        occlusion=occ,
        dinuc=dinuc,
        family=family,
    )


def global_com_xyz(rec: Pfmc2Record, pos0: float, strand: int) -> np.ndarray:
    """Exact strand-symmetric B-DNA cylindrical COM transform (A)."""
    if strand == 0:
        z = (pos0 + rec.pfm_position - 1.0) * B_RISE
        phi = math.radians(pos0 * B_TWIST + rec.phi_deg)
    else:
        z = (pos0 + rec.width - rec.pfm_position) * B_RISE
        phi = math.radians((pos0 + rec.width - 1.0) * B_TWIST - rec.phi_deg + 180.0)
    return np.array([rec.r_A * math.cos(phi), rec.r_A * math.sin(phi), z], dtype=np.float64)


def global_wedge(rec: Pfmc2Record, pos0: float, strand: int) -> tuple[float, float, float, float, float, float]:
    """Return global B-DNA cylindrical wedge (z_lo_A, z_hi_A, r_lo_A, r_hi_A, phi_deg, phi_half_deg)."""
    if rec.envelope is not None:
        env = rec.envelope
        if strand == 0:
            z_lo = (pos0 + env.z_min_bp - 1.0) * B_RISE
            z_hi = (pos0 + env.z_max_bp - 1.0) * B_RISE
            phi_c = (pos0 * B_TWIST + rec.phi_deg) % 360.0
        else:
            z_lo = (pos0 + rec.width - env.z_max_bp) * B_RISE
            z_hi = (pos0 + rec.width - env.z_min_bp) * B_RISE
            phi_c = ((pos0 + rec.width - 1.0) * B_TWIST - rec.phi_deg + 180.0) % 360.0
        return z_lo, z_hi, env.r_min_A, env.r_max_A, phi_c, env.phi_half_span_deg

    # Graceful fallback for v0.1/v0.2 records without Row 24.
    rg = DEFAULT_FAMILY_RG_A.get(rec.family, DEFAULT_RG_A)
    xyz = global_com_xyz(rec, pos0, strand)
    phi_c = math.degrees(math.atan2(xyz[1], xyz[0])) % 360.0
    half_z = 0.85 * rg
    r_lo = max(0.0, rec.r_A - 0.85 * rg)
    r_hi = rec.r_A + 0.85 * rg
    phi_half = min(180.0, math.degrees(math.asin(min(1.0, 0.85 * rg / max(rec.r_A, 1.0)))))
    return xyz[2] - half_z, xyz[2] + half_z, r_lo, r_hi, phi_c, phi_half


def _circular_abs_diff_deg(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def same_groove_collision(
    r1: Pfmc2Record,
    s1: int,
    r2: Pfmc2Record,
    s2: int,
    dp: int,
    contact_cutoff_A: float = 4.0,
) -> bool:
    """True if both proteins physically occupy the same DNA groove on any shared base pair."""
    lo = max(0, dp)
    hi = min(r1.width, dp + r2.width)
    if lo >= hi:
        return False
    a1 = slice(lo, hi)
    a2 = slice(lo - dp, hi - dp)

    # Prefer v0.3 direct heavy-atom groove occlusion distances when available.
    if r1.occlusion is not None and r2.occlusion is not None:
        maj1 = r1.occlusion.major_min_dist_A if s1 == 0 else r1.occlusion.major_min_dist_A[::-1]
        min1 = r1.occlusion.minor_min_dist_A if s1 == 0 else r1.occlusion.minor_min_dist_A[::-1]
        maj2 = r2.occlusion.major_min_dist_A if s2 == 0 else r2.occlusion.major_min_dist_A[::-1]
        min2 = r2.occlusion.minor_min_dist_A if s2 == 0 else r2.occlusion.minor_min_dist_A[::-1]
        same_maj = np.any((maj1[a1] <= contact_cutoff_A) & (maj2[a2] <= contact_cutoff_A))
        same_min = np.any((min1[a1] <= contact_cutoff_A) & (min2[a2] <= contact_cutoff_A))
        return bool(same_maj or same_min)

    # Fallback to v0.1/v0.2 direct base H-bond rows 9-12.
    maj1 = r1.major_base_hb if s1 == 0 else r1.major_base_hb[::-1]
    min1 = r1.minor_base_hb if s1 == 0 else r1.minor_base_hb[::-1]
    maj2 = r2.major_base_hb if s2 == 0 else r2.major_base_hb[::-1]
    min2 = r2.minor_base_hb if s2 == 0 else r2.minor_base_hb[::-1]
    return bool(np.any((maj1[a1] > 0) & (maj2[a2] > 0)) or np.any((min1[a1] > 0) & (min2[a2] > 0)))


def pairwise_steric_clearance(
    r1: Pfmc2Record,
    s1: int,
    r2: Pfmc2Record,
    s2: int,
    dp: int,
    mode: str = 'v03_envelope',
    rg_scale: float = 0.80,
) -> dict[str, float | bool]:
    """Compute signed surface clearance (A) and steric clash / grazing scores for (r1, s1, 0) vs (r2, s2, dp).

    Modes:
      - 'v03_envelope': anisotropic cylindrical-wedge clearance combined with COM-Rg clearance & groove occlusion
      - 'v02_sphere':   isotropic COM sphere distance minus rg_scale * (rg1 + rg2) + H-bond check
      - 'naive_1d':     blanket 1D window overlap (baseline for comparison)
    """
    xyz1 = global_com_xyz(r1, 0.0, s1)
    xyz2 = global_com_xyz(r2, float(dp), s2)
    com_dist = float(np.linalg.norm(xyz1 - xyz2))

    rg1 = r1.envelope.rg_A if r1.envelope is not None else DEFAULT_FAMILY_RG_A.get(r1.family, DEFAULT_RG_A)
    rg2 = r2.envelope.rg_A if r2.envelope is not None else DEFAULT_FAMILY_RG_A.get(r2.family, DEFAULT_RG_A)
    sphere_clear = com_dist - rg_scale * (rg1 + rg2)

    if mode == 'naive_1d':
        # 1D interval overlap between [0, r1.width) and [dp, dp + r2.width)
        ov_bp = min(r1.width, dp + r2.width) - max(0, dp)
        clear = -float(ov_bp) * B_RISE
        clash = 1.0 if ov_bp > 0 else 0.0
        grazing = 1.0 if (-4 <= ov_bp <= 0) else 0.0
        return dict(clearance_A=clear, com_dist_A=com_dist, groove_clash=False, clash=clash, grazing=grazing)

    groove_hit = same_groove_collision(r1, s1, r2, s2, dp)

    if mode == 'v02_sphere':
        clear = sphere_clear
    else:
        # Anisotropic cylindrical-wedge clearance from Row 24 (falls back to sphere-derived wedge on v0.2).
        z1_lo, z1_hi, r1_lo, r1_hi, phi1, dphi1 = global_wedge(r1, 0.0, s1)
        z2_lo, z2_hi, r2_lo, r2_hi, phi2, dphi2 = global_wedge(r2, float(dp), s2)

        dz_ov = min(z1_hi, z2_hi) - max(z1_lo, z2_lo)
        dr_ov = min(r1_hi, r2_hi) - max(r1_lo, r2_lo)
        dphi_center = _circular_abs_diff_deg(phi1, phi2)
        # Shrink 90% angular half-spans slightly (0.85x) so outer side-chain tails don't trigger false box clashes.
        dphi_gap = dphi_center - 0.85 * (dphi1 + dphi2)
        r_eff = max(2.0, 0.5 * (max(r1_lo, r2_lo) + min(r1_hi, r2_hi))) if dr_ov > 0 else max(2.0, min(r1_hi, r2_hi))
        ds_phi = r_eff * math.radians(dphi_gap)  # >0 = angular separation (A); <0 = angular overlap (A)

        gap_z = max(0.0, -dz_ov)
        gap_r = max(0.0, -dr_ov)
        gap_phi = max(0.0, ds_phi)
        if gap_z > 0.0 or gap_r > 0.0 or gap_phi > 0.0:
            wedge_clear = math.sqrt(gap_z ** 2 + gap_r ** 2 + gap_phi ** 2)
        else:
            wedge_clear = -min(dz_ov, dr_ov, -ds_phi)

        # Two rigid bodies are non-clashing if either their cylindrical wedges OR their core COM spheres clear.
        clear = max(wedge_clear, sphere_clear)
        # Same-groove base contact only forces a clash when both proteins approach from compatible azimuths
        # (not cleanly separated on opposite faces of the duplex, as in RUNX1+ETS1 4L0Y).
        if dphi_gap > 15.0:
            groove_hit = False

    # Smooth logistic steric clash score (centered at 0 A clearance; soft temperature 2.0 A).
    logit = -clear / 2.0
    clash = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
    if clash < 0.02:
        clash = 0.0
    if groove_hit:
        clash = max(clash, 0.98)
        clear = min(clear, -3.0)

    # Grazing-contact cooperativity window: non-clashing with clearance in [0, 6.5] A.
    grazing = (1.0 - clash) * (1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, (6.5 - clear) / 1.5)))))
    if grazing < 0.02:
        grazing = 0.0

    return dict(
        clearance_A=float(clear),
        com_dist_A=float(com_dist),
        groove_clash=bool(groove_hit),
        clash=float(clash),
        grazing=float(grazing),
    )


def build_steric_kernels(
    records: list[Pfmc2Record],
    max_dp: int = 12,
    mode: str = 'v03_envelope',
    rg_scale: float = 0.80,
) -> dict[str, np.ndarray]:
    """Build (2*M, 2*M, 2*max_dp + 1) clash, grazing-contact, and clearance tensors."""
    M = len(records)
    K = 2 * max_dp + 1
    C = np.zeros((2 * M, 2 * M, K), dtype=np.float32)
    G = np.zeros((2 * M, 2 * M, K), dtype=np.float32)
    D = np.full((2 * M, 2 * M, K), 999.0, dtype=np.float32)

    for m1 in range(M):
        for s1 in (0, 1):
            c1 = s1 * M + m1
            for m2 in range(M):
                for s2 in (0, 1):
                    c2 = s2 * M + m2
                    for dp in range(-max_dp, max_dp + 1):
                        if c1 == c2 and dp == 0:
                            C[c1, c2, dp + max_dp] = 0.0
                            G[c1, c2, dp + max_dp] = 0.0
                            D[c1, c2, dp + max_dp] = 0.0
                            continue
                        res = pairwise_steric_clearance(
                            records[m1], s1, records[m2], s2, dp, mode=mode, rg_scale=rg_scale
                        )
                        C[c1, c2, dp + max_dp] = float(res['clash'])
                        G[c1, c2, dp + max_dp] = float(res['grazing'])
                        D[c1, c2, dp + max_dp] = float(res['clearance_A'])
    return dict(clash=C, grazing=G, clearance_A=D)
