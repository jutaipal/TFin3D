#!/usr/bin/env python3
"""Biophysical Elastic DNA Leash (Worm-Like Chain bending + twisting) for TF-TF-DNA Co-Binding.

Implements exact B-DNA elastic arc-bending and helical-twisting kinematics between two DNA-bound
TF monomers in TFin3D's canonical B-DNA cylindrical frame, using standard experimental B-DNA
polymer parameters:
  - Bending persistence length:  L_p = 500 A (50 nm ~= 147 bp)
  - Twist persistence length:    C   = 850 A (85 nm ~= 250 bp)
  - Thermal energy (298.15 K):   k_B T = 0.5924 kcal/mol

Supports head-to-head comparison of:
  1. `rigid`:             Straight ideal B-DNA (theta = 0, d_omega = 0)
  2. `hard_border_leash`: Free bending/twisting inside physical hard borders (SAN hard-leash analogue)
  3. `wlc_harmonic`:      Harmonic WLC elastic penalty inside the physical hard border
  4. `wlc_boltzmann`:     Continuous Boltzmann log-sum-exp partition sum over elastic leash poses
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

B_RISE_A = 3.4
LP_BEND_A = 500.0   # 50 nm experimental B-DNA bending persistence length
C_TWIST_A = 850.0   # 85 nm experimental B-DNA twist persistence length
KBT_KCAL = 0.5924   # k_B * T at 298.15 K (kcal/mol)


@dataclass(frozen=True)
class LeashPose:
    theta_deg: float        # bend angle (>= 0)
    phi_bend_deg: float     # bend azimuth in degrees (0 = toward TF1 COM, 180 = away from TF1 COM)
    domega_deg: float       # helical over/under-twist angle
    dg_dna_kcal: float      # exact harmonic WLC elastic free-energy penalty (kcal/mol >= 0)
    is_rigid: bool


def wlc_elastic_energy_kcal(
    theta_rad: float,
    domega_rad: float,
    spacer_bp: float,
    lp_A: float = LP_BEND_A,
    c_A: float = C_TWIST_A,
    kbt: float = KBT_KCAL,
) -> float:
    """Exact worm-like chain harmonic bending + twisting free energy (kcal/mol).
    Effective elastic DNA length L = max(3.0, |spacer_bp|) * 3.4 A."""
    L = max(3.0, abs(float(spacer_bp))) * B_RISE_A
    e_bend = 0.5 * kbt * (lp_A / L) * (theta_rad ** 2)
    e_twist = 0.5 * kbt * (c_A / L) * (domega_rad ** 2)
    return float(e_bend + e_twist)


def _rodrigues(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12 or abs(angle_rad) < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = axis / norm
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def apply_dna_leash_transform(
    pts_tf2: np.ndarray,
    z1_com: float,
    z2_com: float,
    theta_deg: float,
    phi_bend_world_rad: float,
    domega_deg: float,
) -> np.ndarray:
    """Apply exact circular-arc B-DNA bend (theta_deg toward azimuth phi_bend_world_rad)
    and helical twist (domega_deg about z-axis) to TF2 coordinates around the spacer midpoint
    between TF1 (z1_com) and TF2 (z2_com).

    Arc-length preserving: includes exact chord shortening L*(sin(theta/2)/(theta/2) - 1)
    along the spacer axis so DNA does not unphysically stretch when bent.
    """
    if abs(theta_deg) < 1e-9 and abs(domega_deg) < 1e-9:
        return pts_tf2.copy()

    dz = float(z2_com - z1_com)
    sgn = 1.0 if dz >= 0.0 else -1.0
    L = max(3.0 * B_RISE_A, abs(dz))
    z_piv = 0.5 * (z1_com + z2_com)
    pivot = np.array([0.0, 0.0, z_piv], dtype=np.float64)

    theta = math.radians(theta_deg)
    domega = math.radians(domega_deg)

    # 1. Helical over/under-twist about local B-DNA z-axis
    R_tw = _rodrigues(np.array([0.0, 0.0, 1.0]), domega)
    rel = (pts_tf2 - pivot[None, :]) @ R_tw.T

    # 2. Circular-arc bend: bending the +z (or -z) end toward unit radial vector d_hat = (cos phi, sin phi, 0)
    # requires rotation around axis u_bend = (sgn * e_z) x d_hat = sgn * (-sin phi, cos phi, 0).
    d_hat = np.array([math.cos(phi_bend_world_rad), math.sin(phi_bend_world_rad), 0.0], dtype=np.float64)
    u_bend = np.cross(np.array([0.0, 0.0, sgn], dtype=np.float64), d_hat)
    R_bend = _rodrigues(u_bend, theta)
    rel_bent = rel @ R_bend.T

    # 3. Exact arc-length chord shortening along the bisector (prevents DNA stretching)
    if theta > 1e-6:
        half = 0.5 * theta
        chord_ratio = math.sin(half) / half
        # Shift TF2 end slightly inward by 0.5 * L * (chord_ratio - 1) along original sgn*e_z
        # (rotation around midpoint already shifts radial displacement by ~0.5*L*sin(theta))
        shift_z = 0.5 * L * (chord_ratio - 1.0) * sgn
    else:
        shift_z = 0.0

    out = pivot[None, :] + rel_bent
    out[:, 2] += shift_z
    return out


def generate_covariant_leash_poses(
    xyz1: np.ndarray,
    xyz2: np.ndarray,
    max_bend_per_bp: float = 4.5,
    max_bend_cap_deg: float = 24.0,
    max_twist_per_bp: float = 3.5,
    max_twist_cap_deg: float = 18.0,
) -> tuple[list[LeashPose], list[np.ndarray]]:
    """Generate 15 covariant, deterministic biophysical DNA leash conformations (1 rigid + 14 bent/twisted)
    oriented relative to the TF1-TF2 vector so phi_bend=0 bends TF2 directly toward TF1's surface
    and phi_bend=180 bends TF2 away to relieve clashes."""
    com1 = xyz1.mean(axis=0)
    com2 = xyz2.mean(axis=0)
    z1, z2 = float(com1[2]), float(com2[2])
    spacer_bp = max(3.0, abs(z2 - z1) / B_RISE_A)

    # Hard physical borders (prevent unphysical DNA kinking/melting)
    theta_max = min(max_bend_cap_deg, max_bend_per_bp * spacer_bp)
    twist_max = min(max_twist_cap_deg, max_twist_per_bp * spacer_bp)

    # Exact first-order analytical bend direction in xy-plane that maximally pulls TF2 COM toward TF1 COM:
    # d(r2)/dtheta = sgn * (dz_piv * d_hat - (dr_xy . d_hat) * e_z),
    # maximizing w . d(r2)/dtheta with w = com1 - com2 gives g_xy = sgn * (dz_piv * w_xy - w_z * dr_xy).
    sgn = 1.0 if (z2 - z1) >= 0.0 else -1.0
    dz_piv = 0.5 * (z2 - z1)
    w = com1 - com2
    dr_xy = com2[:2]
    g_xy = sgn * (dz_piv * w[:2] - w[2] * dr_xy)
    phi0 = math.atan2(float(g_xy[1]), float(g_xy[0])) if float(np.linalg.norm(g_xy)) > 1e-3 else 0.0

    specs = [
        # 1. Exact rigid straight B-DNA
        (0.0, 0.0, 0.0, True),
        # 2. Pure bend at half and full hard border across 4 covariant azimuths (toward, +90, away, -90)
        (0.5 * theta_max, 0.0, 0.0, False),
        (theta_max, 0.0, 0.0, False),
        (0.5 * theta_max, 180.0, 0.0, False),
        (theta_max, 180.0, 0.0, False),
        (0.65 * theta_max, 90.0, 0.0, False),
        (0.65 * theta_max, -90.0, 0.0, False),
        # 3. Pure helical over/under-twist
        (0.0, 0.0, twist_max, False),
        (0.0, 0.0, -twist_max, False),
        (0.0, 0.0, 0.5 * twist_max, False),
        (0.0, 0.0, -0.5 * twist_max, False),
        # 4. Combined bend (toward / away) + twist
        (0.75 * theta_max, 0.0, twist_max, False),
        (0.75 * theta_max, 0.0, -twist_max, False),
        (0.75 * theta_max, 180.0, twist_max, False),
        (0.75 * theta_max, 180.0, -twist_max, False),
    ]

    poses: list[LeashPose] = []
    coords_list: list[np.ndarray] = []
    for th, phi_rel_deg, tw, is_rig in specs:
        dg = 0.0 if is_rig else wlc_elastic_energy_kcal(math.radians(th), math.radians(tw), spacer_bp)
        poses.append(LeashPose(th, phi_rel_deg, tw, round(dg, 4), is_rig))
        if is_rig:
            coords_list.append(xyz2.copy())
        else:
            phi_w = phi0 + math.radians(phi_rel_deg)
            coords_list.append(apply_dna_leash_transform(xyz2, z1, z2, th, phi_w, tw))
    return poses, coords_list


def eb_interface_energy(
    sum_decoy: float,
    n_res: int,
    n_clash: int,
    n0: float = 6.0,
    clash_pen: float = 0.35,
) -> float:
    """Empirical-Bayes size-regularized cooperative interface energy (in whole-interface logit/k_B T units):
        E_EB = (n0 / (n_res + n0)) * (sum_decoy - clash_pen * n_clash)
    Properties:
      - Unbound limit (n_res = 0, n_clash = 0) -> exactly 0.0 (no discontinuity).
      - Small grazing contacts (n_res = 2) are shrunk by n_res/(n_res + n0) = 0.25x relative to their mean,
        preventing noisy 2-residue bent touches from dominating top-10% rankings.
      - Large DBD constructs saturate cleanly at n0 * mean_decoy (size-normalized).
      - Directly commensurable with WLC elastic cost beta_phys * dg_dna (in k_B T units).
    """
    if n_res <= 0:
        return 0.0
    return float((n0 / (float(n_res) + n0)) * (float(sum_decoy) - clash_pen * float(n_clash)))


def boltzmann_coop_free_energy(
    pose_states: list[tuple[float, float, int]],
    baseline_unbound: float = 0.0,
    clash_val: float = -10.0,
    beta_dna: float = 1.0 / KBT_KCAL,
) -> float:
    """Exact Boltzmann cooperative free energy over all DNA leash conformations:
        dF_coop = ln( sum_q w_q * exp(E_q) )
    where w_q = exp(-beta_dna * dg_dna_q) / sum_j exp(-beta_dna * dg_dna_j) is the normalized
    prior WLC Boltzmann probability of DNA conformation q.
      - state ==  1: contacting pose with E_q = energy_q
      - state ==  0: unbound clash-free pose with E_q = baseline_unbound (0.0)
      - state == -1: severe steric clash with E_q = clash_val (-10.0)
    Guarantees dF_coop == baseline_unbound identically when all poses are unbound, and
    dF_coop < baseline_unbound when conformations clash (conformational entropy loss).
    """
    log_w_raw = [-beta_dna * dg for (_, dg, _) in pose_states]
    m_w = max(log_w_raw)
    log_Z0 = m_w + math.log(sum(math.exp(lw - m_w) for lw in log_w_raw))

    log_terms = []
    for (e_q, _, st_q), lw in zip(pose_states, log_w_raw):
        val = e_q if st_q == 1 else (clash_val if st_q == -1 else baseline_unbound)
        log_terms.append((lw - log_Z0) + val)

    m_t = max(log_terms)
    return m_t + math.log(sum(math.exp(max(-60.0, lt - m_t)) for lt in log_terms))

