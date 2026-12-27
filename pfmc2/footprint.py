"""Dual-shell 3D structural DNA footprint computation and co-occupancy scoring for PFMC2 v0.3.

Computes two compact, numbers-only footprint rows directly from TF-DNA 3D coordinates
in the exact PFM base-1 cylindrical reference frame:

  Row 24 (8 numbers, fixed width): Dual-shell 3D cylindrical envelope
    1. dna_pos_min      : 5'-most PFM bp coordinate of DNA-contacting protein heavy atoms (<=5.0 A to bound duplex)
    2. dna_pos_max      : 3'-most PFM bp coordinate of DNA-contacting protein heavy atoms (<=5.0 A to bound duplex)
    3. body_pos_min     : 5'-most PFM bp coordinate of protein heavy-atom body (2nd percentile core)
    4. body_pos_max     : 3'-most PFM bp coordinate of protein heavy-atom body (98th percentile core)
    5. phi_start        : start angle [0, 360) deg of global PFM base-1 azimuthal wedge (p02..p98 core, matching Row 17 phi)
    6. phi_span         : angular width (0, 360] deg of global PFM base-1 azimuthal wedge
    7. r_min_A          : minimum radial distance (A) of protein heavy atoms from DNA helical axis
    8. r_max_A          : 98th-percentile radial extent (A) of protein heavy atoms from DNA helical axis

    To compare two motifs placed at genome window starts (g0, strand) in canonical genome-bp-1 azimuth:
      - strand == '+': phi_genome = (phi_PFM + (g0 - 1) * B_TWIST) mod 360 deg
      - strand == '-': phi_genome = (180 - phi_PFM + (g0 + W - 2) * B_TWIST) mod 360 deg

  Row 25 (width W integers 0..15 or ND): Per-motif-column chemical DNA groove/backbone occupancy (<=4.5 A)
    Bit 1 (+1): Major-groove base atoms
    Bit 2 (+2): Minor-groove base atoms
    Bit 4 (+4): Forward (motif) strand sugar-phosphate backbone
    Bit 8 (+8): Reverse (partner) strand sugar-phosphate backbone
    0         : Unoccupied (observed paired base pair with no protein heavy atom <= 4.5 A)
    ND        : Unobserved or unpaired motif column in the template duplex

    Under reverse-strand placement (-), reverse column order and swap bits 4 <-> 8 (bits 1 & 2 invariant).
"""
import math
import numpy as np

from dna_motif_vector import B_RISE, B_TWIST, axial_to_pfm, unit

MAJ_PUR = frozenset({"N7", "C5", "C6", "N6", "O6", "C8"})
MIN_PUR = frozenset({"N3", "C2", "N2"})
MAJ_PYR = frozenset({"C5", "C4", "N4", "O4", "C7", "C5M", "C6"})
MIN_PYR = frozenset({"O2", "C2"})
BB_ATOMS = frozenset({
    "P", "OP1", "OP2", "O1P", "O2P",
    "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'",
})
PURINES = frozenset({"DA", "DG", "A", "G", "DI", "I"})


def _heavy_atom_coords(chain_dict, res_keys=None):
    """Return N x 3 array of non-hydrogen heavy atom coordinates from a chain dict."""
    pts = []
    keys = res_keys if res_keys is not None else chain_dict.keys()
    for k in keys:
        entry = chain_dict.get(k)
        if entry is None:
            continue
        _, amap = entry
        for _, v in amap.items():
            if v[1] != "H":
                pts.append(v[0])
    if not pts:
        return np.zeros((0, 3), dtype=float)
    return np.asarray(pts, dtype=float)


def _min_covering_arc_deg(angles_deg):
    """Return (start_deg, span_deg) of the smallest circular arc covering all angles in [0, 360)."""
    arr = np.sort(np.mod(np.asarray(angles_deg, dtype=float), 360.0))
    if len(arr) == 0:
        return None, None
    if len(arr) == 1:
        return float(arr[0]), 0.0
    gaps = np.diff(arr)
    wrap_gap = (arr[0] + 360.0) - arr[-1]
    all_gaps = np.append(gaps, wrap_gap)
    max_idx = int(np.argmax(all_gaps))
    max_gap = float(all_gaps[max_idx])
    start = float(arr[(max_idx + 1) % len(arr)])
    span = float(max(0.0, 360.0 - max_gap))
    return start % 360.0, span


def _trimmed_covering_arc_deg(angles_deg, trim_frac=0.05):
    """Return (start_deg, span_deg) covering central (1 - 2*trim_frac) of angles around circular mean."""
    arr = np.mod(np.asarray(angles_deg, dtype=float), 360.0)
    if len(arr) == 0:
        return None, None
    if len(arr) < 10 or trim_frac <= 0.0:
        return _min_covering_arc_deg(arr)
    rad = np.deg2rad(arr)
    mean_ang = float(np.rad2deg(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360.0)
    # Signed offsets from circular mean in (-180, 180]
    offs = (arr - mean_ang + 180.0) % 360.0 - 180.0
    lo = float(np.percentile(offs, 100.0 * trim_frac))
    hi = float(np.percentile(offs, 100.0 * (1.0 - trim_frac)))
    span = min(360.0, max(0.0, hi - lo))
    start = (mean_ang + lo) % 360.0
    # Never return a larger arc than the exact minimum covering arc
    exact_s, exact_span = _min_covering_arc_deg(arr)
    if exact_span <= span:
        return exact_s, exact_span
    return start, span


def _classify_nucleotide_atoms(res_name, amap):
    r = (res_name or "").upper()
    is_pur = r in PURINES
    maj_set = MAJ_PUR if is_pur else MAJ_PYR
    min_set = MIN_PUR if is_pur else MIN_PYR
    maj = [v[0] for an, v in amap.items() if an in maj_set and v[1] != "H"]
    mn = [v[0] for an, v in amap.items() if an in min_set and v[1] != "H"]
    bb = [v[0] for an, v in amap.items() if an in BB_ATOMS and v[1] != "H"]
    return maj, mn, bb


def _build_origin_frame(bp, c1, c2, ez, t_cols, q_aln=None):
    """Build (p0, ex0, ey0, ez_use, z_bp, q_cols) for either native (q_aln=None) or transferred frame.

    When q_aln is provided (dict with strand, offset, q_width), transforms coordinates directly
    into the query PFM base-1 frame (exact match to transfer_from_template_duplex).
    """
    bp = np.asarray(bp, dtype=float)
    c1 = np.asarray(c1, dtype=float)
    c2 = np.asarray(c2, dtype=float)
    ez = unit(np.asarray(ez, dtype=float))
    t_cols = np.asarray(t_cols, dtype=float)

    if q_aln is None or q_aln["strand"] == "+":
        off = 0 if q_aln is None else int(q_aln["offset"])
        q_cols = t_cols - float(off)
        ez_use = ez
        c1_use, c2_use = c1, c2
        bp_use = bp
    else:
        off = int(q_aln["offset"])
        lq = int(q_aln["q_width"])
        # Reversed order so q_cols increases along ez_use = -ez
        q_cols = (float(off + lq + 1) - t_cols)[::-1]
        ez_use = -ez
        bp_use = bp[::-1]
        c1_use = c2[::-1]
        c2_use = c1[::-1]

    # Origin at query column 1
    idx0 = int(np.argmin(np.abs(q_cols - 1.0)))
    step = 1.0 - float(q_cols[idx0])
    p0 = bp_use[idx0] + step * B_RISE * ez_use
    v0 = c2_use[idx0] - c1_use[idx0]
    ex_i = unit(v0 - np.dot(v0, ez_use) * ez_use)
    ey_i = unit(np.cross(ez_use, ex_i))
    th = np.deg2rad(step * B_TWIST)
    ex0 = np.cos(th) * ex_i + np.sin(th) * ey_i
    ey0 = unit(np.cross(ez_use, ex0))
    z_bp = (bp_use - p0) @ ez_use
    return p0, ex0, ey0, ez_use, z_bp, q_cols, bp_use, c1_use, c2_use


def compute_structural_footprint(
    bp,
    c1,
    c2,
    ez,
    t_cols,
    dna_fwd_chain,
    dna_rev_chain,
    prot_chain,
    width,
    *,
    prot_res_keys=None,
    q_aln=None,
    contact_cutoff_A=5.0,
    groove_cutoff_A=4.5,
    body_dna_cutoff_A=20.0,
    body_trim_frac=0.02,
):
    """Compute Row 24 (8-number cylindrical envelope) and Row 25 (per-column 4-bit groove mask).

    Parameters
    ----------
    bp, c1, c2, ez, t_cols : duplex geometry arrays from _reconstruct_duplex_geom / calculate_paired_geometry
    dna_fwd_chain, dna_rev_chain : residue dicts for motif-strand and partner-strand DNA chains
    prot_chain : residue dict for the bound protein chain
    width : int, query PFM width W
    prot_res_keys : optional iterable of residue keys (e.g. conserved DBD core for Tier-3 transfer)
    q_aln : optional PFM alignment dict {strand, offset, q_width} for Tier-3 transfer into query PFM frame
    contact_cutoff_A : heavy-atom distance threshold (A) for DNA-contact shell (Row 24 cols 1-2)
    groove_cutoff_A : heavy-atom distance threshold (A) for per-base chemical groove/backbone mask (Row 25)
    body_dna_cutoff_A : optional heavy-atom distance threshold (A) from bound DNA duplex to scope the
        Row 24 body shell to the DNA-proximal DBD (default 20.0 A, excising distal effector/coiled-coil
        domains; set None to include the full protein chain)
    body_trim_frac : quantile trim fraction for body_pos / phi / r_max (default 0.02 -> 2nd-98th)

    Returns
    -------
    dict with keys:
      envelope : dict with the 8 Row-24 fields (or None values if no atoms)
      envelope_raw : dict with untrimmed full-chain diagnostics for provenance/benchmarking
      col_masks : list of length `width` containing int (0..15) or "ND"
      n_prot_atoms : int
      n_body_atoms : int
      n_contact_atoms : int
      body_dna_cutoff_A : float or None
    """
    prot_xyz = _heavy_atom_coords(prot_chain, prot_res_keys)
    dna_fwd_xyz = _heavy_atom_coords(dna_fwd_chain)
    dna_rev_xyz = _heavy_atom_coords(dna_rev_chain)
    dna_xyz = np.vstack([a for a in (dna_fwd_xyz, dna_rev_xyz) if len(a)]) if (len(dna_fwd_xyz) or len(dna_rev_xyz)) else np.zeros((0, 3))

    if len(prot_xyz) == 0 or len(bp) < 2:
        return dict(
            envelope={k: None for k in (
                "dna_pos_min", "dna_pos_max", "body_pos_min", "body_pos_max",
                "phi_start", "phi_span", "r_min_A", "r_max_A",
            )},
            envelope_raw={},
            col_masks=["ND"] * width,
            n_prot_atoms=len(prot_xyz),
            n_body_atoms=0,
            n_contact_atoms=0,
            body_dna_cutoff_A=body_dna_cutoff_A,
        )

    p0, ex0, ey0, ez_use, z_bp, q_cols, bp_use, c1_use, c2_use = _build_origin_frame(
        bp, c1, c2, ez, t_cols, q_aln=q_aln
    )

    # Project all protein heavy atoms into query PFM base-1 cylindrical + helix-following local frame
    rel = prot_xyz - p0
    z_all = rel @ ez_use
    pos_all = np.array([float(axial_to_pfm(float(zi), z_bp, q_cols)) for zi in z_all], dtype=float)
    v_x = rel @ ex0
    v_y = rel @ ey0
    r_all = np.hypot(v_x, v_y)
    phi_all = np.mod(np.rad2deg(np.arctan2(v_y, v_x)), 360.0)

    # Identify DNA-contacting heavy atoms (<= contact_cutoff_A) and DNA-proximal DBD body atoms
    if len(dna_xyz):
        # Chunked pairwise distance to keep memory tiny even for large proteins
        min_d = np.full(len(prot_xyz), np.inf, dtype=float)
        for s0 in range(0, len(prot_xyz), 512):
            sub = prot_xyz[s0 : s0 + 512]
            dmat = np.linalg.norm(sub[:, None, :] - dna_xyz[None, :, :], axis=2)
            min_d[s0 : s0 + 512] = dmat.min(axis=1)
        contact_mask = min_d <= contact_cutoff_A
        if body_dna_cutoff_A is not None:
            cand_body = min_d <= float(body_dna_cutoff_A)
            body_mask = cand_body if int(np.sum(cand_body)) >= 10 else np.ones(len(prot_xyz), dtype=bool)
        else:
            body_mask = np.ones(len(prot_xyz), dtype=bool)
    else:
        contact_mask = np.zeros(len(prot_xyz), dtype=bool)
        body_mask = np.ones(len(prot_xyz), dtype=bool)

    n_contact = int(np.sum(contact_mask))
    n_body = int(np.sum(body_mask))
    if n_contact > 0:
        dna_pos_min = float(np.min(pos_all[contact_mask]))
        dna_pos_max = float(np.max(pos_all[contact_mask]))
    else:
        dna_pos_min = None
        dna_pos_max = None

    pos_body = pos_all[body_mask]
    r_body = r_all[body_mask]
    phi_body = phi_all[body_mask]

    # Body shell (DBD-scoped, trimmed p02..p98 if body_trim_frac > 0, plus full-chain raw min/max in envelope_raw)
    if body_trim_frac > 0.0 and len(pos_body) >= 10:
        body_pos_min = float(np.percentile(pos_body, 100.0 * body_trim_frac))
        body_pos_max = float(np.percentile(pos_body, 100.0 * (1.0 - body_trim_frac)))
        r_max_A = float(np.percentile(r_body, 100.0 * (1.0 - body_trim_frac)))
    else:
        body_pos_min = float(np.min(pos_body))
        body_pos_max = float(np.max(pos_body))
        r_max_A = float(np.max(r_body))
    r_min_A = float(np.min(r_body))

    # Exclude on-axis intercalating atoms (r < 2.0 A) from global azimuthal wedge calculation
    ang_mask = r_body >= 2.0
    ang_src = phi_body[ang_mask] if np.any(ang_mask) else phi_body
    phi_start, phi_span = _trimmed_covering_arc_deg(ang_src, trim_frac=body_trim_frac)
    raw_ang_mask = r_all >= 2.0
    raw_ang_src = phi_all[raw_ang_mask] if np.any(raw_ang_mask) else phi_all
    raw_phi_start, raw_phi_span = _min_covering_arc_deg(raw_ang_src)

    # Also compute DNA-contact global azimuthal wedge for diagnostics
    c_ang_mask = contact_mask & (r_all >= 2.0)
    c_phi_s, c_phi_span = (
        _min_covering_arc_deg(phi_all[c_ang_mask]) if np.any(c_ang_mask) else (None, None)
    )

    envelope = dict(
        dna_pos_min=dna_pos_min,
        dna_pos_max=dna_pos_max,
        body_pos_min=body_pos_min,
        body_pos_max=body_pos_max,
        phi_start=phi_start,
        phi_span=phi_span,
        r_min_A=r_min_A,
        r_max_A=r_max_A,
    )
    envelope_raw = dict(
        body_pos_min_raw=float(np.min(pos_all)),
        body_pos_max_raw=float(np.max(pos_all)),
        phi_start_raw=raw_phi_start,
        phi_span_raw=raw_phi_span,
        contact_phi_start=c_phi_s,
        contact_phi_span=c_phi_span,
        r_max_raw_A=float(np.max(r_all)),
    )

    # Row 25: Per-motif-column 4-bit chemical DNA groove/backbone occupancy (<= groove_cutoff_A)
    # Match each paired bp (c1_use[j], c2_use[j]) to its forward/reverse nucleotide residues.
    # Note: when q_aln is on strand '-', c1_use came from dna_rev_chain and c2_use from dna_fwd_chain!
    is_rc = q_aln is not None and q_aln["strand"] == "-"
    q_fwd_chain = dna_rev_chain if is_rc else dna_fwd_chain
    q_rev_chain = dna_fwd_chain if is_rc else dna_rev_chain

    fwd_c1_list = [(res, am, am["C1'"][0]) for res, am in q_fwd_chain.values() if "C1'" in am]
    rev_c1_list = [(res, am, am["C1'"][0]) for res, am in q_rev_chain.values() if "C1'" in am]

    col_to_j = {int(round(float(qc))): j for j, qc in enumerate(q_cols) if abs(float(qc) - round(float(qc))) < 1e-5}
    col_masks = []
    for col in range(1, width + 1):
        j = col_to_j.get(col)
        if j is None or not fwd_c1_list or not rev_c1_list:
            col_masks.append("ND")
            continue
        f_best = min(fwd_c1_list, key=lambda item: float(np.linalg.norm(item[2] - c1_use[j])))
        r_best = min(rev_c1_list, key=lambda item: float(np.linalg.norm(item[2] - c2_use[j])))
        if float(np.linalg.norm(f_best[2] - c1_use[j])) > 0.5 or float(np.linalg.norm(r_best[2] - c2_use[j])) > 0.5:
            col_masks.append("ND")
            continue
        fmaj, fmin, fbb = _classify_nucleotide_atoms(f_best[0], f_best[1])
        rmaj, rmin, rbb = _classify_nucleotide_atoms(r_best[0], r_best[1])
        mask = 0
        for bit, pts in ((1, fmaj + rmaj), (2, fmin + rmin), (4, fbb), (8, rbb)):
            if pts:
                arr = np.asarray(pts, dtype=float)
                d_min = float(np.linalg.norm(prot_xyz[:, None, :] - arr[None, :, :], axis=2).min())
                if d_min <= groove_cutoff_A:
                    mask |= bit
        col_masks.append(mask)

    body_sec6 = compute_body_sec6_from_cylindrical(pos_body, phi_body)

    return dict(
        envelope=envelope,
        envelope_raw=envelope_raw,
        col_masks=col_masks,
        body_sec6=body_sec6,
        n_prot_atoms=len(prot_xyz),
        n_body_atoms=n_body,
        n_contact_atoms=n_contact,
        body_dna_cutoff_A=body_dna_cutoff_A,
    )


_RC_PERM_6 = (3, 2, 1, 0, 5, 4)


def compute_body_sec6_from_cylindrical(pos_bp, phi_deg, *, z_half_bp=0.75, min_atoms=4):
    """Build per-bp 6-sector local-frame body masks (`0..63`) covering the full axial span (including overhangs).

    At each integer motif coordinate `k` from `floor(min(pos_bp))` to `ceil(max(pos_bp))`, each atom's
    global PFM base-1 azimuth is unwound into base-pair `k`'s local helical frame (`phi - (k-1)*B_TWIST`)
    and binned into the six 60-degree sectors centered at `0, 60, 120, 180, 240, 300 deg`.
    Solves single-box azimuthal smearing on bipartite (e.g. POU) and helix-wrapping (e.g. C2H2 ZF) DBDs.
    """
    pos_arr = np.asarray(pos_bp, dtype=float)
    phi_arr = np.asarray(phi_deg, dtype=float)
    if len(pos_arr) == 0:
        return dict(pos_start=1, masks=[])
    k_lo = int(math.floor(float(np.min(pos_arr))))
    k_hi = int(math.ceil(float(np.max(pos_arr))))
    masks = []
    for k in range(k_lo, k_hi + 1):
        in_z = np.abs(pos_arr - float(k)) <= float(z_half_bp)
        if not np.any(in_z):
            masks.append(0)
            continue
        phi_loc = (phi_arr[in_z] - (float(k) - 1.0) * float(B_TWIST)) % 360.0
        sec_idx = (np.floor((phi_loc + 30.0) / 60.0).astype(int)) % 6
        m = 0
        for s in range(6):
            if int(np.sum(sec_idx == s)) >= int(min_atoms):
                m |= (1 << s)
        masks.append(m)
    return dict(pos_start=k_lo, masks=masks)


def _flip_body_sec6_mask(mask):
    """Exact RC permutation of 6-sector local-bp-frame body mask (`[3, 2, 1, 0, 5, 4]`)."""
    if mask == "ND" or mask is None:
        return "ND"
    m = int(mask)
    out = 0
    for s_new, s_old in enumerate(_RC_PERM_6):
        if m & (1 << s_old):
            out |= (1 << s_new)
    return out


def _to_genome_arc(start_deg, span_deg, g0, width, strand):
    """Transform a global PFM base-1 arc [start, start+span] to canonical genome-bp-1 azimuth."""
    if start_deg is None or span_deg is None:
        return None, None
    if strand == "+":
        gs = (start_deg + (g0 - 1.0) * B_TWIST) % 360.0
    else:
        # Motif base 1 sits at genome position g1 = g0 + width - 1, mirrored via 180 - phi
        gs = (180.0 - (start_deg + span_deg) + (g0 + width - 2.0) * B_TWIST) % 360.0
    return float(gs), float(span_deg)


def _arc_overlap_deg(s1, sp1, s2, sp2):
    """Exact overlap in degrees between two circular arcs [s1, s1+sp1] and [s2, s2+sp2] on [0, 360)."""
    if None in (s1, sp1, s2, sp2):
        return 0.0
    if sp1 >= 360.0:
        return float(min(360.0, sp2))
    if sp2 >= 360.0:
        return float(min(360.0, sp1))

    def to_intervals(s, sp):
        s = s % 360.0
        e = s + sp
        if e <= 360.0:
            return [(s, e)]
        return [(s, 360.0), (0.0, e - 360.0)]

    tot = 0.0
    for a1, b1 in to_intervals(s1, sp1):
        for a2, b2 in to_intervals(s2, sp2):
            tot += max(0.0, min(b1, b2) - max(a1, a2))
    return float(min(360.0, tot))


def _flip_col_mask(mask):
    """Transform a 4-bit column mask from '+' to '-' strand: bits 1 & 2 stay, bits 4 <-> 8 swap."""
    if mask == "ND" or mask is None:
        return "ND"
    m = int(mask)
    return (m & 3) | ((m & 4) << 1) | ((m & 8) >> 1)


def score_pair_cooccupancy(fp_a, g_start_a, strand_a, fp_b, g_start_b, strand_b, *, mode="balanced"):
    """Evaluate steric clash vs permissive co-occupancy for two PFMC2 v0.3 footprints on a DNA duplex.

    Coordinate convention:
      - strand == '+': motif column k (1..W) sits at genomic position g = g_start + (k - 1).
      - strand == '-': motif column k (1..W) sits at genomic position g = g_start + (W - k)
        (i.e. g_start is always the 5'-most genomic coordinate of the W-bp motif window on the '+' genome strand!).

    Parameters
    ----------
    fp_a, fp_b : dicts with keys `width`, `envelope` (Row 24), `col_masks` (Row 25), and optional `body_sec6`
    g_start_a, g_start_b : int/float 1-based genomic start coordinate of motif A / B window on '+' strand
    strand_a, strand_b : '+' or '-'
    mode : 'balanced' or 'strict'

    Returns
    -------
    dict with groove/backbone/contact/body/opposite-side overlap metrics and discrete classification:
      'groove_clash' | 'contact_clash' | 'body_clash' | 'opposite_groove_cooccupancy' | 'compatible'
    """
    def project_fp(fp, g0, strand):
        w = int(fp["width"])
        env = fp["envelope"]
        masks = fp["col_masks"]
        bsec = fp.get("body_sec6")
        if strand == "+":
            g_map = {int(round(g0)) + i: masks[i] for i in range(w)}
            dna_iv = (g0 + env["dna_pos_min"] - 1.0, g0 + env["dna_pos_max"] - 1.0) if env["dna_pos_min"] is not None else None
            body_iv = (g0 + env["body_pos_min"] - 1.0, g0 + env["body_pos_max"] - 1.0) if env["body_pos_min"] is not None else None
            if bsec is not None and bsec.get("masks"):
                k0 = int(bsec["pos_start"])
                b_map = {int(round(g0)) + (k0 + i - 1): int(m) for i, m in enumerate(bsec["masks"]) if m}
            else:
                b_map = None
        else:
            # Motif col k (1..W) maps to g0 + W - k
            g_map = {int(round(g0)) + (w - 1 - i): _flip_col_mask(masks[i]) for i in range(w)}
            dna_iv = (g0 + w - env["dna_pos_max"], g0 + w - env["dna_pos_min"]) if env["dna_pos_min"] is not None else None
            body_iv = (g0 + w - env["body_pos_max"], g0 + w - env["body_pos_min"]) if env["body_pos_min"] is not None else None
            if bsec is not None and bsec.get("masks"):
                k0 = int(bsec["pos_start"])
                b_map = {int(round(g0)) + (w - (k0 + i)): _flip_body_sec6_mask(m) for i, m in enumerate(bsec["masks"]) if m}
            else:
                b_map = None
        arc = _to_genome_arc(env["phi_start"], env["phi_span"], g0, w, strand)
        r_iv = (env["r_min_A"], env["r_max_A"]) if env["r_min_A"] is not None else None
        return g_map, b_map, dna_iv, body_iv, arc, r_iv

    ga_map, ba_map, dna_a, body_a, arc_a, r_a = project_fp(fp_a, float(g_start_a), strand_a)
    gb_map, bb_map, dna_b, body_b, arc_b, r_b = project_fp(fp_b, float(g_start_b), strand_b)

    shared_g = sorted(set(ga_map).intersection(gb_map))
    groove_clash_bp = 0
    backbone_clash_bp = 0
    opp_groove_bp = 0
    opp_strand_bb_bp = 0
    for g in shared_g:
        ma, mb = ga_map[g], gb_map[g]
        if ma == "ND" or mb == "ND":
            continue
        ma, mb = int(ma), int(mb)
        if (ma & mb) & 3:
            groove_clash_bp += 1
        if (ma & mb) & 12:
            backbone_clash_bp += 1
        if ((ma & 1) and (mb & 2)) or ((ma & 2) and (mb & 1)):
            opp_groove_bp += 1
        # Pure asymmetric opposite-strand phosphate clamping (+4 only vs +8 only, matching 3WU1 & 31CY)
        if ((ma & 12) == 4 and (mb & 12) == 8) or ((ma & 12) == 8 and (mb & 12) == 4):
            opp_strand_bb_bp += 1

    sec6_overlap_cells = None
    if ba_map is not None and bb_map is not None:
        sec6_overlap_cells = sum(bin(ba_map[g] & bb_map[g]).count("1") for g in set(ba_map).intersection(bb_map))

    def iv_ov(iv1, iv2):
        if iv1 is None or iv2 is None:
            return 0.0
        return float(max(0.0, min(iv1[1], iv2[1]) - max(iv1[0], iv2[0])))

    dna_ov = iv_ov(dna_a, dna_b)
    body_ov = iv_ov(body_a, body_b)
    phi_ov = _arc_overlap_deg(arc_a[0], arc_a[1], arc_b[0], arc_b[1])
    r_ov = iv_ov(r_a, r_b)

    if None not in (arc_a[0], arc_a[1], arc_b[0], arc_b[1]):
        c1 = (arc_a[0] + 0.5 * arc_a[1]) % 360.0
        c2 = (arc_b[0] + 0.5 * arc_b[1]) % 360.0
        delta_phi_deg = float(abs(((c2 - c1 + 180.0) % 360.0) - 180.0))
    else:
        delta_phi_deg = None

    # Wide-wrapping / bipartite DBD guard (e.g. POU2F1 268°, EGR1 274°): when full-span per-bp 6-sector
    # body occupancy shows zero overlapping 60° cells across the entire duplex (including overhangs),
    # veto false single-wedge box-smear clashes.
    wide_wrap = (
        sec6_overlap_cells is not None
        and arc_a[1] is not None
        and arc_b[1] is not None
        and (arc_a[1] > 200.0 or arc_b[1] > 200.0)
    )
    sec6_clear = wide_wrap and (sec6_overlap_cells == 0)

    if mode == "strict":
        if groove_clash_bp >= 2 and phi_ov >= 15.0 and not sec6_clear:
            status = "groove_clash"
        elif dna_ov >= 1.5 and phi_ov >= 20.0 and not sec6_clear:
            status = "contact_clash"
        elif body_ov >= 2.0 and phi_ov >= 25.0 and r_ov >= 4.0 and not sec6_clear:
            status = "body_clash"
        elif opp_groove_bp >= 1:
            status = "opposite_groove_cooccupancy"
        else:
            status = "compatible"
    else:
        # Calibrated 'balanced' default; requires phi_ov >= 10° or same-strand backbone clash even for
        # groove_clash_bp >= 3 so exact opposite-side binders (phi_ov = 0°, bb_cl = 0, e.g. ETS at 31CY) pass.
        if ((groove_clash_bp >= 3 and (phi_ov >= 10.0 or backbone_clash_bp >= 1)) or (groove_clash_bp >= 1 and phi_ov >= 15.0)) and not sec6_clear:
            status = "groove_clash"
        elif dna_ov >= 1.5 and phi_ov >= 15.0 and not sec6_clear:
            status = "contact_clash"
        elif body_ov >= 2.0 and phi_ov >= 25.0 and r_ov >= 4.0 and not sec6_clear:
            status = "body_clash"
        elif opp_groove_bp >= 1:
            status = "opposite_groove_cooccupancy"
        else:
            status = "compatible"

    is_clash = status in ("groove_clash", "contact_clash", "body_clash")
    is_opposite_side = (
        (not is_clash)
        and delta_phi_deg is not None
        and delta_phi_deg >= 90.0
        and (phi_ov < 25.0 or sec6_clear)
        and (dna_ov > 0.0 or body_ov >= 1.0 or opp_strand_bb_bp >= 1)
    )

    return dict(
        status=status,
        is_clash=is_clash,
        is_opposite_side=is_opposite_side,
        groove_clash_bp=groove_clash_bp,
        backbone_clash_bp=backbone_clash_bp,
        opposite_groove_bp=opp_groove_bp,
        opposite_strand_bb_bp=opp_strand_bb_bp,
        dna_overlap_bp=round(dna_ov, 3),
        body_overlap_bp=round(body_ov, 3),
        phi_overlap_deg=round(phi_ov, 2),
        delta_phi_deg=round(delta_phi_deg, 2) if delta_phi_deg is not None else None,
        r_overlap_A=round(r_ov, 2),
        body_sec6_overlap_cells=sec6_overlap_cells,
    )


def format_body_sec6_row(body_sec6):
    """Format `body_sec6` dict (`pos_start`, `masks`) as a compact numbers-only Row 26 TSV line.

    Format: `<pos_start>\\t<m_0>\\t<m_1>\\t...` where `pos_start` is the 1-based motif integer
    coordinate of the first mask (may be negative/zero for 5' overhangs) and each `m_i` is a
    6-bit local-bp-frame outer-body sector mask `0..63`.
    """
    if not body_sec6 or not body_sec6.get("masks"):
        return "ND"
    return "\t".join([str(int(body_sec6["pos_start"]))] + [str(int(m)) for m in body_sec6["masks"]])


def read_pfmc2_footprint(path):
    """Parse a 25-row PFMC2 v0.3 (or 26-row self-contained with Row 26 `body_sec6`) file for score_pair_cooccupancy."""
    import json
    from pathlib import Path

    p = Path(path)
    lines = p.read_text().splitlines()
    if len(lines) < 25:
        raise ValueError(f"{path}: expected >=25 rows (PFMC2 v0.3+), got {len(lines)}")
    width = len(lines[0].split("\t"))
    r24 = lines[23].split("\t")
    if len(r24) != 8:
        raise ValueError(f"{path}: Row 24 expected 8 fields, got {len(r24)}")
    keys = (
        "dna_pos_min", "dna_pos_max", "body_pos_min", "body_pos_max",
        "phi_start", "phi_span", "r_min_A", "r_max_A",
    )
    env = {k: (None if tok == "ND" else float(tok)) for k, tok in zip(keys, r24)}
    r25 = lines[24].split("\t")
    if len(r25) != width:
        raise ValueError(f"{path}: Row 25 width {len(r25)} != motif width {width}")
    masks = ["ND" if tok == "ND" else int(tok) for tok in r25]
    r21 = lines[20].split("\t")
    body_sec6 = None
    if len(lines) >= 26 and lines[25].strip() and lines[25].strip() != "ND":
        r26 = lines[25].split("\t")
        if len(r26) >= 2:
            body_sec6 = dict(pos_start=int(r26[0]), masks=[int(x) for x in r26[1:]])
    if body_sec6 is None:
        prov_path = p.with_name(p.stem + "_provenance.json")
        if prov_path.exists():
            try:
                prov = json.loads(prov_path.read_text())
                fp_meta = prov.get("footprint")
                if isinstance(fp_meta, dict) and isinstance(fp_meta.get("body_sec6"), dict):
                    body_sec6 = fp_meta["body_sec6"]
            except Exception:
                body_sec6 = None
    return dict(
        width=width,
        version=r21[0],
        evidence_flag=int(r21[6]) if r21[6] != "ND" else None,
        com_scope_flag=int(r21[8]) if r21[8] != "ND" else None,
        envelope=env,
        col_masks=masks,
        body_sec6=body_sec6,
    )
