"""PFM-to-PFM alignment, DBD structural alignment, and 3D coordinate transfer for TF homologs.

Supports leave-one-TF-out benchmarking of paralog/ortholog transfer on known human TFs
to quantify angular (phi), axial (pfm_position), and radial (r) errors and diagnose
failure modes (construct COM mismatch, PFM alignment shift, dimer/palindrome ambiguity,
DNA bending/twist differences, or non-transferable folds like variable C2H2 ZF arrays).
"""
import numpy as np
from Bio.Align import PairwiseAligner, substitution_matrices
from Bio.PDB import Superimposer

from dna_motif_vector import AA, B_RISE, B_TWIST, MASS, axial_to_pfm, unit

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "MSE": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y",
    "VAL": "V",
}


def circular_diff_deg(a, b):
    """Smallest unsigned angular difference in degrees on [0, 180]."""
    return float(abs((float(a) - float(b) + 180.0) % 360.0 - 180.0))


def signed_circular_diff_deg(a, b):
    """Signed angular difference (a - b) wrapped to (-180, 180]."""
    return float((float(a) - float(b) + 180.0) % 360.0 - 180.0)


def pfm_probs_and_ic(matrix, pseudocount=0.5):
    """Return 4 x L probability matrix and per-column IC (bits)."""
    mat = np.asarray(matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != 4:
        raise ValueError("Expected 4 x L PFM")
    p = mat + pseudocount
    p /= p.sum(axis=0, keepdims=True)
    ic = np.maximum(0.0, (p * np.log2(4.0 * p)).sum(axis=0))
    return p, ic


def _col_pearson(p1, p2):
    """Vectorized column-wise Pearson correlation between two 4 x K arrays."""
    c1 = p1 - p1.mean(axis=0, keepdims=True)
    c2 = p2 - p2.mean(axis=0, keepdims=True)
    n1 = np.sqrt(np.sum(c1 * c1, axis=0))
    n2 = np.sqrt(np.sum(c2 * c2, axis=0))
    denom = n1 * n2
    out = np.zeros(p1.shape[1], dtype=float)
    ok = denom > 1e-12
    out[ok] = np.sum(c1[:, ok] * c2[:, ok], axis=0) / denom[ok]
    return out


def align_pfms(q_pfm, t_pfm, *, min_overlap=5, min_ic_fraction=0.5, pseudocount=0.5):
    """Ungapped PFM-to-PFM alignment across both strands, ranked by normalized IC-weighted Pearson.

    Offset convention:
      - strand == '+': query col 1 aligns to template col (1 + offset)
      - strand == '-': rc(query) col 1 (= query col L_q on opposite strand) aligns to
        template col (1 + offset), so query col 1 aligns to template col (offset + L_q).
    Returns sorted list of candidate alignments (best first).
    """
    pq, icq = pfm_probs_and_ic(q_pfm, pseudocount=pseudocount)
    pt, ict = pfm_probs_and_ic(t_pfm, pseudocount=pseudocount)
    lq, lt = pq.shape[1], pt.shape[1]
    tot_q, tot_t = float(icq.sum()), float(ict.sum())
    if tot_q <= 1e-12 or tot_t <= 1e-12:
        raise ValueError("Uninformative PFM")
    eff_min = min(int(min_overlap), lq, lt)
    denom = float(np.sqrt(tot_q * tot_t))

    hits = []
    for strand, p_use, ic_use in (
        ("+", pq, icq),
        ("-", pq[::-1, ::-1], icq[::-1]),
    ):
        for offset in range(eff_min - lq, lt - eff_min + 1):
            # Overlapping template indices [t_lo, t_hi), query-oriented indices [q_lo, q_hi)
            t_lo = max(0, offset)
            t_hi = min(lt, offset + lq)
            ov = t_hi - t_lo
            if ov < eff_min:
                continue
            q_lo = t_lo - offset
            q_hi = q_lo + ov
            q_ic_frac = float(ic_use[q_lo:q_hi].sum() / tot_q)
            t_ic_frac = float(ict[t_lo:t_hi].sum() / tot_t)
            if max(q_ic_frac, t_ic_frac) + 1e-12 < min_ic_fraction:
                continue
            r_cols = _col_pearson(p_use[:, q_lo:q_hi], pt[:, t_lo:t_hi])
            w = np.sqrt(ic_use[q_lo:q_hi] * ict[t_lo:t_hi])
            w_sum = float(w.sum())
            score = float((w * r_cols).sum() / denom)
            mean_r = float((w * r_cols).sum() / w_sum) if w_sum > 1e-12 else 0.0
            hits.append(
                dict(
                    strand=strand,
                    offset=int(offset),
                    overlap_bp=int(ov),
                    q_width=int(lq),
                    t_width=int(lt),
                    q_ic_fraction=q_ic_frac,
                    t_ic_fraction=t_ic_frac,
                    score=score,
                    mean_col_pearson=mean_r,
                )
            )
    hits.sort(key=lambda h: (-h["score"], -h["mean_col_pearson"], h["strand"], h["offset"]))
    if len(hits) > 1:
        gap = hits[0]["score"] - hits[1]["score"]
        for h in hits:
            h["top_gap"] = gap if h is hits[0] else hits[0]["score"] - h["score"]
    elif len(hits) == 1:
        hits[0]["top_gap"] = None
    return hits


def calibrate_pfm_alignment(q_pfm, t_pfm, observed_score, *, n_shuffles=200, seed=42, min_overlap=5, min_ic_fraction=0.5):
    """Empirical p-value of PFM-to-PFM alignment against column-shuffled query PFMs."""
    q_arr = np.asarray(q_pfm, dtype=float)
    width = q_arr.shape[1]
    rng = np.random.default_rng(seed)
    null_scores = []
    for _ in range(n_shuffles):
        perm = rng.permutation(width)
        hits = align_pfms(q_arr[:, perm], t_pfm, min_overlap=min_overlap, min_ic_fraction=min_ic_fraction)
        if hits:
            null_scores.append(hits[0]["score"])
    if not null_scores:
        return None
    arr = np.asarray(null_scores, dtype=float)
    return float((int(np.sum(arr >= observed_score - 1e-9)) + 1) / (len(arr) + 1))


def transfer_cylindrical_formula(t_pos, t_phi, t_r, t_z, aln):
    """Transfer cylindrical coordinates (pfm_position, phi, r, z) via ideal B-DNA frame transform.

    Requires zero 3D structure for the query TF.
    """
    d = int(aln["offset"])
    lq = int(aln["q_width"])
    if aln["strand"] == "+":
        pos_q = float(t_pos) - d
        phi_q = (float(t_phi) - d * B_TWIST) % 360.0
        z_q = float(t_z) - d * B_RISE
        return dict(pfm_position=pos_q, phi=phi_q, r=float(t_r), z=z_q)
    # Reverse-complement: query base 1 sits at template col c1 = d + lq, with ez_Q = -ez_T, ex_Q = -ex_T(c1), ey_Q = +ey_T(c1).
    c1 = d + lq
    pos_q = c1 - float(t_pos) + 1.0
    phi_loc = float(t_phi) - (c1 - 1.0) * B_TWIST
    phi_q = (180.0 - phi_loc) % 360.0
    z_q = -(float(t_z) - (c1 - 1.0) * B_RISE)
    return dict(pfm_position=pos_q, phi=phi_q, r=float(t_r), z=z_q)


def transfer_from_template_duplex(t_bp, t_c1, t_c2, t_ez, t_paired_columns, com_xyz, aln):
    """Exact 3D transfer re-anchoring directly on the template duplex's observed base pairs.

    Uses the template's real base-pair coordinates (preserving local twist/rise) and falls
    back to ideal B-DNA extrapolation only outside the template's paired interval.
    """
    d = int(aln["offset"])
    lq = int(aln["q_width"])
    t_bp = np.asarray(t_bp, float)
    t_c1 = np.asarray(t_c1, float)
    t_c2 = np.asarray(t_c2, float)
    t_ez = unit(np.asarray(t_ez, float))
    t_cols = np.asarray(t_paired_columns, float)
    com_xyz = np.asarray(com_xyz, float)

    if aln["strand"] == "+":
        q_cols = t_cols - d
        ez = t_ez
        c1, c2, bp = t_c1, t_c2, t_bp
    else:
        # Reverse order along query 5' -> 3' strand: template col t_c maps to query col (d + lq) - t_c + 1
        q_cols = (d + lq + 1.0) - t_cols[::-1]
        ez = -t_ez
        bp = t_bp[::-1]
        # Swap strands: template reverse strand becomes query forward strand!
        c1 = t_c2[::-1]
        c2 = t_c1[::-1]

    k = int(np.argmin(np.abs(q_cols - 1.0)))
    delta = float(1.0 - q_cols[k])
    origin = bp[k] + delta * B_RISE * ez
    x = c2[k] - c1[k]
    ex = unit(x - (x @ ez) * ez)
    ey = np.cross(ez, ex)
    theta = np.deg2rad(delta * B_TWIST)
    ex, ey = np.cos(theta) * ex + np.sin(theta) * ey, -np.sin(theta) * ex + np.cos(theta) * ey
    basis = np.array([ex, ey, ez])
    v = basis @ (com_xyz - origin)
    paired_z = (bp - origin) @ ez
    pos = float(axial_to_pfm(v[2], paired_z, q_cols))
    r = float(np.hypot(*v[:2]))
    phi = float(np.degrees(np.arctan2(v[1], v[0])) % 360.0) if r > 1e-8 else float("nan")
    return dict(pfm_position=pos, phi=phi, r=r, z=float(v[2]), anchor_offset_bp=int(round(delta)))


def _ca_residues(chain_dict):
    """Return ordered list of (key, resname, aa1, atoms) for protein residues with CA."""
    out = []
    for k, (res, ats) in chain_dict.items():
        if res in AA and res in AA3_TO_1 and "CA" in ats:
            out.append((k, res, AA3_TO_1[res], ats))
    return out


def mass_weighted_com(res_list):
    """Mass-weighted COM across a list of (key, resname, aa1, atoms) or (key, resname, atoms)."""
    pts = []
    wts = []
    for item in res_list:
        ats = item[-1]
        for a in ats.values():
            if a[1] in MASS:
                pts.append(a[0])
                wts.append(MASS[a[1]])
    if not pts:
        raise ValueError("No mass-weighted atoms in residue list")
    return np.average(np.asarray(pts, float), axis=0, weights=np.asarray(wts, float))


def align_protein_dbd_3d(q_chain_dict, t_chain_dict, *, trim_cutoff_A=3.5, n_iter=3):
    """Local BLOSUM62 sequence alignment + iterative Kabsch 3D C-alpha superposition.

    Identifies the conserved structurally aligned DBD core between two protein chains,
    returning sequence identity, core length, C-alpha RMSD, core coverage fractions,
    and mass-weighted DBD-core COMs (com_scope=1) for both query and template.
    """
    q_res = _ca_residues(q_chain_dict)
    t_res = _ca_residues(t_chain_dict)
    if len(q_res) < 10 or len(t_res) < 10:
        raise ValueError("Protein chain too short for DBD alignment")
    q_seq = "".join(r[2] for r in q_res)
    t_seq = "".join(r[2] for r in t_res)

    aligner = PairwiseAligner()
    aligner.mode = "local"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5
    alns = aligner.align(q_seq, t_seq)
    if not len(alns):
        raise ValueError("No local sequence alignment")
    best = alns[0]
    q_blocks, t_blocks = best.aligned
    pairs = []
    for (qs, qe), (ts, te) in zip(q_blocks, t_blocks):
        for qi, ti in zip(range(qs, qe), range(ts, te)):
            pairs.append((qi, ti))
    if len(pairs) < 10:
        raise ValueError(f"Aligned DBD too short ({len(pairs)} aa)")

    # Iterative Kabsch superposition (aligning query CA onto template CA) with outlier trimming.
    def kabsch(idx_pairs):
        P = np.array([q_res[qi][3]["CA"][0] for qi, _ in idx_pairs], float)
        Q = np.array([t_res[ti][3]["CA"][0] for _, ti in idx_pairs], float)
        pc, qc = P.mean(axis=0), Q.mean(axis=0)
        H = (P - pc).T @ (Q - qc)
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
        t_vec = qc - R @ pc
        P_fit = (P @ R.T) + t_vec
        dists = np.linalg.norm(P_fit - Q, axis=1)
        rmsd = float(np.sqrt(np.mean(dists * dists)))
        return R, t_vec, dists, rmsd

    core_pairs = list(pairs)
    R, t_vec, dists, rmsd = kabsch(core_pairs)
    for _ in range(n_iter):
        kept = [p for p, d in zip(core_pairs, dists) if d <= trim_cutoff_A]
        if len(kept) < 10 or len(kept) == len(core_pairs):
            break
        core_pairs = kept
        R, t_vec, dists, rmsd = kabsch(core_pairs)

    n_ident_seq = sum(1 for qi, ti in pairs if q_res[qi][2] == t_res[ti][2])
    n_ident_core = sum(1 for qi, ti in core_pairs if q_res[qi][2] == t_res[ti][2])
    q_core_res = [q_res[qi] for qi, _ in core_pairs]
    t_core_res = [t_res[ti] for _, ti in core_pairs]

    return dict(
        aln_score=float(best.score),
        seq_aligned_len=len(pairs),
        seq_identity=float(n_ident_seq / len(pairs)),
        core_len=len(core_pairs),
        core_identity=float(n_ident_core / len(core_pairs)),
        core_rmsd_A=rmsd,
        q_len=len(q_res),
        t_len=len(t_res),
        q_core_frac=float(len(core_pairs) / len(q_res)),
        t_core_frac=float(len(core_pairs) / len(t_res)),
        q_core_com=mass_weighted_com(q_core_res),
        t_core_com=mass_weighted_com(t_core_res),
        q_full_com=mass_weighted_com(q_res),
        t_full_com=mass_weighted_com(t_res),
        R_q_to_t=R,
        t_q_to_t=t_vec,
    )
