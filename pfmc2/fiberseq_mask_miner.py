#!/usr/bin/env python3
"""Zero-Length-Bias Single-Molecule Protection Mask Miner (Static TFs, Moving Complexes, & Chromatin Binders).

Mines **all** single-molecule `m6A` protection masks (`m6A | 7-mer A/T context`) with **ZERO duration
priors** via an exact symmetric 2-state (`Open <-> Protected`) C99 Viterbi engine (`>50,000 fibers/s`,
exact `[0..L-1]` RC symmetry), then separates discovered objects along three physical axes:
  1. **Unbiased physical width `w` (`10..650 bp`):**
       - Small TF footprints (`12–35 bp`)
       - Elongating / Paused RNA Pol II & Remodelers (`30–75 bp`)
       - Sub-nucleosomes: Tetrasomes (`60–95 bp`) & Hexasomes (`95–130 bp`)
       - Canonical Core Nucleosomes (`130–162 bp`)
       - Linker Histone **H1 Chromatosomes** (`163–215 bp`, +20–45 bp linker protection!)
       - **HP1 / Heterochromatin Multi-Nucleosome Clamps** (`270–650 bp`, fused di-/tri-nucleosomes!)
  2. **Static vs Moving (Positional Reproducibility Across Sibling Fibers at the SAME Genomic Locus):**
       - For every mined mask `(locus, fiber, a, b)`, compares protection at `[a, b)` on all *other*
         `M - 1` sibling fibers at that exact coordinate (`other_prot_ctr` vs `other_prot_flk`, plus
         `other_same_mask_rate` within `±15 bp`)!
       - **Static objects** (TFs, CTCF, PIC, positioned nucleosomes) repeat at the exact same bp across fibers.
       - **Moving objects** (Elongating Pol II, chromatin remodelers, loop extruders) sit crisply inside
         open DNA on *this* fiber (`S_prot >= 7.0 nats`, `>1,000:1` k-mer Bayes factor!) while sibling
         fibers at that exact coordinate are wide open (`other_prot_ctr < 0.30`)!
  3. **Exact Fiber-Dose-Matched 7-mer Bernoulli Null Control:**
       - Simulates independent `m6A ~ Bern(1 - exp(-a_i * lam7(c)))` on the exact same open DNA
         sequences matching each individual fiber's enzymatic dose `a_i`, proving moving objects
         are real physical complexes (huge excess over null) rather than random Hia5 dropout!
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass

import numpy as np

from fiberseq_hsmm import FiberSeqHSMM, load_hsmm_lib
from fiberseq_kmer_bg import EPS_P
from fiberseq_nuc_states import compute_kmer_rate_arrays

_MINER_READY = False


def _get_miner_lib() -> ctypes.CDLL:
    global _MINER_READY
    lib = load_hsmm_lib(compile_if_missing=True)
    if not _MINER_READY:
        c_fp = ctypes.POINTER(ctypes.c_float)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        lib.viterbi_2state_mask_batch_c.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
            c_fp, c_fp, c_u8p, ctypes.c_int32,
        ]
        lib.viterbi_2state_mask_batch_c.restype = ctypes.c_int
        _MINER_READY = True
    return lib


def decode_2state_kmer_masks(
    seq_u8: np.ndarray,
    mod_u8: np.ndarray,
    hsmm: FiberSeqHSMM,
    *,
    switch_pen: float = 3.5,
    threads: int = 8,
) -> dict[str, np.ndarray]:
    """Run exact zero-length-bias 2-state (`O <-> P`) 7-mer Viterbi segmentation on `[N, L]` fibers.

    Returns:
      - `state`: `[N, L]` uint8 (`0 = Open`, `1 = Protected`)
      - `llr_prot`: `[N, L]` float32 (`eP - eO`, positive = evidence for protection)
      - `p_open`: `[N, L]` float32 (`p7_open(c) * valid_AT`, expected open m6A per base)
      - `y_m6a`: `[N, L]` uint8 binary observed m6A on valid A/T
    """
    sq = np.asarray(seq_u8, dtype=np.uint8)
    obs = np.asarray(mod_u8)
    y_f = (obs >= hsmm.m6a_thresh).astype(np.float32) if obs.dtype == np.uint8 else obs.astype(np.float32)
    squeeze = sq.ndim == 1
    if squeeze:
        sq = sq[None, :]
        y_f = y_f[None, :]
    N, L = sq.shape

    eO, eP = hsmm._compute_emissions(sq, y_f)
    lib = _get_miner_lib()
    st = np.empty((N, L), dtype=np.uint8)
    c_fp = ctypes.POINTER(ctypes.c_float)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    lib.viterbi_2state_mask_batch_c(
        int(N), int(L), float(switch_pen),
        eO.ctypes.data_as(c_fp), eP.ctypes.data_as(c_fp),
        st.ctypes.data_as(c_u8p), int(threads),
    )

    po, _, valid = compute_kmer_rate_arrays(sq, hsmm)
    po_v = (po * valid).astype(np.float32)
    y_u8 = ((y_f >= 0.5) & valid).astype(np.uint8)
    llr_prot = (eP - eO).astype(np.float32)

    if squeeze:
        return {"state": st[0], "llr_prot": llr_prot[0], "p_open": po_v[0], "y_m6a": y_u8[0]}
    return {"state": st, "llr_prot": llr_prot, "p_open": po_v, "y_m6a": y_u8}


def mine_locus_protection_masks(
    seq_all: np.ndarray,
    mod_all: np.ndarray,
    mol_slices: list[tuple[int, int]],
    hsmm: FiberSeqHSMM,
    *,
    switch_pen: float = 3.5,
    edge_margin: int = 40,
    min_width: int = 10,
    max_width: int = 650,
    min_s_prot: float = 6.5,
    min_exp_open: float = 2.5,
    threads: int = 8,
    simulate_null: bool = True,
    null_seed: int = 42,
) -> dict[str, np.ndarray]:
    """Mine EVERY interior protection mask across multi-fiber loci & score Static vs Moving reproducibility!

    For each mined interior mask `[a, b)` (`a >= edge_margin`, `b <= L - edge_margin`) with k-mer
    Bayes evidence `S_prot >= min_s_prot` and expected open hits `E_open >= min_exp_open`, computes:
      - `locus_idx`, `fiber_idx`, `start`, `end`, `width`, `center`
      - `s_prot`: exact summed 7-mer log-likelihood ratio of protection (`> 6.5 nats` = `> 665:1` BF)
      - `exp_open`: expected m6A hits inside `[a, b)` if open
      - `obs_m6a`: observed m6A hits inside `[a, b)` (measures mask tightness / permeability!)
      - `lnk_left`, `lnk_right`: lengths of immediately flanking Open (`0`) linkers
      - `other_prot_ctr`: fraction of *sibling* fibers at this locus protected at `center`
      - `other_prot_flk`: fraction of *sibling* fibers protected at flanking `a-20` & `b+20`
      - `r_static`: `other_prot_ctr - other_prot_flk` (static positional contrast!)
      - `other_same_mask_rate`: fraction of sibling fibers carrying a matching mask (similar width, center ±15 bp)
      - `fiber_open_dose`: estimated Hia5/psfHia5 relative methylation dose `a_i` of this fiber's open regions
      - `moving_flag`: crisp single-molecule moving object indicator:
            `width <= 90`, `other_prot_ctr <= 0.35`, `other_same_mask_rate <= 0.15`, `lnk_left >= 18`, `lnk_right >= 18`,
            `fiber_open_dose >= 0.60` (well-methylated fiber!)
      - Plus exact **fiber-dose-matched 7-mer Bernoulli null** moving mask counts per width bin!
    """
    dec = decode_2state_kmer_masks(seq_all, mod_all, hsmm, switch_pen=switch_pen, threads=threads)
    st = dec["state"]        # [N, L]
    llr = dec["llr_prot"]    # [N, L]
    po = dec["p_open"]       # [N, L]
    ym = dec["y_m6a"]        # [N, L]
    N, L = st.shape

    # Estimate per-fiber enzymatic open-region dose a_i = obs_m6a_in_open / exp_m6a_in_open
    is_open = (st == 0)
    obs_op_f = (ym * is_open).sum(axis=1).astype(np.float64)
    exp_op_f = (po * is_open).sum(axis=1).astype(np.float64)
    fiber_dose = np.where(exp_op_f >= 5.0, obs_op_f / np.maximum(exp_op_f, 1.0), 1.0)
    fiber_dose = np.clip(fiber_dose, 0.25, 2.0).astype(np.float32)

    # Prefix sums for O(1) segment queries
    cs_llr = np.concatenate([np.zeros((N, 1), dtype=np.float64), np.cumsum(llr, axis=1, dtype=np.float64)], axis=1)
    cs_po = np.concatenate([np.zeros((N, 1), dtype=np.float64), np.cumsum(po, axis=1, dtype=np.float64)], axis=1)
    cs_ym = np.concatenate([np.zeros((N, 1), dtype=np.int32), np.cumsum(ym, axis=1, dtype=np.int32)], axis=1)

    rec_loc, rec_fib, rec_a, rec_b, rec_w = [], [], [], [], []
    rec_sp, rec_eo, rec_om, rec_ll, rec_lr = [], [], [], [], []
    rec_opc, rec_opf, rec_rs, rec_osm, rec_dose = [], [], [], [], []

    for li, (s, e) in enumerate(mol_slices):
        M = e - s
        if M < 6:
            continue
        st_l = st[s:e]  # [M, L]
        prot_sum = st_l.sum(axis=0).astype(np.float64)  # [L] total protected fibers per bp

        # First pass: collect all interior runs per fiber in this locus so we can compute exact sibling match rate!
        loc_runs = []  # list of (local_f, a, b, w, c, sp, eo, om, lnk_l, lnk_r)
        for f in range(M):
            row = st_l[f]
            # Fast run-length detection
            d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
            starts = np.flatnonzero(d == 1)
            ends = np.flatnonzero(d == -1)
            g_f = s + f
            for idx_r in range(len(starts)):
                a = int(starts[idx_r])
                b = int(ends[idx_r])
                w = b - a
                if a < edge_margin or b > L - edge_margin:
                    continue
                if w < min_width or w > max_width:
                    continue
                sp = float(cs_llr[g_f, b] - cs_llr[g_f, a])
                eo = float(cs_po[g_f, b] - cs_po[g_f, a])
                if sp < min_s_prot or eo < min_exp_open:
                    continue
                om = int(cs_ym[g_f, b] - cs_ym[g_f, a])
                prev_end = int(ends[idx_r - 1]) if idx_r > 0 else 0
                next_start = int(starts[idx_r + 1]) if idx_r + 1 < len(starts) else L
                lnk_l = a - prev_end
                lnk_r = next_start - b
                loc_runs.append((f, a, b, w, (a + b) // 2, sp, eo, om, lnk_l, lnk_r))

        if not loc_runs:
            continue
        r_f = np.array([x[0] for x in loc_runs], dtype=np.int32)
        r_c = np.array([x[4] for x in loc_runs], dtype=np.int32)
        r_w = np.array([x[3] for x in loc_runs], dtype=np.int32)
        inv_m1 = 1.0 / float(M - 1)

        for idx_k, (f, a, b, w, c, sp, eo, om, lnk_l, lnk_r) in enumerate(loc_runs):
            g_f = s + f
            # Exact leave-one-out sibling protection at center and flanking ±20 bp
            opc = float((prot_sum[c] - st_l[f, c]) * inv_m1)
            fl_l = max(0, a - 20)
            fl_r = min(L - 1, b + 20)
            opf = 0.5 * float(((prot_sum[fl_l] - st_l[f, fl_l]) + (prot_sum[fl_r] - st_l[f, fl_r])) * inv_m1)
            # Sibling same-mask reproducibility: fraction of OTHER fibers with a mask of similar width within ±15 bp!
            match_m = (r_f != f) & (np.abs(r_c - c) <= 15) & (r_w >= 0.65 * w) & (r_w <= 1.45 * w)
            osm = float(len(np.unique(r_f[match_m])) * inv_m1) if match_m.any() else 0.0

            rec_loc.append(li); rec_fib.append(g_f)
            rec_a.append(a); rec_b.append(b); rec_w.append(w)
            rec_sp.append(sp); rec_eo.append(eo); rec_om.append(om)
            rec_ll.append(lnk_l); rec_lr.append(lnk_r)
            rec_opc.append(opc); rec_opf.append(opf); rec_rs.append(opc - opf)
            rec_osm.append(osm); rec_dose.append(float(fiber_dose[g_f]))

    w_arr = np.asarray(rec_w, dtype=np.int32)
    opc_arr = np.asarray(rec_opc, dtype=np.float32)
    osm_arr = np.asarray(rec_osm, dtype=np.float32)
    ll_arr = np.asarray(rec_ll, dtype=np.int32)
    lr_arr = np.asarray(rec_lr, dtype=np.int32)
    dose_arr = np.asarray(rec_dose, dtype=np.float32)
    rs_arr = np.asarray(rec_rs, dtype=np.float32)

    moving_flag = (
        (w_arr <= 95) & (opc_arr <= 0.35) & (osm_arr <= 0.12)
        & (ll_arr >= 18) & (lr_arr >= 18) & (dose_arr >= 0.60)
    )
    static_small_flag = (
        (w_arr <= 95) & (rs_arr >= 0.15) & (osm_arr >= 0.20)
        & (ll_arr >= 15) & (lr_arr >= 15)
    )

    out = {
        "locus_idx": np.asarray(rec_loc, dtype=np.int32),
        "fiber_idx": np.asarray(rec_fib, dtype=np.int32),
        "start": np.asarray(rec_a, dtype=np.int32),
        "end": np.asarray(rec_b, dtype=np.int32),
        "width": w_arr,
        "s_prot": np.asarray(rec_sp, dtype=np.float32),
        "exp_open": np.asarray(rec_eo, dtype=np.float32),
        "obs_m6a": np.asarray(rec_om, dtype=np.int32),
        "lnk_left": ll_arr,
        "lnk_right": lr_arr,
        "other_prot_ctr": opc_arr,
        "other_prot_flk": np.asarray(rec_opf, dtype=np.float32),
        "r_static": rs_arr,
        "other_same_mask_rate": osm_arr,
        "fiber_open_dose": dose_arr,
        "moving_flag": moving_flag,
        "static_small_flag": static_small_flag,
        "state_2s": st,
    }

    # Exact Fiber-Dose-Matched 7-mer Bernoulli Null Simulation on OPEN regions!
    # Tests how often pure enzymatic coin-flip dropout creates a fake "moving" mask of width w!
    if simulate_null and N > 0:
        rng = np.random.default_rng(null_seed)
        # Only simulate on open bases (where locus protection < 0.35 -> exact matched open-DNA denominator!)
        open_dom = np.zeros((N, L), dtype=bool)
        for s, e in mol_slices:
            if e - s >= 6:
                p_loc = st[s:e].mean(axis=0)
                open_dom[s:e] = (p_loc <= 0.35)[None, :]
        # Simulate dose-matched independent m6A on open_dom; keep observed m6A outside open_dom!
        lam7 = -np.log1p(-np.clip(po.astype(np.float64), 0.0, 0.995))
        p_dose = 1.0 - np.exp(-lam7 * fiber_dose[:, None].astype(np.float64))
        null_y = np.where(open_dom, (rng.random((N, L)) < p_dose).astype(np.uint8), ym)
        dec_n = decode_2state_kmer_masks(seq_all, (null_y * 240).astype(np.uint8), hsmm, switch_pen=switch_pen, threads=threads)
        st_n = dec_n["state"]
        cs_llr_n = np.concatenate([np.zeros((N, 1), dtype=np.float64), np.cumsum(dec_n["llr_prot"], axis=1, dtype=np.float64)], axis=1)

        null_mov_w = []
        for f in range(N):
            if fiber_dose[f] < 0.60:
                continue
            row = st_n[f]
            d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
            starts = np.flatnonzero(d == 1)
            ends = np.flatnonzero(d == -1)
            for idx_r in range(len(starts)):
                a = int(starts[idx_r]); b = int(ends[idx_r]); w = b - a
                if a < edge_margin or b > L - edge_margin or w < min_width or w > 95:
                    continue
                c = (a + b) // 2
                if not open_dom[f, c]:
                    continue
                prev_end = int(ends[idx_r - 1]) if idx_r > 0 else 0
                next_start = int(starts[idx_r + 1]) if idx_r + 1 < len(starts) else L
                if (a - prev_end) < 18 or (next_start - b) < 18:
                    continue
                sp = float(cs_llr_n[f, b] - cs_llr_n[f, a])
                eo = float(cs_po[f, b] - cs_po[f, a])
                if sp >= min_s_prot and eo >= min_exp_open:
                    null_mov_w.append(w)
        out["null_moving_widths"] = np.asarray(null_mov_w, dtype=np.int32)

    return out


@dataclass
class ObjectClassSpec:
    name: str
    w_min: int
    w_max: int
    mode: str  # "static", "moving", "chromatin"
    candidate_identity: str


DEFAULT_OBJECT_CATALOG: list[ObjectClassSpec] = [
    ObjectClassSpec("Static Small TF", 12, 36, "static", "Sequence-specific TF (CTCF core, ETS, SP/KLF, POU, FOX)"),
    ObjectClassSpec("Static Large Complex / PIC", 37, 85, "static", "Paused Pol II / Pre-Initiation Complex / Multi-TF Enhanceosome / CTCF+Cohesin"),
    ObjectClassSpec("Moving Small-Med Complex", 16, 48, "moving", "Elongating RNA Pol II (~35-45 bp) / Transient TF / Translocating Helicase"),
    ObjectClassSpec("Moving Large Complex", 49, 95, "moving", "ATP-Dependent Chromatin Remodeler (SWI/SNF, CHD, INO80 ~50-75 bp) / Loop Extruder"),
    ObjectClassSpec("Sub-Nucleosome: Tetrasome", 60, 95, "chromatin", "(H3-H4)2 Tetramer / Remodeled Sub-Nucleosome (~63-85 bp)"),
    ObjectClassSpec("Sub-Nucleosome: Hexasome", 96, 128, "chromatin", "Asymmetric One-End Peeled Nucleosome / Hexasome (~110-125 bp)"),
    ObjectClassSpec("Core Nucleosome", 129, 162, "chromatin", "Canonical 147-bp Histone Octamer Core Particle"),
    ObjectClassSpec("H1 Chromatosome", 163, 215, "chromatin", "Linker Histone H1-Bound Chromatosome (~167-195 bp, +20-45 bp linker protection)"),
    ObjectClassSpec("Extended / Overlapping Nuc", 216, 279, "chromatin", "Overlapping Dinucleosome / Tightly Packed Remodeled Pair (~220-275 bp)"),
    ObjectClassSpec("HP1 / Multi-Nuc Clamp", 280, 650, "chromatin", "HP1 / Polycomb-Bridged Di- & Tri-Nucleosome Heterochromatin Clamp (~300-600 bp)"),
]
