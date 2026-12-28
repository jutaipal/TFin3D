#!/usr/bin/env python3
"""Osmala CAP-SELEX TF-Pair Spacing & Orientation Benchmark (Thread 2 -> TFin3D LEADERBOARD cap_selex_spacing).

Evaluates CrystalLatticeVoxelNetV2 zero-shot on real Osmala CAP-SELEX TF pairs where both TF1 and TF2
have experimental crystal structures in TFin3D (Tier 1-2 PDBs with `_motif_mapping.json`):
  1. Reads each CAP-SELEX motif's top k-mer from Osmala sequence-to-affinity-data.zip.
  2. Scans TF1 and TF2 monomer `.pfmc2` PWMs against the CAP-SELEX consensus to locate the exact
     experimental spacing & orientation `(delta_exp, same_strand_exp)`.
  3. Transforms TF1's and TF2's experimental monomer PDB heavy atoms into a shared ideal B-DNA
     cylindrical coordinate frame (base-pair 1 of TF1 at z = 0, x = motif->partner C1', z = 5'->3'),
     using exact C2-dyad inversion `(x, -y, -z)` for antiparallel (`same_strand=False`) orientations.
  4. Slides TF2 across all candidate spacings `delta in [-10, +16]` in the experimental orientation
     and scores every placement zero-shot with:
       - Baseline: TFin3D rigid steric clash count (zero attractive cooperativity)
       - CrystalLatticeVoxelNetV2: `sum_dlogp_id`, `sum_decoy`, `sum_dchi_ent`, `sum_combined`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import zipfile
from pathlib import Path

import gemmi
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pfmc2"))
from dna_motif_vector import B_RISE, B_TWIST, unit  # noqa: E402
from steric_kernel import parse_pfmc2_file  # noqa: E402

from audit_datasets import read_xlsx_sheet  # noqa: E402
from crystal_lattice import (  # noqa: E402
    AA_TO_IDX,
    BACKBONE_ATOMS,
    _primary_conformer_atoms,
    atom_type_id,
    backbone_frame,
    download_cif,
)
from voxel_lattice_model import voxelize_batch_gpu  # noqa: E402
from voxel_lattice_v2 import CrystalLatticeVoxelNetV2, compute_thermo_scores_v2  # noqa: E402

BASES = "ACGT"
BASE_TO_IDX = {b: i for i, b in enumerate(BASES)}
RC_TRANS = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def revcomp(s: str) -> str:
    return s.translate(RC_TRANS)[::-1]


def pwm_log_odds(counts: np.ndarray) -> np.ndarray:
    p = (counts + 0.5) / (counts.sum(axis=0, keepdims=True) + 2.0)
    return np.log2(p / 0.25)


def best_pwm_match(seq: str, lo: np.ndarray) -> tuple[float, int, int, float]:
    """Ungapped partial-overlap PWM scan allowing internal/terminal 'N' (scored as 0 bits).
    Returns (best_score_bits, col0_0based_on_fwd_seq, strand [+1 or -1], second_best_gap)."""
    W = lo.shape[1]
    L = len(seq)
    pad = W
    hits = []
    for strand in (1, -1):
        s = seq if strand == 1 else revcomp(seq)
        padded = ("N" * pad) + s + ("N" * pad)
        for off in range(len(padded) - W + 1):
            sub = padded[off : off + W]
            n_obs = 0
            sc = 0.0
            for j, ch in enumerate(sub):
                if ch in BASE_TO_IDX:
                    sc += float(lo[BASE_TO_IDX[ch], j])
                    n_obs += 1
            if n_obs < min(5, W):
                continue
            # Start of motif col-0 on `s` is `off - pad`
            s_start = off - pad
            col0_fwd = s_start if strand == 1 else (L - 1 - s_start)
            hits.append((sc, col0_fwd, strand))
    if not hits:
        return -1e9, 0, 1, 0.0
    hits.sort(key=lambda x: -x[0])
    gap = hits[0][0] - hits[1][0] if len(hits) > 1 else hits[0][0]
    return hits[0][0], hits[0][1], hits[0][2], gap


def load_monomer_in_bdna_frame(pfmc2_path: Path, mapping_path: Path, cif_cache: Path) -> dict | None:
    """Load monomer PDB chain atoms and transform them into canonical B-DNA coordinates where
    motif column 1 sits at z=0, x points motif->partner C1', z points 5'->3'."""
    rec = parse_pfmc2_file(pfmc2_path)
    mp = json.loads(mapping_path.read_text())
    pdb = mp["structure_id"].upper()
    pchain = mp["protein_chain"]
    cif = download_cif(pdb, cif_cache)
    if cif is None:
        return None
    st = gemmi.read_structure(str(cif))
    if len(st) == 0:
        return None
    model = st[0]

    # Collect paired C1' coordinates for observed motif columns
    col_c1_fwd, col_c1_rev, col_nums = [], [], []
    def _find_c1(nid: str):
        # Format like "W.15. "
        parts = nid.split(".")
        ch_id, num_s = parts[0], parts[1]
        num = int(num_s)
        for ch in model:
            if ch.name == ch_id:
                for r in ch:
                    if r.seqid.num == num:
                        a = r.find_atom("C1'", "\x00")
                        if a is not None:
                            return np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
        return None

    for row in mp.get("nucleotide_mapping", []):
        if row.get("observed") and row.get("paired") and row.get("forward") and row.get("reverse"):
            p1 = _find_c1(row["forward"])
            p2 = _find_c1(row["reverse"])
            if p1 is not None and p2 is not None:
                col_nums.append(int(row["column"]))
                col_c1_fwd.append(p1)
                col_c1_rev.append(p2)

    if len(col_nums) < 4:
        return None

    c1f = np.asarray(col_c1_fwd, dtype=np.float64)
    c1r = np.asarray(col_c1_rev, dtype=np.float64)
    bp = 0.5 * (c1f + c1r)
    cols = np.asarray(col_nums, dtype=np.int64)

    # Fit straight DNA axis along increasing column order
    ctr = bp.mean(axis=0)
    _, _, vh = np.linalg.svd(bp - ctr, full_matrices=False)
    ez = unit(vh[0])
    if float((bp[-1] - bp[0]) @ ez) < 0:
        ez = -ez

    # Reference at first observed paired column c0, then extrapolate back to column 1 via ideal B-DNA
    c0 = int(cols[0])
    vx = c1r[0] - c1f[0]
    vx = vx - np.dot(vx, ez) * ez
    ex0 = unit(vx)
    ey0 = np.cross(ez, ex0)
    # Extrapolate from col c0 back to col 1 by step = 1 - c0
    step = 1 - c0
    ang = math.radians(step * B_TWIST)
    ca, sa = math.cos(ang), math.sin(ang)
    ex1 = ca * ex0 + sa * ey0
    ey1 = -sa * ex0 + ca * ey0
    origin1 = bp[0] + (step * B_RISE) * ez
    R_dna = np.stack([ex1, ey1, ez], axis=0)  # world -> B-DNA local: p_dna = (p_world - origin1) @ R_dna.T

    # Extract protein chain atoms in canonical B-DNA coordinates
    prot_ch = None
    for ch in model:
        if ch.name == pchain:
            prot_ch = ch
            break
    if prot_ch is None:
        return None

    residues = []
    xyz_l, tid_l, ridx_l, name_l = [], [], [], []
    for res in prot_ch:
        if res.name not in AA_TO_IDX:
            continue
        atoms, _ = _primary_conformer_atoms(res)
        amap = {a.name: a for a in atoms}
        if not all(k in amap for k in ("N", "CA", "C")):
            continue
        ridx = len(residues)
        def _to_dna(a):
            return (np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64) - origin1) @ R_dna.T
        residues.append({
            "aa_idx": AA_TO_IDX[res.name],
            "n": _to_dna(amap["N"]),
            "ca": _to_dna(amap["CA"]),
            "c": _to_dna(amap["C"]),
        })
        for a in atoms:
            tid = atom_type_id(res.name, a.name, a.element.name, is_water=False)
            if tid < 0:
                continue
            xyz_l.append(_to_dna(a))
            tid_l.append(tid)
            ridx_l.append(ridx)
            name_l.append(a.name)

    if len(residues) < 20:
        return None
    return {
        "pdb": pdb,
        "width": rec.width,
        "lo": pwm_log_odds(rec.counts),
        "residues": residues,
        "xyz": np.asarray(xyz_l, dtype=np.float64),
        "tid": np.asarray(tid_l, dtype=np.uint8),
        "ridx": np.asarray(ridx_l, dtype=np.int32),
        "name": name_l,
    }


def place_in_bdna(xyz: np.ndarray, delta_bp: int, same_strand: bool) -> np.ndarray:
    """Place monomer coordinates onto ideal B-DNA with its motif col-1 at base-pair `1 + delta_bp`
    and orientation `same_strand` (+1 parallel vs -1 antiparallel via exact C2 dyad about x-axis!)."""
    pts = xyz.copy()
    if not same_strand:
        # C2 dyad symmetry at bp 1: motif strand <-> partner strand flips (x, y, z) -> (x, -y, -z)
        # Wait: x points motif -> partner! Swapping motif <-> partner flips x -> -x, z -> -z, keeping right-handed y -> +y!
        pts[:, 0] = -pts[:, 0]
        pts[:, 2] = -pts[:, 2]
    # Helical screw translation by delta_bp along +z
    ang = math.radians(delta_bp * B_TWIST)
    ca, sa = math.cos(ang), math.sin(ang)
    x_new = ca * pts[:, 0] - sa * pts[:, 1]
    y_new = sa * pts[:, 0] + ca * pts[:, 1]
    z_new = pts[:, 2] + delta_bp * B_RISE
    return np.stack([x_new, y_new, z_new], axis=-1)


@torch.no_grad()
def run_capselex_benchmark(
    xlsx_path: Path,
    s2a_zip: Path,
    atlas_index: Path,
    pfmc2_root: Path,
    ckpt_paths: list[Path],
    cif_cache: Path,
    out_json: Path,
) -> dict:
    # 1. Index Tier 1 & Tier 2 monomer PDBs with `_motif_mapping.json`
    with open(atlas_index) as f:
        atlas_rows = list(csv.DictReader(f, delimiter="\t"))

    tf_to_monomer: dict[str, dict] = {}
    for r in atlas_rows:
        if r["tier"] not in ("1", "2") or r.get("is_sym_rep") != "1":
            continue
        tf = r["tf"].upper()
        if tf in tf_to_monomer:
            continue
        pfm_p = pfmc2_root / "atlas_v03" / r["pfmc2_relpath"]
        # Find matching `_motif_mapping.json` in catalogue_v4 or tiered_atlas
        stem = pfm_p.stem
        cands = list(pfmc2_root.rglob(f"{stem}_motif_mapping.json"))
        if not cands:
            continue
        mono = load_monomer_in_bdna_frame(pfm_p, cands[0], cif_cache)
        if mono is not None:
            tf_to_monomer[tf] = mono
    print(f"Loaded {len(tf_to_monomer)} Tier 1-2 monomer PDBs in canonical B-DNA frame.", flush=True)

    # 2. Find Osmala CAP-SELEX TF pairs where BOTH TF1 and TF2 are in tf_to_monomer
    s4 = read_xlsx_sheet(xlsx_path, 4)
    hdr = s4[0]
    s4_rows = [dict(zip(hdr, r + [""] * (len(hdr) - len(r)))) for r in s4[1:] if any(r)]

    pairs = []
    with zipfile.ZipFile(s2a_zip) as z:
        avail = {Path(n).stem: n for n in z.namelist()
                 if "separate_without_protein_sequences/" in n and not n.endswith("/") and "__MACOSX" not in n}
        for d in s4_rows:
            if d.get("included_in_S2A") != "yes" or d.get("experiment") != "CAP-SELEX":
                continue
            tf1, tf2 = d["TF1"].upper(), d["TF2"].upper()
            if tf1 not in tf_to_monomer or tf2 not in tf_to_monomer:
                continue
            mid = d["motif_ID"]
            if mid not in avail:
                continue
            with z.open(avail[mid]) as f:
                f.readline()
                first = f.readline().decode().strip().split("\t")
            if not first:
                continue
            top_km = first[0].strip().upper().strip("N")
            if len(top_km) < 9:
                continue

            m1, m2 = tf_to_monomer[tf1], tf_to_monomer[tf2]
            sc1, c1, s1, gap1 = best_pwm_match(top_km, m1["lo"])
            sc2, c2, s2, gap2 = best_pwm_match(top_km, m2["lo"])
            if sc1 < 3.5 or sc2 < 3.5:
                continue
            # Relative spacing delta_exp of TF2 col-1 in TF1's col-1 frame (TF1 at col 0, strand +1):
            delta_exp = (c2 - c1) * s1
            same_strand_exp = (s1 == s2)
            if not (-20 <= delta_exp <= 25):
                continue
            pairs.append({
                "motif_ID": mid, "tf1": tf1, "tf2": tf2, "type": d["type"],
                "top_kmer": top_km, "delta_exp": int(delta_exp), "same_strand_exp": bool(same_strand_exp),
                "sc1": round(sc1, 2), "sc2": round(sc2, 2),
            })

    print(f"Resolved {len(pairs)} CAP-SELEX TF pairs with exact experimental (delta_exp, orientation) & Tier 1-2 PDBs.", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_out = {"n_pairs": len(pairs), "models": {}}

    for ckpt in ckpt_paths:
        ck = torch.load(ckpt, map_location=device, weights_only=True)
        model = CrystalLatticeVoxelNetV2(base_ch=ck.get("base_ch", 24)).to(device)
        model.load_state_dict(ck["state_dict"])
        model.eval()

        per_pair = []
        for pr in pairs:
            m1, m2 = tf_to_monomer[pr["tf1"]], tf_to_monomer[pr["tf2"]]
            d_exp = pr["delta_exp"]
            ss_exp = pr["same_strand_exp"]
            # Evaluate 21 spacings around d_exp (or [-12, +18]) in the experimental orientation
            deltas = list(range(max(-14, d_exp - 10), min(20, d_exp + 11)))
            if d_exp not in deltas:
                deltas.append(d_exp)

            rows = []
            for delta in deltas:
                xyz2 = place_in_bdna(m2["xyz"], delta, ss_exp)
                dmat = np.linalg.norm(m1["xyz"][:, None, :] - xyz2[None, :, :], axis=2)
                min_d = float(dmat.min())
                n_clash = int(np.sum(dmat < 2.2))
                i1, _ = np.nonzero(dmat <= 5.5)
                contact_r1 = sorted(set(int(m1["ridx"][i]) for i in i1))

                c_l, a_l, f_l, aa_l = [], [], [], []
                for ridx in contact_r1:
                    r = m1["residues"][ridx]
                    try:
                        org_cb, R = backbone_frame(r["n"], r["ca"], r["c"])
                    except ValueError:
                        continue
                    loc1 = (m1["xyz"] - org_cb[None, :]) @ R.T
                    mask1 = np.all(np.abs(loc1) <= 8.0, axis=1)
                    loc2 = (xyz2 - org_cb[None, :]) @ R.T
                    mask2 = np.all(np.abs(loc2) <= 8.0, axis=1)
                    if not np.any(mask2):
                        continue
                    idx1 = np.nonzero(mask1)[0]
                    fl1 = np.array([2 if (m1["ridx"][k] == ridx and m1["name"][k] not in BACKBONE_ATOMS) else 0 for k in idx1], dtype=np.uint8)
                    idx2 = np.nonzero(mask2)[0]
                    fl2 = np.ones(len(idx2), dtype=np.uint8)
                    c_l.append(np.concatenate([loc1[idx1], loc2[idx2]], axis=0).astype(np.float32))
                    a_l.append(np.concatenate([m1["tid"][idx1], m2["tid"][idx2]], axis=0))
                    f_l.append(np.concatenate([fl1, fl2], axis=0))
                    aa_l.append(r["aa_idx"])

                if not c_l:
                    rows.append({"delta": delta, "min_d": round(min_d, 2), "n_clash": n_clash, "n_res": 0,
                                 "steric_ok": int(n_clash == 0), "sum_id": 0.0, "sum_decoy": 0.0, "sum_comb": 0.0})
                    continue

                aa_t = torch.tensor(aa_l, dtype=torch.long, device=device)
                xb, _, _ = voxelize_batch_gpu(c_l, a_l, f_l, device, drop_inter=False)
                xu, _, _ = voxelize_batch_gpu(c_l, a_l, f_l, device, drop_inter=True)
                th = compute_thermo_scores_v2(model, xb, xu, aa_t)
                s_id = float(th["d_logp_id"].sum().item())
                s_dec = float(th["decoy_score"].sum().item())
                # Penalize severe backbone clashes softly so attractive contact peaks win cleanly over hard overlaps
                clash_pen = -0.25 * max(0, n_clash - 5)
                rows.append({
                    "delta": delta, "min_d": round(min_d, 2), "n_clash": n_clash, "n_res": len(c_l),
                    "steric_ok": int(n_clash <= 5),
                    "sum_id": round(s_id, 3), "sum_decoy": round(s_dec, 3),
                    "sum_comb": round(s_id + 0.5 * s_dec + clash_pen, 3),
                })

            exp_row = next(x for x in rows if x["delta"] == d_exp)
            # Compute percentile rank of d_exp (1.0 = best, 0.0 = worst; ties averaged!)
            def _pct_rank(key: str) -> float:
                val = exp_row[key]
                better = sum(1 for x in rows if x[key] > val)
                tied = sum(1 for x in rows if x[key] == val)
                # Normalized AUROC of experimental spacing vs all other candidate spacings
                return (len(rows) - 1 - better - 0.5 * (tied - 1)) / max(len(rows) - 1, 1)

            per_pair.append({
                **pr,
                "exp_row": exp_row,
                "auroc_steric_only": round(_pct_rank("steric_ok"), 4),
                "auroc_sum_id": round(_pct_rank("sum_id"), 4),
                "auroc_sum_decoy": round(_pct_rank("sum_decoy"), 4),
                "auroc_sum_comb": round(_pct_rank("sum_comb"), 4),
            })

        contacting = [x for x in per_pair if x["exp_row"]["n_res"] > 0]
        summary_m = {
            "n_total_pairs": len(per_pair),
            "n_contacting_pairs_at_exp": len(contacting),
            "all_mean_auroc_steric_only": round(float(np.mean([x["auroc_steric_only"] for x in per_pair])), 4) if per_pair else 0.0,
            "all_mean_auroc_sum_id": round(float(np.mean([x["auroc_sum_id"] for x in per_pair])), 4) if per_pair else 0.0,
            "all_mean_auroc_sum_decoy": round(float(np.mean([x["auroc_sum_decoy"] for x in per_pair])), 4) if per_pair else 0.0,
            "all_mean_auroc_sum_comb": round(float(np.mean([x["auroc_sum_comb"] for x in per_pair])), 4) if per_pair else 0.0,
            "contacting_mean_auroc_steric_only": round(float(np.mean([x["auroc_steric_only"] for x in contacting])), 4) if contacting else 0.0,
            "contacting_mean_auroc_sum_id": round(float(np.mean([x["auroc_sum_id"] for x in contacting])), 4) if contacting else 0.0,
            "contacting_mean_auroc_sum_decoy": round(float(np.mean([x["auroc_sum_decoy"] for x in contacting])), 4) if contacting else 0.0,
            "contacting_mean_auroc_sum_comb": round(float(np.mean([x["auroc_sum_comb"] for x in contacting])), 4) if contacting else 0.0,
            "pairs": per_pair,
        }
        all_out["models"][ckpt.stem] = summary_m
        print(f"=== CAP-SELEX [{ckpt.stem}] ===")
        print(json.dumps({k: v for k, v in summary_m.items() if k != "pairs"}, indent=2))

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(all_out, indent=2) + "\n")
    return all_out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--osmala-xlsx", type=Path, required=True)
    p.add_argument("--s2a-zip", type=Path, required=True)
    p.add_argument("--atlas-index", type=Path, required=True)
    p.add_argument("--pfmc2-root", type=Path, required=True)
    p.add_argument("--ckpts", nargs="+", type=Path, required=True)
    p.add_argument("--cif-cache", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()
    run_capselex_benchmark(args.osmala_xlsx, args.s2a_zip, args.atlas_index, args.pfmc2_root, args.ckpts, args.cif_cache, args.out_json)


if __name__ == "__main__":
    main()
