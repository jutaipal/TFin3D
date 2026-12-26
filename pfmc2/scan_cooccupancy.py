#!/usr/bin/env python3
"""Standalone CLI for 3D PFMC2 TF-pair co-occupancy and DNA sequence scanning.

Subcommands:
  1. `pair`: Scan all spacing and orientation geometries (`++`, `+-`, `-+`, `--`)
     for two TFs (by symbol from an atlas directory or explicit `.pfmc2` file paths),
     reporting steric clashes, opposite-groove co-occupancy, opposite-side binding
     (`Δφ >= 90°`, `phi_ov < 25°`), and asymmetric opposite-strand phosphate clamping.
  2. `seq`: Scan one or more DNA sequences (`--dna` or `--fasta`) with calibrated
     HT-SELEX PWMs from `.pfmc2` files, then evaluate pairwise 3D co-occupancy rules
     and optional Boltzmann co-occupancy probabilities (`BoltzmannFootprintCooccupancyNet`).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from footprint import read_pfmc2_footprint, score_pair_cooccupancy

_BASE_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
_RC_TRANS = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def revcomp(seq):
    return seq.translate(_RC_TRANS)[::-1]


def load_pfmc2_entry(path):
    """Load PFM, log2-odds PWM, calibrated random-DNA threshold, and 3D footprint from a `.pfmc2` file."""
    p = Path(path)
    lines = p.read_text().splitlines()
    fp = read_pfmc2_footprint(p)
    pfm = np.array([[float(x) for x in lines[r].split("\t")] for r in range(4)], dtype=np.float64)
    col_sums = np.maximum(pfm.sum(axis=0, keepdims=True), 1e-9)
    probs = (pfm + 0.5) / (col_sums + 2.0)
    pwm = np.log2(probs / 0.25)  # [4, W] bits
    cons = "".join("ACGT"[int(i)] for i in np.argmax(pfm, axis=0))
    r18 = lines[17].split("\t") if len(lines) >= 18 else []
    pdb_id = r18[2] if len(r18) >= 3 else "ND"
    motif_id = r18[3] if len(r18) >= 4 else p.stem
    fp["path"] = str(p)
    fp["name"] = p.stem.split("_")[0]
    fp["pdb_id"] = pdb_id
    fp["motif_id"] = motif_id
    fp["consensus"] = cons
    fp["pfm"] = pfm
    fp["pwm"] = pwm
    fp["max_bits"] = float(pwm.max(axis=0).sum())
    return fp


def _score_pwm_thresholds(pwm, *, n_null=20000, p_thresh=1e-3, seed=7):
    """Empirical random-DNA score threshold at target false-positive rate `p_thresh`."""
    rng = np.random.default_rng(seed)
    w = pwm.shape[1]
    idx = rng.integers(0, 4, size=(n_null, w))
    null_scores = pwm[idx, np.arange(w)[None, :]].sum(axis=1)
    return float(np.quantile(null_scores, max(0.0, min(1.0, 1.0 - p_thresh))))


def discover_atlas_entries(atlas_dir):
    """Index the best representative `.pfmc2` per TF symbol in `atlas_dir` (Tier 1 > 2 > 3, lowest resolution)."""
    atlas = Path(atlas_dir)
    by_tf = {}
    tier_rank = {"tier1": 1, "tier2": 2, "tier3": 3, "tier4": 4}
    for pf in sorted(atlas.rglob("*.pfmc2")):
        rel = pf.relative_to(atlas)
        tier_name = rel.parts[0] if len(rel.parts) >= 2 else "tier1"
        tr = tier_rank.get(tier_name, 9)
        tf = pf.parent.name.split("_")[0] if len(rel.parts) >= 2 else pf.stem.split("_")[0]
        lines = pf.read_text().splitlines()
        if len(lines) < 25:
            continue
        r22 = lines[21].split("\t")
        r23 = lines[22].split("\t")
        res = float(r23[0]) if r23 and r23[0] != "ND" else 99.0
        n_obs = sum(1 for tok in lines[24].split("\t") if tok != "ND")
        score_bits = float(r22[0]) if r22 and r22[0] != "ND" else 0.0
        key = (tr, -n_obs, res, -score_bits, pf.name)
        if tf not in by_tf or key < by_tf[tf][0]:
            by_tf[tf] = (key, pf)
    return {tf: pf for tf, (_, pf) in sorted(by_tf.items())}


def resolve_tf_spec(spec, atlas_map):
    p = Path(spec)
    if p.is_file():
        return load_pfmc2_entry(p)
    if spec in atlas_map:
        return load_pfmc2_entry(atlas_map[spec])
    up = spec.upper()
    if up in atlas_map:
        return load_pfmc2_entry(atlas_map[up])
    raise FileNotFoundError(f"TF or .pfmc2 path not found: {spec!r} (available atlas TFs: {len(atlas_map)})")


def scan_sequence_hits(seq, entries, *, p_thresh=1e-3, min_rel_score=0.55):
    """Scan DNA sequence on both strands with width-calibrated PWM thresholds; return sorted hit dicts."""
    s = seq.upper()
    L = len(s)
    hits = []
    for entry in entries:
        pwm = entry["pwm"]
        w = int(entry["width"])
        if w > L:
            continue
        thr = max(
            _score_pwm_thresholds(pwm, p_thresh=p_thresh),
            float(min_rel_score) * entry["max_bits"],
        )
        # Forward and reverse-complement scanning
        for strand in ("+", "-"):
            pwm_use = pwm if strand == "+" else pwm[::-1, ::-1]
            for i in range(0, L - w + 1):
                sub = s[i : i + w]
                if any(ch not in _BASE_IDX for ch in sub):
                    continue
                sc = float(sum(pwm_use[_BASE_IDX[ch], j] for j, ch in enumerate(sub)))
                if sc >= thr:
                    hits.append(dict(
                        tf=entry["name"],
                        motif_id=entry["motif_id"],
                        g_start=i + 1,
                        g_end=i + w,
                        center=i + 1 + 0.5 * (w - 1),
                        strand=strand,
                        score_bits=round(sc, 3),
                        rel_score=round(sc / max(1e-6, entry["max_bits"]), 3),
                        seq=sub if strand == "+" else revcomp(sub),
                        entry=entry,
                    ))
    # Deduplicate overlapping hits of the SAME TF within 2 bp (keep highest score)
    hits.sort(key=lambda h: -h["score_bits"])
    kept = []
    for h in hits:
        if any(
            k["tf"] == h["tf"] and k["strand"] == h["strand"] and abs(k["g_start"] - h["g_start"]) <= 2
            for k in kept
        ):
            continue
        kept.append(h)
    kept.sort(key=lambda h: (h["g_start"], h["tf"], h["strand"]))
    return kept


def read_fasta(path):
    records = []
    name, chunks = None, []
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                records.append((name, "".join(chunks)))
            name = line[1:].split()[0]
            chunks = []
        else:
            chunks.append(line)
    if name is not None:
        records.append((name, "".join(chunks)))
    return records


def cmd_pair(args):
    atlas_map = discover_atlas_entries(args.atlas) if args.atlas and Path(args.atlas).exists() else {}
    ea = resolve_tf_spec(args.tf_a, atlas_map)
    eb = resolve_tf_spec(args.tf_b, atlas_map)
    g_a = 50.0
    c_a = g_a + 0.5 * (ea["width"] - 1.0)
    rows = []
    for sa, sb in (("+", "+"), ("+", "-"), ("-", "+"), ("-", "-")):
        for dg in range(-args.max_shift, args.max_shift + 1):
            c_b = c_a + float(dg)
            g_b = c_b - 0.5 * (eb["width"] - 1.0)
            res = score_pair_cooccupancy(ea, g_a, sa, eb, g_b, sb, mode=args.mode)
            rows.append(dict(
                orient=f"{sa}{sb}",
                dg_ctr=dg,
                g_start_diff=round(g_b - g_a, 2),
                **res,
            ))

    if args.json:
        payload = dict(
            tf_a=dict(name=ea["name"], pdb=ea["pdb_id"], width=ea["width"], consensus=ea["consensus"], path=ea["path"]),
            tf_b=dict(name=eb["name"], pdb=eb["pdb_id"], width=eb["width"], consensus=eb["consensus"], path=eb["path"]),
            mode=args.mode,
            placements=rows,
        )
        print(json.dumps(payload, indent=2))
        return

    print(f"# PFMC2 3D Co-occupancy Scan ({args.mode} mode)")
    print(f"  TF A: {ea['name']} ({ea['pdb_id']}, W={ea['width']}, {ea['consensus']}) [{ea['path']}]")
    print(f"  TF B: {eb['name']} ({eb['pdb_id']}, W={eb['width']}, {eb['consensus']}) [{eb['path']}]")
    print("\nCompact map (X=clash, O=opposite_groove, S=opposite_side, .=compatible):")
    for orient in ("++", "+-", "-+", "--"):
        sub = [r for r in rows if r["orient"] == orient]
        toks = []
        for r in sub:
            sym = "X" if r["is_clash"] else ("O" if r["status"] == "opposite_groove_cooccupancy" else ("S" if r["is_opposite_side"] else "."))
            toks.append(f"{r['dg_ctr']:+d}:{sym}")
        print(f"  {orient}: " + " ".join(toks))

    opp_rows = [r for r in rows if (not r["is_clash"]) and (r["is_opposite_side"] or r["status"] == "opposite_groove_cooccupancy")]
    print(f"\nAllowed opposite-side / opposite-groove placements ({len(opp_rows)}):")
    print(f"  {'Ori':>3s} {'dCtr':>5s} {'Status':28s} {'dPhi':>6s} {'PhiOv':>6s} {'OppGrv':>6s} {'OppBB':>5s} {'BodyOv':>6s}")
    for r in opp_rows:
        print(
            f"  {r['orient']:>3s} {r['dg_ctr']:+5d} {r['status']:28s} "
            f"{(r['delta_phi_deg'] or 0.0):5.1f}° {r['phi_overlap_deg']:5.1f}° "
            f"{r['opposite_groove_bp']:6d} {r['opposite_strand_bb_bp']:5d} {r['body_overlap_bp']:6.2f}"
        )


def cmd_seq(args):
    atlas_map = discover_atlas_entries(args.atlas) if args.atlas and Path(args.atlas).exists() else {}
    if args.tfs:
        entries = [resolve_tf_spec(t, atlas_map) for t in args.tfs]
    else:
        entries = [load_pfmc2_entry(pf) for pf in atlas_map.values()]

    seqs = []
    if args.dna:
        seqs.append(("query", args.dna.strip()))
    if args.fasta:
        seqs.extend(read_fasta(args.fasta))
    if not seqs:
        raise SystemExit("Provide --dna SEQUENCE or --fasta FILE")

    all_out = []
    for seq_id, seq in seqs:
        hits = scan_sequence_hits(seq, entries, p_thresh=args.p_thresh, min_rel_score=args.min_rel_score)
        pairs_out = []
        for i in range(len(hits)):
            for j in range(i + 1, len(hits)):
                hi, hj = hits[i], hits[j]
                if abs(hi["center"] - hj["center"]) > args.max_dist:
                    continue
                res = score_pair_cooccupancy(
                    hi["entry"], hi["g_start"], hi["strand"],
                    hj["entry"], hj["g_start"], hj["strand"],
                    mode=args.mode,
                )
                pairs_out.append(dict(
                    tf_a=hi["tf"], g_start_a=hi["g_start"], strand_a=hi["strand"],
                    tf_b=hj["tf"], g_start_b=hj["g_start"], strand_b=hj["strand"],
                    dg_ctr=round(hj["center"] - hi["center"], 2),
                    **res,
                ))
        rec = dict(
            seq_id=seq_id,
            length=len(seq),
            hits=[{k: v for k, v in h.items() if k != "entry"} for h in hits],
            interactions=pairs_out,
        )
        all_out.append(rec)

    if args.json:
        print(json.dumps(all_out, indent=2))
        return

    for rec in all_out:
        print(f"\n=== {rec['seq_id']} (L={rec['length']} bp) | hits={len(rec['hits'])} | nearby pairs={len(rec['interactions'])} ===")
        for h in rec["hits"]:
            print(f"  HIT  {h['tf']:8s} {h['strand']} [{h['g_start']:3d}..{h['g_end']:3d}] {h['seq']:18s} {h['score_bits']:6.2f} bits ({h['rel_score']:.0%})")
        for pr in rec["interactions"]:
            tag = "CLASH" if pr["is_clash"] else ("OPP_GRV" if pr["status"] == "opposite_groove_cooccupancy" else ("OPP_SIDE" if pr["is_opposite_side"] else "COMPAT"))
            print(
                f"  PAIR {pr['tf_a']}({pr['strand_a']}@{pr['g_start_a']}) + {pr['tf_b']}({pr['strand_b']}@{pr['g_start_b']}) "
                f"dCtr={pr['dg_ctr']:+.1f} -> {tag:8s} ({pr['status']}, dPhi={pr['delta_phi_deg']}°, "
                f"phiOv={pr['phi_overlap_deg']}°, oppBB={pr['opposite_strand_bb_bp']}, oppGrv={pr['opposite_groove_bp']})"
            )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pair = sub.add_parser("pair", help="Scan all spacing & orientation geometries for two TFs")
    p_pair.add_argument("tf_a", help="TF symbol in --atlas or path to .pfmc2 file")
    p_pair.add_argument("tf_b", help="TF symbol in --atlas or path to .pfmc2 file")
    p_pair.add_argument("--atlas", default=str(Path(__file__).parent / "atlas_v03"))
    p_pair.add_argument("--max-shift", type=int, default=12)
    p_pair.add_argument("--mode", choices=("balanced", "strict"), default="balanced")
    p_pair.add_argument("--json", action="store_true")
    p_pair.set_defaults(func=cmd_pair)

    p_seq = sub.add_parser("seq", help="Scan DNA sequence(s) for PWM hits + 3D co-occupancy rules")
    p_seq.add_argument("--dna", help="Raw DNA sequence string")
    p_seq.add_argument("--fasta", help="FASTA file of DNA sequences")
    p_seq.add_argument("--atlas", default=str(Path(__file__).parent / "atlas_v03"))
    p_seq.add_argument("--tfs", nargs="+", help="Subset of TF symbols or .pfmc2 paths (default: all atlas TFs)")
    p_seq.add_argument("--p-thresh", type=float, default=1e-3, help="Random-DNA null p-value threshold per motif")
    p_seq.add_argument("--min-rel-score", type=float, default=0.55, help="Minimum fraction of max PWM bits")
    p_seq.add_argument("--max-dist", type=float, default=16.0, help="Max center-to-center distance (bp) for pair checks")
    p_seq.add_argument("--mode", choices=("balanced", "strict"), default="balanced")
    p_seq.add_argument("--json", action="store_true")
    p_seq.set_defaults(func=cmd_seq)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
