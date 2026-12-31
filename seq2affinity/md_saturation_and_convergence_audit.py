#!/usr/bin/env python3
"""Discriminating MD Diagnostics: Complex-Count Saturation vs. Trajectory-Length Convergence.

Implements the two inexpensive decision tests recommended before launching any large-scale
OpenMM GIST MD campaign:

  1. Zero-New-MD Complex-Count Subsample Curve (`subsample` mode):
     Evaluates nested complex subsets (`25% -> 50% -> 75% -> 100%` of already-simulated complexes,
     strictly grouped by `complex_id` with zero bound/unbound leakage) on a locked held-out fold
     of unseen complexes, reporting `r_log_g`, `r_dH`, `r_TdS` and marginal scaling slope.

  2. Trajectory-Length Split-Half Convergence Audit (`convergence` mode):
     Computes split-half reliability `r_half = corr(H1, H2)`, Spearman-Brown full-trajectory
     reliability `rho_SB = 2*r / (1 + r)`, and the theoretical noise-ceiling upper bound
     `sqrt(rho_SB)` for any student predictor on hydrated voxels (`g_water`, `dH_water`, `TdS_water`)
     at horizons such as `120 ps`, `1 ns`, and `5 ns`.

Decision rule comparing observed student unseen-fold correlation `r_student` (e.g. `v4`:
`r_log_g=0.886, r_dH=0.615, r_TdS=0.461`) against `noise_ceiling_120ps = sqrt(rho_SB)`:
  - `noise_ceiling - r_student <= 0.08`: TRAJECTORY_LENGTH_LIMITED (go longer per complex, not wider).
  - `noise_ceiling - r_student >= 0.20`: REPRESENTATION_OR_DIVERSITY_LIMITED (upgrade student / DNA channels first).
  - Otherwise: MIXED_BOTTLENECK.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size < 3:
        return 0.0
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def split_half_reliability(
    half1: np.ndarray,
    half2: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute split-half Pearson r, Spearman-Brown full-length reliability, and student noise ceiling."""
    h1 = np.asarray(half1, dtype=np.float64)
    h2 = np.asarray(half2, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        h1 = h1[m]
        h2 = h2[m]
    r_half = safe_pearson(h1, h2)
    r_clamped = max(0.0, min(0.999999, r_half))
    rho_sb = (2.0 * r_clamped) / (1.0 + r_clamped) if r_clamped > 0.0 else 0.0
    # Upper bound on Pearson r achievable by a deterministic noiseless predictor against a single
    # finite-length noisy trajectory realization of reliability rho_sb is sqrt(rho_sb).
    noise_ceiling = float(np.sqrt(max(0.0, rho_sb)))
    return {
        "n_voxels": int(h1.size),
        "r_split_half": round(r_half, 4),
        "rho_spearman_brown": round(rho_sb, 4),
        "student_noise_ceiling": round(noise_ceiling, 4),
    }


def diagnose_md_bottleneck(
    noise_ceiling_short: float,
    student_r: float,
    *,
    noise_margin: float = 0.08,
    repr_margin: float = 0.20,
) -> dict[str, object]:
    """Classify whether a GIST target is trajectory-length noise-limited or representation-limited."""
    headroom = float(noise_ceiling_short - student_r)
    if headroom <= noise_margin:
        verdict = "TRAJECTORY_LENGTH_LIMITED"
        action = "Extend production MD duration (e.g. 120 ps -> 2-5 ns) on existing complexes before adding more complexes."
    elif headroom >= repr_margin:
        verdict = "REPRESENTATION_OR_DIVERSITY_LIMITED"
        action = "Upgrade student architecture / DNA atom channels (or sample new chemical domains) before scaling rigid MD."
    else:
        verdict = "MIXED_BOTTLENECK"
        action = "Combine moderate trajectory extension (~1-2 ns) with student capacity / DNA channel upgrades."
    return {
        "noise_ceiling_short": round(float(noise_ceiling_short), 4),
        "student_r": round(float(student_r), 4),
        "headroom": round(headroom, 4),
        "verdict": verdict,
        "recommended_action": action,
    }


def build_nested_complex_subsamples(
    complex_ids: list[str] | np.ndarray,
    *,
    val_complex_ids: set[str],
    fractions: tuple[float, ...] = (0.25, 0.50, 0.75, 1.00),
    seed: int = 42,
) -> dict[float, dict[str, np.ndarray]]:
    """Build strictly nested, complex-disjoint train/val index masks for saturation curve testing.

    Guarantees:
      1. Zero overlap between any train complex and `val_complex_ids` (including bound/unbound pairs).
      2. Strictly nested complex ordering (`S_0.25 subseteq S_0.50 subseteq S_0.75 subseteq S_1.00`)
         so scaling differences are unconfounded by subsample redraw noise.
    """
    cids = np.asarray([str(c) for c in complex_ids])
    val_mask = np.isin(cids, sorted(val_complex_ids))
    train_unique = sorted(set(cids[~val_mask].tolist()))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_unique))
    ordered_train = [train_unique[i] for i in perm]

    out: dict[float, dict[str, np.ndarray]] = {}
    for frac in fractions:
        if not (0.0 < frac <= 1.0):
            raise ValueError(f"Fraction must be in (0, 1], got {frac}")
        k = max(1, int(round(frac * len(ordered_train))))
        chosen = set(ordered_train[:k])
        tr_mask = np.isin(cids, sorted(chosen))
        assert not np.any(tr_mask & val_mask), "Complex leakage detected between train and val!"
        out[float(frac)] = {
            "train_idx": np.nonzero(tr_mask)[0],
            "val_idx": np.nonzero(val_mask)[0],
            "n_train_complexes": k,
            "n_val_complexes": len(val_complex_ids),
        }
    return out


def summarize_saturation_curve(
    curve: list[dict[str, float]],
    *,
    metric_key: str,
    flat_delta_thresh: float = 0.005,
) -> dict[str, object]:
    """Summarize whether a complex-count scaling curve has saturated between the last two points."""
    ordered = sorted(curve, key=lambda r: r["fraction"])
    if len(ordered) < 2:
        raise ValueError("Need at least 2 points to summarize a scaling curve")
    prev, last = ordered[-2], ordered[-1]
    delta_last = float(last[metric_key] - prev[metric_key])
    delta_total = float(last[metric_key] - ordered[0][metric_key])
    saturated = abs(delta_last) <= flat_delta_thresh
    return {
        "metric": metric_key,
        "first_frac": prev["fraction"] if len(ordered) == 2 else ordered[0]["fraction"],
        "last_frac": last["fraction"],
        "total_gain": round(delta_total, 4),
        "last_step_gain": round(delta_last, 4),
        "saturated": bool(saturated),
    }


def evaluate_convergence_horizons(
    horizon_pairs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]],
    *,
    student_r_ref: float,
    short_horizon_key: str = "120ps",
) -> dict[str, object]:
    """Evaluate split-half reliability across MD horizons (e.g. '120ps', '1ns', '5ns')."""
    per_horizon = {}
    for key, (h1, h2, mask) in horizon_pairs.items():
        per_horizon[key] = split_half_reliability(h1, h2, mask=mask)
    short_ceiling = per_horizon[short_horizon_key]["student_noise_ceiling"]
    diagnosis = diagnose_md_bottleneck(short_ceiling, student_r_ref)
    return {
        "horizons": per_horizon,
        "diagnosis": diagnosis,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("convergence_npz", "subsample_manifest"), required=True)
    ap.add_argument("--input-npz", type=Path, help="NPZ with <horizon>_h1_<field>, <horizon>_h2_<field>, <horizon>_mask")
    ap.add_argument("--horizons", default="120ps,1ns,5ns")
    ap.add_argument("--student-r-log-g", type=float, default=0.8859)
    ap.add_argument("--student-r-dH", type=float, default=0.6153)
    ap.add_argument("--student-r-TdS", type=float, default=0.4609)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    if args.mode == "convergence_npz":
        if not args.input_npz or not args.input_npz.exists():
            raise FileNotFoundError(f"Missing --input-npz: {args.input_npz}")
        data = np.load(args.input_npz)
        horizons = [h.strip() for h in args.horizons.split(",") if h.strip()]
        refs = {"log_g": args.student_r_log_g, "dH": args.student_r_dH, "TdS": args.student_r_TdS}
        report = {}
        for field, r_ref in refs.items():
            pairs = {}
            for hz in horizons:
                h1 = data[f"{hz}_h1_{field}"]
                h2 = data[f"{hz}_h2_{field}"]
                mask = data[f"{hz}_mask"] if f"{hz}_mask" in data else None
                pairs[hz] = (h1, h2, mask)
            report[field] = evaluate_convergence_horizons(
                pairs, student_r_ref=r_ref, short_horizon_key=horizons[0]
            )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    else:
        raise NotImplementedError("Use build_nested_complex_subsamples() inside the GIST training loop.")


if __name__ == "__main__":
    main()
