"""Ungapped full and partial PWM alignment with shuffled-PFM null controls."""
import numpy as np


def motif_information(pwm):
    """Return per-column information content (bits) and total information."""
    pwm = np.asarray(pwm, dtype=float)
    if pwm.ndim != 2 or pwm.shape[0] != 4 or not np.isfinite(pwm).all():
        raise ValueError("Expected finite 4 x L PWM")
    p = np.exp2(pwm)
    p /= p.sum(axis=0, keepdims=True)
    info = np.maximum(0.0, (p * np.log2(4.0 * p)).sum(axis=0))
    return info, float(info.sum())


def partial_hits(seqs, pwm, min_overlap=6, min_information_fraction=0.7):
    """Return candidate offsets in original motif coordinates (zero based).

    Rank by observed log odds; missing terminal columns contribute zero bits.
    Every observed DNA base inside the aligned window must be canonical A/C/G/T.
    Information fraction is a coverage filter, not a significance test.
    """
    pwm = np.asarray(pwm, dtype=float)
    info, total = motif_information(pwm)
    width = pwm.shape[1]
    eff_min_overlap = min(int(min_overlap), width)
    if min_overlap < 1 or not 0 <= min_information_fraction <= 1:
        raise ValueError("Invalid coverage thresholds")
    if total <= 1e-12:
        raise ValueError("Uninformative PWM")
    col_max = pwm.max(axis=0)
    hits = []
    for cid, seq in seqs:
        n = len(seq)
        for offset in range(eff_min_overlap - width, n - eff_min_overlap + 1):
            lo = max(0, -offset)
            hi = min(width, n - offset)
            if hi - lo < eff_min_overlap:
                continue
            fraction = float(info[lo:hi].sum() / total)
            if fraction + 1e-12 < min_information_fraction:
                continue
            word = seq[offset + lo : offset + hi]
            if any(b not in "ACGT" for b in word):
                continue
            idx = ["ACGT".index(b) for b in word]
            cols = np.arange(lo, hi)
            score = float(pwm[idx, cols].sum())
            max_overlap = float(col_max[lo:hi].sum())
            padded = "-" * lo + word + "-" * (width - hi)
            hits.append(
                dict(
                    chain=cid,
                    offset=offset,
                    motif_start=lo,
                    motif_end=hi,
                    overlap_bp=hi - lo,
                    is_partial=(lo > 0 or hi < width),
                    matched=word,
                    matched_padded=padded,
                    score=score,
                    max_overlap_bits=max_overlap,
                    information_fraction=fraction,
                )
            )
    return sorted(
        hits,
        key=lambda h: (-h["score"], h["is_partial"], h["chain"], h["offset"]),
    )


def shuffle_pfm_columns(matrix, seed=0):
    """Return a deterministic column-shuffled copy of a 4 x L PFM.

    Preserves column totals, base composition, width and total information content.
    Avoids returning the exact original or reverse-complement column order when possible.
    """
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != 4:
        raise ValueError("Expected 4 x L PFM")
    width = matrix.shape[1]
    rng = np.random.default_rng(seed)
    rc_mat = matrix[::-1, ::-1]
    if width <= 1:
        return matrix.copy()
    best = matrix[:, rng.permutation(width)]
    for _ in range(32):
        perm = rng.permutation(width)
        cand = matrix[:, perm]
        if not np.allclose(cand, matrix) and not np.allclose(cand, rc_mat):
            return cand
        best = cand
    return best


def _precompute_windows(seqs, width, min_overlap):
    """Precompute valid canonical A/C/G/T windows for fast shuffled-PFM scoring."""
    eff_min_overlap = min(int(min_overlap), width)
    windows = []
    for _, seq in seqs:
        n = len(seq)
        for offset in range(eff_min_overlap - width, n - eff_min_overlap + 1):
            lo = max(0, -offset)
            hi = min(width, n - offset)
            if hi - lo < eff_min_overlap:
                continue
            word = seq[offset + lo : offset + hi]
            if any(b not in "ACGT" for b in word):
                continue
            windows.append((lo, hi, np.array(["ACGT".index(b) for b in word], dtype=int)))
    return windows


def calibrate_with_shuffled_pfms(
    observed_score,
    seqs,
    matrix,
    *,
    pseudocount=0.5,
    min_overlap=6,
    min_information_fraction=0.7,
    n_shuffles=200,
    seed=42,
):
    """Calibrate an observed alignment score against column-shuffled PFMs on the same DNA.

    Uses the identical ungapped partial-alignment window rules and coverage filters.
    Returns empirical p-value (Phipson & Smyth +1 smoothing) and null distribution summary.
    """
    matrix = np.asarray(matrix, dtype=float)
    width = matrix.shape[1]
    p = matrix + pseudocount
    base_pwm = np.log2(4.0 * p / p.sum(axis=0, keepdims=True))
    base_info, total = motif_information(base_pwm)
    windows = _precompute_windows(seqs, width, min_overlap)
    if not windows or n_shuffles < 1:
        return dict(
            n_shuffles=0,
            valid_shuffles=0,
            empirical_p=None,
            null_mean=None,
            null_std=None,
            null_p95=None,
            null_max=None,
            score_z=None,
        )
    rng = np.random.default_rng(seed)
    null_scores = []
    for _ in range(n_shuffles):
        perm = rng.permutation(width)
        shuf_pwm = base_pwm[:, perm]
        shuf_info = base_info[perm]
        prefix = np.concatenate(([0.0], np.cumsum(shuf_info)))
        best = None
        for lo, hi, bidx in windows:
            frac = (prefix[hi] - prefix[lo]) / total
            if frac + 1e-12 < min_information_fraction:
                continue
            s = float(shuf_pwm[bidx, np.arange(lo, hi)].sum())
            if best is None or s > best:
                best = s
        if best is not None:
            null_scores.append(best)
    if not null_scores:
        return dict(
            n_shuffles=int(n_shuffles),
            valid_shuffles=0,
            empirical_p=None,
            null_mean=None,
            null_std=None,
            null_p95=None,
            null_max=None,
            score_z=None,
        )
    arr = np.asarray(null_scores, dtype=float)
    ge = int(np.sum(arr >= observed_score - 1e-9))
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    z = float((observed_score - mean) / std) if std > 1e-12 else None
    return dict(
        n_shuffles=int(n_shuffles),
        valid_shuffles=len(null_scores),
        empirical_p=float((ge + 1) / (len(null_scores) + 1)),
        null_mean=mean,
        null_std=std,
        null_p95=float(np.percentile(arr, 95)),
        null_max=float(arr.max()),
        score_z=z,
    )


if __name__ == "__main__":
    import unittest

    class Tests(unittest.TestCase):
        def test_truncated(self):
            motif = "AACCGGTT"
            p = np.full((4, len(motif)), 0.01)
            p[["ACGT".index(b) for b in motif], np.arange(len(motif))] = 0.97
            pwm = np.log2(4 * p)
            h = partial_hits([("A", "CCGGTT")], pwm)[0]
            self.assertEqual((h["offset"], h["motif_start"], h["motif_end"]), (-2, 2, 8))
            self.assertTrue(h["is_partial"])
            self.assertEqual(h["matched_padded"], "--CCGGTT")
            self.assertAlmostEqual(h["information_fraction"], 0.75)
            self.assertEqual(partial_hits([("A", "CCGGTT")], pwm, min_information_fraction=0.8), [])

        def test_full(self):
            p = np.full((4, 6), 0.01)
            p[0, :] = 0.97
            h = partial_hits([("A", "CAAAAAAG")], np.log2(4 * p))[0]
            self.assertEqual(h["offset"], 1)
            self.assertFalse(h["is_partial"])

        def test_shuffle_and_calibration(self):
            motif = "ACGTTGCAA"
            mat = np.full((4, len(motif)), 1.0)
            mat[["ACGT".index(b) for b in motif], np.arange(len(motif))] = 97.0
            shuf = shuffle_pfm_columns(mat, seed=7)
            self.assertEqual(shuf.shape, mat.shape)
            self.assertFalse(np.allclose(shuf, mat))
            p = mat + 0.5
            pwm = np.log2(4 * p / p.sum(axis=0))
            seqs = [("A", "GGACGTTGCAAGG"), ("B", "CCTTGCAACGTCC")]
            hit = partial_hits(seqs, pwm)[0]
            cal = calibrate_with_shuffled_pfms(hit["score"], seqs, mat, n_shuffles=100, seed=7)
            self.assertLess(cal["empirical_p"], 0.05)
            self.assertGreater(cal["score_z"], 2.0)

    unittest.main()
