#!/usr/bin/env python3
"""Unit tests for PFM-aware Tier-4 negative DNA controls (low-complexity & shifted-core guards)."""
import json
import unittest
from pathlib import Path

import numpy as np

from batch_tier4_boltz2 import (
    _max_homopolymer_run,
    make_consensus_and_control,
    make_consensus_and_shuffled,
    score_pfm_max_window,
)

PFMC2_DIR = Path(__file__).resolve().parent


class TestTier4Controls(unittest.TestCase):
    def test_housekeeping_13tf_controls_eliminate_residual_motif_hits(self):
        pfm_path = PFMC2_DIR / "housekeeping_expansion" / "housekeeping_13tf_pfms.json"
        res_path = PFMC2_DIR / "housekeeping_expansion" / "results.json"
        entries = json.loads(pfm_path.read_text())
        prev_by_tf = {r["tf"]: r for r in json.loads(res_path.read_text())["results"]}

        self.assertEqual(len(entries), 13)
        for idx, e in enumerate(entries):
            tf = e["tf"]
            pfm = np.asarray(e["pfm"], dtype=np.float64)
            ctrl = make_consensus_and_control(pfm, flank="CGA", seed=100 + idx, mode="auto")
            self.assertEqual(len(ctrl["dna_true"]), len(ctrl["dna_ctrl"]))
            self.assertLessEqual(
                ctrl["ctrl_pfm_retention"],
                0.0,
                f"{tf} still retained positive PFM log-odds: {ctrl}",
            )
            if ctrl["control_type"] == "motif_disrupted_control":
                self.assertLessEqual(
                    _max_homopolymer_run(ctrl["dna_ctrl"]),
                    3,
                    f"{tf} motif-disrupted control created a long homopolymer run: {ctrl['dna_ctrl']}",
                )
            if tf in ("SP1", "SP3", "KLF5", "KLF9"):
                # Low-complexity GC-box motifs cannot be disrupted by composition-preserving shuffles
                self.assertEqual(ctrl["control_type"], "motif_disrupted_control", f"{tf}: {ctrl}")
                old_shuf = prev_by_tf[tf]["dna_shuf"]
                old_bits, _, _ = score_pfm_max_window(pfm, old_shuf)
                self.assertGreater(
                    old_bits / ctrl["cons_pfm_bits"],
                    0.40,
                    f"Expected legacy {tf} shuffle to retain strong GC-box hit",
                )
            if tf == "GABPA":
                # Sliding-window PFM minimization eliminates the shifted ETS core even under composition_shuffle
                self.assertEqual(ctrl["control_type"], "composition_shuffle")
                old_bits, _, _ = score_pfm_max_window(pfm, prev_by_tf["GABPA"]["dna_shuf"])
                self.assertGreater(old_bits / ctrl["cons_pfm_bits"], 0.60)
                self.assertLess(ctrl["ctrl_pfm_bits"], 0.0)

    def test_composition_shuffle_preserves_exact_composition_and_normal_motifs(self):
        # Balanced normal-complexity motif (OSR1-like) should stay composition_shuffle
        pfm = np.full((4, 10), 1.0, dtype=np.float64)
        for j, b in enumerate("CAGTAGCTGA"):
            pfm["ACGT".index(b), j] = 200.0
        dna_t, dna_s, cons, shuf, _ = make_consensus_and_shuffled(pfm, flank="CGA", seed=42)
        self.assertEqual(sorted(cons), sorted(shuf))
        self.assertEqual(len(dna_t), len(dna_s))

        ctrl = make_consensus_and_control(pfm, flank="CGA", seed=42, mode="auto")
        self.assertEqual(ctrl["control_type"], "composition_shuffle")
        self.assertEqual(sorted(ctrl["cons"]), sorted(ctrl["ctrl_core"]))
        self.assertLessEqual(ctrl["ctrl_pfm_retention"], 0.45)

    def test_strict_modes_and_determinism(self):
        pfm = np.full((4, 9), 1.0, dtype=np.float64)
        for j, b in enumerate("GGGGCGGGG"):
            pfm["ACGT".index(b), j] = 900.0
        c1 = make_consensus_and_control(pfm, seed=7, mode="auto")
        c2 = make_consensus_and_control(pfm, seed=7, mode="auto")
        self.assertEqual(c1, c2)
        self.assertEqual(c1["control_type"], "motif_disrupted_control")

        comp_only = make_consensus_and_control(pfm, seed=7, mode="composition")
        self.assertEqual(comp_only["control_type"], "composition_shuffle")
        self.assertEqual(sorted(comp_only["cons"]), sorted(comp_only["ctrl_core"]))
        self.assertGreater(comp_only["ctrl_pfm_retention"], 0.50)


if __name__ == "__main__":
    unittest.main()
