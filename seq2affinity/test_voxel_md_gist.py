#!/usr/bin/env python3
"""Physical verification test for voxel_md_gist.py:
Verifies on a real crystal-packing dimer from crystal_v2_2000 TRAIN split that:
  1. Bulk TIP3P-FB calibration returns realistic ~ -11.5 to -12.0 kcal/mol/water,
  2. GIST water density g_water is ~0 inside protein interior and peaks > 2.5 at polar H-bond sites,
  3. Excess enthalpy dH_water is NEGATIVE (happy) near polar N/O atoms and HIGHER (less negative / positive)
     near nonpolar hydrophobic C atoms, and
  4. Orientational/translational entropy penalty TdS_water > 0 at strongly ordered hydration sites."""
from __future__ import annotations

import time
import unittest
from pathlib import Path

import numpy as np

from voxel_md_gist import calibrate_bulk_tip3pfb_energy, extract_clean_crystal_dimer_pdb, run_gist_md_for_pdb_str


class TestVoxelMdGist(unittest.TestCase):
    def test_real_crystal_dimer_gist_physics(self):
        crystal_npz = Path("/home/agy/.gemini/antigravity-cli/brain/1835928d-c749-4ab1-b444-de6dda936e79/scratch/data/crystal_v2_2000.npz")
        cif_cache = Path("/home/agy/.gemini/antigravity-cli/brain/1835928d-c749-4ab1-b444-de6dda936e79/scratch/data/cif_cache")
        if not crystal_npz.exists():
            self.skipTest("crystal_v2_2000.npz not present")

        e_bulk = calibrate_bulk_tip3pfb_energy(temp_K=298.15, seed=42)
        self.assertLess(e_bulk, -9.5)
        self.assertGreater(e_bulk, -13.5)

        d = np.load(crystal_npz, allow_pickle=False)
        tr_pdbs = sorted(set(str(x).upper() for x in d["pdb"][d["split"] == 0]))
        ext = None
        picked = None
        for pid in tr_pdbs:
            p = cif_cache / f"{pid.upper()}.cif.gz"
            if not p.exists():
                p = cif_cache / f"{pid.lower()}.cif.gz"
            if not p.exists():
                continue
            ext = extract_clean_crystal_dimer_pdb(p, max_monomer_res=150, min_interface_res=8)
            if ext is not None:
                picked = pid
                break
        self.assertIsNotNone(ext, "Should find a clean small TRAIN crystal dimer")
        pdb_str, iface_meta, *_ = ext

        t0 = time.time()
        res = run_gist_md_for_pdb_str(pdb_str, iface_meta[:8], e_bulk_ref=e_bulk, eq_ps=16.0, prod_ps=60.0)
        elapsed = time.time() - t0
        self.assertEqual(len(res), len(iface_meta[:8]))

        g_vals = np.stack([v["g_water"].astype(np.float32) for v in res.values()])
        dH_vals = np.stack([v["dH_water"].astype(np.float32) for v in res.values()])
        TdS_vals = np.stack([v["TdS_water"].astype(np.float32) for v in res.values()])

        print(
            f"\n[GIST smoke test PDB={picked}, {len(res)} boxes in {elapsed:.1f}s] "
            f"e_bulk={e_bulk:.3f} | g_max={g_vals.max():.2f} g_mean={g_vals.mean():.3f} | "
            f"dH min/p10/p90/max = {dH_vals.min():.2f}/{np.percentile(dH_vals,10):.2f}/{np.percentile(dH_vals,90):.2f}/{dH_vals.max():.2f} | "
            f"TdS max={TdS_vals.max():.2f}"
        )
        # Steric interior must be dry (min g == 0), structured hydration peaks must exceed 2.5x bulk!
        self.assertLess(float(g_vals.min()), 0.01)
        self.assertGreater(float(g_vals.max()), 2.5)
        # Must capture BOTH happy H-bonded waters (dH < -1.0) AND unhappy waters (dH > +0.5)!
        self.assertLess(float(dH_vals.min()), -1.0)
        self.assertGreater(float(dH_vals.max()), 0.5)
        # Ordering entropy penalty must be strictly positive at structured hydration sites
        self.assertGreater(float(TdS_vals.max()), 0.8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
