"""Unit tests for PFM-to-PFM alignment, forward/RC coordinate transfer, and 3D DBD alignment."""
import unittest
import numpy as np

from dna_motif_vector import B_RISE, B_TWIST
from homology_transfer import (
    align_pfms,
    align_protein_dbd_3d,
    calibrate_pfm_alignment,
    circular_diff_deg,
    transfer_cylindrical_formula,
    transfer_from_template_duplex,
)


def _make_pfm(seq, hi=97.0, lo=1.0):
    mat = np.full((4, len(seq)), lo, dtype=float)
    for i, b in enumerate(seq):
        mat["ACGT".index(b), i] = hi
    return mat


def _rc(seq):
    return seq.translate(str.maketrans("ACGT", "TGCA"))[::-1]


class HomologyTransferTests(unittest.TestCase):
    def test_pfm_alignment_forward_and_rc(self):
        t_seq = "GGACGTTGCAA"
        q_fwd = "ACGTTGCAA"  # starts at template offset +2
        q_rc = _rc("ACGTTGCAA")  # RC of template[2:11]

        alns_f = align_pfms(_make_pfm(q_fwd), _make_pfm(t_seq))
        self.assertEqual((alns_f[0]["strand"], alns_f[0]["offset"]), ("+", 2))
        self.assertGreater(alns_f[0]["score"], 0.85)

        alns_r = align_pfms(_make_pfm(q_rc), _make_pfm(t_seq))
        self.assertEqual((alns_r[0]["strand"], alns_r[0]["offset"]), ("-", 2))
        self.assertGreater(alns_r[0]["score"], 0.85)

        p_sig = calibrate_pfm_alignment(_make_pfm(q_fwd), _make_pfm(t_seq), alns_f[0]["score"], n_shuffles=100, seed=7)
        self.assertLessEqual(p_sig, 0.05)

    def test_coordinate_transfer_matches_exact_ideal_duplex_both_strands(self):
        # Construct an ideal 12-bp B-DNA template duplex (cols 1..12) and arbitrary protein COM.
        n = 12
        ez = np.array([0.0, 0.0, 1.0])
        theta = np.deg2rad(np.arange(n) * B_TWIST)
        bp = np.column_stack([np.zeros(n), np.zeros(n), np.arange(n) * B_RISE])
        ex = np.column_stack([np.cos(theta), np.sin(theta), np.zeros(n)])
        c1 = bp - 5.2 * ex
        c2 = bp + 5.2 * ex
        t_cols = np.arange(1, n + 1, dtype=float)
        com = np.array([6.0, 12.0, 5.4 * B_RISE])

        # Template coords (offset=0, strand='+')
        t_ref = transfer_from_template_duplex(bp, c1, c2, ez, t_cols, com, dict(strand="+", offset=0, q_width=n))
        for strand in ("+", "-"):
            for offset in (-2, 0, 3):
                aln = dict(strand=strand, offset=offset, q_width=8)
                exact = transfer_from_template_duplex(bp, c1, c2, ez, t_cols, com, aln)
                form = transfer_cylindrical_formula(t_ref["pfm_position"], t_ref["phi"], t_ref["r"], t_ref["z"], aln)
                self.assertAlmostEqual(exact["pfm_position"], form["pfm_position"], places=9)
                self.assertLess(circular_diff_deg(exact["phi"], form["phi"]), 1e-8)
                self.assertAlmostEqual(exact["r"], form["r"], places=9)
                self.assertAlmostEqual(exact["z"], form["z"], places=9)

    def test_dbd_3d_alignment_isolates_conserved_core_from_extra_domain(self):
        # Build a 25-aa helix template, and a query = same rotated 25-aa helix + 20-aa distant tail!
        aa_list = list("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL ALA ARG ASN ASP CYS".split())
        t_chain = {}
        for i, res in enumerate(aa_list):
            xyz = np.array([2.3 * np.cos(i * 1.7), 2.3 * np.sin(i * 1.7), 1.5 * i])
            t_chain[(i + 1, " ")] = (res, {"CA": (xyz, "C", 1.0, " ")})

        # Rigid transform + 20-aa distant extra domain on query
        rng = np.random.default_rng(11)
        R, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(R) < 0:
            R[:, 0] *= -1
        shift = np.array([25.0, -10.0, 7.0])
        q_chain = {}
        for i, res in enumerate(aa_list):
            xyz = R @ t_chain[(i + 1, " ")][1]["CA"][0] + shift
            q_chain[(i + 1, " ")] = (res, {"CA": (xyz, "C", 1.0, " ")})
        for j in range(20):
            q_chain[(100 + j, " ")] = ("GLY", {"CA": (np.array([200.0 + j, 50.0, 0.0]), "C", 1.0, " ")})

        res = align_protein_dbd_3d(q_chain, t_chain)
        self.assertEqual(res["core_len"], 25)
        self.assertAlmostEqual(res["core_identity"], 1.0, places=6)
        self.assertLess(res["core_rmsd_A"], 1e-6)
        self.assertAlmostEqual(res["t_core_frac"], 1.0, places=6)
        self.assertLess(res["q_core_frac"], 0.6)
        # Transformed query core COM matches template core COM exactly, while full COM is far away!
        q_core_in_t = res["R_q_to_t"] @ res["q_core_com"] + res["t_q_to_t"]
        np.testing.assert_allclose(q_core_in_t, res["t_core_com"], atol=1e-6)
        q_full_in_t = res["R_q_to_t"] @ res["q_full_com"] + res["t_q_to_t"]
        self.assertGreater(np.linalg.norm(q_full_in_t - res["t_full_com"]), 50.0)

    def test_bystander_chain_filter(self):
        from generate_pfmc2 import _filter_bystander_modes

        modes = [
            # Genuine in-motif binder (kept)
            {"geometry": {"pfm_position": 4.2}, "annotation_source": "DNAproDB", "direct_base_hbonds": 3},
            # Bystander grazing chain outside motif with 0 direct base H bonds (filtered)
            {"geometry": {"pfm_position": -0.76}, "annotation_source": "DNAproDB", "direct_base_hbonds": 0},
            {"geometry": {"pfm_position": 12.1}, "annotation_source": "DNAproDB", "direct_base_hbonds": 0},
            # Out-of-motif chain WITH direct base H bonds (kept)
            {"geometry": {"pfm_position": 0.2}, "annotation_source": "DNAproDB", "direct_base_hbonds": 2},
            # In-motif chain with 0 direct base H bonds (e.g. shape/backbone binder, kept)
            {"geometry": {"pfm_position": 5.0}, "annotation_source": "DNAproDB", "direct_base_hbonds": 0},
            # PDB fallback (contacts unknown -> ND, must not be filtered)
            {"geometry": {"pfm_position": -1.5}, "annotation_source": "PDB_fallback", "direct_base_hbonds": 0},
        ]
        kept, n_filt = _filter_bystander_modes(modes, width=10)
        self.assertEqual(n_filt, 2)
        self.assertEqual(len(kept), 4)
        self.assertEqual([m["geometry"]["pfm_position"] for m in kept], [4.2, 0.2, 5.0, -1.5])

    def test_verify_ortholog_entity_rejects_human_and_paralogs(self):
        from tier2_orthologs import verify_ortholog_entity

        known = {"SOX4", "SOX9", "SOX10", "RUNX1", "RUNX2"}
        # Human entity -> rejected for Tier 2
        e_human = {"rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 9606, "rcsb_gene_name": [{"value": "SOX4"}]}]}
        ok, reason, _, _ = verify_ortholog_entity(e_human, "SOX4", known)
        self.assertFalse(ok)
        self.assertEqual(reason, "human_entity_not_tier2")

        # Mouse SOX4 querying SOX4 -> accepted with gene match
        e_ortho = {"rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 10090, "rcsb_gene_name": [{"value": "Sox4"}]}]}
        ok, reason, _, gmatch = verify_ortholog_entity(e_ortho, "SOX4", known)
        self.assertTrue(ok)
        self.assertTrue(gmatch)
        self.assertEqual(reason, "ortholog_gene_match")

        # Mouse SOX9 querying SOX10 -> rejected as explicit paralog conflict
        e_para = {"rcsb_entity_source_organism": [{"ncbi_taxonomy_id": 10090, "rcsb_gene_name": [{"value": "Sox9"}]}]}
        ok, reason, _, _ = verify_ortholog_entity(e_para, "SOX10", known)
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("paralog_gene_conflict"))

    def test_tier3_pfmc2_validator_enforces_nd_contacts_and_gates(self):
        import json
        import tempfile
        from pathlib import Path
        from audit_tiered_atlas import validate_pfmc2_file
        from generate_pfmc2 import _write_pfmc2

        pfm = _make_pfm("AACAAT", hi=97.0, lo=1.0)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            pf = td / "SOX8_3U2B_t3.pfmc2"
            mf = dict(score_bits=0.64, score_gap_bits=0.02, empirical_p=0.01, motif_start=1, overlap_bp=6, min_heavy_dist_A=2.7)
            sf = dict(resolution_A=2.4, n_paired_bp=16, axis_rms_A=1.2, mean_rise_A=3.3, symmetry_flag=0, total_modes=2, symmetry_group_size=1)
            _write_pfmc2(
                pf, pfm, [["ND"] * 6 for _ in range(12)],
                dict(pfm_position=3.5, phi=270.0, r=16.0, z=10.0),
                {"study": "ND", "motif_ID": "ID-TEST", "filename": "missing_ok.pfm"},
                "12345", "3U2B", "ND\tND", 1, "B", "A", "C", 0, 3, 0, 1,
                geom_prog_line="homology_transfer\t0.4.0", motif_fit=mf, struct_fit=sf,
            )
            prov = {
                "motif": {"filename": "missing_ok.pfm"},
                "dbd_seq_id": 0.64,
                "dbd_aligned_len": 75,
                "pfm_alignment": {"score": 0.64, "top_gap": 0.02},  # near-tied secondary mode (top=0.66 >= 0.65)
                "pfm_alignment_emp_p": 0.01,
                "fit_stats": {"motif_fit": mf, "struct_fit": sf},
            }
            (td / "SOX8_3U2B_t3_provenance.json").write_text(json.dumps(prov))
            self.assertEqual(validate_pfmc2_file(pf, 3, td), [])

            # Inject a non-ND contact cell -> validator MUST reject Tier-3 contact copying!
            lines = pf.read_text().splitlines()
            lines[4] = "1\tND\tND\tND\tND\tND"
            pf.write_text("\n".join(lines) + "\n")
            errs = validate_pfmc2_file(pf, 3, td)
            self.assertTrue(any("all ND" in e for e in errs), f"Expected all ND error, got {errs}")


if __name__ == "__main__":
    unittest.main()
