"""Unit tests for v0.3.0: partial origin preservation, symmetry assemblies, PDB fallback, failure retention, multimeric orientations and shuffled controls."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from batch_pfmc2 import validate
from dna_motif_vector import (
    B_RISE,
    B_TWIST,
    axial_to_pfm,
    calculate_paired_geometry,
    pwm_from_pfm,
)
from dnaprodb_inventory import (
    extract_interface_duplexes,
    inventory,
    resolve_assembly_chains,
)
from generate_pfmc2 import (
    _classify_ambiguity,
    _cluster_symmetry_modes,
    _detect_pdb_duplexes,
    _write_pfmc2,
)
from partial_alignment import (
    calibrate_with_shuffled_pfms,
    partial_hits,
    shuffle_pfm_columns,
)


def _ideal_duplex_residues(seq_fwd, start_num=1, offset_xyz=np.zeros(3)):
    """Build synthetic ideal B-DNA forward & reverse strand residues with C1' and base atoms."""
    comp = str.maketrans("ACGT", "TGCA")
    res_map = dict(A="DA", C="DC", G="DG", T="DT")
    fwd = []
    rev = []
    n = len(seq_fwd)
    for k, b in enumerate(seq_fwd):
        theta = np.deg2rad(k * B_TWIST)
        bp = np.array([0.0, 0.0, k * B_RISE]) + offset_xyz
        ex = np.array([np.cos(theta), np.sin(theta), 0.0])
        c1_f = bp - 5.2 * ex
        c1_r = bp + 5.2 * ex
        base_f = bp - 1.5 * ex
        base_r = bp + 1.5 * ex
        fwd.append(
            (
                (start_num + k, " "),
                res_map[b],
                {
                    "C1'": (c1_f, "C", 1.0, " "),
                    "N9": (base_f, "N", 1.0, " "),
                },
            )
        )
        rb = b.translate(comp)
        rev.append(
            (
                (start_num + n - 1 - k, " "),
                res_map[rb],
                {
                    "C1'": (c1_r, "C", 1.0, " "),
                    "N9": (base_r, "N", 1.0, " "),
                },
            )
        )
    # Reverse strand stored 5' -> 3'
    return fwd, rev[::-1]


class PartialOriginTests(unittest.TestCase):
    def test_5p_and_3p_overhang_preserve_pfm_base_1_origin(self):
        motif = "AACCGGTTAACC"
        fwd_full, rev_full = _ideal_duplex_residues(motif)
        prot_xyz = np.array([6.0, 8.0, 5.5 * B_RISE])
        prot = [((1, " "), "ALA", {"CA": (prot_xyz, "C", 1.0, " ")})]

        paired_full = [
            (k, fwd_full[k][0], fwd_full[k][1], fwd_full[k][2],
             rev_full[len(motif) - 1 - k][0], rev_full[len(motif) - 1 - k][1], rev_full[len(motif) - 1 - k][2])
            for k in range(len(motif))
        ]
        g_full = calculate_paired_geometry(
            fwd_full, paired_full, prot,
            chain_id="A", partner_chain_id="B", offset=0, width=len(motif),
            motif_start=0, motif_end=len(motif), matched=motif, matched_padded=motif, score=20.0,
        )
        self.assertAlmostEqual(float(axial_to_pfm(0.0, g_full["paired_z"], g_full["paired_columns"])), 1.0, places=10)

        # Truncate first 2 bases of DNA (5' partial PFM overhang: offset = -2, motif_start = 2).
        fwd_5p = fwd_full[2:]
        paired_5p = [
            (k, fwd_5p[k][0], fwd_5p[k][1], fwd_5p[k][2],
             rev_full[len(motif) - 1 - (k + 2)][0], rev_full[len(motif) - 1 - (k + 2)][1], rev_full[len(motif) - 1 - (k + 2)][2])
            for k in range(len(fwd_5p))
        ]
        g_5p = calculate_paired_geometry(
            fwd_5p, paired_5p, prot,
            chain_id="A", partner_chain_id="B", offset=-2, width=len(motif),
            motif_start=2, motif_end=len(motif), matched=motif[2:], matched_padded="--" + motif[2:], score=16.0,
        )
        self.assertEqual(g_5p["extrapolated_bp"], -2)
        self.assertIsNone(g_5p["anchor_residue"])
        self.assertAlmostEqual(float(axial_to_pfm(0.0, g_5p["paired_z"], g_5p["paired_columns"])), 1.0, places=10)
        for key in ("pfm_position", "phi", "r", "z"):
            self.assertAlmostEqual(g_5p[key], g_full[key], places=9)

        # Truncate last 3 bases of DNA (3' partial PFM overhang: offset = 0, motif_end = 9).
        fwd_3p = fwd_full[:9]
        paired_3p = paired_full[:9]
        g_3p = calculate_paired_geometry(
            fwd_3p, paired_3p, prot,
            chain_id="A", partner_chain_id="B", offset=0, width=len(motif),
            motif_start=0, motif_end=9, matched=motif[:9], matched_padded=motif[:9] + "---", score=15.0,
        )
        self.assertEqual(g_3p["extrapolated_bp"], 0)
        for key in ("pfm_position", "phi", "r", "z"):
            self.assertAlmostEqual(g_3p[key], g_full[key], places=9)

        # Verify rigid rotation + translation invariance on partial 5' overhang.
        rng = np.random.default_rng(123)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        shift = np.array([42.0, -17.5, 9.25])
        def rot_res(rlist):
            return [(k, r, {an: (q @ xyz + shift, el, oc, al) for an, (xyz, el, oc, al) in ats.items()}) for k, r, ats in rlist]
        fwd_rt = rot_res(fwd_5p)
        rev_rt = rot_res(rev_full)
        prot_rt = rot_res(prot)
        paired_rt = [
            (k, fwd_rt[k][0], fwd_rt[k][1], fwd_rt[k][2],
             rev_rt[len(motif) - 1 - (k + 2)][0], rev_rt[len(motif) - 1 - (k + 2)][1], rev_rt[len(motif) - 1 - (k + 2)][2])
            for k in range(len(fwd_rt))
        ]
        g_rt = calculate_paired_geometry(
            fwd_rt, paired_rt, prot_rt,
            chain_id="A", partner_chain_id="B", offset=-2, width=len(motif),
            motif_start=2, motif_end=len(motif), matched=motif[2:], matched_padded="--" + motif[2:], score=16.0,
        )
        for key in ("pfm_position", "phi", "r", "z"):
            self.assertAlmostEqual(g_rt[key], g_full[key], places=9)


class SymmetryAndInventoryTests(unittest.TestCase):
    def test_symmetry_assembly_chain_resolution(self):
        fwd, rev = _ideal_duplex_residues("ACGTTACG")
        # Assembly mmCIF has B (fwd) and B-2 (rev), plus proteins A (near B.3) and A-2 (near B-2.3).
        p1_atom = fwd[2][2]["N9"][0] + np.array([2.9, 0.0, 0.0])
        p2_atom = rev[2][2]["N9"][0] + np.array([0.0, 2.9, 0.0])
        asm_chains = {
            "B": {k: (r, a) for k, r, a in fwd},
            "B-2": {k: (r, a) for k, r, a in rev},
            "A": {(10, " "): ("ARG", {"NH1": (p1_atom, "N", 1.0, " ")})},
            "A-2": {(10, " "): ("ARG", {"NH1": (p2_atom, "N", 1.0, " ")})},
        }
        # DNAproDB calls B-2 -> C and A-2 -> D.
        nucs = []
        for k, r, a in fwd:
            nucs.append({"id": f"B.{k[0]}. ", "chain": "B", "number": k[0], "name": r, "origin": [a["N9"][0].tolist()]})
        for k, r, a in rev:
            nucs.append({"id": f"C.{k[0]}. ", "chain": "C", "number": k[0], "name": r, "origin": [a["N9"][0].tolist()]})
        pairs = [
            {"id1": f"B.{fwd[k][0][0]}. ", "id2": f"C.{rev[len(fwd)-1-k][0][0]}. ", "mismatched": False}
            for k in range(len(fwd))
        ]
        record = {
            "structure_id": "9tst",
            "num_models": 1,
            "meta_data": {"assembly_chains": {"B": "B", "C": "B", "A": "A", "D": "A"}},
            "dna": {
                "chains": [
                    {"id": "B", "nucleotide_ids": [f"B.{k[0]}. " for k, _, _ in fwd]},
                    {"id": "C", "nucleotide_ids": [f"C.{k[0]}. " for k, _, _ in rev]},
                ],
                "nucleotides": nucs,
                "models": [
                    {
                        "pairs": pairs,
                        "entities": [{"id": "B1@C1", "type": "perfect_helix", "pairs": [f"{p['id1']}@{p['id2']}" for p in pairs]}],
                    }
                ],
            },
            "protein": {"chains": [{"id": "A"}, {"id": "D"}]},
            "interfaces": {
                "models": [
                    [
                        {
                            "dna_entity_id": "B1@C1",
                            "protein_chains": ["A", "D"],
                            "nucleotide-residue_interactions": [
                                {
                                    "nuc_chain": "B",
                                    "nuc_id": f"B.{fwd[2][0][0]}. ",
                                    "res_chain": "A",
                                    "res_id": "A.10. ",
                                    "hbonds": [{"water_id": "NA", "nuc_atom": "N9", "res_atom": "NH1", "distance": 2.9, "nuc_moiety": "wg"}],
                                },
                                {
                                    "nuc_chain": "C",
                                    "nuc_id": f"C.{rev[2][0][0]}. ",
                                    "res_chain": "D",
                                    "res_id": "D.10. ",
                                    "hbonds": [{"water_id": "NA", "nuc_atom": "N9", "res_atom": "NH1", "distance": 2.9, "nuc_moiety": "wg"}],
                                },
                            ],
                        }
                    ]
                ]
            },
        }
        res = resolve_assembly_chains(record, asm_chains)
        self.assertEqual(res["unresolved"], [])
        self.assertEqual(res["chain_map"], {"B": "B", "C": "B-2", "A": "A", "D": "A-2"})
        inv = inventory(record)
        dups = extract_interface_duplexes(record, inv["interfaces"][0])
        self.assertEqual(len(dups), 1)
        self.assertEqual((dups[0]["chain1"], dups[0]["chain2"], dups[0]["n_pairs"]), ("B", "C", 8))

    def test_pdb_fallback_detects_symmetry_duplex_and_mismatch(self):
        fwd, rev = _ideal_duplex_residues("ACGTTACG")
        # Introduce 1 central mismatch on rev (still >=80% WC).
        rev_mod = list(rev)
        k, _, ats = rev_mod[3]
        rev_mod[3] = (k, "DC", ats)  # T:C mismatch at 1 position
        asm_chains = {
            "B": {k: (r, a) for k, r, a in fwd},
            "B-2": {k: (r, a) for k, r, a in rev_mod},
        }
        dups = _detect_pdb_duplexes(asm_chains)
        self.assertEqual(len(dups), 1)
        self.assertEqual((dups[0]["chain1"], dups[0]["chain2"]), ("B", "B-2"))
        self.assertEqual(dups[0]["n_pairs"], 8)
        self.assertEqual(dups[0]["n_mismatched"], 1)

    def test_multimer_symmetry_clustering(self):
        modes = [
            {"protein_chain": "A", "geometry": {"pfm_position": 8.97, "phi": 30.0, "r": 14.0, "z": 27.0}},
            {"protein_chain": "A", "geometry": {"pfm_position": 5.03, "phi": 200.0, "r": 14.0, "z": 13.7}},
            {"protein_chain": "B", "geometry": {"pfm_position": 5.03, "phi": 200.0, "r": 14.0, "z": 13.7}},
            {"protein_chain": "B", "geometry": {"pfm_position": 8.97, "phi": 30.0, "r": 14.0, "z": 27.0}},
        ]
        n_clusters = _cluster_symmetry_modes(modes)
        self.assertEqual(n_clusters, 2)
        self.assertEqual(_classify_ambiguity(modes, n_clusters), "multimer_multiple_orientations")
        self.assertEqual([m["symmetry_group_id"] for m in modes], [1, 2, 2, 1])
        self.assertEqual([m["is_symmetry_representative"] for m in modes], [True, True, False, False])


class RetainedFailureAndControlTests(unittest.TestCase):
    def test_retained_failure_validation_and_corruption(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            mat = np.array([[90, 5, 5, 5, 90, 5], [5, 90, 5, 5, 5, 90], [5, 5, 90, 5, 5, 5], [5, 5, 5, 90, 5, 5]], float)
            pfm_path = d / "TEST.pfm"
            pfm_path.write_text("\n".join("\t".join(f"{x:g}" for x in r) for r in mat) + "\n")
            (d / "9TST_1.json").write_text(
                json.dumps(
                    {
                        "rcsb_entity_source_organism": [
                            {"ncbi_taxonomy_id": 9606, "rcsb_gene_name": [{"value": "TESTTF"}]}
                        ],
                        "rcsb_polymer_entity_container_identifiers": {
                            "auth_asym_ids": ["A"],
                            "reference_sequence_identifiers": [
                                {"database_name": "UniProt", "database_accession": "P99999"}
                            ],
                        },
                    }
                )
            )
            motif = {
                "symbol": "TESTTF",
                "organism": "Homo_sapiens",
                "experiment": "HT-SELEX",
                "motif_ID": "ID-9999",
                "study": "Jolma2013",
                "filename": "TEST.pfm",
            }
            pf = d / "TESTTF_9TST_retained.pfmc2"
            mf = dict(score_bits=-4.2, score_gap_bits=None, empirical_p=None, motif_start=None, overlap_bp=None, min_heavy_dist_A=None)
            sf = dict(resolution_A=2.1, n_paired_bp=None, axis_rms_A=None, mean_rise_A=None, symmetry_flag=0, total_modes=0, symmetry_group_size=None)
            _write_pfmc2(
                pf, mat, [["ND"] * 6 for _ in range(12)], None, motif, "12345678", "9TST",
                "PDB_fallback\tND", 1, "ND", "ND", "ND", "ND", 1, "ND", 0, geom_prog_line="ND\tND",
                motif_fit=mf, struct_fit=sf,
            )
            (d / "TESTTF_9TST_retained_provenance.json").write_text(
                json.dumps(
                    {
                        "retained_failure": True,
                        "motif": motif,
                        "PDB_entity": "9TST_1",
                        "uniprot_accessions": ["P99999"],
                        "fit_stats": {"motif_fit": mf, "struct_fit": sf},
                    }
                )
            )
            lines = pf.read_text().splitlines()
            self.assertEqual(len(lines), 25)
            self.assertEqual(lines[20].split("\t")[0], "0.3")
            self.assertEqual(lines[21].split("\t"), ["-4.2000", "ND", "ND", "ND", "ND", "ND"])
            self.assertEqual(lines[22].split("\t"), ["2.10", "ND", "ND", "ND", "0", "0", "ND"])
            self.assertEqual(lines[23].split("\t"), ["ND"] * 8)
            self.assertEqual(lines[24].split("\t"), ["ND"] * 6)
            res = validate(pf, d)
            self.assertTrue(res["retained_failure"])
            # Non-numeric text in Row 22 must be rejected!
            bad_lines = list(lines)
            bad_lines[21] = "bad_text\tND\tND\tND\tND\tND"
            pf.write_text("\n".join(bad_lines) + "\n")
            with self.assertRaisesRegex(ValueError, "Non-numeric"):
                validate(pf, d)
            # Corrupt one ND cell in contacts to '0' -> validator must reject!
            bad_lines = list(lines)
            bad_lines[8] = "0\tND\tND\tND\tND\tND"
            pf.write_text("\n".join(bad_lines) + "\n")
            with self.assertRaisesRegex(ValueError, "ND"):
                validate(pf, d)

    def test_ideal_helix_axis_fit_stats(self):
        motif = "AACCGGTTAACC"
        fwd, rev = _ideal_duplex_residues(motif)
        prot = [((1, " "), "ALA", {"CA": (np.array([6.0, 8.0, 15.0]), "C", 1.0, " ")})]
        paired = [
            (k, fwd[k][0], fwd[k][1], fwd[k][2],
             rev[len(motif) - 1 - k][0], rev[len(motif) - 1 - k][1], rev[len(motif) - 1 - k][2])
            for k in range(len(motif))
        ]
        g = calculate_paired_geometry(
            fwd, paired, prot,
            chain_id="A", partner_chain_id="B", offset=0, width=len(motif),
            motif_start=0, motif_end=len(motif), matched=motif, matched_padded=motif, score=20.0,
        )
        self.assertEqual(g["n_paired_bp"], 12)
        self.assertAlmostEqual(g["axis_rms_A"], 0.0, places=10)
        self.assertAlmostEqual(g["mean_rise_A"], B_RISE, places=10)

    def test_shuffled_control_separates_true_vs_random_motif(self):
        motif = "AACGTTCGAA"
        mat = np.full((4, len(motif)), 1.0)
        mat[["ACGT".index(b) for b in motif], np.arange(len(motif))] = 97.0
        pwm = pwm_from_pfm(mat)
        seqs = [("A", "GGG" + motif + "CCC"), ("B", "GGG" + "TTCGAA" + "CGTT" + "CCC")]
        real_hit = partial_hits(seqs, pwm)[0]
        real_cal = calibrate_with_shuffled_pfms(real_hit["score"], seqs, mat, n_shuffles=200, seed=42)
        self.assertLessEqual(real_cal["empirical_p"], 0.02)

        shuf_mat = shuffle_pfm_columns(mat, seed=99)
        shuf_hit = partial_hits(seqs, pwm_from_pfm(shuf_mat))[0]
        self.assertLess(shuf_hit["score"], real_hit["score"])


if __name__ == "__main__":
    unittest.main()
