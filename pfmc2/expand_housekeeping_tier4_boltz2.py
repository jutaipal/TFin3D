#!/usr/bin/env python3
"""Option 2 — Housekeeping & Open-Chromatin Border TF Expansion (`TFin3D` Tier-4 Boltz-2 + JASPAR 2024).

Targets the exact 13 non-redundant human housekeeping, promoter-border, and repressor TFs
identified as missing from `atlas_v03` (160 TFs) during Fiber-seq border discovery and
human lentiMPRA/CAGI5 audits:
  - GC-box / SP-KLF C2H2 ZF : SP1, SP3, KLF5, KLF9
  - CCAAT-box Pioneer       : NFYA, NFYB
  - Housekeeping ETS        : GABPA
  - Cell-cycle E2F          : E2F1, E2F4
  - Methyl-CpG / Repressor  : ZBTB33 (Kaiso), THAP11, ATF1, REST

Steps:
  1. Extract exact 4xW JASPAR 2024 PFMs for all 13 non-redundant TFs into `housekeeping_13tf_pfms.json`.
  2. For 8 monomeric DBDs (`SP1, SP3, KLF5, KLF9, ZBTB33, REST, GABPA, E2F1`), fetch verified human
     UniProt sequences, crop exact DBDs (+ exact Zn2+ ions for C2H2 ZFs), pair every true consensus
     duplex with a mandatory composition-matched shuffled-DNA negative control, run Boltz-2 GPU
     inference, evaluate all 4 Tier-4 acceptance gates, and emit validated `.pfmc2` v0.3 files
     for every passing TF (preserving all rejections transparently).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

PFMC2_DIR = Path(__file__).resolve().parent
if str(PFMC2_DIR) not in sys.path:
    sys.path.insert(0, str(PFMC2_DIR))

from audit_tiered_atlas import validate_pfmc2_file  # noqa: E402
from batch_tier4_boltz2 import (  # noqa: E402
    _run_boltz_batch_dir,
    emit_tier4_pfmc2,
    evaluate_tier4_gates,
    extract_c2h2_dbd,
    make_consensus_and_control,
    prefetch_unique_msas,
    write_yaml,
)
from pilot_tier4_boltz2 import analyze_single_tf_cif  # noqa: E402

JASPAR_PATH = Path("/workspace/steric_gpu/data/jaspar2024.txt")

# 13 non-redundant housekeeping/border TFs missing from atlas_v03 (160 TFs -> 173 TFs)
HOUSEKEEPING_13 = [
    ("SP1",    "MA0079.5", "C2H2_ZF", "P08047", "c2h2"),
    ("SP3",    "MA0746.3", "C2H2_ZF", "Q02447", "c2h2"),
    ("KLF5",   "MA0599.1", "C2H2_ZF", "Q13887", "c2h2"),
    ("KLF9",   "MA1107.3", "C2H2_ZF", "Q13886", "c2h2"),
    ("ZBTB33", "MA0527.2", "C2H2_ZF", "Q86T24", "c2h2"),
    ("REST",   "MA0138.3", "C2H2_ZF", "Q13127", "c2h2"),
    ("GABPA",  "MA0062.4", "ETS",     "Q06546", (315, 410)),   # Human GABPA ETS DBD (320-405 + 5aa flanks)
    ("E2F1",   "MA0024.3", "E2F",     "Q01094", (115, 198)),   # Human E2F1 winged-helix DBD (120-193 + 5aa flanks)
    ("E2F4",   "MA0470.3", "E2F",     None,     None),
    ("NFYA",   "MA0060.4", "NFY",     None,     None),         # Obligate heterotrimer NFYA/B/C
    ("NFYB",   "MA0502.3", "NFY",     None,     None),
    ("THAP11", "MA1573.2", "THAP",    None,     None),
    ("ATF1",   "MA0604.1", "bZIP",    None,     None),
]


def load_jaspar_subset(jaspar_path: Path, wanted_ids: set[str]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    cur_id, rows = None, []

    def _flush():
        nonlocal cur_id, rows
        if cur_id is not None and len(rows) == 4:
            out[cur_id] = np.array(rows, dtype=np.float64)
        cur_id, rows = None, []

    for ln in jaspar_path.read_text().splitlines():
        if ln.startswith(">"):
            _flush()
            mid = ln[1:].strip().split()[0]
            if mid in wanted_ids:
                cur_id = mid
        elif cur_id is not None and "[" in ln and "]" in ln:
            inner = ln[ln.index("[") + 1 : ln.index("]")].strip()
            rows.append([float(x) for x in inner.split()])
    _flush()
    return out


def fetch_uniprot_fasta(acc: str, cache_dir: Path) -> str:
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp = cache_dir / f"uniprot_seq_{acc}.fasta"
    if fp.exists():
        txt = fp.read_text()
    else:
        url = f"https://rest.uniprot.org/uniprotkb/{acc}.fasta"
        txt = urllib.request.urlopen(url, timeout=15).read().decode()
        fp.write_text(txt)
    return "".join(ln.strip() for ln in txt.splitlines() if not ln.startswith(">"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=PFMC2_DIR / "housekeeping_expansion")
    ap.add_argument("--boltz-cache", type=Path, default=Path.home() / ".boltz")
    ap.add_argument("--accelerator", choices=("gpu", "cpu"), default="gpu")
    ap.add_argument("--no-kernels", action="store_true")
    ap.add_argument("--skip-boltz", action="store_true")
    ap.add_argument(
        "--control-mode",
        choices=("auto", "composition", "motif_disrupted"),
        default="auto",
        help="Negative DNA control strategy (auto uses motif-disrupted control when composition shuffle retains > max_pfm_retention)",
    )
    ap.add_argument("--max-pfm-retention", type=float, default=0.45)
    args = ap.parse_args()

    t0 = time.monotonic()
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    yaml_dir = out_dir / "yamls"
    yaml_dir.mkdir(exist_ok=True)
    cache_dir = PFMC2_DIR / ".tier4_cache"

    wanted = {mid for _, mid, _, _, _ in HOUSEKEEPING_13}
    pfms = load_jaspar_subset(JASPAR_PATH, wanted)
    assert len(pfms) == len(HOUSEKEEPING_13), f"Missing JASPAR IDs: {wanted - set(pfms.keys())}"

    # 1. Save all 13 non-redundant housekeeping/border PFMs immediately
    pfm_manifest = []
    for tf, mid, fam, acc, dbd_spec in HOUSEKEEPING_13:
        mat = pfms[mid]
        cons = "".join("ACGT"[int(np.argmax(mat[:, j]))] for j in range(mat.shape[1]))
        pfm_manifest.append({
            "tf": tf, "motif_id": mid, "family": fam, "uniprot": acc,
            "width": int(mat.shape[1]), "consensus": cons,
            "pfm": mat.tolist(),
        })
    (out_dir / "housekeeping_13tf_pfms.json").write_text(json.dumps(pfm_manifest, indent=2) + "\n")
    print(f"Saved {len(pfm_manifest)} housekeeping/border PFMs to {out_dir / 'housekeeping_13tf_pfms.json'}", flush=True)

    # 2. Extract 8 monomeric housekeeping DBDs + prefetch deduplicated MSAs (true & shuf share 1 MSA each!)
    raw_jobs = []
    for idx_j, (tf, mid, fam, acc, dbd_spec) in enumerate(HOUSEKEEPING_13):
        if acc is None or dbd_spec is None:
            continue
        full_seq = fetch_uniprot_fasta(acc, cache_dir)
        if dbd_spec == "c2h2":
            dbd_seq, n_zf = extract_c2h2_dbd(full_seq, flank_aa=6, max_fingers=8)
            if dbd_seq is None:
                print(f"  [SKIP] {tf} ({acc}): no C2H2 array extracted", flush=True)
                continue
            span = (full_seq.find(dbd_seq) + 1, full_seq.find(dbd_seq) + len(dbd_seq))
            n_zn = n_zf
        else:
            s0, s1 = dbd_spec
            dbd_seq = full_seq[s0 - 1 : s1]
            span = (s0, s1)
            n_zn = 0
        raw_jobs.append((idx_j, tf, mid, fam, acc, dbd_seq, span, n_zn))

    msa_map = prefetch_unique_msas([r[5] for r in raw_jobs], out_dir / "msa_cache")
    print(f"Prefetched {len(msa_map)} deduplicated MSAs", flush=True)

    jobs = []
    for idx_j, tf, mid, fam, acc, dbd_seq, span, n_zn in raw_jobs:
        pfm = pfms[mid]
        ctrl = make_consensus_and_control(
            pfm,
            flank="CGA",
            seed=100 + idx_j,
            mode=args.control_mode,
            max_pfm_retention=args.max_pfm_retention,
        )
        dna_true, dna_shuf, cons = ctrl["dna_true"], ctrl["dna_ctrl"], ctrl["cons"]
        tag = f"{tf}_{mid.replace('.', '_')}"
        y_true = yaml_dir / f"{tag}_true.yaml"
        y_shuf = yaml_dir / f"{tag}_shuf.yaml"
        write_yaml(y_true, [("A", dbd_seq)], dna_true, n_zn=n_zn, msa_map=msa_map)
        write_yaml(y_shuf, [("A", dbd_seq)], dna_shuf, n_zn=n_zn, msa_map=msa_map)
        jobs.append({
            "tag": tag, "tf": tf, "motif_id": mid, "family": fam, "uniprot": acc,
            "dbd_len": len(dbd_seq), "dbd_span": list(span), "n_zn": n_zn,
            "width": int(pfm.shape[1]), "consensus": cons,
            "dna_true": dna_true, "dna_shuf": dna_shuf,
            "control_type": ctrl["control_type"],
            "cons_pfm_bits": ctrl["cons_pfm_bits"],
            "ctrl_pfm_bits": ctrl["ctrl_pfm_bits"],
            "shuf_pfm_retention": ctrl["shuf_pfm_retention"],
            "ctrl_pfm_retention": ctrl["ctrl_pfm_retention"],
            "yaml_true": str(y_true), "yaml_shuf": str(y_shuf),
        })
        print(
            f"  [YAML] {tag:<18} dbd={len(dbd_seq):3d}aa n_zn={n_zn} ctrl={ctrl['control_type']} "
            f"ret={ctrl['ctrl_pfm_retention']:.2f} dna={dna_true} vs ctrl={dna_shuf}",
            flush=True,
        )

    # 3. Run Boltz-2 GPU inference across all 16 YAMLs (8 true + 8 shuffled controls)
    boltz_out = out_dir / "boltz_runs"
    if args.skip_boltz:
        print("Skipping Boltz-2 inference (--skip-boltz); evaluating cached predictions...", flush=True)
        pred_root = boltz_out / f"boltz_results_{yaml_dir.name}" / "predictions"
    else:
        print(f"\nRunning Boltz-2 GPU inference on {2 * len(jobs)} YAMLs...", flush=True)
        pred_root = _run_boltz_batch_dir(
            yaml_dir, boltz_out, args.boltz_cache,
            accelerator=args.accelerator, recycling=3, sampling_steps=50, no_kernels=args.no_kernels,
        )

    # 4. Evaluate all 4 mandatory Tier-4 acceptance gates & emit validated .pfmc2 v0.3 files
    pfmc2_out_dir = out_dir / "tier4_pfmc2"
    pfmc2_out_dir.mkdir(exist_ok=True)
    results = []
    n_pass = 0
    for jb in jobs:
        tag = jb["tag"]
        tf, mid = jb["tf"], jb["motif_id"]
        pfm = pfms[mid]
        t_dir = pred_root / f"{tag}_true"
        s_dir = pred_root / f"{tag}_shuf"
        t_cif = t_dir / f"{tag}_true_model_0.cif"
        t_conf_p = t_dir / f"confidence_{tag}_true_model_0.json"
        s_conf_p = s_dir / f"confidence_{tag}_shuf_model_0.json"

        true_conf = json.loads(t_conf_p.read_text()) if t_conf_p.exists() else {}
        shuf_conf = json.loads(s_conf_p.read_text()) if s_conf_p.exists() else None
        true_geom = analyze_single_tf_cif(t_cif, pfm) if t_cif.exists() else {"error": "missing_cif"}
        gate = evaluate_tier4_gates(true_conf, shuf_conf, true_geom, jb["width"])

        pfmc2_path = None
        val_errors = None
        if gate["passed"]:
            n_pass += 1
            out_p = pfmc2_out_dir / f"{tag}_boltz2.pfmc2"
            pfm_ref = pfmc2_out_dir / f"{tag}.pfm"
            pfm_ref.write_text("\n".join("\t".join(f"{v:.6g}" for v in row) for row in pfm) + "\n")
            emit_tier4_pfmc2(
                out_p, pfm, mid, true_geom,
                motif_meta={"study": "JASPAR2024", "family": jb["family"], "filename": pfm_ref.name},
                job={"tf": tf, "uniprot": jb["uniprot"], "n_zf": jb["n_zn"], "dbd_len": jb["dbd_len"],
                     "consensus": jb["consensus"], "shuf_core": jb["dna_shuf"], "dbd_span": jb["dbd_span"]},
                true_conf=true_conf, shuf_conf=shuf_conf, gate=gate, cache_dir=pfmc2_out_dir,
            )
            val_errors = validate_pfmc2_file(out_p, 4, pfmc2_out_dir)
            pfmc2_path = str(out_p.relative_to(out_dir))

        rec = {
            **jb,
            "gate": gate,
            "pfm_position": round(float(true_geom.get("pfm_position", 0.0)), 3) if "pfm_position" in true_geom else None,
            "phi_deg": round(float(true_geom.get("phi_deg", 0.0)), 2) if "phi_deg" in true_geom else None,
            "r_A": round(float(true_geom.get("r_A", 0.0)), 2) if "r_A" in true_geom else None,
            "pfmc2_relpath": pfmc2_path,
            "validation_errors": val_errors,
        }
        results.append(rec)
        status = "PASS" if gate["passed"] else f"REJECT({'; '.join(gate['reasons'])})"
        dc = gate["conf_delta"] if gate["conf_delta"] is not None else 0.0
        dp = gate["plddt_delta"] if gate["plddt_delta"] is not None else 0.0
        print(
            f"  [{status}] {tf:<8} conf={gate['conf_true']:.3f} pLDDT={gate['plddt_true']:.3f} "
            f"dconf={dc:+.3f} dpLDDT={dp:+.3f} grv={gate['groove_frac']:.2f}",
            flush=True,
        )

    elapsed = round(time.monotonic() - t0, 1)
    summary = {
        "n_jaspar_housekeeping_pfms": len(pfm_manifest),
        "n_boltz2_monomer_targets": len(jobs),
        "n_tier4_passed": n_pass,
        "elapsed_s": elapsed,
        "results": results,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Compact Markdown summary
    md = [
        "# Housekeeping & Open-Chromatin Border TF Expansion (`TFin3D` Tier-4 Boltz-2 + JASPAR 2024)",
        "",
        f"- **Non-redundant missing housekeeping/border PFMs added (`housekeeping_13tf_pfms.json`):** `{len(pfm_manifest)}` (`160 → 173` human TFs).",
        f"- **Boltz-2 Tier-4 3D Co-Folding (`{len(jobs)}` monomeric DBDs × true/shuffled = `{2*len(jobs)}` structures, `{elapsed}s` GPU):** **`{n_pass}/{len(jobs)}`** passed all 4 Tier-4 gates.",
        "",
        "| TF | Family | DBD (aa) | `Zn2+` | `conf_true` | `pLDDT_true` | `Δconf` | `ΔpLDDT` | Groove | Gate Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        g = r["gate"]
        st = "**PASS**" if g["passed"] else f"REJECT (`{'; '.join(g['reasons'])}`)"
        md.append(
            f"| `{r['tf']}` | {r['family']} | {r['dbd_len']} | {r['n_zn']} | "
            f"{g['conf_true']:.3f} | {g['plddt_true']:.3f} | {g['conf_delta']:+.3f} | "
            f"{g['plddt_delta']:+.3f} | {g['groove_frac']:.2f} | {st} |"
        )
    (out_dir / "results.md").write_text("\n".join(md) + "\n")
    print(f"\nDone in {elapsed}s: {n_pass}/{len(jobs)} passed all 4 Tier-4 gates. Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
