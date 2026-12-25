"""End-to-end real ENA HT-SELEX (PRJEB3289) -> motifscan -> .admc2 (PFMC2 v0.4) pilot.

Evaluates 4 real human HT-SELEX runs from ENA PRJEB3289 (Jolma et al. Cell 2013) against
ZeroCycle ERR195790:
  - SPI1 (ERR193745, Cycle 4, 68,440 reads)  -> existing c2 vs. live DNAproDB+PDB (8E3K) vs. local CIF (AF3 path)
  - ELK1 (ERR194179, Cycle 4, 64,458 reads)  -> existing c2 vs. live DNAproDB+PDB (1DUX)
  - MAX  (ERR195308, Cycle 4, 126,695 reads) -> existing c2 vs. live DNAproDB+PDB (1AN2)
  - SRF  (ERR195064, Cycle 4, 60,156 reads)  -> existing c2 vs. live DNAproDB+PDB (1SRS)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PFMC2_DIR = Path(__file__).resolve().parent
if str(PFMC2_DIR) not in sys.path:
    sys.path.insert(0, str(PFMC2_DIR))

from generate_pfmc2 import _write_pfmc2  # noqa: E402
from selex_to_admc2 import (  # noqa: E402
    derive_from_af3_cif,
    learn_motif_with_motifscan,
    rederive_from_dnaprodb_pdb,
    transfer_from_existing_c2,
)
from steric_kernel import parse_pfmc2_file  # noqa: E402

ENA_DIR = Path('/tmp/ena_htselex')
BG_FILE = ENA_DIR / 'ZeroCycle_ERR195790.fastq.gz'
OUT_DIR = PFMC2_DIR / 'selex_admc2_pilot'

PANEL = [
    dict(tf='SPI1', ena='ERR193745', fastq='SPI1_ERR193745.fastq.gz', pdb_pin='8E3K', test_af3_cif=True),
    dict(tf='ELK1', ena='ERR194179', fastq='ELK1_ERR194179.fastq.gz', pdb_pin='1DUX', test_af3_cif=False),
    dict(tf='MAX',  ena='ERR195308', fastq='MAX_ERR195308.fastq.gz',  pdb_pin='1AN2', test_af3_cif=False),
    dict(tf='SRF',  ena='ERR195064', fastq='SRF_ERR195064.fastq.gz',  pdb_pin='1SRS', test_af3_cif=False),
]


def _circ_diff(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _save_admc2(out_file: Path, tf: str, counts, dinuc_block, struct: dict) -> bool:
    _write_pfmc2(
        path=out_file,
        matrix=counts.tolist(),
        rows=struct['rows12'],
        geom=struct['geom'],
        motif=dict(study='HT-SELEX_ENA_PRJEB3289', motif_ID=f'{tf}_selex'),
        pmid=struct.get('pmid', 'ND'),
        pdb=struct.get('pdb', 'ND'),
        contact_prog_line=struct.get('contact_prog_line', 'ND\tND'),
        model_num=struct.get('model_num', 1),
        motif_chain=struct.get('motif_chain', 'ND'),
        partner_chain=struct.get('partner_chain', 'ND'),
        protein_chain=struct.get('protein_chain', 'ND'),
        anchor_offset=struct.get('anchor_offset', 0),
        evidence_flag=struct.get('evidence_flag', 1),
        frac_flag=struct.get('frac_flag', 0),
        com_flag=struct.get('com_flag', 0),
        geom_prog_line=struct.get('geom_prog_line'),
        motif_fit=struct.get('motif_fit'),
        struct_fit=struct.get('struct_fit'),
        steric_envelope=struct.get('steric_envelope'),
        groove_occlusion=struct.get('groove_occlusion'),
        admc2_dinuc=dinuc_block,
    )
    rec = parse_pfmc2_file(out_file)
    return bool(rec.format_version == '0.4' and rec.dinuc is not None)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--tf', nargs='*', default=None, help='Subset of TFs to run (default: all)')
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = Path('/tmp/ena_struct_cache')
    cache_dir.mkdir(parents=True, exist_ok=True)

    selected = PANEL if not args.tf else [p for p in PANEL if p['tf'].upper() in {t.upper() for t in args.tf}]
    all_results = []
    for item in selected:
        tf = item['tf']
        sig_path = ENA_DIR / item['fastq']
        t0 = time.time()
        print(f"\n=== [{tf}] ENA {item['ena']} ({sig_path.name}) ===", flush=True)
        ms = learn_motif_with_motifscan(sig_path, BG_FILE, fdr_alpha=1e-3, min_mi_bits=0.04)
        counts = ms['counts']
        dinuc = ms['dinuc_block']
        ms_sec = time.time() - t0
        print(
            f"  motifscan ({ms_sec:.1f}s): W={ms['width']} cons={ms['consensus']} seed={ms['refined_seed']} "
            f"best_match={ms['best_match']['best']} ({ms['best_match']['score']:.3f}) | "
            f"active_dinuc_steps={ms['dinuc_diag']['active_steps']} max_MI={max(ms['dinuc_diag']['raw_mi_bits']):.4f} "
            f"(motifscan adm_better={ms['motifscan_adm_better']})",
            flush=True,
        )

        # Path 1: Existing TFin3D c2 model transfer
        s_ex = transfer_from_existing_c2(tf, counts)
        ex_info = None
        if s_ex is not None:
            ok = _save_admc2(OUT_DIR / f'{tf}_existing.admc2', tf, counts, dinuc, s_ex)
            ex_info = dict(
                pdb=s_ex['pdb'],
                source_file=Path(s_ex['source_file']).name,
                align_corr=round(float(s_ex['alignment']['corr']), 4),
                shift=int(s_ex['alignment']['shift']),
                rc=int(s_ex['alignment']['rc']),
                pfm_position=round(float(s_ex['geom']['pfm_position']), 3),
                phi_deg=round(float(s_ex['geom']['phi']), 2),
                r_A=round(float(s_ex['geom']['r']), 2),
                parsed_ok=ok,
            )
            print(f"  Path 1 (existing c2 -> {ex_info['pdb']}): pos={ex_info['pfm_position']} phi={ex_info['phi_deg']} r={ex_info['r_A']} (corr={ex_info['align_corr']}, sh={ex_info['shift']}, rc={ex_info['rc']}) ok={ok}", flush=True)

        # Path 2: Live rederivation from Rohs DNAproDB + RCSB PDB (with Row 24-27 sterics!)
        t1 = time.time()
        s_re = rederive_from_dnaprodb_pdb(tf, counts, cache_dir, pdb_pin=item['pdb_pin'], max_candidates=4)
        re_info = None
        if s_re is not None:
            ok = _save_admc2(OUT_DIR / f'{tf}_rederived.admc2', tf, counts, dinuc, s_re)
            env = s_re.get('steric_envelope')
            occ = s_re.get('groove_occlusion')
            re_info = dict(
                pdb=s_re['pdb'],
                dnaprodb_status=s_re['dnaprodb_status'],
                pfm_position=round(float(s_re['geom']['pfm_position']), 3),
                phi_deg=round(float(s_re['geom']['phi']), 2),
                r_A=round(float(s_re['geom']['r']), 2),
                rg_A=round(float(env.rg_A), 2) if env else None,
                phi_half_span_deg=round(float(env.phi_half_span_deg), 1) if env else None,
                min_major_dist_A=round(float(min(x for x in occ.major_min_dist_A if x == x)), 2) if occ and any(x == x for x in occ.major_min_dist_A) else None,
                min_minor_dist_A=round(float(min(x for x in occ.minor_min_dist_A if x == x)), 2) if occ and any(x == x for x in occ.minor_min_dist_A) else None,
                elapsed_sec=round(time.time() - t1, 1),
                parsed_ok=ok,
            )
            print(f"  Path 2 (live DNAproDB+PDB -> {re_info['pdb']}): pos={re_info['pfm_position']} phi={re_info['phi_deg']} r={re_info['r_A']} rg={re_info['rg_A']} maj_min={re_info['min_major_dist_A']}A min_min={re_info['min_minor_dist_A']}A ok={ok}", flush=True)

        agreement = None
        if ex_info and re_info:
            agreement = dict(
                same_pdb=(ex_info['pdb'] == re_info['pdb']),
                abs_dpos_bp=round(abs(ex_info['pfm_position'] - re_info['pfm_position']), 3),
                abs_dphi_deg=round(_circ_diff(ex_info['phi_deg'], re_info['phi_deg']), 2),
                abs_dr_A=round(abs(ex_info['r_A'] - re_info['r_A']), 2),
            )
            print(f"  Agreement (existing vs live rederived): {agreement}", flush=True)

        af3_info = None
        if item['test_af3_cif']:
            cifs = sorted(cache_dir.glob(f"{item['pdb_pin']}*.cif*"))
            if cifs:
                s_af3 = derive_from_af3_cif(cifs[0], counts)
                if s_af3 is not None:
                    ok = _save_admc2(OUT_DIR / f'{tf}_af3_cif_path.admc2', tf, counts, dinuc, s_af3)
                    af3_info = dict(
                        cif_used=cifs[0].name,
                        evidence_flag=s_af3['evidence_flag'],
                        pfm_position=round(float(s_af3['geom']['pfm_position']), 3),
                        phi_deg=round(float(s_af3['geom']['phi']), 2),
                        r_A=round(float(s_af3['geom']['r']), 2),
                        has_row24=s_af3['steric_envelope'] is not None,
                        has_rows25_27=s_af3['groove_occlusion'] is not None,
                        parsed_ok=ok,
                    )
                    print(f"  Path 3 (local CIF / AF3 path, evidence=4): pos={af3_info['pfm_position']} phi={af3_info['phi_deg']} r={af3_info['r_A']} ok={ok}", flush=True)

        entry = dict(
            tf=tf,
            ena_run=item['ena'],
            motifscan_sec=round(ms_sec, 1),
            width=ms['width'],
            consensus=ms['consensus'],
            refined_seed=ms['refined_seed'],
            best_match=ms['best_match'],
            motifscan_adm_better=ms['motifscan_adm_better'],
            active_dinuc_steps=ms['dinuc_diag']['active_steps'],
            raw_mi_bits=[round(float(x), 4) for x in ms['dinuc_diag']['raw_mi_bits']],
            denoised_mi_bits=[round(float(x), 4) for x in dinuc.mi_bits.tolist()],
            adm_step_totals=ms['dinuc_diag']['adm_step_totals'],
            existing_c2=ex_info,
            rederived_dnaprodb_pdb=re_info,
            existing_vs_rederived=agreement,
            af3_cif_path=af3_info,
        )
        (OUT_DIR / f'{tf}_summary.json').write_text(json.dumps(entry, indent=2) + '\n')
        all_results.append(entry)

    if not args.tf:
        (OUT_DIR / 'pilot_summary.json').write_text(json.dumps(all_results, indent=2) + '\n')


if __name__ == '__main__':
    main()
