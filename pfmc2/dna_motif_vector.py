#!/usr/bin/env python3
"""Motif-oriented cylindrical coordinates from a PDB file, first model.
Requires numpy; matplotlib only for plotting. Complementary duplexes with terminal overhangs supported.
Example: python dna_motif_vector.py 1pue.pdb --dna A B --protein E --motif GGAA --plot 1pue_vector
"""
import argparse
import re
from collections import defaultdict
import numpy as np

BASES = dict(DA='A', DC='C', DG='G', DT='T')
IUPAC = dict(A='A', C='C', G='G', T='T', R='AG', Y='CT', S='CG', W='AT',
             K='GT', M='AC', B='CGT', D='AGT', H='ACT', V='ACG', N='ACGT')
MASS = dict(C=12.011, N=14.007, O=15.999, S=32.06, H=1.008, P=30.974, SE=78.971)
B_RISE = 3.4
B_TWIST = 360.0 / 10.5
AA = set('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL MSE'.split())

def read_pdb(path):
    chains = defaultdict(dict)
    with open(path) as f:
        for line in f:
            if line.startswith('ENDMDL'): break
            if not line.startswith(('ATOM  ', 'HETATM')): continue
            name, alt, res, chain = line[12:16].strip(), line[16], line[17:20].strip(), line[21]
            if res not in BASES and res not in AA: continue
            key = (int(line[22:26]), line[26])
            entry = chains[chain].setdefault(key, (res, {}))
            xyz = np.array([float(line[i:i+8]) for i in (30,38,46)])
            occ = float(line[54:60])
            atom = (xyz, line[76:78].strip().upper(), occ, alt)
            old = entry[1].get(name)
            if old is None or (occ, alt in ' A') > (old[2], old[3] in ' A'):
                entry[1][name] = atom
    return chains

def strand(chains, cid):
    return [(key, res, atoms) for key,(res,atoms) in chains[cid].items() if res in BASES]

def sequence(s): return ''.join(BASES[res] for _,res,_ in s)
def rc(s): return s.translate(str.maketrans('ACGT','TGCA'))[::-1]
def atomxyz(s, name): return np.array([a[name][0] for _,_,a in s])
def unit(v):
    n = np.linalg.norm(v)
    if n < 1e-10: raise ValueError('Undefined direction')
    return v/n

def read_pfm(path):
    """Read one four-row A,C,G,T PFM (optional >name and A/C/G/T row labels)."""
    rows=[]
    with open(path) as f:
        lines=f.readlines()
    for line in lines:
        line=line.strip()
        if not line or line.startswith('#'): continue
        if line.startswith('>'):
            if rows: raise ValueError('Expected a single PFM, not multiple motifs')
            continue
        fields=line.replace('[',' ').replace(']',' ').split()
        if fields[0] in BASES.values():
            if len(rows)>=4 or fields.pop(0)!='ACGT'[len(rows)]:
                raise ValueError('PFM rows must be A,C,G,T')
        rows.append([float(x) for x in fields])
    if len(rows)!=4 or not rows[0] or any(len(r)!=len(rows[0]) for r in rows):
        raise ValueError('Expected four equal-length nonempty PFM rows in A,C,G,T order')
    matrix=np.array(rows,dtype=float)
    if not np.isfinite(matrix).all() or np.any(matrix<0) or np.any(matrix.sum(axis=0)<=0):
        raise ValueError('PFM requires finite nonnegative counts and positive column totals')
    return matrix

def pwm_from_pfm(matrix, pseudocount=0.5):
    """Log2 odds against uniform background; pseudocount is added per cell."""
    if not np.isfinite(pseudocount) or pseudocount<=0:
        raise ValueError('Pseudocount must be positive and finite')
    p=matrix+pseudocount
    return np.log2(4*p/p.sum(axis=0))

def best_pwm_hits(seqs, pwm, min_score=None):
    """Return all tied best windows across both oriented strands, not just the forward strand."""
    width=pwm.shape[1]
    hits=[]
    for cid,seq in seqs:
        for j in range(len(seq)-width+1):
            word=seq[j:j+width]
            score=float(pwm[['ACGT'.index(x) for x in word],np.arange(width)].sum())
            hits.append((cid,j,word,score))
    if not hits: raise ValueError('PFM is longer than both DNA strands')
    best=max(h[3] for h in hits)
    if min_score is not None and best<min_score:
        raise ValueError(f'Best score {best:.4f} bits below requested threshold {min_score}')
    return [h for h in hits if np.isclose(h[3],best,atol=1e-9,rtol=0)]

def base_frame(bp, c1, c2, ez, i):
    """Frame at paired index i; extrapolate terminal unpaired positions using ideal B-DNA.
    Returns origin, right-handed basis, nearest paired index and signed offset.
    """
    k=int(np.clip(i,0,len(bp)-1))
    delta=i-k
    origin=bp[k]+delta*B_RISE*ez
    x=c2[k]-c1[k]
    ex=unit(x-(x@ez)*ez)
    ey=np.cross(ez,ex)
    theta=np.deg2rad(delta*B_TWIST)
    ex,ey=np.cos(theta)*ex+np.sin(theta)*ey,-np.sin(theta)*ex+np.cos(theta)*ey
    return origin,np.array([ex,ey,ez]),k,delta

def axial_to_pfm(z, paired_z, paired_columns):
    """Invert projected paired-base positions; use ideal B-DNA outside paired range."""
    z=np.asarray(z,dtype=float)
    paired_z=np.asarray(paired_z,dtype=float)
    paired_columns=np.asarray(paired_columns,dtype=float)
    if np.any(np.diff(paired_z)<=0):
        raise ValueError('Nonmonotonic projected base-pair centres; straight-axis PFM position undefined')
    out=np.interp(z,paired_z,paired_columns)
    out=np.where(z<paired_z[0],paired_columns[0]+(z-paired_z[0])/B_RISE,out)
    return np.where(z>paired_z[-1],paired_columns[-1]+(z-paired_z[-1])/B_RISE,out)

def pfm_to_axial(pos, paired_z, paired_columns):
    """Inverse of axial_to_pfm, for plotting PFM coordinates on an Å-scaled axis."""
    pos=np.asarray(pos,dtype=float)
    out=np.interp(pos,paired_columns,paired_z)
    out=np.where(pos<paired_columns[0],paired_z[0]+(pos-paired_columns[0])*B_RISE,out)
    return np.where(pos>paired_columns[-1],paired_z[-1]+(pos-paired_columns[-1])*B_RISE,out)

def calculate(chains, dna, protein, motif=None, *, pwm=None, min_score=None):
    a,b = [strand(chains,c) for c in dna]
    full={dna[0]:a,dna[1]:b}
    if (motif is None)==(pwm is None): raise ValueError('Specify exactly one motif or PWM')
    if pwm is not None:
        width=pwm.shape[1]
        matches=best_pwm_hits([(c,sequence(s)) for c,s in full.items()],pwm,min_score)
    else:
        if not motif or any(c not in IUPAC for c in motif): raise ValueError('Invalid motif')
        width=len(motif)
        pattern=''.join('['+IUPAC[c]+']' for c in motif)
        matches=[(c,m.start(),m.group(1),float('nan')) for c,s in full.items()
                 for m in re.finditer(f'(?=({pattern}))',sequence(s))]
    # Determine pairing register from complementary overlap and sugar distances.
    rev=b[::-1]
    candidates=[]
    for offset in range(-len(a)+2,len(rev)-1):
        ia=max(0,-offset); ib=ia+offset
        n=min(len(a)-ia,len(rev)-ib)
        sa,sb=a[ia:ia+n],rev[ib:ib+n]
        if n<2 or sequence(sa)!=rc(sequence(sb[::-1])): continue
        # Missing terminal sugar coordinates: retain full sequence for motif scanning.
        while sa and any("C1'" not in x[2] for x in (sa[0],sb[0])):
            sa,sb=sa[1:],sb[1:]; ia+=1; ib+=1
        while sa and any("C1'" not in x[2] for x in (sa[-1],sb[-1])):
            sa,sb=sa[:-1],sb[:-1]
        n=len(sa)
        if n<2 or any("C1'" not in atoms for _,_,atoms in sa+sb): continue
        d=np.linalg.norm(atomxyz(sa,"C1'")-atomxyz(sb,"C1'"),axis=1)
        if np.all((d>6)&(d<15)): candidates.append((n,ia,ib,sa,sb))
    if not candidates: raise ValueError('No complementary paired register found')
    candidates.sort(key=lambda h:h[0],reverse=True)
    if len(candidates)>1 and candidates[0][0]==candidates[1][0]:
        raise ValueError('Ambiguous duplex register')
    n,ia,ib,a,rev=candidates[0]
    b=rev[::-1]
    starts=[ia,len(strand(chains,dna[1]))-ib-n]
    protein_res = [(k,res,atoms) for cid in protein for k,(res,atoms) in chains[cid].items() if res in AA]
    atoms = [atom for _,_,ats in protein_res for atom in ats.values()]
    if not atoms: raise ValueError('No protein atoms')
    com = np.average([a[0] for a in atoms], axis=0, weights=[MASS[a[1]] for a in atoms])
    for cid,s,t,start in [(dna[0],a,b[::-1],starts[0]),(dna[1],b,a[::-1],starts[1])]:
        c1,c2 = atomxyz(s,"C1'"),atomxyz(t,"C1'")
        bp=(c1+c2)/2
        # Check paired sugars are close enough for a duplex.
        pairdist=np.linalg.norm(c1-c2,axis=1)
        if np.any((pairdist<6)|(pairdist>15)): raise ValueError(f'Unexpected sugar pair distances {pairdist}')
        _,_,vh=np.linalg.svd(bp-bp.mean(axis=0),full_matrices=False)
        ez=vh[0]
        if ez@(bp[-1]-bp[0])<0: ez=-ez
        for match_cid,j,word,score in matches:
            if match_cid!=cid: continue
            # The first motif nucleotide is ALWAYS the reference, even outside the duplex.
            i=j-start
            origin,basis,k,delta=base_frame(bp,c1,c2,ez,i)
            dna_origin,_,_,dna_delta=base_frame(bp,c1,c2,ez,-start)
            v=basis@(com-origin)
            # Paired row k corresponds to motif column 1+k-i, including flanks.
            paired_z=(bp-origin)@ez
            paired_columns=1+np.arange(len(bp))-i
            pos=float(axial_to_pfm(v[2],paired_z,paired_columns))
            pos_reference=('B_DNA_extrapolated' if v[2]<paired_z[0] or v[2]>paired_z[-1]
                           else 'observed_interpolation')
            r=np.hypot(*v[:2])
            phi=np.degrees(np.arctan2(v[1],v[0]))%360 if r>1e-8 else np.nan
            yield dict(chain=cid,start=j+1,residue=full[cid][j][0],anchor_residue=full[cid][j][0],
                       paired_reference_residue=s[k][0], extrapolated_bp=delta,
                       reference='B_DNA_extrapolated' if delta else 'observed_bp',
                       dna_reference='B_DNA_extrapolated' if dna_delta else 'observed_bp',
                       matched=word,score=score,z=v[2],phi=phi,r=r,
                       pfm_position=pos,pfm_position_reference=pos_reference,paired_z=paired_z,paired_columns=paired_columns,
                       z_DNA=(com-dna_origin)@ez,z_first_paired=(com-bp[0])@ez,z_first_nt=(com-full[cid][0][2]["C1'"][0])@ez,
                       distance=np.linalg.norm(v),v=v,origin=origin,basis=basis,com=com,
                        c1=c1,c2=c2,bp=bp,i=j-start,m=width,protein_res=protein_res,
                        pairdist=pairdist)


def calculate_paired_geometry(
    motif_strand,
    paired_entries,
    protein_res,
    *,
    chain_id,
    partner_chain_id,
    offset,
    width,
    motif_start,
    motif_end,
    matched,
    matched_padded,
    score,
):
    """Compute motif-oriented cylindrical coordinates for an explicit paired duplex.

    Supports both full and partial PFM alignments (offset may be negative or extend
    beyond the DNA 3' end) and DNAproDB-annotated duplexes (including symmetry-generated
    chains and mismatched base pairs). Always preserves the first PFM base (column 1)
    as the coordinate origin, extrapolating from the nearest observed paired base pair
    using ideal B-DNA rise (3.4 A) and twist (360/10.5 deg) when column 1 is unpaired
    or unobserved.
    """
    usable = [e for e in paired_entries if "C1'" in e[3] and "C1'" in e[6]]
    if len(usable) < 2:
        raise ValueError("Fewer than two paired bases with C1' coordinates")
    c1 = np.array([e[3]["C1'"][0] for e in usable], dtype=float)
    c2 = np.array([e[6]["C1'"][0] for e in usable], dtype=float)
    bp = (c1 + c2) / 2.0
    pairdist = np.linalg.norm(c1 - c2, axis=1)
    if np.any((pairdist < 6.0) | (pairdist > 15.0)):
        raise ValueError(f"Unexpected sugar pair distances {pairdist}")
    _, _, vh = np.linalg.svd(bp - bp.mean(axis=0), full_matrices=False)
    ez = vh[0]
    if ez @ (bp[-1] - bp[0]) < 0:
        ez = -ez
    atoms = [atom for _, _, ats in protein_res for atom in ats.values() if atom[1] in MASS]
    if not atoms:
        raise ValueError("No protein atoms")
    com = np.average([a[0] for a in atoms], axis=0, weights=[MASS[a[1]] for a in atoms])
    paired_indices = np.array([e[0] for e in usable], dtype=int)
    paired_columns = 1 + paired_indices - int(offset)
    k = int(np.argmin(np.abs(paired_columns - 1)))
    delta = int(1 - paired_columns[k])
    origin = bp[k] + delta * B_RISE * ez
    x = c2[k] - c1[k]
    ex = unit(x - (x @ ez) * ez)
    ey = np.cross(ez, ex)
    theta = np.deg2rad(delta * B_TWIST)
    ex, ey = (
        np.cos(theta) * ex + np.sin(theta) * ey,
        -np.sin(theta) * ex + np.cos(theta) * ey,
    )
    basis = np.array([ex, ey, ez])
    v = basis @ (com - origin)
    paired_z = (bp - origin) @ ez
    bp_centered = bp - bp.mean(axis=0)
    bp_proj = np.outer(bp_centered @ ez, ez)
    axis_rms_A = float(np.sqrt(np.mean(np.sum((bp_centered - bp_proj) ** 2, axis=1))))
    col_steps = np.diff(paired_columns)
    z_steps = np.diff(paired_z)
    valid_steps = col_steps > 0
    mean_rise_A = (
        float(np.mean(z_steps[valid_steps] / col_steps[valid_steps]))
        if np.any(valid_steps)
        else float("nan")
    )
    pos = float(axial_to_pfm(v[2], paired_z, paired_columns))
    pos_reference = (
        "B_DNA_extrapolated"
        if v[2] < paired_z[0] or v[2] > paired_z[-1]
        else "observed_interpolation"
    )
    r = float(np.hypot(*v[:2]))
    phi = float(np.degrees(np.arctan2(v[1], v[0])) % 360.0) if r > 1e-8 else float("nan")
    dna_delta = int(-paired_indices[0])
    dna_origin = bp[0] + dna_delta * B_RISE * ez
    z_first_nt = (
        float((com - motif_strand[0][2]["C1'"][0]) @ ez)
        if motif_strand and "C1'" in motif_strand[0][2]
        else float("nan")
    )
    anchor_residue = motif_strand[offset][0] if 0 <= offset < len(motif_strand) else None
    first_obs_idx = offset + motif_start
    first_obs_residue = (
        motif_strand[first_obs_idx][0] if 0 <= first_obs_idx < len(motif_strand) else None
    )
    return dict(
        chain=chain_id,
        partner_chain=partner_chain_id,
        offset=int(offset),
        start=int(offset) + 1,
        motif_start=int(motif_start),
        motif_end=int(motif_end),
        is_partial=(motif_start > 0 or motif_end < width),
        residue=first_obs_residue,
        anchor_residue=anchor_residue,
        paired_reference_residue=usable[k][1],
        extrapolated_bp=delta,
        reference="B_DNA_extrapolated" if delta else "observed_bp",
        dna_reference="B_DNA_extrapolated" if dna_delta else "observed_bp",
        matched=matched,
        matched_padded=matched_padded,
        score=float(score),
        z=float(v[2]),
        phi=phi,
        r=r,
        pfm_position=pos,
        pfm_position_reference=pos_reference,
        paired_z=paired_z,
        paired_columns=paired_columns,
        n_paired_bp=int(len(bp)),
        axis_rms_A=axis_rms_A,
        mean_rise_A=mean_rise_A,
        z_DNA=float((com - dna_origin) @ ez),
        z_first_paired=float((com - bp[0]) @ ez),
        z_first_nt=z_first_nt,
        distance=float(np.linalg.norm(v)),
        v=v,
        origin=origin,
        basis=basis,
        com=com,
        c1=c1,
        c2=c2,
        bp=bp,
        i=int(offset) - int(paired_indices[0]),
        m=int(width),
        protein_res=protein_res,
        pairdist=pairdist,
    )

def plot(h,path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Arc
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'none',
                         'axes.spines.top':False,'axes.spines.right':False})
    teal='#16857e'; slate='#64748b'; ochre='#b17b31'; charcoal='#222222'
    def transform(a): return (a-h['origin'])@h['basis'].T
    c1,c2=transform(h['c1']),transform(h['c2'])
    v=h['v']; i=h['i']; m=h['m']
    ca=transform(atomxyz(h['protein_res'],'CA'))
    fig,axs=plt.subplots(1,2,figsize=(10,5),layout='constrained')
    # Side view rotated about z so the vector lies in the plane.
    rad=unit(v[:2]) if h['r']>1e-8 else np.array([1.,0.])
    def draw(ax, proj, side):
        p,q=proj(c1),proj(c2)
        cc=proj(ca); vv=proj(v[None,:])[0]
        ax.plot(cc[:,0],cc[:,1],color=slate,lw=1.7,alpha=.85,label='Protein Cα trace')
        for j,(a,b) in enumerate(zip(p,q)):
            ax.plot([a[0],b[0]],[a[1],b[1]],color=teal if i<=j<i+m else '#b9c4c7',lw=2.6 if i<=j<i+m else 1.2)
        ax.plot(*p.T,color=teal,lw=1.8); ax.plot(*q.T,color=teal,lw=1.8,alpha=.65)
        ax.annotate('',xy=vv,xytext=(0,0),arrowprops=dict(arrowstyle='-|>',lw=2.3,color=ochre))
        ax.scatter(*vv,c=ochre,s=35,zorder=6)
        ax.scatter(0,0,c=charcoal,s=25,zorder=6)
        ax.set_aspect('equal',adjustable='datalim')
        ax.margins(.16)
        ax.set_title(('a  Side view' if side else 'b  End-on view'),loc='left',fontweight='bold')
        return vv
    side=lambda a: np.stack([a[...,2],a[...,:2]@rad],axis=-1)
    end=lambda a:a[...,:2]
    vv=draw(axs[0],side,True)
    axs[0].axhline(0,c=charcoal,lw=.9,ls='--')
    axs[0].plot([vv[0],vv[0]],[0,vv[1]],ls=':',c=charcoal)
    axs[0].annotate(f"Protein COM\nPFM {h['pfm_position']:.2f}",vv,xytext=(9,16),textcoords='offset points',color=ochre, bbox=dict(facecolor='white',edgecolor='none',pad=1))
    axs[0].annotate('Motif origin (inferred)' if h['extrapolated_bp'] else 'Motif first bp',(0,0),xytext=(8,-28),textcoords='offset points',ha='left',bbox=dict(facecolor='white',edgecolor='none',pad=1))
    # Geometry stays in Å; label axial ticks with mapped PFM columns.
    pz,pc=h['paired_z'],h['paired_columns']
    marks=sorted(set([1.,float((h['m']+1)//2),float(h['m'])]))
    axs[0].set(xlabel='PFM position (base)',ylabel='Radial-plane position (Å)')
    vv=draw(axs[1],end,False)
    axs[1].plot([0,max(h['r']*1.12,7)],[0,0],ls='--',c=charcoal,lw=.9)
    rr=min(9,h['r']*.48)
    if np.isfinite(h['phi']): axs[1].add_patch(Arc((0,0),2*rr,2*rr,theta1=0,theta2=h['phi'],color=ochre,lw=1.6))
    axs[1].annotate('0° reference',(max(h['r']*1.12,7),0),xytext=(0,7),textcoords='offset points',ha='right',bbox=dict(facecolor='white',edgecolor='none',pad=1))
    axs[1].annotate(f"{h['phi']:.1f}°",vv*.72,xytext=(14,-12),textcoords='offset points',color=ochre,bbox=dict(facecolor='white',edgecolor='none',pad=1))
    axs[1].set(xlabel='x (Å)',ylabel='y (Å)')
    for ax in axs:
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(3));ax.yaxis.set_major_locator(MaxNLocator(3))
    axs[0].set_xticks(pfm_to_axial(marks,pz,pc),[f'{m:g}' for m in marks])
    fig.suptitle(f"{h['chain']}:{h['residue'][0]} {h['matched']}  |  PFM {h['pfm_position']:.2f}, φ = {h['phi']:.1f}°, r = {h['r']:.1f} Å",fontweight='bold')
    fig.savefig(path+'.png',dpi=300,facecolor='white')
    fig.savefig(path+'.svg',facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('structure');p.add_argument('--dna',nargs=2,required=True)
    p.add_argument('--protein',nargs='+',required=True)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--motif',help='IUPAC sequence (reports all matches)')
    group.add_argument('--pfm',help='Single four-row A,C,G,T PFM (reports best match including ties)')
    p.add_argument('--pseudocount',type=float,default=0.5)
    p.add_argument('--min-score',type=float,help='Optional minimum PWM log2 odds score')
    p.add_argument('--plot',help='Output figure prefix')
    args=p.parse_args()
    if args.min_score is not None and (args.pfm is None or not np.isfinite(args.min_score)):
        p.error('--min-score requires a PFM and a finite threshold')
    chains=read_pdb(args.structure)
    pwm=pwm_from_pfm(read_pfm(args.pfm),args.pseudocount) if args.pfm else None
    hits=list(calculate(chains,args.dna,args.protein,args.motif.upper() if args.motif else None,
                        pwm=pwm,min_score=args.min_score))
    if not hits: raise ValueError('Motif not found')
    print('chain\tstart\tPDB_start\tmatch\tscore_bits\tmotif_reference\tPDB_paired_reference\textrapolated_bp\tpfm_position\tphi_deg\tr_A\tz_motif_A\tdistance_A\tz_DNA_A\tDNA_reference\tz_first_paired_A\tz_first_nt_A\tpfm_position_reference')
    for j,h in enumerate(hits):
        start=''.join(map(str,h['residue'])).strip()
        anchor=''.join(map(str,h['paired_reference_residue'])).strip()
        print(f"{h['chain']}\t{h['start']}\t{start}\t{h['matched']}\t{h['score']:.4f}\t{h['reference']}\t{anchor}\t{h['extrapolated_bp']}\t"
              f"{h['pfm_position']:.4f}\t{h['phi']:.4f}\t{h['r']:.4f}\t{h['z']:.4f}\t{h['distance']:.4f}\t{h['z_DNA']:.4f}\t{h['dna_reference']}\t{h['z_first_paired']:.4f}\t{h['z_first_nt']:.4f}\t{h['pfm_position_reference']}")
        if args.plot: plot(h,args.plot if len(hits)==1 else f'{args.plot}_{j+1}')