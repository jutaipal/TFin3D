"""Exploratory ungapped partial PWM alignment; not yet used by generator."""
import numpy as np

def partial_hits(seqs, pwm, min_overlap=6, min_information_fraction=0.7):
    """Return candidate offsets in original motif coordinates (zero based).
    Rank by observed log odds; missing columns contribute zero bits.
    Information fraction is a coverage filter, not a significance test.
    """
    pwm=np.asarray(pwm,dtype=float)
    if pwm.ndim!=2 or pwm.shape[0]!=4 or not np.isfinite(pwm).all():
        raise ValueError("Expected finite 4 x L PWM")
    if min_overlap<1 or not 0<=min_information_fraction<=1:
        raise ValueError("Invalid coverage thresholds")
    p=np.exp2(pwm)
    p/=p.sum(axis=0)
    info=np.maximum(0,(p*np.log2(4*p)).sum(axis=0))
    total=info.sum()
    if total<=1e-12:
        raise ValueError("Uninformative PWM")
    width=pwm.shape[1]
    hits=[]
    for cid,seq in seqs:
        for offset in range(min_overlap-width,len(seq)-min_overlap+1):
            lo=max(0,-offset)
            hi=min(width,len(seq)-offset)
            if hi-lo<min_overlap: continue
            fraction=float(info[lo:hi].sum()/total)
            if fraction<min_information_fraction: continue
            word=seq[offset+lo:offset+hi]
            if any(b not in "ACGT" for b in word): continue
            score=float(pwm[["ACGT".index(b) for b in word],np.arange(lo,hi)].sum())
            hits.append(dict(chain=cid,offset=offset,motif_start=lo,
                             motif_end=hi,matched=word,score=score,
                             information_fraction=fraction))
    return sorted(hits,key=lambda h:-h["score"])

if __name__=="__main__":
    import unittest
    class Tests(unittest.TestCase):
        def test_truncated(self):
            motif="AACCGGTT"
            p=np.full((4,len(motif)),0.01)
            p[["ACGT".index(b) for b in motif],np.arange(len(motif))]=0.97
            pwm=np.log2(4*p)
            h=partial_hits([("A","CCGGTT")],pwm)[0]
            self.assertEqual((h["offset"],h["motif_start"],h["motif_end"]),(-2,2,8))
            self.assertAlmostEqual(h["information_fraction"],0.75)
            self.assertEqual(partial_hits([("A","CCGGTT")],pwm,min_information_fraction=0.8),[])
        def test_full(self):
            p=np.full((4,6),0.01);p[0,:]=0.97
            h=partial_hits([("A","CAAAAAAG")],np.log2(4*p))[0]
            self.assertEqual(h["offset"],1)
    unittest.main()
