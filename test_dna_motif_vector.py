import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
from dna_motif_vector import read_pfm, pwm_from_pfm, best_pwm_hits, read_pdb, calculate, base_frame, B_RISE, B_TWIST, axial_to_pfm, pfm_to_axial

HERE=Path(__file__).parent
PDB=Path(os.environ.get('PDB_PATH', HERE/'1pue.pdb'))

class Tests(unittest.TestCase):
    def test_pfm_and_strands(self):
        pfm=read_pfm(HERE/'SPI1.pfm')
        self.assertEqual(pfm.shape,(4,14))
        pwm=pwm_from_pfm(np.eye(4)[:,[0,1,2]]*100)
        h=best_pwm_hits([('A','TTTCGT'),('B','ACGAAA')],pwm)
        self.assertEqual([(x[0],x[1],x[2]) for x in h],[('B',0,'ACG')])
        h=best_pwm_hits([('A','ACGACG'),('B','CGTCGT')],pwm)
        self.assertEqual([x[1] for x in h],[0,3])
        with self.assertRaisesRegex(ValueError,'below requested threshold'):
            best_pwm_hits([('A','ACG')],pwm,min_score=100)
        for data in ['1 2\n3 4','1 2\n1 2\n-1 2\n1 2','0 2\n0 2\n0 2\n0 2']:
            with tempfile.NamedTemporaryFile(mode='w+') as f:
                f.write(data); f.flush()
                with self.assertRaises(ValueError): read_pfm(f.name)

    def test_fractional_pfm_position(self):
        z=np.array([0.,3.,7.])
        columns=np.array([2.,3.,4.])
        values=np.array([-3.4,0.,3.,3.8,7.,10.4])
        expected=np.array([1.,2.,3.,3.2,4.,5.])
        np.testing.assert_allclose(axial_to_pfm(values,z,columns),expected,atol=1e-12)
        np.testing.assert_allclose(pfm_to_axial(expected,z,columns),values,atol=1e-12)
        with self.assertRaisesRegex(ValueError,'Nonmonotonic'):
            axial_to_pfm(3,[0.,4.,2.],columns)

    def test_ideal_helix_both_ends(self):
        ez=np.array([0.,0.,1.])
        theta=np.deg2rad(np.arange(4)*B_TWIST)
        bp=np.column_stack([np.zeros(4),np.zeros(4),np.arange(4)*B_RISE])
        x=np.column_stack([np.cos(theta),np.sin(theta),np.zeros(4)])
        for i in [-3,-1,0,2,4,7]:
            o,basis,k,d=base_frame(bp,bp-5*x,bp+5*x,ez,i)
            t=np.deg2rad(i*B_TWIST)
            np.testing.assert_allclose(o,[0,0,i*B_RISE],atol=1e-12)
            np.testing.assert_allclose(basis[0],[np.cos(t),np.sin(t),0],atol=1e-12)
            np.testing.assert_allclose(basis@basis.T,np.eye(3),atol=1e-12)
            self.assertEqual(d,i-k)

    @unittest.skipUnless(PDB.is_file(),'Download 1PUE or set PDB_PATH')
    def test_crystal(self):
        c=read_pdb(PDB)
        pwm=pwm_from_pfm(read_pfm(HERE/'SPI1.pfm'))
        h,=calculate(c,['A','B'],['E'],pwm=pwm)
        k,=calculate(c,['C','D'],['F'],pwm=pwm)
        self.assertEqual((h['start'],h['anchor_residue'][0],h['matched']),(1,1,'AAAAAGGGGAAGTG'))
        self.assertEqual((h['reference'],h['extrapolated_bp'],h['paired_reference_residue'][0]),('B_DNA_extrapolated',-1,2))
        np.testing.assert_allclose([h[x] for x in ('score','z','phi','r','z_DNA')],[20.9180611,24.5505,3.7250,11.2503,24.5505],atol=1e-4)
        self.assertLess(abs(h['phi']-k['phi']),1)
        np.testing.assert_allclose([h['pfm_position'],k['pfm_position']],[8.5939,8.7572],atol=1e-4)
        self.assertEqual(h['pfm_position_reference'],'observed_interpolation')
        self.assertAlmostEqual(float(axial_to_pfm(0,h['paired_z'],h['paired_columns'])),1.)
        self.assertLess(abs(h['r']-k['r']),0.5)
        old,=calculate(c,['A','B'],['E'],'GGAA')
        np.testing.assert_allclose([old['z'],old['phi'],old['r']],[2.2167,113.4220,20.0606],atol=1e-4)
        # Use an explicitly trimmed PFM to test column 1 as a paired origin.
        trimmed,=calculate(c,['A','B'],['E'],pwm=pwm[:,1:])
        self.assertEqual(trimmed['start'],2)
        self.assertEqual(trimmed['reference'],'observed_bp')
        self.assertAlmostEqual(h['pfm_position']-trimmed['pfm_position'],1.)
        np.testing.assert_allclose(h['z']-trimmed['z'],B_RISE,atol=1e-10)
        np.testing.assert_allclose((h['phi']-trimmed['phi'])%360,B_TWIST,atol=1e-10)
        np.testing.assert_allclose(h['r'],trimmed['r'],atol=1e-10)
        # Swap strand arguments; orientation follows motif, not CLI order.
        swapped,=calculate(c,['B','A'],['E'],pwm=pwm)
        np.testing.assert_allclose(swapped['v'],h['v'],atol=1e-10)
        rng=np.random.default_rng(42)
        q,_=np.linalg.qr(rng.normal(size=(3,3)))
        if np.linalg.det(q)<0: q[:,0]*=-1
        for chain in c.values():
            for _,atoms in chain.values():
                for name,(xyz,e,o,a) in atoms.items():
                    atoms[name]=(q@xyz+np.array([100,-200,50]),e,o,a)
        rt,=calculate(c,['A','B'],['E'],pwm=pwm)
        np.testing.assert_allclose(rt['v'],h['v'],atol=1e-10)
        self.assertAlmostEqual(rt['pfm_position'],h['pfm_position'])
        np.testing.assert_allclose([rt['z_DNA'],rt['phi'],rt['r']],[h['z_DNA'],h['phi'],h['r']],atol=1e-10)

if __name__=='__main__': unittest.main()
