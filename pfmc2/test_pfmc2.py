import unittest
from pathlib import Path
import numpy as np
from dna_motif_vector import read_pfm

HERE=Path(__file__).parent
class Example(unittest.TestCase):
    def test_example(self):
        rows=[l.split() for l in (HERE/"example/SPI1_8E3K.pfmc2").read_text().splitlines()]
        self.assertEqual(len(rows),21)
        self.assertTrue(all(len(r)==14 for r in rows[:16]))
        np.testing.assert_array_equal(np.array(rows[:4],float),read_pfm(HERE/"SPI1.pfm"))
        self.assertEqual(rows[17],["23332764","37352101","8E3K","ID-0123"])
        self.assertEqual(rows[20],["0.1","1","C","D","F","-2","1","0","0"])
        np.testing.assert_allclose(np.array(rows[16],float),[8.837287,349.964991,11.065725,26.059095],atol=1e-5)
        self.assertEqual(rows[8][7:9],["1","2"])
        for i in [4,5,6,7,12,13,14,15]:
            self.assertEqual(rows[i],["ND"]*14)
        for i in [8,9,10,11]:
            self.assertEqual(rows[i][:2],["ND","ND"])
if __name__=="__main__": unittest.main()