import tempfile
import unittest
from pathlib import Path
import shutil
from batch_pfmc2 import manifest, validate

HERE = Path(__file__).resolve().parent

class BatchTests(unittest.TestCase):
    def test_panel(self):
        rows=manifest(HERE/"pilot/panel.tsv")
        self.assertEqual(len(rows),20)
        self.assertEqual(len({r["tf"] for r in rows}),20)

    def test_duplicate_and_invalid_id(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"panel.tsv"
            for text in ("SPI1\tID-0123\nSPI1\tID-0123\n","../SPI1\tID-0123\n"):
                p.write_text("tf\tmotif_id\n"+text)
                with self.assertRaises(ValueError): manifest(p)

    def test_bad_dimensions(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad.pfmc2"; p.write_text("0\t1\n")
            with self.assertRaisesRegex(ValueError,"dimensions"): validate(p,Path(d))

    def test_cached_spi1_and_corruption(self):
        out=HERE/"pilot/run/SPI1_ID-0123"
        cache=HERE/".batch_cache/SPI1_ID-0123"
        if not (out/"SPI1_8E3K.pfmc2").exists() or not cache.exists():
            self.skipTest("Requires live pilot SPI1 output and source cache")
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            for src in out.glob("SPI1_8E3K*"): shutil.copyfile(src,p/src.name)
            f=p/"SPI1_8E3K.pfmc2"
            self.assertAlmostEqual(validate(f,cache)["azimuth"],349.964991,places=5)
            lines=f.read_text().splitlines()
            cells=lines[8].split("\t"); cells[7]="99"
            lines[8]="\t".join(cells)
            f.write_text("\n".join(lines)+"\n")
            with self.assertRaisesRegex(ValueError,"Contact count mismatch"): validate(f,cache)
