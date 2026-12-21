import unittest, tempfile, json
from pathlib import Path
from dnaprodb_io import select_record, load_local
class Adapter(unittest.TestCase):
    def setUp(self):
        self.record=dict(structure_id='8e3k',dna={},interfaces={},meta_data={},num_models=1)
    def test_single_and_array(self):
        for data in (self.record,[self.record]): self.assertEqual(select_record(data,'8E3K'),self.record)
    def test_wrong_and_duplicate(self):
        for data in ([],[self.record,self.record],dict(self.record,structure_id='other')):
            with self.assertRaises(ValueError): select_record(data,'8E3K')
    def test_local(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'8e3k.json';p.write_text(json.dumps(self.record))
            self.assertEqual(load_local(p,'8E3K'),self.record)
            self.assertEqual(load_local(d,'8E3K'),self.record)