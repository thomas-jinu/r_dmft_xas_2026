"""Extraction conventions, incomplete-run safeguards and source preservation."""
import csv
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts/post_process'))
import xas_process


class ExtractionTests(unittest.TestCase):
    def fixture(self, folder, index=0, complex_mode=False):
        step = folder/f'step_{index:04d}'
        step.mkdir()
        (step/'input.ain').write_text(f'''##Ainur1.0
TotalNumberOfSites=4;
hubbardU=[3,0,0,0];
SolverOptions=CorrectionVectorTargeting{',usecomplex' if complex_mode else ''};
CorrectionVectorOmega={index};
CorrectionVectorEta=0.1;
CorrectionVectorFreqType="Real";
DynamicDmrgType=0;
''')
        text = '''0 0.1 -0.2 <gs|c|P2> 0
1 999 999 <gs|c|P2> 0
0 0.4 -0.6 <gs|c|P2> 0
DmrgSolver [1]: Turning off the engine.
'''
        (step/'runForinput.cout').write_text(text)
        (step/'exit_status.txt').write_text('0\n')
        return step, text

    def test_real_convention_and_last_site(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            step, raw = self.fixture(root)
            output, summary = xas_process.process(root)
            with output.open() as stream:
                row = next(csv.DictReader(stream))
            self.assertAlmostEqual(float(row['intensity']), .4/math.pi)
            self.assertEqual(row['measurements'], '2')
            self.assertTrue(summary['complete'])
            self.assertTrue(output.name.startswith('xas_spectrum_Nbaths=3_U=3_'))
            self.assertEqual(summary['NumberOfBathPoints'], 3)
            self.assertEqual(summary['HubbardU'], 3)
            self.assertEqual((step/'runForinput.cout').read_text(), raw)

    def test_complex_convention(self):
        with tempfile.TemporaryDirectory() as tmp:
            step, _ = self.fixture(Path(tmp), complex_mode=True)
            row = xas_process.extract_step(step)
            self.assertAlmostEqual(row['intensity'], .6/math.pi)

    def test_partial_and_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            failed, _ = self.fixture(root, 1)
            (failed/'exit_status.txt').write_text('1\n')
            with self.assertRaises(ValueError):
                xas_process.process(root)
            self.assertFalse((root/'data').exists())
            output, summary = xas_process.process(root, allow_incomplete=True)
            self.assertFalse(summary['complete'])
            self.assertEqual(summary['extracted_steps'], 1)
            self.assertTrue(output.with_suffix('.json').is_file())

    def test_missing_directory_and_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            step, raw = self.fixture(root)
            (root/'manifest.json').write_text(json.dumps({'omega_steps': 2}))
            with self.assertRaisesRegex(ValueError, 'Missing frequency directory'):
                xas_process.process(root)
            (step/'runForinput.cout').write_text(raw.split('DmrgSolver')[0])
            with self.assertRaisesRegex(ValueError, 'completion marker'):
                xas_process.extract_step(step)


if __name__ == '__main__':
    unittest.main()
