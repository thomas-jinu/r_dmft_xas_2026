"""Generation-only tests using synthetic model/checkpoint fixtures; no solver."""
from pathlib import Path
import sys
import ast
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'scripts/hubbard_star')]
import xas_cv
from my_hubbard_star_xas_cv import main, parse_args_input

MODEL = '''##Ainur1.0
TotalNumberOfSites=4;
NumberOfTerms=1;
DegreesOfFreedom=1;
GeometryKind=star;
GeometryOptions=none;
Model=HubbardOneBand;
SolverOptions=twositedmrg,geometryallinsystem,CorrectionVectorTargeting,restart;
InfiniteLoopKeptStates=128;
TargetElectronsUp=2;
TargetElectronsDown=2;
RestartFilename=oldgs;
dir0:Connectors=[0.2,0.1,0.2];
hubbardU=[3,0,0,0];
potentialV=[-1.5,0.4,0,-0.4,-1.5,0.4,0,-0.4];
GsWeight=0.1;
GsWeight=0.2;
'''


class XasTests(unittest.TestCase):
    def fixture(self, root):
        testout = root/'testout.ain'
        testout.write_text(MODEL)
        checkpoint = root/'chosen.hd5'
        checkpoint.write_bytes(b'placeholder, not a solver-valid checkpoint')
        return checkpoint, testout

    def test_explicit_restart_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint, testout = self.fixture(root)
            arguments = [str(checkpoint), str(testout), '-2', '0.5', '3',
                         '--dmrg-executable', sys.executable, '--kept-states', '64',
                         '--finite-loops-cv', '2']
            with patch('builtins.print'), patch.object(xas_cv.subprocess, 'run') as solver:
                self.assertEqual(main(arguments), 0)
                solver.assert_not_called()
            folder = root/'XAS'
            self.assertEqual((folder/'gs.hd5').resolve(), checkpoint.resolve())
            self.assertEqual((folder/'testout.ain').read_text(), MODEL)
            self.assertEqual((folder/'data/omega_axis.txt').read_text(), '-2\n-1.5\n-1\n')
            self.assertEqual(len(list(folder.glob('step_*'))), 3)
            for index in range(3):
                step = folder/f'step_{index:04d}'
                values = xas_cv.read_assignments((step/'input.ain').read_text())
                self.assertEqual(values['dir0:Connectors'], '[0.2,0.1,0.2]')
                self.assertEqual(values['potentialV'], '[-1.5,0.4,0,-0.4,-1.5,0.4,0,-0.4]')
                self.assertEqual(values['TotalNumberOfSites'], '4')
                self.assertEqual(values['GsWeight'], '0.2')
                self.assertEqual(values['FiniteLoops'], '[[@auto,64,2],[@auto,64,2]]')
                self.assertEqual(values['CorrectionVectorFreqType'], '"Real"')
                self.assertEqual(values['TSPOp1:OperatorExpression'], '"c\'"')
                self.assertEqual((step/'gs.hd5').resolve(), checkpoint.resolve())
            with self.assertRaises(FileExistsError), patch('builtins.print'):
                main(arguments)

    def test_core_hole_potential(self):
        model = xas_cv.read_assignments(MODEL)
        final = xas_cv.final_state_model(model, 2.0)
        self.assertEqual(ast.literal_eval(final['potentialV']),
                         [-3.5, .4, 0, -.4, -3.5, .4, 0, -.4])
        self.assertEqual(model['potentialV'], '[-1.5,0.4,0,-0.4,-1.5,0.4,0,-0.4]')
        self.assertEqual(final['dir0:Connectors'], model['dir0:Connectors'])
        self.assertEqual(xas_cv.final_state_model(model, 0), model)
        for value in (-1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                xas_cv.final_state_model(model, value)
        with self.assertRaises(SystemExit), patch('sys.stderr'):
            parse_args_input(['gs.hd5', 'testout.ain', '-4', '.1', '2', '--core-hole-potential=-1'])

    def test_invalid_grid(self):
        for options in (['-1', '0', '3'], ['nan', '.1', '3'], ['-1', '.1', '0']):
            with self.assertRaises(SystemExit), patch('sys.stderr'):
                parse_args_input(['checkpoint.hd5', 'testout.ain', *options])

    def test_missing_source_no_xas_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint, testout = self.fixture(root)
            testout.write_text('##Ainur1.0\nTotalNumberOfSites=4;\n')
            with self.assertRaises(ValueError):
                main([str(checkpoint), str(testout), '-1', '.1', '3',
                      '--dmrg-executable', sys.executable])
            self.assertFalse((root/'XAS').exists())

    def test_completed_run_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            (root/'manifest.txt').write_text('exit_status=1\n')
            (root/'cincuenta.log').write_text('Converged after 5\n')
            with self.assertRaises(ValueError):
                xas_cv.load_source(root)


if __name__ == '__main__':
    unittest.main()
