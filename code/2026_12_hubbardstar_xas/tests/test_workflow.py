"""Stdlib-only tests; reference checkout is read-only; no solver is launched."""
import ast
import json
import os
from pathlib import Path
import re
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'scripts/hubbard_star')]
import cincuenta_config as config
import run_cincuenta as launcher
from generate_cincuenta_input import (
    PARAMETER_HELP, bath_vector, defaults, label, option_name, parse_args_input,
    render, validate,
)

REFERENCE = Path(__file__).resolve().parent/'fixtures/garcia2004'


def assignments(text):
    result = {}
    for line in text.splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        match = re.fullmatch(r'(?:int |integer |real |matrix |vector )?(\w+)=(.*);', line)
        if not match:
            raise ValueError(f'Unexpected assignment syntax: {line}')
        key, value = match.groups()
        if key in result:
            raise ValueError('Duplicate key: '+key)
        value = value.replace('@auto', '"@auto"')
        try:
            result[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            if not re.fullmatch(r'[A-Za-z0-9_,]+', value):
                raise ValueError('Unrecognized Ainur value: '+value)
            result[key] = value
    return result


class WorkflowTests(unittest.TestCase):
    def test_all_reference_cases(self):
        paths = sorted(REFERENCE.glob('input_*.ain'))
        self.assertEqual(len(paths), 5, 'All reference cases must be available')
        for path in paths:
            with self.subTest(path=path.name):
                expected = assignments(path.read_text())
                # References exercise the renderer, not implicit runtime presets.
                p = defaults(expected['NumberOfBathPoints'], float(expected['HubbardU']))
                for key in p.keys() & expected.keys():
                    p[key] = expected[key]
                p['GsSweeps'] = len(expected['FiniteLoopsGs'])
                p['GsKeptStates'] = expected['FiniteLoopsGs'][0][1]
                p['CvSweeps'] = len(expected['FiniteLoopsOmega'])
                p['CvKeptStates'] = expected['FiniteLoopsOmega'][0][1]
                actual = assignments(render(p))
                self.assertEqual(set(actual), set(expected))
                for key in expected:
                    if key == 'InitBathVector':
                        self.assertEqual(len(actual[key]), len(expected[key]))
                        for a, b in zip(actual[key], expected[key]):
                            self.assertAlmostEqual(a, b, places=9)
                    else:
                        self.assertEqual(actual[key], expected[key], key)

    def test_bath_count_does_not_select_settings(self):
        baseline = defaults()
        for nb in (3, 7, 15, 21):
            settings = defaults(nb)
            settings['NumberOfBathPoints'] = baseline['NumberOfBathPoints']
            self.assertEqual(settings, baseline)

    def test_expansion_matches_anderson_function(self):
        for nb in (3, 5, 7, 9, 11, 15, 21):
            args = bath_vector(nb)
            m = (nb-1)//2
            vs = args[:m+1] + args[:m]
            es = args[m+1:] + [0] + [-x for x in args[m+1:]]
            self.assertEqual(len(args), nb)
            self.assertEqual(len(es), nb)
            self.assertAlmostEqual(sum(v*v for v in vs), .25, places=14)
            self.assertAlmostEqual(sum(es), 0, places=14)
            self.assertEqual(es[m], 0)
            self.assertEqual(es[m-1], 1)

    def test_invalid_values(self):
        for key, value in [('NumberOfBathPoints', 2), ('NumberOfBathPoints', 1),
                           ('Matsubaras', 0), ('OmegaTotal', 1), ('GsSweeps', -1),
                           ('OmegaStep', 0), ('BathEnergyMax', -1.),
                           ('HubbardU', float('nan')), ('FicticiousBeta', float('inf')),
                           ('TruncationTolerance', '";garbage'), ('TruncationTolerance', '0,100'),
                           ('GsWeight', 1.), ('CorrectionVectorEta', -1.)]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                render(dict(defaults(), **{key: value}))

    def test_every_parameter_has_help(self):
        self.assertEqual(set(PARAMETER_HELP), set(defaults()))
        self.assertTrue(all(PARAMETER_HELP.values()))
        with self.assertRaises(SystemExit) as exit_code, patch('sys.stdout') as output:
            parse_args_input(['--help'])
        self.assertEqual(exit_code.exception.code, 0)
        help_text = ''.join(call.args[0] for call in output.write.call_args_list)
        for key in defaults():
            if key not in ('NumberOfBathPoints', 'HubbardU'):
                self.assertIn(option_name(key), help_text)
        self.assertIn('default: 64', help_text)

    def test_cli_validation(self):
        args = parse_args_input(['7', '3.5', '--cv-kept-states', '256'])
        self.assertEqual(args.NumberOfBathPoints, [7])
        self.assertEqual(args.HubbardU, 3.5)
        self.assertEqual(args.CvKeptStates, 256)
        self.assertEqual(args.Matsubaras, 64)
        for values in (['2', '2.5'], ['11', 'nan'], ['11', '2.5', '--matsubaras', '0']):
            with self.assertRaises(SystemExit), patch('sys.stderr'):
                parse_args_input(values)

    def test_run_collision_and_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)/'runs'
            executable = Path(tmp)/'solver'
            executable.write_text('#!/bin/sh\nexit 0\n')
            executable.chmod(0o755)
            p = defaults()
            with patch.dict(os.environ, CINCUENTA_EXE=str(executable)), patch.object(config, 'timestamp', return_value='fixed'):
                first = config.create_run(parent, label(p), render(p), p)
                second = config.create_run(parent, label(p), render(p), p)
            self.assertNotEqual(first, second)
            self.assertEqual((first/'input.ain').read_text(), render(p))
            self.assertTrue((first/'manifest.json').is_file())
            self.assertFalse(os.path.isabs(os.readlink(first/'cincuenta')))
            self.assertEqual((first/'cincuenta').resolve(), executable.resolve())

    def test_missing_binary_no_run_created(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, CINCUENTA_EXE=str(Path(tmp)/'missing')):
            parent = Path(tmp)/'runs'
            with self.assertRaises(FileNotFoundError):
                config.create_run(parent, 'test', 'input', {})
            self.assertFalse(parent.exists())

    def test_cli_generation_without_stdin(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = defaults()
            env = dict(os.environ, CINCUENTA_EXE=sys.executable)
            command = [sys.executable, str(ROOT/'scripts/hubbard_star/generate_cincuenta_input.py'),
                       '11', '2.5', '--output-dir', tmp]
            result = subprocess.run(command, input='', text=True, capture_output=True, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            runs = list(Path(tmp).iterdir())
            self.assertEqual(len(runs), 1)
            self.assertTrue(runs[0].name.startswith('Star_Nbaths=11_U=2.5_'))
            self.assertEqual((runs[0]/'input.ain').read_text(), render(p))
            invalid = subprocess.run(command + ['--matsubaras', '0'], input='',
                                     text=True, capture_output=True, env=env)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertEqual(list(Path(tmp).iterdir()), runs)

    def test_bath_list_creates_separate_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            command = [sys.executable, str(ROOT/'scripts/hubbard_star/generate_cincuenta_input.py'),
                       '7,11,15', '4', '--cv-kept-states', '600', '--output-dir', tmp]
            env = dict(os.environ, CINCUENTA_EXE=sys.executable)
            result = subprocess.run(command, input='', text=True, capture_output=True, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            runs = sorted(Path(tmp).iterdir())
            self.assertEqual(len(runs), 3)
            seen = set()
            for run in runs:
                p = json.loads((run/'manifest.json').read_text())['parameters']
                seen.add(p['NumberOfBathPoints'])
                self.assertIsInstance(p['NumberOfBathPoints'], int)
                self.assertEqual(p['HubbardU'], 4.)
                self.assertEqual(p['CvKeptStates'], 600)
                self.assertEqual(p['DmftTolerance'], 1e-6)
                self.assertTrue((run/'output_naming.py').exists())
            self.assertEqual(seen, {7, 11, 15})

    def test_invalid_bath_list_rejected_before_generation(self):
        for counts in ('7,8,11', '7,7', '[]', '7,', 'bad'):
            with self.subTest(counts=counts), self.assertRaises(SystemExit), patch('sys.stderr'):
                parse_args_input([counts, '2.5'])
        args = parse_args_input(['[7,11]', '2.5'])
        self.assertEqual(args.NumberOfBathPoints, [7, 11])

    def test_garcia_compatible_logging(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, CINCUENTA_EXE=sys.executable):
            p = defaults()
            folder = config.create_run(tmp, label(p), render(p), p)
            self.assertTrue((folder/'run_cincuenta.py').is_file())
            for status in (0, 7):
                run = folder if status == 0 else config.create_run(tmp, label(p), render(p), p)
                process = MagicMock()
                process.__enter__.return_value = process
                process.stdout = iter(['full stdout\n', 'full stderr\n'])
                process.wait.return_value = status
                with patch.object(launcher.subprocess, 'Popen', return_value=process) as popen, patch.object(launcher, 'git_value', return_value='test'), patch('builtins.print'):
                    self.assertEqual(launcher.run(run, 4), status)
                command = popen.call_args.args[0]
                self.assertEqual(command[-7:], ['./cincuenta', '-f', 'input.ain', '-p', '12', '-l', 'cincuenta.log'])
                self.assertEqual((run/'launcher.log').read_text(), 'full stdout\nfull stderr\n')
                manifest = (run/'manifest.txt').read_text()
                self.assertIn(f'exit_status={status}\n', manifest)
                self.assertIn('ranks=4\n', manifest)
                self.assertIn('elapsed_seconds=', manifest)
                with self.assertRaises(FileExistsError):
                    launcher.run(run, 4)

    def test_data_collection(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/'manifest.json').write_text(json.dumps({'parameters': defaults()}))
            for name in launcher.DATA_FILES:
                (folder/name).write_text('unchanged table\n')
            (folder/'cincuenta.log').write_text('log')
            (folder/'intermediate.txt').write_text('raw')
            launcher.collect_data(folder)
            for name in launcher.DATA_FILES:
                self.assertFalse((folder/name).exists())
                tagged = list((folder/'data').glob(f'{Path(name).stem}_Nbaths=11_U=2.5_*.txt'))
                self.assertEqual(len(tagged), 1)
                self.assertEqual(tagged[0].read_text(), 'unchanged table\n')
            self.assertTrue((folder/'cincuenta.log').exists())
            self.assertTrue((folder/'intermediate.txt').exists())
            (folder/launcher.DATA_FILES[0]).write_text('new table')
            with self.assertRaises(FileExistsError):
                launcher.collect_data(folder)

    def test_failed_write_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, CINCUENTA_EXE=sys.executable):
            parent = Path(tmp)/'runs'
            with patch.object(Path, 'symlink_to', side_effect=OSError('simulated failure')):
                with self.assertRaises(OSError):
                    config.create_run(parent, 'test', 'input', {})
            self.assertEqual(list(parent.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
