"""Batch generation, rolling queue and resumption tests; no Slurm jobs submitted."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'scripts/hubbard_star')]
import nersc_workflow as batch
import run_xas
from generate_cincuenta_input import parse_args_input as dmft_args
from my_hubbard_star_xas_cv import main as xas_main
from test_xas import MODEL


class NerscTests(unittest.TestCase):
    def options(self, **overrides):
        values = dict(cluster='nersc', submit=False, run=False, nodes=1,
                      ntasks=4, n_tasks=4, cpus_per_task=2,
                      account='m5228', qos='regular', walltime='01:00:00')
        return SimpleNamespace(**dict(values, **overrides))

    def test_batch_generation_and_syntax(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for writer in (batch.write_dmft_batch, batch.write_xas_batch):
                script = writer(folder, self.options())
                text = script.read_text()
                self.assertIn('#SBATCH --ntasks=4', text)
                self.assertIn('#SBATCH --cpus-per-task=2', text)
                subprocess.run(['bash', '-n', str(script)], check=True)
            dmft = (folder/'batch_dmft.slurm').read_text()
            xas = (folder/'batch_xas.slurm').read_text()
            self.assertIn('exec python3 run_cincuenta.py 4', dmft)
            self.assertIn('run_xas.py --slurm --resume --ntasks 4', xas)
            self.assertNotIn('sbatch ', xas)

    def test_invalid_resources_and_submit_profile(self):
        for options in (self.options(ntasks=0), self.options(nodes=0),
                        self.options(ntasks=129, cpus_per_task=3),
                        self.options(walltime='00:00:00'),
                        self.options(account='bad\n#SBATCH --x'),
                        self.options(cluster='local', submit=True),
                        self.options(run=True, submit=True)):
            with self.assertRaises(ValueError):
                batch.validate_batch_args(options)
        with self.assertRaises(SystemExit), patch('sys.stderr'):
            dmft_args(['7', '2.5', '--submit'])

    def test_submit_uses_run_directory(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(batch.subprocess, 'run') as submit:
            path = Path(tmp)/'batch.slurm'
            path.write_text('#!/bin/bash\n')
            batch.submit_batch(path)
            submit.assert_called_once_with(['sbatch', 'batch.slurm'], cwd=path.parent.resolve(), check=True)

    def steps(self, folder, count):
        (folder/'manifest.json').write_text(json.dumps(dict(omega_steps=count, precision=12)))
        steps = []
        for index in range(count):
            step = folder/f'step_{index:04d}'
            step.mkdir()
            for name in ('input.ain', 'dmrg', 'gs.hd5'):
                (step/name).write_text('fixture')
            steps.append(step)
        return steps

    def test_rolling_queue_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            steps = self.steps(folder, 5)
            lock = threading.Lock()
            active = 0
            maximum = 0
            started, ended = {}, {}
            def solve(step, threads, precision, slurm):
                nonlocal active, maximum
                with lock:
                    started[step.name] = time.monotonic()
                    active += 1
                    maximum = max(maximum, active)
                time.sleep(.12 if step == steps[0].resolve() else .01)
                (step/'launcher.log').write_text('Turning off the engine\n')
                (step/'exit_status.txt').write_text('0\n')
                with lock:
                    ended[step.name] = time.monotonic()
                    active -= 1
                return 0
            with patch.object(run_xas, 'run_step', side_effect=solve), patch('builtins.print'):
                self.assertEqual(run_xas.run_queue(folder, ntasks=2), 0)
            self.assertEqual(maximum, 2)
            self.assertLess(started[steps[2].name], ended[steps[0].name])
            with patch.object(run_xas, 'run_step') as solve_again:
                self.assertEqual(run_xas.run_queue(folder, ntasks=2, resume=True), 0)
                solve_again.assert_not_called()
            self.assertEqual(len(json.loads((folder/'queue_status.json').read_text())['skipped_complete']), 5)

    def test_retry_archives_failed_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            done, failed = self.steps(folder, 2)
            for step, status in ((done, 0), (failed, 7)):
                (step/'launcher.log').write_text('Turning off the engine\n')
                (step/'exit_status.txt').write_text(f'{status}\n')
            def fail_again(step, *args):
                self.assertEqual(step, failed.resolve())
                self.assertFalse((step/'launcher.log').exists())
                self.assertEqual(len(list((step/'attempts').glob('*/launcher.log'))), 1)
                return 1
            with patch.object(run_xas, 'run_step', side_effect=fail_again), patch('builtins.print'):
                self.assertEqual(run_xas.run_queue(folder, resume=True), 1)
            self.assertTrue((done/'launcher.log').exists())
            self.assertEqual((failed/'input.ain').read_text(), 'fixture')

    def test_failed_frequency_does_not_stop_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            steps = self.steps(folder, 4)
            attempted = []
            def solve(step, *args):
                attempted.append(step.name)
                return 7 if step == steps[0].resolve() else 0
            with patch.object(run_xas, 'run_step', side_effect=solve), patch('builtins.print'):
                self.assertEqual(run_xas.run_queue(folder, ntasks=2), 1)
            self.assertEqual(set(attempted), {step.name for step in steps})
            summary = json.loads((folder/'queue_status.json').read_text())
            self.assertEqual(summary['failed'], [steps[0].name])
            self.assertEqual(len(summary['finished']), 3)

    def test_submit_flag_submits_generated_xas_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            checkpoint = folder/'gs.hd5'
            checkpoint.write_text('placeholder')
            source = folder/'testout.ain'
            source.write_text(MODEL)
            arguments = [str(checkpoint), str(source), '-1', '.5', '2',
                         '--cluster', 'nersc', '--ntasks', '2',
                         '--dmrg-executable', sys.executable, '--submit']
            with patch('builtins.print'), patch.object(batch.subprocess, 'run') as sbatch:
                self.assertEqual(xas_main(arguments), 0)
            sbatch.assert_called_once_with(['sbatch', 'batch_xas.slurm'],
                                           cwd=(folder/'XAS').resolve(), check=True)
            manifest = json.loads((folder/'XAS/manifest.json').read_text())
            self.assertEqual(manifest['batch']['ntasks'], 2)

    def test_srun_command_and_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            step = self.steps(Path(tmp), 1)[0]
            def fake_run(command, **kwargs):
                self.assertEqual(command[:5], ['srun', '--exclusive', '--exact', '--nodes=1', '--ntasks=1'])
                self.assertIn('--cpus-per-task=3', command)
                self.assertEqual(command[-1], '<gs|c|P2>')
                self.assertEqual(kwargs['env']['OMP_NUM_THREADS'], '3')
                (step/'runForinput.cout').write_text('Turning off the engine\n')
                return SimpleNamespace(returncode=0)
            with patch.object(run_xas.subprocess, 'run', side_effect=fake_run):
                self.assertEqual(run_xas.run_step(step, 3, 12, True), 0)
            self.assertTrue(run_xas.completed(step))

    def test_xas_nersc_end_to_end_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            checkpoint = folder/'gs.hd5'
            checkpoint.write_text('placeholder')
            source = folder/'testout.ain'
            source.write_text(MODEL)
            arguments = [str(checkpoint), str(source), '-1', '.5', '3', '--cluster', 'nersc',
                         '--ntasks', '2', '--cpus-per-task', '2', '--dmrg-executable', sys.executable]
            with patch('builtins.print'), patch.object(batch.subprocess, 'run') as external:
                self.assertEqual(xas_main(arguments), 0)
                external.assert_not_called()
            self.assertTrue((folder/'XAS/run_xas.py').is_file())
            self.assertTrue((folder/'XAS/batch_xas.slurm').is_file())
            metadata = json.loads((folder/'XAS/manifest.json').read_text())
            self.assertEqual(metadata['n_tasks'], 2)
            self.assertEqual(metadata['cluster'], 'nersc')

    def test_dmft_nersc_cli_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            command = [sys.executable, str(ROOT/'scripts/hubbard_star/generate_cincuenta_input.py'),
                       '7,11', '2.5', '--cluster', 'nersc', '--ntasks', '8', '--output-dir', tmp]
            env = dict(os.environ, CINCUENTA_EXE=sys.executable)
            result = subprocess.run(command, input='', text=True, capture_output=True, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            scripts = list(Path(tmp).glob('Star_*/batch_dmft.slurm'))
            self.assertEqual(len(scripts), 2)
            for script in scripts:
                self.assertIn('run_cincuenta.py 8', script.read_text())


if __name__ == '__main__':
    unittest.main()
