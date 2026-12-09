#!/usr/bin/env python3
"""Run an existing XAS frequency queue, locally or inside one Slurm allocation.

Copied into XAS/ at generation. --ntasks limits concurrent frequencies, not MPI
ranks per frequency. --resume skips successful completed steps, archives prior
failed/interrupted outputs, then schedules the remaining steps. No sbatch calls.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


# ---------------------------------------------------------------------------
# Completion checks and safe retry preparation
# ---------------------------------------------------------------------------

def completed(step):
    status = step/'exit_status.txt'
    if not status.exists() or status.read_text().strip() != '0':
        return False
    return any('Turning off the engine' in path.read_text(errors='replace')
               for path in (step/'runForinput.cout', step/'launcher.log') if path.is_file())


def prepare_step(step, resume):
    preserved = {'input.ain', 'dmrg', 'gs.hd5', 'attempts'}
    old_outputs = [path for path in step.iterdir() if path.name not in preserved]
    if not old_outputs:
        return
    if not resume:
        raise FileExistsError(f'Existing outputs in {step}; use --resume')
    archive = step/'attempts'/datetime.now(UTC).strftime('%Y%m%d_%H%M%S_%fZ')
    archive.mkdir(parents=True)
    for path in old_outputs:
        shutil.move(str(path), str(archive/path.name))


# ---------------------------------------------------------------------------
# Single frequency — one Slurm task, not a nested MPI job
# ---------------------------------------------------------------------------

def run_step(step, threads, precision, slurm):
    command = ['./dmrg', '-f', 'input.ain', '-p', str(precision), '<gs|c|P2>']
    if slurm:
        command = ['srun', '--exclusive', '--exact', '--nodes=1', '--ntasks=1',
                   f'--cpus-per-task={threads}', '--cpu-bind=cores'] + command
    env = dict(os.environ, OMP_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with (step/'launcher.log').open('x') as log:
        try:
            result = subprocess.run(command, cwd=step, env=env, stdout=log, stderr=subprocess.STDOUT)
            status = result.returncode
        except OSError as exc:
            log.write(f'Launcher error: {exc}\n')
            status = 1
    (step/'exit_status.txt').write_text(f'{status}\n')
    if status == 0 and not completed(step):
        # Native normal-termination marker is required for successful resumption.
        status = 1
        (step/'exit_status.txt').write_text('1\n')
    return status


# ---------------------------------------------------------------------------
# Rolling queue — refill a slot as soon as any frequency finishes
# ---------------------------------------------------------------------------

def run_queue(folder, ntasks=1, threads=1, precision=12, slurm=False, resume=False):
    if ntasks < 1 or threads < 1:
        raise ValueError('ntasks and cpus-per-task must be positive')
    if slurm and not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('--slurm must run inside a Slurm allocation')
    folder = Path(folder).resolve()
    steps = sorted(path for path in folder.glob('step_*') if path.is_dir())
    if not steps:
        raise ValueError(f'No frequency step folders in {folder}')
    expected = json.loads((folder/'manifest.json').read_text()).get('omega_steps')
    if expected is not None and {p.name for p in steps} != {f'step_{i:04d}' for i in range(expected)}:
        raise ValueError('Frequency folders do not match manifest omega_steps')
    # Prevent simultaneous batch resubmissions from writing the same frequencies.
    # Advisory lock is released by the OS even on wall-time termination. Keep
    # the lock file in place so concurrent processes always lock the same inode.
    lock = (folder/'.xas_queue.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock.close()
        raise FileExistsError('Another XAS queue is active in this folder') from exc
    try:
        pending, skipped = [], []
        for step in steps:
            if resume and completed(step):
                skipped.append(step.name)
                continue
            for name in ('input.ain', 'dmrg', 'gs.hd5'):
                if not (step/name).exists():
                    raise FileNotFoundError(step/name)
            prepare_step(step, resume)
            pending.append(step)
        failures = []
        finished = []
        with ThreadPoolExecutor(max_workers=ntasks) as pool:
            futures = {pool.submit(run_step, step, threads, precision, slurm): step for step in pending}
            for future in as_completed(futures):
                step = futures[future]
                try:
                    status = future.result()
                except Exception as exc:
                    print(f'{step.name}: {exc}', file=sys.stderr)
                    status = 1
                (failures if status else finished).append(step.name)
                print(f'{step.name}: exit_status={status}', flush=True)
        summary = dict(skipped_complete=skipped, finished=finished, failed=failures,
                       ntasks=ntasks, cpus_per_task=threads, slurm=slurm,
                       utc_end=datetime.now(UTC).isoformat())
        (folder/'queue_status.json').write_text(json.dumps(summary, indent=2)+'\n')
        return 1 if failures else 0
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--ntasks', '--n-tasks', type=int, default=1, help='maximum concurrent frequency solves')
    parser.add_argument('--cpus-per-task', type=int, default=1, help='OMP threads/Slurm CPUs per solve')
    parser.add_argument('--slurm', action='store_true', help='launch each frequency with one exclusive single-node srun task')
    parser.add_argument('--resume', action='store_true', help='skip completed frequencies and retry remaining ones, archiving their prior outputs')
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    precision = json.loads((folder/'manifest.json').read_text())['precision']
    return run_queue(folder, args.ntasks, args.cpus_per_task, precision, args.slurm, args.resume)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as exc:
        raise SystemExit(f'Error: {exc}')
