#!/usr/bin/env python3
"""Run an existing XAS frequency queue locally or inside one Slurm allocation.

Copied into XAS/ at generation. --ntasks limits concurrent frequencies (not MPI
ranks per frequency). --resume skips completed steps and archives prior outputs.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

PRESERVED_ENTRIES = frozenset({'input.ain', 'dmrg', 'gs.hd5', 'attempts'})
REQUIRED_FILES = ('input.ain', 'dmrg', 'gs.hd5')
COMPLETION_MARKER = 'Turning off the engine'


def is_step_completed(step_dir: Path) -> bool:
    status_file = step_dir / 'exit_status.txt'
    if not status_file.exists() or status_file.read_text(encoding='utf-8').strip() != '0':
        return False
    return any(
        COMPLETION_MARKER in p.read_text(encoding='utf-8', errors='replace')
        for p in (step_dir / 'runForinput.cout', step_dir / 'launcher.log')
        if p.is_file()
    )


def prepare_step_directory(step_dir: Path, resume: bool) -> None:
    stale = [p for p in step_dir.iterdir() if p.name not in PRESERVED_ENTRIES]
    if not stale:
        return
    if not resume:
        raise FileExistsError(f'Existing outputs in {step_dir}; use --resume')

    archive = step_dir / 'attempts' / datetime.now(UTC).strftime('%Y%m%d_%H%M%S_%fZ')
    archive.mkdir(parents=True)
    for entry in stale:
        shutil.move(str(entry), str(archive / entry.name))


def execute_frequency_step(step_dir: Path, cpus: int, threads: int, precision: int, use_slurm: bool) -> int:
    command = ['./dmrg', '-f', 'input.ain', '-p', str(precision), '<gs|c|P2>']
    if use_slurm:
        command = [
            'srun', '--exclusive', '--exact', '--nodes=1', '--ntasks=1',
            f'--cpus-per-task={cpus}', '--cpu-bind=cores', *command,
        ]

    env = dict(
        os.environ,
        OMP_NUM_THREADS=str(threads),
        KOKKOS_NUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',
    )

    with (step_dir / 'launcher.log').open('x', encoding='utf-8') as log:
        try:
            status = subprocess.run(command, cwd=step_dir, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        except OSError as exc:
            log.write(f'Launcher error: {exc}\n')
            status = 1

    status_file = step_dir / 'exit_status.txt'
    status_file.write_text(f'{status}\n', encoding='utf-8')
    if status == 0 and not is_step_completed(step_dir):
        status = 1
        status_file.write_text('1\n', encoding='utf-8')
    return status


def run_frequency_queue(
    xas_dir: Path | str,
    ntasks: int = 1,
    cpus_per_task: int = 1,
    threads_per_task: int | None = None,
    precision: int = 12,
    use_slurm: bool = False,
    resume: bool = False,
) -> int:
    """Schedule up to ntasks concurrent single-frequency DMRG++ solves."""
    threads = cpus_per_task if threads_per_task is None else threads_per_task
    if ntasks < 1 or cpus_per_task < 1 or threads < 1:
        raise ValueError('ntasks, cpus-per-task, and threads-per-task must be positive')
    if threads > cpus_per_task:
        raise ValueError('--threads-per-task cannot exceed --cpus-per-task')
    if use_slurm and not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('--slurm must run inside a Slurm allocation')

    folder = Path(xas_dir).resolve()
    step_dirs = sorted(p for p in folder.glob('step_*') if p.is_dir())
    if not step_dirs:
        raise ValueError(f'No frequency step folders in {folder}')

    expected = json.loads((folder / 'manifest.json').read_text(encoding='utf-8')).get('omega_steps')
    if expected is not None and {p.name for p in step_dirs} != {f'step_{i:04d}' for i in range(expected)}:
        raise ValueError('Frequency folders do not match manifest omega_steps')

    # Advisory lock prevents simultaneous resubmissions from colliding on steps.
    lock = (folder / '.xas_queue.lock').open('a', encoding='utf-8')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock.close()
        raise FileExistsError('Another XAS queue is active in this folder') from exc

    try:
        pending, skipped = [], []
        for step_dir in step_dirs:
            if resume and is_step_completed(step_dir):
                skipped.append(step_dir.name)
                continue
            for name in REQUIRED_FILES:
                if not (step_dir / name).exists():
                    raise FileNotFoundError(step_dir / name)
            prepare_step_directory(step_dir, resume)
            pending.append(step_dir)

        finished, failed = [], []
        with ThreadPoolExecutor(max_workers=ntasks) as pool:
            futures = {
                pool.submit(execute_frequency_step, step_dir, cpus_per_task, threads, precision, use_slurm): step_dir
                for step_dir in pending
            }
            for future in as_completed(futures):
                step_dir = futures[future]
                try:
                    status = future.result()
                except Exception as exc:
                    print(f'{step_dir.name}: {exc}', file=sys.stderr)
                    status = 1
                (failed if status else finished).append(step_dir.name)
                print(f'{step_dir.name}: exit_status={status}', flush=True)

        summary = {
            'skipped_complete': skipped,
            'finished': finished,
            'failed': failed,
            'ntasks': ntasks,
            'cpus_per_task': cpus_per_task,
            'threads_per_task': threads,
            'slurm': use_slurm,
            'utc_end': datetime.now(UTC).isoformat(),
        }
        (folder / 'queue_status.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        return 1 if failed else 0
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--ntasks', '--n-tasks', dest='ntasks', type=int, default=1,
                        help='maximum concurrent frequency solves')
    parser.add_argument('--cpus-per-task', type=int, default=1,
                        help='Slurm logical CPUs per solve (Perlmutter: 2 per core)')
    parser.add_argument('--threads-per-task', type=int, default=None,
                        help='OMP/Kokkos threads per solve (defaults to --cpus-per-task)')
    parser.add_argument('--slurm', action='store_true',
                        help='launch each frequency with an exclusive single-node srun')
    parser.add_argument('--resume', action='store_true',
                        help='skip completed frequencies and retry remaining ones')
    args = parser.parse_args()

    folder = Path(__file__).resolve().parent
    precision = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))['precision']
    return run_frequency_queue(
        folder, ntasks=args.ntasks, cpus_per_task=args.cpus_per_task,
        threads_per_task=args.threads_per_task, precision=precision,
        use_slurm=args.slurm, resume=args.resume,
    )


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as exc:
        raise SystemExit(f'Error: {exc}')
