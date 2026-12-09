#!/usr/bin/env python3
"""Launch an already generated run with Garcia-compatible output names.

Copied into each run directory. Usage: python3 run_cincuenta.py RANKS
Uses srun in Slurm, otherwise MPIEXEC (default mpiexec). No job submission.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path


# ---------------------------------------------------------------------------
# Launch command and provenance
# ---------------------------------------------------------------------------

DATA_FILES = ('gimp_dmrg.txt', 'latticeG_dmrg.txt', 'gimp_dmrg_real.txt')


def collect_data(run_dir):
    """Move only final Green-function tables; leave native intermediates untouched.

    Tables from an unsuccessful solver may be partial; manifest.txt remains the
    authority for exit status. No missing table is fabricated.
    """
    data_dir = run_dir / 'data'
    data_dir.mkdir(exist_ok=True)
    for name in DATA_FILES:
        source = run_dir / name
        destination = data_dir / name
        if source.is_file():
            if destination.exists():
                raise FileExistsError(f'Refusing to overwrite {destination}')
            source.rename(destination)


def utc_now():
    return datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')


def build_command(ranks, precision, environment):
    if environment.get('SLURM_JOB_ID'):
        launcher = ['srun', f'--ntasks={ranks}']
        launcher += shlex.split(environment.get('SRUN_ARGS', ''))
    else:
        launcher = [environment.get('MPIEXEC', 'mpiexec'),
                    environment.get('MPIEXEC_NFLAG', '-n'), str(ranks)]
    return launcher + ['./cincuenta', '-f', 'input.ain', '-p', str(precision),
                       '-l', 'cincuenta.log']


def checksum(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def git_value(executable, *args):
    try:
        return subprocess.check_output(
            ['git', '-C', str(executable.parent), *args],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unavailable'


# ---------------------------------------------------------------------------
# Execution — explicit invocation only
# ---------------------------------------------------------------------------

def run(run_dir, ranks):
    run_dir = Path(run_dir).resolve()
    metadata = json.loads((run_dir / 'manifest.json').read_text())
    executable = (run_dir / 'cincuenta').resolve(strict=True)
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError(f'Not executable: {executable}')
    input_file = run_dir / 'input.ain'
    if not input_file.is_file():
        raise FileNotFoundError(input_file)

    environment = dict(os.environ)
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        environment.setdefault(key, '1')
    command = build_command(ranks, metadata['precision'], environment)

    # Exclusive creation also prevents two launchers using one run directory.
    # Never overwrite a previous run's logs or silently restart a calculation.
    if any((run_dir / name).exists() for name in (
        'manifest.txt', 'launcher.log', 'cincuenta.log', 'gimp_dmrg.txt',
        'latticeG_dmrg.txt', 'gimp_dmrg_real.txt',
    )) or any((run_dir / 'data' / name).exists() for name in DATA_FILES):
        raise FileExistsError('Run outputs already exist; generate a fresh run folder')

    with (run_dir / 'manifest.txt').open('x', encoding='utf-8') as manifest:
        fields = {
            'case': run_dir.name,
            'ranks': ranks,
            'utc_start': utc_now(),
            'hostname': socket.gethostname(),
            'repo_root': git_value(executable, 'rev-parse', '--show-toplevel'),
            'git_commit': git_value(executable, 'rev-parse', 'HEAD'),
            'git_describe': git_value(executable, 'describe', '--always', '--dirty'),
            'executable': executable,
            'command': shlex.join(command),
        }
        for key, value in fields.items():
            manifest.write(f'{key}={value}\n')
        for path in (executable, input_file):
            manifest.write(f'{checksum(path)}  {path}\n')
        for key, value in sorted(environment.items()):
            if key.startswith(('SLURM_', 'SPACK_', 'OMP_', 'MKL_', 'OPENBLAS_', 'CUDA_', 'ROCR_', 'HIP_')):
                manifest.write(f'{key}={value}\n')
        manifest.flush()

        start = time.monotonic()
        status = 1
        try:
            with (run_dir / 'launcher.log').open('x', encoding='utf-8') as log:
                # Keep the log complete: no terminal-output filtering is applied.
                with subprocess.Popen(
                    command, cwd=run_dir, env=environment,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, errors='replace',
                ) as process:
                    for line in process.stdout:
                        log.write(line)
                        log.flush()
                        print(line, end='', flush=True)
                    status = process.wait()
            collect_data(run_dir)
        except BaseException:
            status = status or 1
            raise
        finally:
            manifest.write(f'utc_end={utc_now()}\n')
            manifest.write(f'elapsed_seconds={int(time.monotonic()-start)}\n')
            manifest.write(f'exit_status={status}\n')
    return status if status >= 0 else 128 - status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ranks', type=int, help='positive MPI rank count')
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error('ranks must be positive')
    try:
        return run(Path(__file__).resolve().parent, args.ranks)
    except (OSError, ValueError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
