#!/usr/bin/env python3
"""Launch a generated Cincuenta run with Garcia-compatible outputs.

Copied into each run directory. Usage: python3 run_cincuenta.py RANKS
Uses srun inside Slurm, otherwise MPIEXEC (default mpiexec).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if (_SCRIPT_DIR / 'output_naming.py').is_file():
    sys.path.insert(0, str(_SCRIPT_DIR))
    from output_naming import append_tag_to_path, format_output_tag  # noqa: E402
    from dmft_check import format_report, write_report  # noqa: E402
else:
    sys.path.insert(0, str(_SCRIPT_DIR.parent))
    from common.output_naming import append_tag_to_path, format_output_tag  # noqa: E402
    from post_process.dmft_check import format_report, write_report  # noqa: E402

DATA_FILES = ('gimp_dmrg.txt', 'latticeG_dmrg.txt', 'gimp_dmrg_real.txt')
EXISTING_OUTPUT_GUARDS = ('manifest.txt', 'launcher.log', 'cincuenta.log', *DATA_FILES)
TRACKED_ENV_PREFIXES = ('SLURM_', 'SPACK_', 'OMP_', 'KOKKOS_', 'MKL_', 'OPENBLAS_', 'CUDA_', 'ROCR_', 'HIP_')


def collect_data_tables(run_dir: Path) -> str:
    """Move final Green-function tables into output/ with physics + timestamp tags."""
    out_dir = run_dir / 'output'
    out_dir.mkdir(exist_ok=True)
    tag = format_output_tag(run_dir)

    sources = [run_dir / name for name in DATA_FILES if (run_dir / name).is_file()]
    if not sources:
        return tag

    moves: dict[Path, Path] = {}
    for src in sources:
        dst = append_tag_to_path(out_dir / src.name, tag)
        if (out_dir / src.name).exists() or list(out_dir.glob(f'{src.stem}_Nbaths=*{src.suffix}')):
            raise FileExistsError(f'Collected output already exists for {src.name}')
        moves[src] = dst

    for src, dst in moves.items():
        src.rename(dst)

    manifest = run_dir / 'manifest.json'
    meta = json.loads(manifest.read_text(encoding='utf-8'))
    meta['data_output_tag'] = tag
    meta['data_files'] = {src.name: str(dst.relative_to(run_dir)) for src, dst in moves.items()}
    manifest.write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    return tag


def utc_timestamp_iso() -> str:
    return datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')


def build_mpi_command(ranks: int, precision: int, env: dict[str, str]) -> list[str]:
    if env.get('SLURM_JOB_ID'):
        launcher = ['srun', f'--ntasks={ranks}', *shlex.split(env.get('SRUN_ARGS', ''))]
    else:
        launcher = [env.get('MPIEXEC', 'mpiexec'), env.get('MPIEXEC_NFLAG', '-n'), str(ranks)]
    return [*launcher, './cincuenta', '-f', 'input.ain', '-p', str(precision), '-l', 'cincuenta.log']


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def query_git_metadata(exe_path: Path, *git_args: str) -> str:
    try:
        return subprocess.check_output(
            ['git', '-C', str(exe_path.parent), *git_args],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unavailable'


def verify_full_bandwidth(input_file: Path, meta: dict) -> None:
    """Reject W != 1 inputs rather than silently mixing unit conventions."""
    match = re.search(
        r'^\s*LatticeGf\s*=\s*"?energy\s*,\s*semicircular\s*,\s*([-+0-9.eE]+)',
        input_file.read_text(encoding='utf-8'), re.MULTILINE,
    )
    if not match or not math.isclose(float(match[1]), 1.0):
        raise ValueError('Expected full bandwidth W=1; regenerate a consistent input/bath.')

    declared = meta.get('energy_convention', {}).get('full_bandwidth', 1.0)
    if not math.isclose(float(declared), 1.0):
        raise ValueError('Manifest bandwidth is not W=1; refusing inconsistent units')


def has_existing_run_outputs(run_dir: Path) -> bool:
    if any((run_dir / name).exists() for name in EXISTING_OUTPUT_GUARDS):
        return True
    for sub in ('output', 'data'):
        sub_dir = run_dir / sub
        for name in DATA_FILES:
            p = Path(name)
            if (sub_dir / name).exists() or list(sub_dir.glob(f'{p.stem}_Nbaths=*{p.suffix}')):
                return True
    return False


def launch_cincuenta_run(run_dir: Path | str, ranks: int) -> int:
    """Execute Cincuenta in run_dir, record provenance, and collect outputs."""
    folder = Path(run_dir).resolve()
    meta = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))

    exe = (folder / 'cincuenta').resolve(strict=True)
    if not exe.is_file() or not os.access(exe, os.X_OK):
        raise ValueError(f'Not executable: {exe}')

    input_file = folder / 'input.ain'
    if not input_file.is_file():
        raise FileNotFoundError(input_file)

    verify_full_bandwidth(input_file, meta)

    env = dict(os.environ)
    for var in ('OMP_NUM_THREADS', 'KOKKOS_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        env.setdefault(var, '1')

    command = build_mpi_command(ranks, meta['precision'], env)

    if has_existing_run_outputs(folder):
        raise FileExistsError('Run outputs already exist; generate a fresh run folder')

    with (folder / 'manifest.txt').open('x', encoding='utf-8') as manifest:
        header = {
            'case': folder.name,
            'ranks': ranks,
            'full_bandwidth': 1.0,
            'energy_unit': 'W',
            'utc_start': utc_timestamp_iso(),
            'hostname': socket.gethostname(),
            'repo_root': query_git_metadata(exe, 'rev-parse', '--show-toplevel'),
            'git_commit': query_git_metadata(exe, 'rev-parse', 'HEAD'),
            'git_describe': query_git_metadata(exe, 'describe', '--always', '--dirty'),
            'executable': exe,
            'command': shlex.join(command),
        }
        for key, val in header.items():
            manifest.write(f'{key}={val}\n')
        for path in (exe, input_file):
            manifest.write(f'{sha256_file(path)}  {path}\n')
        for key, val in sorted(env.items()):
            if key.startswith(TRACKED_ENV_PREFIXES):
                manifest.write(f'{key}={val}\n')
        manifest.flush()

        start = time.monotonic()
        status = 1
        tag: str | None = None
        try:
            with (folder / 'launcher.log').open('x', encoding='utf-8') as log:
                with subprocess.Popen(
                    command, cwd=folder, env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, errors='replace',
                ) as proc:
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        log.write(line)
                        log.flush()
                        print(line, end='', flush=True)
                    status = proc.wait()

            tag = collect_data_tables(folder)
        except BaseException:
            status = status or 1
            raise
        finally:
            manifest.write(f'utc_end={utc_timestamp_iso()}\n')
            manifest.write(f'elapsed_seconds={int(time.monotonic() - start)}\n')
            manifest.write(f'exit_status={status}\n')

    # Write convergence diagnostics into output/ once manifest.txt is closed.
    try:
        txt_path, json_path, report = write_report(folder, tag)
        manifest_json = folder / 'manifest.json'
        if manifest_json.is_file():
            meta = json.loads(manifest_json.read_text(encoding='utf-8'))
            meta['convergence_report'] = {
                'txt': str(txt_path.relative_to(folder)),
                'json': str(json_path.relative_to(folder)),
                'status': report['status'],
            }
            manifest_json.write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
        print('\n--- Convergence Summary ---\n' + format_report(report), end='', flush=True)
    except Exception as exc:
        print(f'Warning: failed to write convergence report: {exc}', file=sys.stderr)

    return status if status >= 0 else 128 - status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ranks', type=int, help='positive MPI rank count')
    args = parser.parse_args()
    if args.ranks < 1:
        parser.error('ranks must be positive')

    try:
        return launch_cincuenta_run(Path(__file__).resolve().parent, args.ranks)
    except (OSError, ValueError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
