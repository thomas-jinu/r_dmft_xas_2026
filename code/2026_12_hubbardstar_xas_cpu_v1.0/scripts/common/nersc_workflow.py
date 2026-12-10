"""NERSC CPU Slurm batch generation shared by the DMFT and XAS drivers."""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

SLURM_ACCOUNT = os.environ.get('NERSC_ACCOUNT', 'm5228')
SLURM_QOS = os.environ.get('NERSC_QOS', 'regular')
SLURM_CONSTRAINT = 'cpu'

MODULE_LOADS = (
    'module load PrgEnv-gnu/8.7.0',
    'module load cray-mpich/9.1.0',
    'module load cray-libsci/26.03.0',
    'module load cray-hdf5/1.14.3.7',
)

# Perlmutter CPU node: 128 physical cores / 256 logical CPUs (2 SMT threads/core).
LOGICAL_CPUS_PER_CORE = 2
CPUS_PER_NODE = 256


def add_batch_arguments(parser, include_tasks: bool = True) -> None:
    parser.add_argument('--cluster', choices=('local', 'cluster', 'nersc'), default='local',
                        help='NERSC generates batch scripts; local/cluster launch manually')
    if include_tasks:
        parser.add_argument('--ntasks', '--n-tasks', dest='ntasks', type=int, default=1,
                            help='DMFT MPI ranks, or max concurrent XAS frequencies')
        parser.add_argument('--cpus-per-task', type=int, default=1,
                            help='Slurm logical CPUs per process (Perlmutter: 2 per core)')
        parser.add_argument('--threads-per-task', type=int, default=None,
                            help='OMP/Kokkos threads per process (NERSC default: cpus/2)')
    parser.add_argument('--nodes', type=int, default=1, help='allocated NERSC CPU nodes')
    parser.add_argument('--walltime', default='02:00:00', help='Slurm wall time HH:MM:SS')
    parser.add_argument('--account', default=SLURM_ACCOUNT, help='NERSC allocation account')
    parser.add_argument('--qos', default=SLURM_QOS, help='NERSC QoS')
    parser.add_argument('--submit', action='store_true',
                        help='submit batch script via sbatch (requires --cluster nersc)')


def resolved_threads_per_task(args) -> int:
    threads = getattr(args, 'threads_per_task', None)
    if threads is not None:
        return threads
    if getattr(args, 'cluster', None) == 'nersc':
        return max(1, args.cpus_per_task // LOGICAL_CPUS_PER_CORE)
    return args.cpus_per_task


def validate_batch_args(args) -> None:
    if args.submit and args.cluster != 'nersc':
        raise ValueError('--submit requires --cluster nersc')
    if getattr(args, 'run', False) and args.submit:
        raise ValueError('--run and --submit are mutually exclusive')

    tasks = getattr(args, 'ntasks', getattr(args, 'n_tasks', 1))
    explicit_threads = getattr(args, 'threads_per_task', None)
    threads = resolved_threads_per_task(args) if explicit_threads is None else explicit_threads

    for name, val in (('nodes', args.nodes), ('ntasks', tasks),
                      ('cpus-per-task', args.cpus_per_task), ('threads-per-task', threads)):
        if val < 1:
            raise ValueError(f'{name} must be positive')

    if threads > args.cpus_per_task:
        raise ValueError('--threads-per-task cannot exceed --cpus-per-task')

    if not re.fullmatch(r'\d{1,3}:[0-5]\d:[0-5]\d', args.walltime):
        raise ValueError('walltime must be a positive HH:MM:SS duration')
    if sum(int(part) for part in args.walltime.split(':')) == 0:
        raise ValueError('walltime must be a positive HH:MM:SS duration')

    for field in ('account', 'qos'):
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', getattr(args, field)):
            raise ValueError(f'Invalid Slurm {field}')

    if args.cluster == 'nersc':
        if args.cpus_per_task % LOGICAL_CPUS_PER_CORE != 0:
            raise ValueError('NERSC --cpus-per-task must be even (2 logical CPUs/core)')
        cores_per_task = args.cpus_per_task // LOGICAL_CPUS_PER_CORE
        if threads > cores_per_task:
            raise ValueError(f'--threads-per-task ({threads}) exceeds physical cores ({cores_per_task})')
        if tasks > args.nodes * (CPUS_PER_NODE // args.cpus_per_task):
            raise ValueError('Requested tasks/CPUs exceed Perlmutter CPU node capacity')


def render_batch_header(args, job_name: str, task_count: int) -> str:
    threads = resolved_threads_per_task(args)
    return '\n'.join([
        '#!/bin/bash',
        f'#SBATCH --account={args.account}',
        f'#SBATCH --qos={args.qos}',
        f'#SBATCH --constraint={SLURM_CONSTRAINT}',
        f'#SBATCH --nodes={args.nodes}',
        f'#SBATCH --ntasks={task_count}',
        f'#SBATCH --cpus-per-task={args.cpus_per_task}',
        f'#SBATCH --time={args.walltime}',
        f'#SBATCH --job-name={job_name}',
        '#SBATCH --output=%x-%j.out',
        '#SBATCH --error=%x-%j.err',
        '',
        'set -euo pipefail',
        *MODULE_LOADS,
        f'export OMP_NUM_THREADS={threads}',
        f'export KOKKOS_NUM_THREADS={threads}',
        'export OPENBLAS_NUM_THREADS=1',
        'export MKL_NUM_THREADS=1',
        '',
        'cd "${SLURM_SUBMIT_DIR:?Submit this script from its run directory}"',
    ])


def record_batch_metadata(run_dir, args, task_count: int, script_name: str) -> None:
    manifest = Path(run_dir) / 'manifest.json'
    if not manifest.is_file():
        return
    meta = json.loads(manifest.read_text(encoding='utf-8'))
    meta['batch'] = {
        'script': script_name,
        'nodes': args.nodes,
        'ntasks': task_count,
        'cpus_per_task': args.cpus_per_task,
        'threads_per_task': resolved_threads_per_task(args),
        'walltime': args.walltime,
        'account': args.account,
        'qos': args.qos,
        'constraint': SLURM_CONSTRAINT,
        'modules': list(MODULE_LOADS),
    }
    manifest.write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')


def write_dmft_batch_script(run_dir, args) -> Path:
    validate_batch_args(args)
    text = (
        render_batch_header(args, 'star_dmft', args.ntasks)
        + '\n\n# One MPI launch; Cincuenta schedules its independent frequencies.\n'
        + f'export SRUN_ARGS="--cpus-per-task={args.cpus_per_task} --cpu-bind=cores"\n'
        + f'exec python3 run_cincuenta.py {args.ntasks}\n'
    )
    path = Path(run_dir) / 'batch_dmft.slurm'
    path.write_text(text, encoding='utf-8')
    record_batch_metadata(run_dir, args, args.ntasks, path.name)
    return path


def write_xas_batch_script(xas_dir, args) -> Path:
    validate_batch_args(args)
    tasks = getattr(args, 'ntasks', getattr(args, 'n_tasks', 1))
    threads = resolved_threads_per_task(args)
    text = (
        render_batch_header(args, 'star_xas', tasks)
        + '\n\n# Rolling frequency queue: one exclusive one-rank srun per slot.\n'
        + f'exec python3 run_xas.py --slurm --resume --ntasks {tasks} '
        + f'--cpus-per-task {args.cpus_per_task} --threads-per-task {threads}\n'
    )
    path = Path(xas_dir) / 'batch_xas.slurm'
    path.write_text(text, encoding='utf-8')
    record_batch_metadata(xas_dir, args, tasks, path.name)
    return path


def submit_batch_script(script_path) -> None:
    resolved = Path(script_path).resolve()
    subprocess.run(['sbatch', resolved.name], cwd=resolved.parent, check=True)
