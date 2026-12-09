"""NERSC CPU batch generation shared by the DMFT and XAS drivers."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess

# ---------------------------------------------------------------------------
# NERSC / Slurm settings — verify modules against the executable build
# ---------------------------------------------------------------------------

SLURM_ACCOUNT = os.environ.get('NERSC_ACCOUNT', 'm5228')
SLURM_QOS = os.environ.get('NERSC_QOS', 'regular')
SLURM_CONSTRAINT = 'cpu'
MODULE_LOADS = (
    'module load PrgEnv-gnu/8.7.0',
    'module load cray-mpich/9.1.0',
    'module load cray-libsci/26.03.0',
    'module load cray-hdf5/1.14.3.7',
)
# Perlmutter CPU node: 128 physical cores / 256 logical CPUs (no SMT hint set).
CPUS_PER_NODE = 256


# ---------------------------------------------------------------------------
# Shared command-line options and validation
# ---------------------------------------------------------------------------

def add_batch_arguments(parser, include_tasks=True):
    parser.add_argument('--cluster', choices=('local', 'cluster', 'nersc'), default='local',
                        help='NERSC generates batch scripts; local/cluster preserve manual launching')
    if include_tasks:
        parser.add_argument('--ntasks', '--n-tasks', dest='ntasks', type=int, default=1,
                            help='DMFT MPI ranks; for XAS, maximum concurrent single-rank frequency solves')
        parser.add_argument('--cpus-per-task', type=int, default=1, help='logical CPUs / OMP threads per process')
    parser.add_argument('--nodes', type=int, default=1, help='allocated NERSC CPU nodes')
    parser.add_argument('--walltime', default='02:00:00', help='Slurm wall time HH:MM:SS (queued work must fit or be resumed later)')
    parser.add_argument('--account', default=SLURM_ACCOUNT, help='NERSC allocation account')
    parser.add_argument('--qos', default=SLURM_QOS, help='NERSC QoS')
    parser.add_argument('--submit', action='store_true', help='generate the batch script and submit via sbatch; requires --cluster nersc')


def validate_batch_args(args):
    if args.submit and args.cluster != 'nersc':
        raise ValueError('--submit requires --cluster nersc')
    if getattr(args, 'run', False) and args.submit:
        raise ValueError('--run and --submit are mutually exclusive')
    tasks = getattr(args, 'ntasks', getattr(args, 'n_tasks', 1))
    for name, value in (('nodes', args.nodes), ('ntasks', tasks), ('cpus-per-task', args.cpus_per_task)):
        if value < 1:
            raise ValueError(f'{name} must be positive')
    if not re.fullmatch(r'\d{1,3}:[0-5]\d:[0-5]\d', args.walltime) or args.walltime == '00:00:00':
        raise ValueError('walltime must be a positive HH:MM:SS duration')
    for key in ('account', 'qos'):
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', getattr(args, key)):
            raise ValueError(f'Invalid Slurm {key}')
    if args.cluster == 'nersc':
        slots_per_node = CPUS_PER_NODE // args.cpus_per_task
        if tasks > args.nodes * slots_per_node:
            raise ValueError('Requested tasks/CPUs do not fit the specified Perlmutter CPU nodes')


# ---------------------------------------------------------------------------
# Batch scripts — one allocation, one orchestration process
# ---------------------------------------------------------------------------

def batch_header(args, job_name, tasks):
    return '\n'.join((
        '#!/bin/bash',
        f'#SBATCH --account={args.account}',
        f'#SBATCH --qos={args.qos}',
        f'#SBATCH --constraint={SLURM_CONSTRAINT}',
        f'#SBATCH --nodes={args.nodes}',
        f'#SBATCH --ntasks={tasks}',
        f'#SBATCH --cpus-per-task={args.cpus_per_task}',
        f'#SBATCH --time={args.walltime}',
        f'#SBATCH --job-name={job_name}',
        '#SBATCH --output=%x-%j.out',
        '#SBATCH --error=%x-%j.err',
        '', 'set -euo pipefail',
        '\n'.join(MODULE_LOADS),
        f'export OMP_NUM_THREADS={args.cpus_per_task}',
        'export OPENBLAS_NUM_THREADS=1',
        'export MKL_NUM_THREADS=1',
        '', '# Run relative to the submitted script directory, not the login cwd.',
        'cd "${SLURM_SUBMIT_DIR:?Submit this script from its run directory}"',
    ))


def save_batch_metadata(folder, args, tasks, filename):
    manifest = Path(folder)/'manifest.json'
    if manifest.is_file():
        metadata = json.loads(manifest.read_text())
        metadata['batch'] = dict(script=filename, nodes=args.nodes, ntasks=tasks,
                                 cpus_per_task=args.cpus_per_task, walltime=args.walltime,
                                 account=args.account, qos=args.qos,
                                 constraint=SLURM_CONSTRAINT, modules=list(MODULE_LOADS))
        manifest.write_text(json.dumps(metadata, indent=2)+'\n')


def write_dmft_batch(run_dir, args):
    validate_batch_args(args)
    text = batch_header(args, 'star_dmft', args.ntasks)
    text += '\n\n# One MPI launch; Cincuenta schedules its independent frequencies.\n'
    text += f'export SRUN_ARGS="--cpus-per-task={args.cpus_per_task} --cpu-bind=cores"\n'
    text += f'exec python3 run_cincuenta.py {args.ntasks}\n'
    path = Path(run_dir)/'batch_dmft.slurm'
    path.write_text(text)
    save_batch_metadata(run_dir, args, args.ntasks, path.name)
    return path


def write_xas_batch(folder, args):
    validate_batch_args(args)
    text = batch_header(args, 'star_xas', args.n_tasks)
    text += '\n\n# Rolling frequency queue: one exclusive one-rank srun per slot.\n'
    text += (f'exec python3 run_xas.py --slurm --resume --ntasks {args.n_tasks} '
             f'--cpus-per-task {args.cpus_per_task}\n')
    path = Path(folder)/'batch_xas.slurm'
    path.write_text(text)
    save_batch_metadata(folder, args, args.n_tasks, path.name)
    return path


def submit_batch(path):
    """Submit from the run directory so SLURM_SUBMIT_DIR is unambiguous."""
    path = Path(path).resolve()
    subprocess.run(['sbatch', path.name], cwd=path.parent, check=True)
