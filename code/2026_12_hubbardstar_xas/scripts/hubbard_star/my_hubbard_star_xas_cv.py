#!/usr/bin/env python3
"""Generate frequency-resolved CV inputs from a DMFT restart and testout.ain.

Positional order: gs_filename testout_filename omega_begin omega_step omega_steps
Example:
  python3 my_hubbard_star_xas_cv.py RUN/modelgs.hd5 RUN/testout.ain -4 0.0625 129

Creates RUN/XAS without rerunning DMFT. The supplied files must describe the same
bath/Hamiltonian. This is the local creation-operator calculation of the original
xas_cv.py, with an optional attractive final-state term -Q*n on impurity zero.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

from xas_cv import generate, load_model, parse_args as validate_cv_options
from cincuenta_config import DMRG_PRECISION
from nersc_workflow import add_batch_arguments, submit_batch, validate_batch_args
from run_xas import run_queue


# ---------------------------------------------------------------------------
# Command line — explicit restart, model and frequency grid
# ---------------------------------------------------------------------------

def parse_args_input(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('gs_filename', type=Path, help='DMFT ground-state .hd5 checkpoint; XAS is created beside it')
    parser.add_argument('testout_filename', type=Path, help='matching testout.ain containing the final bath connectors, onsite energies, interaction and particle sectors')
    parser.add_argument('omega_begin', type=float, help='first unshifted CV frequency, in model energy units')
    parser.add_argument('omega_step', type=float, help='positive frequency spacing; last frequency = begin+(steps-1)*step')
    parser.add_argument('omega_steps', type=int, help='positive number of frequency points')
    parser.add_argument('--eta', type=float, default=0.1, help='positive correction-vector broadening')
    parser.add_argument('--core-hole-potential', type=float, default=0.0,
                        help='attractive strength Q>=0: subtract Q from both impurity spin onsite energies in the final-state Hamiltonian; 0 disables it')
    parser.add_argument('--finite-loops-cv', type=int, default=25, help='number of correction-vector finite-loop entries')
    parser.add_argument('--kept-states', type=int, default=1000, help='states retained per correction-vector entry')
    parser.add_argument('--truncation-tolerance', default='1e-10,100', help='DMRG tolerance,min_states')
    parser.add_argument('--dmrg-executable', type=Path, help='DMRG++ binary, not Cincuenta; otherwise shared local/NERSC configuration')
    parser.add_argument('--ntasks', '--n-tasks', dest='n_tasks', type=int, default=1, help='maximum concurrent independent frequency solves')
    parser.add_argument('--cpus-per-task', type=int, default=1, help='OMP threads per solve')
    parser.add_argument('--run', action='store_true', help='execute the generated frequency inputs; otherwise generate only')
    add_batch_arguments(parser, include_tasks=False)
    supplied = parser.parse_args(argv)
    try:
        validate_batch_args(supplied)
    except ValueError as exc:
        parser.error(str(exc))

    # Reuse the same validated CV controls as the completed-run entry point.
    shared = [str(supplied.gs_filename.expanduser().resolve().parent)]
    for key in ('omega_begin', 'omega_step', 'omega_steps', 'eta', 'core_hole_potential',
                'finite_loops_cv', 'kept_states', 'truncation_tolerance',
                'dmrg_executable', 'n_tasks', 'cpus_per_task'):
        if getattr(supplied, key) is not None:
            shared.append('--' + key.replace('_', '-') + '=' + str(getattr(supplied, key)))
    for key in ('cluster', 'nodes', 'walltime', 'account', 'qos'):
        shared.append('--' + key + '=' + str(getattr(supplied, key)))
    if supplied.submit:
        shared.append('--submit')
    args = validate_cv_options(shared)
    args.gs_filename = supplied.gs_filename
    args.testout_filename = supplied.testout_filename
    args.run = supplied.run
    return args


# ---------------------------------------------------------------------------
# Restart-based generation — no DMFT recalculation
# ---------------------------------------------------------------------------

def main(argv=None):
    args = parse_args_input(argv)
    model, source, restart = load_model(args.testout_filename, args.gs_filename)
    # This mode accepts explicitly chosen restart files, including old runs that
    # have no manifest. It cannot certify their convergence or mutual consistency.
    folder = generate(args, source_data=(model, source, restart, None))
    print(f'Created: {folder}')
    print('Bath and model read from testout.ain; restart linked from the supplied .hd5.')
    print('DMFT convergence and checkpoint/model matching are the caller\'s responsibility.')
    if args.submit:
        submit_batch(folder/'batch_xas.slurm')
    elif args.run:
        return run_queue(folder, args.n_tasks, args.cpus_per_task, DMRG_PRECISION,
                         slurm=args.cluster == 'nersc')
    else:
        print('Inputs generated only; no DMRG++ process launched.')
        print('Submit from XAS/: sbatch batch_xas.slurm' if args.cluster == 'nersc'
              else 'Run from XAS/: python3 run_xas.py --ntasks N')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f'Error: {exc}')
