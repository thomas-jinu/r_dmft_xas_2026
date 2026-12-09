#!/usr/bin/env python3
"""Set up local creation-operator CV calculations from a completed DMFT run.

Adapts cincuenta_runs/xas_cv.py, but obtains the model and bath from testout.ain.
An optional attractive core-hole term -Q*n is added on impurity site zero.
Frequencies are unshifted solver frequencies, not calibrated photon energies. Generation only unless --run.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cincuenta_config import DMRG_EXECUTABLE, DMRG_PRECISION, dmrg_executable_for  # noqa: E402
from nersc_workflow import (  # noqa: E402
    add_batch_arguments, submit_batch, validate_batch_args, write_xas_batch,
)
from run_xas import run_queue  # noqa: E402
from output_naming import physics_values  # noqa: E402


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('run_dir', type=Path, help='completed Cincuenta run containing testout.ain and the GS checkpoint')
    parser.add_argument('--eta', type=float, default=0.1, help='positive real-axis CV broadening, in model energy units')
    parser.add_argument('--core-hole-potential', type=float, default=0.0,
                        help='nonnegative attractive strength Q: add -Q*(n_up+n_down) on impurity 0 in the final-state Hamiltonian; 0 disables it')
    parser.add_argument('--omega-begin', type=float, default=-4., help='first unshifted CV frequency')
    parser.add_argument('--omega-step', type=float, default=0.0625, help='positive frequency spacing')
    parser.add_argument('--omega-steps', type=int, default=129, help='number of frequency points')
    parser.add_argument('--finite-loops-cv', type=int, default=25, help='number of CV finite-loop entries')
    parser.add_argument('--kept-states', type=int, default=1000, help='states retained per CV finite-loop entry')
    parser.add_argument('--truncation-tolerance', default='1e-10,100', help='DMRG tolerance,min_states')
    parser.add_argument('--dmrg-executable', type=Path, help='DMRG++ binary; otherwise shared local/NERSC configuration')
    parser.add_argument('--ntasks', '--n-tasks', dest='n_tasks', type=int, default=1, help='concurrent independent frequency solves')
    parser.add_argument('--cpus-per-task', type=int, default=1, help='OMP threads per frequency solve')
    parser.add_argument('--allow-unconverged', action='store_true', help='allow a successfully finished DMFT run without a convergence marker; never allows failed/running jobs')
    parser.add_argument('--run', action='store_true', help='explicitly run DMRG++ after generating XAS inputs')
    add_batch_arguments(parser, include_tasks=False)
    args = parser.parse_args(argv)
    try:
        validate_batch_args(args)
        args.dmrg_executable = dmrg_executable_for(args.cluster, args.dmrg_executable)
    except ValueError as exc:
        parser.error(str(exc))
    for key in ('eta', 'omega_step'):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            parser.error(f'{key} must be positive and finite')
    if not math.isfinite(args.core_hole_potential) or args.core_hole_potential < 0:
        parser.error('core-hole-potential must be nonnegative and finite')
    if not math.isfinite(args.omega_begin):
        parser.error('omega-begin must be finite')
    for key in ('omega_steps', 'finite_loops_cv', 'kept_states', 'n_tasks', 'cpus_per_task'):
        if getattr(args, key) < 1:
            parser.error(f'{key} must be positive')
    if not re.fullmatch(r'[0-9.eE+\-]+,[1-9][0-9]*', args.truncation_tolerance):
        parser.error('truncation-tolerance must be tolerance,min_states')
    try:
        tolerance = float(args.truncation_tolerance.split(',')[0])
        if not 0 < tolerance < 1:
            raise ValueError()
    except ValueError:
        parser.error('truncation tolerance must lie between zero and one')
    return args


# ---------------------------------------------------------------------------
# Read the final Cincuenta model — do not reconstruct or refit the bath
# ---------------------------------------------------------------------------

def read_assignments(text):
    """Read the flat Ainur assignments emitted by Cincuenta; last duplicate wins."""
    clean = '\n'.join(line.split('#', 1)[0] for line in text.splitlines())
    values = {}
    for match in re.finditer(r'(?:^|;)\s*(?:(?:int|integer|real|string|matrix|vector)\s+)?([\w:]+)\s*=\s*([^;]+)(?=;)', clean):
        values[match.group(1)] = match.group(2).strip()
    return values


def unquote(value):
    return value.strip().strip('"')


def load_source(run_dir, allow_unconverged=False):
    manifest = (run_dir / 'manifest.txt').read_text()
    statuses = re.findall(r'^exit_status=(.*)$', manifest, re.MULTILINE)
    if not statuses or statuses[-1].strip() != '0':
        raise ValueError('DMFT run has not finished successfully (manifest.txt exit_status must be 0)')
    log = (run_dir / 'cincuenta.log').read_text(errors='replace')
    converged = 'Converged after' in log
    if not converged and not allow_unconverged:
        raise ValueError('No DMFT convergence marker; inspect the run or explicitly use --allow-unconverged')
    values, text, restart = load_model(run_dir / 'testout.ain')
    return values, text, restart, converged


def load_model(testout, checkpoint=None):
    """Read the emitted model and use an explicit checkpoint when supplied."""
    testout = Path(testout).expanduser().resolve(strict=True)
    text = testout.read_text()
    values = read_assignments(text)
    required = ('TotalNumberOfSites', 'NumberOfTerms', 'DegreesOfFreedom',
                'GeometryKind', 'GeometryOptions', 'Model', 'dir0:Connectors',
                'hubbardU', 'potentialV', 'TargetElectronsUp', 'TargetElectronsDown',
                'RestartFilename', 'InfiniteLoopKeptStates', 'SolverOptions')
    for key in required:
        if key not in values:
            raise ValueError(f'testout.ain is missing {key}')
    if unquote(values['GeometryKind']) != 'star':
        raise ValueError('Expected a star geometry')
    if int(values['TotalNumberOfSites']) < 4:
        raise ValueError('Star must contain at least four sites')
    if checkpoint is not None:
        restart = Path(checkpoint).expanduser().resolve(strict=True)
    else:
        restart = Path(unquote(values['RestartFilename']))
        if not restart.is_absolute():
            restart = testout.parent / restart
        if restart.suffix != '.hd5':
            restart = Path(str(restart) + '.hd5')
        restart = restart.resolve(strict=True)
    if not restart.is_file() or restart.suffix != '.hd5':
        raise ValueError('Expected an existing .hd5 checkpoint file')
    return values, text, restart


# ---------------------------------------------------------------------------
# Correction-vector input — same operator construction as the supplied script
# ---------------------------------------------------------------------------

def final_state_model(model, core_hole_potential):
    """Shift both impurity spin potentials by -Q, leaving bath and source intact."""
    if not math.isfinite(core_hole_potential) or core_hole_potential < 0:
        raise ValueError('core-hole-potential must be nonnegative and finite')
    final = dict(model)
    if core_hole_potential == 0:
        return final
    sites = int(model['TotalNumberOfSites'])
    try:
        potentials = ast.literal_eval(model['potentialV'])
    except (SyntaxError, ValueError) as exc:
        raise ValueError('Expected an explicit numeric potentialV vector from testout.ain') from exc
    if not isinstance(potentials, list) or len(potentials) != 2 * sites:
        raise ValueError('Expected potentialV with N up-spin entries followed by N down-spin entries')
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in potentials):
        raise ValueError('potentialV entries must be finite real numbers')
    potentials[0] -= core_hole_potential
    potentials[sites] -= core_hole_potential
    final['potentialV'] = '[' + ','.join(format(value, '.17g') for value in potentials) + ']'
    return final


def build_input(model, omega, args):
    model = final_state_model(model, args.core_hole_potential)
    model_keys = ('TotalNumberOfSites', 'NumberOfTerms', 'DegreesOfFreedom',
                  'GeometryKind', 'GeometryOptions', 'Model', 'dir0:Connectors',
                  'hubbardU', 'potentialV', 'TargetElectronsUp', 'TargetElectronsDown',
                  'InfiniteLoopKeptStates')
    model_text = '\n'.join(f'{key}={model[key]};' for key in model_keys)
    loops = ','.join(f'[@auto,{args.kept_states},2]' for _ in range(args.finite_loops_cv))
    # Preserve source options (including geometryallinsystem/BatchedGemm) once.
    options = unquote(model['SolverOptions']).split(',')
    options = list(dict.fromkeys(options + ['CorrectionVectorTargeting', 'restart', 'minimizeDisk', 'twositedmrg']))
    return f'''##Ainur1.0

# --- Final DMFT model and bath (verbatim assignment values) ---
{model_text}

# --- DMRG and correction-vector settings ---
SolverOptions={','.join(options)};
Version="dmft_xas";
FiniteLoops=[{loops}];
int TridiagSteps={model.get('TridiagSteps', '200')};
real TridiagEps={model.get('TridiagEps', '1e-9')};
TruncationTolerance="{args.truncation_tolerance}";
CorrectionVectorOmega={omega:.17g};
CorrectionVectorFreqType="Real";
CorrectionVectorEta={args.eta:.17g};
CorrectionVectorAlgorithm="Krylov";
CorrectionA=0;
DynamicDmrgType=0;
Orbitals=1;
GsWeight={model.get('GsWeight', '0.1')};
OutputFile="xas_apply";
RestartFilename="gs";

# --- Local creation operator on impurity site 0 ---
TSPProductOrSum="product";
TSPSites=[1,0];
TSPLoops=[1,1];
string TSPOp0:TSPOperator="expression";
string TSPOp0:OperatorExpression="identity";
string TSPOp1:TSPOperator="expression";
string TSPOp1:OperatorExpression="c'";
'''


# ---------------------------------------------------------------------------
# XAS folder and optional independent frequency execution
# ---------------------------------------------------------------------------

def generate(args, source_data=None):
    """Generate once. Explicit restart mode need not have a Garcia manifest."""
    run_dir = args.run_dir.expanduser().resolve(strict=True)
    if source_data is None:
        source_data = load_source(run_dir, args.allow_unconverged)
    model, source, restart, converged = source_data
    executable = args.dmrg_executable.expanduser().resolve(strict=True)
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError(f'Not an executable file: {executable}')
    frequencies = [args.omega_begin + i * args.omega_step for i in range(args.omega_steps)]
    if not all(math.isfinite(w) for w in frequencies):
        raise ValueError('Frequency grid overflows')
    folder = run_dir / 'XAS'
    folder.mkdir(exist_ok=False)
    try:
        (folder / 'data').mkdir()
        shutil.copy2(Path(__file__).with_name('run_xas.py'), folder/'run_xas.py')
        (folder / 'testout.ain').write_text(source)
        (folder / 'dmrg').symlink_to(os.path.relpath(executable, folder))
        (folder / 'gs.hd5').symlink_to(os.path.relpath(restart, folder))
        (folder / 'data/omega_axis.txt').write_text(''.join(f'{w:.17g}\n' for w in frequencies))
        metadata = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
        nb, interaction = physics_values(folder)
        metadata.update(physics=dict(NumberOfBathPoints=nb, HubbardU=interaction),
                        source_converged=converged, restart=str(restart),
                        source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                        operator="<gs|c|P2>", precision=DMRG_PRECISION,
                        status='generated_only',
                        explicit_core_hole=args.core_hole_potential > 0,
                        core_hole_convention='-Q*(n_up[0]+n_down[0])')
        (folder / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
        for index, omega in enumerate(frequencies):
            step = folder / f'step_{index:04d}'
            step.mkdir()
            (step / 'dmrg').symlink_to('../dmrg')
            (step / 'gs.hd5').symlink_to('../gs.hd5')
            (step / 'input.ain').write_text(build_input(model, omega, args))
        if args.cluster == 'nersc':
            write_xas_batch(folder, args)
    except BaseException:
        shutil.rmtree(folder)
        raise
    return folder


def main():
    args = parse_args()
    folder = generate(args)
    print(f'Created: {folder}')
    if args.submit:
        submit_batch(folder/'batch_xas.slurm')
    elif args.run:
        return run_queue(folder, args.n_tasks, args.cpus_per_task, DMRG_PRECISION,
                         slurm=args.cluster == 'nersc')
    else:
        print('Inputs only; no solver was launched.')
        print('NERSC: sbatch batch_xas.slurm' if args.cluster == 'nersc'
              else 'Run from XAS/: python3 run_xas.py --ntasks N')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f'Error: {exc}')
