#!/usr/bin/env python3
"""Generate frequency-resolved CV inputs from a DMFT restart and testout.ain.

Positional order: gs_filename testout_filename omega_begin omega_step omega_steps
Example:
  python3 my_hubbard_star_xas_cv.py RUN/modelgs.hd5 RUN/testout.ain -4 0.0625 129

Creates RUN/XAS without rerunning DMFT. The files must describe the same model.
An optional attractive term -Q*n is added on impurity zero in the final Hamiltonian.
No prompts. Execution or Slurm submission requires --run or --submit explicitly.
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
from cincuenta_config import (  # noqa: E402
    DEFAULT_REAL_AXIS_ETA, DMRG_PRECISION, ENERGY_CONVENTION, FULL_BANDWIDTH,
    dmrg_executable_for,
)
from common.nersc_workflow import (  # noqa: E402
    add_batch_arguments, submit_batch, validate_batch_args, write_xas_batch,
)
from common.output_naming import physics_values  # noqa: E402
from run_xas import run_queue  # noqa: E402


# ---------------------------------------------------------------------------
# Command line — explicit restart, model and frequency grid
# ---------------------------------------------------------------------------

def parse_args_input(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('gs_filename', type=Path, help='DMFT ground-state .hd5 checkpoint; XAS is created beside it')
    parser.add_argument('testout_filename', type=Path, help='matching testout.ain containing final hoppings, onsite energies, interaction and spin sectors')
    parser.add_argument('omega_begin', type=float, help='first unshifted CV frequency in W=1 units; no core-level energy offset')
    parser.add_argument('omega_step', type=float, help='positive frequency spacing; endpoint = begin+(steps-1)*step')
    parser.add_argument('omega_steps', type=int, help='positive number of frequency points')
    parser.add_argument('--eta', type=float, default=DEFAULT_REAL_AXIS_ETA,
                        help='positive Lorentzian HWHM in W=1 units; FWHM=2*eta')
    parser.add_argument('--core-hole-potential', type=float, default=0.0,
                        help='attractive strength Q>=0 in W=1 units: subtract Q from both impurity spin onsite energies; 0 disables it')
    parser.add_argument('--finite-loops-cv', type=int, default=25, help='number of CV finite-loop entries')
    parser.add_argument('--kept-states', type=int, default=1000, help='states retained per CV finite-loop entry')
    parser.add_argument('--truncation-tolerance', default='1e-10,100', help='DMRG tolerance,min_states')
    parser.add_argument('--dmrg-executable', type=Path, help='DMRG++ binary, not Cincuenta; otherwise shared local/NERSC configuration')
    parser.add_argument('--ntasks', '--n-tasks', dest='n_tasks', type=int, default=1, help='maximum concurrent independent frequency solves')
    parser.add_argument('--cpus-per-task', type=int, default=1, help='OMP threads / Slurm CPUs per solve')
    parser.add_argument('--run', action='store_true', help='execute frequency inputs after generation')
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
    args.run_dir = args.gs_filename.expanduser().resolve().parent
    return args


# ---------------------------------------------------------------------------
# Read the final Cincuenta model — do not reconstruct or refit the bath
# ---------------------------------------------------------------------------

def read_assignments(text):
    """Read the flat Ainur assignments emitted by Cincuenta; last duplicate wins."""
    clean = '\n'.join(line.split('#', 1)[0] for line in text.splitlines())
    values = {}
    pattern = r'(?:^|;)\s*(?:(?:int|integer|real|string|matrix|vector)\s+)?([\w:]+)\s*=\s*([^;]+)(?=;)'
    for match in re.finditer(pattern, clean):
        values[match.group(1)] = match.group(2).strip()
    return values


def unquote(value):
    return value.strip().strip('"')


def load_source(run_dir, allow_unconverged=False):
    """Optional programmatic completed-run guard, retained for regression checks."""
    manifest = (run_dir/'manifest.txt').read_text()
    statuses = re.findall(r'^exit_status=(.*)$', manifest, re.MULTILINE)
    if not statuses or statuses[-1].strip() != '0':
        raise ValueError('DMFT run has not finished successfully (manifest.txt exit_status must be 0)')
    converged = 'Converged after' in (run_dir/'cincuenta.log').read_text(errors='replace')
    if not converged and not allow_unconverged:
        raise ValueError('No DMFT convergence marker')
    model, text, restart = load_model(run_dir/'testout.ain')
    return model, text, restart, converged


def load_model(testout, checkpoint=None):
    """Read the emitted model and use an explicit checkpoint when supplied."""
    testout = Path(testout).expanduser().resolve(strict=True)
    text = testout.read_text()
    values = read_assignments(text)
    required = (
        'TotalNumberOfSites', 'NumberOfTerms', 'DegreesOfFreedom',
        'GeometryKind', 'GeometryOptions', 'Model', 'dir0:Connectors',
        'hubbardU', 'potentialV', 'TargetElectronsUp', 'TargetElectronsDown',
        'RestartFilename', 'InfiniteLoopKeptStates', 'SolverOptions',
    )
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
            restart = testout.parent/restart
        if restart.suffix != '.hd5':
            restart = Path(str(restart)+'.hd5')
        restart = restart.resolve(strict=True)
    if not restart.is_file() or restart.suffix != '.hd5':
        raise ValueError('Expected an existing .hd5 checkpoint file')
    return values, text, restart


# ---------------------------------------------------------------------------
# Final-state Hamiltonian — attractive core hole on both impurity spin sectors
# ---------------------------------------------------------------------------

def source_energy_convention(testout):
    """Check known source units; never rescale a bath/checkpoint implicitly."""
    folder = Path(testout).expanduser().resolve().parent
    bandwidths = []
    manifest = folder/'manifest.json'
    if manifest.is_file():
        saved = json.loads(manifest.read_text()).get('energy_convention', {})
        if saved.get('full_bandwidth') is not None:
            bandwidths.append(float(saved['full_bandwidth']))
    original_input = folder/'input.ain'
    if original_input.is_file():
        descriptor = read_assignments(original_input.read_text()).get('LatticeGf')
        if descriptor:
            parts = unquote(descriptor).split(',')
            if len(parts) == 3 and parts[1].strip() == 'semicircular':
                bandwidths.append(float(parts[2]))
    if any(not math.isclose(width, FULL_BANDWIDTH) for width in bandwidths):
        raise ValueError('Source DMFT units are not W=1. Do not reuse a W=2 checkpoint by relabeling or changing only its template.')
    if bandwidths:
        return dict(ENERGY_CONVENTION)
    return {'full_bandwidth': None, 'energy_unit': 'unverified input-model units; W=1 required',
            'note': 'Original DMFT bandwidth metadata unavailable; user must verify.'}


def final_state_model(model, core_hole_potential):
    """Shift both impurity spin potentials by -Q; preserve bath and source model."""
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
    if not isinstance(potentials, list) or len(potentials) != 2*sites:
        raise ValueError('Expected potentialV with N up-spin entries followed by N down-spin entries')
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in potentials):
        raise ValueError('potentialV entries must be finite real numbers')
    potentials[0] -= core_hole_potential
    potentials[sites] -= core_hole_potential
    final['potentialV'] = '['+','.join(format(value, '.17g') for value in potentials)+']'
    return final


# ---------------------------------------------------------------------------
# Correction-vector input text
# ---------------------------------------------------------------------------

def build_input(model, omega, args):
    model = final_state_model(model, args.core_hole_potential)
    model_keys = (
        'TotalNumberOfSites', 'NumberOfTerms', 'DegreesOfFreedom',
        'GeometryKind', 'GeometryOptions', 'Model', 'dir0:Connectors',
        'hubbardU', 'potentialV', 'TargetElectronsUp', 'TargetElectronsDown',
        'InfiniteLoopKeptStates',
    )
    model_text = '\n'.join(f'{key}={model[key]};' for key in model_keys)
    loops = ','.join(f'[@auto,{args.kept_states},2]' for _ in range(args.finite_loops_cv))
    options = unquote(model['SolverOptions']).split(',')
    options = list(dict.fromkeys(options+['CorrectionVectorTargeting', 'restart', 'minimizeDisk', 'twositedmrg']))
    return f'''##Ainur1.0

# --- Final DMFT model and bath (impurity potentials include -Q) ---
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
# XAS folder, restart links and frequency-resolved inputs
# ---------------------------------------------------------------------------

def generate(args, source_data=None):
    """Create a new XAS directory; never overwrite existing calculations."""
    run_dir = args.run_dir.expanduser().resolve(strict=True)
    if source_data is None:
        model, source, restart = load_model(args.testout_filename, args.gs_filename)
        source_data = (model, source, restart, None)
    model, source, restart, converged = source_data
    convention = source_energy_convention(args.testout_filename)
    executable = args.dmrg_executable.expanduser().resolve(strict=True)
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError(f'Not an executable file: {executable}')
    frequencies = [args.omega_begin+i*args.omega_step for i in range(args.omega_steps)]
    if not all(math.isfinite(w) for w in frequencies):
        raise ValueError('Frequency grid overflows')
    folder = run_dir/'XAS'
    folder.mkdir(exist_ok=False)
    try:
        (folder/'data').mkdir()
        shutil.copy2(Path(__file__).with_name('run_xas.py'), folder/'run_xas.py')
        (folder/'testout.ain').write_text(source)
        (folder/'dmrg').symlink_to(os.path.relpath(executable, folder))
        (folder/'gs.hd5').symlink_to(os.path.relpath(restart, folder))
        (folder/'data/omega_axis.txt').write_text(''.join(f'{w:.17g}\n' for w in frequencies))
        metadata = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
        nb, interaction = physics_values(folder)
        metadata.update(
            physics=dict(NumberOfBathPoints=nb, HubbardU=interaction),
            energy_convention=convention,
            source_converged=converged, restart=str(restart),
            source_sha256=hashlib.sha256(source.encode()).hexdigest(),
            operator="<gs|c|P2>", precision=DMRG_PRECISION, status='generated_only',
            explicit_core_hole=args.core_hole_potential > 0,
            core_hole_convention='-Q*(n_up[0]+n_down[0])',
        )
        (folder/'manifest.json').write_text(json.dumps(metadata, indent=2)+'\n')
        for index, omega in enumerate(frequencies):
            step = folder/f'step_{index:04d}'
            step.mkdir()
            (step/'dmrg').symlink_to('../dmrg')
            (step/'gs.hd5').symlink_to('../gs.hd5')
            (step/'input.ain').write_text(build_input(model, omega, args))
        if args.cluster == 'nersc':
            write_xas_batch(folder, args)
    except BaseException:
        shutil.rmtree(folder)
        raise
    return folder


# ---------------------------------------------------------------------------
# Main workflow — generate, run locally, or submit to NERSC
# ---------------------------------------------------------------------------

def main(argv=None):
    args = parse_args_input(argv)
    folder = generate(args)
    print(f'Created: {folder}')
    print('Bath read from testout.ain; restart linked from the supplied .hd5.')
    print('DMFT convergence and checkpoint/model matching are the caller\'s responsibility.')
    saved_units = json.loads((folder/'manifest.json').read_text())['energy_convention']
    if saved_units['full_bandwidth'] is None:
        print('WARNING: source bandwidth is unverified. Confirm the checkpoint/model uses W=1; no unit rescaling was performed.')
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
