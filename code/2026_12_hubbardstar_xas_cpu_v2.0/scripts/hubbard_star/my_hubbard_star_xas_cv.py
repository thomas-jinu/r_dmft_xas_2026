#!/usr/bin/env python3
"""Generate frequency-resolved CV inputs from a DMFT restart and testout.ain.

Example:
  my_hubbard_star_xas_cv.py RUN/modelgs.hd5 RUN/testout.ain -4 0.0625 129
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cincuenta_config import (  # noqa: E402
    DEFAULT_REAL_AXIS_ETA, DMRG_PRECISION, ENERGY_CONVENTION, FULL_BANDWIDTH,
    resolve_dmrg_executable,
)
from common.nersc_workflow import (  # noqa: E402
    add_batch_arguments, resolved_threads_per_task, submit_batch_script,
    validate_batch_args, write_xas_batch_script,
)
from common.output_naming import read_physics_identity  # noqa: E402
from run_xas import run_frequency_queue  # noqa: E402

EMITTED_MODEL_KEYS = (
    'TotalNumberOfSites', 'NumberOfTerms', 'DegreesOfFreedom',
    'GeometryKind', 'GeometryOptions', 'Model', 'dir0:Connectors',
    'hubbardU', 'potentialV', 'TargetElectronsUp', 'TargetElectronsDown',
    'InfiniteLoopKeptStates',
)
REQUIRED_TESTOUT_KEYS = (*EMITTED_MODEL_KEYS, 'RestartFilename', 'SolverOptions')
CV_SOLVER_OPTIONS = ('CorrectionVectorTargeting', 'restart', 'minimizeDisk', 'twositedmrg')


def parse_cli_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('gs_filename', type=Path, help='DMFT ground-state .hd5 checkpoint')
    parser.add_argument('testout_filename', type=Path, help='matching Cincuenta testout.ain')
    parser.add_argument('omega_begin', type=float, help='first CV frequency (W = 1 units)')
    parser.add_argument('omega_step', type=float, help='positive frequency spacing')
    parser.add_argument('omega_steps', type=int, help='number of frequency points')

    parser.add_argument('--eta', type=float, default=DEFAULT_REAL_AXIS_ETA,
                        help='Lorentzian HWHM in W = 1 units (FWHM = 2*eta)')
    parser.add_argument('--core-hole-potential', type=float, default=0.0,
                        help='attractive Q >= 0 subtracted from impurity spin potentials')
    parser.add_argument('--finite-loops-cv', type=int, default=25, help='CV finite-loop entries')
    parser.add_argument('--kept-states', type=int, default=1000, help='states kept per CV loop')
    parser.add_argument('--truncation-tolerance', default='1e-10,100', help='DMRG tolerance,min_states')
    parser.add_argument('--dmrg-executable', type=Path, help='override DMRG++ binary path')
    parser.add_argument('--ntasks', '--n-tasks', dest='ntasks', type=int, default=1,
                        help='maximum concurrent frequency solves')
    parser.add_argument('--cpus-per-task', type=int, default=1,
                        help='Slurm logical CPUs per solve (Perlmutter: 2 per core)')
    parser.add_argument('--threads-per-task', type=int, default=None,
                        help='OMP/Kokkos threads per solve (NERSC default: cpus/2)')
    parser.add_argument('--run', action='store_true', help='execute frequency queue after generation')
    add_batch_arguments(parser, include_tasks=False)

    args = parser.parse_args(argv)
    try:
        validate_batch_args(args)
        args.dmrg_executable = resolve_dmrg_executable(args.cluster, args.dmrg_executable)
    except ValueError as exc:
        parser.error(str(exc))

    for field in ('eta', 'omega_step'):
        val = getattr(args, field)
        if not math.isfinite(val) or val <= 0:
            parser.error(f'{field} must be positive and finite')
    if not math.isfinite(args.core_hole_potential) or args.core_hole_potential < 0:
        parser.error('core-hole-potential must be nonnegative and finite')
    if not math.isfinite(args.omega_begin):
        parser.error('omega-begin must be finite')

    for field in ('omega_steps', 'finite_loops_cv', 'kept_states', 'ntasks', 'cpus_per_task'):
        if getattr(args, field) < 1:
            parser.error(f'{field} must be positive')

    if not re.fullmatch(r'[0-9.eE+\-]+,[1-9][0-9]*', args.truncation_tolerance):
        parser.error('truncation-tolerance must be tolerance,min_states')
    try:
        tol = float(args.truncation_tolerance.split(',')[0])
        if not 0 < tol < 1:
            raise ValueError
    except ValueError:
        parser.error('truncation tolerance must lie between 0 and 1')

    args.run_dir = args.gs_filename.expanduser().parent.resolve()
    return args


def parse_ainur_assignments(text: str) -> dict[str, str]:
    clean = '\n'.join(line.split('#', 1)[0] for line in text.splitlines())
    pattern = r'(?:^|;)\s*(?:(?:int|integer|real|string|matrix|vector)\s+)?([\w:]+)\s*=\s*([^;]+)(?=;)'
    return {m.group(1): m.group(2).strip() for m in re.finditer(pattern, clean)}


def strip_quotes(value: str) -> str:
    return value.strip().strip('"')


def load_dmft_model(testout_path, checkpoint_override=None) -> tuple[dict[str, str], str, Path]:
    resolved_testout = Path(testout_path).expanduser().resolve(strict=True)
    source_text = resolved_testout.read_text(encoding='utf-8')
    model = parse_ainur_assignments(source_text)

    for key in REQUIRED_TESTOUT_KEYS:
        if key not in model:
            raise ValueError(f'testout.ain is missing {key}')
    if strip_quotes(model['GeometryKind']) != 'star':
        raise ValueError('Expected a star geometry')
    if int(model['TotalNumberOfSites']) < 4:
        raise ValueError('Star must contain at least four sites')

    if checkpoint_override is not None:
        checkpoint = Path(checkpoint_override).expanduser().resolve(strict=True)
    else:
        checkpoint = Path(strip_quotes(model['RestartFilename']))
        if not checkpoint.is_absolute():
            checkpoint = resolved_testout.parent / checkpoint
        if checkpoint.suffix != '.hd5':
            checkpoint = Path(f'{checkpoint}.hd5')
        checkpoint = checkpoint.resolve(strict=True)

    if not checkpoint.is_file() or checkpoint.suffix != '.hd5':
        raise ValueError('Expected an existing .hd5 checkpoint file')

    return model, source_text, checkpoint


def detect_source_energy_convention(testout_path) -> dict:
    """Verify source DMFT units are W = 1; never rescale implicitly."""
    source_dir = Path(testout_path).expanduser().resolve().parent
    widths: list[float] = []

    manifest = source_dir / 'manifest.json'
    if manifest.is_file():
        saved = json.loads(manifest.read_text(encoding='utf-8')).get('energy_convention', {})
        if saved.get('full_bandwidth') is not None:
            widths.append(float(saved['full_bandwidth']))

    orig_input = source_dir / 'input.ain'
    if orig_input.is_file():
        desc = parse_ainur_assignments(orig_input.read_text(encoding='utf-8')).get('LatticeGf')
        if desc:
            parts = strip_quotes(desc).split(',')
            if len(parts) == 3 and parts[1].strip() == 'semicircular':
                widths.append(float(parts[2]))

    if any(not math.isclose(w, FULL_BANDWIDTH) for w in widths):
        raise ValueError('Source DMFT units are not W=1; refusing to reuse checkpoint.')
    if widths:
        return dict(ENERGY_CONVENTION)
    return {
        'full_bandwidth': None,
        'energy_unit': 'unverified input-model units; W=1 required',
        'note': 'Original DMFT bandwidth metadata unavailable; user must verify.',
    }


def apply_core_hole_potential(model: dict[str, str], q_potential: float) -> dict[str, str]:
    """Shift both impurity spin potentials by -Q while preserving bath sites."""
    if not math.isfinite(q_potential) or q_potential < 0:
        raise ValueError('core-hole-potential must be nonnegative and finite')

    final = dict(model)
    if q_potential == 0:
        return final

    sites = int(model['TotalNumberOfSites'])
    try:
        potentials = ast.literal_eval(model['potentialV'])
    except (SyntaxError, ValueError) as exc:
        raise ValueError('Expected an explicit numeric potentialV vector in testout.ain') from exc

    if not isinstance(potentials, list) or len(potentials) != 2 * sites:
        raise ValueError('Expected potentialV with N up-spin followed by N down-spin entries')
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in potentials):
        raise ValueError('potentialV entries must be finite real numbers')

    potentials[0] -= q_potential
    potentials[sites] -= q_potential
    final['potentialV'] = '[' + ','.join(format(v, '.17g') for v in potentials) + ']'
    return final


def render_xas_cv_input(final_model: dict[str, str], omega: float, args) -> str:
    model_block = '\n'.join(f'{key}={final_model[key]};' for key in EMITTED_MODEL_KEYS)
    cv_rows = ','.join(f'[@auto,{args.kept_states},2]' for _ in range(args.finite_loops_cv))
    existing = [opt.strip() for opt in strip_quotes(final_model['SolverOptions']).split(',') if opt.strip()]
    options = list(dict.fromkeys([*existing, *CV_SOLVER_OPTIONS]))

    return f'''##Ainur1.0

# --- Final DMFT model and bath (impurity potentials include -Q) ---
{model_block}

# --- DMRG and correction-vector settings ---
SolverOptions={','.join(options)};
Version="dmft_xas";
FiniteLoops=[{cv_rows}];
int TridiagSteps={final_model.get('TridiagSteps', '200')};
real TridiagEps={final_model.get('TridiagEps', '1e-9')};
TruncationTolerance="{args.truncation_tolerance}";
CorrectionVectorOmega={omega:.17g};
CorrectionVectorFreqType="Real";
CorrectionVectorEta={args.eta:.17g};
CorrectionVectorAlgorithm="Krylov";
CorrectionA=0;
DynamicDmrgType=0;
Orbitals=1;
GsWeight={final_model.get('GsWeight', '0.1')};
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


def generate_xas_directory(args) -> tuple[Path, dict]:
    """Create a fresh XAS/ directory with frequency-resolved inputs; never overwrite."""
    run_dir = args.run_dir.expanduser().resolve(strict=True)
    model, source_text, checkpoint = load_dmft_model(args.testout_filename, args.gs_filename)
    convention = detect_source_energy_convention(args.testout_filename)

    exe = args.dmrg_executable.expanduser().resolve(strict=True)
    if not exe.is_file() or not os.access(exe, os.X_OK):
        raise ValueError(f'Not an executable file: {exe}')

    frequencies = [args.omega_begin + i * args.omega_step for i in range(args.omega_steps)]
    if not all(math.isfinite(w) for w in frequencies):
        raise ValueError('Frequency grid overflows')

    final_model = apply_core_hole_potential(model, args.core_hole_potential)

    xas_dir = run_dir / 'XAS'
    xas_dir.mkdir(exist_ok=False)
    try:
        (xas_dir / 'data').mkdir()
        shutil.copy2(Path(__file__).with_name('run_xas.py'), xas_dir / 'run_xas.py')
        shutil.copy2(
            Path(__file__).resolve().parent.parent / 'plots/plot_xas.ipynb',
            xas_dir / 'data/plot_xas.ipynb',
        )
        (xas_dir / 'testout.ain').write_text(source_text, encoding='utf-8')
        (xas_dir / 'dmrg').symlink_to(os.path.relpath(exe, xas_dir))
        (xas_dir / 'gs.hd5').symlink_to(os.path.relpath(checkpoint, xas_dir))
        (xas_dir / 'data/omega_axis.txt').write_text(''.join(f'{w:.17g}\n' for w in frequencies), encoding='utf-8')

        num_baths, hubbard_u = read_physics_identity(xas_dir)
        metadata = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        metadata.update(
            physics={'NumberOfBathPoints': num_baths, 'HubbardU': hubbard_u},
            energy_convention=convention,
            source_converged=None,
            restart=str(checkpoint),
            source_sha256=hashlib.sha256(source_text.encode('utf-8')).hexdigest(),
            operator='<gs|c|P2>',
            precision=DMRG_PRECISION,
            status='generated_only',
            explicit_core_hole=args.core_hole_potential > 0,
            core_hole_convention='-Q*(n_up[0]+n_down[0])',
        )
        (xas_dir / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')

        for i, omega in enumerate(frequencies):
            step_dir = xas_dir / f'step_{i:04d}'
            step_dir.mkdir()
            (step_dir / 'dmrg').symlink_to('../dmrg')
            (step_dir / 'gs.hd5').symlink_to('../gs.hd5')
            (step_dir / 'input.ain').write_text(render_xas_cv_input(final_model, omega, args), encoding='utf-8')

        if args.cluster == 'nersc':
            write_xas_batch_script(xas_dir, args)
    except BaseException:
        shutil.rmtree(xas_dir)
        raise

    return xas_dir, convention


def main(argv=None) -> int:
    args = parse_cli_args(argv)
    xas_dir, convention = generate_xas_directory(args)
    print(f'Created: {xas_dir}')

    if convention['full_bandwidth'] is None:
        print('WARNING: source bandwidth unverified; confirm W=1 (no rescaling applied).')

    if args.submit:
        submit_batch_script(xas_dir / 'batch_xas.slurm')
    elif args.run:
        return run_frequency_queue(
            xas_dir, ntasks=args.ntasks, cpus_per_task=args.cpus_per_task,
            threads_per_task=resolved_threads_per_task(args),
            precision=DMRG_PRECISION, use_slurm=args.cluster == 'nersc',
        )
    else:
        cmd = 'sbatch batch_xas.slurm' if args.cluster == 'nersc' else 'python3 run_xas.py --ntasks N'
        print(f'Generated only. Run from XAS/: {cmd}')

    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f'Error: {exc}')
