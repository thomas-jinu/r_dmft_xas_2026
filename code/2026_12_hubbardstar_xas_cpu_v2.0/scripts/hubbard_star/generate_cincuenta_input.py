#!/usr/bin/env python3
"""Generate a centered, half-filled Cincuenta star-DMFT input from CLI values.

Example:
  generate_cincuenta_input.py 3,11,31 1.25 --matsubaras 64 --cv-kept-states 300
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cincuenta_config import (  # noqa: E402
    DEFAULT_REAL_AXIS_ETA, FULL_BANDWIDTH, RUNS_DIR, create_run_directory,
)
from common.nersc_workflow import (  # noqa: E402
    add_batch_arguments, submit_batch_script, validate_batch_args, write_dmft_batch_script,
)


def default_parameters(num_baths: int = 11, hubbard_u: float = 1.25) -> dict:
    """Editable defaults; changing Nb never selects solver presets."""
    if type(num_baths) is not int or num_baths < 3 or num_baths % 2 == 0:
        raise ValueError('NumberOfBathPoints must be an odd integer >= 3')

    return {
        # Model and DMFT self-consistency.
        'NumberOfBathPoints': num_baths,
        'HubbardU': hubbard_u,
        'FicticiousBeta': 128.0,
        'Matsubaras': 128,
        'DmftNumberOfIterations': 15,
        'DmftTolerance': 1e-6,

        # Ground-state and correction-vector sweeps.
        'InfiniteLoopKeptStates': 300,
        'GsSweeps': 3,
        'GsKeptStates': 300,
        'CvSweeps': 5,
        'CvKeptStates': 300,

        # Bath fitting.
        'MinParamsDelta': 0.01,
        'MinParamsMaxIter': 10000,
        'MinParamsDelta2': 0.01,
        'MinParamsTolerance': 1e-6,
        'MinParamsVerbose': 0,

        # Real-axis grid and Lanczos solver.
        'OmegaBegin': -2.0,
        'OmegaTotal': 257,
        'OmegaStep': 0.015625,
        'OmegaDelta': DEFAULT_REAL_AXIS_ETA,
        'TridiagSteps': 300,
        'TridiagEps': 1e-9,
        'TruncationTolerance': '1e-10,100',
        'CorrectionVectorEta': 0.0,
        'GsWeight': 0.1,
        'BathEnergyMax': FULL_BANDWIDTH / 2,
    }


def validate_parameters(params: dict) -> None:
    """Reject unsupported physics, unsafe strings, and out-of-range values."""
    schema = default_parameters()
    if set(params) != set(schema):
        raise ValueError('Parameter keys do not match the supported schema')

    for key, default_val in schema.items():
        val = params[key]
        if isinstance(default_val, int):
            min_val = 0 if key == 'MinParamsVerbose' else 1
            if type(val) is not int or val < min_val:
                raise ValueError(f'{key} must be an integer >= {min_val}')
        elif isinstance(default_val, float):
            if isinstance(val, bool) or not isinstance(val, (float, int)) or not math.isfinite(val):
                raise ValueError(f'{key} must be finite')
            if key in {'HubbardU', 'CorrectionVectorEta'}:
                if val < 0:
                    raise ValueError(f'{key} must be nonnegative')
            elif key == 'GsWeight':
                if not 0 < val < 1:
                    raise ValueError('GsWeight must lie strictly between 0 and 1')
            elif key != 'OmegaBegin' and val <= 0:
                raise ValueError(f'{key} must be positive')

    num_baths = params['NumberOfBathPoints']
    if num_baths < 3 or num_baths % 2 == 0:
        raise ValueError('NumberOfBathPoints must be odd and >= 3')

    trunc = params['TruncationTolerance']
    if not isinstance(trunc, str) or not re.fullmatch(r'[0-9.eE+\-]+,[1-9][0-9]*', trunc):
        raise ValueError('TruncationTolerance must have the form tolerance,min_states')
    try:
        tol = float(trunc.split(',')[0])
    except ValueError as exc:
        raise ValueError('TruncationTolerance tolerance must be a valid float') from exc
    if not math.isfinite(tol) or not 0 < tol < 1:
        raise ValueError('TruncationTolerance tolerance must lie between 0 and 1')

    if params['OmegaTotal'] < 2:
        raise ValueError('OmegaTotal must be >= 2')


def validate_fitting_parameters(params: dict) -> None:
    """Enforce Matsubara-fit and real-grid hygiene rules to prevent bath collapse.

    Checks:
      1. 3 * Nb <= FicticiousBeta <= 20 * Nb (too large collapses sum(V^2) via 1/w_n weight;
         too small under-resolves low-energy bath poles).
      2. omega_max = (2 * Matsubaras - 1) * pi / beta >= max(3*W, U + 2*W).
      3. OmegaStep <= OmegaDelta (at least one grid point per HWHM).
    """
    nb = params['NumberOfBathPoints']
    beta = float(params['FicticiousBeta'])
    matsubaras = params['Matsubaras']
    u_val = float(params['HubbardU'])

    beta_min, beta_max = 3.0 * nb, 20.0 * nb
    if beta < beta_min or beta > beta_max:
        raise ValueError(
            f'FicticiousBeta={beta:g} is outside the recommended range '
            f'[{beta_min:g}, {beta_max:g}] for Nb={nb} (sweet spot ~{6*nb}..{10*nb}; '
            f'too large collapses sum(V^2) in Cincuenta\'s 1/w_n fit). '
            'Adjust --ficticious-beta or pass --allow-unrecommended-fit.'
        )

    omega_max = (2 * matsubaras - 1) * math.pi / beta
    min_omega_max = max(3.0 * FULL_BANDWIDTH, u_val + 2.0 * FULL_BANDWIDTH)
    if omega_max < min_omega_max:
        min_m = math.ceil((min_omega_max * beta / math.pi + 1.0) / 2.0)
        raise ValueError(
            f'Matsubaras={matsubaras} with FicticiousBeta={beta:g} only reaches '
            f'omega_max={omega_max:.2f} < {min_omega_max:.2f} (need >= max(3W, U+2W)). '
            f'Use --matsubaras >= {min_m} or pass --allow-unrecommended-fit.'
        )

    if float(params['OmegaStep']) > float(params['OmegaDelta']):
        raise ValueError(
            f"OmegaStep={params['OmegaStep']:g} exceeds OmegaDelta={params['OmegaDelta']:g}; "
            'narrow peaks can fall between grid points. '
            'Lower --omega-step or pass --allow-unrecommended-fit.'
        )


def build_initial_bath_vector(
    num_baths: int,
    energy_max: float = FULL_BANDWIDTH / 2,
    spacing: str = 'linear',
) -> list[float]:
    """Independent V (zero-site V last), then positive energies; expanded sum(V^2) = 1/16."""
    if type(num_baths) is not int or num_baths < 3 or num_baths % 2 == 0:
        raise ValueError('Bath count must be odd and >= 3')
    if not math.isfinite(energy_max) or energy_max <= 0:
        raise ValueError('Maximum bath energy must be positive and finite')
    if spacing not in ('linear', 'quadratic'):
        raise ValueError("bath spacing must be 'linear' or 'quadratic'")

    half = (num_baths - 1) // 2
    if spacing == 'linear' or half == 1:
        v = FULL_BANDWIDTH / (4 * math.sqrt(num_baths))
        energies = [energy_max * (i / half) for i in range(1, half + 1)]
        return [v] * (half + 1) + energies

    # Quadratic spacing clusters poles near omega = 0; Bethe-weight V_i so
    # the initial hybridization approximates the semicircular DOS (sum V^2 = 1/16).
    energies = [energy_max * ((i / half) ** 2) for i in range(1, half + 1)]
    grid = [0.0, *energies]
    weights = []
    for idx in range(half + 1):
        if idx == 0:
            width = grid[1]
        elif idx < half:
            width = 0.5 * (grid[idx + 1] - grid[idx - 1])
        else:
            width = 0.5 * (grid[idx] - grid[idx - 1])
        dos = math.sqrt(max(0.05, 1.0 - (grid[idx] / energy_max) ** 2))
        weights.append(width * dos)

    target_sum = (FULL_BANDWIDTH / 4) ** 2
    total_weight = weights[0] + 2.0 * sum(weights[1:])
    v_zero = math.sqrt(target_sum * weights[0] / total_weight)
    v_pos = [math.sqrt(target_sum * w / total_weight) for w in weights[1:]]
    return [*v_pos, v_zero, *energies]


def load_init_bath_from(source_path: Path, expected_baths: int) -> tuple[list[float], Path]:
    """Extract a particle-hole-symmetric InitBathVector from a prior testout.ain."""
    resolved = Path(source_path).expanduser().resolve(strict=True)
    testout = resolved / 'testout.ain' if resolved.is_dir() else resolved
    if not testout.is_file():
        raise FileNotFoundError(f'No testout.ain found at {testout}')

    # Reject known W != 1 source runs rather than silently mixing unit conventions.
    source_dir = testout.parent
    manifest = source_dir / 'manifest.json'
    if manifest.is_file():
        saved_w = json.loads(manifest.read_text(encoding='utf-8')).get('energy_convention', {}).get('full_bandwidth')
        if saved_w is not None and not math.isclose(float(saved_w), FULL_BANDWIDTH):
            raise ValueError('Source run bandwidth is not W=1; refusing to import bath')

    orig_input = source_dir / 'input.ain'
    if orig_input.is_file():
        match = re.search(
            r'^\s*LatticeGf\s*=\s*"?energy\s*,\s*semicircular\s*,\s*([-+0-9.eE]+)',
            orig_input.read_text(encoding='utf-8'), re.MULTILINE,
        )
        if match and not math.isclose(float(match[1]), FULL_BANDWIDTH):
            raise ValueError('Source input.ain bandwidth is not W=1; refusing to import bath')

    clean = '\n'.join(line.split('#', 1)[0] for line in testout.read_text(encoding='utf-8').splitlines())
    pattern = r'(?:^|;)\s*(?:(?:int|integer|real|string|matrix|vector)\s+)?([\w:]+)\s*=\s*([^;]+)(?=;)'
    values = {m.group(1): m.group(2).strip() for m in re.finditer(pattern, clean)}

    for key in ('TotalNumberOfSites', 'dir0:Connectors', 'potentialV'):
        if key not in values:
            raise ValueError(f'{testout} is missing {key}')

    total_sites = int(values['TotalNumberOfSites'])
    if total_sites != expected_baths + 1:
        raise ValueError(f'{testout} has Nb={total_sites - 1}, expected Nb={expected_baths}')

    connectors = ast.literal_eval(values['dir0:Connectors'])
    potentials = ast.literal_eval(values['potentialV'])
    if not isinstance(connectors, list) or len(connectors) != expected_baths:
        raise ValueError(f'Unexpected dir0:Connectors length in {testout}')
    if not isinstance(potentials, list) or len(potentials) != 2 * total_sites:
        raise ValueError(f'Unexpected potentialV length in {testout}')

    bath_energies = potentials[1 : expected_baths + 1]
    half = (expected_baths - 1) // 2

    if not math.isclose(bath_energies[half], 0.0, abs_tol=1e-6):
        raise ValueError(f'{testout} center bath energy is not zero (not particle-hole symmetric)')
    for i in range(half):
        if not math.isclose(connectors[i], connectors[half + 1 + i], rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError(f'{testout} bath hoppings are not particle-hole symmetric')
        if not math.isclose(bath_energies[i], -bath_energies[half + 1 + i], rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError(f'{testout} bath energies are not particle-hole symmetric')

    init_bath = [float(v) for v in connectors[: half + 1]] + [float(e) for e in bath_energies[:half]]
    if not all(math.isfinite(x) for x in init_bath):
        raise ValueError(f'Nonfinite bath values in {testout}')

    return init_bath, testout


def format_run_label(params: dict) -> str:
    return f"hubbard_star_Nb{params['NumberOfBathPoints']}_U{params['HubbardU']:g}".replace('.', 'p')


def render_cincuenta_input(
    params: dict,
    bath_spacing: str = 'linear',
    init_bath: list[float] | None = None,
) -> str:
    """Build the Ainur input file in explicit parameter blocks."""
    validate_parameters(params)

    bath = (
        init_bath
        if init_bath is not None
        else build_initial_bath_vector(params['NumberOfBathPoints'], params['BathEnergyMax'], bath_spacing)
    )
    bath_text = ','.join(format(v, '.17g') for v in bath)
    electrons = (params['NumberOfBathPoints'] + 1) // 2
    run_label = format_run_label(params)

    gs_rows = ','.join(f"[@auto,{params['GsKeptStates']},0]" for _ in range(params['GsSweeps']))
    cv_rows = ','.join(f"[@auto,{params['CvKeptStates']},2]" for _ in range(params['CvSweeps']))

    return f'''##Ainur1.0

# --- Model and DMFT parameters ---
FicticiousBeta={params['FicticiousBeta']:.17g};
ChemicalPotential=0.;
Matsubaras={params['Matsubaras']};
# Full bandwidth W=1; half-bandwidth D=0.5; Bethe hopping t=0.25.
LatticeGf="energy,semicircular,{FULL_BANDWIDTH:g}";
NumberOfBathPoints={params['NumberOfBathPoints']};
DmftNumberOfIterations={params['DmftNumberOfIterations']};
DmftTolerance={params['DmftTolerance']:.17g};
ImpuritySolver="dmrg";

# --- Particle-hole-symmetric bath and fitting ---
FitOptions=particleholesymmetric;
vector InitBathVector=[{bath_text}];
MinParamsDelta={params['MinParamsDelta']:.17g};
MinParamsMaxIter={params['MinParamsMaxIter']};
MinParamsDelta2={params['MinParamsDelta2']:.17g};
MinParamsTolerance={params['MinParamsTolerance']:.17g};
MinParamsVerbose={params['MinParamsVerbose']};

# --- Impurity and Fock-space parameters ---
int ImpuritySite=0;
real HubbardU={params['HubbardU']:.17g};
TargetElectronsUp={electrons};
TargetElectronsDown={electrons};

# --- DMRG solver and sweep schedules ---
SolverOptions=BatchedGemm,doNotCheckDmEigs;
RootOutputname="{run_label}";
InfiniteLoopKeptStates={params['InfiniteLoopKeptStates']};
matrix FiniteLoopsGs=[{gs_rows}];
matrix FiniteLoopsOmega=[{cv_rows}];
TruncationTolerance="{params['TruncationTolerance']}";
CorrectionVectorEta={params['CorrectionVectorEta']:.17g};
GsWeight={params['GsWeight']:.17g};

# --- Real-axis grid and Lanczos parameters ---
real OmegaBegin={params['OmegaBegin']:.17g};
integer OmegaTotal={params['OmegaTotal']};
real OmegaStep={params['OmegaStep']:.17g};
real OmegaDelta={params['OmegaDelta']:.17g};
integer TridiagSteps={params['TridiagSteps']};
real TridiagEps={params['TridiagEps']:.17g};
'''


PARAMETER_HELP = {
    'NumberOfBathPoints': 'Odd bath count >= 3 (or comma-separated list, e.g. 7,11,15). Total sites = Nb + 1.',
    'HubbardU': 'Impurity U >= 0 in full-bandwidth W = 1 units (D = 0.5, t = 0.25).',
    'FicticiousBeta': 'Fictitious inverse temperature beta > 0 in inverse-W units.',
    'Matsubaras': 'Number of positive Matsubara frequencies for the DMFT bath fit.',
    'DmftNumberOfIterations': 'Maximum DMFT self-consistency iterations.',
    'DmftTolerance': 'DMFT stopping threshold for mean-squared self-energy change (W^2 units).',
    'InfiniteLoopKeptStates': 'Kept states during DMRG infinite-system warmup.',
    'GsSweeps': 'Ground-state finite-loop entries (@auto, flag 0).',
    'GsKeptStates': 'Kept states per ground-state finite-loop entry.',
    'CvSweeps': 'Correction-vector finite-loop entries (@auto, flag 2).',
    'CvKeptStates': 'Kept states per correction-vector finite-loop entry.',
    'MinParamsDelta': 'Initial minimizer step for bath fitting.',
    'MinParamsMaxIter': 'Maximum bath-fit minimizer iterations.',
    'MinParamsDelta2': 'Secondary step parameter for Cincuenta bath-fit minimizer.',
    'MinParamsTolerance': 'Bath-fit minimizer convergence tolerance.',
    'MinParamsVerbose': 'Bath-fit minimizer verbosity (0 = quiet).',
    'OmegaBegin': 'First real-axis frequency (W = 1 units).',
    'OmegaTotal': 'Number of real-axis frequency points (>= 2).',
    'OmegaStep': 'Real-axis frequency spacing (> 0, W = 1 units).',
    'OmegaDelta': 'Real-axis Lorentzian HWHM eta (W = 1 units; FWHM = 2*eta).',
    'TridiagSteps': 'Maximum Lanczos tridiagonalization steps.',
    'TridiagEps': 'Lanczos convergence tolerance.',
    'TruncationTolerance': 'DMRG truncation as tolerance,min_states (e.g. 1e-10,100).',
    'CorrectionVectorEta': 'DMRG targeting CorrectionVectorEta (>= 0; distinct from OmegaDelta).',
    'GsWeight': 'Ground-state targeting weight strictly between 0 and 1.',
    'BathEnergyMax': 'Max positive initial bath energy (W = 1 units; mirrored about 0).',
}


def parameter_to_cli_flag(key: str) -> str:
    return '--' + re.sub(r'(?<!^)(?=[A-Z])', '-', key).lower()


def parse_bath_count_list(raw_value: str) -> list[int]:
    cleaned = raw_value.strip().strip('[]')
    try:
        counts = [int(item.strip()) for item in cleaned.split(',')]
        for nb in counts:
            default_parameters(nb)
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Use odd bath counts >= 3, e.g. 7,11,15') from exc
    if len(set(counts)) != len(counts):
        raise argparse.ArgumentTypeError('Bath counts must be unique')
    return counts


def parse_cli_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('NumberOfBathPoints', type=parse_bath_count_list,
                        help=PARAMETER_HELP['NumberOfBathPoints'])
    parser.add_argument('HubbardU', type=float, help=PARAMETER_HELP['HubbardU'])

    param_group = parser.add_argument_group('Cincuenta parameters (independent defaults)')
    for key, val in default_parameters().items():
        if key not in ('NumberOfBathPoints', 'HubbardU'):
            param_group.add_argument(
                parameter_to_cli_flag(key), dest=key, type=type(val), default=val,
                help=PARAMETER_HELP[key],
            )

    parser.add_argument('--bath-spacing', choices=('linear', 'quadratic'), default='linear',
                        help='initial bath energy spacing (quadratic clusters poles near 0 with Bethe weights)')
    parser.add_argument('--init-bath-from', type=Path, default=None,
                        help='warm-start InitBathVector from a prior run directory or testout.ain')
    parser.add_argument('--allow-unrecommended-fit', action='store_true',
                        help='bypass Matsubara beta/Matsubaras and OmegaStep<=OmegaDelta guards')
    parser.add_argument('--output-dir', type=Path, default=RUNS_DIR,
                        help='run parent directory (default: project root or RUNS_DIR)')
    add_batch_arguments(parser)

    args = parser.parse_args(argv)
    if args.init_bath_from is not None and len(args.NumberOfBathPoints) != 1:
        parser.error('--init-bath-from requires a single bath count')

    try:
        schema_keys = default_parameters()
        for nb in args.NumberOfBathPoints:
            params = {key: getattr(args, key) for key in schema_keys}
            params['NumberOfBathPoints'] = nb
            validate_parameters(params)
            if not args.allow_unrecommended_fit:
                validate_fitting_parameters(params)
        validate_batch_args(args)
    except ValueError as exc:
        parser.error(str(exc))

    return args


def main() -> int:
    args = parse_cli_args()
    schema_keys = default_parameters()

    try:
        batches: list[Path] = []
        for nb in args.NumberOfBathPoints:
            params = {key: getattr(args, key) for key in schema_keys}
            params['NumberOfBathPoints'] = nb

            init_bath: list[float] | None = None
            init_source: Path | None = None
            if args.init_bath_from is not None:
                init_bath, init_source = load_init_bath_from(args.init_bath_from, nb)
            else:
                init_bath = build_initial_bath_vector(nb, params['BathEnergyMax'], args.bath_spacing)

            input_text = render_cincuenta_input(params, args.bath_spacing, init_bath)
            omega_end = params['OmegaBegin'] + (params['OmegaTotal'] - 1) * params['OmegaStep']

            print('\nGenerated input preview:\n' + input_text)
            print('Initial bath:', init_bath)
            if init_source is not None:
                print(f'Warm-started bath from: {init_source}')
            else:
                print(f'W=1, D=0.5 ({args.bath_spacing} spacing): sum(V_i^2)=1/16; real grid ends at {omega_end:g}.')

            manifest_params = dict(params)
            manifest_params['BathSpacing'] = 'imported' if init_source else args.bath_spacing
            if init_source is not None:
                manifest_params['InitBathFrom'] = str(init_source)

            run_prefix = f"Star_Nbaths={nb}_U={params['HubbardU']:g}"
            run_dir = create_run_directory(args.output_dir, run_prefix, input_text, manifest_params, args.cluster)
            print(f'Created: {run_dir}')

            if args.cluster == 'nersc':
                batch = write_dmft_batch_script(run_dir, args)
                batches.append(batch)
                print(f'Wrote NERSC batch script: {batch}')
            else:
                print('Run from that folder: python3 run_cincuenta.py RANKS')

        if args.submit:
            for batch in batches:
                submit_batch_script(batch)
        elif batches:
            print('Submit from each run folder: sbatch batch_dmft.slurm')

        return 0

    except (ValueError, OSError, EOFError, subprocess.CalledProcessError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print('\nCancelled.', file=sys.stderr)
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
