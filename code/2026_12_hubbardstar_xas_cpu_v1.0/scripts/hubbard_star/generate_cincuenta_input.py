#!/usr/bin/env python3
"""Generate a centered, half-filled Cincuenta star-DMFT input from CLI values.

Example: generate_cincuenta_input.py 3,11,31 1.25 --matsubaras 64 --cv-kept-states 300
No prompts or solver execution. --cluster nersc writes a batch script;
--submit explicitly submits it. See --help for every parameter.
Fixed: Bethe full bandwidth W=1 (D=0.5), ChemicalPotential=0, impurity site 0, DMRG solver,
particleholesymmetric fit, equal half-filled spin sectors and reference solver flags.
"""
from __future__ import annotations

import argparse
import math
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cincuenta_config import (  # noqa: E402
    DEFAULT_REAL_AXIS_ETA, FULL_BANDWIDTH, RUNS_DIR, create_run,
)
from common.nersc_workflow import (  # noqa: E402
    add_batch_arguments, submit_batch, validate_batch_args, write_dmft_batch,
)

# ---------------------------------------------------------------------------
# Suggested defaults — independent of bath size, not presets
# ---------------------------------------------------------------------------

def defaults(nb=11, u=1.25):
    """Editable suggestions only; changing Nb does not select other settings."""
    if type(nb) is not int or nb < 3 or nb % 2 == 0:
        raise ValueError("NumberOfBathPoints must be an odd integer >=3")
    return {
        # Model and DMFT self-consistency.
        "NumberOfBathPoints": nb,
        "HubbardU": u,
        "FicticiousBeta": 128.0,
        "Matsubaras": 64,
        "DmftNumberOfIterations": 15,
        "DmftTolerance": 1e-6,

        # Ground-state and correction-vector sweeps.
        "InfiniteLoopKeptStates": 300,
        "GsSweeps": 3,
        "GsKeptStates": 300,
        "CvSweeps": 5,
        "CvKeptStates": 300,

        # Bath fitting.
        "MinParamsDelta": 0.01,
        "MinParamsMaxIter": 10000,
        "MinParamsDelta2": 0.01,
        "MinParamsTolerance": 1e-6,
        "MinParamsVerbose": 0,

        # Real-axis grid and Lanczos solver.
        "OmegaBegin": -2.0,
        "OmegaTotal": 257,
        "OmegaStep": 0.015625,
        "OmegaDelta": DEFAULT_REAL_AXIS_ETA,
        "TridiagSteps": 300,
        "TridiagEps": 1e-9,
        "TruncationTolerance": "1e-10,100",
        "CorrectionVectorEta": 0.0,
        "GsWeight": 0.1,
        "BathEnergyMax": FULL_BANDWIDTH / 2,
    }


# ---------------------------------------------------------------------------
# Parameter validation
# ---------------------------------------------------------------------------

def validate(p):
    """Reject unsupported physics, unsafe strings and invalid numeric ranges."""
    schema = defaults()
    if set(p) != set(schema):
        raise ValueError("parameter keys do not match the supported schema")
    for key, default in schema.items():
        value = p[key]
        if isinstance(default, int):
            if type(value) is not int or value < (0 if key == 'MinParamsVerbose' else 1):
                raise ValueError(f"{key} must be an integer >= {'0' if key == 'MinParamsVerbose' else '1'}")
        elif isinstance(default, float):
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError(f"{key} must be finite")
            if key in {'HubbardU', 'CorrectionVectorEta'}:
                if value < 0:
                    raise ValueError(f"{key} must be nonnegative")
            elif key == 'GsWeight':
                if not 0 < value < 1:
                    raise ValueError("GsWeight must lie strictly between 0 and 1")
            elif key != 'OmegaBegin' and value <= 0:
                raise ValueError(f"{key} must be positive")
    if p['NumberOfBathPoints'] < 3 or p['NumberOfBathPoints'] % 2 == 0:
        raise ValueError("NumberOfBathPoints must be odd and >=3 for this half-filled equal-spin workflow")
    trunc = p['TruncationTolerance']
    if not isinstance(trunc, str) or not re.fullmatch(r'[0-9.eE+\-]+,[1-9][0-9]*', trunc):
        raise ValueError('TruncationTolerance must have the form positive_tolerance,positive_min_states')
    tol = float(trunc.split(',')[0])
    if not math.isfinite(tol) or not 0 < tol < 1:
        raise ValueError('TruncationTolerance tolerance must lie between 0 and 1')
    if p['OmegaTotal'] < 2:
        raise ValueError('OmegaTotal must be >=2')


# ---------------------------------------------------------------------------
# Particle-hole-symmetric bath initialization
# ---------------------------------------------------------------------------

def bath_vector(nb, energy_max=FULL_BANDWIDTH/2):
    """Independent V (zero-site V last), then positive energies.

    AndersonFunction.h expands V[0:m] twice and V[m] once, and energies
    to (+e[0:m],0,-e[0:m]); m=(Nb-1)/2. Thus Nb*V^2=(W/4)^2=1/16.
    """
    if type(nb) is not int or nb < 3 or nb % 2 == 0:
        raise ValueError('bath count must be odd and >=3')
    if not math.isfinite(energy_max) or energy_max <= 0:
        raise ValueError('maximum bath energy must be positive and finite')
    m = (nb - 1) // 2
    hybridization = FULL_BANDWIDTH / (4 * math.sqrt(nb))
    return [hybridization] * (m + 1) + [energy_max * (i / m) for i in range(1, m + 1)]


def label(p):
    return f"hubbard_star_Nb{p['NumberOfBathPoints']}_U{p['HubbardU']:g}".replace('.', 'p')


# ---------------------------------------------------------------------------
# Cincuenta input text
# ---------------------------------------------------------------------------

def render(p):
    """Build the Ainur input in explicit, readable parameter blocks."""
    validate(p)

    bath = bath_vector(p["NumberOfBathPoints"], p["BathEnergyMax"])
    bath_text = ",".join(format(value, ".17g") for value in bath)
    electrons = (p["NumberOfBathPoints"] + 1) // 2
    run_name = label(p)

    gs_rows = ",".join(
        f"[@auto,{p['GsKeptStates']},0]" for _ in range(p["GsSweeps"])
    )
    cv_rows = ",".join(
        f"[@auto,{p['CvKeptStates']},2]" for _ in range(p["CvSweeps"])
    )

    return f'''##Ainur1.0

# --- Model and DMFT parameters ---
FicticiousBeta={p['FicticiousBeta']:.17g};
ChemicalPotential=0.;
Matsubaras={p['Matsubaras']};
# Full bandwidth W=1; half-bandwidth D=0.5; Bethe hopping t=0.25.
LatticeGf="energy,semicircular,{FULL_BANDWIDTH:g}";
NumberOfBathPoints={p['NumberOfBathPoints']};
DmftNumberOfIterations={p['DmftNumberOfIterations']};
DmftTolerance={p['DmftTolerance']:.17g};
ImpuritySolver="dmrg";

# --- Particle-hole-symmetric bath and fitting ---
FitOptions=particleholesymmetric;
vector InitBathVector=[{bath_text}];
MinParamsDelta={p['MinParamsDelta']:.17g};
MinParamsMaxIter={p['MinParamsMaxIter']};
MinParamsDelta2={p['MinParamsDelta2']:.17g};
MinParamsTolerance={p['MinParamsTolerance']:.17g};
MinParamsVerbose={p['MinParamsVerbose']};

# --- Impurity and Fock-space parameters ---
int ImpuritySite=0;
real HubbardU={p['HubbardU']:.17g};
TargetElectronsUp={electrons};
TargetElectronsDown={electrons};

# --- DMRG solver and sweep schedules ---
SolverOptions=BatchedGemm,doNotCheckDmEigs;
RootOutputname="{run_name}";
InfiniteLoopKeptStates={p['InfiniteLoopKeptStates']};
matrix FiniteLoopsGs=[{gs_rows}];
matrix FiniteLoopsOmega=[{cv_rows}];
TruncationTolerance="{p['TruncationTolerance']}";
CorrectionVectorEta={p['CorrectionVectorEta']:.17g};
GsWeight={p['GsWeight']:.17g};

# --- Real-axis grid and Lanczos parameters ---
real OmegaBegin={p['OmegaBegin']:.17g};
integer OmegaTotal={p['OmegaTotal']};
real OmegaStep={p['OmegaStep']:.17g};
real OmegaDelta={p['OmegaDelta']:.17g};
integer TridiagSteps={p['TridiagSteps']};
real TridiagEps={p['TridiagEps']:.17g};
'''


# ---------------------------------------------------------------------------
# Parameter help
# ---------------------------------------------------------------------------

# Explanations and suggested defaults are displayed only by --help.
PARAMETER_HELP = {
    "NumberOfBathPoints": "Number of bath sites, excluding the impurity. This workflow requires odd Nb>=3 for equal-spin half filling. Total sites = Nb+1.",
    "HubbardU": "Repulsive impurity interaction in units of full bandwidth W=1 (D=0.5, t=0.25). Used as entered, without automatic conversion. Must be nonnegative.",
    "FicticiousBeta": "Fictitious inverse temperature in inverse-W units: omega_n=(2n+1)*pi/beta. Positive; default 128 preserves the old grid relative to bandwidth. Not a finite-temperature DMRG calculation.",
    "Matsubaras": "Number of positive Matsubara frequencies used in the DMFT fit. The output grid also contains their negative partners. Positive integer.",
    "DmftNumberOfIterations": "Maximum number of DMFT self-consistency iterations. A positive limit, not a guarantee of convergence.",
    "DmftTolerance": "Positive stopping threshold for the mean-squared self-energy change, in W^2 units. Not an RMS or relative error. This numerical choice is not a Figure 2 ED setting.",
    "InfiniteLoopKeptStates": "Number of states kept during DMRG infinite-system initialization. Positive integer; distinct from finite-sweep states.",
    "GsSweeps": "Number of finite-loop entries for the ground-state solve. Each generated entry uses @auto length and flag 0. Positive integer.",
    "GsKeptStates": "Number of DMRG states kept in each ground-state finite-loop entry. Larger values typically increase accuracy, memory and cost.",
    "CvSweeps": "Number of finite-loop entries for each correction-vector solve, using @auto length and flag 2. Positive integer; convergence must be checked.",
    "CvKeptStates": "Number of states kept in each correction-vector finite-loop entry. Independent of the ground-state setting; positive integer.",
    "MinParamsDelta": "Positive initial minimizer step for fitting the discrete bath to the DMFT target. This is a fit-control parameter, not spectral broadening.",
    "MinParamsMaxIter": "Maximum number of iterations allowed in the bath-fit minimizer. Positive integer.",
    "MinParamsDelta2": "Second positive step/control parameter supplied to Cincuenta's bath-fit minimizer. Retain a tested value unless tuning the minimizer.",
    "MinParamsTolerance": "Positive convergence tolerance supplied to the bath-fit minimizer. Separate from DmftTolerance.",
    "MinParamsVerbose": "Nonnegative verbosity setting for the bath-fit minimizer; 0 suppresses its extra diagnostic output.",
    "OmegaBegin": "First real-axis frequency, in W=1 energy units. Can be negative. Last frequency = OmegaBegin+(OmegaTotal-1)*OmegaStep.",
    "OmegaTotal": "Number of real-axis frequency points. Integer >=2; includes both endpoints of the generated grid.",
    "OmegaStep": "Positive spacing between adjacent real-axis frequencies, in W=1 energy units.",
    "OmegaDelta": "Positive real-axis Lorentzian half-width eta in W=1 units. For Lu Fig. 2 use 0.005 (top) or 0.05 (bottom); FWHM=2*eta.",
    "TridiagSteps": "Maximum Lanczos tridiagonalization steps supplied to the impurity solver. Positive integer.",
    "TridiagEps": "Positive Lanczos convergence tolerance. Separate from the bath-fit, DMRG truncation and DMFT tolerances.",
    "TruncationTolerance": "DMRG truncation control as tolerance,min_states (example: 1e-10,100), without quotes. Tolerance must be between 0 and 1; minimum states positive.",
    "CorrectionVectorEta": "Nonnegative CorrectionVectorEta passed to the DMRG targeting machinery. Distinct from OmegaDelta; 0 retains the existing reference convention.",
    "GsWeight": "Ground-state weight in DMRG targeting, strictly between 0 and 1. The remaining weight is available to the other targeted vectors.",
    "BathEnergyMax": "Largest positive initial bath energy in W=1 units. Positive energies are evenly spaced up to it, then mirrored about zero. Does not change lattice bandwidth.",
}


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def option_name(key):
    """Convert Ainur-style parameter names to readable command-line flags."""
    return '--' + re.sub(r'(?<!^)(?=[A-Z])', '-', key).lower()


def bath_list(value):
    """One bath count or a comma-separated list; never select solver presets."""
    text = value.strip()
    if text.startswith('[') and text.endswith(']'):
        text = text[1:-1]
    try:
        values = [int(item.strip()) for item in text.split(',')]
        for nb in values:
            defaults(nb)  # Validate every count before creating any folders.
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Use odd bath counts >=3, e.g. 7,11,15') from exc
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError('Bath counts must be unique')
    return values


def parse_args_input(argv=None):
    """Read model values and optional solver controls without interactive input."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('NumberOfBathPoints', type=bath_list,
                        help=PARAMETER_HELP['NumberOfBathPoints'] + ' Accepts one count or a comma-separated list: 7,11,15.')
    parser.add_argument('HubbardU', type=float, help=PARAMETER_HELP['HubbardU'])
    parameters = parser.add_argument_group('Cincuenta parameters (independent defaults)')
    for key, value in defaults().items():
        if key in ('NumberOfBathPoints', 'HubbardU'):
            continue
        parameters.add_argument(
            option_name(key), dest=key, type=type(value), default=value,
            help=PARAMETER_HELP[key],
        )
    parser.add_argument(
        "--output-dir", type=Path, default=RUNS_DIR,
        help="run parent (default: project root, or RUNS_DIR)",
    )
    add_batch_arguments(parser)
    args = parser.parse_args(argv)
    try:
        for nb in args.NumberOfBathPoints:
            parameters = {key: getattr(args, key) for key in defaults()}
            parameters['NumberOfBathPoints'] = nb
            validate(parameters)
        validate_batch_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    return args


# ---------------------------------------------------------------------------
# Run-folder generation — no execution or submission
# ---------------------------------------------------------------------------

def main():
    """Validate CLI parameters and generate a new run folder; never run the solver."""
    args = parse_args_input()
    try:
        batches = []
        for nb in args.NumberOfBathPoints:
            p = {key: getattr(args, key) for key in defaults()}
            p['NumberOfBathPoints'] = nb
            text = render(p)
            print('\nGenerated input preview:\n' + text)
            print('Initial bath:', bath_vector(nb, p['BathEnergyMax']))
            print('W=1, D=0.5: expanded sum(V_i^2)=1/16; energies mirrored about zero.')
            print(f"Real grid ends at {p['OmegaBegin'] + (p['OmegaTotal']-1)*p['OmegaStep']:g}.")
            run_name = f"Star_Nbaths={nb}_U={p['HubbardU']:g}"
            run = create_run(args.output_dir, run_name, text, p, args.cluster)
            print(f'Created: {run}\nInput: input.ain\nExecutable: cincuenta (relative symlink)')
            if args.cluster == 'nersc':
                batch = write_dmft_batch(run, args)
                batches.append(batch)
                print(f'Wrote NERSC batch script: {batch}')
            else:
                print('Generation only. Run from that folder: python3 run_cincuenta.py RANKS')
        # Generate all requested folders before submitting any jobs.
        if args.submit:
            for batch in batches:
                submit_batch(batch)
        elif batches:
            print('Generated only. Submit from each run folder: sbatch batch_dmft.slurm')
        print('MPI output: cincuenta.log, launcher.log and manifest.txt.')
        return 0
    except (ValueError, OSError, EOFError, subprocess.CalledProcessError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print('\nCancelled.', file=sys.stderr)
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
