#!/usr/bin/env python3
"""Extract the final impurity creation-channel CV response from each frequency.

Real arithmetic: intensity=Re<gs|c|P2>/pi because P2 stores -Im of the resolvent.
Complex arithmetic: intensity=-Im<gs|c|P2>/pi. No absolute values, clipping,
spin factors, dipole factors or energy-axis shifts are applied.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.output_naming import output_tag, physics_values, tagged_path  # noqa: E402


# ---------------------------------------------------------------------------
# Input and log parsing
# ---------------------------------------------------------------------------

NUMBER = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][-+]?\d+)?'
MEASUREMENT = re.compile(
    rf'^\s*(\d+)\s+({NUMBER})\s+({NUMBER})\s+(<(?:gs|X0)\|c\|P2>)\s+({NUMBER})\s*$'
)


def input_value(text, key):
    text = '\n'.join(line.split('#', 1)[0] for line in text.splitlines())
    matches = re.findall(rf'(?:^|;)\s*(?:(?:real|integer|int|string)\s+)?{re.escape(key)}\s*=\s*([^;]+);', text)
    if not matches:
        raise ValueError(f'Missing input key {key}')
    return matches[-1].strip().strip('"')


def finite_number(text):
    value = float(text.replace('D', 'e').replace('d', 'e'))
    if not math.isfinite(value):
        raise ValueError('Nonfinite measurement or grid value')
    return value


def read_measurements(text, site):
    values = []
    for line in text.splitlines():
        match = MEASUREMENT.fullmatch(line)
        if match and int(match[1]) == site:
            values.append((finite_number(match[2]), finite_number(match[3])))
    return values


def extract_step(step, site=0, mode='auto'):
    inputs = sorted(step.glob('input*.ain'))
    if len(inputs) != 1:
        raise ValueError(f'{step}: expected exactly one input*.ain')
    input_path = inputs[0]
    text = input_path.read_text()
    omega = finite_number(input_value(text, 'CorrectionVectorOmega'))
    eta = finite_number(input_value(text, 'CorrectionVectorEta'))
    if eta <= 0 or input_value(text, 'CorrectionVectorFreqType') != 'Real':
        raise ValueError(f'{step}: expected positive eta and real-frequency CV input')
    if input_value(text, 'DynamicDmrgType') != '0':
        raise ValueError(f'{step}: expected electron-addition DynamicDmrgType=0')
    options = input_value(text, 'SolverOptions').split(',')
    arithmetic = ('complex' if 'usecomplex' in options else 'real') if mode == 'auto' else mode
    native = step / f'runFor{input_path.stem}.cout'
    candidates = [native, step/'launcher.log']
    parsed = []
    for path in candidates:
        if path.is_file():
            log = path.read_text(errors='replace')
            values = read_measurements(log, site)
            if values:
                parsed.append((path, log, values))
    if not parsed:
        raise ValueError(f'{step}: no impurity <gs|c|P2> measurements in native log or launcher.log')
    path, log, values = parsed[0]  # Native log preferred; never mix repeated logs.
    finished = 'Turning off the engine' in log
    status_path = step/'exit_status.txt'
    exit_status = status_path.read_text().strip() if status_path.exists() else 'unknown'
    if exit_status not in ('unknown', '0'):
        raise ValueError(f'{step}: solver exited with status {exit_status}')
    if not finished:
        raise ValueError(f'{step}: missing normal engine completion marker')
    real, imag = values[-1]
    intensity = (real if arithmetic == 'real' else -imag) / math.pi
    last_change = max(abs(a-b) for a, b in zip(values[-1], values[-2])) if len(values) > 1 else ''
    return dict(step=step.name, omega=omega, eta=eta, site=site,
                overlap_real=real, overlap_imag=imag, intensity=intensity,
                arithmetic=arithmetic, measurements=len(values), last_change=last_change,
                exit_status=exit_status, log=str(path))


# ---------------------------------------------------------------------------
# Spectrum output — derived files only, no changes to raw logs
# ---------------------------------------------------------------------------

def process(folder, output=None, site=0, mode='auto', allow_incomplete=False):
    folder = Path(folder).expanduser().resolve(strict=True)
    steps = sorted(path for path in folder.glob('step_*') if path.is_dir())
    if not steps:
        raise ValueError(f'No step_* directories in {folder}')
    rows, failures = [], []
    metadata_path = folder/'manifest.json'
    metadata = {}
    expected_steps = None
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        expected_steps = metadata.get('omega_steps')
    if expected_steps is not None:
        expected_steps = int(expected_steps)
        missing = [f'step_{index:04d}' for index in range(expected_steps)
                   if not (folder/f'step_{index:04d}').is_dir()]
        failures.extend(f'Missing frequency directory: {name}' for name in missing)
        if len(steps) > expected_steps:
            failures.append('More step directories than the saved omega_steps')
    for step in steps:
        try:
            rows.append(extract_step(step, site, mode))
        except ValueError as exc:
            failures.append(str(exc))
    if failures and not allow_incomplete:
        raise ValueError('Extraction refused; use --allow-incomplete for a partial spectrum:\n' + '\n'.join(failures))
    if not rows:
        raise ValueError('No valid completed frequencies')
    rows.sort(key=lambda row: row['omega'])
    if len({row['omega'] for row in rows}) != len(rows):
        raise ValueError('Duplicate frequencies; refusing to silently combine results')
    output = Path(output).expanduser().resolve() if output else folder/'data/xas_spectrum.csv'
    if output.suffix.lower() != '.csv':
        raise ValueError('The output base path must end in .csv')
    tag = output_tag(folder)
    output = tagged_path(output, tag)
    nb, interaction = physics_values(folder)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(source=str(folder), selected_site=site, complete=not failures,
                   NumberOfBathPoints=nb, HubbardU=interaction, output_tag=tag,
                   energy_convention=metadata.get('energy_convention', {
                       'full_bandwidth': None, 'energy_unit': 'unknown for this archived input'}),
                   expected_steps=expected_steps if expected_steps is not None else len(steps),
                   extracted_steps=len(rows), failures=failures,
                   negative_intensity_points=sum(row['intensity'] < -1e-10 for row in rows),
                   selection='last matching site measurement from normally completed solve; not a convergence proof',
                   normalization='single reported channel; 1/pi; no dipole or spin factor',
                   frequency_reference='unchanged input frequency; initial-state energy reference not certified')
    output.with_suffix('.json').write_text(json.dumps(summary, indent=2)+'\n')
    return output, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('xas_dir', type=Path, help='XAS folder or older folder containing step_NNNN directories')
    parser.add_argument('--output', type=Path, help='CSV base path; Nbaths, U and timestamp are appended (default: XAS_DIR/data/xas_spectrum.csv)')
    parser.add_argument('--site', type=int, default=0, help='measured impurity site')
    parser.add_argument('--mode', choices=('auto', 'real', 'complex'), default='auto', help='P2 arithmetic convention; auto checks usecomplex in each input')
    parser.add_argument('--allow-incomplete', action='store_true', help='write only valid completed points; omissions recorded in JSON')
    args = parser.parse_args()
    try:
        output, summary = process(args.xas_dir, args.output, args.site, args.mode, args.allow_incomplete)
    except (ValueError, OSError) as exc:
        parser.exit(1, f'Error: {exc}\n')
    print(f"Wrote {output} ({summary['extracted_steps']}/{summary['expected_steps']} frequencies)")
    if summary['negative_intensity_points']:
        print('WARNING: negative intensities found; inspect raw overlaps and conventions.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
