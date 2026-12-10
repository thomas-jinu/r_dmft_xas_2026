#!/usr/bin/env python3
"""Extract the final impurity creation-channel CV response from each frequency.

Real arithmetic: intensity = Re<gs|c|P2> / pi (P2 stores -Im of the resolvent).
Complex arithmetic: intensity = -Im<gs|c|P2> / pi.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.output_naming import append_tag_to_path, format_output_tag, read_physics_identity  # noqa: E402

FLOAT_TOKEN = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][-+]?\d+)?'
MEASUREMENT_PATTERN = re.compile(
    rf'^\s*(\d+)\s+({FLOAT_TOKEN})\s+({FLOAT_TOKEN})\s+(<(?:gs|X0)\|c\|P2>)\s+({FLOAT_TOKEN})\s*$'
)
COMPLETION_MARKER = 'Turning off the engine'


def read_ainur_value(text: str, key: str) -> str:
    clean = '\n'.join(line.split('#', 1)[0] for line in text.splitlines())
    pattern = rf'(?:^|;)\s*(?:(?:real|integer|int|string)\s+)?{re.escape(key)}\s*=\s*([^;]+);'
    matches = re.findall(pattern, clean)
    if not matches:
        raise ValueError(f'Missing input key {key}')
    return matches[-1].strip().strip('"')


def parse_finite_float(raw: str) -> float:
    val = float(raw.replace('D', 'e').replace('d', 'e'))
    if not math.isfinite(val):
        raise ValueError('Nonfinite measurement or grid value')
    return val


def parse_site_measurements(log_text: str, site: int) -> list[tuple[float, float]]:
    values = []
    for line in log_text.splitlines():
        match = MEASUREMENT_PATTERN.fullmatch(line)
        if match and int(match[1]) == site:
            values.append((parse_finite_float(match[2]), parse_finite_float(match[3])))
    return values


def extract_frequency_step(step_dir: Path, site: int = 0, mode: str = 'auto') -> dict:
    inputs = sorted(step_dir.glob('input*.ain'))
    if len(inputs) != 1:
        raise ValueError(f'{step_dir}: expected exactly one input*.ain')

    input_path = inputs[0]
    text = input_path.read_text(encoding='utf-8')
    omega = parse_finite_float(read_ainur_value(text, 'CorrectionVectorOmega'))
    eta = parse_finite_float(read_ainur_value(text, 'CorrectionVectorEta'))
    if eta <= 0 or read_ainur_value(text, 'CorrectionVectorFreqType') != 'Real':
        raise ValueError(f'{step_dir}: expected positive eta and real-frequency CV input')
    if read_ainur_value(text, 'DynamicDmrgType') != '0':
        raise ValueError(f'{step_dir}: expected DynamicDmrgType=0')

    options = [opt.strip() for opt in read_ainur_value(text, 'SolverOptions').split(',')]
    arithmetic = ('complex' if 'usecomplex' in options else 'real') if mode == 'auto' else mode

    # Prefer native log; never mix measurements across repeated logs.
    candidates = (step_dir / f'runFor{input_path.stem}.cout', step_dir / 'launcher.log')
    chosen = None
    for path in candidates:
        if path.is_file():
            log_text = path.read_text(encoding='utf-8', errors='replace')
            values = parse_site_measurements(log_text, site)
            if values:
                chosen = (path, log_text, values)
                break
    if chosen is None:
        raise ValueError(f'{step_dir}: no impurity <gs|c|P2> measurements found')

    chosen_log, log_text, values = chosen
    status_path = step_dir / 'exit_status.txt'
    exit_status = status_path.read_text(encoding='utf-8').strip() if status_path.exists() else 'unknown'
    if exit_status not in ('unknown', '0'):
        raise ValueError(f'{step_dir}: solver exited with status {exit_status}')
    if COMPLETION_MARKER not in log_text:
        raise ValueError(f'{step_dir}: missing normal engine completion marker')

    real_val, imag_val = values[-1]
    intensity = (real_val if arithmetic == 'real' else -imag_val) / math.pi
    last_change: float | str = (
        max(abs(real_val - values[-2][0]), abs(imag_val - values[-2][1]))
        if len(values) > 1 else ''
    )

    return {
        'step': step_dir.name,
        'omega': omega,
        'eta': eta,
        'site': site,
        'overlap_real': real_val,
        'overlap_imag': imag_val,
        'intensity': intensity,
        'arithmetic': arithmetic,
        'measurements': len(values),
        'last_change': last_change,
        'exit_status': exit_status,
        'log': str(chosen_log),
    }


def extract_xas_spectrum(
    xas_dir: Path | str,
    output_base: Path | str | None = None,
    site: int = 0,
    mode: str = 'auto',
    allow_incomplete: bool = False,
) -> tuple[Path, dict]:
    folder = Path(xas_dir).expanduser().resolve(strict=True)
    step_dirs = sorted(p for p in folder.glob('step_*') if p.is_dir())
    if not step_dirs:
        raise ValueError(f'No step_* directories in {folder}')

    rows, failures = [], []
    manifest = folder / 'manifest.json'
    meta = json.loads(manifest.read_text(encoding='utf-8')) if manifest.is_file() else {}
    expected = meta.get('omega_steps')

    if expected is not None:
        expected = int(expected)
        missing = [f'step_{i:04d}' for i in range(expected) if not (folder / f'step_{i:04d}').is_dir()]
        failures.extend(f'Missing frequency directory: {name}' for name in missing)
        if len(step_dirs) > expected:
            failures.append('More step directories than the saved omega_steps')

    for step_dir in step_dirs:
        try:
            rows.append(extract_frequency_step(step_dir, site, mode))
        except ValueError as exc:
            failures.append(str(exc))

    if failures and not allow_incomplete:
        raise ValueError('Extraction refused (use --allow-incomplete for partial):\n' + '\n'.join(failures))
    if not rows:
        raise ValueError('No valid completed frequencies')

    rows.sort(key=lambda r: r['omega'])
    if len({r['omega'] for r in rows}) != len(rows):
        raise ValueError('Duplicate frequencies; refusing to silently combine results')

    base = Path(output_base).expanduser().resolve() if output_base else folder / 'data/xas_spectrum.csv'
    if base.suffix.lower() != '.csv':
        raise ValueError('Output base path must end in .csv')

    num_baths, hubbard_u = read_physics_identity(folder)
    tag = format_output_tag(folder, physics=(num_baths, hubbard_u))
    output_csv = append_tag_to_path(base, tag)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        'source': str(folder),
        'selected_site': site,
        'complete': not failures,
        'NumberOfBathPoints': num_baths,
        'HubbardU': hubbard_u,
        'output_tag': tag,
        'energy_convention': meta.get('energy_convention', {
            'full_bandwidth': None, 'energy_unit': 'unknown for this archived input',
        }),
        'expected_steps': expected if expected is not None else len(step_dirs),
        'extracted_steps': len(rows),
        'failures': failures,
        'negative_intensity_points': sum(r['intensity'] < -1e-10 for r in rows),
        'selection': 'last matching site measurement from normally completed solve; not a convergence proof',
        'normalization': 'single reported channel; 1/pi; no dipole or spin factor',
        'frequency_reference': 'unchanged input frequency; initial-state energy reference not certified',
    }
    output_csv.with_suffix('.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    return output_csv, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('xas_dir', type=Path, help='XAS folder containing step_NNNN directories')
    parser.add_argument('--output', type=Path, help='CSV base path (default: XAS_DIR/data/xas_spectrum.csv)')
    parser.add_argument('--site', type=int, default=0, help='measured impurity site')
    parser.add_argument('--mode', choices=('auto', 'real', 'complex'), default='auto',
                        help='P2 arithmetic convention')
    parser.add_argument('--allow-incomplete', action='store_true',
                        help='write partial spectrum and record omissions in JSON')
    args = parser.parse_args()

    try:
        output_csv, summary = extract_xas_spectrum(
            args.xas_dir, args.output, args.site, args.mode, args.allow_incomplete,
        )
    except (ValueError, OSError) as exc:
        parser.exit(1, f'Error: {exc}\n')

    print(f"Wrote {output_csv} ({summary['extracted_steps']}/{summary['expected_steps']} frequencies)")
    if summary['negative_intensity_points']:
        print('WARNING: negative intensities found; inspect raw overlaps and conventions.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
