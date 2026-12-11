#!/usr/bin/env python3
"""Convergence and physics diagnostics for a Cincuenta DMFT run.

Can be run directly (`python3 scripts/post_process/dmft_check.py RUN_DIR`) or
imported by `run_cincuenta.py` to write `output/convergence_report_<tag>.{txt,json}`.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
from pathlib import Path

TARGET_HYBRIDIZATION_SUM = 1.0 / 16.0  # Bethe W = 1: (W/4)^2 = 0.0625


def read_real_gf(path: Path) -> list[tuple[float, float, float]]:
    rows = []
    for num, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        fields = line.split('#', 1)[0].split()
        if not fields:
            continue
        if len(fields) != 3:
            raise ValueError(f'{path}:{num}: expected 3 columns (omega, Re G, Im G)')
        vals = tuple(float(f.replace('D', 'e').replace('d', 'e')) for f in fields)
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f'{path}:{num}: nonfinite value')
        rows.append(vals)
    if len(rows) < 2:
        raise ValueError(f'{path}: need at least two frequency points')
    rows.sort(key=lambda r: r[0])
    return rows


def find_real_gf(run_dir: Path) -> Path | None:
    for sub in ('output', 'data'):
        sub_dir = run_dir / sub
        if sub_dir.is_dir():
            matches = sorted(sub_dir.glob('gimp_dmrg_real*.txt'))
            if matches:
                return matches[-1]
    direct = run_dir / 'gimp_dmrg_real.txt'
    return direct if direct.is_file() else None


def read_bath_diagnostics(run_dir: Path) -> dict | None:
    testout = run_dir / 'testout.ain'
    if not testout.is_file():
        return None
    clean = '\n'.join(line.split('#', 1)[0] for line in testout.read_text(encoding='utf-8').splitlines())
    m_v = re.search(r'(?:^|;)\s*(?:vector\s+)?dir0:Connectors\s*=\s*([^;]+);', clean)
    if not m_v:
        return None
    connectors = [float(v) for v in ast.literal_eval(m_v.group(1).strip())]
    sum_v2 = sum(v * v for v in connectors)
    rel_err = (sum_v2 - TARGET_HYBRIDIZATION_SUM) / TARGET_HYBRIDIZATION_SUM

    info: dict = {
        'num_baths': len(connectors),
        'sum_V2': sum_v2,
        'target_sum_V2': TARGET_HYBRIDIZATION_SUM,
        'sum_V2_rel_error': rel_err,
        'V_min': min(abs(v) for v in connectors),
        'V_max': max(abs(v) for v in connectors),
    }

    m_e = re.search(r'(?:^|;)\s*(?:vector\s+)?potentialV\s*=\s*([^;]+);', clean)
    if m_e:
        potentials = [float(x) for x in ast.literal_eval(m_e.group(1).strip())]
        nb = len(connectors)
        if len(potentials) >= nb + 1:
            bath_e = potentials[1 : nb + 1]
            nonzero_e = [abs(e) for e in bath_e if abs(e) > 1e-12]
            info['bath_energy_min_abs'] = min(nonzero_e) if nonzero_e else 0.0
            info['bath_energy_max_abs'] = max(abs(e) for e in bath_e)

    return info


def parse_scf_errors(run_dir: Path) -> dict:
    """Parse DMFT self-consistency convergence and per-iteration errors from logs."""
    combined = ''
    for name in ('cincuenta.log', 'launcher.log'):
        path = run_dir / name
        if path.is_file():
            combined += path.read_text(encoding='utf-8', errors='replace') + '\n'

    if not combined:
        return {'logs_found': False, 'converged': False, 'iterations': 0, 'errors': [], 'hit_max_iter': False}

    # Prefer structured scf_error lines; fall back to stdout SelfConsistLoop lines.
    scf_matches = re.findall(r'scf_error\s+iter=(\d+)\s+error=([-+0-9.eE]+)', combined)
    if scf_matches:
        errors = [float(err) for _, err in scf_matches]
    else:
        errors = [float(err) for err in re.findall(r'SelfConsistLoop\s+error=([-+0-9.eE]+)', combined)]

    conv_match = re.search(r'Converged after\s+(\d+)\s+iterations(?:;\s*error=([-+0-9.eE]+))?', combined)
    unconv_match = re.search(r'I did\s+(\d+)\s+iterations;\s*but error=([-+0-9.eE]+)', combined)
    hit_max_iter = bool(re.search(r'MinParamsMaxIter|maximum number of iterations|stalled', combined, re.IGNORECASE))

    converged = conv_match is not None
    iterations = int(conv_match.group(1)) if conv_match else (int(unconv_match.group(1)) if unconv_match else len(errors))
    final_error = (
        float(conv_match.group(2)) if (conv_match and conv_match.group(2))
        else (float(unconv_match.group(2)) if unconv_match else (errors[-1] if errors else None))
    )

    return {
        'logs_found': True,
        'converged': converged,
        'iterations': iterations,
        'final_error': final_error,
        'errors': errors,
        'hit_max_iter': hit_max_iter,
    }


def spectral_diagnostics(rows: list[tuple[float, float, float]]) -> dict:
    integral = sum(
        0.5 * ((-im0) + (-im1)) * (w1 - w0)
        for (w0, _, im0), (w1, _, im1) in zip(rows, rows[1:])
    )
    spectral_weight = integral / math.pi

    by_omega = {round(w, 9): (re_g, im_g) for w, re_g, im_g in rows}
    max_ph_err = 0.0
    matched_pairs = 0
    for w, re_g, im_g in rows:
        if w < -1e-9:
            continue
        partner = by_omega.get(round(-w, 9))
        if partner is not None:
            re_m, im_m = partner
            max_ph_err = max(max_ph_err, math.hypot(re_g + re_m, im_g - im_m))
            matched_pairs += 1

    zero_pt = min(rows, key=lambda r: abs(r[0]))
    minus_im_g0 = -zero_pt[2] if abs(zero_pt[0]) <= 1e-6 else None

    return {
        'points': len(rows),
        'omega_min': rows[0][0],
        'omega_max': rows[-1][0],
        'spectral_weight': spectral_weight,
        'spectral_weight_error': spectral_weight - 1.0,
        'max_ph_error': max_ph_err if matched_pairs else None,
        'matched_pairs': matched_pairs,
        'minus_im_g0': minus_im_g0,
    }


def analyze_run(run_dir: Path | str) -> dict:
    """Collect execution, DMFT convergence, bath hybridization, and spectral metrics."""
    folder = Path(run_dir).expanduser().resolve(strict=True)
    if not folder.is_dir():
        raise ValueError(f'Not a directory: {folder}')

    manifest_json = folder / 'manifest.json'
    params = json.loads(manifest_json.read_text(encoding='utf-8')).get('parameters', {}) if manifest_json.is_file() else {}

    manifest_txt = folder / 'manifest.txt'
    exit_status = 'missing'
    elapsed_seconds = None
    if manifest_txt.is_file():
        txt = manifest_txt.read_text(encoding='utf-8')
        statuses = re.findall(r'^exit_status=(.*)$', txt, re.MULTILINE)
        exit_status = statuses[-1].strip() if statuses else 'unknown'
        elapsed = re.findall(r'^elapsed_seconds=(.*)$', txt, re.MULTILINE)
        elapsed_seconds = int(elapsed[-1].strip()) if elapsed else None

    scf = parse_scf_errors(folder)
    bath = read_bath_diagnostics(folder)

    gf_path = find_real_gf(folder)
    spectral = spectral_diagnostics(read_real_gf(gf_path)) if gf_path is not None else None
    if spectral is not None and gf_path is not None:
        spectral['file'] = str(gf_path.relative_to(folder))

    warnings: list[str] = []
    if exit_status != '0':
        warnings.append(f'Solver exit_status={exit_status}')
    if scf['logs_found'] and not scf['converged']:
        warnings.append('DMFT self-consistency did NOT reach DmftTolerance')
    if scf['hit_max_iter']:
        warnings.append('Bath minimizer warned about MaxIter or stalled')
    if bath is not None and abs(bath['sum_V2_rel_error']) > 0.10:
        warnings.append(
            f"Bath sum(V^2)={bath['sum_V2']:.5f} deviates {bath['sum_V2_rel_error']:+.1%} "
            'from 1/16=0.0625 (check FicticiousBeta vs Nb)'
        )
    if spectral is None:
        warnings.append('gimp_dmrg_real file is missing')
    else:
        if abs(spectral['spectral_weight_error']) > 0.05:
            warnings.append(f"Spectral weight {spectral['spectral_weight']:.4f} deviates >5% from 1.0")
        if spectral['max_ph_error'] is not None and spectral['max_ph_error'] > 1e-3:
            warnings.append(f"Particle-hole symmetry error {spectral['max_ph_error']:.2e} > 1e-3")

    return {
        'run': folder.name,
        'status': 'PASS' if not warnings else 'WARN',
        'exit_status': exit_status,
        'elapsed_seconds': elapsed_seconds,
        'dmft_tolerance': params.get('DmftTolerance'),
        'dmft_max_iterations': params.get('DmftNumberOfIterations'),
        'scf': scf,
        'bath': bath,
        'spectral': spectral,
        'warnings': warnings,
    }


def format_report(report: dict) -> str:
    lines = [
        f"Run:               {report['run']}",
        f"Overall status:    {report['status']}",
        f"exit_status:       {report['exit_status']}"
        + (f"  ({report['elapsed_seconds']} s)" if report['elapsed_seconds'] is not None else ''),
    ]

    scf = report['scf']
    if scf['logs_found']:
        tol = report.get('dmft_tolerance')
        tol_note = f'  (target < {tol:g})' if tol is not None else ''
        max_it = report.get('dmft_max_iterations')
        it_note = f"/{max_it}" if max_it is not None else ''
        state = 'CONVERGED' if scf['converged'] else 'NOT CONVERGED'
        lines.append(f"dmft_status:       {state} after {scf['iterations']}{it_note} iterations")
        if scf['final_error'] is not None:
            lines.append(f"dmft_final_error:  {scf['final_error']:.3e}{tol_note}")
        if scf['errors']:
            tail = ', '.join(f'{e:.2e}' for e in scf['errors'][-5:])
            lines.append(f'dmft_last_errors:  [{tail}]')
    else:
        lines.append('dmft_status:       logs missing')

    bath = report['bath']
    if bath is not None:
        lines.append(
            f"bath_sum_V2:       {bath['sum_V2']:.6f}  "
            f"(target: {bath['target_sum_V2']:.4f}, err: {bath['sum_V2_rel_error']:+.1%})"
        )
        if 'bath_energy_max_abs' in bath:
            lines.append(
                f"bath_energy_range: |e| in [{bath['bath_energy_min_abs']:.4g}, "
                f"{bath['bath_energy_max_abs']:.4g}]  (Nb={bath['num_baths']})"
            )
    else:
        lines.append('bath_sum_V2:       testout.ain missing')

    spec = report['spectral']
    if spec is not None:
        lines.append(f"real_gf_file:      {spec['file']}")
        lines.append(f"omega_grid:        [{spec['omega_min']:g}, {spec['omega_max']:g}] ({spec['points']} pts)")
        lines.append(
            f"spectral_weight:   {spec['spectral_weight']:.6f}  "
            f"(target: 1.0, err: {spec['spectral_weight_error']:+.4f})"
        )
        if spec['max_ph_error'] is not None:
            lines.append(f"ph_symmetry_err:   {spec['max_ph_error']:.3e}  ({spec['matched_pairs']} +/-w pairs)")
        if spec['minus_im_g0'] is not None:
            lines.append(f"-Im G(0):          {spec['minus_im_g0']:.4f}")
    else:
        lines.append('real_gf_file:      missing')

    if report['warnings']:
        lines.append('Warnings:')
        lines.extend(f'  - {msg}' for msg in report['warnings'])

    return '\n'.join(lines) + '\n'


def write_report(run_dir: Path | str, tag: str | None = None) -> tuple[Path, Path, dict]:
    """Write convergence_report[_<tag>].{txt,json} inside run_dir/output/."""
    folder = Path(run_dir).expanduser().resolve(strict=True)
    out_dir = folder / 'output'
    out_dir.mkdir(exist_ok=True)

    report = analyze_run(folder)
    stem = f'convergence_report_{tag}' if tag else 'convergence_report'
    txt_path = out_dir / f'{stem}.txt'
    json_path = out_dir / f'{stem}.json'

    txt_path.write_text(format_report(report), encoding='utf-8')
    json_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return txt_path, json_path, report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, help='DMFT run directory')
    parser.add_argument('--write', action='store_true', help='also save report files into RUN_DIR/output/')
    args = parser.parse_args()
    try:
        report = analyze_run(args.run_dir)
        print(format_report(report), end='')
        if args.write:
            txt_path, _, _ = write_report(args.run_dir)
            print(f'Saved: {txt_path}')
        return 0 if report['exit_status'] == '0' else 1
    except (OSError, ValueError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
