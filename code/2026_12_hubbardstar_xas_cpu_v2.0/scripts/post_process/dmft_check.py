#!/usr/bin/env python3
"""Print a concise convergence and physics health check for a Cincuenta DMFT run.

Checks:
  1. Execution and DMFT self-consistency status (manifest.txt, cincuenta.log).
  2. Real-axis spectral sum rule: (-1/pi) * integral Im G(w) dw ~= 1.
  3. Particle-hole symmetry: max |G(w) + G(-w)*| on matched +/-w grid points.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path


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
    data_dir = run_dir / 'data'
    if data_dir.is_dir():
        matches = sorted(data_dir.glob('gimp_dmrg_real*.txt'))
        if matches:
            return matches[-1]
    direct = run_dir / 'gimp_dmrg_real.txt'
    return direct if direct.is_file() else None


def spectral_diagnostics(rows: list[tuple[float, float, float]]) -> dict:
    # Trapezoidal integral of -Im G(w) / pi.
    integral = 0.0
    for (w0, _, im0), (w1, _, im1) in zip(rows, rows[1:]):
        integral += 0.5 * ((-im0) + (-im1)) * (w1 - w0)
    spectral_weight = integral / math.pi

    # Match opposite frequencies w and -w within 1e-9 for particle-hole symmetry:
    # At half-filling, Re G(-w) = -Re G(w) and Im G(-w) = Im G(w) => G(w) + G(-w)* = 0.
    by_omega = {round(w, 9): (re_g, im_g) for w, re_g, im_g in rows}
    max_ph_err = 0.0
    matched_pairs = 0
    for w, re_g, im_g in rows:
        if w < -1e-9:
            continue
        partner = by_omega.get(round(-w, 9))
        if partner is not None:
            re_m, im_m = partner
            err = math.hypot(re_g + re_m, im_g - im_m)
            max_ph_err = max(max_ph_err, err)
            matched_pairs += 1

    return {
        'points': len(rows),
        'omega_min': rows[0][0],
        'omega_max': rows[-1][0],
        'spectral_weight': spectral_weight,
        'max_ph_error': max_ph_err if matched_pairs else None,
        'matched_pairs': matched_pairs,
    }


def check_run(run_dir: Path) -> int:
    folder = run_dir.expanduser().resolve(strict=True)
    if not folder.is_dir():
        raise ValueError(f'Not a directory: {folder}')

    print(f'Run: {folder.name}')

    # 1. Execution and DMFT convergence status.
    manifest_txt = folder / 'manifest.txt'
    exit_status = 'missing'
    if manifest_txt.is_file():
        statuses = re.findall(r'^exit_status=(.*)$', manifest_txt.read_text(encoding='utf-8'), re.MULTILINE)
        exit_status = statuses[-1].strip() if statuses else 'unknown'
    print(f'  exit_status:       {exit_status}')

    log_path = folder / 'cincuenta.log'
    if log_path.is_file():
        log_text = log_path.read_text(encoding='utf-8', errors='replace')
        conv_match = re.search(r'Converged after\s+\d+\s+\w+', log_text)
        iters = len(re.findall(r'scf_iteration_start|Iteration\s+\d+', log_text))
        hit_max_iter = bool(re.search(r'MinParamsMaxIter|maximum number of iterations', log_text, re.IGNORECASE))
        print(f"  dmft_convergence:  {conv_match.group(0) if conv_match else 'NOT converged'}")
        if iters:
            print(f'  dmft_iterations:   {iters}')
        if hit_max_iter:
            print('  WARNING:           bath minimizer may have hit MaxIter; inspect cincuenta.log')
    else:
        print('  cincuenta.log:     missing')

    # 2. Real-axis Green's function checks.
    gf_path = find_real_gf(folder)
    if gf_path is None:
        print('  gimp_dmrg_real:    missing')
        return 1

    diag = spectral_diagnostics(read_real_gf(gf_path))
    print(f'  real_gf_file:      {gf_path.relative_to(folder)}')
    print(f"  omega_grid:        [{diag['omega_min']:g}, {diag['omega_max']:g}] ({diag['points']} pts)")
    print(f"  spectral_weight:   {diag['spectral_weight']:.6f}  (target: 1.0)")
    if diag['max_ph_error'] is not None:
        print(f"  ph_symmetry_err:   {diag['max_ph_error']:.3e}  ({diag['matched_pairs']} +/-w pairs)")
    else:
        print('  ph_symmetry_err:   unavailable (grid has no matched +/-w pairs)')

    return 0 if exit_status == '0' else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, help='DMFT run directory')
    args = parser.parse_args()
    try:
        return check_run(args.run_dir)
    except (OSError, ValueError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
