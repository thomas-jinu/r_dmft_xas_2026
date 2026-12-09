#!/usr/bin/env python3
"""Plot the real and imaginary parts of a three-column lattice Green function.

Usage:
  python3 scripts/plots/plot_lattice_g.py /path/to/latticeG_dmrg.txt

Columns: frequency, Re G, Im G. Values and signs are plotted unchanged.
The default axis is Matsubara frequency, as in Cincuenta's latticeG_dmrg output.
Requires matplotlib. Saves beside the input under plots/; no display is needed.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('lattice_g_file', type=Path, help='text file: frequency, Re G, Im G')
    parser.add_argument('--output', type=Path, help='figure path; default INPUT_DIR/plots/INPUT_STEM_real_imag.png')
    parser.add_argument('--axis', choices=('matsubara', 'real'), default='matsubara',
                        help='frequency-axis label only; no analytic continuation or conversion')
    parser.add_argument('--show', action='store_true', help='also open the figure (requires an interactive display)')
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Read the Green-function table
# ---------------------------------------------------------------------------

def read_green_function(path):
    rows = []
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        fields = line.split('#', 1)[0].split()
        if not fields:
            continue
        if len(fields) != 3:
            raise ValueError(f'{path}:{number}: expected frequency, Re G, Im G')
        try:
            row = tuple(float(field.replace('D', 'e').replace('d', 'e')) for field in fields)
        except ValueError as exc:
            raise ValueError(f'{path}:{number}: nonnumeric data') from exc
        if not all(math.isfinite(value) for value in row):
            raise ValueError(f'{path}:{number}: nonfinite data')
        rows.append(row)
    if len(rows) < 2:
        raise ValueError(f'{path}: at least two frequency points are required')
    rows.sort(key=lambda row: row[0])
    return tuple(zip(*rows))


# ---------------------------------------------------------------------------
# Plot — raw Re G and Im G, without normalization or sign changes
# ---------------------------------------------------------------------------

def plot_lattice_g(input_path, output=None, axis='matsubara', show=False):
    input_path = Path(input_path).expanduser().resolve(strict=True)
    frequency, real, imag = read_green_function(input_path)
    output = (Path(output).expanduser().resolve() if output else
              input_path.parent/'plots'/f'{input_path.stem}_real_imag.png')
    if output == input_path:
        raise ValueError('Output must not overwrite the input Green-function file')
    try:
        import matplotlib
        if not show:
            matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError('Install matplotlib in your Python environment: python3 -m pip install matplotlib') from exc

    figure, panels = plt.subplots(2, 1, sharex=True, figsize=(7, 6), constrained_layout=True)
    for panel, values, color, label in (
        (panels[0], real, 'tab:blue', r'$\mathrm{Re}\,G$'),
        (panels[1], imag, 'tab:orange', r'$\mathrm{Im}\,G$'),
    ):
        panel.plot(frequency, values, color=color, linewidth=1.5)
        panel.axhline(0, color='0.6', linewidth=0.6)
        panel.set_ylabel(label)
        panel.grid(alpha=0.25)
    panels[1].set_xlabel(
        r'Matsubara frequency $\omega_n$ (input units)' if axis == 'matsubara'
        else r'Real frequency $\omega$ (input units)'
    )
    figure.suptitle('Lattice Green function')
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=200)
        if show:
            plt.show()
    finally:
        plt.close(figure)
    return output


def main(argv=None):
    args = parse_args(argv)
    try:
        output = plot_lattice_g(args.lattice_g_file, args.output, args.axis, args.show)
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f'Error: {exc}')
    print(f'Saved: {output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
