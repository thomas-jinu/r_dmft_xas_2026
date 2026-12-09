# Plot lattice Green functions

From the CPU workflow root:

```bash
python3 scripts/plots/plot_lattice_g.py /path/to/latticeG_dmrg.txt
```

Input columns are frequency, Re G and Im G, separated by whitespace. The script
plots both raw components in separate panels, without a sign change or spectral
normalization. Blank lines and `#` comments are supported.

Default output is `INPUT_DIR/plots/INPUT_STEM_real_imag.png`. Thus any bath count,
U and timestamp already in the input filename are retained in the figure name.
The figure is saved without opening a window, so it works on a headless cluster.
Rerunning with the same input/output filename replaces that figure, not the input.

Options:

```bash
python3 scripts/plots/plot_lattice_g.py FILE --output figure.pdf
python3 scripts/plots/plot_lattice_g.py FILE --show
python3 scripts/plots/plot_lattice_g.py FILE --axis real
```

`latticeG_dmrg` is a **Matsubara-axis** output, so that is the default label.
`--axis real` changes the label only: use it only for a genuinely real-frequency
table. It does not perform analytic continuation. Frequency units are unchanged.

Requires matplotlib in the active Python environment (`python3 -m pip install
matplotlib`). `--show` additionally requires an interactive display.

Validation: a headless figure was generated from the archived lattice-G table;
input contents were unchanged. Default naming and malformed-input rejection
were checked using temporary fixtures.
