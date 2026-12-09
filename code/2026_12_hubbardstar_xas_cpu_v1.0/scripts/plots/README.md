# Plot lattice Green functions

Open `plot_lattice_g.ipynb` in Jupyter or VS Code. Set `input_file` in the
configuration cell to your lattice Green-function file, then run all cells.

Input columns: frequency, Re G, Im G (whitespace-separated). Blank lines and `#`
comments are supported. Re G and -Im G are displayed in separate panels, without division by pi. No plot files or output directories are created; input data is unchanged.

The default label is Matsubara frequency, appropriate for Cincuenta's
`latticeG_dmrg` output. `frequency_axis="real"` changes only the axis label;
it does not perform analytic continuation. Frequencies and units are unchanged; only the displayed imaginary part is negated.

Requires matplotlib in the notebook's Python kernel. Relative input paths are
interpreted from the kernel's working directory, printed by the configuration
cell. The notebook is shipped without executed outputs.
