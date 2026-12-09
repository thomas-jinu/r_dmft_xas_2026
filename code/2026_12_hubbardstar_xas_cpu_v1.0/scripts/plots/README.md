# Plot Green functions in Lu–Haverkort full-bandwidth units

Open `plot_lattice_g.ipynb` in Jupyter/VS Code, set `input_file`, and run all cells.
Despite its historical filename, the notebook handles both impurity and lattice
three-column Green-function tables.

For Figure 2 use **`gimp_dmrg_real_Nbaths=..._U=..._<timestamp>.txt`**. The notebook
defaults to the corresponding untagged filename as a placeholder, and displays
**Re G and -Im G without division by pi**. No image files or directories are saved.

`frequency_axis="auto"` recognizes standard filenames:

- `gimp_dmrg_real*`: real frequency, appropriate for Figure 2;
- `gimp_dmrg*` without `_real`, and `latticeG_dmrg*`: Matsubara frequency.

For an arbitrary filename set the axis explicitly. No analytic continuation is
performed. The figure title distinguishes standard impurity/lattice filenames.

## Bandwidth and normalization

`input_bandwidth=None` reads the source full bandwidth W from the run's `input.ain`
and/or `manifest.json`. For a downloaded standalone table without those files,
set `input_bandwidth=1` for a new run or `2` for an old W=2 run, based on its actual
input. Conflicting metadata is rejected rather than silently ignored.

To display paper units the notebook computes:

```text
frequency_display = frequency_input / W_input
G_display = W_input * G_input
```

Both axes must be converted, because G has inverse-energy units. Raw files and
arrays are unchanged. An old U=0.25, W=2 run still corresponds to paper U/W=0.125;
converting the plot does not turn it into the paper's U/W=0.25 model.

When available, U/W and eta/W are printed from the input. Figure 2's bottom row
requires eta/W=0.05 (FWHM/W=0.1); top row requires 0.005 (FWHM/W=0.01).

Requires matplotlib in the notebook kernel. Relative paths use the kernel working
directory, printed in the settings cell. The notebook is shipped without executed
outputs. Plot display/unit conversion is not a validation of DMFT convergence.
