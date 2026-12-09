# Restart-based correction-vector setup

From the workflow root:

```bash
python3 scripts/hubbard_star/my_hubbard_star_xas_cv.py \
  /path/to/run/modelgs.hd5 /path/to/run/testout.ain \
  -2 0.03125 129 \
  --eta 0.05 --core-hole-potential 1 \
  --finite-loops-cv 25 --kept-states 1000
```

Positional order:

1. DMFT ground-state `.hd5` checkpoint.
2. Matching `testout.ain` emitted by Cincuenta.
3. First CV frequency.
4. Positive frequency increment.
5. Number of frequencies, including the first point.

The endpoint is `begin + (steps-1)*increment`; the example covers -2 to +2 in W=1
units. All energies, Q and eta are entered in full-bandwidth units. Eta is a
Lorentzian half-width, so the default 0.05 means FWHM=0.1. This XAS model is not
part of Lu–Haverkort Figure 2; only its energy convention is shared.
`--help` explains all options and displays optional defaults. No repeated prompts.

`testout.ain` supplies the actual site count, geometry, hopping connectors,
interaction, onsite potentials and spin sectors. These are not hardcoded from a
particular Garcia case and are not refitted. The explicitly supplied checkpoint
is used even if the template's original RestartFilename differs. Select the
matching files carefully: this driver does not open the HDF5 checkpoint to certify
that its Hamiltonian matches the template, or verify DMFT convergence. In
particular, Cincuenta writes `testout.ain` during iterations, not only at convergence.

The generated structure beside the checkpoint is:

```text
XAS/
  testout.ain             # saved source model
  manifest.json          # parameters, source hash and restart location
  dmrg -> configured DMRG++ executable
  gs.hd5 -> supplied DMFT checkpoint
  data/omega_axis.txt
  step_0000/
    input.ain
    dmrg -> ../dmrg
    gs.hd5 -> ../gs.hd5
  step_0001/
    ...
```

An existing `XAS/` is never overwritten. All links are relative; moving the XAS
folder independently of its sources can break them. Shared sources are not modified.

By default this **only generates inputs**. `--run` explicitly executes independent
frequency solves; `--n-tasks` sets concurrency and `--cpus-per-task` sets OMP threads.
The DMRG++ executable is separate from Cincuenta and is configured in
`scripts/cincuenta_config.py`, overridden by `DMRG_EXE` or `--dmrg-executable`.
For NERSC use `--cluster nersc --ntasks N --nodes M --submit` to generate and
submit `XAS/batch_xas.slurm`. Omit `--submit` for generation only. The batch runs
`XAS/run_xas.py`, refilling each free frequency slot until all pending work has
been attempted. `--ntasks` and `--n-tasks` are aliases. See the project-level
`NERSC_WORKFLOW.md` for executable configuration, resources and resumption.

Execution retains each frequency's `launcher.log`, native DMRG outputs and
`exit_status.txt`. The frequency axis is in `data/`. Extract the final response with:

```bash
python3 scripts/post_process/xas_process.py /path/to/run/XAS
```

This writes `XAS/data/xas_spectrum_Nbaths=..._U=..._<timestamp>.csv` and a
matching diagnostics JSON. The tag identifies the model and extraction time. See
`../post_process/README.md` for the sign convention, completion requirements and
partial-run handling. Manual per-step command:

```bash
./dmrg -f input.ain -p 12 '<gs|c|P2>'
```

## Physics and validation limits

The original `cincuenta_runs/xas_cv.py` hardcodes an eight-site bath and applies
`identity[1]` and a creation operator on site zero, measuring `<gs|c|P2>`.
The new driver preserves that operator construction and its `[1,1]` loop triggers,
while using the supplied model and independently configurable sweep controls.
It removes duplicate assignments and does not inherit its hardcoded bath or
rounded frequency axis.

`--core-hole-potential Q` adds the attractive final-state term
`-Q*(n_up[0]+n_down[0])` by shifting both impurity entries of `potentialV` by -Q.
Bath potentials, hoppings, interaction and the initial checkpoint are unchanged.
The default Q=0 recovers the original no-core-hole construction. The source
`testout.ain` copy remains unchanged; generated frequency inputs contain the shift.

There is no explicit core orbital, dipole matrix element or photon-energy
calibration. The solver's handling of the initial state and initial energy when
restarting with a changed Hamiltonian still needs native DMRG validation. Calling
the directory XAS does not establish a fully validated physical XAS model.

`my_hubbard_star_xas_cv.py` is the sole setup entry point. It includes model
reading, validation, core-hole shifts, CV input generation and optional execution
or batch submission. The restart-based interface intentionally supports older
folders without a DMFT manifest; it records convergence as unknown. The supplied
checkpoint and template must be matched and checked for convergence by the user.

Generation tests cover bath/model preservation, restart links, grids, sweep
settings, duplicate source keys, refusal to overwrite, invalid arguments and
failed-run guards. Tests use placeholder checkpoints and never run a solver.
Native Ainur parsing, checkpoint compatibility and physical spectra remain
unvalidated for these XAS drivers.
