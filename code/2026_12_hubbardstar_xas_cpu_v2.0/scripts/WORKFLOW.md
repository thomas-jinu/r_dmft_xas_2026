# Hubbard-star CPU workflow — cpu_v2.0

This version contains only `scripts/`, including its documentation. Run the
commands below from `code/2026_12_hubbardstar_xas_cpu_v2.0/`. Existing runs, diagnostics
and regression tests remain in the unversioned sibling directory. Use
`--output-dir /path/to/runs` for DMFT generation to keep this source snapshot clean.

## What's new in cpu_v2.0

- **`--bath-spacing linear|quadratic`** in `generate_cincuenta_input.py`: optional
  quadratic initial bath spacing ($\epsilon_i = E_{\max}(i/m)^2$) with Bethe-weighted
  $V_i$ (normalized to $\sum V_i^2 = 1/16$) to cluster initial poles near $\omega = 0$
  for large $N_b$ (e.g., `31`).
- **`--init-bath-from PATH`** in `generate_cincuenta_input.py`: warm-start
  `InitBathVector` from a previous converged run folder or `testout.ain` (same $N_b$,
  $W = 1$) for adiabatic continuation in $U$ near the Mott transition.
- **`output/` folder with automatic convergence reports:** replaces `data/` for
  DMFT runs. `run_cincuenta.py` collects tagged Green-function tables into `output/`
  and automatically writes `output/convergence_report_<tag>.{txt,json}` with DMFT
  self-energy error history, bath $\sum V_i^2$ vs. $1/16$, spectral sum rule, and
  particle–hole symmetry diagnostics, alongside a ready-to-run `output/plot_lattice_g.ipynb`.
- **`scripts/post_process/dmft_check.py`**: standalone version of the same
  convergence and physics check (supports both `output/` and older `data/` runs).
- **Perlmutter CPU binding & Kokkos threads**: `--threads-per-task` (defaulting to
  `cpus-per-task // 2` on NERSC), `KOKKOS_NUM_THREADS` exported alongside
  `OMP_NUM_THREADS`, and validation enforcing even `--cpus-per-task` on `--cluster nersc`.

Input-generation infrastructure for the Garcia–Hallberg–Rozenberg equilibrium
star-bath DMFT calculation, with a separate restart-based local correction-vector
setup adapted from `cincuenta_runs/xas_cv.py`. An optional final-state core-hole
attraction is supported, but native DMRG validation of that response remains open.
The star bath is not an exact reproduction of the paper's continued-fraction chains.

## Layout

- `scripts/cincuenta_config.py`: shared executable profiles, cluster metadata,
  precision and safe timestamped run allocation.
- `scripts/common/nersc_workflow.py`: shared NERSC resources, modules, batch generation and submission.
- `scripts/common/output_naming.py`: shared physics identifiers and timestamped data names;
  copied alongside each DMFT launcher.
- `scripts/hubbard_star/run_xas.py`: standalone rolling frequency queue, copied into XAS/.
- `scripts/hubbard_star/generate_cincuenta_input.py`: command-line arguments,
  independent defaults, validation, bath initialization, explicit Ainur input
  blocks and run-folder generation in one sectioned script.
- `scripts/hubbard_star/my_hubbard_star_xas_cv.py`: explicit DMFT restart +
  `testout.ain` to frequency-resolved `XAS/` inputs. See
  [XAS_CV.md](hubbard_star/XAS_CV.md) for commands and physics limitations.
  This single script contains CLI validation, model reading, core-hole shifts,
  CV input construction and folder/batch generation.
- `scripts/post_process/xas_process.py`: extract per-frequency XAS overlaps and spectral intensity.
- `scripts/post_process/dmft_check.py`: quick post-run DMFT convergence, sum-rule, hybridization, and symmetry check.
- `scripts/DMFT_PARAMETERS.md`: parameter-selection guide, Matsubara scaling rules, and troubleshooting checklist.
- `scripts/plots/plot_lattice_g.ipynb`: display Re G and -Im G inline in full-bandwidth
  units; defaults to real-frequency impurity data for Figure 2 and labels standard
  filenames automatically. No images are saved; see [plots/README.md](plots/README.md).
- `scripts/build/`: build notes; no assumed cluster build commands.
- Regression tests are retained outside this scripts-only snapshot, under
  `../2026_12_hubbardstar_xas/tests/` relative to the version root.

Like v3.2, model-specific scripts use a shared configuration and place new run
folders directly in the project root by default. Unlike the reference ground-state
script (which copies its binary), this workflow uses the requested **relative symlink**.
Moving a run alone can break that link; replacing the shared binary changes what it
will execute. The link is not an immutable executable snapshot.

## Generate inputs

From this project directory (Python >=3.11; standard library only):

```bash
CINCUENTA_EXE=/absolute/path/to/cincuenta \
  python3 scripts/hubbard_star/generate_cincuenta_input.py 11 2.5 \
    --matsubaras 64 --cv-kept-states 300
```

Edit `CINCUENTA_EXECUTABLES` in `scripts/cincuenta_config.py` or override with
`CINCUENTA_EXE`. `--cluster nersc` selects an explicitly configured NERSC binary
and generates a batch script; `--submit` additionally submits it. Account, modules
and CPU resources are configured separately. See [NERSC_WORKFLOW.md](NERSC_WORKFLOW.md)
for DMFT MPI and the rolling parallel XAS queue. Local behavior remains generation-only.

`--output-dir PATH` overrides the run parent; otherwise `RUNS_DIR` or the project
root is used. Relative paths are interpreted from the invoking working directory.

Supply one bath count or a comma-separated list, then U, as the first two arguments:

```bash
python3 scripts/hubbard_star/generate_cincuenta_input.py 7,11,15 2.5
```

This creates three independent timestamped folders. The same explicitly selected
solver settings apply to each; no bath-size profile is used. Invalid or duplicate
bath counts are rejected before generation. With NERSC, each folder gets its own
batch script; `--submit` submits one DMFT job per bath count after all are generated.

Set other values
with named flags, e.g. `--gs-sweeps 3 --omega-total 257 --omega-step 0.03125`.
Use `--help` for every parameter's explanation, constraints and displayed default.
There are no interactive prompts or confirmation questions. Omitted optional
flags use independent suggestions; changing Nb does not select a profile or
silently change other settings. Defaults are not convergence recommendations.

Physics restrictions are displayed rather than offered as misleading editable
fields: Bethe full bandwidth W=1 (D=0.5, t=0.25), centered ChemicalPotential=0,
DMRG, impurity site zero,
particle-hole-symmetric fit, half filling and equal spin sectors. Solver options
and GS/CV flags remain those of the reference jobs. Even bath sizes are excluded
by this equal-spin half-filled workflow, not by a general limitation of Cincuenta.

The input is printed and a new run folder is generated without confirmation.
Invalid arguments and missing/non-executable solvers are rejected before creating
a run directory. Input generation requires a valid executable so it cannot
silently create a dangling link.

Each run contains:

- `input.ain`
- `cincuenta`: relative symlink to the configured executable
- `manifest.json`: selected parameters, resolved executable path, precision,
  creation time and cluster metadata; status `generated_only` (generation record)
- `run_cincuenta.py`: separate launcher copied into the run folder
- `output_naming.py`: standalone launcher's data-naming helper

UTC timestamps include microseconds; atomic directory creation plus a suffix
handles identical timestamps without overwriting existing runs. Partial new run
folders are removed on write/link failure. The input-generation driver never
runs a solver or invokes MPI itself. Submission occurs only with explicit `--submit`.

## Run later — Garcia-compatible outputs

From a newly generated run directory, explicitly invoke:

```bash
python3 run_cincuenta.py 32  # choose the MPI rank count for your allocation
```

The launcher uses `srun` inside Slurm (`SRUN_ARGS` supplies placement options),
otherwise `mpiexec` (`MPIEXEC` and `MPIEXEC_NFLAG` can override it). It always uses
MPI, including for one rank, and calls `./cincuenta -f input.ain -p 12 -l cincuenta.log`
with the saved precision (12 by default).

Output names match the Garcia job:

- `cincuenta.log`: solver log requested via `-l`.
- `launcher.log`: complete merged stdout/stderr; also streamed to the terminal.
- `manifest.txt`: rank count, command, UTC start/end, elapsed seconds, exit status,
  input/executable SHA256, Git provenance when available, and relevant environment.
- `data/gimp_dmrg_Nbaths=11_U=2.5_<timestamp>.txt`,
  `data/latticeG_dmrg_Nbaths=11_U=2.5_<timestamp>.txt`,
  `data/gimp_dmrg_real_Nbaths=11_U=2.5_<timestamp>.txt`:
  generated by Cincuenta and moved unchanged into `data/` after solver exit.
  All three share one collection timestamp; `manifest.json` records the filename map.
  Tables are collected even after an unsuccessful solver exit and may be partial;
  always inspect `manifest.txt`. Native intermediate DMRG files stay at run root.

New run folders are named `Star_Nbaths=11_U=2.5_<UTC timestamp>`. This data layout
applies to newly generated launchers; existing folders/launchers are not modified.
The original Garcia summarizer expects tables at run root and is not directly
compatible with this new tagged `data/` layout. Raw log filenames stay unchanged.
XAS extraction similarly writes `data/xas_spectrum_Nbaths=..._U=..._<timestamp>.csv`
and a matching JSON; the timestamp is the extraction time, not the DMFT start time.

Existing output/log files block relaunch to avoid overwriting prior results.
Unlike the old Garcia terminal filter, this launcher displays the entire stream;
`launcher.log` remains unfiltered in both workflows. `manifest.json` is generation
metadata; execution status belongs to `manifest.txt`, as in the Garcia jobs.
NERSC CPU batch submission and module loading are supported via `--cluster nersc`
and optional `--submit`; see [NERSC_WORKFLOW.md](NERSC_WORKFLOW.md).

## Bath initialization

For Nb=2m+1, `InitBathVector` holds m+1 independent hybridizations followed by
m positive energies. For W=1, defaults use V=1/(4 sqrt(Nb)), with positive
energies 0.5*i/m for i=1..m. `BathEnergyMax` changes the initial energy range,
not the fixed W=1 lattice bandwidth.
Cincuenta's `AndersonFunction.h` expands these to

- hybridizations `(V[0:m+1], V[0:m])`, so `2 sum(V[0:m]^2)+V[m]^2=1/16`;
- energies `(e[0:m], 0, -e[0:m])`.

Thus the star contains the zero-energy bath site and mirrored partners. The
hybridization normalization is on the **expanded bath**, not on the independent
input vector. Full-precision values differ from the reference's ten-digit values
after the historical W=2 reference inputs are rescaled to W=1 (hybridizations
and bath energies divided by two). The energy normalization and hybridization sum are
distinct conditions; changing energies does not impose an extra sum-of-energies fit.

## Lu et al. (2014), Figure 2 comparison

The current comparison uses bath counts **3, 11 and 31**. They remain CLI inputs,
not solver profiles. For example, at U/W=1.25, top-row broadening:

```bash
python3 scripts/hubbard_star/generate_cincuenta_input.py 3,11,31 1.25 \
  --omega-delta 0.005 --cluster nersc
```

Use `--omega-delta 0.05` for the bottom-row broadening. These are Lorentzian
half-widths (paper FWHM 0.01 and 0.1). The figure uses U=0,0.25,...,2 and plots
`-Im G_imp(omega)`, without a 1/pi factor; compare `gimp_dmrg_real`, not Matsubara
lattice G. The paper uses optimized ED and real-pole self-consistency, whereas
this workflow uses DMRG and Matsubara bath fitting. Match physics/units and check
numerical convergence; identical bath count alone does not reproduce their method.

New DMFT inputs use `LatticeGf="energy,semicircular,1"`. Suggested defaults are
beta=128, bath-energy maximum 0.5, real grid -2 to +2 with 257 points, and eta=0.05.
The default eta matches Figure 2's bottom row (FWHM=0.1). Select 0.005 for the top
row (FWHM=0.01), and use a sufficiently fine frequency grid.
User-entered U, frequencies, Q and broadening are never automatically rescaled.
The shared convention is declared in `scripts/cincuenta_config.py` and saved in
new manifests. The DMFT launcher rejects W=2 inputs rather than silently mixing
conventions. XAS preserves the source Hamiltonian and rejects a known W=2 source;
if old metadata is unavailable its units are recorded as unverified.
`DmftTolerance` remains 1e-6. Historical runs and templates are unchanged; do not
mix their old W=2 values with new W=1 values without converting units.

## Checks and limitations

```bash
python3 scripts/hubbard_star/generate_cincuenta_input.py --help
```

No tests or generated outputs are bundled in this scripts-only snapshot.
No production calculations or changes to the existing `dmrgpp` tree are needed.
