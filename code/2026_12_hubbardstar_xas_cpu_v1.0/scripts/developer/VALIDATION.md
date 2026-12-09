# Audit and validation — cpu_v1.0

## Current bandwidth convention: W=1

New DMFT inputs now use full bandwidth W=1, D=0.5, t=0.25. Initialization is
normalized on the expanded bath to sum(V_i^2)=1/16. Suggested beta is 128,
bath-energy maximum 0.5, real grid -2 to +2, and real half-width eta=0.05
(Figure 2 bottom row; FWHM=0.1). Explicit
U/frequency/broadening inputs are not automatically rescaled. DmftTolerance stays
1e-6. Existing W=2 runs and archived fixtures were not altered.

Checks after this change:

- 54 rendered combinations: Nb=3,11,31; U=0,0.25,...,2; eta=0.005 and 0.05.
  Verified the bandwidth descriptor, particle sectors, mirrored bath energies,
  hybridization normalization and unchanged explicitly supplied U.
- Three-folder generation with NERSC batch files using a fake executable;
  no solver execution or sbatch submission.
- 29 applicable generation, launcher, XAS, extraction and NERSC queue/batch
  regression tests passed. Four historical W=2/default-value assertions were
  excluded, not silently treated as passing under new units.
- Known W=2 DMFT inputs and XAS sources are rejected; new manifests record W=1,
  D=0.5 and t=0.25. Three-folder CLI generation with beta=256/Matsubaras=256 was checked.
- Notebook tests displayed equivalent W=2 and W=1 real-axis tables identically
  using omega/W and W*G, with -Im G and no 1/pi. Verified real-axis filename
  detection, unchanged source data and no saved images.

The 33-test results below predate the W=1 change. Archived W=2 normalization,
reference-bath and default-value assertions need rescaling before rerunning that
whole suite against this convention. These are generator checks, not validation
of a converged DMRG reproduction of Figure 2.

## Historical development checks

This scripts-only snapshot excludes tests and results. The regression suite and
fixtures remain in `code/2026_12_hubbardstar_xas/tests/`. It was run against the
v1.0 scripts using a temporary test tree; 33 tests passed. Historical paths and
commands below describe the development checks, not files bundled in this version.

The XAS helper and restart driver have been merged into
`my_hubbard_star_xas_cv.py`. The 33-test suite passed against the merged code;
the old helper import name was aliased to the merged module only inside the
temporary test process. No compatibility script is bundled. The independent ED
benchmark script was removed from v1.0; earlier results remain in the unversioned
development directory. This cleanup does not add native solver validation.

## Sources inspected

- Existing scaffold, including config, input generator and build notes.
- `r_rtcvsttc/code/2026_12_hubbard_chain_localandtwotime_forwardandbackward_cpu_v3.2/`:
  `WORKFLOW.md`, shared `dmrg_config.py`, ground-state driver and layout.
- `code/dmrgpp/cincuenta/jobs/garcia2004_star/`: README, five inputs,
  `run_case.sh`, `slurm_job.sh`, `summarize_runs.py`.
- Cincuenta `src/AndersonFunction.h` bath expansion and `src/DmftSolver.h`
  centered chemical-potential guard; Cincuenta build README.

All source/reference trees were inspected read-only.

## Initial scaffold issues corrected

- Nb=7 CV sweeps incorrectly used 128 instead of the reference 256 states.
- Nonzero chemical potential was offered even though the centered symmetric
  Cincuenta solver rejects it. It is now explicitly fixed at zero.
- Sweep counts, GS/CV states were conflated or hidden; now separately prompted.
- Zero/negative/nonfinite inputs and arbitrary truncation strings were accepted.
  Validation now rejects invalid ranges and unsafe strings.
- Second-resolution directory names collided. Allocation now uses microseconds,
  exclusive mkdir, and collision suffixes.
- Missing solver binaries silently produced dangling links. Now checked first.
- Partial writes could leave misleading run directories. Failed new writes roll back.
- Shared cluster configuration and saved parameter metadata were missing.
- Documentation implied a closer match than existed: v3.2 GS copies its binary;
  the requested new workflow deliberately links instead.

## Automated checks performed

`python3 -m unittest discover -s tests -v`: 33 tests passed.

Bath-list CLI generation is tested for independent folders and per-bath NERSC
scripts, scalar metadata per run, and rejection of invalid/duplicate counts before
generation. DMFT data and XAS extraction names now append bath count, U and a
UTC timestamp; tests verify those tags, preserved table contents and raw logs.

Additional XAS checks now cover generated restart inputs, core-hole shifts on both
spin potentials, frequency grids and response extraction. See
`diagnostics/XAS_CHECKS.md` for the archived-log extraction and the independently
calculated four-site exact-diagonalization benchmark. Neither establishes native
DMRG validation of the changed-Hamiltonian restart.

Current interface: command-line values, with no interactive prompts or confirmation.
Bath count and U are positional; other settings are flags. `--help` shows their
explanations and independent defaults. Historical Garcia inputs are explicit
renderer regression fixtures, not runtime presets.

- Semantic comparison of every emitted key against **all five** reference inputs
  after explicitly supplying their individual settings,
  including types/assignment form, sweep matrices, sectors, options, output names,
  Matsubara grids and real grids. Bath entries compared within rounding precision.
- Expansion matching the indexing in `AndersonFunction.h` for Nb=3,5,7,9,11,15,21:
  vector lengths, zero/mirrored energies, expanded hybridization sum 1/4.
- Rejection of invalid counts, nonfinite values, invalid weights, nonpositive grids,
  invalid truncation strings and negative broadening-related parameters.
- CLI argument validation and help coverage; complete generation with closed stdin,
  without executable invocation. Invalid CLI arguments leave existing runs unchanged.
- Identical timestamps create distinct folders, correct relative executable links,
  intact input and manifest files.
- Missing executable creates no output tree.
- Simulated link failure removes the partial new run folder.

These tests use temporary fake executables **without launching them**. The assignment
checker is a restricted Python semantic/syntax check against the known reference
Ainur forms, **not Cincuenta's Ainur parser**.

## NERSC batch and queue checks

Local tests cover batch header/resources, bash syntax, sbatch working directory,
generation without submission, explicit submission with mocked sbatch, exclusive
one-rank XAS srun commands, bounded rolling slot refill, failed-task continuation,
skipping completed frequencies and archiving failed outputs on resume. No actual
Slurm submission was performed. See `NERSC_WORKFLOW.md` for commands and runtime
limitations. Runtime modules/MPI, placement, filesystem locking and wall-time
resumption still require NERSC testing.

## Not validated / remaining decisions

- No Cincuenta executable, MPI launcher or scheduler was invoked. Native Ainur
  parsing and solver connectivity remain untested. The generated syntax mirrors
  the reference syntax; that is not a claim of native parser certification.
- No DMFT convergence, physical accuracy, truncation convergence, scaling,
  real-axis spectra, or XAS behavior was validated.
- Confirm the target cluster, executable build, compiler/MPI/modules, account,
  CPU/GPU placement and scheduler resources before adding launch/build automation.
- Prompt suggestions are independent of bath size, not independently tuned settings.
- Tests also verify that bath count cannot silently select other settings and that
  every parameter is documented in `--help` with optional defaults displayed.
- Fixed model choices are intentional. Doping, even baths, unequal sectors,
  alternate lattices and custom nonuniform initial baths need a separate design.
- `manifest.json` records generation metadata. The separate opt-in launcher now
  records execution provenance, checksums and status in Garcia-style `manifest.txt`.
- Mocked launch tests verify command/log naming, stdout/stderr capture, successful
  and failed exit statuses, and refusal to overwrite outputs. No actual MPI solver
  execution has been tested; Green-function outputs are produced only by Cincuenta.
