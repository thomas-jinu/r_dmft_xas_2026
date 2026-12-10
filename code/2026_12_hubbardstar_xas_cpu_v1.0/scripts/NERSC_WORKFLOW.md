# NERSC CPU batch workflows — cpu_v1.0

Run these commands from `code/2026_12_hubbardstar_xas_cpu_v1.0/`. This document lives
inside `scripts/`; command paths remain relative to the version root. Supply
`--output-dir /path/to/runs` to keep generated DMFT runs outside this source snapshot.

## Configuration

Generate and submit on NERSC, where binaries, checkpoints and output paths exist:

```bash
export NERSC_CINCUENTA_EXE=/path/to/nersc/mpi/build/cincuenta
export NERSC_DMRG_EXE=/path/to/nersc/build/dmrg
```

Alternatively edit executable profiles in `scripts/cincuenta_config.py`.
`CINCUENTA_EXE`, `DMRG_EXE` and XAS `--dmrg-executable` explicitly override them.
There is deliberately **no guessed NERSC binary path**. Do not use a macOS binary.

Cincuenta **must be built with MPI enabled** for multi-rank runs. The currently
configured local build was diagnosed as MPI-disabled; batch generation does not
rebuild it or prove MPI capability. All ranks must use a consistent MPI stack.

Account, QoS, CPU constraint and module loads are centralized in
`scripts/common/nersc_workflow.py`. Initial account/QoS and modules mirror the RTC/TTC v3.2
CPU workflow: `m5228`, `regular`, PrgEnv-gnu/8.7.0, cray-mpich/9.1.0,
cray-libsci/26.03.0 and cray-hdf5/1.14.3.7. **Verify these against the actual build
and current NERSC module availability before submission.** Override account/QoS
with flags or `NERSC_ACCOUNT` / `NERSC_QOS`.

## DMFT — one MPI job

```bash
python3 scripts/hubbard_star/generate_cincuenta_input.py 3,11,31 1.25 \
  --cluster nersc --nodes 1 --ntasks 32 --cpus-per-task 2 --threads-per-task 1 \
  --walltime 02:00:00 --account m5228 --qos regular \
  --submit
```

This generates the timestamped run and `batch_dmft.slurm`, then calls `sbatch`
from the run directory. A comma-separated bath list, e.g. `3,11,31 1.25`,
creates one independent run and batch job per bath count; shared solver/resource
options apply to all, without implicit scaling. All folders are generated before
submission starts. If a later sbatch call fails, earlier submitted jobs are not
cancelled automatically. Omit `--submit` to generate everything without submission.
Submit later **from the run directory** with `sbatch batch_dmft.slurm`.

The batch script loads modules and runs `python3 run_cincuenta.py 32` once;
that launcher issues one `srun` using all 32 ranks. Cincuenta distributes its
frequency work internally. The ground state and DMFT updates are not independent
Slurm jobs. Existing logging and `data/` table collection are retained. The DMFT
launcher still refuses to overwrite existing results; DMFT restart/resubmission
is not implemented here.

## XAS — one allocation, a rolling queue of independent frequency solves

```bash
python3 scripts/hubbard_star/my_hubbard_star_xas_cv.py \
  /path/to/RUN/modelgs.hd5 /path/to/RUN/testout.ain \
  -2 0.03125 129 \
  --core-hole-potential 1 --eta 0.05 \
  --cluster nersc --nodes 2 --ntasks 32 --cpus-per-task 4 \
  --walltime 04:00:00 --account m5228 --qos regular \
  --submit
```

`my_hubbard_star_xas_cv.py` is the single XAS setup entry point.
`--ntasks` and `--n-tasks` are aliases for the XAS concurrency limit. `--run` and `--submit` are mutually exclusive; `--submit` requires NERSC.

Generation creates `XAS/run_xas.py` and `XAS/batch_xas.slurm`. Omit `--submit` for
batch generation only. The script allocates `nodes`, `ntasks`, and `cpus-per-task`
and starts the queue manager once (not once per MPI rank).

Each frequency launches:

```text
srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=C --cpu-bind=cores \
  ./dmrg -f input.ain -p 12 '<gs|c|P2>'
```

At most `--ntasks` frequencies run concurrently. As soon as one completes, its
slot takes the next pending frequency—there is no wait for an entire wave of
frequencies. This is **one Slurm allocation**, not a job array and not one sbatch
submission per frequency. Steps can be placed across all allocated nodes.
`OMP_NUM_THREADS=T` and `KOKKOS_NUM_THREADS=T` (where `T` is `--threads-per-task`,
defaulting to `cpus-per-task // 2` on NERSC); OpenBLAS/MKL default to one thread
to avoid nested threading.
CPU fit checks assume 128 physical cores / 256 logical CPUs per Perlmutter CPU
node: `--cpus-per-task` must be an even integer (2 logical CPUs per physical core
for `--cpu-bind=cores`), and `--threads-per-task` cannot exceed `cpus-per-task // 2`.

## Completion, errors and resumption

- Each frequency retains `launcher.log`, its native DMRG files and `exit_status.txt`.
- A completed step requires exit status 0 and the normal engine termination marker.
- A failed step does not stop the other queued frequencies. The queue exits nonzero
  after finishing the remaining work and records failures in `queue_status.json`.
- Failures are **not retried indefinitely** within the same job.
- A Slurm time limit stops the allocation: it does not magically extend wall time.
- To continue after wall time or fix/retry failures, resubmit the existing batch
  from `XAS/`: `sbatch batch_xas.slurm`. Do not regenerate the XAS folder.
- The batch always passes `--resume`: completed frequencies are skipped; prior
  outputs of pending/failed/interrupted frequencies are saved in
  `step_NNNN/attempts/<timestamp>/` before retrying from the original GS checkpoint.
- This is frequency-level resumption, **not** continuation from a partial CV sweep.
- An advisory file lock prevents two queue managers writing the same XAS folder;
  the OS releases it on process termination. The persistent lock file is harmless.
  The filesystem must support advisory `flock` locks.

Local execution also uses the same rolling queue:

```bash
cd RUN/XAS
python3 run_xas.py --ntasks 4 --cpus-per-task 2 --resume
```

After completion, run `scripts/post_process/xas_process.py /path/to/RUN/XAS` from
the workflow root. Failed/incomplete frequencies are rejected unless explicitly
allowed by the postprocessor.

## Validation status

Batch text generation and shell syntax, resource checks, correct sbatch working
directory, one-rank exclusive XAS srun commands, rolling slot refill, success
skipping and failed-output archiving are tested locally with mocks/fake inputs.
No real Slurm job was submitted. NERSC modules, MPI runtime, filesystem locking,
placement/scaling, wall-time interruption and physical XAS results remain to be
validated on NERSC before production use.
