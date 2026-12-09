# Hubbard-star scripts

Supply values in one command, without prompts:

```bash
python3 scripts/hubbard_star/generate_cincuenta_input.py 3,11,31 1.25 \
    --matsubaras 64 --gs-kept-states 300 --cv-kept-states 300
```

The positional values are bath count (or a comma-separated list such as `7,11,15`)
and U. A list creates one folder per count with the same selected solver settings.
Other settings are named options;
`--help` explains each and displays its default. There are no bath-size presets.

`generate_cincuenta_input.py` contains defaults, validation, bath initialization,
explicit Ainur parameter blocks, CLI parsing and run-folder generation in one file.
Each generated run gets `input.ain`, a relative executable symlink,
`manifest.json`, and a separate `run_cincuenta.py` launcher. Generation never
executes the solver. Configure the binary in `scripts/cincuenta_config.py` or
via `CINCUENTA_EXE`. For NERSC, `--cluster nersc` generates batch scripts and
`--submit` additionally calls sbatch. XAS uses `run_xas.py` for a rolling queue
of at most `--ntasks` frequencies, with completion-aware resumption. See
[NERSC_WORKFLOW.md](../NERSC_WORKFLOW.md), [WORKFLOW.md](../WORKFLOW.md)
and the [developer validation notes](../developer/VALIDATION.md).
