"""Shared paths and cluster metadata; no solver or scheduler is invoked here."""
from __future__ import annotations

import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths and Cincuenta executables
# ---------------------------------------------------------------------------

# Resolve relative defaults from this file, never from the invoking shell's cwd.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def workflow_path(value):
    """Anchor relative configuration paths to the folder containing scripts/."""
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT/path).resolve()


RUNS_DIR = workflow_path(os.environ.get('RUNS_DIR', '.'))
# Cluster checkout under the research project; external checkout used on the Mac.
# Both locations are relative to PROJECT_ROOT, with no machine-specific prefix.
SOLVER_ROOT_CANDIDATES = ('../../data/dmrgpp', '../../../../Codes/dmrgpp_cincuenta')
if os.environ.get('DMRGPP_ROOT'):
    DMRGPP_ROOT = workflow_path(os.environ['DMRGPP_ROOT'])
else:
    DMRGPP_ROOT = next(
        (workflow_path(path) for path in SOLVER_ROOT_CANDIDATES if workflow_path(path).is_dir()),
        workflow_path(SOLVER_ROOT_CANDIDATES[0]),
    )


def first_available(paths):
    """Prefer an existing build; retain the first candidate for useful errors."""
    return next((path for path in paths if path.is_file()), paths[0])


# NERSC profiles select only the designated CPU/MPI installation/build, not the
# generic local build that may have been compiled without MPI.
CINCUENTA_EXECUTABLES = {
    'local': first_available([
        DMRGPP_ROOT/'build/cincuenta/src/cincuenta',
        DMRGPP_ROOT/'installdir_cpu_cincuenta/bin/cincuenta',
    ]),
    'cluster': None,
    'nersc': first_available([
        DMRGPP_ROOT/'installdir_cpu_cincuenta/bin/cincuenta',
        DMRGPP_ROOT/'build_perlmutter_cpu_threads_cincuenta/cincuenta/src/cincuenta',
    ]),
}
# ---------------------------------------------------------------------------
# Cluster metadata — NERSC modules/resources live in common/nersc_workflow.py
# ---------------------------------------------------------------------------

CLUSTER_SETTINGS = {
    'local': {'launcher': 'mpiexec', 'modules': [], 'account': None},
    'cluster': {'launcher': 'srun', 'modules': [], 'account': None},
    'nersc': {'launcher': 'srun', 'batch_config': 'scripts/common/nersc_workflow.py'},
}
CINCUENTA_PRECISION = 12

# XAS correction-vector calculations use DMRG++, not the Cincuenta executable.
# Override with DMRG_EXE or the XAS driver's --dmrg-executable option.
DMRG_EXECUTABLE = workflow_path(os.environ.get('DMRG_EXE', first_available([
    DMRGPP_ROOT/'build/dmrg/dmrg',
    DMRGPP_ROOT/'installdir_cpu_cincuenta/bin/dmrg',
])))
DMRG_PRECISION = 12
NERSC_DMRG_EXECUTABLE = first_available([
    DMRGPP_ROOT/'installdir_cpu_cincuenta/bin/dmrg',
    DMRGPP_ROOT/'build_perlmutter_cpu_threads_cincuenta/dmrg/dmrg',
])


def dmrg_executable_for(cluster, override=None):
    configured = override or os.environ.get('DMRG_EXE')
    if not configured:
        configured = (os.environ.get('NERSC_DMRG_EXE') or NERSC_DMRG_EXECUTABLE
                      if cluster == 'nersc' else DMRG_EXECUTABLE)
    return workflow_path(configured)


# ---------------------------------------------------------------------------
# Executable validation
# ---------------------------------------------------------------------------

def executable_for(cluster):
    configured = os.environ.get('CINCUENTA_EXE')
    if not configured and cluster == 'nersc':
        configured = os.environ.get('NERSC_CINCUENTA_EXE')
    configured = configured or CINCUENTA_EXECUTABLES[cluster]
    if not configured:
        raise ValueError(f'Configure CINCUENTA_EXECUTABLES[{cluster!r}] or CINCUENTA_EXE')
    path = workflow_path(configured)
    if not path.is_file():
        raise FileNotFoundError(
            f'Cincuenta executable not found: {path}. Select --cluster nersc for the '
            'CPU/MPI build, or set DMRGPP_ROOT / CINCUENTA_EXE relative to the workflow root. '
            'Check for stale executable environment overrides.'
        )
    if not os.access(path, os.X_OK):
        raise ValueError(f'Cincuenta file is not executable: {path}')
    return path


# ---------------------------------------------------------------------------
# Timestamped run folders and relative executable links
# ---------------------------------------------------------------------------

def timestamp():
    return datetime.now(UTC).strftime('%Y%m%d_%H%M%S_%fZ')


def create_run(parent, name, text, parameters, cluster='local'):
    """Validate binary before touching outputs; allocate atomically, never overwrite.

    A suffix handles even identical/mocked timestamps. Remove only our newly
    allocated directory if a write/link fails. The configured binary is untouched.
    """
    executable = executable_for(cluster)
    parent = workflow_path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    base = f'{name}_{timestamp()}'
    for suffix in range(10000):
        run = parent / (base if suffix == 0 else f'{base}_{suffix:03d}')
        try:
            run.mkdir()
            break
        except FileExistsError:
            continue
    else:
        raise FileExistsError('Unable to allocate a unique run folder')
    try:
        (run / 'data').mkdir()
        (run / 'input.ain').write_text(text, encoding='utf-8')
        (run / 'cincuenta').symlink_to(os.path.relpath(executable, run))
        shutil.copy2(
            PROJECT_ROOT / 'scripts/hubbard_star/run_cincuenta.py',
            run / 'run_cincuenta.py',
        )
        shutil.copy2(PROJECT_ROOT/'scripts/common/output_naming.py', run/'output_naming.py')
        manifest = dict(created_utc=datetime.now(UTC).isoformat(), cluster=cluster,
                        executable=str(executable), precision=CINCUENTA_PRECISION,
                        cluster_settings=CLUSTER_SETTINGS[cluster], parameters=parameters,
                        status='generated_only')
        (run / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    except BaseException:
        shutil.rmtree(run)
        raise
    return run
