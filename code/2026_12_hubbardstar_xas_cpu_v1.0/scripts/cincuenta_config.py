"""Shared paths and cluster metadata; no solver or scheduler is invoked here."""
from __future__ import annotations

import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Energy convention — Lu et al. / Haverkort (2014), Figure 2
# ---------------------------------------------------------------------------

FULL_BANDWIDTH = 1.0
HALF_BANDWIDTH = FULL_BANDWIDTH / 2
BETHE_HOPPING = FULL_BANDWIDTH / 4
FIGURE2_ETA_SMALL = 0.005 * FULL_BANDWIDTH  # FWHM=0.01 W, top row.
FIGURE2_ETA_LARGE = 0.05 * FULL_BANDWIDTH   # FWHM=0.1 W, bottom row.
DEFAULT_REAL_AXIS_ETA = FIGURE2_ETA_LARGE
ENERGY_CONVENTION = {
    'energy_unit': 'full noninteracting bandwidth W',
    'full_bandwidth': FULL_BANDWIDTH,
    'half_bandwidth': HALF_BANDWIDTH,
    'bethe_hopping': BETHE_HOPPING,
    'broadening_parameter': 'Lorentzian HWHM eta; FWHM=2*eta',
}

# ---------------------------------------------------------------------------
# Paths and Cincuenta executables
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = Path(os.environ.get('RUNS_DIR', PROJECT_ROOT)).expanduser()
# External solver checkout: intentionally outside the research project's Git repo.
DMRGPP_ROOT = Path(os.environ.get(
    'DMRGPP_ROOT',
    '/Users/qqt/Library/CloudStorage/Dropbox/ORNL/Codes/dmrgpp_cincuenta',
)).expanduser()
CINCUENTA_EXECUTABLES = {
    'local': DMRGPP_ROOT/'build/cincuenta/src/cincuenta',
    # Configure explicitly: no assumed Frontier/NERSC executable or modules.
    'cluster': None,
    'nersc': os.environ.get('NERSC_CINCUENTA_EXE'),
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
DMRG_EXECUTABLE = Path(os.environ.get(
    'DMRG_EXE', DMRGPP_ROOT/'build/dmrg/dmrg'
)).expanduser()
DMRG_PRECISION = 12
NERSC_DMRG_EXECUTABLE = os.environ.get('NERSC_DMRG_EXE')


def dmrg_executable_for(cluster, override=None):
    configured = override or os.environ.get('DMRG_EXE')
    if not configured:
        configured = NERSC_DMRG_EXECUTABLE if cluster == 'nersc' else DMRG_EXECUTABLE
    if not configured:
        raise ValueError('Set NERSC_DMRG_EXE or --dmrg-executable for the NERSC DMRG++ build')
    return Path(configured).expanduser()


# ---------------------------------------------------------------------------
# Executable validation
# ---------------------------------------------------------------------------

def executable_for(cluster):
    configured = os.environ.get('CINCUENTA_EXE') or CINCUENTA_EXECUTABLES[cluster]
    if not configured:
        raise ValueError(f'Configure CINCUENTA_EXECUTABLES[{cluster!r}] or CINCUENTA_EXE')
    path = Path(configured).expanduser().resolve(strict=True)
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f'Cincuenta executable is not an executable file: {path}')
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
    parent = Path(parent).expanduser().resolve()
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
                        status='generated_only', energy_convention=dict(ENERGY_CONVENTION))
        (run / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    except BaseException:
        shutil.rmtree(run)
        raise
    return run
