"""Shared paths, energy conventions, and cluster metadata."""
from __future__ import annotations

import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

# Energy convention — Lu et al. / Haverkort (2014), Figure 2 (W = 1).
FULL_BANDWIDTH = 1.0
HALF_BANDWIDTH = FULL_BANDWIDTH / 2
BETHE_HOPPING = FULL_BANDWIDTH / 4
FIGURE2_ETA_SMALL = 0.005 * FULL_BANDWIDTH  # FWHM = 0.01 W (top row)
FIGURE2_ETA_LARGE = 0.05 * FULL_BANDWIDTH   # FWHM = 0.10 W (bottom row)
DEFAULT_REAL_AXIS_ETA = FIGURE2_ETA_LARGE

ENERGY_CONVENTION = {
    'energy_unit': 'full noninteracting bandwidth W',
    'full_bandwidth': FULL_BANDWIDTH,
    'half_bandwidth': HALF_BANDWIDTH,
    'bethe_hopping': BETHE_HOPPING,
    'broadening_parameter': 'Lorentzian HWHM eta; FWHM=2*eta',
}

# Paths and solver binaries.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = Path(os.environ.get('RUNS_DIR', PROJECT_ROOT)).expanduser()
DMRGPP_ROOT = Path(os.environ.get(
    'DMRGPP_ROOT',
    '/Users/qqt/Library/CloudStorage/Dropbox/ORNL/Codes/dmrgpp_cincuenta',
)).expanduser()

NERSC_DEFAULT_BUILD = '/pscratch/sd/t/thomasj2/r_dmft_xas/data/dmrgpp/build_perlmutter_cpu_threads_cincuenta'

CINCUENTA_EXECUTABLES = {
    'local': DMRGPP_ROOT / 'build/cincuenta/src/cincuenta',
    'cluster': None,
    'nersc': os.environ.get('NERSC_CINCUENTA_EXE') or f'{NERSC_DEFAULT_BUILD}/cincuenta/src/cincuenta',
}
CINCUENTA_PRECISION = 12

DMRG_EXECUTABLE = Path(os.environ.get('DMRG_EXE') or DMRGPP_ROOT / 'build/dmrg/dmrg').expanduser()
DMRG_PRECISION = 12
NERSC_DMRG_EXECUTABLE = os.environ.get('NERSC_DMRG_EXE') or f'{NERSC_DEFAULT_BUILD}/dmrg/dmrg'

CLUSTER_SETTINGS = {
    'local': {'launcher': 'mpiexec', 'modules': [], 'account': None},
    'cluster': {'launcher': 'srun', 'modules': [], 'account': None},
    'nersc': {'launcher': 'srun', 'batch_config': 'scripts/common/nersc_workflow.py'},
}


def resolve_dmrg_executable(cluster: str, override: Path | str | None = None) -> Path:
    configured = override or os.environ.get('DMRG_EXE')
    if not configured:
        configured = NERSC_DMRG_EXECUTABLE if cluster == 'nersc' else DMRG_EXECUTABLE
    if not configured:
        raise ValueError('Set NERSC_DMRG_EXE or --dmrg-executable for NERSC DMRG++')
    return Path(configured).expanduser()


def resolve_cincuenta_executable(cluster: str) -> Path:
    configured = os.environ.get('CINCUENTA_EXE') or CINCUENTA_EXECUTABLES[cluster]
    if not configured:
        raise ValueError(f'Configure CINCUENTA_EXECUTABLES[{cluster!r}] or CINCUENTA_EXE')

    exe = Path(configured).expanduser().resolve(strict=True)
    if not exe.is_file() or not os.access(exe, os.X_OK):
        raise ValueError(f'Not an executable file: {exe}')
    return exe


def utc_timestamp() -> str:
    return datetime.now(UTC).strftime('%Y%m%d_%H%M%S_%fZ')


def create_run_directory(parent_dir, run_prefix, input_text, parameters, cluster='local') -> Path:
    """Validate binary, allocate a unique run folder atomically, and populate inputs."""
    exe = resolve_cincuenta_executable(cluster)
    parent = Path(parent_dir).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)

    base = f'{run_prefix}_{utc_timestamp()}'
    for suffix in range(10000):
        run_dir = parent / (base if suffix == 0 else f'{base}_{suffix:03d}')
        try:
            run_dir.mkdir()
            break
        except FileExistsError:
            continue
    else:
        raise FileExistsError('Unable to allocate a unique run folder')

    try:
        (run_dir / 'output').mkdir()
        (run_dir / 'input.ain').write_text(input_text, encoding='utf-8')
        (run_dir / 'cincuenta').symlink_to(os.path.relpath(exe, run_dir))

        shutil.copy2(PROJECT_ROOT / 'scripts/hubbard_star/run_cincuenta.py', run_dir / 'run_cincuenta.py')
        shutil.copy2(PROJECT_ROOT / 'scripts/common/output_naming.py', run_dir / 'output_naming.py')
        shutil.copy2(PROJECT_ROOT / 'scripts/post_process/dmft_check.py', run_dir / 'dmft_check.py')
        shutil.copy2(PROJECT_ROOT / 'scripts/plots/plot_lattice_g.ipynb', run_dir / 'output/plot_lattice_g.ipynb')

        manifest = {
            'created_utc': datetime.now(UTC).isoformat(),
            'cluster': cluster,
            'executable': str(exe),
            'precision': CINCUENTA_PRECISION,
            'cluster_settings': CLUSTER_SETTINGS[cluster],
            'parameters': parameters,
            'status': 'generated_only',
            'energy_convention': dict(ENERGY_CONVENTION),
        }
        (run_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    except BaseException:
        shutil.rmtree(run_dir)
        raise

    return run_dir
