"""Physics identifiers and timestamped filenames for derived run data.

Copied alongside standalone launchers so generated runs stay self-contained.
"""
from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path


def utc_timestamp() -> str:
    return datetime.now(UTC).strftime('%Y%m%d_%H%M%S_%fZ')


def extract_numeric_assignment(text: str, key: str) -> str | None:
    clean = '\n'.join(line.split('#', 1)[0] for line in text.splitlines())
    pattern = rf'(?:^|;)\s*(?:(?:real|int|integer)\s+)?{re.escape(key)}\s*=\s*([^;]+);'
    match = re.search(pattern, clean)
    return match.group(1).strip() if match else None


def validate_physics_identity(num_baths, hubbard_u) -> tuple[int, float]:
    nb_val, u_val = float(num_baths), float(hubbard_u)
    if not math.isfinite(nb_val) or nb_val < 1 or not nb_val.is_integer():
        raise ValueError('Invalid bath count in output metadata')
    if not math.isfinite(u_val):
        raise ValueError('Nonfinite U in output metadata')
    return int(nb_val), u_val


def read_physics_identity(run_dir: Path | str) -> tuple[int, float]:
    """Read (NumberOfBathPoints, HubbardU) from manifest.json or Ainur inputs."""
    folder = Path(run_dir)
    manifest = folder / 'manifest.json'

    if manifest.is_file():
        meta = json.loads(manifest.read_text(encoding='utf-8'))
        params = meta.get('parameters', meta.get('physics', {}))
        if 'NumberOfBathPoints' in params and 'HubbardU' in params:
            return validate_physics_identity(params['NumberOfBathPoints'], params['HubbardU'])

    candidates = [folder / 'input.ain', folder / 'testout.ain']
    for step_dir in sorted(folder.glob('step_*')):
        inputs = list(step_dir.glob('input*.ain'))
        if len(inputs) == 1:
            candidates.append(inputs[0])
            break

    for path in candidates:
        if not path.is_file():
            continue
        text = path.read_text(encoding='utf-8')

        num_baths = extract_numeric_assignment(text, 'NumberOfBathPoints')
        hubbard_u = extract_numeric_assignment(text, 'HubbardU')
        if num_baths is not None and hubbard_u is not None:
            return validate_physics_identity(num_baths, hubbard_u)

        sites = extract_numeric_assignment(text, 'TotalNumberOfSites')
        u_vec = extract_numeric_assignment(text, 'hubbardU')
        if sites is not None and u_vec is not None:
            match = re.fullmatch(r'\[\s*([-+0-9.eE]+)\s*,.*\]', u_vec, re.DOTALL)
            if match:
                return validate_physics_identity(int(sites) - 1, match.group(1))

    raise ValueError(f'Cannot identify bath count and U in {folder}')


def format_output_tag(run_dir, stamp=None, physics=None) -> str:
    num_baths, hubbard_u = physics if physics is not None else read_physics_identity(run_dir)
    return f'Nbaths={num_baths}_U={hubbard_u:g}_{stamp or utc_timestamp()}'


def append_tag_to_path(path: Path | str, tag: str) -> Path:
    target = Path(path)
    return target.with_name(f'{target.stem}_{tag}{target.suffix}')
