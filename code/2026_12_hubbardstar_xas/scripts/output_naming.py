"""Physics identifiers and timestamped filenames for derived run data.

Copied alongside standalone launchers so generated runs do not depend on the
original scripts tree. Native solver filenames and raw logs are not changed.
"""
from datetime import UTC, datetime
import json
import math
from pathlib import Path
import re


def timestamp():
    return datetime.now(UTC).strftime('%Y%m%d_%H%M%S_%fZ')


def numeric_assignment(text, key):
    text = '\n'.join(line.split('#', 1)[0] for line in text.splitlines())
    match = re.search(rf'(?:^|;)\s*(?:(?:real|int|integer)\s+)?{re.escape(key)}\s*=\s*([^;]+);', text)
    return match.group(1).strip() if match else None


def physics_values(folder):
    """Read actual metadata/inputs, not directory-name guesses. Supports old runs."""
    folder = Path(folder)
    manifest = folder/'manifest.json'
    if manifest.is_file():
        metadata = json.loads(manifest.read_text())
        parameters = metadata.get('parameters', metadata.get('physics', {}))
        if 'NumberOfBathPoints' in parameters and 'HubbardU' in parameters:
            return validate_identity(parameters['NumberOfBathPoints'], parameters['HubbardU'])
    sources = [folder/'input.ain', folder/'testout.ain']
    for step in sorted(folder.glob('step_*')):
        inputs = list(step.glob('input*.ain'))
        if len(inputs) == 1:
            sources.append(inputs[0])
            break
    for source in sources:
        if not source.is_file():
            continue
        text = source.read_text()
        nb = numeric_assignment(text, 'NumberOfBathPoints')
        u = numeric_assignment(text, 'HubbardU')
        if nb is not None and u is not None:
            return validate_identity(nb, u)
        sites = numeric_assignment(text, 'TotalNumberOfSites')
        interactions = numeric_assignment(text, 'hubbardU')
        if sites is not None and interactions is not None:
            # Workflow uses impurity zero and an explicit Hubbard-U vector.
            match = re.fullmatch(r'\[\s*([-+0-9.eE]+)\s*,.*\]', interactions, re.DOTALL)
            if match:
                return validate_identity(int(sites)-1, match.group(1))
    raise ValueError(f'Cannot identify bath count and U in {folder}; provide the matching inputs/manifest')


def validate_identity(nb, u):
    nb_value = float(nb)
    u_value = float(u)
    if not math.isfinite(nb_value) or nb_value < 1 or not nb_value.is_integer():
        raise ValueError('Invalid bath count in output metadata')
    if not math.isfinite(u_value):
        raise ValueError('Nonfinite U in output metadata')
    return int(nb_value), u_value


def output_tag(folder, stamp=None):
    nb, u = physics_values(folder)
    return f'Nbaths={nb}_U={u:g}_{stamp or timestamp()}'


def tagged_path(path, tag):
    path = Path(path)
    return path.with_name(f'{path.stem}_{tag}{path.suffix}')
