#!/bin/bash
# NERSC example: Nb=3, U/W=0.5, beta=1024, 1024 positive Matsubaras.
# Real-axis eta=0.05 (FWHM=0.1), matching Lu–Haverkort Fig. 2, bottom row.
# Run with bash, not sbatch: the Python driver creates and submits the batch job.
# Configure NERSC_CINCUENTA_EXE beforehand. This wrapper never rebuilds the solver.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workflow_root="$(cd -- "$script_dir/../.." && pwd)"
cd "$workflow_root"

exec "${PYTHON:-python3}" scripts/hubbard_star/generate_cincuenta_input.py \
  3 0.5 \
  --ficticious-beta 1024 \
  --matsubaras 1024 \
  --omega-begin -2 \
  --omega-step 0.01 \
  --omega-total 401 \
  --omega-delta 0.05 \
  --dmft-number-of-iterations 50 \
  --cluster nersc \
  --nodes 1 --ntasks 4 --cpus-per-task 2 --threads-per-task 1 \
  --qos debug --walltime 00:30:00 \
  --submit "$@"
