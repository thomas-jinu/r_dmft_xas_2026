# XAS extraction and small-system physics check

## Archived DMRG response extraction

Processed, read-only, the older results at
`code/dmrgpp/cincuenta_runs/G<_singletime_cv_GHR2004StarNb7U2p5gs_steps=0/`.

- All 101 frequency folders supplied normally completed impurity measurements.
- Frequencies span -5 to +5.
- Extracted single-channel peak: omega=1.2, intensity=0.2695071809677569.
- Saved derived CSV and JSON under `diagnostics/archived_xas/data/`.
- Original results were not changed. These are archived outputs, not a new
  core-hole calculation; their existence is not validation of the new Q workflow.

## Newly calculated exact-diagonalization benchmark

Script: `scripts/hubbard_star/xas_ed_check.py`.

Four-site star: Nb=3, U=2, bath energies (+1,0,-1), V=1/(2 sqrt(3)),
centered impurity potential -U/2, initial sectors (2,2). Apply spin-up creation at
site zero; final sectors (3,2). Initial state and E0 are always taken from H_i;
only H_f has the -Q*n_imp attraction. Lorentzian broadening eta=0.1.

Results:

| Q | Initial E0 | Total transition weight | Peak on sampled grid | Max resolvent/Lehmann difference |
|---|---|---|---|---|
| 0 | -3.36333525178877 | 0.500000000000001 | 0.2 | 1.81e-15 |
| 2 | -3.36333525178877 | 0.500000000000000 | -2.8 | 1.70e-17 |

The impurity up-spin occupation is 0.5, so both cases obey the exact addition
sum rule 1-<n_up>=0.5. All calculated intensities are nonnegative. Frequencies
have no core-level/photon-energy offset, so a negative peak is not itself an
error. Curves and checks are in `diagnostics/xas_ed/data/`.

NumPy was installed only in `/tmp/hubbardstar-xas-ed-venv` for this calculation;
no global Python installation or DMRG++ build was changed. Reproduce with an
interpreter containing NumPy:

```bash
python scripts/hubbard_star/xas_ed_check.py --output-dir diagnostics/xas_ed/data
```

This is a genuine small-system final-state response calculation, not a
self-consistent DMFT calculation or a new DMRG XAS run. A direct DMRG comparison
at Q=0 and Q>0 is still needed to certify checkpoint and energy-reference handling.
