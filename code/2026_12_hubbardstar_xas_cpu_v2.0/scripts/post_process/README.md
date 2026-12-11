# Post-processing (cpu_v2.0)

## DMFT convergence & spectral check

`run_cincuenta.py` automatically writes `output/convergence_report_<tag>.txt` and `.json` at the end of each DMFT run. You can also run the check manually on any run folder:

```bash
python3 scripts/post_process/dmft_check.py /path/to/Star_Nbaths=11_U=1_...
```

Reports `exit_status`, DMFT convergence status and per-iteration error trajectory, bath hybridization sum $\sum V_i^2$ vs. $1/16 = 0.0625$, integrated real-axis spectral weight $-\frac{1}{\pi}\int \mathrm{Im}\,G(\omega)\,d\omega$ (target `1.0`), and particle–hole symmetry error $\max_\omega |G(\omega) + G(-\omega)^*|$.

## XAS correction-vector extraction

```bash
python3 scripts/post_process/xas_process.py /path/to/run/XAS
```

Writes `data/xas_spectrum_Nbaths=7_U=2.5_<timestamp>.csv` and matching `.json`
inside the XAS folder. Bath count and U come from the saved model/metadata, and
the UTC timestamp is generated at extraction. `--output PATH` sets a base filename;
the same identifiers are appended to its stem too.
The CSV preserves the frequency, broadening, raw real/imaginary overlap, selected
site, intensity, measurement count, last-measurement change and source log path.
The JSON records completeness, omitted frequencies and negative-intensity warnings.

## Convention verified against source

In DMRG++ `TargetingCorrectionVector.h`, target P2 receives the first output of
`CorrectionVectorSkeleton::calcDynVectors`. For real arithmetic this is xi, whose
real-axis kernel in `CorrectionVectorAction.h` is

`eta / ((omega - (E_final - E_ref))^2 + eta^2)` for DynamicDmrgType=0.

Thus **the real scalar in `<gs|c|P2>` is -Im G**, not Re G. Intensity is that
scalar divided by pi. In complex arithmetic P2 holds the complex response and
intensity is `-Im(overlap)/pi`. Auto mode uses the input's `usecomplex` option;
`--mode real|complex` explicitly overrides it for unusual builds.

New source runs use full-bandwidth W=1 units. Saved source energy conventions
are carried into the diagnostics JSON; unavailable historical units are marked
unknown. This postprocessor does not rescale archived tables.

The XAS response is normalized with 1/pi by definition. This is distinct from
Lu–Haverkort Figure 2, which plots the equilibrium -Im G_imp without 1/pi; do not
use XAS output for that comparison.

No absolute value, negative-value clipping, spin factor, dipole prefactor,
threshold alignment or energy offset is applied. This is one reported operator
channel, not automatically a spin-summed or absolutely normalized absorption.

## Selection and failure handling

For each `step_*`, read its sole `input*.ain` for omega and eta. Prefer the native
`runFor<INPUT_STEM>.cout`, otherwise `launcher.log`. Select the last matching site-0
`<gs|c|P2>` or `<X0|c|P2>` measurement from one log; do not mix duplicate streams.
`--site` selects another measured site. Both real and imaginary fields are retained.

Require a normal `Turning off the engine` completion marker and, when present,
`exit_status.txt=0`. Old archived runs can lack an exit-status file, which is
reported as `unknown`. Normal termination and the last sweep do not prove DMRG
convergence; the last-change column is only a diagnostic.

Missing measurements, failed/unfinished frequencies, duplicate frequencies and
ambiguous inputs are not silently replaced with zero. By default any bad step
blocks output. `--allow-incomplete` explicitly writes a partial spectrum with
omissions in JSON. New manifests' `omega_steps` also identifies missing step
folders; for legacy folders without metadata, only existing folders are known.
`--output PATH` writes derived files elsewhere. Raw logs and inputs are unchanged;
rerunning extraction creates a new timestamped derived CSV and JSON.

## Small physics calculation

An earlier four-site exact-diagonalization benchmark compared Lehmann and
direct-resolvent intensities and checked nonnegativity and the single-spin addition
sum rule `sum(weights)=1-<n_up[0]>`. It was an independent validation exercise, not
a runtime dependency, so its script is excluded from v1.0. Historical results
remain in the unversioned development directory. The postprocessor is stdlib-only.

This independent benchmark does not certify that the DMRG restart keeps the
correct initial state or energy reference when Q changes. Those checks remain
necessary before treating generated DMRG spectra as production XAS results.
