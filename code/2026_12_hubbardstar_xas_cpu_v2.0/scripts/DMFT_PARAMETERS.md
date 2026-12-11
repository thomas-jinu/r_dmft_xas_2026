# Cincuenta Star-DMFT Parameter Guide (`cpu_v2.0`)

All energies are in units of the **full noninteracting Bethe bandwidth $W = 1$** ($D = 0.5$, $t = 0.25$, exact hybridization sum $\sum_i V_i^2 = t^2 = 1/16 = 0.0625$).

---

## 1. How the DMFT Loop Works in Cincuenta

1. **Initialize the bath** (`InitBathVector`: $N_b$ bath sites with hoppings $V_i$ and energies $\epsilon_i$).
2. **Solve the impurity (DMRG at $T = 0$):**
   - Ground state (`GsSweeps`, `GsKeptStates`).
   - Matsubara Green's function $G_{\text{imp}}(i\omega_n)$ (`FicticiousBeta`, `Matsubaras`, `CvSweeps`, `CvKeptStates`).
3. **Lattice self-consistency:** Compute $\Sigma(i\omega_n) = G_0^{-1} - G_{\text{imp}}^{-1}$, integrate over the Bethe semicircle (`W = 1`), and form the new Weiss field $G_0^{\text{new}}(i\omega_n)$.
4. **Fit the bath** (`MinParams*`): Minimize $\frac{1}{M}\sum_n \frac{1}{\omega_n} |G_0^{\text{cluster}}(i\omega_n) - G_0^{\text{new}}(i\omega_n)|^2$ to update $(V_i, \epsilon_i)$.
5. **Repeat** steps 2–4 until $\Sigma$ converges (`DmftTolerance`, `DmftNumberOfIterations`).
6. **Final real-axis spectrum:** Evaluate $G_{\text{imp}}(\omega + i\eta)$ on the real grid (`OmegaBegin`, `OmegaStep`, `OmegaTotal`, `OmegaDelta`) → `data/gimp_dmrg_real_*.txt`.

---

## 2. Parameter Reference

### Physics
- **`NumberOfBathPoints` ($N_b$):** Odd integer $\ge 3$ (`TotalNumberOfSites = Nb + 1`). More bath sites give finer resolution ($\sim W / N_b$) and shift $U_c$ toward the continuum limit ($U_{c2} \approx 1.47\text{–}1.50$).
- **`HubbardU` ($U$):** Impurity interaction in $W = 1$ units (`ChemicalPotential = 0`, half-filling).

### Matsubara Fitting Grid (Enforced by `generate_cincuenta_input.py`)
`FicticiousBeta` ($\beta$) and `Matsubaras` ($M$) are **not** a physical temperature; they define the fitting mesh $\omega_n = (2n + 1)\pi / \beta$ with $\omega_0 = \pi/\beta$ and $\omega_{\max} = (2M - 1)\pi/\beta$.

- **`--ficticious-beta` ($\beta$):**
  - **Too large for $N_b$** → Cincuenta's $1/\omega_n$-weighted fit collapses bath poles toward $\omega = 0$ and drops $\sum V_i^2 \ll 0.0625$.
  - **Too small for $N_b$** → $\omega_0$ is too coarse to resolve low-energy bath poles.
  - **Enforced guard:** $3\,N_b \le \beta \le 20\,N_b$ (sweet spot: $\beta \approx (6\text{ to }10)\,N_b$).
- **`--matsubaras` ($M$):**
  - **Enforced guard:** $\omega_{\max} = (2M - 1)\pi/\beta \ge \max(3\,W,\; U + 2\,W)$ so the $1/(i\omega_n)$ tail is well sampled above the Hubbard bands (sweet spot: $\omega_{\max} \approx 6\text{–}10\,W$, i.e. $M \approx (1\text{ to }1.5)\,\beta$).
- Pass `--allow-unrecommended-fit` only if you intentionally want to bypass these guards for a diagnostic experiment.

### Bath Initialization & Minimizer
- **`--bath-spacing` (`linear` | `quadratic`):** Starting guess for iteration 1. Use `linear` for small $N_b$ or insulating $U$; use `quadratic` for larger $N_b$ (`11`, `31`) in the metallic phase (clusters poles near $\omega = 0$ with Bethe-weighted $V_i$).
- **`--init-bath-from PATH`:** Warm-start `InitBathVector` from a previous converged run folder or `testout.ain` (same $N_b$, $W = 1$) for adiabatic continuation in $U$ across the Mott transition.
- **`--min-params-max-iter` (`10000`), `--min-params-tolerance` (`1e-6`), `--min-params-verbose` (`0`):** Raise `--min-params-max-iter` (e.g., `20000–50000`) for larger $N_b$; use `--min-params-verbose 1` to inspect fit convergence.

### DMFT Loop
- **`--dmft-number-of-iterations` (`15`):** Increase to `25–50` near $U_c$ (critical slowing down).
- **`--dmft-tolerance` (`1e-6`):** Mean-squared self-energy change threshold ($W^2$ units).

### DMRG Impurity Solver
- **`--infinite-loop-kept-states` (`300`):** Warmup bond dimension; keep comparable to `--gs-kept-states`.
- **`--gs-sweeps` (`3`), `--gs-kept-states` (`300`):** Ground-state sweeps and bond dimension.
- **`--cv-sweeps` (`5`), `--cv-kept-states` (`300`):** Correction-vector sweeps and bond dimension (primary accuracy/cost driver).
- **`--truncation-tolerance` (`1e-10,100`):** Truncation threshold and minimum kept states.
- **`--tridiag-steps` (`300`), `--tridiag-eps` (`1e-9`):** Lanczos/Krylov parameters; raise `--tridiag-steps` (`400–600`) for small broadening (`--omega-delta 0.005`).
- **`--gs-weight` (`0.1`), `--correction-vector-eta` (`0.0`):** Keep at defaults.

### Real-Axis Output Grid (Does Not Affect DMFT Self-Consistency)
- **`--omega-begin` (`-2.0`), `--omega-step` (`0.015625`), `--omega-total` (`257`):** Output grid $\omega \in [-2, +2]$.
  - **Enforced guard:** `OmegaStep <= OmegaDelta` so peaks are not skipped between grid points.
- **`--omega-delta` ($\eta$, default `0.05`):** Lorentzian **HWHM** ($\text{FWHM} = 2\eta$). Use `0.05` for Lu et al. Fig. 2 bottom row ($\Gamma = 0.1$) or `0.005` for top row ($\Gamma = 0.01$).

---

## 3. Recommended Starting Table ($W = 1$, $\eta = 0.05$)

| Setting | $N_b = 3$ (fast test) | $N_b = 11$ (medium) | $N_b = 31$ (production) |
| --- | --- | --- | --- |
| `--ficticious-beta` | `32` | `128` | `256–320` |
| `--matsubaras` | `64` | `128–192` | `256–512` |
| `--bath-spacing` | `linear` | `quadratic` (metal) / `linear` (insulator) | `quadratic` (metal) / `--init-bath-from` |
| `--gs-sweeps` / `--gs-kept-states` | `3` / `200` | `4` / `300–400` | `5–6` / `500–800` |
| `--cv-sweeps` / `--cv-kept-states` | `5` / `200` | `6` / `300–400` | `7–10` / `500–800` |
| `--dmft-number-of-iterations` | `20` | `25` | `30–40` |
| `--min-params-max-iter` | `10000` | `20000` | `50000` |

---

## 4. Troubleshooting Checklist

Run `python3 scripts/post_process/dmft_check.py RUN_DIR` after every DMFT job:

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| $\sum V_i^2 \ll 0.0625$ in `testout.ain` | `FicticiousBeta` too large for $N_b$ | Lower `--ficticious-beta` |
| `NOT converged` | Near $U_c$ or oscillating | Raise `--dmft-number-of-iterations` or use `--init-bath-from` |
| Spectral weight $\neq 1.0$ or asymmetric $G(\omega)$ | Unconverged CV DMRG | Increase `--cv-sweeps`, `--cv-kept-states`, or `--tridiag-steps` |
| Bath fit hits `MaxIter` | Too many bath params for 10k steps | Raise `--min-params-max-iter` (e.g., `50000`) |
