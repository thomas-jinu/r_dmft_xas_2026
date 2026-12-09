# Implementing the core-hole term in DMFT+DMRG

To incorporate the core-hole physics of `1411.2340v1` into the DMFT+DMRG single-impurity Anderson model (SIAM) of `0403169v1`, treat the core-level excitation as a **local, sudden final-state quench** at the impurity.

Do **not** include the core hole in the DMFT self-consistency condition: the bath remains the equilibrium bath obtained for the ordinary Hubbard model.

## 1. SIAM without the core hole

Equation (2) of `0403169v1` is

$$
H_{\mathrm{SIAM}} =
\sum_{\sigma,\alpha\ne0} a_\alpha c^\dagger_{\alpha\sigma}c_{\alpha\sigma}
+\sum_{\sigma,\alpha} b_\alpha
\left(c^\dagger_{\alpha\sigma}c_{\alpha+1,\sigma}+\mathrm{h.c.}\right)
+\sum_{\sigma,\alpha=\pm1} b_0
\left(c^\dagger_\sigma c_{\alpha\sigma}+\mathrm{h.c.}\right)
+U\left(n_\uparrow-\frac12\right)\left(n_\downarrow-\frac12\right).
$$

Here $c_\sigma$ is the impurity (physical Hubbard-site) operator and

$$
n_d=n_\uparrow+n_\downarrow.
$$

First solve the standard DMFT equations and obtain its ground state $|0\rangle$, energy $E_0$, and converged bath-chain coefficients $\{a_\alpha,b_\alpha$$$.

## 2. Add a core level and core-hole potential

Introduce a deep core electron with annihilation operator $c_{\rm core}$, occupation

$$
n_c=c_{\rm core}^\dagger c_{\rm core},
$$

and core-hole occupation

$$
n_h=1-n_c.
$$

The additional local Hamiltonian is

$$
H_{\rm core}=\epsilon_c n_c-Q n_h n_d.
$$

Thus the full model is

$$
H=H_{\rm SIAM}+\epsilon_c n_c-Q(1-n_c)(n_\uparrow+n_\downarrow).
$$

Take $Q>0$. When a core electron has been removed, $n_h=1$, and the core hole attracts valence electrons through the potential $-Qn_d$, as in `1411.2340v1`.

In code-like form:

```text
H_core = eps_core * n_core
         - Q * (1 - n_core) * (n_up + n_dn)
```

A particle-hole-symmetric convention such as $-Qn_h(n_d-1)$ is also valid. It differs only by a constant in the final-state sector, so it shifts the absolute edge position but not spectral line shapes or relative peak separations.

## 3. Final-state Hamiltonian for core-level photoemission

Initially the core shell is filled: $n_c=1$, $n_h=0$. After photoemission, $n_c=0$, $n_h=1$. Ignoring the constant core-level energy, propagate with

$$
H_f=H_{\rm SIAM}-Qn_d.
$$

The core photoemission spectrum is

$$
I_{\rm cPES}(\omega)=-\frac{1}{\pi}\operatorname{Im}
\left\langle0\left|
\frac{1}{\omega+E_0-\Delta_{\rm core}-H_f+i\eta}
\right|0\right\rangle.
$$

$\Delta_{\rm core}$ contains $\epsilon_c$ and any desired energy-reference shift. Equivalently, retain the explicit core orbital and use the source vector

$$
c_{\rm core}|0\rangle.
$$

Evaluate this resolvent using the DMRG correction-vector method or a Lanczos continued fraction, with $H_f$, rather than the initial Hamiltonian.

## 4. X-ray absorption

For XAS, a core electron is promoted into the impurity valence orbital. For a simple one-band, spin-conserving dipole operator,

$$
D=\sum_\sigma M_\sigma d^\dagger_\sigma c_{\rm core},
\qquad |X\rangle=D|0\rangle.
$$

Use the same core-hole final Hamiltonian $H_f$, but compute

$$
I_{\rm XAS}(\omega)=-\frac{1}{\pi}\operatorname{Im}
\langle X|
\frac{1}{\omega+E_0-\Delta_{\rm core}-H_f+i\eta}
|X\rangle.
$$

The extra valence electron is already present in $|X\rangle$. Pauli exclusion automatically removes transitions into an occupied spin state.

## 5. DMFT workflow

1. Iterate ordinary Hubbard-model DMFT, using $\Delta(\omega)=t^2G(\omega)$, until the bath chain converges.
2. Solve the converged core-filled SIAM for $|0\rangle$.
3. Freeze the converged bath coefficients $a_\alpha,b_\alpha$.
4. Form $H_f=H_{\rm SIAM}-Qn_d$.
5. Compute cPES with initial vector $c_{\rm core}|0\rangle$, or XAS with $D|0\rangle$.
6. Broaden the resulting discrete/finite-chain spectrum by $\eta$, and check convergence versus chain length, DMRG bond dimension, and $\eta$.

The fixed bath is important: a core hole is created only after the photon event, so it must not define a new equilibrium DMFT medium.

## 6. Units

`0403169v1` uses noninteracting half-bandwidth $D=1$, so the full bandwidth is $W=2$. `1411.2340v1` quotes its energies in units of its one-particle bandwidth. Convert $U$, $Q$, and broadening consistently before comparing numerical values. The meaningful control parameter is the ratio $Q/W$ (and $U/W$).
