#!/usr/bin/env python3
"""Four-site exact-diagonalization check of the core-hole addition response.

This is a small physics benchmark, not a DMFT run or a DMRG validation.
Requires NumPy. Uses D=1, U=2, Nb=3, V=1/(2 sqrt(3)), bath energies (+1,0,-1),
initial sectors (Nup,Ndown)=(2,2), and spin-up creation on impurity site zero.
"""
from __future__ import annotations

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Fixed-particle-number star Hamiltonian
# ---------------------------------------------------------------------------

def basis(sites, up, down):
    return [sum(1 << i for i in a) | sum(1 << (sites+i) for i in b)
            for a in combinations(range(sites), up) for b in combinations(range(sites), down)]


def apply(state, orbital, create):
    occupied = bool(state & (1 << orbital))
    if occupied == create:
        return None
    sign = (-1) ** ((state & ((1 << orbital)-1)).bit_count())
    return state ^ (1 << orbital), sign


def hamiltonian(states, sites, interaction, potentials, hoppings):
    index = {state: i for i, state in enumerate(states)}
    matrix = np.zeros((len(states), len(states)))
    for column, state in enumerate(states):
        matrix[column, column] = sum(potentials[i] for i in range(2*sites) if state & (1 << i))
        matrix[column, column] += interaction * bool(state & 1) * bool(state & (1 << sites))
        for spin in (0, 1):
            impurity = spin * sites
            for bath, hopping in enumerate(hoppings, 1):
                orbital = spin * sites + bath
                for source, destination in ((impurity, orbital), (orbital, impurity)):
                    first = apply(state, source, False)
                    if first is None:
                        continue
                    second = apply(first[0], destination, True)
                    if second is not None:
                        matrix[index[second[0]], column] += hopping * first[1] * second[1]
    if not np.allclose(matrix, matrix.T):
        raise ValueError('Hamiltonian is not Hermitian')
    return matrix


# ---------------------------------------------------------------------------
# Lehmann sum and independently evaluated resolvent
# ---------------------------------------------------------------------------

def calculate(omega, q, eta=0.1):
    sites, interaction = 4, 2.0
    potentials = [-interaction/2, 1., 0., -1.] * 2
    hoppings = [1/(2*np.sqrt(3))]*3
    initial_basis = basis(sites, 2, 2)
    final_basis = basis(sites, 3, 2)
    initial_h = hamiltonian(initial_basis, sites, interaction, potentials, hoppings)
    e, vectors = np.linalg.eigh(initial_h)
    initial_state, e0 = vectors[:, 0], float(e[0])
    phi = np.zeros(len(final_basis))
    final_index = {state: i for i, state in enumerate(final_basis)}
    for index, state in enumerate(initial_basis):
        created = apply(state, 0, True)
        if created is not None:
            phi[final_index[created[0]]] += created[1] * initial_state[index]
    final_potentials = potentials.copy()
    final_potentials[0] -= q
    final_potentials[sites] -= q
    final_h = hamiltonian(final_basis, sites, interaction, final_potentials, hoppings)
    final_e, final_vectors = np.linalg.eigh(final_h)
    weights = np.abs(final_vectors.T @ phi)**2
    transitions = final_e - e0
    spectrum = np.sum(weights[None, :] * eta / np.pi /
                      ((omega[:, None]-transitions[None, :])**2 + eta**2), axis=1)
    occupancy = sum(abs(initial_state[i])**2 for i, state in enumerate(initial_basis) if state & 1)
    assert np.isclose(weights.sum(), 1-occupancy, atol=1e-12)
    assert np.all(spectrum >= 0)
    # Direct linear solve validates the spectral representation and sign convention.
    error = 0.
    for point in (float(omega[0]), 0., float(omega[-1])):
        response = np.vdot(phi, np.linalg.solve((point+e0+1j*eta)*np.eye(len(final_basis))-final_h, phi))
        lorentzian = np.sum(weights*eta/np.pi / ((point-transitions)**2+eta**2))
        error = max(error, abs(-response.imag/np.pi-lorentzian))
    assert error < 1e-10
    return spectrum, dict(Q=q, E0_initial=e0, impurity_nup=float(occupancy),
                          total_transition_weight=float(weights.sum()),
                          expected_weight=float(1-occupancy),
                          peak_on_grid=float(omega[np.argmax(spectrum)]),
                          max_resolvent_error=error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    omega = np.linspace(-6, 8, 561)
    curves, checks = {}, []
    for q in (0., 2.):
        curves[q], check = calculate(omega, q)
        checks.append(check)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir/'xas_ed_benchmark.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['omega', 'intensity_Q0', 'intensity_Q2'])
        writer.writerows(zip(omega, curves[0.], curves[2.]))
    (args.output_dir/'xas_ed_checks.json').write_text(json.dumps(checks, indent=2)+'\n')
    print(json.dumps(checks, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
