"""Exact reference magnetizations for Figure 9 of the group guide."""
from itertools import combinations

import numpy as np

from geometry import chain


def ssh(t_a=0.5, t_b=1.):
    bonds = [t_a, t_b, t_a, t_b, t_a, t_b, t_a]
    _, orbitals = np.linalg.eigh(-np.diag(bonds, 1) - np.diag(bonds, -1))
    return np.sum(abs(orbitals[:, 3:5]) ** 2, axis=1) / 2


def heisenberg(j_a=0.25, j_b=1., n_up=5):
    basis = [sum(1 << j for j in up) for up in combinations(range(8), n_up)]
    index = {bits: i for i, bits in enumerate(basis)}
    spin_z = np.array([[(bits >> j & 1) - 0.5 for j in range(8)] for bits in basis])
    bonds = np.array([j_a, j_b, j_a, j_b, j_a, j_b, j_a])
    h = np.diag((spin_z[:, :-1] * spin_z[:, 1:]) @ bonds)
    for i, bits in enumerate(basis):
        for bond, exchange in enumerate(bonds):
            if spin_z[i, bond] != spin_z[i, bond + 1]:
                h[index[bits ^ (3 << bond)], i] = exchange / 2
    energies, states = np.linalg.eigh(h)
    return energies[0], abs(states[:, 0]) ** 2 @ spin_z


if __name__ == "__main__":
    m_ssh, m_spin = ssh(), heisenberg()[1]
    for m in (m_ssh, m_spin):
        np.testing.assert_allclose(m.sum(), 1, atol=1e-12)
        np.testing.assert_allclose(m, m[::-1], atol=1e-12)
    assert round(m_ssh[1], 3) == 0.003
    np.testing.assert_array_equal(np.round(m_spin[:4], 3), [0.490, -0.064, 0.073, 0.001])
    print("SSH       ", m_ssh)
    print("Heisenberg", m_spin)
    # Archive jobs 6700310, 6700311 and 6700312, using the lowest CAS singlet
    # and triplet at each distance. Treat delta_ST/J as the uniform spin-chain
    # conversion factor, then use log-linear interpolation only as a scale estimate.
    distance = [2.4, 3.0, 3.6]
    gaps = np.array([1.66134591632, 0.81502249300, 0.37798451364])
    unit_gap = heisenberg(1, 1)[0] - heisenberg(1, 1, n_up=4)[0]
    uniform_j = gaps / unit_gap
    print("Uniform CAS triplet-gap J estimates (eV)", uniform_j)
    bonds, _ = chain(3.0, 0.25)
    j_a, j_b = np.exp(np.interp(bonds[:2], distance, np.log(uniform_j)))
    print("Estimated G2 J_A/J_B at delta=0.25", j_a / j_b)
