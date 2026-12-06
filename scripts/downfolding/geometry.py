import numpy as np


DELTAS = (0.15, 0.20, 0.25, 0.30, 0.40, 0.50)


def chain(mean_bond, delta):
    bond_a = mean_bond + 6 * delta / 7
    bond_b = mean_bond - 8 * delta / 7
    bonds = np.array([bond_a, bond_b, bond_a, bond_b, bond_a, bond_b, bond_a])
    if min(bonds) <= 0:
        raise ValueError("Every bond length must be positive")
    z = np.r_[0., np.cumsum(bonds)]
    z -= z.mean()
    np.testing.assert_allclose(np.diff(z), bonds)
    np.testing.assert_allclose(bonds.mean(), mean_bond)
    return bonds, np.column_stack((np.zeros((8, 2)), z))
