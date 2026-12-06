"""Exact diagonalization in fixed (N_alpha, N_beta) determinant bases."""
from itertools import combinations

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix, csr_matrix, diags, eye, kron
from scipy.sparse.linalg import eigsh

from fit import GEOMETRIES, INPUT, OUTPUT, read_csv, write_csv


N = 8


def strings(count):
    return [sum(1 << i for i in sites) for sites in combinations(range(N), count)]


def occupations(bits):
    return (np.array(bits)[:, None] >> np.arange(N)) & 1


def move(bits, dest, src):
    index = {b: i for i, b in enumerate(bits)}
    pairs = [(index[b ^ (1 << dest) ^ (1 << src)], k) for k, b in enumerate(bits)
             if (b >> src & 1) and not (b >> dest & 1)]
    rows, cols = np.array(pairs).reshape(-1, 2).T
    mask = ((1 << max(dest, src)) - 1) ^ ((1 << (min(dest, src)+1)) - 1)
    signs = [(-1)**bin(bits[k] & mask).count('1') for k in cols]
    return csr_matrix((signs, (rows, cols)), shape=(len(bits), len(bits)))


class Sector:
    def __init__(self, na, nb):
        self.alpha, self.beta = strings(na), strings(nb)
        a, b = occupations(self.alpha), occupations(self.beta)
        a = np.repeat(a, len(b), axis=0)
        b = np.tile(b, (len(self.alpha), 1))
        self.sz = (a - b) / 2
        self.charge = a + b - 1
        self.double = a * b
        self.size = len(a)
        self.parity = (-1)**(na*(na-1)//2 + nb*(nb-1)//2)
        ia = {x: i for i, x in enumerate(self.alpha)}
        ib = {x: i for i, x in enumerate(self.beta)}
        rev_a = [ia[int(f'{x:08b}'[::-1], 2)] for x in self.alpha]
        rev_b = [ib[int(f'{x:08b}'[::-1], 2)] for x in self.beta]
        self.reflected = (np.array(rev_a)[:, None]*len(self.beta) + rev_b).ravel()
        self.hop, self.spin_exchange = [], []
        for i in range(N-1):
            ma = move(self.alpha, i, i+1)
            mb = move(self.beta, i, i+1)
            hop = kron(ma + ma.T, eye(len(self.beta))) + kron(eye(len(self.alpha)), mb + mb.T)
            # Reordering the alpha and beta factors of S_i^+ S_j^- yields a minus sign.
            flip = -kron(ma, mb.T, format='csr')
            self.hop.append(hop.tocsr())
            self.spin_exchange.append((flip + flip.T) / 2)
        raise_a, raise_b = strings(na+1), strings(nb-1)
        ia_up = {x: i for i, x in enumerate(raise_a)}
        ib_up = {x: i for i, x in enumerate(raise_b)}
        rows, cols, signs = [], [], []
        for i, a in enumerate(self.alpha):
            for j, b in enumerate(self.beta):
                for site in range(N):
                    bit = 1 << site
                    if (b & bit) and not (a & bit):
                        rows.append(ia_up[a | bit]*len(raise_b) + ib_up[b ^ bit])
                        cols.append(i*len(self.beta) + j)
                        sites_left = bit - 1
                        signs.append((-1)**(na + bin(a & sites_left).count('1') +
                                                 bin(b & sites_left).count('1')))
        up = coo_matrix((signs, (rows, cols)), shape=(len(raise_a)*len(raise_b), self.size)).tocsr()
        m = (na-nb) / 2
        self.s2 = (up.T @ up + m*(m+1)*eye(self.size)).tocsr()

    def hamiltonian(self, t_a, t_b, u, v_a, v_b):
        t = np.resize([t_a, t_b], N-1)
        v = np.resize([v_a, v_b], N-1)
        # The neutral charge factors include the one-body and constant shifts of V.
        diagonal = u*self.double.sum(axis=1) + (self.charge[:, :-1]*self.charge[:, 1:]) @ v
        return (diags(diagonal) - sum(value*op for value, op in zip(t, self.hop))).tocsr()

    def parity_basis(self, p):
        sign = p*self.parity
        first = np.where(np.arange(self.size) < self.reflected)[0]
        fixed = np.where(np.arange(self.size) == self.reflected)[0] if sign == 1 else np.array([], int)
        rows = np.r_[first, self.reflected[first], fixed]
        cols = np.r_[np.arange(len(first)), np.arange(len(first)), len(first)+np.arange(len(fixed))]
        w = np.full(len(first), 1/np.sqrt(2))
        return csr_matrix((np.r_[w, sign*w, np.ones(len(fixed))], (rows, cols)),
                          shape=(self.size, len(first)+len(fixed)))


def spectrum(sector, h, count):
    values, states, parities = [], [], []
    for p in (1, -1):
        basis = sector.parity_basis(p)
        reduced = (basis.T @ h @ basis).toarray(order='F')
        e, v = eigh(reduced, subset_by_index=[0, min(count+7, len(reduced)-1)],
                    driver='evr', overwrite_a=True, check_finite=False)
        v = basis @ v
        # In a degenerate energy block LAPACK may mix different total spins.
        for group in np.split(np.arange(len(e)), np.where(np.diff(e) > 1e-9)[0]+1):
            if len(group) > 1:
                block = v[:, group]
                _, rotation = np.linalg.eigh(block.T @ (sector.s2 @ block))
                v[:, group] = block @ rotation
        values.extend(e)
        states.append(v)
        parities.extend([p]*len(e))
    order = np.argsort(values, kind='stable')[:count]
    e = np.array(values)[order]
    v = np.concatenate(states, axis=1)[:, order]
    p = np.array(parities)[order]
    s2 = sector.s2 @ v
    s = np.rint((np.sqrt(1+4*np.sum(v*s2, axis=0))-1)/2).astype(int)
    energy_error = np.linalg.norm(h @ v - v*e, axis=0).max()
    spin_error = np.linalg.norm(s2 - v*(s*(s+1)), axis=0).max()
    parity_error = np.linalg.norm(sector.parity*v[sector.reflected] - v*p, axis=0).max()
    assert max(energy_error, spin_error, parity_error) < 1e-7, (energy_error, spin_error, parity_error)
    return e, v, s, p, dict(max_eigen_residual_ev=energy_error,
                           max_spin_residual=spin_error, max_parity_residual=parity_error)


def site_fields(vector, sector):
    return vector**2 @ sector.sz


def validate_limits(m0, m1):
    # Four isolated A dimers have the two-site Hubbard singlet energy per dimer.
    t, u = 1.2, 4.3
    dimer_e = (u - np.sqrt(u*u+16*t*t))/2
    for sector, expected in ((m0, 4*dimer_e), (m1, 3*dimer_e)):
        e = eigsh(sector.hamiltonian(t, 0, u, 0, 0), k=1, which='SA', tol=1e-12,
                  return_eigenvectors=False)
        np.testing.assert_allclose(e, expected, atol=1e-9, rtol=0)

    # From left to right charges alternate +1 and -1. There are 4 doubles.
    i = m0.alpha.index(0b01010101)*len(m0.beta) + m0.beta.index(0b01010101)
    diag = m0.hamiltonian(0, 0, u, 2, 3).diagonal()
    np.testing.assert_allclose(diag[i], 4*u-4*2-3*3, atol=1e-12)


def compare_endpoints(e, v, s, p, sector, sector_m1, h1):
    es = np.flatnonzero(s == 0)[0]
    et = np.flatnonzero(s == 1)[0]
    free_index = np.setdiff1d(np.arange(len(e)), [es, et])[0]
    np.testing.assert_array_equal([es, et, free_index], [0, 1, 2])
    energy, wave = eigsh(h1, k=1, which='SA', tol=1e-12,
                        v0=np.random.default_rng(1729).normal(size=h1.shape[0]))
    triplet = wave[:, 0]
    np.testing.assert_allclose(energy[0], e[et], atol=1e-8, rtol=0)
    np.testing.assert_allclose(sector_m1.s2 @ triplet, 2*triplet, atol=1e-8)
    mz = site_fields(triplet, sector_m1)
    beta = (v[:, es]*v[:, et]) @ sector.sz
    beta *= np.sign(beta[0])
    np.testing.assert_allclose(mz.sum(), 1, atol=1e-10)
    np.testing.assert_allclose(mz, mz[::-1], atol=1e-10)
    np.testing.assert_allclose(beta, -beta[::-1], atol=1e-10)
    return dict(gap_mev=(e[et]-e[es])*1000, E5_minus_ET_ev=e[free_index]-e[et],
                ground_double_per_site=v[:, es]**2 @ sector.double.sum(axis=1) / N,
                m1=mz[0], m2=mz[1], beta1_over_m1=beta[0]/mz[0],
                singlet_parity=int(p[es]), triplet_parity=int(p[et]),
                E5_spin=int(s[free_index]), E5_parity=int(p[free_index])), mz, beta


def ssh_reference(t_a, t_b, sector, sector_m1):
    bonds = np.resize([t_a, t_b], N-1)
    eps, orbitals = np.linalg.eigh(-np.diag(bonds, 1)-np.diag(bonds, -1))
    gap = eps[4]-eps[3]
    m = (orbitals[:, 3]**2 + orbitals[:, 4]**2)/2
    beta = orbitals[:, 3]*orbitals[:, 4] / np.sqrt(2)
    beta *= np.sign(beta[0])
    # Independent one-particle control for both determinant sectors.
    for basis, expect in ((sector, 2*eps[:4].sum()), (sector_m1, 2*eps[:4].sum()+gap)):
        matrix = basis.hamiltonian(t_a, t_b, 0, 0, 0)
        e, vectors = eigsh(matrix, k=1, which='SA', tol=1e-12,
                          v0=np.random.default_rng(1729).normal(size=basis.size))
        np.testing.assert_allclose(e[0], expect, rtol=0, atol=1e-8)
        if basis is sector_m1:
            np.testing.assert_allclose(site_fields(vectors[:, 0], basis), m, atol=1e-9)
    return dict(gap_mev=1000*gap, E5_minus_ET_ev=0.0, ground_double_per_site=0.25,
                m1=m[0], m2=m[1], beta1_over_m1=beta[0]/m[0], singlet_parity=1,
                triplet_parity=-1, E5_spin=0, E5_parity=-1), m, beta


def main():
    sector, sector_m1 = Sector(4, 4), Sector(5, 3)
    assert (sector.size, sector_m1.size) == (4900, 3136)
    validate_limits(sector, sector_m1)
    params = read_csv(OUTPUT / 'fit_parameters.csv')
    heis = OUTPUT.parent.parent / 'heisenberg_core_20261124' / 'output'
    heis_summary = read_csv(heis / 'fit_summary.csv')
    heis_m = read_csv(heis / 'triplet_magnetization.csv')
    heis_pairs = {g: read_csv(heis / f'{g}_low_pairs.csv') for g in GEOMETRIES}
    endpoint_rows, magnetic_rows, spectra, checks, summaries = [], [], [], [], []

    def record(g, model, row, m, beta):
        endpoint_rows.append(dict(geometry=g, model=model, **row))
        for site, value, transition in zip(range(1, 9), m, beta):
            magnetic_rows.append(dict(geometry=g, model=model, site=site, mz=value, beta=transition))

    for g in GEOMETRIES:
        ep, = read_csv(INPUT / g / 'endpoint_observables.csv')
        cas = read_csv(INPUT / g / 'descriptors_400.csv')
        model_inputs = [r for r in params if r['geometry'] == g]
        record(g, 'CAS', dict(gap_mev=ep['delta_edge_mev'], E5_minus_ET_ev=ep['E5_minus_ET_ev'],
            ground_double_per_site=cas[int(ep['singlet_state_id'])]['double_per_site'],
            m1=ep['triplet_magnetization_m_1'], m2=ep['triplet_magnetization_m_2'],
            beta1_over_m1=ep['beta1_over_m1'], singlet_parity=ep['singlet_parity_P'],
            triplet_parity=ep['triplet_parity_P'], E5_spin=ep['E5_spin_s'], E5_parity=ep['E5_parity_P']),
            [ep[f'triplet_magnetization_m_{k}'] for k in range(1, 9)],
            [ep[f'transition_magnetization_beta_{k}'] for k in range(1, 9)])
        hs, = [r for r in heis_summary if r['geometry'] == g and r['window'] == 'low']
        retained = {r['role']: r for r in heis_pairs[g] if r['role'] != 'train'}
        record(g, 'Heisenberg', dict(gap_mev=hs['model_edge_gap_mev'],
            E5_minus_ET_ev=hs['model_e5_minus_et_ev'], ground_double_per_site=0,
            m1=hs['model_m1'], m2=hs['model_m2'], beta1_over_m1='',
            singlet_parity=retained['singlet']['P'], triplet_parity=retained['triplet']['P'],
            E5_spin=retained['E5']['S'], E5_parity=retained['E5']['P']),
            [r['model_mz'] for r in heis_m if r['geometry'] == g and r['window'] == 'low'], ['']*8)

        for r in model_inputs:
            model = r['fit']
            t_a, t_b, u = (float(r[k]) for k in ('t_A', 't_B', 'U'))
            v_a, v_b = (float(r['V_A']), float(r['V_B'])) if model == 'split_V' else (float(r['V']),)*2
            if model == 'main':
                record(g, 'SSH', *ssh_reference(t_a, t_b, sector, sector_m1))
            h = sector.hamiltonian(t_a, t_b, u, v_a, v_b)
            h1 = sector_m1.hamiltonian(t_a, t_b, u, v_a, v_b)
            e, v, s, p, audit = spectrum(sector, h, 400 if model == 'main' else 12)
            row, mz, beta = compare_endpoints(e, v, s, p, sector, sector_m1, h1)
            checks.append(dict(geometry=g, model=model, **audit))
            record(g, model, row, mz, beta)
            print(f'{g} {model:8s} gap={row["gap_mev"]:.3f} meV, E5={row["E5_minus_ET_ev"]:.5f} eV, m2={row["m2"]:.5f}', flush=True)
            if model != 'main':
                continue
            prob = v**2
            doubles = prob.T @ sector.double
            longitudinal = prob.T @ (sector.sz[:, :-1]*sector.sz[:, 1:])
            transverse = np.column_stack([np.sum(v*(op @ v), axis=0) for op in sector.spin_exchange])
            # Any spin eigenstate in M=0 need not be isotropic. Its S=0 states must be.
            np.testing.assert_allclose(transverse[s == 0], 2*longitudinal[s == 0], atol=1e-9)
            corr = longitudinal + transverse
            np.testing.assert_allclose(corr[s == 4], 0.25, atol=1e-9)
            np.testing.assert_allclose(doubles[s == 4], 0, atol=1e-9)
            rank_error = (e - e[0]) - np.sort([float(r['energy_rel_ev']) for r in cas])
            summaries.append(dict(geometry=g, fci_minus_cas_ground_ev=e[0]+float(r['E0'])-float(cas[0]['energy_ev']),
                ordinal_excitation_rmse_ev=np.sqrt(np.mean(rank_error**2)),
                ordinal_excitation_bias_ev=np.mean(rank_error),
                fci_s4_root=int(np.flatnonzero(s == 4)[0]) if np.any(s == 4) else '',
                cas_s4_root=next((r['state_id'] for r in cas if r['spin_s'] == '4'), '')))
            for k in range(len(e)):
                spectra.append(dict(geometry=g, rank=k, energy_ev=e[k]+float(r['E0']),
                    energy_rel_ev=e[k]-e[0], spin_s=s[k], parity=p[k],
                    double_per_site=doubles[k].mean(), neighbor_spin_total=corr[k].sum(),
                    **{f'spin_bond_{j}': val for j, val in enumerate(corr[k], 1)},
                    **{f'double_site_{j}': val for j, val in enumerate(doubles[k], 1)}))

    for name, rows in (('endpoint_comparison.csv', endpoint_rows),
                       ('magnetization_comparison.csv', magnetic_rows),
                       ('fci_spectrum_400.csv', spectra), ('fci_checks.csv', checks),
                       ('spectrum_summary.csv', summaries)):
        write_csv(name, rows)


if __name__ == '__main__':
    main()
