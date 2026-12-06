"""Fit the neutral extended Hubbard model to the A r2 handoff."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
INPUT = BASE / 'input'
OUTPUT = BASE / 'output'
GEOMETRIES = ('G1', 'G2', 'G3', 'G4')
MAIN = ('t_A', 't_B', 'U', 'V')
HA_TO_EV = 27.211386245988


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as source:
        return list(csv.DictReader(source))


def write_csv(name, rows):
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / name).open('w', newline='', encoding='utf-8') as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_inputs():
    required = [Path('inputs/geometries.csv')]
    required += [Path(g) / file for g in GEOMETRIES for file in (
        'descriptors_400.csv', 'endpoint_observables.csv',
        'iao_bare_integrals.h5', 'iao_bare_integrals_summary.json')]
    manifest = {}
    for line in (INPUT / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        digest, name = line.split(maxsplit=1)
        manifest[Path(name.lstrip('*'))] = digest
    for name in required:
        if sha256((INPUT / name).read_bytes()).hexdigest() != manifest[name]:
            raise ValueError(f'Input checksum mismatch: {name}')


def column(rows, key):
    return np.array([float(row[key]) for row in rows])


def ols(x, y):
    z = np.column_stack((np.ones(len(x)), x))
    coef, _, rank, _ = np.linalg.lstsq(z, y, rcond=None)
    if rank != z.shape[1]:
        raise ValueError(f'OLS rank {rank} for {z.shape[1]} coefficients')
    return coef, z @ coef


def main():
    verify_inputs()
    parameters, bootstrap, conditioning, states, bare = [], [], [], [], []
    rng = np.random.default_rng(20261125)
    for geometry in GEOMETRIES:
        folder = INPUT / geometry
        rows = read_csv(folder / 'descriptors_400.csv')
        endpoint, = read_csv(folder / 'endpoint_observables.csv')
        roots = column(rows, 'state_id').astype(int)
        np.testing.assert_array_equal(roots, np.arange(400))
        hold = np.isin(roots, [int(endpoint[k]) for k in (
            'singlet_state_id', 'triplet_state_id_M0', 'E5_state_id_M0')])
        assert hold.sum() == 3
        y = column(rows, 'energy_ev')
        np.testing.assert_allclose(y, column(rows, 'energy_total_hartree') * HA_TO_EV)
        x = np.column_stack([column(rows, k) for k in (
            'hop_T_A', 'hop_T_B', 'double_total', 'ncorr_N_total',
            'ncorr_N_A', 'ncorr_N_B')])
        x[:, :2] *= -1
        np.testing.assert_allclose(x[:, 3], x[:, 4:].sum(axis=1), atol=1e-12)
        np.testing.assert_allclose(x[:, 2] / 8, column(rows, 'double_per_site'))
        lowest_double = np.argsort(x[:, 2], kind='stable')[:70]
        for sample, idx in (('all400', np.arange(len(y))), ('low_double70', lowest_double)):
            a = x[idx, :4]
            matrix = (a - a.mean(axis=0)) / a.std(axis=0) / np.sqrt(len(idx))
            singular = np.linalg.svd(matrix, compute_uv=False)
            corr = matrix.T @ matrix
            conditioning.append(dict(geometry=geometry, sample=sample, n=len(idx),
                rank=np.linalg.matrix_rank(matrix), condition=singular[0]/singular[-1],
                **{f'sigma_{i}': v for i, v in enumerate(singular, 1)},
                corr_TA_D=-corr[0, 2], corr_TB_D=-corr[1, 2],
                corr_sumT_D=np.corrcoef(-a[:, :2].sum(axis=1), a[:, 2])[0, 1],
                corr_D_N=corr[2, 3], min_double_per_site=a[:, 2].min()/8,
                max_double_per_site=a[:, 2].max()/8))
        for model, names, data, train in (
            ('main', MAIN, x[:, :4], ~np.zeros(len(y), dtype=bool)),
            ('holdout3', MAIN, x[:, :4], ~hold),
            ('split_V', (*MAIN[:3], 'V_A', 'V_B'), x[:, [0, 1, 2, 4, 5]],
             ~np.zeros(len(y), dtype=bool)),
        ):
            coef, _ = ols(data[train], y[train])
            pred = coef[0] + data @ coef[1:]
            residual = pred - y
            parameters.append(dict(geometry=geometry, fit=model, n_train=int(train.sum()),
                E0=coef[0], **dict(zip(names, coef[1:])),
                **{k: '' for k in ('V', 'V_A', 'V_B') if k not in names},
                rmse_train_ev=np.sqrt(np.mean(residual[train]**2)),
                rmse_endpoint3_ev=np.sqrt(np.mean(residual[hold]**2))))
            for root in roots:
                states.append(dict(geometry=geometry, fit=model, state_id=root,
                    training=bool(train[root]), cas_energy_ev=y[root],
                    expectation_ev=pred[root], residual_ev=residual[root]))
            if model == 'holdout3':
                continue
            draws = np.array([ols(data[ii], y[ii])[0]
                for ii in rng.integers(len(y), size=(2000, len(y)))])
            differences = ((('U_minus_V', coef[3]-coef[4], draws[:, 3]-draws[:, 4]),)
                if model == 'main' else
                (('V_A_minus_V_B', coef[4]-coef[5], draws[:, 4]-draws[:, 5]),))
            for name, value, draws_col in (*zip(('E0', *names), coef, draws.T), *differences):
                lo, median, hi = np.percentile(draws_col, [2.5, 50, 97.5])
                bootstrap.append(dict(geometry=geometry, fit=model, coefficient=name,
                    estimate_ev=value, p025_ev=lo, p50_ev=median, p975_ev=hi, n_boot=len(draws)))

        bare_summary = json.loads((folder / 'iao_bare_integrals_summary.json').read_text())['eV']
        for name, values in (
            ('U', bare_summary['U_by_site']), ('V1', bare_summary['V_nearest_by_bond']),
            ('V2', bare_summary['V_2_by_pair']), ('V3', bare_summary['V_3_by_pair']),
            ('t1', bare_summary['t_by_bond']),
            ('F11_minus_F44', [bare_summary['fock_F11_minus_F44']]),
        ):
            for pos, value in enumerate(values, 1):
                ab = ('A' if pos % 2 else 'B') if name in ('V1', 't1') else ''
                bare.append(dict(geometry=geometry, integral=name, position=pos,
                                 bond_class=ab, bare_ev=value))

    for name, rows in (('fit_parameters.csv', parameters), ('bootstrap.csv', bootstrap),
                       ('conditioning.csv', conditioning), ('state_expectation_fit.csv', states),
                       ('bare_integrals.csv', bare)):
        write_csv(name, rows)


if __name__ == '__main__':
    main()
