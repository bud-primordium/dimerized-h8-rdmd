"""Select low-energy roots by the existing symmetry quotas within the M=2 low-D cluster."""
import csv
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
B = HERE.parent
SCAN = B / 'rbar_scan_20261124'
RADII = (3.4, 3.2, 3.0, 2.8, 2.6, 2.4)
FEATURES = ('energy_ev', 'double_per_site', 'neighbor_spin_total', 'hopping_1', 'hopping_2', 'hopping_3')

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def save(name, rows):
    with (HERE / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    members, audits = [], []
    for i, r in enumerate(RADII):
        original = SCAN / 'runs/scan_7238036' / f'r{i:02d}_{r:.1f}' / 'descriptors_400.csv'
        raw = read(original)
        full = read(HERE / 'input' / f'r{r:.1f}.csv') if 'hopping_1' not in raw[0] else raw
        keys = [(int(x['spin_s']), int(x['inversion_parity_P'])) for x in raw]
        assert len(raw) == len(full) == 400
        assert all(int(a['cas_root']) == int(s['cas_root']) == j and keys[j] == (int(s['spin_s']),int(s['inversion_parity_P'])) for j,(a,s) in enumerate(zip(raw,full)))
        e = np.array([float(x.get('energy_ev', x.get('energy_total_ev'))) for x in raw])
        np.testing.assert_allclose(e, [float(x['energy_ev']) for x in full], rtol=0, atol=1e-7)
        for k in ['double_per_site'] + [f'neighbor_spin_{j}' for j in range(7)]:
            np.testing.assert_allclose([float(x[k]) for x in full],[float(x[k]) for x in raw],rtol=0,atol=1e-7)
        x = np.array([[float(a[k]) for k in FEATURES] for a in full])
        z = (x-x.mean(0))/x.std(0)
        fits = []
        for start in range(32):
            g = GaussianMixture(n_components=2, covariance_type='full', reg_covar=1e-6, tol=1e-6,
                                max_iter=600, n_init=1, init_params=('kmeans','k-means++')[start%2],
                                random_state=20261122+start).fit(z)
            if g.converged_:
                fits.append((g.bic(z), start, g))
        bic, seed, model = min(fits, key=lambda v:v[0])
        labels = model.predict(z)
        low = np.argmin([x[labels==k,1].mean() for k in (0,1)])
        pool = labels == low
        prob = model.predict_proba(z)[:,low]
        ref = read(SCAN / 'output/pairs' / f'r{r:.1f}_low_pairs.csv')
        old = {int(a['cas_root']) for a in ref}
        quota = Counter(keys[g] for g in old)
        assert len(old)==12 and keys[:2] == [(0,1),(1,-1)]
        new = set()
        for key, n in quota.items():
            available = [j for j in range(2,400) if pool[j] and keys[j]==key]
            selected = sorted(available, key=lambda j:e[j])[:n]
            assert len(selected)==n, (r,key,n,len(available))
            new.update(selected)
        assert len(new)==12
        for j,a in enumerate(full):
            members.append(dict(r=r,root=j,S=keys[j][0],P=keys[j][1],E_exc_eV=e[j]-e[0],
                                Cnn=a['neighbor_spin_total'],D=a['double_per_site'],p_low=prob[j],
                                low=int(pool[j]),holdout=int(j<2),old12=int(j in old),new12=int(j in new)))
        audits.append(dict(r=r,bic=bic,best_start=seed,n_low=int(pool.sum()),holdout0_low=int(pool[0]),
                           holdout1_low=int(pool[1]),common=len(old&new),outgoing=' '.join(map(str,sorted(old-new))),
                           incoming=' '.join(map(str,sorted(new-old))), roots=' '.join(map(str,sorted(new)))))
        print(audits[-1],flush=True)
    save('membership.csv',members)
    save('selection.csv',audits)

if __name__=='__main__':
    with threadpool_limits(1):
        main()
