"""Fit ratios by symmetry-resolved operator matching, then fit one energy scale."""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import product
from math import comb
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment, minimize, minimize_scalar
from scipy.sparse import coo_matrix, diags, hstack
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
HUB = HERE.parent / 'hubbard_ssh_20261125'
sys.path.insert(0, str(HUB))
from fci import Sector
from fit import GEOMETRIES, column, read_csv
sys.path.insert(0, str(HERE.parent / 'g2_heisenberg_20261124'))
from fit_g2 import save_csv

HUBBARD_KEYS = ('hop_T_A', 'hop_T_B', 'double_total', 'ncorr_N_total')
HOPPING_KEYS = ('hopping_1', 'hopping_2')
HUBBARD_BOUNDS = np.array([[.20, 2.8], [0, 12], [0, 6]])


class DegenerateCutoff(Exception):
    """The selected spin-parity quota would break a degenerate model level."""


def spin_bases(sector):
    """Resolve S^2 in small fixed-occupation blocks within each reflection sector."""
    for p in (1, -1):
        mirror = sector.parity_basis(p)
        s2 = (mirror.T @ sector.s2 @ mirror).tocsr()
        graph = s2.copy()
        graph.data[abs(graph.data) < 1e-12] = 0
        graph.eliminate_zeros()
        n, labels = connected_components(graph, directed=False)
        parts = {s: [] for s in range(5)}
        for i in range(n):
            idx = np.flatnonzero(labels == i)
            values, vectors = np.linalg.eigh(s2[idx][:, idx].toarray())
            spins = np.rint((np.sqrt(1+4*values)-1)/2).astype(int)
            np.testing.assert_allclose(values, spins*(spins+1), atol=1e-10)
            for s in set(spins):
                v = vectors[:, spins == s]
                row, col = np.nonzero(abs(v) > 1e-13)
                parts[s].append(coo_matrix((v[row, col], (idx[row], col)),
                    shape=(s2.shape[0], v.shape[1])).tocsr())
        for s, blocks in parts.items():
            if blocks:
                z = (mirror @ hstack(blocks, format='csr')).tocsr()
                yield (s, p), z


class Hubbard:
    def __init__(self):
        sector = Sector(4, 4)
        charge = sector.charge
        ops = (sum(sector.hop[::2]), sum(sector.hop[1::2]),
               diags(sector.double.sum(1)), diags((charge[:, :-1]*charge[:, 1:]).sum(1)))
        self.blocks = {}
        for key, z in spin_bases(sector):
            projected = [(z.T @ op @ z).tocsr() for op in ops]
            self.blocks[key] = projected
        assert sum(ops[0].shape[0] for ops in self.blocks.values()) == 4900

    def solve(self, ratios, quotas):
        t, u, v = ratios
        result = {}
        for key, count in quotas.items():
            a, b, d, n = self.blocks[key]
            h = (-t*a-b+u*d+v*n).toarray(order='F')
            dim = h.shape[0]
            en, vectors = eigh(h, subset_by_index=(0, min(count+4, dim)-1), driver='evr',
                               check_finite=False, overwrite_a=True)
            for ids in np.split(np.arange(len(en)), np.flatnonzero(np.diff(en)>1e-9)+1):
                if len(ids) > 1:
                    vec = vectors[:, ids]
                    _, rotation = np.linalg.eigh(vec.T @ (d @ vec))
                    vectors[:, ids] = vec @ rotation
            if count < dim and en[count] - en[count-1] <= 1e-9:
                raise DegenerateCutoff(key, en[count-1:count+1])
            vec = vectors[:, :count]
            feat = np.column_stack([(vec*(op @ vec)).sum(0) for op in (a,b,d,n)])
            result[key] = (en, feat)
        return result


def hopping_matrix(r):
    a = np.diag(np.ones(8-r), r)
    return a+a.T


class Hopping:
    def __init__(self, alternating=False):
        if alternating:
            a = np.diag(np.arange(7)%2 == 0, 1).astype(float)
            b = np.diag(np.arange(7)%2 == 1, 1).astype(float)
            self.ops = np.array([b+b.T, a+a.T])
        else:
            self.ops = np.array([hopping_matrix(r) for r in (1,2)])
        self.occ = np.asarray([n for n in product(range(3), repeat=8) if sum(n)==8])
        self.single = (self.occ==1).sum(1)
        self.weights = {}
        for s in range(5):
            self.weights[s] = np.array([comb(int(n), int(n//2-s)) -
                (comb(int(n), int(n//2-s-1)) if n//2>s else 0) if n//2>=s else 0
                for n in self.single])
        assert sum(w.sum() for w in self.weights.values()) == 4900

    def solve(self, ratios, quotas):
        h = -self.ops[0]-ratios[0]*self.ops[1]
        e, phi = np.linalg.eigh(h)
        for idx in np.split(np.arange(8), np.flatnonzero(np.diff(e)>1e-10)+1):
            if len(idx)>1:
                q = phi[:, idx]
                _, rotation = np.linalg.eigh(q.T @ q[::-1])
                phi[:, idx] = q @ rotation
        op = np.einsum('ki,akl,li->ia', phi, self.ops, phi)
        p = np.where((phi*phi[::-1]).sum(0)<0, -1, 1)
        np.testing.assert_allclose(phi[::-1], phi*p, atol=1e-9)
        en, f = self.occ @ e, self.occ @ op
        total_p = (-1)**(self.occ[:, p<0].sum(1))
        result = {}
        for key, count in quotas.items():
            spin, parity = key
            rows = np.flatnonzero(total_p==parity)
            candidates = np.repeat(rows, self.weights[spin][rows])
            idx = candidates[np.lexsort((f[candidates,1], f[candidates,0], np.round(en[candidates],10)))[:count]]
            assert len(idx)==count
            result[key] = (en[idx], f[idx])
        return result


def assign(cas, model, sigma):
    rows = []
    for key, (ids, feature) in cas.items():
        energy, mf = model[key]
        distance = cdist(feature/sigma, mf/sigma, metric='sqeuclidean')
        i, j = linear_sum_assignment(distance)
        rows.extend((int(ids[a]), key, int(b), energy[b], distance[a,b], feature[a], mf[b])
                    for a,b in zip(i,j))
    return sorted(rows, key=lambda row: row[0])


def assign_reserved(cas_rows, model_rows, reserved, sigma, energy, feature_names):
    """Assign the held CAS endpoints to the matching lowest model roots."""
    result = []
    for key, cas_ids in reserved.items():
        if len(cas_ids) == 0:
            continue
        cas_ids = np.asarray(cas_ids, dtype=int)
        model_e, model_feature = model_rows[key]
        model_ids = np.arange(len(cas_ids))
        cas_feature = np.column_stack([column(cas_rows, name)[cas_ids] for name in feature_names])
        if feature_names == HUBBARD_KEYS:
            cas_feature[:, :2] *= -1
        distance = cdist(cas_feature/sigma, model_feature[model_ids]/sigma,
                         metric='sqeuclidean')
        left, right = linear_sum_assignment(distance)
        for i, j in zip(left, right):
            result.append(dict(cas_root=int(cas_ids[i]), model_root=int(model_ids[j]),
                spin_s=key[0], parity=key[1], match_cost=float(distance[i,j]),
                cas_energy_ev=float(energy[cas_ids[i]]),
                model_eigenvalue_dimensionless=float(model_e[model_ids[j]])))
    return result


def energy_fit(rows, energy, train_roots=None):
    selected = rows if train_roots is None else [r for r in rows if r[0] in train_roots]
    en = np.array([r[3] for r in selected])
    target = energy[[r[0] for r in selected]]
    x = en-en.mean()
    scale = x @ (target-target.mean()) / (x@x)
    offset = target.mean()-scale*en.mean()
    return scale, offset, np.sqrt(np.mean((scale*en+offset-target)**2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('geometry', choices=GEOMETRIES)
    p.add_argument('model', choices=('hubbard_ssh','t1_t2','ssh'))
    p.add_argument('--refine', action='store_true')
    p.add_argument('--holdout', action='store_true', help='reserve roots 0, 1, 2 from both stages')
    args = p.parse_args()
    g, family = args.geometry, args.model
    output = HERE/'output'
    name = f'{g}_{family}'+('_holdout3' if args.holdout else '')
    keys = {'hubbard_ssh': HUBBARD_KEYS, 't1_t2': HOPPING_KEYS,
            'ssh': ('hop_T_B', 'hop_T_A')}[family]
    rows = read_csv(HUB/'input'/g/'descriptors_400.csv')
    sym = list(zip(column(rows,'spin_s').astype(int), column(rows,'inversion_parity_P').astype(int)))
    f = np.column_stack([column(rows,k) for k in keys])
    energy = column(rows,'energy_ev')
    quotas = dict(sorted(Counter(sym).items()))
    ids = {k: np.flatnonzero([key==k for key in sym]) for k in quotas}
    keep = np.arange(len(rows)) >= (3 if args.holdout else 0)
    cas = {k: (i[keep[i]], f[i[keep[i]]]) for k,i in ids.items()}
    sigma = f[keep].std(0)
    assert len(rows)==400 and np.all(sigma>0)

    model = Hubbard() if family=='hubbard_ssh' else Hopping(alternating=family=='ssh')
    reserved = {k: int(np.count_nonzero(~keep[i])) for k,i in ids.items()}

    def match(levels):
        # Fit only the 397 training roots, using a complete assignment within
        # each (S,P) block after reserving the lowest model roots.
        training = {k:(e[reserved[k]:], v[reserved[k]:]) for k,(e,v) in levels.items()}
        matched = assign(cas, training, sigma)
        return [(a,k,i+reserved[k],*rest) for a,k,i,*rest in matched]

    history = []
    @lru_cache(maxsize=None)
    def objective(ratios):
        try:
            matched = match(model.solve(ratios, quotas))
            loss = np.mean([r[4] for r in matched])
        except DegenerateCutoff:
            loss = np.inf  # The quota split an exactly degenerate shell.
        history.append([*ratios, loss])
        return loss
    def target(x):
        return objective(tuple(map(float,x)))

    if family=='hubbard_ssh':
        baseline, = [r for r in read_csv(HUB/'output/fit_parameters.csv') if r['geometry']==g and r['fit']=='main']
        start = np.array([float(baseline[k])/float(baseline['t_B']) for k in ('t_A','U','V')])
        scan_path = output/f'{name}_scan.csv'
        if args.refine:
            history.extend([float(r[k]) for k in ('ratio_1','ratio_2','ratio_3','cost_per_state')]
                           for r in read_csv(scan_path))
            first = np.asarray(min(history, key=lambda r:r[-1])[:-1])
            target(first)
            result = minimize(target, first, bounds=HUBBARD_BOUNDS, method='Nelder-Mead',
                options={'maxfev':145, 'xatol':.004, 'fatol':2e-5, 'adaptive':True,
                         'initial_simplex':np.vstack([first, first+np.diag([.025,.13,.10])])})
            success = result.success
        else:
            sobol = qmc.Sobol(d=3, scramble=True, seed=261126).random_base2(m=5)
            trials = qmc.scale(sobol,HUBBARD_BOUNDS[:,0],HUBBARD_BOUNDS[:,1])
            trials = np.vstack([start,trials,[1.,4.5,2.]])
            coarse = sorted([(target(x),i) for i,x in enumerate(trials)])
            starts = [start,trials[coarse[0][1]]]
            if np.allclose(*starts):
                starts[1] = trials[coarse[1][1]]
            local = [minimize(target,x,bounds=HUBBARD_BOUNDS,method='Nelder-Mead',
                     options={'maxfev':55,'xatol':.012,'fatol':2e-4,'adaptive':True}) for x in starts]
            success = all(r.success for r in local)
    else:
        start = np.array([0. if family=='t1_t2' else 1.])
        grid = np.linspace(-2,2,161) if family=='t1_t2' else np.linspace(.2,2.8,161)
        loss = np.array([target([r]) for r in grid])
        for i in np.flatnonzero((loss[1:-1]<=loss[:-2]) & (loss[1:-1]<=loss[2:]))+1:
            minimize_scalar(lambda r:target([r]),bounds=(grid[i-1],grid[i+1]),method='bounded',
                            options={'xatol':1e-6})
        success = True

    chosen = min(history,key=lambda r:r[-1])
    ratios, loss = chosen[:-1], chosen[-1]
    assert np.isfinite(loss)
    levels = model.solve(ratios,quotas)
    pairs = match(levels)
    assert len(pairs)==sum(keep)
    assert len({(key,i) for _,key,i,*_ in pairs})==sum(keep)
    train_roots=set(np.flatnonzero(keep))
    scale, offset, rmse = energy_fit(pairs,energy,train_roots if args.holdout else None)
    base = match(model.solve(start,quotas))
    bs,bo,br = energy_fit(base,energy,train_roots if args.holdout else None)
    held_rows = []
    if args.holdout:
        held_by_root={}
        used_per_sector = Counter()
        for root in np.flatnonzero(~keep):
            key=tuple(sym[root])
            model_energy,model_feature=levels[key]
            level_index = used_per_sector[key]
            used_per_sector[key] += 1
            cas_feature=f[root]
            if family=='hubbard_ssh': cas_feature=cas_feature.copy(); cas_feature[:2]*=-1
            cost=np.sum(((cas_feature-model_feature[level_index])/sigma)**2)
            held_by_root[int(root)]=(float(model_energy[level_index]),float(cost),key,level_index)
        if not {0,1,2}.issubset(held_by_root):
            raise ValueError('The held endpoint set is not fully paired')
        all_levels=sorted((float(e),key[0],key[1]) for key,(energies,_) in levels.items() for e in energies)
        ground_singlet=next(e for e,s,p in all_levels if s==0)
        ground_triplet=next(e for e,s,p in all_levels if s==1)
        e5=all_levels[2][0]
        predicted_gap=(ground_triplet-ground_singlet)*scale*1000
        predicted_e5=(e5-ground_triplet)*scale
        heldout_rmse=float(np.sqrt(np.mean([(held_by_root[int(root)][0]*scale+offset-energy[root])**2
                                            for root in np.flatnonzero(~keep)])))
    else:
        held_by_root={}
        predicted_gap=''; predicted_e5=''; heldout_rmse=''
    result = dict(geometry=g,model=family,n_pairs=int(sum(keep)),cost_per_state=loss,
        energy_scale_ev=scale,offset_ev=offset,energy_rmse_ev=rmse,
        base_cost_per_state=target(start),base_energy_rmse_ev=br,
        gap_mev=predicted_gap,cas_gap_mev=(energy[1]-energy[0])*1000,
        next_gap_ev=predicted_e5,cas_next_gap_ev=energy[2]-energy[1],
        heldout_rmse_ev=heldout_rmse,evals=len(history),optimizer_converged=success)
    parameter_names = {'hubbard_ssh': ('t_A','t_B','U','V'), 't1_t2': ('t_1','t_2'),
                       'ssh': ('t_B','t_A')}[family]
    rs = [ratios[0],1,*ratios[1:]] if family=='hubbard_ssh' else [1,*ratios]
    result.update({k:scale*r for k,r in zip(parameter_names,rs)})
    result.update({f'ratio_{i+1}':r for i,r in enumerate(ratios)})
    output.mkdir(exist_ok=True)
    save_csv(output/f'{name}_summary.csv',[result])
    save_csv(output/f'{name}_scan.csv',[{**{f'ratio_{i+1}':a for i,a in enumerate(row[:-1])},
        'cost_per_state':row[-1]} for row in history])
    save_csv(output/f'{name}_pairs.csv',[
        dict(cas_root=a,spin_s=k[0],parity=k[1],model_rank_in_block=i,
             cas_energy_ev=energy[a],model_energy_ev=scale*e+offset,cost=d,
             **{f'cas_{key}':value for key,value in zip(keys,fa)},
             **{f'model_{key}':value for key,value in zip(keys,fm)})
        for a,k,i,e,d,fa,fm in pairs])
    if args.holdout:
        save_csv(output/f'{name}_holdout_pairs.csv',[
            dict(cas_root=root,model_rank_in_block=held_by_root[int(root)][3],spin_s=sym[root][0],
                 parity=sym[root][1],role='held_out',match_cost=held_by_root[int(root)][1],
                 cas_energy_ev=energy[root],model_energy_ev=held_by_root[int(root)][0]*scale+offset)
            for root in np.flatnonzero(~keep)])
    print(result,flush=True)


if __name__=='__main__':
    main()
