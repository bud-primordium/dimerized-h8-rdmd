"""Re-solve both models and repeat the assignment after verifying identical optimization inputs."""
import csv
from pathlib import Path
import sys
import numpy as np
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'rbar_spin_correlation_20261126'
sys.path.insert(0,str(BASE))
from compare_hubbard_fingerprint import RBAR, HELD, SCAN, assign, fingerprint_loss, HubbardSpinFingerprint
from prepare_planes import read_cas, save
from fit_g2 import mirror_reduce, spin_space, solve_model

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def main():
    members=read(HERE/'membership.csv')
    sources={'heisenberg_archive':'model','ssh_spin_fit':'reduced'}
    archived={}
    for m,suffix in sources.items():
        summary=read(BASE/'output'/f'rbar_fingerprint_{suffix}_summary.csv')
        pairs=read(BASE/'output'/f'rbar_fingerprint_{suffix}_pairs.csv')
        for r in RBAR:
            select=lambda x:x['model']==m and float(x['rbar_bohr'])==r
            archived[r,m]=next(x for x in summary if select(x)),{int(x['cas_root']):x for x in pairs if select(x)}
    groups,_=spin_space(4)
    ssh=HubbardSpinFingerprint()
    report=[];pair_table=[]
    for i,r in enumerate(RBAR):
        geom=[x for x in members if float(x['r'])==r]
        energy,sym,bonds,_=read_cas(SCAN/'runs/scan_7238036'/f'r{i:02d}_{r:.1f}'/'descriptors_400.csv')
        ids=np.array([int(x['root']) for x in geom if int(x['new12'])])
        original={int(x['root']) for x in geom if int(x['old12'])}
        # Equal training data and unchanged model objective imply equal optimal fitted ratios.
        assert set(ids)==original and len(original)==12 and all(int(x['low']) for x in geom if int(x['new12']) or int(x['holdout']))
        packed={k:ids[np.all(sym[ids]==k,axis=1)] for k in sorted(set(map(tuple,sym[ids])))}
        cas={k:(roots,mirror_reduce(bonds[roots])) for k,roots in packed.items()}
        quota={k:len(roots)+int(k in HELD) for k,roots in packed.items()}
        for m in sources:
            old,old_pairs=archived[r,m]
            assert set(old_pairs)==set(ids)
            ratio=float(old['ratio_A_B'])
            if m=='heisenberg_archive':
                levels={k:(en[:quota[k]],mirror_reduce(corr[:quota[k]]))
                        for k,(en,corr,_) in solve_model(groups,ratio).items() if k in quota}
            else:
                levels=ssh.solve((ratio,0.,0.),quota,include_cutoff_shell=True)
            pairs=assign(cas,levels)
            rms=float(np.sqrt(fingerprint_loss(pairs)))
            diff=rms-float(old['fingerprint_rms'])
            assert abs(diff)<1e-6,(r,m,rms,diff)
            for root,key,rank,en,d in pairs:
                prev=old_pairs[root]
                pair_table.append(dict(r=r,model=m,root=root,S=key[0],P=key[1],new_model_index=rank,
                                       old_model_index=prev['model_index_in_block'],distance=np.linalg.norm(d),
                                       old_distance=prev['distance'],d17=d[0],d26=d[1],d35=d[2],d4=d[3]))
            ranks_equal=sum(int(old_pairs[root]['model_index_in_block'])==rank for root,key,rank,en,d in pairs)
            report.append(dict(r=r,model=m,n_low=sum(int(x['low']) for x in geom),n_common=len(original&set(ids)),
                               ratio=ratio,original_rms=old['fingerprint_rms'],gmm_rms=rms,delta_rms=diff,
                               identical_pair_indices=ranks_equal))
            print(report[-1],flush=True)
    save(HERE/'comparison.csv',report)
    save(HERE/'pairs.csv',pair_table)

if __name__=='__main__':
    with threadpool_limits(2):
        main()
