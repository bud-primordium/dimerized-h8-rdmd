"""Build analysis-ready tables with every computed root and explicit coverage."""
import csv, json, sys
from pathlib import Path
import h5py
import numpy as np

ROOT=Path(__file__).resolve().parents[1];EV=27.211386245988
POINTS=json.loads((ROOT/'geometries.json').read_text());OUT=ROOT/'tables';OUT.mkdir(exist_ok=True)
def read(path):return list(csv.DictReader(path.open()))
def save(name,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def run(partial=False):
    neutral=[];cation=[];ends=[];methods=[];hfs=[];ccs=[];fits=[];heis=[];mips=[];spinrows=[];coverage=[];magnet=[]
    for point in POINTS:
        g=point['id'];folder=ROOT/'results'/g
        nn={n:sorted((folder/f'nevpt_n{n}').glob('*.json')) for n in (8,7)}
        cov=dict(geometry=g,n8=len(nn[8]),n7=len(nn[7]),hf=(folder/'hf_cc/hf.json').exists(),
            cc=len(list((folder/'hf_cc').glob('*_cc.json'))),refit=(folder/'refit/complete.json').exists())
        coverage.append(cov)
        if min(cov['n8'],cov['n7'])<400:
            if partial:continue
            raise ValueError(f'Incomplete root coverage: {cov}')
        ref=read(ROOT/'inputs'/g/'descriptors_400.csv')
        rr={n:[json.loads(p.read_text()) for p in nn[n]] for n in (8,7)}
        ec={n:np.array([r['cas_hartree'] for r in rr[n]]) for n in (8,7)}
        en={n:np.array([r['nevpt2_hartree'] for r in rr[n]]) for n in (8,7)}
        spins=np.array([float(r['spin_s']) for r in ref]);ip_c=(min(ec[7])-min(ec[8]))*EV;ip_n=(min(en[7])-min(en[8]))*EV
        xc=(ec[8]-min(ec[8]))*EV;xn=(en[8]-min(en[8]))*EV
        shift=xn-xc;boundc=xc<ip_c;boundn=xn<ip_n;rank=np.argsort(np.argsort(en[8]))
        def endpoint(e):
            ids=np.arange(400);s=ids[spins==0][np.argmin(e[spins==0])];t=ids[spins==1][np.argmin(e[spins==1])]
            others=ids[(ids!=s)&(ids!=t)];q=others[np.argmin(e[others])]
            return s,t,q,(e[t]-e[s])*EV*1000,(e[q]-e[t])*EV
        sc,tc,qc,gc,bc=endpoint(ec[8]);sn,tn,qn,gn,bn=endpoint(en[8])
        line=dict(geometry=g,rbar=point['rbar'],delta=point['delta'],r_A=point['rbar']+6*point['delta']/7,r_B=point['rbar']-8*point['delta']/7,
            ip_cas_ev=ip_c,ip_nevpt2_ev=ip_n,ip_shift_ev=ip_n-ip_c,cation_cas_root=int(np.argmin(ec[7])),cation_nevpt_root=int(np.argmin(en[7])),
            cas_gap_mev=gc,nevpt_gap_mev=gn,gap_shift_mev=gn-gc,gap_change_pct=100*(gn/gc-1),
            cas_e5_gap_ev=bc,nevpt_e5_gap_ev=bn,cas_ratio=bc/gc*1000,nevpt_ratio=bn/gn*1000,
            nevpt_singlet_root=int(sn),nevpt_triplet_root=int(tn),nevpt_e5_root=int(qn),
            cas_below_global_ip=int(sum(boundc)),nevpt_below_global_ip=int(sum(boundn)),
            gained_below_ip=int(sum(~boundc&boundn)),lost_below_ip=int(sum(boundc&~boundn)),
            ranks_changed=int(sum(rank!=np.arange(400))),max_rank_change=int(max(abs(rank-np.arange(400)))),
            shift_min_ev=float(min(shift)),shift_median_ev=float(np.median(shift)),shift_max_ev=float(max(shift)),
            common_below_shift_mean_ev=float(np.mean(shift[boundc&boundn])),
            all400_lowered=int(sum(shift<-1e-8)),all400_raised=int(sum(shift>1e-8)),
            neutral_ground_corr_ev=(en[8][sn]-ec[8][sn])*EV,cation_ground_corr_ev=(en[7][0]-ec[7][0])*EV)
        channels={}
        spath=folder/'spin_channels.json'
        if spath.exists():
            channels={float(r['cation_spin']):r for r in json.loads(spath.read_text())['channels']}
            for s in range(5):
                allowed=[a for a in channels if abs(a-s)==.5]
                ci=min(channels[a]['cas_hartree'] for a in allowed)
                ni=min(channels[a]['nevpt2_hartree'] for a in allowed)
                spinrows.append(dict(geometry=g,neutral_spin=s,cas_threshold_ev=(ci-min(ec[8]))*EV,nevpt_threshold_ev=(ni-min(en[8]))*EV))
        for k in range(400):
            r=ref[k];s=int(spins[k]);allowed=[a for a in channels if abs(a-s)==.5]
            isc=(min(channels[a]['cas_hartree'] for a in allowed)-min(ec[8]))*EV if allowed else None
            isn=(min(channels[a]['nevpt2_hartree'] for a in allowed)-min(en[8]))*EV if allowed else None
            neutral.append(dict(geometry=g,root=k,spin=s,parity=int(r['inversion_parity_P']),
                cas_hartree=ec[8][k],nevpt2_hartree=en[8][k],correction_hartree=en[8][k]-ec[8][k],
                cas_excitation_ev=xc[k],nevpt_excitation_ev=xn[k],excitation_shift_ev=shift[k],nevpt_rank=int(rank[k]),
                double_per_site=float(r['double_per_site']),neighbor_spin_total=float(r['neighbor_spin_total']),
                hop_T_A=float(r['hop_T_A']),hop_T_B=float(r['hop_T_B']),double_total=float(r['double_total']),ncorr_N_total=float(r['ncorr_N_total']),
                cas_ip_ev=ip_c,nevpt_ip_ev=ip_n,below_cas_global_ip=bool(boundc[k]),below_nevpt_global_ip=bool(boundn[k]),
                cas_spin_threshold_ev=isc,nevpt_spin_threshold_ev=isn,
                below_cas_spin_channel=bool(xc[k]<isc) if isc else None,below_nevpt_spin_channel=bool(xn[k]<isn) if isn else None))
            cation.append(dict(geometry=g,root=k,spin=rr[7][k]['spin'],parity=rr[7][k]['parity'],
                cas_hartree=ec[7][k],nevpt2_hartree=en[7][k],correction_hartree=en[7][k]-ec[7][k],
                cas_above_cation_ground_ev=(ec[7][k]-min(ec[7]))*EV,nevpt_above_cation_ground_ev=(en[7][k]-min(en[7]))*EV))
        ends.append(line)
        density_path=folder/'cas_triplet_density.json'
        if density_path.exists():
            density=json.loads(density_path.read_text())
            magnet.append(dict(geometry=g,method='CAS_triplet',**{f'iao_m{i+1}':v for i,v in enumerate(density['iao_m_j'])}))
        methods.extend([dict(geometry=g,method=m,ionization_ev=ip,gap_mev=gap,reference_spin_square=None,converged=True)
            for m,ip,gap in [('CASSCF',ip_c,gc),('SC-NEVPT2',ip_n,gn)]])
        hf_path=folder/'hf_cc/hf.json'
        if hf_path.exists():
            hf=json.loads(hf_path.read_text())['states'];hd={r['state']:r for r in hf}
            for r in hf:
                hfs.append({k:v for k,v in r.items() if not isinstance(v,(list,dict))}|{f'iao_m{i+1}':v for i,v in enumerate(r['iao_m_j'])})
                if r['state'] in ['ROHF_T','HS_UHF']:magnet.append(dict(geometry=g,method=r['state'],**{f'iao_m{i+1}':v for i,v in enumerate(r['iao_m_j'])}))
            bs=min(('BS_ends','BS_alt'),key=lambda n:hd[n]['energy_hartree']);ca=min(('UHF_C','UHF_C_ionized'),key=lambda n:hd[n]['energy_hartree'])
            for label,a,b,c in [('RHF/ROHF','RHF_S','ROHF_T','ROHF_C'),('UHF',bs,'HS_UHF',ca)]:
                gap=(hd[b]['energy_hartree']-hd[a]['energy_hartree'])*EV*1000
                denom=hd[b]['spin_square']-hd[a]['spin_square']
                methods.append(dict(geometry=g,method=label,ionization_ev=(hd[c]['energy_hartree']-hd[a]['energy_hartree'])*EV,gap_mev=gap,
                    reference_spin_square=hd[a]['spin_square'],converged=True,yamaguchi_mev=2*gap/denom if label=='UHF' else None))
            cr={p.name.removesuffix('_cc.json'):json.loads(p.read_text()) for p in (folder/'hf_cc').glob('*_cc.json')}
            for r in cr.values():
                row={k:v for k,v in r.items() if not isinstance(v,(dict,list))}
                if 'ccsdt_hartree' in row:row['ccsd_t_hartree']=row.pop('ccsdt_hartree')
                if 'ccsd_density' in r:row.update({f'iao_m{i+1}':v for i,v in enumerate(r['ccsd_density']['iao_m_j'])})
                ccs.append(row)
                if r['reference'] in ['ROHF_T','HS_UHF'] and 'ccsd_density' in r:magnet.append(dict(geometry=g,method=r['reference']+'-CCSD',**{f'iao_m{i+1}':v for i,v in enumerate(r['ccsd_density']['iao_m_j'])}))
            for family,a,b,c in [('R/RO','RHF_S','ROHF_T','ROHF_C'),('U',bs,'HS_UHF',ca)]:
                for method,key in [('CCSD','ccsd_hartree'),('CCSD(T)','ccsdt_hartree')]:
                    success=all(n in cr and cr[n]['converged'] and key in cr[n] for n in [a,b,c])
                    e=[cr[n][key] for n in [a,b,c]] if success else [None]*3
                    methods.append(dict(geometry=g,method=f'{family}-{method}',ionization_ev=(e[2]-e[0])*EV if success else None,
                        gap_mev=(e[1]-e[0])*EV*1000 if success else None,reference_spin_square=hd[a]['spin_square'],converged=success))
        for name,target in [('electronic_summary.csv',fits),('heisenberg_summary.csv',heis),('model_ionization.csv',mips)]:
            path=folder/'refit'/name
            if path.exists():target.extend(read(path))
    save('neutral_7200.csv',neutral);save('cation_7200.csv',cation);save('geometry_summary.csv',ends)
    save('method_comparison.csv',methods);save('hf_states.csv',hfs);save('cc_states.csv',ccs)
    save('electronic_refits.csv',fits);save('heisenberg_refits.csv',heis);save('model_ionization.csv',mips)
    save('spin_thresholds.csv',spinrows);save('coverage.csv',coverage)
    save('magnetization_comparison.csv',magnet)
    if not partial:
        assert len(ends)==18 and len(neutral)==7200 and len(cation)==7200
        assert all(c['hf'] and c['cc']>=6 and c['refit'] for c in coverage),coverage
        assert len(fits)==144 and len(heis)==72 and len(mips)==144 and len(spinrows)==90
        assert len(magnet)==90
    print('Collected',len(ends),'complete spectra,',len(ccs),'CC references,',len(fits),'electronic fits')

if __name__=='__main__':run('--partial' in sys.argv)
