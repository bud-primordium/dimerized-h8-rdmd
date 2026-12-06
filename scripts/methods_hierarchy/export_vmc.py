"""Export scalar observables and spatial densities with explicit state identities."""
import csv,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
EV=27.211386245988
def write(name,rows):
    with open(ROOT/f'tables/{name}.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for mode in ['plain','shared']:
    r=json.loads((ROOT/f'results/{mode}_summary.json').read_text())
    energy=[];mag=[];line=[]
    for sector,d in r.items():
        o=d['observables']
        identity={'geometry':'G2','sector':sector,'cas_root_M0':0 if sector=='S' else 1,'input_root':0,'nelec_up':4 if sector=='S' else 5,'nelec_down':4 if sector=='S' else 3,'target_S':0 if sector=='S' else 1,'CAS_P':1 if sector=='S' else -1}
        energy.append({**identity,'energy_hartree':o['energytotal']['mean'],'energy_stderr_hartree':o['energytotal']['stderr'],'CAS_energy_hartree':d['cas_energy_hartree'],'S2':o['S2']['mean'],'S2_stderr':o['S2']['stderr'],'S2_95_upper':d['spin_95_upper'],'spin_purity_pass':d['spin_purity_pass'],'local_energy_variance_hartree2':d['local_energy_variance_ha2']})
        for i in range(8):
            mag.append({**identity,'region':i+1,'MI':o['densityregions']['mean'][i],'MI_stderr':o['densityregions']['stderr'][i],'iao_m':o['iao_magnetization']['mean'][i],'iao_m_stderr':o['iao_magnetization']['stderr'][i]})
        for i in range(300):
            line.append({'geometry':'G2','sector':sector,'z_center_bohr':-29.9+i*.2,'bin_width_bohr':.2,'rho_spin_hbar_per_bohr':o['densityrho_z']['mean'][i],'stderr':o['densityrho_z']['stderr'][i]})
    write(f'{mode}_energies',energy);write(f'{mode}_magnetization',mag);write(f'{mode}_line_density',line)
    if mode=='shared':
        assert all(d['spin_purity_pass'] for d in r.values())
        hashes={m['jastrow_hash'] for d in r.values() for m in d['metadata']};assert len(hashes)==1
        seeds=[m['seed'] for d in r.values() for m in d['metadata']];assert len(set(seeds))==len(seeds)
        es=r['S']['observables']['energytotal'];et=r['T']['observables']['energytotal']
        gap=(et['mean']-es['mean'])*EV*1000
        se=math.hypot(es['stderr'],et['stderr'])*EV*1000
        (ROOT/'tables/vmc_gap.json').write_text(json.dumps({'gap_mev':gap,'stderr_mev':se,'common_jastrow_sha256':list(hashes)[0],'relative_sampling_budget_for_10mev_stderr':(se/10)**2},indent=2))
