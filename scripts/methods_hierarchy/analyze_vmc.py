"""Independent-replica and reblocked Monte Carlo uncertainties."""
import csv,json,sys
from pathlib import Path
import h5py
import numpy as np
from scipy.stats import t
from scipy.integrate import cumulative_trapezoid
EV=27.211386245988

def estimate(x):
    # x: independent chains x post-warmup blocks x observable components.
    means=x.mean(axis=1);mean=means.mean(axis=0);rep=means.std(axis=0,ddof=1)/np.sqrt(len(x))
    errors={}
    for f in [1,2,4,8,16]:
        n=x.shape[1]//f
        grouped=x[:,:n*f].reshape((len(x),n,f)+x.shape[2:]).mean(axis=2)
        errors[str(f)]=np.sqrt(np.sum(grouped.var(axis=1,ddof=1)/n,axis=0))/len(x)
    se=np.maximum(rep,np.max(np.array(list(errors.values())),axis=0))
    return {'mean':mean.tolist(),'stderr':se.tolist(),'replica_means':means.tolist(),'replica_stderr':rep.tolist(),'reblocking_stderr':{k:v.tolist() for k,v in errors.items()}}

def analyze(root,mode):
    result={}
    for sector in ['S','T']:
        paths=sorted(root.glob(f'{mode}_{sector}_*/blocks.h5'))
        assert len(paths)>=2
        met=[json.loads(p.with_name('metadata.json').read_text()) for p in paths]
        data=[]
        for p in paths:
            with h5py.File(p) as h:data.append({k:h[k][64:] for k in ['energytotal','energytotal2','densityregions','densityrho_z','densitytails','S2','acceptance','obdm0','obdm1','norm0','norm1']})
        n=min(len(x['energytotal']) for x in data);assert n>=32
        series={k:np.array([d[k][:n] for d in data]).real for k in data[0]}
        obs={k:estimate(v) for k,v in series.items() if k not in ['obdm0','obdm1','norm0','norm1']}
        # Ratio of pooled auxiliary integrals; delete-one-group jackknife includes numerator/denominator covariance.
        def moment(a):return .5*(a['obdm0']/a['norm0']-a['obdm1']/a['norm1'])
        pool={k:series[k].mean(axis=(0,1)) for k in ['obdm0','obdm1','norm0','norm1']}
        m=moment(pool);groups={k:series[k][:,:n//16*16].reshape(len(paths),-1,16,8).mean(axis=2).reshape(-1,8) for k in pool}
        count=len(groups['obdm0']);loo=np.array([moment({k:(v.sum(axis=0)-v[i])/(count-1) for k,v in groups.items()}) for i in range(count)])
        err=np.sqrt((count-1)/count*np.sum((loo-loo.mean(axis=0))**2,axis=0))
        replica_m=moment({k:series[k].mean(axis=1) for k in pool})
        err=np.maximum(err,replica_m.std(axis=0,ddof=1)/np.sqrt(len(paths)))
        obs['iao_magnetization']={'mean':m.tolist(),'stderr':err.tolist()}
        se=obs['energytotal']['stderr'];energy=obs['energytotal']['mean'];s2=obs['S2'];upper=s2['mean']+t.ppf(.95,len(paths)-1)*s2['stderr']
        result[sector]={'observables':obs,'replicas':len(paths),'retained_blocks_per_replica':n,'warmup_blocks':64,'nconfig':met[0]['nconfig'],'steps':met[0]['steps'],'energy_ev_stderr':se*EV,'cas_energy_hartree':met[0]['exact_cas_hartree'],'energy_cas_z':(energy-met[0]['exact_cas_hartree'])/se,'spin_95_upper':upper,'spin_purity_pass':bool(upper<=(.02 if sector=='S' else 2.04)),'max_region_sum_error':float(np.max(abs(series['densityregions'].sum(axis=2)-(0 if sector=='S' else 1)))),'local_energy_variance_ha2':obs['energytotal2']['mean']-energy**2,'metadata':met}
        result[sector]['observables']['mirror_region_average']=estimate(.5*(series['densityregions']+series['densityregions'][:,:,::-1]))
        result[sector]['max_line_integral_error']=float(np.max(abs(.2*series['densityrho_z'].sum(axis=2)+series['densitytails'].sum(axis=2)-(0 if sector=='S' else 1))))
        # Mean differences between chain halves expose residual drift without treating walkers as independent.
        result[sector]['energy_half_drift_ha']=float(series['energytotal'][:,n//2:].mean()-series['energytotal'][:,:n//2].mean())
        ref=root.parent/'reference'
        if ref.exists():
            region=np.array(json.loads((ref/'G2_region_magnetization.json').read_text())['methods']['CAS_triplet']['M_I']) if sector=='T' else np.zeros(8)
            line=np.genfromtxt(ref/'G2_realspace_spin_density.csv',delimiter=',',names=True)
            z=line['z_bohr'];rho=line['CAS_triplet_spin_z_density'] if sector=='T' else np.zeros(len(z))
            integ=cumulative_trapezoid(rho,z,initial=0)
            target=np.diff(np.interp(np.linspace(-30,30,301),z,integ))/.2
            def zmax(name,target):
                val=obs[name];err=np.array(val['stderr']);d=np.array(val['mean'])-target
                active=err>1e-12
                return float(np.max(abs(d[active]/err[active])))
            check={'region_max_abs_z':zmax('densityregions',region),'line_density_max_abs_z':zmax('densityrho_z',target),'line_density_bin_width_bohr':.2}
            if mode=='plain':
                check['plain_validation_pass']=bool(abs(result[sector]['energy_cas_z'])<3 and check['region_max_abs_z']<3.5 and check['line_density_max_abs_z']<4.5 and result[sector]['spin_purity_pass'])
            result[sector]['comparison_to_cas']=check
    out=root/f'{mode}_summary.json';out.write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':
    result=analyze(Path(sys.argv[1]),sys.argv[2]);
    for s,d in result.items():print(s,{k:d[k] for k in ['energy_ev_stderr','energy_cas_z','spin_95_upper','spin_purity_pass','max_region_sum_error','local_energy_variance_ha2']},d['observables']['densityregions'])
