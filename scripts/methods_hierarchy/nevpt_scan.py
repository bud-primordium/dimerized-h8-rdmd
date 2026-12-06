"""All roots are retained; no ionization-window preselection."""
import copy, os, sys, time
import numpy as np
from pyscf import mrpt
from common import ROOT, POINTS, EV, setup, load_cas, write_json

def run(g,n,roots):
    setup();data,base=load_cas(g,n)
    out=ROOT/'results'/g/f'nevpt_n{n}';out.mkdir(parents=True,exist_ok=True)
    for k in roots:
        path=out/f'{k:03d}.json'
        if path.exists():continue
        start=time.monotonic(); mc=copy.copy(base)
        mc.mo_coeff=data['mo_coeff'].copy();mc.ci=data['ci'][k].copy()
        mc.e_tot=float(data['energy'][k]);mc.e_cas=mc.e_tot-mc.mol.energy_nuc()
        pieces={};original={name:getattr(mrpt.nevpt2,name) for name in ('Sr','Srs')}
        for name,func in original.items():
            def hook(*a,_name=name,_func=func,**kw):
                norm,e=_func(*a,**kw);pieces[_name]=[float(norm),float(e)];return norm,e
            setattr(mrpt.nevpt2,name,hook)
        try: corr=float(mrpt.NEVPT(mc,root=0).kernel())
        finally:
            for name,func in original.items():setattr(mrpt.nevpt2,name,func)
        assert np.isfinite(corr)
        np.testing.assert_allclose(corr,sum(x[1] for x in pieces.values()),atol=1e-10)
        row=dict(geometry=g,electrons=n,root=k,cas_hartree=float(data['energy'][k]),
            correction_hartree=corr,nevpt2_hartree=float(data['energy'][k]+corr),
            spin=float(data['spin'][k]),parity=float(data['parity'][k]),channels=pieces,
            seconds=time.monotonic()-start,job_id=os.environ['SLURM_JOB_ID'])
        write_json(path,row);print('ROOT',g,n,k,corr,row['seconds'],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='array':
        task=int(os.environ['SLURM_ARRAY_TASK_ID']);q,batch=divmod(task,16);j,charge=divmod(q,2)
        run(POINTS[j]['id'],8-charge,range(batch*25,(batch+1)*25))
    else:run(sys.argv[1],int(sys.argv[2]),map(int,sys.argv[3].split(',')))
