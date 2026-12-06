"""Finish slow CC iterations from the same HF checkpoint; retain original attempts."""
import json, os, sys, time
import numpy as np
from pyscf import cc, scf, lib
from common import ROOT, POINTS, setup, load_cas, write_json
from hf_cc_scan import populations

def run(g,chosen=None):
    setup();folder=ROOT/'results'/g/'hf_cc';data,_=load_cas(g,8)
    for path in sorted(folder.glob('*_cc.json')):
        old=json.loads(path.read_text());name=old['reference']
        if (old['converged'] and old.get('lambda_converged',False)) or (chosen and chosen!=name):continue
        checkpoints=sorted(folder.glob(name+'_*.chk'),key=lambda p:int(p.stem.rsplit('_',1)[1]))
        checkpoint=checkpoints[-1] if checkpoints else folder/(name+'.chk')
        mol=lib.chkfile.load_mol(str(checkpoint));stored=lib.chkfile.load(str(checkpoint),'scf')
        mf=scf.UHF(mol) if np.asarray(stored['mo_coeff']).ndim==3 else (scf.RHF(mol) if mol.spin==0 else scf.ROHF(mol))
        for key in ('mo_coeff','mo_occ','mo_energy','e_tot'):setattr(mf,key,stored[key])
        mf.converged=True
        np.testing.assert_allclose(mf.energy_tot(dm=mf.make_rdm1()),mf.e_tot,atol=1e-9,rtol=0)
        start=time.monotonic();solver=cc.CCSD(mf);solver.stdout=open(folder/(name+'_cc_refine.log'),'w');solver.verbose=4
        solver.conv_tol=1e-10;solver.conv_tol_normt=1e-7;solver.max_cycle=1000;solver.diis_space=12
        solver.level_shift=.2;solver.iterative_damping=.8
        solver.kernel()
        result=dict(old);result['previous_attempts']=old.get('previous_attempts',[])+[old]
        result.update(converged=bool(solver.converged),job_id=os.environ['SLURM_JOB_ID'],conv_tol=1e-10,conv_tol_normt=1e-7)
        if solver.converged:
            t1=solver.t1 if isinstance(solver.t1,tuple) else (solver.t1,)
            t2=solver.t2 if isinstance(solver.t2,tuple) else (solver.t2,)
            dt1,dt2=solver.update_amps(solver.t1,solver.t2,solver.ao2mo())
            result['final_amplitude_update_norm']=float(np.linalg.norm(solver.amplitudes_to_vector(dt1,dt2)-solver.amplitudes_to_vector(solver.t1,solver.t2)))
            triples=float(solver.ccsd_t())
            result.update(ccsd_hartree=float(solver.e_tot),triples_hartree=triples,ccsdt_hartree=float(solver.e_tot+triples),
                t1_norm=float(np.sqrt(sum(np.sum(x*x) for x in t1))),t1_max=float(max(np.max(abs(x)) for x in t1)),
                t2_max=float(max(np.max(abs(x)) for x in t2)))
            solver.solve_lambda();dm=np.asarray(solver.make_rdm1(ao_repr=True))
            if dm.ndim==2:dm=np.asarray([dm/2,dm/2])
            s=mol.intor('int1e_ovlp');v,q=np.linalg.eigh(s);s12=(q*np.sqrt(v))@q.T
            result['ccsd_density']=populations(dm,mol,s12,s,data['iao_coeff'])
            result['lambda_converged']=bool(solver.converged_lambda)
            lib.chkfile.dump(str(folder/(name+'_cc_amplitudes.h5')),'ccsd',dict(t1=solver.t1,t2=solver.t2,l1=solver.l1,l2=solver.l2))
        result['seconds']=time.monotonic()-start;write_json(path,result)

if __name__=='__main__':
    g=POINTS[int(os.environ['SLURM_ARRAY_TASK_ID'])]['id'] if sys.argv[1]=='array' else sys.argv[1]
    run(g,sys.argv[2] if len(sys.argv)>2 else None)
