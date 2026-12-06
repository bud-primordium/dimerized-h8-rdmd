"""Geometry-complete HF, CCSD and CCSD(T) delta-energy comparison."""
import json, os, sys, time
import numpy as np
from pyscf import scf, cc, lib
from common import ROOT, PROJECT, POINTS, EV, setup, load_cas, molecule, write_json

sys.path.insert(0,str(ROOT/'vendor_a'))
from a4_mean_field import stable_uhf, localized_guess, populations

def stable(mol,dm,folder,name):
    """A's UHF variational space and stability test; its 1e-7 gradient tolerance."""
    mf=scf.UHF(mol);history=[]
    for iteration in range(12):
        mf.chkfile=str(folder/f'{name}_{iteration}.chk')
        solver=mf.newton();solver.conv_tol=1e-11;solver.conv_tol_grad=1e-7;solver.max_cycle=150
        solver.kernel(dm0=dm)
        for key in ('mo_coeff','mo_occ','mo_energy','e_tot','converged'):setattr(mf,key,getattr(solver,key))
        if not mf.converged:
            mf.conv_tol=1e-11;mf.conv_tol_grad=1e-7;mf.max_cycle=150;mf.kernel(dm0=mf.make_rdm1())
        assert mf.converged,name
        trial,_,ok,_=mf.stability(internal=True,external=False,return_status=True)
        history.append(dict(iteration=iteration,energy_hartree=float(mf.e_tot),spin_square=float(mf.spin_square()[0]),internal_stable=bool(ok)))
        write_json(folder/(name+'_stability.json'),history)
        if ok:return mf,history
        dm=mf.make_rdm1(trial,mf.mo_occ)
    raise RuntimeError(f'{name}: stability not reached')

def restricted(mol,folder,name):
    mf=scf.RHF(mol) if mol.spin==0 else scf.ROHF(mol)
    mf.conv_tol=1e-11;mf.conv_tol_grad=1e-7;mf.max_cycle=150
    mf.chkfile=str(folder/(name+'.chk'));mf.kernel()
    if not mf.converged:
        mf=mf.newton();mf.conv_tol=1e-12;mf.conv_tol_grad=1e-8;mf.max_cycle=180;mf.kernel()
    assert mf.converged,name
    return mf

def run(g,only_hf=False):
    out=ROOT/'results'/g/'hf_cc'
    if (out/'hf.json').exists():
        saved=[json.loads(p.read_text()) for p in out.glob('*_cc.json')]
        if only_hf or (len(saved)==6 and all(r['converged'] and r.get('lambda_converged',False) for r in saved)):
            return
    setup();data,_=load_cas(g,8);coords=data['coords'];iao=data['iao_coeff']
    out=ROOT/'results'/g/'hf_cc';out.mkdir(parents=True,exist_ok=True)
    mol=molecule(coords);s=mol.intor('int1e_ovlp');v,q=np.linalg.eigh(s);s12=(q*np.sqrt(v))@q.T
    hf={};history={}
    for name,n,spin in [('RHF_S',8,0),('ROHF_T',8,2),('ROHF_C',7,1)]:
        m=molecule(coords,n,spin);m.stdout=open(out/(name+'.log'),'w');m.verbose=4
        hf[name]=restricted(m,out,name)
    for name,order in [('BS_ends','ends'),('BS_alt','alternating')]:
        m=molecule(coords);m.stdout=open(out/(name+'.log'),'w');m.verbose=4
        hf[name],history[name]=stable(m,localized_guess(iao,order),out,name)
    m=molecule(coords,8,2);m.stdout=open(out/'HS_UHF.log','w');m.verbose=4
    hf['HS_UHF'],history['HS_UHF']=stable(m,hf['ROHF_T'].make_rdm1(),out,'HS_UHF')
    m=molecule(coords,7,1);m.stdout=open(out/'UHF_C.log','w');m.verbose=4
    hf['UHF_C'],history['UHF_C']=stable(m,hf['ROHF_C'].make_rdm1(),out,'UHF_C')
    best_bs=min(('BS_alt','BS_ends'),key=lambda x:hf[x].e_tot)
    b=hf[best_bs];occ=np.array(b.mo_occ).copy();occ[1,3]=0
    dm=b.make_rdm1(b.mo_coeff,occ)
    m=molecule(coords,7,1);m.stdout=open(out/'UHF_C_ionized.log','w');m.verbose=4
    hf['UHF_C_ionized'],history['UHF_C_ionized']=stable(m,dm,out,'UHF_C_ionized')
    summaries=[]
    for name,mf in hf.items():
        dm=mf.make_rdm1()
        if dm.ndim==2:dm=np.array([dm/2,dm/2])
        s2=float(mf.spin_square()[0]) if hasattr(mf,'spin_square') else 0.
        summaries.append(dict(geometry=g,state=name,electrons=mf.mol.nelectron,spin_projection=mf.mol.spin/2,
            energy_hartree=float(mf.e_tot),spin_square=s2,converged=bool(mf.converged),
            internal_stable=history[name][-1]['internal_stable'] if name in history else None,
            gradient_norm=float(np.linalg.norm(mf.get_grad(mf.mo_coeff,mf.mo_occ))),
            **populations(dm,mf.mol,s12,s,iao)))
    write_json(out/'hf.json',dict(states=summaries,stability=history,job_id=os.environ['SLURM_JOB_ID']))
    if only_hf:return
    best_c=min(('UHF_C','UHF_C_ionized'),key=lambda x:hf[x].e_tot)
    choices=['RHF_S','ROHF_T','ROHF_C',best_bs,'HS_UHF',best_c]
    for name in choices:
        target=out/(name+'_cc.json')
        if target.exists():continue
        start=time.monotonic();mf=hf[name]
        solver=cc.CCSD(mf);solver.verbose=4
        solver.stdout=open(out/(name+'_cc.log'),'w')
        solver.max_cycle=200;solver.conv_tol=1e-10;solver.conv_tol_normt=1e-8
        solver.diis_space=10
        error=None
        try:solver.kernel()
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
            solver.converged=False;error=str(exc)
        # A second starting point is only needed when the original iteration fails.
        attempts=[dict(converged=bool(solver.converged),energy=float(solver.e_tot) if np.isfinite(solver.e_tot) else None,error=error)]
        if not solver.converged:
            solver=cc.CCSD(mf);solver.stdout=open(out/(name+'_cc_retry.log'),'w');solver.verbose=4
            solver.max_cycle=300;solver.conv_tol=1e-10;solver.conv_tol_normt=1e-8
            solver.level_shift=.2;solver.iterative_damping=.5;solver.diis_space=12
            error=None
            try:solver.kernel()
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                solver.converged=False;error=str(exc)
            attempts.append(dict(converged=bool(solver.converged),energy=float(solver.e_tot) if np.isfinite(solver.e_tot) else None,error=error))
        result=dict(geometry=g,reference=name,electrons=mf.mol.nelectron,reference_s2=float(mf.spin_square()[0]) if hasattr(mf,'spin_square') else 0.,
            converged=bool(solver.converged),attempts=attempts,job_id=os.environ['SLURM_JOB_ID'])
        if solver.converged:
            t1=solver.t1 if isinstance(solver.t1,tuple) else (solver.t1,)
            t2=solver.t2 if isinstance(solver.t2,tuple) else (solver.t2,)
            triples=float(solver.ccsd_t())
            result.update(ccsd_hartree=float(solver.e_tot),triples_hartree=triples,
                ccsdt_hartree=float(solver.e_tot+triples),
                t1_norm=float(np.sqrt(sum(np.sum(x*x) for x in t1))),
                t1_max=float(max(np.max(abs(x)) for x in t1)),t2_max=float(max(np.max(abs(x)) for x in t2)))
            solver.solve_lambda()
            dm=solver.make_rdm1(ao_repr=True)
            if isinstance(dm,tuple):dm=np.array(dm)
            if dm.ndim==2:dm=np.array([dm/2,dm/2])
            result['ccsd_density']=populations(dm,mf.mol,s12,s,iao)
            result['lambda_converged']=bool(solver.converged_lambda)
        result['seconds']=time.monotonic()-start
        write_json(target,result);print('CC',g,name,result,flush=True)

if __name__=='__main__':
    g=POINTS[int(os.environ['SLURM_ARRAY_TASK_ID'])]['id'] if sys.argv[1]=='array' else sys.argv[1]
    run(g,'--hf-only' in sys.argv)
