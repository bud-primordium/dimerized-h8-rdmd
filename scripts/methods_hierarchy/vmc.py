"""G2 CAS/Jastrow VMC, keeping A's orbitals and all nonzero CI coefficients."""
import argparse,copy,hashlib,json,os,sys,time
from pathlib import Path
import h5py
import numpy as np
import pyqmc.api as pyq
from pyqmc.method import mc,linemin
from pyqmc.wf.multiplywf import MultiplyWF
from functools import partial
from pyscf import fci,gto,lib
ROOT=Path(__file__).resolve().parents[1]
A=ROOT/'inputs/member_a_r2'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'reference/common'))
from physics import EnergyMoments,file_sha256
from stable_s2 import StableS2Accumulator
from stable_obdm import StableOBDMAccumulator
SETTINGS=dict(na=4,nb=3,rcut=7.5,ion_cusp=None,cusp_gamma=24,beta_a=.2,beta_b=.5)

class JastrowOnlyWF(MultiplyWF):
    """Same product wavefunction; avoid computing frozen Slater parameter derivatives."""
    def pgradient(self):
        return {'wf2'+k:v for k,v in self.wf_factors[1].pgradient().items()}

def load(sector):
    src=A/'G2/casci_for_c'
    mol,mf,cas=pyq.recover_pyscf(str(src/'hf.chk'),ci_checkfile=str(src/('casci_53_for_c.chk' if sector=='T' else 'casci_for_c.chk')),cancel_outputs=False)
    cas.ci=cas.ci[0].copy()
    mol=gto.M(atom=[('H',tuple(x)) for x in mol.atom_coords()],unit='Bohr',basis='cc-pvtz',spin=2 if sector=='T' else 0,verbose=0)
    assert mol.nelec==((5,3) if sector=='T' else (4,4))
    with h5py.File(src/('triplet_53.h5' if sector=='T' else 'states.h5')) as f: exact=float(f['energy_total_hartree'][0])
    return mol,mf,cas,exact

def amplitude_check(mol,cas,wf):
    cfg=pyq.initial_guess(mol,8);x=mol.eval_gto('GTOval_sph',cfg.configs.reshape(-1,3))@cas.mo_coeff[:,:8]
    x=x.reshape(8,8,8);nu,nd=mol.nelec
    up=np.array([np.linalg.det(x[:,:nu,occ]) for occ in fci.cistring.gen_occslst(range(8),nu)]).T
    dn=np.array([np.linalg.det(x[:,nu:,occ]) for occ in fci.cistring.gen_occslst(range(8),nd)]).T
    direct=np.einsum('bi,ij,bj->b',up,cas.ci,dn)
    sign,log=wf.recompute(cfg);pred=sign*np.exp(log)
    scale=np.vdot(direct,pred)/np.vdot(direct,direct)
    error=float(np.linalg.norm(pred-scale*direct)/np.linalg.norm(pred));assert error<1e-9
    return error

class Density:
    def __init__(self,mol):
        self.nu=mol.nelec[0];self.M=(mol.nelec[0]-mol.nelec[1])/2
        self.bound=(mol.atom_coords()[:-1,2]+mol.atom_coords()[1:,2])/2
        self.edges=np.linspace(-30,30,301)
    def avg(self,configs,wf):
        z=configs.configs[:,:,2];n=len(z)
        region=np.searchsorted(self.bound,z)
        v=np.array([.5*(np.sum(region[:,:self.nu]==i)-np.sum(region[:,self.nu:]==i))/n for i in range(8)])
        assert abs(v.sum()-self.M)<1e-12
        hist=.5*(np.histogram(z[:,:self.nu],self.edges)[0]-np.histogram(z[:,self.nu:],self.edges)[0])/n/.2
        tails=np.array([.5*(np.sum(z[:,:self.nu]<-30)-np.sum(z[:,self.nu:]<-30))/n,.5*(np.sum(z[:,:self.nu]>30)-np.sum(z[:,self.nu:]>30))/n])
        return {'regions':v,'rho_z':hist,'tails':tails}

def collective(wf,cfg,nu):
    n=len(cfg.configs)
    for mode in ['inversion','exchange']:
        p,l=wf.recompute(cfg);p=np.asarray(p).copy();l=np.asarray(l).copy()
        proposal=cfg.copy()
        if mode=='inversion':proposal.configs=-proposal.configs
        else:
            u=np.random.randint(0,nu,n);d=np.random.randint(nu,8,n);ix=np.arange(n)
            proposal.configs[ix,u]=cfg.configs[ix,d];proposal.configs[ix,d]=cfg.configs[ix,u]
        pp,ll=wf.recompute(proposal)
        accept=(np.log(np.random.random(n))<np.minimum(0,2*(ll-l)))&(np.random.random(n)<.5)
        cfg.configs[accept]=proposal.configs[accept];wf.recompute(cfg)

def restore(wf,path,mol):
    with h5py.File(path) as f:
        np.testing.assert_allclose(f.attrs['atom_coords_bohr'],mol.atom_coords(),atol=1e-12)
        assert f.attrs['singlet_source_sha256']==file_sha256(A/'G2/casci_for_c/states.h5')
        assert f.attrs['optimized_sector']=='S' and f.attrs['optimized_root']==0
        for k in f: wf.parameters[k][...]=f[k][:]

def optimize(args):
    mol,mf,cas,exact=load('S');wf,mask=pyq.generate_wf(mol,mf,mc=cas,slater_kws={'tol':0.0},jastrow_kws=SETTINGS)
    assert not any(np.any(v) for k,v in mask.items() if k.startswith('wf1'))
    mask={k:v for k,v in mask.items() if k.startswith('wf2')}
    wf=JastrowOnlyWF(*wf.wf_factors)
    # PyQMC 0.8.1 declares this correlatedoptions default but does not forward it.
    linemin.correlated_compute=partial(linemin.correlated_compute,nsteps=3,nblocks=1)
    if args.jastrow:restore(wf,args.jastrow,mol)
    frozen={k:v.copy() for k,v in wf.parameters.items() if k.startswith('wf1')}
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    wf,history=pyq.line_minimization(wf,pyq.initial_guess(mol,args.nconfig),[pyq.gradient_generator(mol,wf,mask)],max_iterations=args.iterations,npts=7,steprange=.1,stderr_weight=3.,warmup_options={'nblocks':4,'nsteps_per_block':10},vmcoptions={'nblocks':8,'nsteps_per_block':5},hdf_file=str(out/'optimization.h5'),verbose=True)
    for k,v in frozen.items():np.testing.assert_array_equal(wf.parameters[k],v)
    with h5py.File(out/'jastrow.h5','w') as f:
        f.attrs['atom_coords_bohr']=mol.atom_coords();f.attrs['singlet_source_sha256']=file_sha256(A/'G2/casci_for_c/states.h5')
        f.attrs['optimized_sector']='S';f.attrs['optimized_root']=0;f.attrs['settings']=json.dumps(SETTINGS)
        for k,v in wf.parameters.items():
            if k.startswith('wf2'):f[k]=v
    (out/'metadata.json').write_text(json.dumps(vars(args),indent=2))

def sample(args):
    mol,mf,cas,exact=load(args.sector)
    plain,_=pyq.generate_slater(mol,mf,mc=cas,tol=0.0)
    error=amplitude_check(mol,cas,plain)
    if args.jastrow:
        wf,_=pyq.generate_wf(mol,mf,mc=cas,slater_kws={'tol':0.0},jastrow_kws=SETTINGS);restore(wf,args.jastrow,mol)
    else:wf=plain
    cfg=pyq.initial_guess(mol,args.nconfig);spin=StableS2Accumulator(mol.nelec)
    density=Density(mol);acc={'energy':EnergyMoments(mol),'density':density}
    with h5py.File(A/'G2/iao_bare_integrals.h5') as h:local=h['iao_coeff'][:]
    obdm=[StableOBDMAccumulator(mol,local,spin=s,nsweeps=4,warmup=200,naux=args.nconfig) for s in [0,1]]
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    assert not (output/'blocks.h5').exists(), 'Use a new output directory for an independent run.'
    started=time.monotonic()
    (output/'metadata.json').write_text(json.dumps({**vars(args),'exact_cas_hartree':exact,'amplitude_relative_error':error,'nelec':mol.nelec,'job_id':os.environ['SLURM_JOB_ID'],'jastrow_hash':file_sha256(args.jastrow) if args.jastrow else None},indent=2))
    for block in range(args.blocks):
        collective(wf,cfg,mol.nelec[0])
        raw,cfg=mc.vmc_worker(wf,cfg,.5,args.steps,acc)
        raw['S2']=spin.avg(cfg,wf)['S2']
        for s,obs in enumerate(obdm):
            d=obs.avg(cfg,wf);raw[f'obdm{s}']=np.diag(d['value']).real;raw[f'norm{s}']=d['norm'].real
        assert all(np.all(np.isfinite(v)) for v in raw.values())
        mc.vmc_file(str(output/'blocks.h5'),raw,{'seed':args.seed},cfg)
        if (block+1)%16==0:print(json.dumps({'blocks':block+1,'elapsed':time.monotonic()-started,'output':str(output)}),flush=True)
    (output/'complete.json').write_text(json.dumps({'elapsed_s':time.monotonic()-started}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['sample','optimize']);p.add_argument('--sector',default='S',choices=['S','T']);p.add_argument('--jastrow');p.add_argument('--output',required=True);p.add_argument('--seed',type=int,default=20261125);p.add_argument('--nconfig',type=int,default=64);p.add_argument('--blocks',type=int,default=320);p.add_argument('--steps',type=int,default=10);p.add_argument('--iterations',type=int,default=24)
    args=p.parse_args();assert 'SLURM_JOB_ID' in os.environ;lib.num_threads(int(os.environ['SLURM_CPUS_PER_TASK']));np.random.seed(args.seed)
    (sample if args.mode=='sample' else optimize)(args)
