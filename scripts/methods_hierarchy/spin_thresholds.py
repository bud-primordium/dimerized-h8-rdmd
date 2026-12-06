"""Lowest spin-allowed one-electron ionization channels, on frozen orbitals."""
import json, os, sys
import h5py
import numpy as np
from scipy.linalg import eigh
from math import comb
from pyscf import scf, mcscf, fci, mrpt
from common import ROOT, POINTS, EV, setup, molecule, write_json

def run(g):
    setup();out=ROOT/'results'/g/'spin_channels.json'
    if out.exists():return
    with h5py.File(ROOT/'inputs'/g/'n8.h5') as h:coords=h['coords'][:];mo=h['mo_coeff'][:]
    rows=[]
    for spin in (1,3,5,7):
        nalpha=(7+spin)//2;nbeta=7-nalpha;ne=(nalpha,nbeta)
        mol=molecule(coords,7,spin);mc=mcscf.CASCI(scf.ROHF(mol),8,ne,ncore=0);mc.mo_coeff=mo.copy();mc.verbose=0
        h1,core=mc.get_h1eff();eri=mc.get_h2eff();dim=comb(8,nalpha)*comb(8,nbeta)
        addr,ham=fci.direct_spin1.pspace(h1,eri,8,ne,np=dim)
        values,vectors=eigh(ham,subset_by_index=(0,0),overwrite_a=True)
        vec=np.empty(dim);vec[addr]=vectors[:,0];ci=vec.reshape(comb(8,nalpha),comb(8,nbeta))
        s2=float(fci.spin_op.spin_square0(ci,8,ne)[0]);np.testing.assert_allclose(s2,spin/2*(spin/2+1),atol=1e-7)
        mc.ci=ci;mc.e_tot=float(values[0]+core);mc.e_cas=float(values[0]);mc.fcisolver.nroots=1
        corr=float(mrpt.NEVPT(mc).kernel())
        rows.append(dict(cation_spin=spin/2,cas_hartree=float(values[0]+core),nevpt2_hartree=float(values[0]+core+corr),spin_square=s2))
    write_json(out,dict(geometry=g,channels=rows,job_id=os.environ['SLURM_JOB_ID']))

if __name__=='__main__':
    g=POINTS[int(os.environ['SLURM_ARRAY_TASK_ID'])]['id'] if sys.argv[1]=='array' else sys.argv[1]
    run(g)
