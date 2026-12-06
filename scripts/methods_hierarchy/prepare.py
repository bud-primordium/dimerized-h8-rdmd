"""Read frozen A/B roots, reuse A's IAO definitions, diagonalize the cation."""
import csv, hashlib, shutil, sys, time
from pathlib import Path
import h5py
import numpy as np
from scipy.linalg import eigh
from pyscf import ao2mo, fci, scf, mcscf
from common import ROOT, PROJECT, POINTS, EV, setup, molecule, write_json

sys.path.insert(0, str(ROOT/'vendor_a'))
from deterministic_common import inversion_audit, symmetrize_states, spin_square, parity, JobEvidence
from a2_iao import make_iao, localized_observables

def run(point):
    setup(); start=time.monotonic(); g=point['id']; out=ROOT/'inputs'/g
    out.mkdir(parents=True, exist_ok=True)
    src=Path(point['source']); digest=hashlib.sha256(src.read_bytes()).hexdigest()
    with h5py.File(src) as h:
        coords=h['atom_coords_bohr'][:]; mo=h['mo_coeff'][:]
        ci=h['ci'][:400]; en=h['energy_total_hartree'][:400]
    bonds=np.diff(coords[:,2])
    np.testing.assert_allclose(bonds[::2],point['rbar']+6*point['delta']/7,atol=1e-10)
    np.testing.assert_allclose(bonds[1::2],point['rbar']-8*point['delta']/7,atol=1e-10)
    mol=molecule(coords); mf=scf.RHF(mol); ov=mf.get_ovlp()
    inv,audit=inversion_audit(mol,mo,ov,out)
    assert (audit['even_count_at_1e-6'],audit['odd_count_at_1e-6'])==(4,4)
    if g=='D00': ci,_=symmetrize_states(en,ci,(4,4),inv,out)
    if 'integrals' in point:
        with h5py.File(point['integrals']) as h: iao=h['iao_coeff'][:]; rot=h['active_to_iao'][:]
        shutil.copy2(point['descriptors'],out/'descriptors_400.csv')
        rows=list(csv.DictReader((out/'descriptors_400.csv').open()))
        np.testing.assert_allclose(en,[float(r['energy_total_hartree']) for r in rows],atol=1e-11)
        spins=np.array([int(r['spin_s']) for r in rows]); pars=np.array([int(r['inversion_parity_P']) for r in rows])
    else:
        job=JobEvidence(out,g,'C frozen reference descriptors')
        iao,rot,_=make_iao(mol,mo[:,:8],ov,inv,[(c,(4,4)) for c in ci],out,job)
        rows=[]; spins=[]; pars=[]
        for k,c in enumerate(ci):
            local=fci.addons.transform_ci_for_orbital_rotation(c,8,(4,4),rot)
            desc,_,s2=localized_observables(local)
            s=int(round((np.sqrt(1+4*s2)-1)/2)); p=parity(c,(4,4),inv)
            assert abs(s2-s*(s+1))<1e-6 and abs(abs(p)-1)<1e-6
            spins.append(s);pars.append(int(round(p)))
            rows.append(dict(state_id=k,cas_root=k,energy_total_hartree=en[k],energy_ev=en[k]*EV,
                energy_rel_ev=(en[k]-en[0])*EV,cas_spin_square=s2,spin_s=s,
                inversion_parity_raw=p,inversion_parity_P=pars[-1],**desc))
        with (out/'descriptors_400.csv').open('w') as stream:
            w=csv.DictWriter(stream,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    with h5py.File(out/'n8.h5','w') as h:
        for k,v in dict(coords=coords,mo_coeff=mo,ci=ci,energy=en,spin=spins,parity=pars,iao_coeff=iao).items():h[k]=v
    m7=molecule(coords,7); mf7=scf.ROHF(m7); mc=mcscf.CASCI(mf7,8,(4,3),ncore=0);mc.mo_coeff=mo
    h1,core=mc.get_h1eff();eri=mc.get_h2eff()
    addr,ham=fci.direct_spin1.pspace(h1,eri,8,(4,3),np=3920)
    e7,v=eigh(ham,subset_by_index=(0,399),driver='evr',overwrite_a=True,check_finite=False)
    c7=np.empty((400,3920));c7[:,addr]=v.T;c7=c7.reshape(400,70,56);e7+=core
    s7=np.array([spin_square(c,(4,3)) for c in c7]);s7=(np.sqrt(1+4*s7)-1)/2
    p7=np.array([parity(c,(4,3),inv) for c in c7])
    np.testing.assert_allclose(2*s7,np.rint(2*s7),atol=1e-6)
    with h5py.File(out/'n7.h5','w') as h:
        for k,v in dict(coords=coords,mo_coeff=mo,ci=c7,energy=e7,spin=s7,parity=p7,iao_coeff=iao).items():h[k]=v
    write_json(out/'provenance.json',dict(**point,source_sha256=digest,nroots8=400,nroots7=400,
        ip_cas_ev=(e7[0]-en[0])*EV,seconds=time.monotonic()-start,inversion=audit))
    print(g,'PREPARED',e7[0],(e7[0]-en[0])*EV,flush=True)

if __name__=='__main__':
    import os
    point=POINTS[int(os.environ['SLURM_ARRAY_TASK_ID'])] if sys.argv[1]=='array' else next(p for p in POINTS if p['id']==sys.argv[1])
    if not (ROOT/'inputs'/point['id']/'provenance.json').exists():run(point)
