"""Exact M=+1 triplet density in A/B's common IAO convention."""
import numpy as np
from pyscf import fci
from common import ROOT,POINTS,setup,load_cas,write_json,molecule
from hf_cc_scan import populations
def run(g):
    data,_=load_cas(g,8);root=next(i for i,s in enumerate(data['spin']) if abs(s-1)<1e-6)
    ci=data['ci'][root]
    raised=sum(fci.addons.cre_a(fci.addons.des_b(ci,8,(4,4),i),8,(4,3),i) for i in range(8))
    norm=np.linalg.norm(raised);np.testing.assert_allclose(norm,np.sqrt(2),atol=1e-8);raised/=norm
    s2=fci.spin_op.spin_square0(raised,8,(5,3))[0];np.testing.assert_allclose(s2,2,atol=1e-8)
    dm=fci.direct_spin1.make_rdm1s(raised,8,(5,3));c=data['mo_coeff'][:,:8];dm=np.array([c@d@c.T for d in dm])
    mol=molecule(data['coords'],8,2);s=mol.intor('int1e_ovlp');v,q=np.linalg.eigh(s)
    write_json(ROOT/'results'/g/'cas_triplet_density.json',dict(geometry=g,root=root,spin_square=float(s2),**populations(dm,mol,(q*np.sqrt(v))@q.T,s,data['iao_coeff'])))
if __name__=='__main__':
    setup()
    for p in POINTS:run(p['id'])
