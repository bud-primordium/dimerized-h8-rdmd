"""Longitudinal, zero-temperature dipole absorption of neutral H8, in the shared IAO basis."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from pyscf import fci, scf
from scipy.linalg import eigh

HERE = Path(__file__).resolve().parent
EV = 27.211386245988
EV_PER_PHZ = 4.135667696923859
NELEC = (4, 4)
NORB = 8
ND = 70
BRIGHT = 1e-8


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def model_integrals(row):
    # Chemists' integrals. Expanding V(n_i-1)(n_j-1) adds one-body and constant terms.
    t_a, t_b, u, v = [float(row[k])/EV for k in ('t_A', 't_B', 'U', 'V')]
    h = np.zeros((NORB, NORB))
    eri = np.zeros((NORB,)*4)
    for i in range(NORB):
        eri[i,i,i,i] = u
    for i in range(NORB-1):
        j = i+1
        h[i,j] = h[j,i] = -(t_a if i%2 == 0 else t_b)
        h[i,i] -= v
        h[j,j] -= v
        eri[i,i,j,j] = eri[j,j,i,i] = v
    return h, eri, (NORB-1)*v + float(row['offset_ev'])/EV


def calculate(integrals, dipole, geom, name, ref, out):
    h, eri, core = integrals
    addr, mat = fci.direct_spin1.pspace(h, eri, NORB, NELEC, np=ND**2)
    order = np.argsort(addr)
    np.testing.assert_array_equal(addr[order], np.arange(ND**2))
    if not np.array_equal(order, np.arange(ND**2)):
        mat = mat[np.ix_(order,order)]
    en, vec = eigh(np.asfortranarray(mat), driver='evd', overwrite_a=True)
    ground = np.ascontiguousarray(vec[:,0].reshape(ND,ND))
    probe = fci.direct_spin1.contract_1e(dipole, ground, NORB, NELEC).ravel()
    amplitudes = vec.T @ probe
    de = en-en[0]
    strength = amplitudes**2
    oscillator = 2 * de * strength
    # The spectrum and the ground-state operator variance must exhaust the same weight.
    assert abs(amplitudes[0]) < 1e-7
    np.testing.assert_allclose(strength[1:].sum(), probe@probe - amplitudes[0]**2, atol=1e-9)
    first = np.flatnonzero(oscillator > BRIGHT)[0]
    spin2 = [float(fci.spin_op.spin_square(np.ascontiguousarray(vec[:,i].reshape(ND,ND)),NORB,NELEC)[0])
             for i in (0, first)]
    np.testing.assert_allclose(spin2, 0, atol=1e-8)
    # Reflection in the ascending determinant convention. Each four-electron spin string
    # changes order by six transpositions, so the product has positive permutation sign.
    bits = fci.cistring.make_strings(range(NORB),4)
    indices = {int(b): i for i,b in enumerate(bits)}
    rev = [indices[int(f'{b:08b}'[::-1],2)] for b in bits]
    parity = []
    for i in (0, first):
        w = vec[:,i].reshape(ND,ND)
        parity.append(float(np.sum(w*w[np.ix_(rev,rev)])))
    np.testing.assert_allclose(parity,[1,-1],atol=1e-8)
    if name == 'CAS':
        reference = np.array([float(r['energy_total_hartree']) for r in ref])
        np.testing.assert_allclose(en[:400]+core, reference, rtol=0, atol=1e-8)
    else:
        expected = float(ref['gap_mev'])
        np.testing.assert_allclose(de[1]*EV*1000, expected, atol=1e-4, rtol=0)
    rows = [dict(root=i, energy_ev=de[i]*EV, frequency_pHz=de[i]*EV/EV_PER_PHZ,
                 dipole_sq_au=strength[i], f_parallel=oscillator[i]) for i in range(1,len(en))]
    save_csv(out/f'{geom}_{name}_lines.csv',rows)
    return dict(geometry=geom,method=name,ground_ev=(en[0]+core)*EV,
                first_bright_root=int(first), first_ev=de[first]*EV,
                first_pHz=de[first]*EV/EV_PER_PHZ, first_f=oscillator[first],
                first_dipole_sq_au=strength[first],sum_f=oscillator.sum(),
                ground_spin2=spin2[0],first_spin2=spin2[1],ground_parity=parity[0],
                first_parity=parity[1],dipole_variance=float(strength[1:].sum()),
                ground_gap_ev=de[1]*EV)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('geometry',choices=['G2','G3'])
    parser.add_argument('handoff',type=Path)
    args = parser.parse_args()
    geom = args.geometry
    src = args.handoff/geom
    out = HERE/'output'
    out.mkdir(exist_ok=True)
    inputs = [src/'iao_bare_integrals.h5',src/'casci_for_c/hf.chk',src/'descriptors_400.csv']
    with h5py.File(inputs[0]) as h:
        integrals = h['h1_iao'][:],h['eri_iao'][:],h['core_energy_hartree'][()]
        c = h['iao_coeff'][:]
    mol = scf.chkfile.load_mol(str(inputs[1]))
    np.testing.assert_allclose(c.T@mol.intor_symmetric('int1e_ovlp')@c,np.eye(NORB),atol=1e-8)
    coords = mol.atom_coords()
    axis = coords[-1]-coords[0]
    axis /= np.linalg.norm(axis)
    with mol.with_common_orig(coords.mean(axis=0)):
        dipole = -c.T @ np.einsum('k,kpq->pq',axis,mol.intor_symmetric('int1e_r',comp=3)) @ c
    np.testing.assert_allclose(dipole[::-1,::-1],-dipole,atol=1e-7)
    np.savetxt(out/f'{geom}_dipole_iao_au.csv',dipole,delimiter=',',fmt='%.14g')
    result = [calculate(integrals,dipole,geom,'CAS',read(inputs[2]),out)]
    for row in read(HERE/'parameters.csv'):
        if row['geometry'] == geom:
            result.append(calculate(model_integrals(row),dipole,geom,row['method'],row,out))
    save_csv(out/f'{geom}_summary.csv',result)
    info = {'basis':mol.basis,'axis':axis.tolist(),'coords_bohr':coords.tolist(),
            'bright_threshold_f':BRIGHT,'input_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}}
    (out/f'{geom}_audit.json').write_text(json.dumps(info,indent=2)+'\n')
    print(result, flush=True)


if __name__ == '__main__':
    main()
