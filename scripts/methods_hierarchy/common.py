import json, os
from pathlib import Path
import h5py
import numpy as np
from pyscf import gto, scf, mcscf, lib

ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path('.')
EV = 27.211386245988
POINTS = json.loads((ROOT/'geometries.json').read_text())

def setup():
    assert 'SLURM_JOB_ID' in os.environ
    lib.num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', 2)))

def molecule(coords, n=8, spin=None):
    if spin is None: spin = n % 2
    return gto.M(atom=[('H', p) for p in coords], unit='Bohr', basis='cc-pvtz',
                 charge=8-n, spin=spin, symmetry=False, max_memory=10000, verbose=0)

def load_cas(g, n):
    with h5py.File(ROOT/'inputs'/g/f'n{n}.h5') as h:
        data = {k: h[k][()] for k in h}
    mol = molecule(data['coords'], n)
    mf = scf.RHF(mol) if n == 8 else scf.ROHF(mol)
    mc = mcscf.CASCI(mf, 8, (4, n-4), ncore=0)
    mc.mo_coeff = data['mo_coeff']
    mc.verbose = 0
    mc.fcisolver.nroots = 1
    return data, mc

def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
