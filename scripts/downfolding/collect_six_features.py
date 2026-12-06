"""Extract the six paper-style descriptors from the existing delta CAS roots."""
import csv
import os
from pathlib import Path
import sys

import h5py
import numpy as np
from pyscf import fci, gto


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
from geometry import chain

sys.path.insert(0, str(PROJECT / "ab_initio/dimerized_member_a_20261123"))
from a2_iao import localized_observables, make_iao
from deterministic_common import (
    HA_TO_EV, JobEvidence, NELEC_44, NORB, inversion_audit, symmetrize_states,
)


def main():
    task = int(os.environ["SLURM_ARRAY_TASK_ID"])
    delta = task / 20
    tag = f"d{task:02d}"
    local_scan = HERE.parent / "delta_scan_20261124" / "runs" / "scan_7237665"
    handoff = PROJECT / "handoff/20261123_dimerized_member_a_r2/G2"
    uniform = PROJECT / "ab_initio/phase_01_hf_casscf/runs/casscf_6700311/h8"
    if task == 0:
        source = uniform / "states.h5"
    elif task == 5:
        source = handoff / "casci_for_c/states.h5"
    else:
        source = local_scan / tag / "states.h5"

    with h5py.File(source, "r") as handle:
        mo = handle["mo_coeff"][:]
        coords = handle["atom_coords_bohr"][:]
        energies = handle["energy_total_hartree"][:]
        states = handle["ci"][:]
    _, expected_coords = chain(3.0, delta)
    np.testing.assert_allclose(coords, expected_coords, rtol=0, atol=1e-12)

    mol = gto.M(atom=[("H", point) for point in coords], unit="Bohr",
                basis="cc-pvtz", spin=0, verbose=0)
    overlap = mol.intor("int1e_ovlp")
    audit = HERE / "audit_six_features" / tag
    audit.mkdir(parents=True, exist_ok=True)
    job = JobEvidence(audit, tag, "GMM six-feature descriptor extraction")
    inversion, _ = inversion_audit(mol, mo, overlap, audit)
    if task == 0:
        states, _ = symmetrize_states(energies, states, NELEC_44, inversion,
                                      audit)
    _, rotation, _ = make_iao(
        mol, mo[:, :NORB], overlap, inversion,
        [(state, NELEC_44) for state in states],
        audit, job,
    )

    rows = []
    for root, state in enumerate(states):
        local = fci.addons.transform_ci_for_orbital_rotation(
            state, NORB, NELEC_44, rotation
        )
        desc, _, total_spin = localized_observables(local)
        rows.append({
            "cas_root": root,
            "spin_s": int(round((np.sqrt(1 + 4 * total_spin) - 1) / 2)),
            "energy_relative_ev": float((energies[root] - energies[0]) * HA_TO_EV),
            "double_per_site": desc["double_per_site"],
            "neighbor_spin_total": desc["neighbor_spin_total"],
            "hopping_1": desc["hopping_1"],
            "hopping_2": desc["hopping_2"],
            "hopping_3": desc["hopping_3"],
        })
    np.testing.assert_allclose(
        [row["energy_relative_ev"] for row in rows],
        [(energy - energies[0]) * HA_TO_EV for energy in energies],
        rtol=0, atol=1e-12,
    )
    output = HERE / "six_features" / tag
    output.mkdir(parents=True, exist_ok=False)
    with (output / "descriptors_400.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    job.complete()
    print(f"delta={delta:.2f}, roots={len(rows)}, source={source}", flush=True)


if __name__ == "__main__":
    main()
