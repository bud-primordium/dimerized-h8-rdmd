import argparse
import csv
from pathlib import Path

import h5py
import numpy as np
from pyscf import ao2mo, fci, lo, mcscf
from scipy.optimize import linear_sum_assignment

from deterministic_common import (
    DenseFCISolver, HA_TO_EV, JobEvidence, NELEC_44, NORB, REVERSAL, load_rhf, max_abs, parity,
    save_json, verify_seal,
)
from geometry_input import EXPECTED


def make_iao(mol, active, overlap, inversion, states, output, job):
    rdms = np.array([fci.direct_spin1.make_rdm1s(state, NORB, electrons) for state, electrons in states])
    trace_error = max(max_abs(np.trace(rdm, axis1=1, axis2=2) - electrons)
                      for rdm, (_, electrons) in zip(rdms, states))
    job.check("active_rdm_electron_count_max_error", trace_error, trace_error < 1e-8)
    stacked = np.concatenate([*rdms[:, 0], *rdms[:, 1]], axis=1)
    natural_rotation, ensemble_singular, _ = np.linalg.svd(stacked, full_matrices=False)
    natural = active @ natural_rotation
    local = lo.orth.vec_lowdin(lo.iao.iao(mol, natural, minao="minao"), overlap)
    in_overlap = overlap @ local
    populations = np.array([
        np.sum(local[start:stop] * in_overlap[start:stop], axis=0)
        for _, _, start, stop in mol.aoslice_by_atom()
    ])
    rows, columns = linear_sum_assignment(-populations)
    order = columns[np.argsort(rows)]
    local = local[:, order]
    populations = populations[:, order]
    local *= np.sign(local[np.argmax(np.abs(local), axis=0), np.arange(NORB)])
    rotation = active.T @ overlap @ local
    flipped = []
    for left in range(NORB // 2):
        right = NORB - 1 - left
        if (rotation.T @ inversion @ rotation)[left, right] < 0:
            local[:, right] *= -1
            rotation[:, right] *= -1
            flipped.append(right)
    singular = np.linalg.svd(rotation, compute_uv=False)
    orthogonality_error = max_abs(rotation.T @ rotation - np.eye(NORB))
    ao_orthogonality_error = max_abs(local.T @ overlap @ local - np.eye(NORB))
    reconstruction_error = max_abs(local - active @ rotation)
    phase_error = max_abs(rotation.T @ inversion @ rotation - REVERSAL)
    audit = {
        "rotation_singular_values": singular.tolist(),
        "ensemble_rdm_singular_values": ensemble_singular.tolist(),
        "max_WtW_error": orthogonality_error, "max_iao_orthogonality_error": ao_orthogonality_error,
        "max_iao_reconstruction_error": reconstruction_error, "max_mirror_phase_error": phase_error,
        "mirror_phase_flips_zero_based": flipped,
        "site_mulliken_populations": np.diag(populations).tolist(),
    }
    with h5py.File(output / "iao_orbitals.h5", "x") as handle:
        for name, value in {
            "iao_coeff": local, "active_to_iao": rotation, "atom_assignment": np.arange(NORB),
            "atom_orbital_mulliken_population": populations, "natural_coeff": natural, "ao_overlap": overlap,
        }.items():
            handle[name] = value
    save_json(output / "iao_audit.json", audit)
    job.check("iao_rotation_orthogonality", orthogonality_error, orthogonality_error < 1e-7)
    job.check("iao_ao_orthogonality", ao_orthogonality_error, ao_orthogonality_error < 1e-7)
    job.check("iao_rotation_singular_values", singular.tolist(), max_abs(singular - 1) < 1e-7)
    job.check("iao_reconstruction", reconstruction_error, reconstruction_error < 1e-7)
    job.check("iao_mirror_phase", phase_error, phase_error < 1e-7)
    return local, rotation, rdms


def pair_expectations(uu, ud, dd, left, right):
    same = uu[left, left, right, right] + dd[left, left, right, right]
    opposite = ud[left, left, right, right] + ud[right, right, left, left]
    longitudinal = (same - opposite) / 4
    transverse = -ud[left, right, right, left]
    return longitudinal, transverse, same + opposite


def neutral_charge(occupations, pair_density, left, right):
    return pair_density - occupations[left] - occupations[right] + 1


def pair_operator_checks(job):
    evidence = {}
    for name, state, expected_charge, expected_spin in (
        ("singlet_one_per_site", np.array([[0, 1], [1, 0]]) / np.sqrt(2), 0, -0.75),
        ("triplet_one_per_site", np.array([[0, 1], [-1, 0]]) / np.sqrt(2), 0, 0.25),
        ("doublon_and_empty", np.array([[1., 0], [0, 0]]), -1, 0),
    ):
        (up, down), (uu, ud, dd) = fci.direct_spin1.make_rdm12s(state, 2, (1, 1))
        longitudinal, transverse, pair_density = pair_expectations(uu, ud, dd, 0, 1)
        charge = neutral_charge(np.diag(up + down), pair_density, 0, 1)
        spin = longitudinal + transverse
        evidence[name] = {"neutral_charge": float(charge), "spin_correlation": float(spin)}
        job.check(f"pair_operator_{name}", evidence[name],
                  max(abs(charge - expected_charge), abs(spin - expected_spin)) < 1e-12)


def localized_observables(state):
    (up, down), (uu, ud, dd) = fci.direct_spin1.make_rdm12s(state, NORB, NELEC_44)
    rdm = up + down
    occ = np.diag(rdm)
    double = np.einsum("iiii->i", ud)
    left, right = np.triu_indices(NORB, 1)
    longitudinal, transverse, density = pair_expectations(uu, ud, dd, left, right)
    spins = longitudinal + transverse
    nearest = right - left == 1
    bond_spin = spins[nearest]
    bond_charge = neutral_charge(occ, density, left, right)[nearest]
    hopping = rdm[left, right] + rdm[right, left]
    bond_hop = hopping[nearest]
    end = (left == 0) & (right == NORB - 1)
    total_spin = 0.75 * np.sum(occ - 2 * double) + 2 * spins.sum()
    row = {}
    for key, values in (
        ("occ", occ), ("double", double), ("neighbor_spin", bond_spin), ("longitudinal", longitudinal[nearest]),
        ("transverse", transverse[nearest]), ("hop_bond", bond_hop), ("ncorr_bond", bond_charge),
    ):
        row.update({f"{key}_{index}": float(value) for index, value in enumerate(values)})
    row.update(
        double_per_site=float(double.mean()), double_total=float(double.sum()),
        neighbor_spin_total=float(bond_spin.sum()),
        longitudinal_total=float(longitudinal[nearest].sum()), transverse_total=float(transverse[nearest].sum()),
        spin_O_A=float(bond_spin[::2].sum()), spin_O_B=float(bond_spin[1::2].sum()),
        hop_T_A=float(bond_hop[::2].sum()), hop_T_B=float(bond_hop[1::2].sum()),
        hopping_1=float(hopping[nearest].sum()), hopping_2=float(hopping[right - left == 2].sum()),
        hopping_3=float(hopping[right - left == 3].sum()),
        ncorr_N_A=float(bond_charge[::2].sum()), ncorr_N_B=float(bond_charge[1::2].sum()),
        ncorr_N_total=float(bond_charge.sum()),
        end_spin_S1S8=float(spins[end].item()), end_charge_neg_cov=float(occ[0] * occ[-1] - density[end].item()),
    )
    return row, np.array([up, down]), total_spin


def write_descriptors(output, rows):
    with (output / "descriptors_400.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with h5py.File(output / "descriptors_400.h5", "x") as handle:
        handle.attrs["spin_convention"] = "S = sigma/2; hbar = 1"
        handle.attrs["bond_indexing"] = "zero-based 0,2,4,6 are rA; 1,3,5 are rB"
        handle.attrs["columns"] = list(rows[0])
        for key in rows[0]:
            handle[key] = [row[key] for row in rows]


def integrals_summary(h1, eri, core):
    on_site = np.einsum("iiii->i", eri)
    direct = np.einsum("ppqq->pq", eri)
    fock = h1 + np.einsum("pqrr->pq", eri) - 0.5 * np.einsum("prrq->pq", eri)
    neighbor = np.diag(direct, 1)
    fock_bonds = np.diag(fock, 1)
    summary = {
        "core_energy": core, "U_by_site": on_site.tolist(), "U_mean": float(on_site.mean()),
        "V_nearest_by_bond": neighbor.tolist(), "V_A_by_bond": neighbor[::2].tolist(),
        "V_B_by_bond": neighbor[1::2].tolist(), "V_A_mean": float(neighbor[::2].mean()),
        "V_B_mean": float(neighbor[1::2].mean()), "V_2_by_pair": np.diag(direct, 2).tolist(),
        "V_3_by_pair": np.diag(direct, 3).tolist(), "V_2_mean": float(np.diag(direct, 2).mean()),
        "V_3_mean": float(np.diag(direct, 3).mean()), "fock_diagonal": np.diag(fock).tolist(),
        "fock_nearest_by_bond": fock_bonds.tolist(), "t_by_bond": (-fock_bonds).tolist(),
        "t_A_mean": -float(fock_bonds[::2].mean()), "t_B_mean": -float(fock_bonds[1::2].mean()),
        "fock_F11_minus_F44": float(fock[0, 0] - fock[3, 3]),
    }
    return {"hartree": summary, "eV": {key: (np.asarray(value) * HA_TO_EV).tolist()
                                       for key, value in summary.items()}}


def export_integrals(output, hf, mo, local, rotation, reference, job):
    cas = mcscf.CASCI(hf, NORB, NELEC_44)
    h1, core = cas.get_h1eff(mo)
    eri = ao2mo.restore(1, cas.get_h2eff(mo), NORB)
    h1 = rotation.T @ h1 @ rotation
    eri = np.einsum("pqrs,pi,qj,rk,sl->ijkl", eri, rotation, rotation, rotation, rotation, optimize=True)
    path = output / "iao_bare_integrals.h5"
    with h5py.File(path, "x") as handle:
        handle.attrs["eri_notation"] = "chemist (pq|rs)"
        handle["h1_iao"] = h1
        handle["eri_iao"] = eri
        handle["core_energy_hartree"] = core
        handle["iao_coeff"] = local
        handle["active_to_iao"] = rotation
    solver = DenseFCISolver(hf.mol)
    solver.nroots = len(reference)
    with h5py.File(path, "r") as handle:
        recovered_energy, _ = solver.kernel(handle["h1_iao"][:], handle["eri_iao"][:], NORB, NELEC_44,
                                            ecore=handle["core_energy_hartree"][()])
    error = max_abs(reference - recovered_energy)
    job.check("bare_iao_integrals_readback_eigenvalues_max_error_hartree", error, error < 1e-9)
    save_json(output / "iao_bare_integrals_summary.json", integrals_summary(h1, eri, core))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("geometry", choices=EXPECTED)
    root = Path(parser.parse_args().geometry)
    output = root / "a2"
    output.mkdir(exist_ok=False)
    job = JobEvidence(output, root.name, "A2")
    sealed = root / "casci_for_c"
    assert (root / "a1" / "complete.json").is_file() or (root / "a1_retry" / "complete.json").is_file()
    hashes = verify_seal(sealed)
    pair_operator_checks(job)
    with h5py.File(sealed / "states.h5", "r") as handle:
        mo, overlap, inversion = (handle[key][:] for key in ("mo_coeff", "ao_overlap", "inversion_matrix"))
        ci, energies, spins, spin_s, p_active = (handle[key][:] for key in (
            "ci", "energy_total_hartree", "spin_square", "spin_s", "inversion_parity_raw"
        ))
    with (output / "pyscf.log").open("x", encoding="utf-8") as log:
        hf = load_rhf(sealed / "hf.chk", log)
        local, rotation, rdms = make_iao(hf.mol, mo[:, :NORB], overlap, inversion,
                                         [(state, NELEC_44) for state in ci], output, job)
        rows = []
        diagnostics = {name: 0.0 for name in ("rdm1_rotation", "spin_reconstruction", "occupation",
                                              "parity_agreement", "hopping_decomposition")}
        for root_id, state in enumerate(ci):
            rotated = fci.addons.transform_ci(state, NELEC_44, rotation)
            values, localized, reconstructed_spin = localized_observables(rotated)
            p_local = parity(rotated, NELEC_44, REVERSAL)
            diagnostic = {
                "rdm1_rotation": max_abs(localized - rotation.T @ rdms[root_id] @ rotation),
                "spin_reconstruction": float(abs(reconstructed_spin - spins[root_id])),
                "occupation": abs(sum(values[f"occ_{site}"] for site in range(NORB)) - NORB),
                "parity_agreement": float(abs(p_active[root_id] - p_local)),
                "hopping_decomposition": abs(values["hopping_1"] - values["hop_T_A"] - values["hop_T_B"]),
            }
            for name, value in diagnostic.items():
                diagnostics[name] = max(diagnostics[name], value)
            assert all(-1e-7 < values[f"double_{site}"] < 1 + 1e-7 for site in range(NORB)), root_id
            row = {
                "state_id": root_id, "cas_root": root_id, "energy_total_hartree": float(energies[root_id]),
                "energy_ev": float(energies[root_id] * HA_TO_EV),
                "energy_rel_ev": float((energies[root_id] - energies[0]) * HA_TO_EV),
                "cas_spin_square": float(spins[root_id]), "spin_s": int(spin_s[root_id]),
                "inversion_parity_raw": p_local, "inversion_parity_P": 1 if p_local > 0 else -1,
            }
            row.update(values)
            rows.append(row)
        for name, tolerance in (("rdm1_rotation", 1e-8), ("spin_reconstruction", 1e-6), ("occupation", 1e-7),
                                ("parity_agreement", 1e-8), ("hopping_decomposition", 1e-12)):
            job.check(f"{name}_max_error", diagnostics[name], diagnostics[name] < tolerance)
        write_descriptors(output, rows)
        export_integrals(output, hf, mo, local, rotation, energies, job)
    assert verify_seal(sealed) == hashes
    save_json(output / "seal_readback.json", {"verified_before_and_after": hashes})
    job.complete()


if __name__ == "__main__":
    main()
