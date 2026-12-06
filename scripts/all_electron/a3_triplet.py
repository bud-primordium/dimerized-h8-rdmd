import argparse
import csv
import hashlib
from pathlib import Path

import h5py
import numpy as np
import pyqmc.api as pyq
from pyscf import fci

from a2_iao import localized_observables
from deterministic_common import (
    HA_TO_EV, JobEvidence, NELEC_44, NELEC_53, NORB, dump_cas_checkpoint, load_rhf, max_abs, ordinary_casci,
    parity, save_json, seal_files, spin_quantum_numbers, spin_square, symmetrize_states, verify_seal,
)
from geometry_input import EXPECTED, file_sha256


TRIPLET_ROOTS = 10


def sector_results(cas, electrons, inversion, output, job, label):
    energies = np.asarray(cas.e_tot)
    assert np.all(np.isfinite(energies)) and np.all(np.diff(energies) >= 0)
    vectors, groups = symmetrize_states(energies, cas.ci, electrons, inversion, output)
    spins = np.array([spin_square(state, electrons) for state in vectors])
    spin_ids = spin_quantum_numbers(spins)
    raw = np.array([parity(state, electrons, inversion) for state in vectors])
    spin_error = max_abs(spins - spin_ids * (spin_ids + 1))
    parity_error = max_abs(np.abs(raw) - 1)
    job.check(f"{label}_spin_square_max_error", spin_error, spin_error < 1e-6)
    job.check(f"{label}_inversion_parity_max_error", parity_error, parity_error < 1e-6)
    return {"energy_total_hartree": energies, "ci": vectors, "spin_square": spins, "spin_s": spin_ids,
            "inversion_parity_raw": raw, "inversion_parity_P": np.sign(raw).astype(int),
            "state_id": np.arange(len(energies)), "symmetrized_root_groups": groups}


def endpoint_observables(geometry, orbital_source, m0, m1, rotation, job):
    energies = m0["energy_total_hartree"]
    spins = m0["spin_s"]
    parities = m0["inversion_parity_P"]
    assert spins[0] == 0, f"Ground state S={spins[0]}"
    triplet_id = int(np.flatnonzero(spins == 1)[0])
    fifth_id = int(np.flatnonzero(~np.isin(np.arange(len(energies)), [0, triplet_id]))[0])
    singlet_energy = float(energies[0])
    triplet_energy = float(energies[triplet_id])
    fifth_energy = float(energies[fifth_id])
    delta = triplet_energy - singlet_energy
    gap = fifth_energy - triplet_energy
    assert delta > 0
    ratio = gap / delta
    tsquare_error = abs(m1["spin_square"][0] - 2)
    job.check("lowest_53_triplet_spin_error", float(tsquare_error), tsquare_error < 1e-6)
    sector_difference = float(m1["energy_total_hartree"][0] - triplet_energy)
    job.check("lowest_triplet_sector_energy_difference_hartree", sector_difference, abs(sector_difference) < 1e-8)
    triplet_parity = int(parities[triplet_id])
    p53 = int(m1["inversion_parity_P"][0])
    job.check("lowest_triplet_parity_agreement", [triplet_parity, p53], triplet_parity == p53)
    e5_check = float(m1["energy_total_hartree"][1] - fifth_energy)
    job.check("second_53_root_minus_E5_hartree", e5_check, e5_check >= -1e-10)

    singlet, triplet0 = m0["ci"][[0, triplet_id]]
    triplet1 = m1["ci"][0]
    lowered = sum(fci.addons.cre_b(fci.addons.des_a(triplet1, NORB, NELEC_53, idx), NORB, (4, 3), idx)
                  for idx in range(NORB)) / np.sqrt(2)
    norm = float(np.linalg.norm(lowered))
    lowering_overlap = float(np.vdot(triplet0, lowered).real)
    job.check("lowered_triplet_norm", norm, abs(norm - 1) < 1e-8)
    job.check("lowered_triplet_overlap", lowering_overlap, abs(abs(lowering_overlap) - 1) < 1e-8)
    triplet_a, triplet_b = fci.direct_spin1.make_rdm1s(triplet1, NORB, NELEC_53)
    transition_a, transition_b = fci.direct_spin1.trans_rdm1s(triplet0, singlet, NORB, NELEC_44)
    magnetization = 0.5 * np.diag(rotation.T @ (triplet_a - triplet_b) @ rotation)
    beta = 0.5 * np.diag(rotation.T @ (transition_a - transition_b) @ rotation)
    beta = beta * np.sign(beta[0])
    assert beta[0] > 0 and magnetization[0] != 0
    m_sum = float(magnetization.sum())
    m_mirror_error = max_abs(magnetization - magnetization[::-1])
    beta_sum = float(beta.sum())
    mirror_sign = int(parities[0]) * triplet_parity
    beta_mirror_error = max_abs(beta - mirror_sign * beta[::-1])
    job.check("triplet_magnetization_sum", m_sum, abs(m_sum - 1) < 1e-8)
    job.check("triplet_magnetization_mirror_error", m_mirror_error, m_mirror_error < 1e-6)
    job.check("transition_magnetization_sum", beta_sum, abs(beta_sum) < 1e-8)
    job.check("transition_magnetization_mirror_error", beta_mirror_error, beta_mirror_error < 1e-6)

    left_end = magnetization + beta
    right_end = magnetization - beta
    decomposition_error = max_abs(np.array([left_end.sum(), right_end.sum()]) - 1)
    job.check("end_decomposition_sum_error", decomposition_error, decomposition_error < 1e-8)
    ground_local = fci.addons.transform_ci(singlet, NELEC_44, rotation)
    local, _, _ = localized_observables(ground_local)
    result = {
        "geometry_id": geometry, "orbital_source": orbital_source, "singlet_state_id": 0,
        "singlet_parity_P": int(parities[0]), "singlet_energy_hartree": singlet_energy,
        "triplet_state_id_M0": triplet_id, "triplet_parity_P": triplet_parity, "triplet_energy_hartree": triplet_energy,
        "delta_edge_hartree": delta, "delta_edge_ev": delta * HA_TO_EV, "delta_edge_mev": delta * HA_TO_EV * 1e3,
        "E5_state_id_M0": fifth_id, "E5_spin_s": int(spins[fifth_id]), "E5_parity_P": int(parities[fifth_id]),
        "E5_energy_hartree": fifth_energy, "E5_minus_ET_hartree": gap, "E5_minus_ET_ev": gap * HA_TO_EV,
        "separation_ratio": ratio, "four_state_isolated": ratio >= 5,
        "triplet_magnetization_m": magnetization.tolist(), "transition_magnetization_beta": beta.tolist(),
        "beta_mirror_sign": mirror_sign, "beta_mirror_relation": "antisymmetric" if mirror_sign == -1 else "symmetric",
        "beta1_over_m1": float(beta[0] / magnetization[0]), "left_end_a": left_end.tolist(),
        "right_end_b": right_end.tolist(), "right_end_left_half_signed_sum": float(right_end[:4].sum()),
        "right_end_left_half_absolute_sum": float(np.abs(right_end[:4]).sum()),
        "end_decomposition_control_only": geometry == "G4",
        "ground_end_spin_S1S8": local["end_spin_S1S8"], "ground_end_charge_neg_cov": local["end_charge_neg_cov"],
    }
    return result


def export_endpoint(output, result):
    save_json(output / "endpoint_observables.json", result)
    row = {}
    for key, value in result.items():
        if isinstance(value, list):
            row.update({f"{key}_{idx}": item for idx, item in enumerate(value, start=1)})
        else:
            row[key] = value
    with (output / "endpoint_observables.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)


def seal_triplet(sealed, output, mo, sector):
    chk = sealed / "casci_53_for_c.chk"
    path = sealed / "triplet_53.h5"
    states = sector["ci"]
    assert states.shape == (TRIPLET_ROOTS, 56, 56)
    assert not chk.exists() and not path.exists()
    dump_cas_checkpoint(chk, mo, NELEC_53, states)
    with h5py.File(path, "x") as handle:
        handle.attrs["nelecas"] = NELEC_53
        handle.attrs["mo_coeff_sha256_encoding"] = "float64 little-endian C-order"
        handle.attrs["mo_coeff_sha256"] = hashlib.sha256(np.asarray(mo, dtype="<f8").tobytes(order="C")).hexdigest()
        handle.attrs["source_states_h5_sha256"] = file_sha256(sealed / "states.h5")
        for key, value in sector.items():
            if key != "symmetrized_root_groups":
                handle[key] = value
        handle["mo_coeff"] = mo
    mol, _, recovered = pyq.recover_pyscf(str(sealed / "hf.chk"), ci_checkfile=str(chk), cancel_outputs=False)
    with h5py.File(path, "r") as handle:
        np.testing.assert_array_equal(recovered.mo_coeff, handle["mo_coeff"][:])
        np.testing.assert_array_equal(recovered.ci, handle["ci"][:])
    assert recovered.ncas == NORB and tuple(recovered.nelecas) == NELEC_53 and mol.spin == 0
    seal_files(sealed, ["casci_53_for_c.chk", "triplet_53.h5"], "SHA256SUMS_53")
    hashes = verify_seal(sealed, "SHA256SUMS_53")
    save_json(output / "readback.json", {"sha256": hashes, "mo_and_ci_bitwise_equal": True,
                                        "nelecas": [int(value) for value in recovered.nelecas],
                                        "readback_mol_spin": mol.spin})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("geometry", choices=EXPECTED)
    root = Path(parser.parse_args().geometry)
    output = root / "a3"
    output.mkdir(exist_ok=False)
    job = JobEvidence(output, root.name, "A3")
    sealed = root / "casci_for_c"
    a2 = root / "a2"
    assert (a2 / "complete.json").is_file()
    hashes = verify_seal(sealed)
    with h5py.File(sealed / "states.h5", "r") as handle:
        mo, inversion = (handle[key][:] for key in ("mo_coeff", "inversion_matrix"))
        m0 = {key: handle[key][:] for key in ("ci", "energy_total_hartree", "spin_s", "inversion_parity_P")}
    with h5py.File(a2 / "iao_bare_integrals.h5", "r") as handle:
        rotation = handle["active_to_iao"][:]
    with (output / "pyscf.log").open("x", encoding="utf-8") as log:
        hf = load_rhf(sealed / "hf.chk", log)
        cas = ordinary_casci(hf, mo, NELEC_53, TRIPLET_ROOTS)
        m1 = sector_results(cas, NELEC_53, inversion, output, job, "M1")
    endpoint = endpoint_observables(root.name, "400SA", m0, m1, rotation, job)
    with h5py.File(a2 / "descriptors_400.h5", "r") as handle:
        for key in ("end_spin_S1S8", "end_charge_neg_cov"):
            assert abs(handle[key][0] - endpoint[f"ground_{key}"]) < 1e-12
    seal_triplet(sealed, output, mo, m1)
    assert verify_seal(sealed) == hashes
    save_json(output / "seal_readback.json", {"verified_before_and_after": hashes})
    export_endpoint(output, endpoint)
    job.complete()


if __name__ == "__main__":
    main()
