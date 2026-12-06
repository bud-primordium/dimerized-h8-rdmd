import argparse
from pathlib import Path

import h5py
import numpy as np
import pyqmc.api as pyq
from pyscf import gto, mcscf, scf

from deterministic_common import (
    DenseFCISolver, JobEvidence, NELEC_44, NORB, check_inversion, configure_casscf, dump_cas_checkpoint,
    eigenpair_residuals, inversion_audit, max_abs, ordinary_casci, parity, save_json, seal_files,
    spin_quantum_numbers, spin_square, symmetrize_states, verify_seal,
)
from g3_initial import STARTS, g3_initial, purify_retry
from geometry_input import EXPECTED, EXPECTED_SHA, parse_geometries


NROOTS = 400


def readback(output, sealed):
    hashes = verify_seal(sealed)
    _, _, recovered = pyq.recover_pyscf(str(sealed / "hf.chk"),
                                        ci_checkfile=str(sealed / "casci_for_c.chk"), cancel_outputs=False)
    with h5py.File(sealed / "states.h5", "r") as handle:
        np.testing.assert_array_equal(recovered.mo_coeff, handle["mo_coeff"][:])
        np.testing.assert_array_equal(recovered.ci, handle["ci"][:])
    assert tuple(recovered.nelecas) == NELEC_44 and recovered.ncas == NORB
    assert recovered.fcisolver.nroots == 1
    assert verify_seal(sealed) == hashes
    save_json(output / "readback.json", {"sha256": hashes, "mo_and_ci_bitwise_equal": True,
                                        "nelecas": [int(value) for value in recovered.nelecas],
                                        "recover_pyscf_default_nroots": recovered.fcisolver.nroots})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("geometry", choices=EXPECTED)
    parser.add_argument("--retry", type=Path)
    parser.add_argument("--branch-root", type=Path)
    parser.add_argument("--orbital-start", choices=STARTS)
    parser.add_argument("--gradient-tol", type=float)
    parser.add_argument("--purify-retry", action="store_true")
    parser.add_argument("--precise-ah", action="store_true")
    args = parser.parse_args()
    root = args.branch_root if args.branch_root is not None else Path(args.geometry)
    if args.orbital_start is not None:
        assert args.geometry == "G3" and args.branch_root is not None and args.retry is None
    if args.purify_retry:
        assert args.geometry == "G3" and args.branch_root is not None and args.retry is not None
    output = root / ("a1" if args.retry is None else "a1_retry")
    output.mkdir(parents=True, exist_ok=False)
    job = JobEvidence(output, args.geometry, "A1")
    geometry = parse_geometries(Path("inputs/geometries.csv").read_bytes())[args.geometry]
    coordinates = np.array(geometry["atom_coords_bohr"])
    mol = gto.M(atom=[("H", tuple(point)) for point in coordinates], unit="Bohr", basis="cc-pvtz",
                charge=0, spin=0, symmetry=False, max_memory=12000, verbose=4,
                output=str(output / "pyscf.log"))
    np.testing.assert_array_equal(mol.atom_coords(unit="Bohr"), coordinates)
    hf = scf.RHF(mol)
    hf.chkfile = str(output / "hf.chk")
    hf.conv_tol = 1e-10
    hf.max_cycle = 100
    hf.kernel()
    job.check("rhf_converged", float(hf.e_tot), hf.converged)

    sa = mcscf.CASSCF(hf, NORB, NELEC_44)
    sa.fcisolver = DenseFCISolver(mol)
    sa.fcisolver.max_space = NROOTS + 20
    gradient_tol = args.gradient_tol
    if gradient_tol is None:
        gradient_tol = 1e-6 if args.retry is None else 1e-7
    assert 0 < gradient_tol <= 1e-6
    configure_casscf(sa, gradient_tol)
    if args.precise_ah:
        # 推迟近似增广 Hessian 的应用，并用更小的残差和线性相关阈值解析小梯度。
        sa.ah_start_tol = 1e-11
        sa.ah_conv_tol = 1e-15
        sa.ah_lindep = 1e-20
        sa.ah_max_cycle = 60
    sa.chkfile = str(output / "casscf.chk")
    sa = sa.state_average_(np.full(NROOTS, 1 / NROOTS))
    initial = hf.mo_coeff
    if args.orbital_start is not None:
        initial = g3_initial(mol, initial, args.orbital_start, output)
    if args.retry is not None:
        with h5py.File(args.retry / "casscf.chk", "r") as original:
            initial = original["mcscf/mo_coeff"][:]
        with h5py.File(args.retry / "hf.chk", "r") as original:
            np.testing.assert_array_equal(gto.loads(original["mol"][()].decode()).atom_coords(), coordinates)
        if args.purify_retry:
            initial = purify_retry(mol, initial, hf.mo_coeff, args.retry, output)
    sa.kernel(mo_coeff=initial)
    job.summary["dense_ci_calls"] = sa.fcisolver.dense_calls
    job.summary["dense_ci_seconds"] = sa.fcisolver.dense_seconds
    job.summary["orbital_gradient_tolerance"] = gradient_tol
    job.summary["orbital_start"] = args.orbital_start
    job.summary["retry_source"] = str(args.retry) if args.retry else None
    job.summary["purify_retry"] = args.purify_retry
    job.summary["precise_ah"] = args.precise_ah
    job.check("sa_casscf_converged", float(sa.e_tot), sa.converged and np.all(sa.fcisolver.converged))

    overlap = mol.intor("int1e_ovlp")
    mo = np.array(sa.mo_coeff)
    mo_error = max_abs(mo.T @ overlap @ mo - np.eye(mol.nao_nr()))
    job.check("mo_orthogonality_max_error", mo_error, mo_error < 1e-8)
    inversion, inversion_data = inversion_audit(mol, mo, overlap, output)
    check_inversion(inversion_data, job)
    sa_ci = np.asarray(sa.ci)
    sa_e = np.asarray(sa.e_states)
    np.testing.assert_equal(sa_ci.shape, (NROOTS, 70, 70))
    assert np.all(np.isfinite(sa_e)) and np.all(np.diff(sa_e) >= 0), "Unsorted SA-CASSCF roots"
    sa_flat = sa_ci.reshape(NROOTS, -1)
    ortho = max_abs(sa_flat @ sa_flat.T - np.eye(NROOTS))
    job.check("sa_ci_orthogonality_max_error", ortho, ortho < 1e-7)
    sa_residual = eigenpair_residuals(sa, sa_ci, sa_e)
    job.check("sa_ci_max_eigenpair_residual_hartree", float(sa_residual.max()), sa_residual.max() < 1e-10)

    cas = ordinary_casci(hf, mo, NELEC_44, NROOTS + 1)
    energies = np.asarray(cas.e_tot)
    assert np.all(np.isfinite(energies)) and np.all(np.diff(energies) >= 0)
    cas_vectors = np.asarray(cas.ci)
    gap = float(energies[NROOTS] - energies[NROOTS - 1])
    boundary = {
        "root_399_energy_hartree": float(energies[NROOTS - 1]),
        "root_400_energy_hartree": float(energies[NROOTS]),
        "root_400_spin_square": spin_square(cas_vectors[NROOTS], NELEC_44),
        "window_gap_hartree": gap, "min_adjacent_gap_hartree": float(np.diff(energies[:NROOTS]).min()),
    }
    save_json(output / "spectrum_boundary.json", boundary)
    job.check("window_boundary_gap_hartree", gap, gap >= 1e-7)
    energy_error = max_abs(energies[:NROOTS] - sa_e)
    job.check("sa_casci_energy_max_difference_hartree", energy_error, energy_error < 1e-10)
    overlaps = sa_flat @ cas_vectors.reshape(NROOTS + 1, -1).T
    same_energy = np.abs(sa_e[:, None] - energies[None, :]) < 1e-8
    project_norm = np.linalg.norm(np.where(same_energy, overlaps, 0), axis=1)
    projection_error = max_abs(project_norm - 1)
    job.check("sa_casci_projection_norm_max_error", projection_error, projection_error < 1e-7)

    energies = energies[:NROOTS]
    ci, _ = symmetrize_states(energies, cas_vectors[:NROOTS], NELEC_44, inversion, output)
    flat = ci.reshape(NROOTS, -1)
    ortho = max_abs(flat @ flat.T - np.eye(NROOTS))
    job.check("sealed_ci_orthogonality_max_error", ortho, ortho < 1e-7)
    residual = eigenpair_residuals(cas, ci, energies)
    job.check("sealed_ci_max_eigenpair_residual_hartree", float(residual.max()), residual.max() < 1e-10)
    spins = np.array([spin_square(state, NELEC_44) for state in ci])
    spin_s = spin_quantum_numbers(spins)
    spin_error = max_abs(spins - spin_s * (spin_s + 1))
    job.check("spin_square_max_error", spin_error, spin_error < 1e-6)
    p_raw = np.array([parity(state, NELEC_44, inversion) for state in ci])
    parity_error = max_abs(np.abs(p_raw) - 1)
    job.check("many_body_inversion_parity_max_error", parity_error, parity_error < 1e-6)

    sealed = root / "casci_for_c"
    sealed.mkdir(exist_ok=False)
    hf_check = sealed / "hf.chk"
    hf_check.write_bytes(Path(hf.chkfile).read_bytes())
    ci_check = sealed / "casci_for_c.chk"
    dump_cas_checkpoint(ci_check, mo, NELEC_44, ci)
    state_path = sealed / "states.h5"
    with h5py.File(state_path, "x") as handle:
        handle.attrs.update(schema_version="2.0", basis="cc-pvtz", geometry_input_sha256=EXPECTED_SHA,
                            nuclear_repulsion_hartree=mol.energy_nuc(), nroots=NROOTS, ci_solver="dense")
        for key in ("geometry_id", "r_bar_bohr", "delta_bohr", "rA_bohr", "rB_bohr"):
            handle.attrs[key] = geometry[key]
        handle["atom_coords_bohr"] = coordinates
        handle["atom_coords_bohr"].attrs["unit"] = "Bohr"
        for key, value in {
            "mo_coeff": mo, "ao_overlap": overlap, "ci": ci, "energy_total_hartree": energies,
            "energy_electronic_hartree": energies - mol.energy_nuc(), "spin_square": spins, "spin_s": spin_s,
            "eigenpair_residual_hartree": residual, "state_id": np.arange(NROOTS),
            "inversion_matrix": inversion, "inversion_parity_raw": p_raw,
            "inversion_parity_P": np.sign(p_raw).astype(int), "sa_casscf_energy_total_hartree": sa_e,
            "sa_casscf_projection_norm": project_norm, "sa_casscf_eigenpair_residual_hartree": sa_residual,
        }.items():
            handle[key] = value
    seal_files(sealed, ["hf.chk", "casci_for_c.chk", "states.h5"], "SHA256SUMS")
    readback(output, sealed)
    job.complete()


if __name__ == "__main__":
    main()
