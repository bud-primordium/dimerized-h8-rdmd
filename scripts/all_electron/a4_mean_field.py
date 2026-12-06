import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import h5py
import numpy as np
from pyscf import fci, gto, lib, scf

from a4_realspace import realspace_benchmark


HARTREE_EV = 27.211386245988
GEOMETRY_SHA = "0d043447a19431a9f632df5542efe172505c1ce0ce427ecbc57fee6040ce53d0"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def verify_archives(directory):
    for name in ("SHA256SUMS", "SHA256SUMS_53"):
        subprocess.run(["sha256sum", "--check", name], cwd=directory, check=True)


def fixed_molecule(coordinates, spin):
    return gto.M(atom=[("H", row) for row in coordinates], basis="cc-pvtz", unit="Bohr",
                 charge=0, spin=spin, symmetry=False, max_memory=12000, verbose=4)


def converge(mf, initial_dm, checkpoint):
    mf.chkfile = str(checkpoint)
    mf.conv_tol = 1e-11
    mf.conv_tol_grad = 1e-7
    mf.max_cycle = 150
    mf.kernel(dm0=initial_dm)
    if not mf.converged:
        raise RuntimeError(f"SCF did not converge: {checkpoint.name}")


def stable_uhf(mol, initial_dm, output, name, second_order=False, orbitals=None):
    mf = scf.UHF(mol)
    history = []
    while True:
        iteration = len(history)
        checkpoint = output / f"{name}_{iteration}.chk"
        if second_order:
            # 保持 UHF 变分空间。从上一轮实际轨道接着作二阶优化；检查点写到本轮目录。
            mf.chkfile = str(checkpoint)
            solver = mf.newton()
            solver.conv_tol, solver.conv_tol_grad, solver.max_cycle = 1e-12, 1e-8, 180
            if orbitals is None:
                solver.kernel(dm0=initial_dm)
            else:
                solver.kernel(mo_coeff=orbitals[0], mo_occ=orbitals[1])
            if not solver.converged:
                raise RuntimeError(f"Second-order SCF did not converge: {checkpoint.name}")
            for key in ("mo_energy", "mo_coeff", "mo_occ", "e_tot", "converged"):
                setattr(mf, key, getattr(solver, key))
        else:
            converge(mf, initial_dm, checkpoint)
        # UHF 势能面的局部稳定性由轨道 Hessian 给出。沿负曲率方向旋转后重新自洽。
        trial, _, stable, _ = mf.stability(internal=True, external=False, return_status=True)
        history.append({"iteration": iteration, "energy_hartree": float(mf.e_tot),
                        "spin_square": float(mf.spin_square()[0]), "internal_stable": bool(stable)})
        write_json(output / f"{name}_stability.json", history)
        if stable:
            return mf, history
        initial_dm = mf.make_rdm1(trial, mf.mo_occ)
        orbitals = (trial, mf.mo_occ)


def saved_scf(mf, checkpoint):
    old_mol = lib.chkfile.load_mol(str(checkpoint))
    np.testing.assert_array_equal(old_mol.atom_coords(), mf.mol.atom_coords())
    assert old_mol.nelec == mf.mol.nelec and old_mol.nao_nr() == mf.mol.nao_nr()
    stored = lib.chkfile.load(str(checkpoint), "scf")
    for key in ("mo_energy", "mo_coeff", "mo_occ", "e_tot"):
        setattr(mf, key, stored[key])
    mf.converged = True
    np.testing.assert_allclose(mf.energy_tot(dm=mf.make_rdm1()), mf.e_tot, atol=1e-9, rtol=0)
    return mf


def localized_guess(iao, order):
    # 八个正交 IAO 各放一个电子。端点初猜的六个内位各为半上、半下；
    # 交错初猜在相邻原子交替放上、下电子。两种初猜都有 4↑、4↓。
    spins = np.zeros(8)
    if order == "ends":
        spins[[0, 7]] = [1, -1]
    else:
        spins[::2], spins[1::2] = 1, -1
    alpha = (iao * ((1 + spins) / 2)) @ iao.T
    beta = (iao * ((1 - spins) / 2)) @ iao.T
    return np.asarray([alpha, beta])


def populations(dm, mol, overlap_sqrt, overlap, iao):
    spin_dm = 0.5 * (dm[0] - dm[1])
    transformed = overlap_sqrt @ spin_dm @ overlap_sqrt
    shells = mol.aoslice_by_atom()
    all_ao = np.array([np.trace(transformed[p:q, p:q]) for _, _, p, q in shells])
    projected = np.diag(iao.T @ overlap @ spin_dm @ overlap @ iao)
    np.testing.assert_allclose(all_ao.sum(), mol.spin / 2, atol=1e-8, rtol=0)
    trace = np.einsum("sij,ji->s", dm, overlap)
    np.testing.assert_allclose(trace, mol.nelec, atol=1e-8, rtol=0)
    return {"lowdin_m_j": all_ao.tolist(), "lowdin_sum": float(all_ao.sum()),
            "iao_m_j": projected.tolist(), "iao_sum": float(projected.sum()),
            "electron_counts": trace.tolist()}


def compare_broken_solutions(first_dm, second_dm, overlap_sqrt):
    # 全局交换 ↑、↓ 给同一个无场解。用全部 AO 的自旋密度分块比较，也检查电荷部分。
    first = overlap_sqrt @ first_dm @ overlap_sqrt
    second = overlap_sqrt @ second_dm @ overlap_sqrt
    direct = float(np.max(np.abs(first - second)))
    reversed_spin = float(np.max(np.abs(first - second[::-1])))
    return {"direct_max_dm_error": direct, "spin_flipped_max_dm_error": reversed_spin,
            "same_within_1e-5_up_to_spin_flip": min(direct, reversed_spin) < 1e-5}


def run(args):
    started = time.monotonic()
    geometry, work = args.geometry, args.work.resolve()
    output = work / geometry / "a4" / ("job_" + os.environ["SLURM_JOB_ID"])
    output.mkdir(parents=False, exist_ok=True)
    resources = {"job_id": os.environ["SLURM_JOB_ID"], "allocated_cpus": int(os.environ["SLURM_CPUS_PER_TASK"]),
                 "node": platform.node(), "pyscf": version("pyscf"), "numpy": version("numpy"),
                 "scipy": version("scipy"), "geometry_id": geometry, "stage": "A4"}
    write_json(output / "resources.json", resources)
    frozen = work / geometry / "casci_for_c"
    for stage in ("a1", "a2", "a3"):
        if not (work / geometry / stage / "complete.json").is_file():
            raise ValueError(f"Missing validated input stage: {stage}")
    verify_archives(frozen)
    lib.num_threads(int(os.environ["SLURM_CPUS_PER_TASK"]))
    source = work / "inputs" / "geometries.csv"
    if hashlib.sha256(source.read_bytes()).hexdigest() != GEOMETRY_SHA:
        raise ValueError("Frozen geometries have changed")
    with source.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["geometry"] == geometry]
    coords = np.array([[float(row[f"{axis}_bohr"]) for axis in "xyz"] for row in rows])
    with h5py.File(frozen / "states.h5", "r") as handle:
        np.testing.assert_allclose(coords, handle["atom_coords_bohr"][()], atol=1e-12, rtol=0)
        active = handle["mo_coeff"][:, :8]
    with h5py.File(work / geometry / "a2" / "iao_bare_integrals.h5", "r") as handle:
        iao = handle["iao_coeff"][()]
    singlet_sector = fixed_molecule(coords, 0)
    triplet_sector = fixed_molecule(coords, 2)
    overlap = singlet_sector.intor_symmetric("int1e_ovlp")
    eigenvalues, vectors = np.linalg.eigh(overlap)
    if eigenvalues.min() <= 0:
        raise ValueError("Nonpositive AO overlap")
    overlap_sqrt = (vectors * np.sqrt(eigenvalues)) @ vectors.T
    np.testing.assert_allclose(iao.T @ overlap @ iao, np.eye(8), atol=1e-7, rtol=0)
    rohf = scf.ROHF(triplet_sector)
    retry = args.retry_from
    end_orbitals = None
    if retry is None:
        converge(rohf, None, output / "ROHF.chk")
        high, high_history = stable_uhf(triplet_sector, rohf.make_rdm1(), output, "HS_UHF")
    else:
        retry = retry.resolve(strict=True)
        assert retry.parent == output.parent and retry != output and not (retry / "mean_field.json").exists()
        saved_scf(rohf, retry / "ROHF.chk")
        high_history = json.loads((retry / "HS_UHF_stability.json").read_text())
        assert high_history[-1]["internal_stable"]
        high = saved_scf(scf.UHF(triplet_sector), retry / f"HS_UHF_{len(high_history)-1}.chk")
        assert high.stability(internal=True, external=False, return_status=True)[2]
        last = lib.chkfile.load(str(retry / "BS_ends_0.chk"), "scf")
        end_orbitals = (last["mo_coeff"], last["mo_occ"])
        resources.update(retry_from=str(retry), uhf_energy_tolerance=1e-12, uhf_gradient_tolerance=1e-8)
        write_json(output / "resources.json", resources)
    ends, ends_history = stable_uhf(singlet_sector, localized_guess(iao, "ends"), output, "BS_ends",
                                    second_order=retry is not None, orbitals=end_orbitals)
    altern, altern_history = stable_uhf(singlet_sector, localized_guess(iao, "alternating"), output, "BS_alternating",
                                        second_order=retry is not None)
    methods = {"ROHF": (rohf, None), "HS_UHF": (high, high_history),
               "BS_ends": (ends, ends_history), "BS_alternating": (altern, altern_history)}
    records, densities = {}, {}
    rhf_energy = float(lib.chkfile.load(str(frozen / "hf.chk"), "scf/e_tot"))
    for name, (mf, stability) in methods.items():
        dm = np.asarray(mf.make_rdm1())
        densities[name] = dm
        record = {"energy_hartree": float(mf.e_tot), "M": mf.mol.spin / 2,
                  "spin_square": float(mf.spin_square()[0]), "scf_converged": bool(mf.converged),
                  "internal_stability_history": stability,
                  **populations(dm, mf.mol, overlap_sqrt, overlap, iao)}
        if name == "ROHF":
            if min(record["lowdin_m_j"] + record["iao_m_j"]) < -1e-10:
                raise ValueError("Negative ROHF spin population")
        if name.startswith("BS_"):
            spin_dm_max = float(np.max(np.abs(overlap_sqrt @ (dm[0] - dm[1]) @ overlap_sqrt)))
            record.update({"ao_spin_density_max": spin_dm_max,
                           "energy_minus_rhf_hartree": float(mf.e_tot - rhf_energy),
                           "returned_to_rhf": spin_dm_max < 1e-5 and abs(mf.e_tot - rhf_energy) < 1e-8})
            if geometry == "G3":
                local_difference = iao.T @ overlap @ (dm[0] - dm[1]) @ overlap @ iao
                record["short_bond_iao_spin_blocks"] = [
                    {"sites_one_based": [j + 1, j + 2],
                     "alpha_minus_beta_2x2": local_difference[j:j+2, j:j+2].tolist()}
                    for j in (1, 3, 5)
                ]
        records[name] = record

    comparison = compare_broken_solutions(densities["BS_ends"], densities["BS_alternating"], overlap_sqrt)
    estimates = {}
    for name in ("BS_ends", "BS_alternating"):
        if name == "BS_alternating" and comparison["same_within_1e-5_up_to_spin_flip"]:
            continue
        hs, bs = records["HS_UHF"], records[name]
        denominator = hs["spin_square"] - bs["spin_square"]
        value = None if abs(denominator) < 1e-12 else 2 * (hs["energy_hartree"] - bs["energy_hartree"]) / denominator
        estimates[name] = {"spin_square_difference": denominator, "estimate_hartree": value,
                           "estimate_meV": None if value is None else 1000 * HARTREE_EV * value,
                           "initial_spin_pattern": name, "assumption": "two coupled spins"}
    report = {"geometry_id": geometry, "methods": records, "bs_comparison": comparison,
              "yamaguchi_approximation": estimates, "rhf_energy_hartree": rhf_energy}
    write_json(output / "mean_field.json", report)

    if geometry == "G2":
        with h5py.File(frozen / "triplet_53.h5", "r") as handle:
            ci = handle["ci"][0]
        dm_mo = fci.direct_spin1.make_rdm1s(ci, 8, (5, 3))
        dm_ao = np.array([active @ channel @ active.T for channel in dm_mo])
        np.testing.assert_allclose(np.einsum("sij,ji->s", dm_ao, overlap), (5, 3), atol=1e-8, rtol=0)
        # 破缺对称主对照沿用两端相反的初猜，另一初猜的平均场数据单列。
        selected = {k: densities[k] for k in ("ROHF", "HS_UHF", "BS_ends")}
        selected["CAS_triplet"] = dm_ao
        realspace_benchmark(singlet_sector, coords[:, 2], selected, output)

    verify_archives(frozen)
    resources.update(elapsed_python_seconds=time.monotonic() - started, archive_sha256_verified_before_and_after=True)
    write_json(output / "resources.json", resources)
    with (work / geometry / "a4" / "complete.json").open("x") as stream:
        json.dump({"geometry_id": geometry, "result_dir": str(output), **resources}, stream, indent=2)
    print(f"A4 passed for {geometry}: {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("geometry", choices=["G1", "G2", "G3", "G4"])
    parser.add_argument("--work", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--retry-from", type=Path)
    run(parser.parse_args())
