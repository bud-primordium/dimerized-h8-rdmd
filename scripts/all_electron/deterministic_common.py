import importlib.metadata
import json
import math
import os
import platform
import resource
import time
from pathlib import Path

import h5py
import numpy as np
from pyscf import fci, gto, lib, lo, mcscf, scf
from scipy.optimize import linear_sum_assignment

from geometry_input import file_sha256


HA_TO_EV = 27.211386245988
NORB = 8
NELEC_44 = (4, 4)
NELEC_53 = (5, 3)
REVERSAL = np.eye(NORB)[::-1]


def max_abs(array):
    return float(np.max(np.abs(array)))


def save_json(path, contents):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


class JobEvidence:
    def __init__(self, output, geometry, stage):
        self.output = output
        self.started = time.monotonic()
        self.cpus = int(os.environ["SLURM_CPUS_PER_TASK"])
        lib.num_threads(self.cpus)
        self.summary = {
            "job_id": os.environ["SLURM_JOB_ID"], "hostname": platform.node(), "geometry_id": geometry,
            "stage": stage, "allocated_cpus": self.cpus, "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "versions": {name: importlib.metadata.version(name)
                         for name in ("pyscf", "pyqmc", "numpy", "scipy", "h5py")},
        }
        assert self.summary["versions"]["pyscf"] == "2.14.0"
        assert self.summary["versions"]["pyqmc"] == "0.8.1"
        self.snapshot()

    def snapshot(self):
        elapsed = time.monotonic() - self.started
        self.summary.update(
            elapsed_seconds=elapsed, allocated_core_hours_to_snapshot=self.cpus * elapsed / 3600,
            max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        save_json(self.output / "resources.json", self.summary)

    def check(self, name, value, passed):
        self.summary.setdefault("checks", {})[name] = {"value": value, "passed": bool(passed)}
        self.snapshot()
        assert passed, f"{name}: {value}"

    def complete(self):
        self.snapshot()
        save_json(self.output / "complete.json", self.summary)


class DenseFCISolver(fci.direct_spin1.FCISolver):
    """Diagonalize the complete determinant Hamiltonian in the requested sector."""

    _keys = fci.direct_spin1.FCISolver._keys | {"dense_calls", "dense_seconds", "conv_tol_residual"}

    def __init__(self, mol):
        super().__init__(mol)
        self.dense_calls = 0
        self.dense_seconds = 0.0
        self.conv_tol = 1e-12
        self.conv_tol_residual = 1e-8
        self.lindep = 1e-20
        self.max_cycle = 200

    def kernel(self, h1e, eri, norb, nelec, ci0=None, **kwargs):
        electrons = fci.addons._unpack_nelec(nelec, self.spin)
        kwargs["pspace_size"] = math.comb(norb, electrons[0]) * math.comb(norb, electrons[1])
        kwargs["davidson_only"] = False
        started = time.monotonic()
        result = super().kernel(h1e, eri, norb, electrons, ci0=None, **kwargs)
        self.dense_calls += 1
        self.dense_seconds += time.monotonic() - started
        return result


def configure_casscf(cas, gradient_tol):
    cas.conv_tol = 1e-8
    cas.conv_tol_grad = gradient_tol
    cas.max_cycle_macro = 80


def ordinary_casci(hf, mo_coeff, electrons, roots):
    cas = mcscf.CASCI(hf, NORB, electrons)
    cas.canonicalization = False
    cas.fcisolver = DenseFCISolver(hf.mol)
    cas.fcisolver.nroots = roots
    cas.kernel(mo_coeff=mo_coeff)
    assert np.all(cas.fcisolver.converged)
    np.testing.assert_array_equal(cas.mo_coeff, mo_coeff)
    return cas


def inversion_audit(mol, mo_coeff, overlap, output):
    labels = mol.ao_labels(fmt=False)
    positions = mol.atom_coords()
    np.testing.assert_allclose(positions[::-1], -positions, atol=1e-10, rtol=0)
    lookup = {tuple(label): i for i, label in enumerate(labels)}
    angular = np.repeat([mol.bas_angular(shell) for shell in range(mol.nbas)], np.diff(mol.ao_loc_nr()))
    inversion = np.zeros_like(overlap)
    for column, label in enumerate(labels):
        inversion[lookup[(7 - label[0], *label[1:])], column] = (-1) ** int(angular[column])
    np.testing.assert_allclose(inversion @ inversion, np.eye(mol.nao_nr()), atol=1e-12, rtol=0)
    np.testing.assert_allclose(inversion.T @ overlap @ inversion, overlap, atol=1e-10, rtol=0)
    active = mo_coeff[:, :NORB]
    matrix = active.T @ overlap @ inversion @ active
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-10, rtol=0)
    eigenvalues = np.linalg.eigvalsh(matrix)
    outside = inversion @ active - active @ matrix
    leakage = float(np.sqrt(np.trace(outside.T @ overlap @ outside)))
    minimal = lo.iao.reference_mol(mol, "minao")
    minimal_overlap = active.T @ gto.intor_cross("int1e_ovlp", mol, minimal)
    singular = np.linalg.svd(minimal_overlap, compute_uv=False)
    evidence = {
        "even_count_at_1e-6": int(np.sum(np.abs(eigenvalues - 1) < 1e-6)),
        "odd_count_at_1e-6": int(np.sum(np.abs(eigenvalues + 1) < 1e-6)),
        "inversion_eigenvalues": eigenvalues.tolist(), "subspace_leakage_frobenius": leakage,
        "active_minao_overlap_singular_values": singular.tolist(),
    }
    with h5py.File(output / "inversion.h5", "x") as handle:
        handle["active_inversion_matrix"] = matrix
        handle["ao_inversion_matrix"] = inversion
    save_json(output / "inversion_audit.json", evidence)
    return matrix, evidence


def check_inversion(evidence, job):
    counts = [evidence["even_count_at_1e-6"], evidence["odd_count_at_1e-6"]]
    job.check("inversion_even_odd_counts", counts, counts == [4, 4])
    leakage = evidence["subspace_leakage_frobenius"]
    job.check("inversion_leakage", leakage, leakage < 1e-8)
    singular = evidence["active_minao_overlap_singular_values"]
    rank = int(np.linalg.matrix_rank(np.diag(singular)))
    job.check("active_minao_numerical_rank", {"rank": rank, "singular_values": singular}, rank == NORB)


def parity(state, electrons, matrix):
    return float(np.vdot(state, fci.addons.transform_ci(state, electrons, matrix)).real)


def spin_quantum_numbers(spins):
    return np.rint((np.sqrt(1 + 4 * np.asarray(spins)) - 1) / 2).astype(int)


def spin_square(state, electrons):
    return float(fci.spin_op.spin_square0(state, NORB, electrons)[0])


def eigenpair_residuals(cas, states, energies):
    h1, core = cas.get_h1eff()
    effective = fci.direct_spin1.absorb_h1e(h1, cas.get_h2eff(), NORB, cas.nelecas, 0.5)
    return np.array([
        np.linalg.norm(fci.direct_spin1.contract_2e(effective, state, NORB, cas.nelecas)
                       - (energy - core) * state)
        for state, energy in zip(states, energies)
    ])


def near_degenerate_ranges(energies):
    starts = np.r_[0, np.flatnonzero(np.diff(energies) >= 1e-7) + 1, len(energies)]
    return [(int(start), int(stop)) for start, stop in zip(starts[:-1], starts[1:]) if stop - start > 1]


def symmetrize_states(energies, vectors, electrons, matrix, output):
    states = np.array(vectors)
    groups = []
    for start, stop in near_degenerate_ranges(energies):
        group = states[start:stop]
        group_flat = group.reshape(stop - start, -1)
        ss_actions = np.array([fci.spin_op.contract_ss(state, NORB, electrons) for state in group])
        ss_operator = group_flat @ ss_actions.reshape(stop - start, -1).T
        eigenvalues, mixing = np.linalg.eigh((ss_operator + ss_operator.T) * 0.5)
        spin_ids = spin_quantum_numbers(eigenvalues)
        rotated = mixing.T @ group_flat
        for spin in np.unique(spin_ids):
            selected = np.flatnonzero(spin_ids == spin)
            block = rotated[selected]
            inverted = np.array([fci.addons.transform_ci(row.reshape(group.shape[1:]), electrons, matrix)
                                 for row in block]).reshape(block.shape)
            representation = block @ inverted.T
            _, mixing = np.linalg.eigh((representation + representation.T) * 0.5)
            rotated[selected] = mixing.T @ block
        # 按与原本征向量重叠最大的一一对应关系保留能量排序和根编号。
        assigned_roots, assigned_vectors = linear_sum_assignment(-np.abs(group_flat @ rotated.T) ** 2)
        states[start + assigned_roots] = rotated[assigned_vectors].reshape(group.shape)
        groups.append(list(range(start, stop)))
    save_json(output / "near_degenerate_groups.json", {"root_groups": groups, "threshold_hartree": 1e-7})
    return states, groups


def seal_files(folder, names, manifest):
    entries = []
    for name in names:
        path = folder / name
        path.chmod(0o444)
        entries.append(f"{file_sha256(path)}  {name}\n")
    manifest_path = folder / manifest
    with manifest_path.open("x", encoding="ascii") as handle:
        handle.writelines(entries)
    manifest_path.chmod(0o444)


def verify_seal(folder, manifest="SHA256SUMS"):
    checks = {}
    for line in (folder / manifest).read_text(encoding="ascii").splitlines():
        expected, name = line.split("  ")
        assert Path(name).name == name
        path = folder / name
        observed = file_sha256(path)
        assert observed == expected, f"Sealed file SHA-256 mismatch: {path}"
        assert path.stat().st_mode & 0o222 == 0, f"Sealed file permits writing: {path}"
        checks[name] = observed
    assert checks
    return checks


def dump_cas_checkpoint(path, mo_coeff, electrons, vectors):
    for name, value in {"mo_coeff": mo_coeff, "ncas": NORB, "nelecas": np.asarray(electrons),
                        "ci": vectors}.items():
        lib.chkfile.save(str(path), f"mcscf/{name}", value)


def load_rhf(checkpoint, log):
    mol = lib.chkfile.load_mol(str(checkpoint))
    mol.stdout = log
    mol.output = str(log.name)
    hf = scf.RHF(mol)
    hf.__dict__.update(lib.chkfile.load(str(checkpoint), "scf"))
    hf.converged = True
    return hf
