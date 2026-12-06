import csv
import json
import math

import numpy as np
from numpy.polynomial.legendre import leggauss
from pyscf.dft import numint
from scipy.integrate import trapezoid


def quadrature(borders, order):
    nodes, weights = leggauss(order)
    midpoints = (borders[1:] + borders[:-1]) / 2
    halfwidth = np.diff(borders) / 2
    return ((midpoints[:, None] + halfwidth[:, None] * nodes).ravel(),
            (halfwidth[:, None] * weights).ravel())


def factor_densities(densities):
    # 将半正定 AO 密度写成 BBᵀ，一次矩阵乘法求所有方法两种自旋的实空间电子数密度。
    columns, offsets = [], []
    for pair in densities.values():
        for dm in pair:
            eig, vec = np.linalg.eigh((dm + dm.T) / 2)
            if eig.min() < -1e-10:
                raise ValueError("Negative eigenvalue of a spin density matrix")
            occupied = eig > 1e-13
            factor = vec[:, occupied] * np.sqrt(eig[occupied])
            np.testing.assert_allclose(factor @ factor.T, dm, atol=5e-12, rtol=0)
            offsets.append(sum(x.shape[1] for x in columns))
            columns.append(factor)
    return np.concatenate(columns, axis=1), np.array(offsets)


def line_densities(mol, z, factors, grid):
    radius, weights_r = quadrature(np.array(grid["radial_cuts_bohr"]), grid["radial_order"])
    phi = 2 * np.pi * np.arange(grid["nphi"]) / grid["nphi"]
    plane_x = (radius[:, None] * np.cos(phi)).ravel()
    plane_y = (radius[:, None] * np.sin(phi)).ravel()
    # 圆柱坐标的面积元是 r dr dφ。cc-pVTZ 的 H 最多含 d 轨道，
    # 两个 AO 乘积最高角谐波阶数为 4，完整等距方位角求和消去这些非零谐波。
    weight = np.repeat(radius * weights_r * 2 * np.pi / len(phi), len(phi))
    coefficients, offsets = factors
    output = np.empty((len(z), len(offsets)))
    for start in range(0, len(z), 16):
        block = z[start:start + 16]
        coords = np.empty((len(block), len(weight), 3))
        coords[:, :, 0], coords[:, :, 1] = plane_x, plane_y
        coords[:, :, 2] = block[:, None]
        ao = numint.eval_ao(mol, coords.reshape(-1, 3))
        values = ao @ coefficients
        np.square(values, out=values)
        channels = np.add.reduceat(values, offsets, axis=1)
        output[start:start + len(block)] = np.einsum("r,zrc->zc", weight, channels.reshape(len(block), len(weight), -1))
    return output.reshape(len(z), -1, 2)


def integrate_regions(mol, atom_z, factors, grid):
    boundaries = np.r_[atom_z[0] - grid["axial_margin_bohr"], (atom_z[:-1] + atom_z[1:]) / 2,
                       atom_z[-1] + grid["axial_margin_bohr"]]
    nodes, weights, starts = [], [], []
    for site, (left, right) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        # 每个核和每个中垂面都是单独积分的边界，端区的长尾再分成若干段。
        left_cuts = np.linspace(left, atom_z[site], math.ceil((atom_z[site] - left) / 1.25) + 1)
        right_cuts = np.linspace(atom_z[site], right, math.ceil((right - atom_z[site]) / 1.25) + 1)
        q, w = quadrature(np.r_[left_cuts, right_cuts[1:]], grid["axial_order"])
        starts.append(sum(len(part) for part in nodes))
        nodes.append(q)
        weights.append(w)
    values = line_densities(mol, np.concatenate(nodes), factors, grid)
    return np.add.reduceat(values * np.concatenate(weights)[:, None, None], starts, axis=0)


def realspace_benchmark(mol, atom_z, densities, output):
    grids = [
        {"radial_cuts_bohr": [0, 1, 3, 7, 14], "radial_order": 10, "nphi": 8,
         "axial_order": 12, "axial_margin_bohr": 14},
        {"radial_cuts_bohr": [0, 1, 3, 7, 12, 18], "radial_order": 14, "nphi": 12,
         "axial_order": 18, "axial_margin_bohr": 18},
    ]
    factors = factor_densities(densities)
    coarse, fine = [integrate_regions(mol, atom_z, factors, grid) for grid in grids]
    # 电子数差在 5↑3↓ 态积分为 2；磁化 Sz 以 ħ 为单位有额外的 1/2，积分为 1。
    spin_c = (coarse[:, :, 0] - coarse[:, :, 1]) / 2
    spin_f = (fine[:, :, 0] - fine[:, :, 1]) / 2
    targets = np.array([0.0 if name in ("BS_ends", "BS_alternating") else 1.0 for name in densities])
    z_min, z_max = atom_z[0] - 18, atom_z[-1] + 18
    z = np.linspace(z_min, z_max, math.ceil((z_max - z_min) / 0.04) + 1)
    linear = line_densities(mol, z, factors, grids[1])
    fields = ["z_bohr"]
    columns = [z]
    for i, name in enumerate(densities):
        up, down = linear[:, i, 0], linear[:, i, 1]
        for key, col in (("rho_up", up), ("rho_down", down), ("rho_total", up + down),
                         ("rho_up_minus_down", up - down), ("spin_z_density", (up - down) / 2)):
            fields.append(f"{name}_{key}")
            columns.append(col)
    with (output / "G2_realspace_spin_density.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(zip(*columns))
    checks = {}
    reports = {}
    for i, name in enumerate(densities):
        ne = fine[:, i, :].sum(axis=1)
        raw = 2 * spin_f[:, i]
        reports[name] = {"M_target": targets[i], "M_I": spin_f[:, i].tolist(),
                         "M_I_coarse": spin_c[:, i].tolist(), "delta_electron_number_I": raw.tolist(),
                         "electron_number_I": ne.tolist(), "sum_M_I": float(spin_f[:, i].sum()),
                         "sum_delta_electron_number": float(raw.sum()), "sum_electron_number": float(ne.sum())}
        checks[name] = {"max_region_M_change": float(np.max(np.abs(spin_f[:, i] - spin_c[:, i]))),
                        "coarse_total_N_error": float(abs(coarse[:, i].sum() - 8)),
                        "fine_total_N_error": float(abs(ne.sum() - 8)),
                        "coarse_total_M_error": float(abs(spin_c[:, i].sum() - targets[i])),
                        "fine_total_M_error": float(abs(spin_f[:, i].sum() - targets[i])),
                        "uniform_z_total_N_error": float(abs(trapezoid(linear[:, i].sum(axis=1), z) - 8)),
                        "uniform_z_total_M_error": float(abs(trapezoid((linear[:, i, 0] - linear[:, i, 1]) / 2, z) - targets[i]))}
    report = {"geometry_id": "G2", "boundaries_bohr_interior": ((atom_z[:-1] + atom_z[1:]) / 2).tolist(),
              "grid_coarse_and_fine": grids, "uniform_z_step_bohr": float(z[1] - z[0]),
              "M_I_definition": "0.5 times the regional integral of rho_up minus rho_down, in hbar",
              "regions_in_order": list(range(1, 9)), "methods": reports, "checks": checks}
    (output / "G2_region_magnetization.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if max(value for row in checks.values() for value in row.values()) >= 1e-4:
        raise ValueError("The real-space grid did not satisfy the 1e-4 gate; see G2_region_magnetization.json")
