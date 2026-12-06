"""G1–G4 alternating Heisenberg fits and independent endpoint predictions."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "input"
OUT = ROOT / "output"
sys.path.insert(0, str(ROOT.parent / "g2_heisenberg_20261124"))
from fit_g2 import CONVERSION, fit, mirror_reduce, read_csv, save_csv, solve_model, spin_space

GEOMETRIES = {"G1": (3.6, .25), "G2": (3.0, .25), "G3": (2.4, .25), "G4": (3.0, -.25)}


def load_point(name):
    rows = read_csv(INPUT / name / "descriptors_400.csv")
    np.testing.assert_array_equal([int(r["cas_root"]) for r in rows], np.arange(400))
    sym = np.array([[int(r[k]) for k in ("spin_s", "inversion_parity_P")] for r in rows])
    np.testing.assert_allclose([float(r["cas_spin_square"]) for r in rows],
                               sym[:, 0] * (sym[:, 0] + 1), rtol=0, atol=1e-7)
    np.testing.assert_allclose([float(r["inversion_parity_raw"]) for r in rows],
                               sym[:, 1], rtol=0, atol=1e-7)
    energy = np.array([float(r["energy_ev"]) for r in rows])
    np.testing.assert_allclose(energy, [float(r["energy_total_hartree"]) * CONVERSION for r in rows],
                               rtol=0, atol=1e-9)
    bonds = np.array([[float(r[f"neighbor_spin_{j}"]) for j in range(7)] for r in rows])
    np.testing.assert_allclose(bonds, bonds[:, ::-1], rtol=0, atol=1e-8)
    d = np.array([float(r["double_per_site"]) for r in rows])
    assert np.isfinite([*energy, *d, *bonds.ravel()]).all()
    endpoint, = [r for r in read_csv(INPUT / name / "endpoint_observables.csv")
                 if r["orbital_source"] == "400SA"]
    assert endpoint["geometry_id"] == name
    held = [int(endpoint[k]) for k in ("singlet_state_id", "triplet_state_id_M0", "E5_state_id_M0")]
    assert held == [0, 1, 2]
    np.testing.assert_array_equal(sym[held], [[0, 1], [1, -1],
        [int(endpoint["E5_spin_s"]), int(endpoint["E5_parity_P"])]])
    np.testing.assert_allclose(energy[1:3] - energy[:2],
                               [float(endpoint[k]) for k in ("delta_edge_ev", "E5_minus_ET_ev")],
                               rtol=0, atol=1e-9)
    mz = np.array([float(endpoint[f"triplet_magnetization_m_{i}"]) for i in range(1, 9)])
    np.testing.assert_allclose(mz.sum(), 1, atol=1e-9)
    np.testing.assert_allclose(mz, mz[::-1], atol=1e-8)
    return energy, d, sym, bonds, mz


def low_candidates(indices, sym, quota):
    return {key: indices[np.all(sym[indices] == key, axis=1)][:n] for key, n in quota.items() if n}


def verify_band(groups, quota, ratio, strong_a):
    weak_over_strong = 1 / ratio if strong_a else ratio
    for key, count in quota.items():
        if not count:
            continue
        _, bonds = groups[key]
        strong, weak = (bonds[::2].sum(0), bonds[1::2].sum(0))
        if not strong_a:
            strong, weak = weak, strong
        _, previous = np.linalg.eigh(strong)
        band = np.arange(count)
        for t in np.linspace(0, weak_over_strong, 601)[1:]:
            _, vectors = np.linalg.eigh(strong + t * weak)
            _, mapping = linear_sum_assignment(-abs(previous.T @ vectors)**2)
            band = mapping[band]
            previous = vectors
        np.testing.assert_array_equal(np.sort(band), np.arange(count))


def fit_window(name, window, groups, plus_groups, z, quota, candidates, data, grid):
    energy, double, sym, bonds, mz = data
    cas, model, held = {}, {}, {}
    for key, indices in low_candidates(candidates, sym, quota).items():
        assert len(indices) == quota[key], (name, window, key)
        active = indices >= 3
        cas[key], model[key] = indices[active], np.flatnonzero(active)
        for i in np.flatnonzero(~active):
            held[int(indices[i])] = (key, int(i))
    assert set(held) == {0, 1, 2}
    cas = {key: ids for key, ids in cas.items() if len(ids)}
    model = {key: model[key] for key in cas}
    solution, states, pairs, predictions, ratios, profile = fit(
        groups, cas, model, mirror_reduce(bonds), energy, ratio_grid=grid)
    trains = {root for root, _, _ in pairs}
    assert len(trains) == sum(quota.values()) - 3 and not trains.intersection(held)
    ordered = sorted((v, key, i) for key, (values, _, _) in states.items()
                     for i, v in enumerate(values))
    endpoint_keys = [held[r] for r in range(3)]
    assert [(key, i) for _, key, i in ordered[:2]] == endpoint_keys[:2]
    e5_order_matches = ordered[2][1:] == endpoint_keys[2]
    scale = solution["jb_ev"]
    es, et, e5 = [states[key][0][i] for key, i in endpoint_keys]
    plus = solve_model(plus_groups, solution["ratio"])
    triplet = plus[1, -1]
    np.testing.assert_allclose(triplet[0][0], et, atol=1e-10)
    magnet = abs(triplet[2][:, 0]) ** 2 @ z
    np.testing.assert_allclose(magnet, magnet[::-1], atol=1e-10)
    np.testing.assert_allclose(magnet.sum(), 1, atol=1e-10)
    crosscheck = solution["fixed_pair_free_fit"][0] / solution["fixed_pair_free_fit"][1]
    np.testing.assert_allclose(crosscheck, solution["ratio"], atol=1e-6, rtol=0)
    assert e5_order_matches, "The third model state changed identity"
    if window == "low":
        verify_band(groups, quota, solution["ratio"], GEOMETRIES[name][1] < 0)
    predicted_gap = (et - es) * scale * 1000
    gap = (energy[1] - energy[0]) * 1000
    next_gap = energy[2] - energy[1]
    predicted_next = (e5 - et) * scale
    summary = dict(geometry=name, window=window, window_states=sum(quota.values()),
                   training_states=len(pairs), ja_ev=solution["ja_ev"], jb_ev=scale,
                   offset_ev=solution["offset_ev"], ja_over_jb=solution["ratio"],
                   fixed_pair_ratio=crosscheck, rank=solution["rank"],
                   min_singular=solution["design_singular_values"][-1],
                   rmse_ev=solution["rmse_ev"], cas_edge_gap_mev=gap,
                   model_edge_gap_mev=predicted_gap, edge_error_mev=predicted_gap-gap,
                   cas_e5_minus_et_ev=next_gap, model_e5_minus_et_ev=predicted_next,
                   e5_is_third_model_root=e5_order_matches,
                   actual_third_model_gap_ev=(ordered[2][0]-et)*scale,
                   cas_m1=mz[0], model_m1=magnet[0], cas_m2=mz[1], model_m2=magnet[1],
                   mz_rmse=float(np.sqrt(np.mean((magnet-mz)**2))))
    model_held = [(root, key, i) for root, (key, i) in held.items()]
    rows = []
    for root, key, i in sorted(pairs + model_held):
        pred = solution["offset_ev"] + scale * states[key][0][i]
        model_bonds = states[key][1][i]
        rows.append(dict(cas_root=root, S=key[0], P=key[1], model_root_in_block=i,
                         role="train" if root in trains else ("singlet", "triplet", "E5")[root],
                         cas_energy_ev=energy[root], model_energy_ev=pred,
                         model_minus_cas_ev=pred-energy[root], D_per_site=double[root],
                         cas_cnn=bonds[root].sum(), model_cnn=model_bonds.sum(),
                         match_dist_sq=float(np.sum((mirror_reduce(model_bonds[None])[0]
                                                     - mirror_reduce(bonds[[root]])[0])**2))))
    np.testing.assert_allclose([r["model_energy_ev"] for r in rows if r["role"] == "train"], predictions,
                               rtol=0, atol=1e-9)
    save_csv(OUT / f"{name}_{window}_pairs.csv", rows)
    save_csv(OUT / f"{name}_{window}_scan.csv",
             [dict(ja_over_jb=a, rmse_ev=b) for a, b in zip(ratios, profile)])
    return summary, [dict(geometry=name, window=window, site=j, cas_mz=a, model_mz=b,
                          model_minus_cas_mz=b-a) for j, (a, b) in enumerate(zip(mz, magnet), 1)]


def main():
    OUT.mkdir(exist_ok=True)
    manifest = {n: h for h, n in (line.split(maxsplit=1) for line in
                                  (INPUT / "SHA256SUMS").read_text().splitlines())}
    files = ["inputs/geometries.csv"]
    files += [f"{g}/{name}" for g in GEOMETRIES for name in ("descriptors_400.csv", "endpoint_observables.csv")]
    for name in files:
        assert sha256((INPUT / name).read_bytes()).hexdigest() == manifest[name], name
    groups, _ = spin_space(4)
    plus_groups, z = spin_space(5)
    uniform = read_csv(INPUT / "uniform_vmc_assignment.csv")
    uniform_x = np.array([float(r["model_energy_over_J"]) for r in uniform])
    uniform_y = np.array([float(r["ab_energy_ev"]) for r in uniform])
    spectrum = sorted(v for e, _, _ in solve_model(groups, 1).values() for v in e)
    np.testing.assert_allclose(sorted(uniform_x), spectrum, atol=1e-11)
    j, offset = np.linalg.lstsq(np.column_stack((uniform_x, np.ones(len(uniform)))), uniform_y,
                                rcond=None)[0]
    np.testing.assert_allclose(j, 2.38251584451303, atol=1e-9)
    (OUT / "uniform_baseline.json").write_text(
        json.dumps({"J_ev": j, "offset_ev": offset,
                    "source": "input/uniform_vmc_assignment.csv (prior Figure 7 assignment)"}, indent=2) + "\n")
    b_only = solve_model(groups, 0)
    low_long = {key: int(np.count_nonzero(e <= -1.25 + 1e-9)) for key, (e, _, _) in b_only.items()}
    a_only = {key: np.linalg.eigvalsh(op[::2].sum(0)) for key, (_, op) in groups.items()}
    low_short = {key: int(np.count_nonzero(e <= -1. + 1e-9)) for key, e in a_only.items()}
    assert sum(low_long.values()) == 14 and sum(low_short.values()) == 23
    assert sum(int(np.count_nonzero(e <= -2. + 1e-9)) for e in a_only.values()) == 5
    full = {key: values[0].shape[1] for key, values in groups.items()}
    summaries, magnet, branch = [], [], []
    for name, (rbar, delta) in GEOMETRIES.items():
        point = [r for r in read_csv(INPUT / files[0]) if r["geometry"] == name]
        assert [int(r["atom"]) for r in point] == list(range(1, 9))
        np.testing.assert_allclose([float(r["mean_bond_bohr"]) for r in point], rbar)
        np.testing.assert_allclose([float(r["delta_bohr"]) for r in point], delta)
        data = load_point(name)
        _, d, sym, _, _ = data
        quota = low_short if delta < 0 else low_long
        grid = np.unique(np.r_[np.linspace(1., 5., 1601), np.geomspace(5., 100., 100)]) if delta < 0 else None
        low, m = fit_window(name, "low", groups, plus_groups, z, quota, np.arange(400), data, grid)
        summaries.append(low)
        magnet.extend(m)
        ranking = np.argsort(d, kind="stable")
        low_d = np.sort(ranking[:70])
        selected = low_candidates(np.arange(400), sym, quota)
        if name == "G3":
            # The first conspicuous charge intruder is root 10 (D/site=0.232).
            charge_removed = low_candidates(np.flatnonzero(d < d[10]), sym, quota)
            assert all(np.array_equal(ids, charge_removed[k]) for k, ids in selected.items())
        counts = {key: int(np.count_nonzero(np.all(sym[low_d] == key, axis=1))) for key in groups}
        missing = sorted(set(range(3)) - set(low_d))
        mismatches = {str(k): counts[k] - full[k] for k in full if counts[k] != full[k]}
        branch.append(dict(geometry=name, d70=d[ranking[69]], d71=d[ranking[70]],
                           block_count_differences=json.dumps(mismatches),
                           held_roots_outside_70=json.dumps(missing),
                           full_fit_run=not mismatches and not missing))
        if not mismatches and not missing:
            wide, m = fit_window(name, "full", groups, plus_groups, z, full, low_d, data, grid)
            summaries.append(wide)
            magnet.extend(m)
    save_csv(OUT / "fit_summary.csv", summaries)
    save_csv(OUT / "triplet_magnetization.csv", magnet)
    save_csv(OUT / "branch_checks.csv", branch)


if __name__ == "__main__":
    main()
