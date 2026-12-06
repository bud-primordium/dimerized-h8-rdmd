import argparse
import csv
import hashlib
import io
import json
from pathlib import Path


EXPECTED_SHA = "0d043447a19431a9f632df5542efe172505c1ce0ce427ecbc57fee6040ce53d0"
HEADER = ["geometry", "mean_bond_bohr", "delta_bohr", "atom", "x_bohr", "y_bohr",
          "z_bohr", "bond_to_next_bohr"]
EXPECTED = {"G1": (3.6, 0.25), "G2": (3.0, 0.25), "G3": (2.4, 0.25), "G4": (3.0, -0.25)}
SOURCE = Path("./rdmd/"
              "B_workdir_20261123/handoff/geometries.csv")


def file_sha256(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def parse_geometries(raw):
    received_sha = hashlib.sha256(raw).hexdigest()
    assert received_sha == EXPECTED_SHA, f"Geometry input SHA-256 mismatch: {received_sha}"
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    assert reader.fieldnames == HEADER, reader.fieldnames
    groups = {geometry: [] for geometry in EXPECTED}
    for row in reader:
        assert None not in row and None not in row.values(), row
        groups[row["geometry"]].append(row)
    geometries = {}
    for geometry, rows in groups.items():
        assert [int(row["atom"]) for row in rows] == list(range(1, 9)), geometry
        mean, delta = EXPECTED[geometry]
        assert all((float(row["mean_bond_bohr"]), float(row["delta_bohr"])) == (mean, delta)
                   for row in rows), geometry
        coordinates = [[float(row[axis]) for axis in ("x_bohr", "y_bohr", "z_bohr")]
                       for row in rows]
        assert all(x == y == 0.0 for x, y, _ in coordinates), geometry
        z = [xyz[2] for xyz in coordinates]
        inversion_error = max(abs(left + right) for left, right in zip(z, reversed(z)))
        assert inversion_error < 1e-10, (geometry, inversion_error)
        bonds = [right - left for left, right in zip(z, z[1:])]
        assert all(length > 0 for length in bonds) and rows[-1]["bond_to_next_bohr"] == "", geometry
        r_a, r_b = mean + 6 * delta / 7, mean - 8 * delta / 7
        csv_error = max(abs(length - float(row["bond_to_next_bohr"]))
                        for length, row in zip(bonds, rows))
        analytic_error = max(abs(length - expected)
                             for length, expected in zip(bonds, [r_a, r_b, r_a, r_b, r_a, r_b, r_a]))
        assert csv_error < 1e-9 and analytic_error < 1e-9, (geometry, csv_error, analytic_error)
        geometries[geometry] = {
            "geometry_id": geometry, "r_bar_bohr": mean, "delta_bohr": delta, "rA_bohr": r_a,
            "rB_bohr": r_b, "atom_coords_bohr": coordinates, "inversion_error_bohr": inversion_error,
            "bond_lengths_bohr": bonds, "csv_bond_error_bohr": csv_error,
            "analytic_bond_error_bohr": analytic_error,
        }
    return geometries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    raw = SOURCE.read_bytes()
    geometries = parse_geometries(raw)
    output.mkdir(exist_ok=False)
    path = output / "geometries.csv"
    path.write_bytes(raw)
    assert file_sha256(path) == EXPECTED_SHA
    evidence = {
        "source": str(SOURCE), "source_bytes": len(raw), "source_sha256": EXPECTED_SHA,
        "copy_sha256": file_sha256(path), "unit": "Bohr", "geometries": geometries,
    }
    evidence_path = output / "geometry_freeze.json"
    evidence_path.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    for file in (path, evidence_path):
        file.chmod(0o444)


if __name__ == "__main__":
    main()
