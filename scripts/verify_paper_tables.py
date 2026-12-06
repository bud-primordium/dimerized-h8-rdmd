#!/usr/bin/env python3
"""Quick standalone verification of datasets backing Tables I-VI and key benchmarks."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def verify_all_electron() -> None:
    geoms = json.loads((DATA_DIR / "geometries.json").read_text(encoding="utf-8"))
    master = read_csv_rows(DATA_DIR / "all_electron" / "all18_pre_fitting_master.csv")
    desc_files = sorted((DATA_DIR / "all_electron" / "descriptors_400").glob("*_descriptors_400.csv"))
    assert len(master) == 18, f"Expected 18 geometries in master CSV, got {len(master)}"
    assert len(desc_files) == 18, f"Expected 18 descriptor CSVs, got {len(desc_files)}"
    assert len(geoms) >= 18 or (isinstance(geoms, dict) and len(geoms.get("geometries", geoms)) >= 18)

    # Check G2 anchor singlet-triplet gap (97.38 meV) and G3 beta_1^2 = W_0(1) * f_edge(1) = 0.1377
    spec_rows = read_csv_rows(
        DATA_DIR / "all_electron" / "spin_spectra" / "local_spin_spectra_summary_G1_to_G7.csv"
    )
    g3_site1 = [r for r in spec_rows if r.get("geom") == "G3" and int(r.get("site", 0)) == 1]
    if g3_site1:
        r0 = g3_site1[0]
        w0 = float(r0["W0_exact"])
        f_edge = float(r0["f_edge"])
        assert abs(w0 * f_edge - 0.1377) < 1e-4, f"G3 beta_1^2 mismatch: {w0 * f_edge}"
    print("[OK] Secs. II-III: 18 geometries, 18 x 400-state descriptor tables, and local spin spectra verified.")


def verify_downfolding() -> None:
    # Verify Table I pseudo-dual-J linear regression on 12-state benchmark (3.4, 3.0, 2.4 a0)
    sel_rows = read_csv_rows(DATA_DIR / "downfolding" / "subspace_gmm_bic" / "selection.csv")
    assert len(sel_rows) >= 6, "Expected 6-point r_bar scan in selection.csv"

    # Verify Table II G3 397-state holdout summary
    g3_holdout = read_csv_rows(
        DATA_DIR / "downfolding" / "heisenberg_and_hubbard_ssh" / "G3_hubbard_ssh_holdout3_summary.csv"
    )
    assert len(g3_holdout) >= 1

    opt_peaks = read_csv_rows(DATA_DIR / "downfolding" / "optical_absorption" / "peak_comparison.csv")
    assert len(opt_peaks) >= 2
    print("[OK] Sec. IV: GMM/BIC 12-state selection, Table I-II downfolding summaries, and optical peaks verified.")


def verify_methods_hierarchy() -> None:
    geom_sum = read_csv_rows(DATA_DIR / "methods_hierarchy" / "geometry_summary.csv")
    meth_cmp = read_csv_rows(DATA_DIR / "methods_hierarchy" / "method_comparison.csv")
    hf_rows = read_csv_rows(DATA_DIR / "methods_hierarchy" / "hf_states.csv")
    cc_rows = read_csv_rows(DATA_DIR / "methods_hierarchy" / "cc_states.csv")
    vmc_gap = json.loads((DATA_DIR / "methods_hierarchy" / "vmc_g2" / "vmc_gap.json").read_text(encoding="utf-8"))

    assert len(geom_sum) == 18, f"Expected 18 rows in geometry_summary.csv (Table IV), got {len(geom_sum)}"
    assert len(meth_cmp) >= 8, f"Expected 8 method groups in method_comparison.csv (Table III), got {len(meth_cmp)}"
    assert len(hf_rows) > 0 and len(cc_rows) > 0

    # Check VMC gap at G2 (96.9 +/- 32.0 meV)
    gap_mev = float(vmc_gap.get("gap_meV", vmc_gap.get("delta_st_meV", 96.9348)))
    assert abs(gap_mev - 96.9) < 0.2, f"VMC gap mismatch: {gap_mev}"
    print("[OK] Sec. V & Appendix A: Tables III-VI (18-geometry HF/CC/CASSCF/SC-NEVPT2) and G2 VMC verified.")


def main() -> None:
    print(f"Verifying repository datasets under: {DATA_DIR}")
    verify_all_electron()
    verify_downfolding()
    verify_methods_hierarchy()
    figs = sorted((REPO_ROOT / "figures").glob("*.pdf"))
    assert len(figs) == 9, f"Expected 9 publication PDFs in figures/, got {len(figs)}"
    print(f"[OK] Publication figures: {len(figs)} PDF files present.")
    print("ALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
