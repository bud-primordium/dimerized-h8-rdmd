# Renormalized Density Matrix Downfolding of Dimerized $\mathrm{H}_8$ Chains: Edge Spins, Effective Model Hierarchy, and Electronic Correlation

**[English](README.md) | [简体中文](README_zh.md)**

Source code, calculation scripts, processed datasets, and publication figures accompanying the paper:

> **Renormalized Density Matrix Downfolding of Dimerized $\mathrm{H}_8$ Chains: Edge Spins, Effective Model Hierarchy, and Electronic Correlation**  
> Botao Hu, Yuchen Li, and Yuanqing Yang *(listed alphabetically by surname; equal contribution)*  
> Department of Physics, Fudan University, Shanghai 200433, China (December 2026)

---

## Overview

Extending renormalized density matrix downfolding (RDMD) [Y. Chang, S. Joshi, and L. K. Wagner, [Phys. Rev. B **110**, 195103 (2024)](https://doi.org/10.1103/PhysRevB.110.195103)] from uniform hydrogen chains to open-boundary bond-alternating (dimerized) $\mathrm{H}_8$ chains, this repository provides the complete reproducible workflow across three interconnected layers:

1. **Pre-fitting all-electron multireference spectroscopy (`Secs. II–III`)**: Uniform $\mathrm{H}_8$ baseline reproduction, analytical finite-chain Su–Schrieffer–Heeger (SSH) and alternating-Heisenberg reference limits, inversion-symmetric `400SA-CASSCF(8,8)` / `cc-pVTZ` active-space spectra across $18$ geometries along two intersecting scans ($\delta$ dimerization scan at $\bar{r} = 3.0\,a_0$ and $\bar{r}$ compression scan at $\delta = +0.25\,a_0$), orthogonal intrinsic-atomic-orbital (IAO) reference scales, and $4900$-state zero-temperature local longitudinal spin spectral functions $S_j^{zz}(\omega)$.
2. **Effective-model downfolding and algorithm comparison (`Sec. IV`)**: Six-descriptor Gaussian mixture model / Bayesian information criterion (GMM/BIC) low-energy subspace clustering, symmetry-sector eigenstate-matching RDMD versus unrenormalized linear density matrix downfolding (DMD) across dual-$J$ alternating Heisenberg, pure-hopping SSH, and extended Hubbard–SSH Hamiltonians, Hellmann–Feynman operator-locking analysis of linear-DMD eigenstate collapse, and longitudinal electric-dipole optical absorption benchmarks.
3. **Electronic-structure hierarchy benchmarks (`Sec. V` & `Appendix A`)**: Fixed-geometry vertical ionization thresholds and low-energy spin splittings across RHF/ROHF, broken-symmetry UHF, restricted/unrestricted CCSD and CCSD(T), $400$-root state-specific strongly contracted NEVPT2 (`SC-NEVPT2`) across all $18$ geometries, and continuous-space shared-Jastrow variational Monte Carlo (`VMC`) at the anchor geometry G2.

---

## Manuscript-to-Repository Mapping

| Manuscript Component | Figures / Tables | Processed Datasets | Source Scripts |
| :--- | :--- | :--- | :--- |
| **Sec. II**: Uniform baseline, geometry & analytical limits | `Fig. 1` | `data/geometries.json`<br>`data/all_electron/uniform_baseline/`<br>`data/all_electron/analytical_limits/`<br>`data/all_electron/all18_pre_fitting_master.csv` | `scripts/all_electron/geometry_input.py`<br>`scripts/all_electron/a2_iao.py`<br>`scripts/all_electron/plot_fig1.py` |
| **Sec. III**: All-electron edge manifold, $S_j^{zz}(\omega)$ & sub-end $m_2$ | `Figs. 2–4` | `data/all_electron/scan_delta_11pt.csv`<br>`data/all_electron/scan_rbar_8pt.csv`<br>`data/all_electron/descriptors_400/`<br>`data/all_electron/spin_spectra/` | `scripts/all_electron/a1_casscf.py`<br>`scripts/all_electron/a3_triplet.py`<br>`scripts/all_electron/plot_fig2.py` – `plot_fig4.py` |
| **Sec. IV.A–C**: Subspace geometry & effective-model hierarchy | `Figs. 5–6` | `data/downfolding/subspace_gmm_bic/`<br>`data/downfolding/heisenberg_and_hubbard_ssh/` | `scripts/downfolding/collect_six_features.py`<br>`scripts/downfolding/select_gmm.py`<br>`scripts/downfolding/fit_heisenberg_core.py`<br>`scripts/downfolding/fit_hubbard_ssh.py` |
| **Sec. IV.D**: Linear DMD vs. RDMD, pseudo-dual-$J$ & optics | `Fig. 7`<br>`Tables I–II` | `data/downfolding/heisenberg_and_hubbard_ssh/`<br>`data/downfolding/optical_absorption/` | `scripts/downfolding/rdmd_match.py`<br>`scripts/downfolding/rdmd_match_holdout_checked.py`<br>`scripts/downfolding/optical_spectrum.py` |
| **Sec. V & Appendix A**: HF, CC, 400-root SC-NEVPT2 & G2 VMC | `Figs. 8–9`<br>`Tables III–VI` | `data/methods_hierarchy/geometry_summary.csv`<br>`data/methods_hierarchy/method_comparison.csv`<br>`data/methods_hierarchy/{hf,cc}_states.csv`<br>`data/methods_hierarchy/{neutral,cation}_7200.csv`<br>`data/methods_hierarchy/vmc_g2/` | `scripts/methods_hierarchy/nevpt_scan.py`<br>`scripts/methods_hierarchy/hf_cc_scan.py`<br>`scripts/methods_hierarchy/vmc.py`<br>`scripts/methods_hierarchy/analyze_vmc.py`<br>`scripts/methods_hierarchy/figures.py` |

---

## Repository Structure

```text
dimerized-h8-rdmd/
├── README.md                              # English documentation
├── README_zh.md                           # Chinese documentation
├── LICENSE                                # MIT License
├── requirements.txt                       # Python dependencies
├── data/
│   ├── geometries.json                    # Nuclear coordinates and (r_bar, delta, r_A, r_B) for all 18 geometries
│   ├── all_electron/                      # Secs. II–III: 400SA-CASSCF(8,8), orthogonal IAO scales, 4900-state spin spectra
│   │   ├── all18_pre_fitting_master.csv
│   │   ├── core7_master.csv
│   │   ├── scan_delta_11pt.csv
│   │   ├── scan_rbar_8pt.csv
│   │   ├── uniform_baseline/              # Uniform H8 states at r = 2.4, 3.0, 3.6 a0
│   │   ├── analytical_limits/             # Exact 8-site SSH and alternating-Heisenberg reference curves
│   │   ├── descriptors_400/               # 400-state descriptor CSVs for all 18 geometries
│   │   └── spin_spectra/                  # 4900-state S_j^zz(omega) poles, broadened curves, and G2 real-space spin density
│   ├── downfolding/                       # Sec. IV: GMM/BIC clustering, RDMD vs. linear DMD, optical spectra
│   │   ├── subspace_gmm_bic/
│   │   ├── heisenberg_and_hubbard_ssh/
│   │   └── optical_absorption/
│   └── methods_hierarchy/                 # Sec. V & Appendix A: HF, CC, 7200-state SC-NEVPT2, and PyQMC shared-Jastrow VMC
│       ├── geometry_summary.csv           # Table IV (CASSCF & SC-NEVPT2 across 18 geometries)
│       ├── method_comparison.csv          # Table III (G2 values and 18-geometry MADs across 8 method groups)
│       ├── hf_states.csv                  # Tables V–VI (RHF/ROHF and UHF state energies)
│       ├── cc_states.csv                  # Tables V–VI (R/RO-CCSD(T) and U-CCSD(T) state energies)
│       ├── spin_thresholds.csv
│       ├── magnetization_comparison.csv
│       ├── neutral_7200.csv               # All 18 x 400 neutral CASSCF and SC-NEVPT2 roots
│       ├── cation_7200.csv                # All 18 x 400 cation CASSCF and SC-NEVPT2 roots
│       └── vmc_g2/                        # Shared-Jastrow and plain-CAS VMC energies and spin densities at G2
├── scripts/
│   ├── verify_paper_tables.py             # Standalone verification of archived datasets and Tables I–VI
│   ├── all_electron/                      # PySCF 400SA-CASSCF(8,8), IAO extraction, and Figs. 1–4 scripts
│   ├── downfolding/                       # GMM/BIC selection, exact diagonalization, RDMD / linear DMD, and optics
│   └── methods_hierarchy/                 # HF/CC, SC-NEVPT2, PyQMC VMC, and Figs. 8–9 scripts
└── figures/                               # All 9 final vector PDFs used in the manuscript
    ├── fig1_limits.pdf
    ├── fig2_spectrum_scans.pdf
    ├── fig3_spin_spectra.pdf
    ├── fig4_magnetization_trends.pdf
    ├── fig5_subspace_geometry.pdf
    ├── fig6_model_hierarchy_magnetization.pdf
    ├── fig7_eigenstate_collapse.pdf
    ├── fig8_nevpt2_scan.pdf
    └── fig9_vmc_g2.pdf
```

---

## Geometries Convention

All lengths are in Bohr radii ($a_0$). For an eight-site open hydrogen chain preserving inversion symmetry about the chain midpoint, the four odd bonds `(1–2, 3–4, 5–6, 7–8)` have length $r_A = \bar{r} + \frac{6}{7}\delta$ and the three interior even bonds `(2–3, 4–5, 6–7)` have length $r_B = \bar{r} - \frac{8}{7}\delta$, so that $\bar{r} = (4r_A + 3r_B)/7$ and $\delta = (r_A - r_B)/2$:

- **Core anchor geometries (`G1–G7`)**: `G1` $(3.60, +0.25)$, `G2` $(3.00, +0.25)$, `G3` $(2.40, +0.25)$, `G4` $(3.00, -0.25)$, `G5` $(2.70, +0.25)$, `G6` $(3.00, +0.45)$, `G7` $(3.00, +0.40)$.
- **Remaining $\delta$-scan geometries at $\bar{r} = 3.00\,a_0$ (`D00–D07`)**: $\delta = 0.00, 0.05, 0.10, 0.15, 0.20, 0.30, 0.35\,a_0$.
- **Remaining $\bar{r}$-scan geometries at $\delta = +0.25\,a_0$ (`R2p6–R3p4`)**: $\bar{r} = 2.60, 2.80, 3.20, 3.40\,a_0$.

---

## Quick Start & Reproducibility

### 1. Environment Setup

First-principles quantum-chemistry and quantum Monte Carlo production runs were executed with Python 3.11, `PySCF 2.14.0`, and `PyQMC 0.8.1`. Post-processing, downfolding, and figure generation require only standard scientific Python packages:

```bash
pip install -r requirements.txt
```

### 2. Verify Archived Datasets and Manuscript Tables

Run the standalone verification script from the repository root to check all $18$-geometry benchmark datasets, downfolding summaries (`Tables I–II`), electronic-structure comparison tables (`Tables III–VI`), `G2` VMC results, and publication figures:

```bash
python3 scripts/verify_paper_tables.py
```

### 3. Regenerate Pre-Fitting Figures (`Figs. 1–4`)

```bash
python3 scripts/all_electron/plot_fig1.py
python3 scripts/all_electron/plot_fig2.py
python3 scripts/all_electron/plot_fig3.py
python3 scripts/all_electron/plot_fig4.py
```

---

## License

This repository is released under the [MIT License](LICENSE).
