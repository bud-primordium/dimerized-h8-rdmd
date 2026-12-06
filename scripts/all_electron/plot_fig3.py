from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/dimerized_h8_mplconfig")

THIS_DIR = Path(__file__).resolve().parent
for p in (THIS_DIR,):
    if (p / "style_prb.py").is_file() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np
import pandas as pd

from style_prb import (
    CB_BLUE,
    DOUBLE_COL_IN,
    DOUBLE_COL_MM,
    FS_ANNOT,
    INK,
    LIGHT_GRAY,
    LS_DOTTED,
    LS_SOLID,
    LW_PRIMARY,
    MM,
    VB_VERMILION,
    add_panel_label_prb,
    audit_layout,
    axes_mm,
    configure_prb_style,
    despine,
    filled_marker_kw,
    hollow_marker_kw,
    save_figure_safe,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TMP_OUT = Path("/tmp/dimerized_h8_figs_out")
DEST_DIRS = [
    REPO_ROOT / "figures",
]

ETA_EV: float = 0.05


def resolve_data_dir() -> Path:
    env_dir = os.environ.get("RDMD_FIG_DATA")
    if env_dir:
        p = Path(env_dir)
        if p.is_dir():
            return p
    return Path(__file__).resolve().parents[2] / "data" / "all_electron" 


DATA_DIR = resolve_data_dir()


def compute_broadened_spectrum(
    data_dir: Path, geom_id: str, omega_grid: np.ndarray, eta: float = ETA_EV
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 4900-state Lorentzian-broadened S_j^{zz}(omega) on wide grid and verify vs reference CSV."""
    spec_dir = data_dir / "spin_spectra"
    poles = pd.read_csv(spec_dir / f"{geom_id}_local_spin_poles_full4900.csv")
    ref = pd.read_csv(spec_dir / f"{geom_id}_local_spin_spectra_low_energy_eta005.csv")

    om = poles["omega_ev"].to_numpy()[None, :]
    w1 = poles["w_site_1"].to_numpy()
    w4 = poles["w_site_4"].to_numpy()

    w_ref = ref["omega_ev"].to_numpy()[:, None]
    lor_ref = (eta / np.pi) / ((w_ref - om) ** 2 + eta ** 2)
    err1 = float(np.max(np.abs((lor_ref @ w1) - ref["full4900_site_1"].to_numpy())))
    err4 = float(np.max(np.abs((lor_ref @ w4) - ref["full4900_site_4"].to_numpy())))
    assert err1 < 1e-12 and err4 < 1e-12, f"{geom_id} Lorentzian mismatch: {err1}, {err4}"

    lor = (eta / np.pi) / ((omega_grid[:, None] - om) ** 2 + eta ** 2)
    return lor @ w1, lor @ w4


def add_exact_f_edge(df: pd.DataFrame) -> pd.DataFrame:
    """Exact completeness identity f_edge(j) = beta_j^2 / W0_j in the 4900-state M_S=0 CAS(8,8) basis."""
    out = df.copy()
    out["f_edge_1"] = (out["beta_1"] ** 2) / out["W0_1"]
    out["f_edge_4"] = (out["beta_4"] ** 2) / out["W0_4"]
    return out


def build_fig3(data_dir: Path = DATA_DIR) -> tuple[plt.Figure, list, list, dict]:
    chosen = configure_prb_style("/tmp/dimerized_h8_mplconfig")
    plt.rcParams["mathtext.cal"] = f"{chosen}:italic"
    plt.rcParams["mathtext.tt"] = chosen

    fig_w_mm = DOUBLE_COL_MM
    fig_h_mm = 72.0
    fig = plt.figure(figsize=(DOUBLE_COL_IN, fig_h_mm * MM), dpi=350)

    top_mm = 6.5
    panel_h = 53.0
    sub_gap_y = 6.8
    sub_h = 0.5 * (panel_h - sub_gap_y)
    tag_top = 1.8

    # Unambiguous PRB panel letters (a), (b) top, (c) bottom, (d) right two-scan panel
    add_panel_label_prb(fig, "a", 1.2, tag_top, fig_w_mm, fig_h_mm)
    add_panel_label_prb(fig, "b", 55.8, tag_top, fig_w_mm, fig_h_mm)
    add_panel_label_prb(fig, "c", 55.8, top_mm + sub_h + 2.3, fig_w_mm, fig_h_mm)
    add_panel_label_prb(fig, "d", 113.2, tag_top, fig_w_mm, fig_h_mm)

    # Panel (a): single full-height axis
    ax_a = axes_mm(fig, 12.2, top_mm, 42.2, panel_h, fig_w_mm, fig_h_mm)

    # Panels (b) & (c): two vertically stacked sub-axes sharing omega
    ax_b = axes_mm(fig, 66.8, top_mm, 42.5, sub_h, fig_w_mm, fig_h_mm)
    ax_c = axes_mm(fig, 66.8, top_mm + sub_h + sub_gap_y, 42.5, sub_h, fig_w_mm, fig_h_mm)

    # Panel (d): two narrow side-by-side sub-panels sharing f_edge
    ax_d1 = axes_mm(fig, 126.0, top_mm, 24.6, panel_h, fig_w_mm, fig_h_mm)
    ax_d2 = axes_mm(fig, 154.0, top_mm, 22.0, panel_h, fig_w_mm, fig_h_mm)

    for ax in (ax_a, ax_b, ax_c, ax_d1, ax_d2):
        despine(ax)

    omega = np.linspace(-0.22, 5.30, 5521)
    s1_g2, s4_g2 = compute_broadened_spectrum(data_dir, "G2", omega)
    s1_g6, s4_g6 = compute_broadened_spectrum(data_dir, "G6", omega)
    s1_g4, s4_g4 = compute_broadened_spectrum(data_dir, "G4", omega)

    # ------------------------------------------------------------------
    # Panel (a): Representative G2 (r_bar = 3.0, delta = +0.25 a0)
    # ------------------------------------------------------------------
    ax_a.plot(omega, s1_g2, color=VB_VERMILION, lw=LW_PRIMARY, ls=LS_SOLID, label=r"$j = 1$ (end)", zorder=4)
    ax_a.plot(omega, s4_g2, color=CB_BLUE, lw=LW_PRIMARY, ls=LS_SOLID, label=r"$j = 4$ (bulk)", zorder=3)
    ax_a.set_xlim(-0.15, 5.20)
    ax_a.set_ylim(0.0, 1.15)
    ax_a.set_xticks([0, 1, 2, 3, 4, 5])
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_xlabel(r"Energy, $\omega$ (eV)", fontweight="normal")
    ax_a.set_ylabel(r"$S_j^{zz}(\omega)$ ($\mathrm{eV}^{-1}$)", fontweight="normal")
    t_a_tag = ax_a.text(
        0.97, 0.95, r"$\delta = +0.25\,a_0$",
        transform=ax_a.transAxes, fontsize=FS_ANNOT, fontweight="normal", color=INK, ha="right", va="top",
    )
    ax_a.legend(loc="upper right", bbox_to_anchor=(0.99, 0.83), handlelength=1.85, borderaxespad=0.2)

    # ------------------------------------------------------------------
    # Panel (b): Strong dimerization delta = +0.45 a0 (G6)
    # ------------------------------------------------------------------
    ax_b.plot(omega, s1_g6, color=VB_VERMILION, lw=LW_PRIMARY, ls=LS_SOLID, zorder=4)
    ax_b.plot(omega, s4_g6, color=CB_BLUE, lw=LW_PRIMARY, ls=LS_SOLID, zorder=3)
    ax_b.set_xlim(-0.15, 5.20)
    ax_b.set_ylim(0.0, 1.50)
    ax_b.set_xticks([0, 1, 2, 3, 4, 5])
    ax_b.set_xticklabels([])
    ax_b.set_yticks([0.0, 0.5, 1.0, 1.5])
    t_b_tag = ax_b.text(
        0.97, 0.92, r"$\delta = +0.45\,a_0$",
        transform=ax_b.transAxes, fontsize=FS_ANNOT, fontweight="normal", color=INK, ha="right", va="top",
    )

    # ------------------------------------------------------------------
    # Panel (c): Reversed alternation delta = -0.25 a0 (G4)
    # ------------------------------------------------------------------
    ax_c.plot(omega, s1_g4, color=VB_VERMILION, lw=LW_PRIMARY, ls=LS_SOLID, zorder=4)
    ax_c.plot(omega, s4_g4, color=CB_BLUE, lw=LW_PRIMARY, ls=LS_SOLID, zorder=3)
    ax_c.set_xlim(-0.15, 5.20)
    ax_c.set_ylim(0.0, 0.56)
    ax_c.set_xticks([0, 1, 2, 3, 4, 5])
    ax_c.set_yticks([0.0, 0.2, 0.4])
    ax_c.set_xlabel(r"Energy, $\omega$ (eV)", fontweight="normal")
    t_c_tag = ax_c.text(
        0.97, 0.92, r"$\delta = -0.25\,a_0$",
        transform=ax_c.transAxes, fontsize=FS_ANNOT, fontweight="normal", color=INK, ha="right", va="top",
    )

    # ------------------------------------------------------------------
    # Panel (d): Exact f_edge(j) = beta_j^2 / W0_j across delta & r_bar scans
    # ------------------------------------------------------------------
    sp_sum = pd.read_csv(data_dir / "spin_spectra/local_spin_spectra_summary_G1_to_G7.csv")
    f1_ref = sp_sum[sp_sum["site"] == 1].set_index("geometry_id")["f_edge"].to_dict()
    f4_ref = sp_sum[sp_sum["site"] == 4].set_index("geometry_id")["f_edge"].to_dict()

    df_delta = add_exact_f_edge(pd.read_csv(data_dir / "scan_delta_11pt.csv")).sort_values("delta_bohr")
    df_rbar = add_exact_f_edge(pd.read_csv(data_dir / "scan_rbar_8pt.csv")).sort_values("r_bar_bohr")
    assert len(df_delta) == 11 and len(df_rbar) == 8

    for df_chk in (df_delta, df_rbar):
        for _, r in df_chk.iterrows():
            gid = r["geometry_id"]
            if gid in f1_ref:
                assert abs(float(r["f_edge_1"]) - f1_ref[gid]) < 1e-12, f"{gid} f1 mismatch"
                assert abs(float(r["f_edge_4"]) - f4_ref[gid]) < 1e-12, f"{gid} f4 mismatch"

    df_delta_pos = df_delta[df_delta["delta_bohr"] >= 0.0].sort_values("delta_bohr")
    g4_delta = df_delta[df_delta["geometry_id"] == "G4"].iloc[0]

    marker_audit: list = []

    # Subtle delta = 0 hairline terminated cleanly below the top-left slice label
    ax_d1.plot([0.0, 0.0], [0.0, 0.84], color=LIGHT_GRAY, lw=0.55, ls=LS_DOTTED, zorder=1)
    # 10 connected points for delta >= 0
    ax_d1.plot(
        df_delta_pos["delta_bohr"], df_delta_pos["f_edge_1"],
        **filled_marker_kw(VB_VERMILION, marker="o", ms=3.55, mew=0.45), clip_on=False, zorder=4,
    )
    ax_d1.plot(
        df_delta_pos["delta_bohr"], df_delta_pos["f_edge_4"],
        **hollow_marker_kw(CB_BLUE, marker="s", ms=3.35, mew=0.85), clip_on=False, zorder=3,
    )
    # Isolated markers at reversed short-end G4 (delta = -0.25 a0) with NO connecting line across [-0.25, 0)
    ax_d1.plot(
        [g4_delta["delta_bohr"]], [g4_delta["f_edge_1"]],
        marker="o", ms=3.9, mfc=VB_VERMILION, mec="white", mew=0.50, ls="none", clip_on=False, zorder=5,
    )
    ax_d1.plot(
        [g4_delta["delta_bohr"]], [g4_delta["f_edge_4"]],
        marker="s", ms=3.7, mfc="white", mec=CB_BLUE, mew=0.95, ls="none", clip_on=False, zorder=5,
    )

    ax_d1.set_xlim(-0.33, 0.52)
    ax_d1.set_ylim(0.0, 1.04)
    ax_d1.set_xticks([-0.2, 0.0, 0.2, 0.4])
    ax_d1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_d1.set_xlabel(r"$\delta$ ($a_0$)", fontweight="normal")
    ax_d1.set_ylabel(r"Lowest-triplet fraction, $f_{\mathrm{edge}}$", fontweight="normal")
    ax_d1.text(
        0.06, 0.96, r"$\bar{r} = 3.0\,a_0$",
        transform=ax_d1.transAxes, fontsize=7.5, fontweight="normal", color=INK, ha="left", va="top",
    )

    ax_d2.plot(
        df_rbar["r_bar_bohr"], df_rbar["f_edge_1"],
        **filled_marker_kw(VB_VERMILION, marker="o", ms=3.75, mew=0.50), label=r"$j = 1$", clip_on=False, zorder=4,
    )
    ax_d2.plot(
        df_rbar["r_bar_bohr"], df_rbar["f_edge_4"],
        **hollow_marker_kw(CB_BLUE, marker="s", ms=3.60, mew=0.90), label=r"$j = 4$", clip_on=False, zorder=3,
    )
    ax_d2.set_xlim(2.28, 3.72)
    ax_d2.set_ylim(0.0, 1.04)
    ax_d2.set_xticks([2.4, 3.0, 3.6])
    ax_d2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_d2.set_yticklabels([])
    ax_d2.set_xlabel(r"$\bar{r}$ ($a_0$)", fontweight="normal")
    ax_d2.text(
        0.06, 0.96, r"$\delta = +0.25\,a_0$",
        transform=ax_d2.transAxes, fontsize=7.5, fontweight="normal", color=INK, ha="left", va="top",
    )
    ax_d2.legend(loc="center", bbox_to_anchor=(0.50, 0.36), handlelength=1.7, borderaxespad=0.15)

    for _, r in df_delta.iterrows():
        gid = r["geometry_id"]
        marker_audit.append((ax_d1, float(r["delta_bohr"]), float(r["f_edge_1"]), 2.6, f"d1:f1_{gid}"))
        marker_audit.append((ax_d1, float(r["delta_bohr"]), float(r["f_edge_4"]), 2.6, f"d1:f4_{gid}"))
    for _, r in df_rbar.iterrows():
        gid = r["geometry_id"]
        marker_audit.append((ax_d2, float(r["r_bar_bohr"]), float(r["f_edge_1"]), 2.8, f"d2:f1_{gid}"))
        marker_audit.append((ax_d2, float(r["r_bar_bohr"]), float(r["f_edge_4"]), 2.8, f"d2:f4_{gid}"))

    def check_spectral_tags(fig_obj: plt.Figure, rend) -> list[str]:
        errs: list[str] = []
        mask = (omega >= -0.15) & (omega <= 5.20)
        for ax_chk, t_chk, y1, y4, name in (
            (ax_a, t_a_tag, s1_g2[mask], s4_g2[mask], "a_tag"),
            (ax_b, t_b_tag, s1_g6[mask], s4_g6[mask], "b_tag"),
            (ax_c, t_c_tag, s1_g4[mask], s4_g4[mask], "c_tag"),
        ):
            tb = Text.get_window_extent(t_chk, rend)
            for cname, yv in (("s1", y1), ("s4", y4)):
                pts = ax_chk.transData.transform(np.column_stack([omega[mask], yv]))
                hit = (pts[:, 0] >= tb.x0 - 1.5) & (pts[:, 0] <= tb.x1 + 1.5) & (pts[:, 1] >= tb.y0 - 1.5) & (pts[:, 1] <= tb.y1 + 1.5)
                if np.any(hit):
                    errs.append(f"TAG-CURVE OVERLAP ({name} <-> {cname})")
        return errs

    d0_row = df_delta_pos.iloc[0]
    highlights = {
        "panel_a_G2": {
            "S1_peak_eV_inv": float(s1_g2.max()),
            "S1_peak_omega_eV": float(omega[s1_g2.argmax()]),
            "S4_peak_eV_inv": float(s4_g2.max()),
            "S4_peak_omega_eV": float(omega[s4_g2.argmax()]),
            "f_edge_1": float(f1_ref["G2"]),
            "f_edge_4": float(f4_ref["G2"]),
        },
        "panel_b_G6": {
            "G6_S1_peak_eV_inv": float(s1_g6.max()),
            "G6_S4_peak_eV_inv": float(s4_g6.max()),
            "G6_f_edge_1_4": [float(f1_ref["G6"]), float(f4_ref["G6"])],
        },
        "panel_c_G4": {
            "G4_S1_peak_eV_inv": float(s1_g4.max()),
            "G4_S4_peak_eV_inv": float(s4_g4.max()),
            "G4_f_edge_1_4": [float(f1_ref["G4"]), float(f4_ref["G4"])],
        },
        "panel_d_11pt_8pt": {
            "G4_isolated_control": {
                "delta_bohr": float(g4_delta["delta_bohr"]),
                "f_edge_1": float(g4_delta["f_edge_1"]),
                "f_edge_4": float(g4_delta["f_edge_4"]),
            },
            "delta_0_uniform": {
                "f_edge_1": float(d0_row["f_edge_1"]),
                "f_edge_4": float(d0_row["f_edge_4"]),
            },
            "delta_pos_10pt_end_G6": {
                "f_edge_1": float(df_delta_pos.iloc[-1]["f_edge_1"]),
                "f_edge_4": float(df_delta_pos.iloc[-1]["f_edge_4"]),
            },
            "rbar_scan_8pt_min_max_f1": [
                float(df_rbar.iloc[0]["f_edge_1"]),
                float(df_rbar.iloc[-1]["f_edge_1"]),
            ],
        },
    }

    return fig, marker_audit, [check_spectral_tags], highlights


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PRB Figure 3 (fig3_spin_spectra).")
    parser.add_argument("--no-deploy", action="store_true", help="Write outputs only to /tmp without deploying.")
    args = parser.parse_args()

    fig, marker_audit, extra_checks, highlights = build_fig3(DATA_DIR)
    min_pt, issues = audit_layout(fig, marker_audit=marker_audit, extra_checks=extra_checks)
    print(f"[fig3_spin_spectra] data_dir = {DATA_DIR}, min_font_pt = {min_pt:.2f}, issues = {issues}")
    if issues:
        raise RuntimeError(f"audit_layout failed on fig3_spin_spectra: {issues}")
    dest = [] if args.no_deploy else DEST_DIRS
    receipt = save_figure_safe(fig, TMP_OUT, dest, "fig3_spin_spectra")
    plt.close(fig)
    print(json.dumps({"receipt": receipt, "highlights": highlights}, indent=2))


if __name__ == "__main__":
    main()
