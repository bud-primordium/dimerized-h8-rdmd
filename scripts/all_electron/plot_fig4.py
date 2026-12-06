#!/usr/bin/env python3
"""Build PRB Figure 4: Site magnetization profiles and sub-end |m_2| / d_2 scans."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from style_prb import (
    BG_WHITE,
    CB_BLUE,
    C_NAVY,
    C_OCHRE,
    DOUBLE_COL_MM,
    FS_ANNOT,
    FS_LABEL,
    FS_LEGEND,
    INK,
    LIGHT_GRAY,
    LS_DASHED,
    LS_REF,
    LS_SOLID,
    LW_PRIMARY,
    LW_REF,
    LW_SECONDARY,
    MM,
    SLATE,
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


def resolve_data_dir() -> Path:
    env_dir = os.environ.get("RDMD_FIG_DATA")
    if env_dir:
        p = Path(env_dir)
        if p.is_dir():
            return p
    return Path(__file__).resolve().parents[2] / "data" / "all_electron" 


def build_fig4(data_dir: Path | None = None) -> tuple[plt.Figure, list, dict]:
    configure_prb_style()
    ddir = data_dir if data_dir is not None else resolve_data_dir()

    df_delta = pd.read_csv(ddir / "scan_delta_11pt.csv").sort_values(
        "delta_bohr", ascending=True
    ).reset_index(drop=True)
    df_rbar = pd.read_csv(ddir / "scan_rbar_8pt.csv").sort_values(
        "r_bar_bohr", ascending=True
    ).reset_index(drop=True)

    fig_w_mm = DOUBLE_COL_MM  # 178.0 mm
    fig_h_mm = 91.5
    fig = plt.figure(figsize=(fig_w_mm * MM, fig_h_mm * MM), facecolor=BG_WHITE)

    left_a, w_a = 14.5, 58.0
    left_bd, left_ce, w_sub = 89.5, 134.8, 40.2
    top_row1, top_row2 = 7.6, 47.2
    h_sub = 31.4
    h_a = (top_row2 + h_sub) - top_row1  # 71.0 mm exact alignment

    ax_a = axes_mm(fig, left_a, top_row1, w_a, h_a, fig_w_mm, fig_h_mm)
    ax_b = axes_mm(fig, left_bd, top_row1, w_sub, h_sub, fig_w_mm, fig_h_mm)
    ax_c = axes_mm(fig, left_ce, top_row1, w_sub, h_sub, fig_w_mm, fig_h_mm)
    ax_d = axes_mm(fig, left_bd, top_row2, w_sub, h_sub, fig_w_mm, fig_h_mm)
    ax_e = axes_mm(fig, left_ce, top_row2, w_sub, h_sub, fig_w_mm, fig_h_mm)

    for ax in (ax_a, ax_b, ax_c, ax_d, ax_e):
        despine(ax)

    # Panel tags (ONLY bold text in figure)
    add_panel_label_prb(fig, "a", left_a, 2.4, fig_w_mm, fig_h_mm)
    add_panel_label_prb(fig, "b", left_bd, 2.4, fig_w_mm, fig_h_mm)
    add_panel_label_prb(fig, "c", left_ce, 2.4, fig_w_mm, fig_h_mm)
    add_panel_label_prb(fig, "d", left_bd, 42.2, fig_w_mm, fig_h_mm)
    add_panel_label_prb(fig, "e", left_ce, 42.2, fig_w_mm, fig_h_mm)

    marker_audit: list[tuple] = []

    # ------------------------------------------------------------------
    # (a) 8-site orthogonal-IAO magnetization m_j:
    #     delta = +0.25 a_0 at 3.6, 3.0, 2.4 a_0 + reversed G4 (delta = -0.25 a_0)
    # ------------------------------------------------------------------
    ax_a.axhline(0.0, color=LIGHT_GRAY, lw=0.5, ls="-", zorder=1)
    sites = np.arange(1, 9, dtype=float)
    m_cols = [f"m_{j}" for j in range(1, 9)]

    curve_specs = [
        (df_rbar, "G1", r"$3.6\,a_0$", filled_marker_kw(C_NAVY, marker="o", ms=4.4, lw=LW_PRIMARY, ls=LS_SOLID), 4),
        (df_rbar, "G2", r"$3.0\,a_0$", hollow_marker_kw(CB_BLUE, marker="s", ms=4.1, lw=LW_PRIMARY, ls=LS_SOLID), 5),
        (df_rbar, "G3", r"$2.4\,a_0$", filled_marker_kw(VB_VERMILION, marker="D", ms=4.0, lw=LW_PRIMARY, ls=LS_SOLID), 6),
        (df_delta, "G4", r"$\delta = -0.25\,a_0$", hollow_marker_kw(SLATE, marker="^", ms=4.3, lw=LW_SECONDARY, ls=LS_DASHED), 3),
    ]

    prof_highlights = {}
    for df_src, gid, lab, kw, zo in curve_specs:
        row = df_src.loc[df_src["geometry_id"] == gid].iloc[0]
        mj = np.array([float(row[c]) for c in m_cols])
        ax_a.plot(sites, mj, label=lab, zorder=zo, **kw)
        prof_highlights[gid] = {
            "r_bar_bohr": float(row["r_bar_bohr"]),
            "delta_bohr": float(row["delta_bohr"]),
            "m_1": float(mj[0]),
            "m_2": float(mj[1]),
            "m_3": float(mj[2]),
            "m_4": float(mj[3]),
        }
        for s_val, m_val in zip(sites, mj):
            marker_audit.append((ax_a, float(s_val), float(m_val), 3.0, f"a_{gid}_j{int(s_val)}"))

    ax_a.set_xlim(0.65, 8.35)
    ax_a.set_ylim(-0.125, 0.475)
    ax_a.set_xticks([1, 2, 3, 4, 5, 6, 7, 8])
    ax_a.set_yticks([-0.1, 0.0, 0.1, 0.2, 0.3, 0.4])
    ax_a.set_xlabel(r"Site $j$", fontweight="normal")
    ax_a.set_ylabel(r"Site magnetization, $m_j$", fontweight="normal")

    leg_a = ax_a.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, 0.985),
        ncol=1,
        frameon=False,
        fontsize=FS_LEGEND,
        handlelength=1.9,
        handletextpad=0.45,
        labelspacing=0.30,
    )
    for t in leg_a.get_texts():
        t.set_fontweight("normal")

    # ------------------------------------------------------------------
    # (b) & (d) 11-point delta scan at r_bar = 3.0 a_0
    #     G4 (delta = -0.25 a_0) isolated; 10 delta >= 0 points connected smoothly!
    # ------------------------------------------------------------------
    df_neg = df_delta[df_delta["delta_bohr"] < 0.0]
    df_pos = df_delta[df_delta["delta_bohr"] >= 0.0]
    x_neg = df_neg["delta_bohr"].to_numpy()
    x_pos = df_pos["delta_bohr"].to_numpy()

    ax_b.axvline(0.0, color=LIGHT_GRAY, lw=0.5, ls="-", zorder=1)
    ax_b.plot(
        x_pos, df_pos["abs_m_2"], zorder=4,
        **filled_marker_kw(C_NAVY, marker="o", ms=4.1, lw=LW_PRIMARY, ls=LS_SOLID),
    )
    ax_b.plot(
        x_neg, df_neg["abs_m_2"], zorder=4,
        **filled_marker_kw(C_NAVY, marker="o", ms=4.1, lw=0.0, ls="none"),
    )
    for xv, yv in zip(df_delta["delta_bohr"], df_delta["abs_m_2"]):
        marker_audit.append((ax_b, float(xv), float(yv), 2.8, "b_abs_m2"))

    ax_b.set_xlim(-0.30, 0.48)
    ax_b.set_ylim(0.0, 0.102)
    ax_b.set_xticks([-0.2, 0.0, 0.2, 0.4])
    ax_b.set_yticks([0.00, 0.03, 0.06, 0.09])
    ax_b.tick_params(labelbottom=False)
    ax_b.set_ylabel(r"Sub-end $|m_2|$", fontweight="normal")
    ax_b.text(
        0.5, 1.045, r"$\bar{r} = 3.0\,a_0$",
        transform=ax_b.transAxes, ha="center", va="bottom",
        fontsize=FS_LABEL, fontweight="normal", color=INK,
    )

    # (d) Sub-end double occupancy d_2 & chain mean d_bar_0 vs delta + U=0 line at 0.25
    ax_d.axvline(0.0, color=LIGHT_GRAY, lw=0.5, ls="-", zorder=1)
    ax_d.axhline(0.25, color=SLATE, lw=LW_REF, ls=LS_REF, zorder=2)

    h_d2, = ax_d.plot(
        x_pos, df_pos["d_2"], label=r"$d_2$", zorder=4,
        **filled_marker_kw(VB_VERMILION, marker="o", ms=3.9, lw=LW_PRIMARY, ls=LS_SOLID),
    )
    h_dbar, = ax_d.plot(
        x_pos, df_pos["d_bar_0"], label=r"$\bar{d}_0$", zorder=3,
        **hollow_marker_kw(C_OCHRE, marker="s", ms=4.2, lw=LW_SECONDARY, ls=LS_SOLID),
    )
    ax_d.plot(
        x_neg, df_neg["d_2"], zorder=4,
        **filled_marker_kw(VB_VERMILION, marker="o", ms=3.9, lw=0.0, ls="none"),
    )
    ax_d.plot(
        x_neg, df_neg["d_bar_0"], zorder=5,
        **hollow_marker_kw(C_OCHRE, marker="s", ms=4.7, mfc="none", lw=0.0, ls="none"),
    )
    for xv, y1, y2 in zip(df_delta["delta_bohr"], df_delta["d_2"], df_delta["d_bar_0"]):
        marker_audit.append((ax_d, float(xv), float(y1), 2.8, "d_d2"))
        marker_audit.append((ax_d, float(xv), float(y2), 2.8, "d_dbar0"))
    # Also guard the y = 0.25 reference line against legend overlap in (d)
    for xv_guard in np.linspace(-0.25, 0.45, 9):
        marker_audit.append((ax_d, float(xv_guard), 0.25, 1.5, "d_U0_line"))

    ax_d.set_xlim(-0.30, 0.48)
    ax_d.set_ylim(0.0, 0.275)
    ax_d.set_xticks([-0.2, 0.0, 0.2, 0.4])
    ax_d.set_yticks([0.00, 0.08, 0.16, 0.24])
    ax_d.set_ylabel("Double occupancy", fontweight="normal")
    ax_d.set_xlabel(r"Dimerization, $\delta$ ($a_0$)", fontweight="normal")

    leg_d = ax_d.legend(
        handles=[h_d2, h_dbar],
        labels=[r"$d_2$", r"$\bar{d}_0$"],
        loc="upper right",
        bbox_to_anchor=(0.99, 0.86),
        ncol=2,
        frameon=False,
        fontsize=FS_LEGEND,
        handlelength=1.6,
        handletextpad=0.38,
        columnspacing=0.95,
    )
    for t in leg_d.get_texts():
        t.set_fontweight("normal")

    # ------------------------------------------------------------------
    # (c) & (e) 8-point compression scan at delta = +0.25 a_0 (2.4 -> 3.6 a_0)
    # ------------------------------------------------------------------
    x_r = df_rbar["r_bar_bohr"].to_numpy()

    ax_c.plot(
        x_r, df_rbar["abs_m_2"], zorder=4,
        **filled_marker_kw(C_NAVY, marker="o", ms=4.1, lw=LW_PRIMARY, ls=LS_SOLID),
    )
    for xv, yv in zip(x_r, df_rbar["abs_m_2"]):
        marker_audit.append((ax_c, float(xv), float(yv), 2.8, "c_abs_m2"))

    ax_c.set_xlim(2.34, 3.66)
    ax_c.set_ylim(0.0, 0.102)
    ax_c.set_xticks([2.4, 2.8, 3.2, 3.6])
    ax_c.set_xticks([2.6, 3.0, 3.4], minor=True)
    ax_c.set_yticks([0.00, 0.03, 0.06, 0.09])
    ax_c.tick_params(labelleft=False, labelbottom=False)
    ax_c.text(
        0.5, 1.045, r"$\delta = +0.25\,a_0$",
        transform=ax_c.transAxes, ha="center", va="bottom",
        fontsize=FS_LABEL, fontweight="normal", color=INK,
    )

    ax_e.axhline(0.25, color=SLATE, lw=LW_REF, ls=LS_REF, zorder=2)
    ax_e.text(
        3.61, 0.236, r"$U = 0$",
        fontsize=FS_ANNOT, fontweight="normal", color=INK,
        ha="right", va="top", zorder=5,
    )
    ax_e.plot(
        x_r, df_rbar["d_2"], zorder=4,
        **filled_marker_kw(VB_VERMILION, marker="o", ms=3.9, lw=LW_PRIMARY, ls=LS_SOLID),
    )
    ax_e.plot(
        x_r, df_rbar["d_bar_0"], zorder=3,
        **hollow_marker_kw(C_OCHRE, marker="s", ms=4.2, lw=LW_SECONDARY, ls=LS_SOLID),
    )
    for xv, y1, y2 in zip(x_r, df_rbar["d_2"], df_rbar["d_bar_0"]):
        marker_audit.append((ax_e, float(xv), float(y1), 2.8, "e_d2"))
        marker_audit.append((ax_e, float(xv), float(y2), 2.8, "e_dbar0"))
    # Guard y = 0.25 line against $U = 0$ text overlap in (e)
    for xv_guard in np.linspace(2.4, 3.6, 9):
        marker_audit.append((ax_e, float(xv_guard), 0.25, 1.2, "e_U0_line"))

    ax_e.set_xlim(2.34, 3.66)
    ax_e.set_ylim(0.0, 0.275)
    ax_e.set_xticks([2.4, 2.8, 3.2, 3.6])
    ax_e.set_xticks([2.6, 3.0, 3.4], minor=True)
    ax_e.set_yticks([0.00, 0.08, 0.16, 0.24])
    ax_e.tick_params(labelleft=False)
    ax_e.set_xlabel(r"Mean spacing, $\bar{r}$ ($a_0$)", fontweight="normal")

    peak_idx = int(df_delta["abs_m_2"].idxmax())
    df_ge015 = df_delta[df_delta["delta_bohr"] >= 0.15]
    highlights = {
        "data_dir": str(ddir),
        "panel_a_profiles": prof_highlights,
        "panel_b_delta_abs_m2": {
            "G4_neg025_isolated": float(df_delta.iloc[0]["abs_m_2"]),
            "D00_000": float(df_delta.iloc[1]["abs_m_2"]),
            "peak_delta_bohr": float(df_delta.loc[peak_idx, "delta_bohr"]),
            "peak_abs_m2": float(df_delta.loc[peak_idx, "abs_m_2"]),
            "G2_025": float(df_delta.loc[df_delta["geometry_id"] == "G2", "abs_m_2"].iloc[0]),
            "G6_045": float(df_delta.iloc[-1]["abs_m_2"]),
        },
        "panel_c_rbar_abs_m2": {
            "G3_2p4": float(df_rbar.iloc[0]["abs_m_2"]),
            "G5_2p7": float(df_rbar.loc[df_rbar["geometry_id"] == "G5", "abs_m_2"].iloc[0]),
            "G2_3p0": float(df_rbar.loc[df_rbar["geometry_id"] == "G2", "abs_m_2"].iloc[0]),
            "G1_3p6": float(df_rbar.iloc[-1]["abs_m_2"]),
        },
        "panel_d_delta_double_occ": {
            "d2_G4_neg025": float(df_delta.iloc[0]["d_2"]),
            "d2_D00_000": float(df_delta.iloc[1]["d_2"]),
            "d2_ge015_range": [float(df_ge015["d_2"].min()), float(df_ge015["d_2"].max())],
            "dbar0_range": [float(df_delta["d_bar_0"].min()), float(df_delta["d_bar_0"].max())],
            "U0_ref_line": 0.25,
        },
        "panel_e_rbar_double_occ": {
            "d2_2p4_to_3p6": [float(df_rbar.iloc[0]["d_2"]), float(df_rbar.iloc[-1]["d_2"])],
            "dbar0_2p4_to_3p6": [float(df_rbar.iloc[0]["d_bar_0"]), float(df_rbar.iloc[-1]["d_bar_0"])],
            "U0_ref_line": 0.25,
        },
    }
    return fig, marker_audit, highlights


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render PRB Figure 4 (fig4_magnetization_trends).")
    parser.add_argument(
        "--no-deploy",
        action="store_true",
        help="Write rendered PDF/PNG only to /tmp staging directory without deploying.",
    )
    args = parser.parse_args(argv)

    fig, marker_audit, highlights = build_fig4()
    min_pt, issues = audit_layout(fig, min_pt=7.2, marker_audit=marker_audit)
    print(f"[audit_layout] fig4 min_pt={min_pt:.2f}, issues={issues}")
    assert not issues, f"Layout audit failed for fig4: {issues}"
    assert min_pt >= 7.2, f"Font below 7.2 pt: {min_pt}"

    targets = [] if args.no_deploy else DEST_DIRS
    receipt = save_figure_safe(fig, TMP_OUT, targets, "fig4_magnetization_trends")
    plt.close(fig)
    print(json.dumps({"audit_min_pt": min_pt, "issues": issues, "receipt": receipt, "highlights": highlights}, indent=2))


if __name__ == "__main__":
    main()
