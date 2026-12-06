#!/usr/bin/env python3
"""Build PRB Figure 2: Dimerization/compression energy-scale scans and 400-state (C_NN, E_n - E_S) spectra."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np
import pandas as pd

from style_prb import (
    BG_WHITE,
    BLUE_TO_VERMILION_CMAP,
    C_NAVY,
    C_OCHRE,
    C_TEAL,
    DOUBLE_COL_MM,
    FS_ANNOT,
    FS_LABEL,
    FS_LEGEND,
    FS_TICK,
    INK,
    LIGHT_GRAY,
    LS_REF,
    LS_SOLID,
    LW_PRIMARY,
    LW_SECONDARY,
    MM,
    SLATE,
    SPINE_LW,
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


def build_fig2(data_dir: Path | None = None) -> tuple[plt.Figure, list, dict]:
    configure_prb_style()
    ddir = data_dir if data_dir is not None else resolve_data_dir()

    df_delta = pd.read_csv(ddir / "scan_delta_11pt.csv").sort_values(
        "delta_bohr", ascending=True
    ).reset_index(drop=True)
    df_rbar = pd.read_csv(ddir / "scan_rbar_8pt.csv").sort_values(
        "r_bar_bohr", ascending=True
    ).reset_index(drop=True)
    df_g1 = pd.read_csv(ddir / "descriptors_400" / "G1_descriptors_400.csv")
    df_g3 = pd.read_csv(ddir / "descriptors_400" / "G3_descriptors_400.csv")

    fig_w_mm = DOUBLE_COL_MM  # 178.0 mm
    fig_h_mm = 129.0
    fig = plt.figure(figsize=(fig_w_mm * MM, fig_h_mm * MM), facecolor=BG_WHITE)

    left_1, left_2 = 15.0, 89.5
    w_panel = 68.0
    top_1, top_2 = 13.2, 74.2
    h_panel = 42.8

    ax_a = axes_mm(fig, left_1, top_1, w_panel, h_panel, fig_w_mm, fig_h_mm)
    ax_b = axes_mm(fig, left_2, top_1, w_panel, h_panel, fig_w_mm, fig_h_mm)
    ax_c = axes_mm(fig, left_1, top_2, w_panel, h_panel, fig_w_mm, fig_h_mm)
    ax_d = axes_mm(fig, left_2, top_2, w_panel, h_panel, fig_w_mm, fig_h_mm)
    ax_cbar = axes_mm(fig, 160.2, top_2, 2.6, h_panel, fig_w_mm, fig_h_mm)

    for ax in (ax_a, ax_b, ax_c, ax_d):
        despine(ax)

    # Panel labels (ONLY bold text in figure)
    add_panel_label_prb(fig, "a", left_1, 8.0, fig_w_mm, fig_h_mm)
    add_panel_label_prb(fig, "b", left_2, 8.0, fig_w_mm, fig_h_mm)
    add_panel_label_prb(fig, "c", left_1, 69.0, fig_w_mm, fig_h_mm)
    add_panel_label_prb(fig, "d", left_2, 69.0, fig_w_mm, fig_h_mm)

    marker_audit: list[tuple] = []

    # ------------------------------------------------------------------
    # (a) 11-point dimerization scan at r_bar = 3.0 a_0:
    #     10 delta >= 0 points connected smoothly; G4 (delta = -0.25 a_0) isolated!
    # ------------------------------------------------------------------
    ax_a.axvline(0.0, color=SLATE, lw=0.60, ls=":", alpha=0.55, zorder=1)

    df_neg = df_delta[df_delta["delta_bohr"] < 0.0]
    df_pos = df_delta[df_delta["delta_bohr"] >= 0.0]

    x_pos = df_pos["delta_bohr"].to_numpy()
    h_dst, = ax_a.plot(
        x_pos, df_pos["Delta_ST_ev"],
        label=r"$\Delta_{\mathrm{ST}}$", zorder=4,
        **filled_marker_kw(C_NAVY, marker="o", ms=4.4, lw=LW_PRIMARY, ls=LS_SOLID),
    )
    h_e5, = ax_a.plot(
        x_pos, df_pos["E5_minus_ET_ev"],
        label=r"$E_5 - E_T$", zorder=4,
        **filled_marker_kw(VB_VERMILION, marker="s", ms=4.2, lw=LW_PRIMARY, ls=LS_SOLID),
    )
    h_hd, = ax_a.plot(
        x_pos, df_pos["first_high_double_ev"],
        label=r"High-$\bar{d}$ onset", zorder=3,
        **hollow_marker_kw(C_TEAL, marker="^", ms=4.6, lw=LW_SECONDARY, ls=LS_SOLID),
    )
    h_ip, = ax_a.plot(
        x_pos, df_pos["ip_cas_ev"],
        color=SLATE, lw=LW_SECONDARY, ls=LS_REF, label=r"$I_{\mathrm{CAS}}$", zorder=2,
    )

    # Isolated G4 (delta = -0.25 a_0) markers without bridging across [-0.25, 0)
    x_neg = df_neg["delta_bohr"].to_numpy()
    ax_a.plot(
        x_neg, df_neg["Delta_ST_ev"], zorder=4,
        **filled_marker_kw(C_NAVY, marker="o", ms=4.4, lw=0.0, ls="none"),
    )
    ax_a.plot(
        x_neg, df_neg["E5_minus_ET_ev"], zorder=4,
        **filled_marker_kw(VB_VERMILION, marker="s", ms=4.2, lw=0.0, ls="none"),
    )
    ax_a.plot(
        x_neg, df_neg["first_high_double_ev"], zorder=3,
        **hollow_marker_kw(C_TEAL, marker="^", ms=4.6, lw=0.0, ls="none"),
    )
    for xv_n, ip_n in zip(x_neg, df_neg["ip_cas_ev"]):
        ax_a.plot(
            [float(xv_n) - 0.014, float(xv_n) + 0.014], [float(ip_n), float(ip_n)],
            color=SLATE, lw=LW_SECONDARY, ls=LS_SOLID, zorder=2,
        )
        ax_a.plot(
            [float(xv_n)], [float(ip_n)],
            marker="o", ms=3.3, mfc=SLATE, mec="white", mew=0.45, ls="none", zorder=3,
        )

    for xv, y1, y2, y3, y4 in zip(
        df_delta["delta_bohr"],
        df_delta["Delta_ST_ev"],
        df_delta["E5_minus_ET_ev"],
        df_delta["first_high_double_ev"],
        df_delta["ip_cas_ev"],
    ):
        marker_audit.append((ax_a, float(xv), float(y1), 3.0, "a_Delta_ST"))
        marker_audit.append((ax_a, float(xv), float(y2), 3.0, "a_E5_ET"))
        marker_audit.append((ax_a, float(xv), float(y3), 3.0, "a_high_d"))
        marker_audit.append((ax_a, float(xv), float(y4), 2.5, "a_ip_cas"))

    ax_a.set_yscale("log")
    ax_a.set_xlim(-0.30, 0.48)
    ax_a.set_ylim(0.0065, 34.0)
    ax_a.set_xticks([-0.2, 0.0, 0.2, 0.4])
    ax_a.yaxis.set_major_locator(LogLocator(base=10.0, numticks=6))
    ax_a.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
    ax_a.yaxis.set_minor_formatter(NullFormatter())
    ax_a.set_xlabel(r"Dimerization, $\delta$ ($a_0$)", fontweight="normal")
    ax_a.set_ylabel("Energy scale (eV)", fontweight="normal")
    ax_a.text(
        0.5, 1.035, r"$\bar{r} = 3.0\,a_0$",
        transform=ax_a.transAxes, ha="center", va="bottom",
        fontsize=FS_LABEL, fontweight="normal", color=INK,
    )

    # ------------------------------------------------------------------
    # (b) 8-point compression scan at delta = +0.25 a_0 (2.4 -> 3.6 a_0)
    # ------------------------------------------------------------------
    x_r = df_rbar["r_bar_bohr"].to_numpy()
    ax_b.plot(
        x_r, df_rbar["Delta_ST_ev"], zorder=4,
        **filled_marker_kw(C_NAVY, marker="o", ms=4.4, lw=LW_PRIMARY, ls=LS_SOLID),
    )
    ax_b.plot(
        x_r, df_rbar["E5_minus_ET_ev"], zorder=4,
        **filled_marker_kw(VB_VERMILION, marker="s", ms=4.2, lw=LW_PRIMARY, ls=LS_SOLID),
    )
    ax_b.plot(
        x_r, df_rbar["first_high_double_ev"], zorder=3,
        **hollow_marker_kw(C_TEAL, marker="^", ms=4.6, lw=LW_SECONDARY, ls=LS_SOLID),
    )
    h_s4, = ax_b.plot(
        x_r, df_rbar["S4_exact_ev"],
        label=r"$S = 4$ state", zorder=5,
        **hollow_marker_kw(C_OCHRE, marker="D", ms=4.1, lw=LW_SECONDARY, ls=LS_SOLID),
    )
    ax_b.plot(
        x_r, df_rbar["ip_cas_ev"],
        color=SLATE, lw=LW_SECONDARY, ls=LS_REF, zorder=2,
    )

    for xv, y1, y2, y3, y4 in zip(
        x_r, df_rbar["Delta_ST_ev"], df_rbar["E5_minus_ET_ev"],
        df_rbar["first_high_double_ev"], df_rbar["S4_exact_ev"]
    ):
        marker_audit.append((ax_b, float(xv), float(y1), 3.0, "b_Delta_ST"))
        marker_audit.append((ax_b, float(xv), float(y2), 3.0, "b_E5_ET"))
        marker_audit.append((ax_b, float(xv), float(y3), 3.0, "b_high_d"))
        marker_audit.append((ax_b, float(xv), float(y4), 3.0, "b_S4"))

    ax_b.set_yscale("log")
    ax_b.set_xlim(2.34, 3.66)
    ax_b.set_ylim(0.0065, 34.0)
    ax_b.set_xticks([2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6])
    ax_b.yaxis.set_major_locator(LogLocator(base=10.0, numticks=6))
    ax_b.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
    ax_b.yaxis.set_minor_formatter(NullFormatter())
    ax_b.tick_params(labelleft=False)
    ax_b.set_xlabel(r"Mean spacing, $\bar{r}$ ($a_0$)", fontweight="normal")
    ax_b.text(
        0.5, 1.035, r"$\delta = +0.25\,a_0$",
        transform=ax_b.transAxes, ha="center", va="bottom",
        fontsize=FS_LABEL, fontweight="normal", color=INK,
    )

    # Shared frameless 5-column top legend across (a)-(b), attached to ax_a for audit_layout
    leg_x_center = (left_1 + left_2 + w_panel) * 0.5 / fig_w_mm
    leg_y_center = 1.0 - 3.6 / fig_h_mm
    leg = ax_a.legend(
        handles=[h_dst, h_e5, h_hd, h_s4, h_ip],
        labels=[
            r"$\Delta_{\mathrm{ST}}$",
            r"$E_5 - E_T$",
            r"High-$\bar{d}$ onset",
            r"$S = 4$ state",
            r"$I_{\mathrm{CAS}}$",
        ],
        loc="center",
        bbox_to_anchor=(leg_x_center, leg_y_center),
        bbox_transform=fig.transFigure,
        ncol=5,
        frameon=False,
        fontsize=FS_LEGEND,
        handlelength=1.9,
        handletextpad=0.45,
        columnspacing=1.35,
    )
    for t in leg.get_texts():
        t.set_fontweight("normal")

    # ------------------------------------------------------------------
    # (c) & (d) 400-state (C_NN, E_n - E_S) spectra at G1 (3.6 a_0) and G3 (2.4 a_0)
    # ------------------------------------------------------------------
    norm = Normalize(vmin=0.0, vmax=0.25)
    ip_g1 = float(df_rbar.loc[df_rbar["geometry_id"] == "G1", "ip_cas_ev"].iloc[0])
    ip_g3 = float(df_rbar.loc[df_rbar["geometry_id"] == "G3", "ip_cas_ev"].iloc[0])
    e_cutoff = 12.60
    vis_counts: dict[str, int] = {}

    for ax_sp, df_sp, ip_val, header_str, ptag in (
        (ax_c, df_g1, ip_g1, r"$\bar{r} = 3.6\,a_0,\ \delta = +0.25\,a_0$", "c"),
        (ax_d, df_g3, ip_g3, r"$\bar{r} = 2.4\,a_0,\ \delta = +0.25\,a_0$", "d"),
    ):
        ax_sp.axhline(ip_val, color=SLATE, lw=LW_SECONDARY, ls=LS_REF, zorder=2)
        ax_sp.text(
            -2.48, ip_val + 0.22, r"$I_{\mathrm{CAS}}$",
            fontsize=FS_ANNOT, fontweight="normal", color=INK,
            ha="left", va="bottom", zorder=6,
        )

        # Filter to window <= 12.60 eV so no circle is sliced in half at the despined top edge y=12.8
        vis_df = df_sp[df_sp["energy_rel_ev"] <= e_cutoff]
        vis_counts[ptag] = int(len(vis_df))
        hi = vis_df[vis_df["cas_root"] >= 2]
        lo = vis_df[vis_df["cas_root"] < 2]

        ax_sp.scatter(
            hi["neighbor_spin_total"], hi["energy_rel_ev"],
            c=hi["double_per_site"], cmap=BLUE_TO_VERMILION_CMAP, norm=norm,
            s=13, alpha=0.92, edgecolors="#2B3440", linewidths=0.22,
            rasterized=False, zorder=3,
        )
        ax_sp.scatter(
            lo["neighbor_spin_total"], lo["energy_rel_ev"],
            c=lo["double_per_site"], cmap=BLUE_TO_VERMILION_CMAP, norm=norm,
            s=22, alpha=1.0, edgecolors=INK, linewidths=0.72,
            rasterized=False, zorder=5,
        )

        for _, row in vis_df.iterrows():
            r_pt = 2.7 if row["cas_root"] < 2 else 2.1
            root_id = int(row["cas_root"])
            marker_audit.append(
                (ax_sp, float(row["neighbor_spin_total"]), float(row["energy_rel_ev"]), r_pt, f"{ptag}_root{root_id}")
            )

        ax_sp.set_xlim(-2.60, 1.95)
        ax_sp.set_ylim(-0.45, 12.8)
        ax_sp.set_xticks([-2, -1, 0, 1])
        ax_sp.set_yticks([0, 2, 4, 6, 8, 10, 12])
        ax_sp.set_xlabel(r"Spin correlation, $C_{\mathrm{NN}}$", fontweight="normal")
        ax_sp.text(
            0.5, 1.035, header_str,
            transform=ax_sp.transAxes, ha="center", va="bottom",
            fontsize=FS_LABEL, fontweight="normal", color=INK,
        )

    ax_c.set_ylabel(r"Excitation energy, $E_n - E_S$ (eV)", fontweight="normal")
    ax_d.tick_params(labelleft=False)

    # Dedicated narrow vertical colorbar axis
    sm = ScalarMappable(norm=norm, cmap=BLUE_TO_VERMILION_CMAP)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=ax_cbar, orientation="vertical")
    cb.set_ticks([0.00, 0.08, 0.16, 0.24])
    cb.set_ticklabels(["0.00", "0.08", "0.16", "0.24"])
    cb.set_label(r"Double occupancy, $\bar{d}$", fontsize=FS_LABEL, fontweight="normal", color=INK, labelpad=3.0)
    cb.outline.set_visible(True)
    cb.outline.set_linewidth(SPINE_LW)
    cb.outline.set_edgecolor(INK)
    ax_cbar.tick_params(labelsize=FS_TICK, width=SPINE_LW, length=2.6, direction="out", colors=INK)

    highlights = {
        "data_dir": str(ddir),
        "panel_a": {
            "delta_isolated_neg_bohr": float(x_neg[0]),
            "delta_connected_pos_range_bohr": [float(x_pos.min()), float(x_pos.max())],
            "G4_neg025_Delta_ST_ev": float(df_delta.iloc[0]["Delta_ST_ev"]),
            "G4_neg025_E5_minus_ET_ev": float(df_delta.iloc[0]["E5_minus_ET_ev"]),
            "G4_neg025_high_d_ev": float(df_delta.iloc[0]["first_high_double_ev"]),
            "G4_neg025_ip_cas_ev": float(df_delta.iloc[0]["ip_cas_ev"]),
            "D00_000_Delta_ST_ev": float(df_delta.iloc[1]["Delta_ST_ev"]),
            "G6_045_Delta_ST_ev": float(df_delta.iloc[-1]["Delta_ST_ev"]),
            "G6_045_E5_minus_ET_ev": float(df_delta.iloc[-1]["E5_minus_ET_ev"]),
            "high_d_onset_range_ev": [float(df_delta["first_high_double_ev"].min()), float(df_delta["first_high_double_ev"].max())],
            "ip_cas_range_ev": [float(df_delta["ip_cas_ev"].min()), float(df_delta["ip_cas_ev"].max())],
        },
        "panel_b": {
            "rbar_range_bohr": [float(x_r.min()), float(x_r.max())],
            "Delta_ST_3p6_to_2p4_ev": [float(df_rbar.iloc[-1]["Delta_ST_ev"]), float(df_rbar.iloc[0]["Delta_ST_ev"])],
            "E5_ET_3p6_to_2p4_ev": [float(df_rbar.iloc[-1]["E5_minus_ET_ev"]), float(df_rbar.iloc[0]["E5_minus_ET_ev"])],
            "S4_3p6_to_2p4_ev": [float(df_rbar.iloc[-1]["S4_exact_ev"]), float(df_rbar.iloc[0]["S4_exact_ev"])],
            "high_d_3p6_to_2p4_ev": [float(df_rbar.iloc[-1]["first_high_double_ev"]), float(df_rbar.iloc[0]["first_high_double_ev"])],
            "ip_cas_3p6_to_2p4_ev": [float(df_rbar.iloc[-1]["ip_cas_ev"]), float(df_rbar.iloc[0]["ip_cas_ev"])],
        },
        "panel_c_G1": {
            "ip_cas_ev": ip_g1,
            "root0_C_NN": float(df_g1.iloc[0]["neighbor_spin_total"]),
            "root1_E_ev": float(df_g1.iloc[1]["energy_rel_ev"]),
            "root2_E_ev": float(df_g1.iloc[2]["energy_rel_ev"]),
            "root0_dbar": float(df_g1.iloc[0]["double_per_site"]),
            "plotted_roots_le_12p60": vis_counts["c"],
        },
        "panel_d_G3": {
            "ip_cas_ev": ip_g3,
            "root0_C_NN": float(df_g3.iloc[0]["neighbor_spin_total"]),
            "root1_E_ev": float(df_g3.iloc[1]["energy_rel_ev"]),
            "root2_E_ev": float(df_g3.iloc[2]["energy_rel_ev"]),
            "root0_dbar": float(df_g3.iloc[0]["double_per_site"]),
            "plotted_roots_le_12p60": vis_counts["d"],
        },
    }
    return fig, marker_audit, highlights


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render PRB Figure 2 (fig2_spectrum_scans).")
    parser.add_argument(
        "--no-deploy",
        action="store_true",
        help="Write rendered PDF/PNG only to /tmp staging directory without deploying.",
    )
    args = parser.parse_args(argv)

    fig, marker_audit, highlights = build_fig2()
    min_pt, issues = audit_layout(fig, min_pt=7.2, marker_audit=marker_audit)
    print(f"[audit_layout] fig2 min_pt={min_pt:.2f}, issues={issues}")
    assert not issues, f"Layout audit failed for fig2: {issues}"
    assert min_pt >= 7.2, f"Font below 7.2 pt: {min_pt}"

    targets = [] if args.no_deploy else DEST_DIRS
    receipt = save_figure_safe(fig, TMP_OUT, targets, "fig2_spectrum_scans")
    plt.close(fig)
    print(json.dumps({"audit_min_pt": min_pt, "issues": issues, "receipt": receipt, "highlights": highlights}, indent=2))


if __name__ == "__main__":
    main()
