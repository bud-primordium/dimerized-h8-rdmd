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
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from style_prb import (
    CB_BLUE,
    CB_PALE,
    C_NAVY,
    C_TEAL,
    DOUBLE_COL_IN,
    DOUBLE_COL_MM,
    FS_BASE,
    INK,
    LIGHT_GRAY,
    LS_DASHED,
    LS_DOTTED,
    LS_REF,
    LS_SOLID,
    LW_PRIMARY,
    LW_THEORY,
    MM,
    MUTED,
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


DATA_DIR = resolve_data_dir()


def chain_positions_bohr(r_bar: float, delta: float) -> tuple[np.ndarray, float, float]:
    """Exact 8-site H8 positions for parameterized (r_bar, delta)."""
    r_a = r_bar + (6.0 / 7.0) * delta
    r_b = r_bar - (8.0 / 7.0) * delta
    bonds = [r_a if (b % 2 == 0) else r_b for b in range(7)]
    pos = np.concatenate(([0.0], np.cumsum(bonds)))
    return pos, r_a, r_b


def draw_singlet_capsule(ax: plt.Axes, x1: float, x2: float, y: float, half_h: float = 2.05, pad_x: float = 2.25) -> None:
    cap = FancyBboxPatch(
        (x1 - pad_x, y - half_h),
        (x2 - x1) + 2.0 * pad_x,
        2.0 * half_h,
        boxstyle=f"round,pad=0.0,rounding_size={half_h}",
        facecolor=CB_PALE,
        edgecolor=CB_BLUE,
        linewidth=0.80,
        zorder=2,
    )
    ax.add_patch(cap)
    ax.plot([x1, x2], [y, y], color=CB_BLUE, lw=1.70, solid_capstyle="round", zorder=3)


def draw_dim_tick(ax: plt.Axes, x1: float, x2: float, y_line: float, label: str) -> None:
    tick_h = 0.72
    ax.plot([x1, x1], [y_line - tick_h, y_line + tick_h], color=INK, lw=0.55, zorder=4)
    ax.plot([x2, x2], [y_line - tick_h, y_line + tick_h], color=INK, lw=0.55, zorder=4)
    ax.plot([x1, x2], [y_line, y_line], color=INK, lw=0.55, zorder=4)
    ax.text(
        0.5 * (x1 + x2),
        y_line + 0.55,
        label,
        fontsize=FS_BASE,
        fontweight="normal",
        color=INK,
        ha="center",
        va="bottom",
    )


def draw_panel_a(ax: plt.Axes, w_mm: float, h_mm: float) -> None:
    ax.set_xlim(0.0, w_mm)
    ax.set_ylim(0.0, h_mm)
    ax.axis("off")

    # True physical proportions at fixed r_bar = 3.0 a0, delta = -/+ 0.45 a0 (L = 21.0 a0 for both)
    pos_neg_bohr, _, _ = chain_positions_bohr(3.0, -0.45)
    pos_pos_bohr, _, _ = chain_positions_bohr(3.0, +0.45)

    x_left = 22.5
    chain_span_mm = 138.0
    scale = chain_span_mm / 21.0
    x_neg = x_left + pos_neg_bohr * scale
    x_pos = x_left + pos_pos_bohr * scale

    y_up = 25.0
    y_lo = 10.2
    r_node = 1.10

    # Left pure math labels
    ax.text(2.5, y_up, r"$\delta < 0$", fontsize=8.5, fontweight="normal", color=INK, ha="left", va="center")
    ax.text(2.5, y_lo, r"$\delta > 0$", fontsize=8.5, fontweight="normal", color=INK, ha="left", va="center")

    # Upper chain (delta < 0): 4 odd-bond singlets (1,2),(3,4),(5,6),(7,8) + 3 weak even bonds
    for i in (1, 3, 5):
        ax.plot([x_neg[i], x_neg[i + 1]], [y_up, y_up], color=SLATE, lw=0.95, ls=LS_DASHED, zorder=1)
    for i in (0, 2, 4, 6):
        draw_singlet_capsule(ax, x_neg[i], x_neg[i + 1], y_up)
    for x in x_neg:
        ax.add_patch(Circle((x, y_up), radius=r_node, facecolor=CB_BLUE, edgecolor="white", linewidth=0.55, zorder=5))

    # Lower chain (delta > 0): 3 interior even-bond singlets (2,3),(4,5),(6,7) + weak odd bonds
    for i in (0, 2, 4, 6):
        ax.plot([x_pos[i], x_pos[i + 1]], [y_lo, y_lo], color=SLATE, lw=0.95, ls=LS_DASHED, zorder=1)
    for i in (1, 3, 5):
        draw_singlet_capsule(ax, x_pos[i], x_pos[i + 1], y_lo)
    for idx, x in enumerate(x_pos):
        is_end = idx in (0, 7)
        c_fill = VB_VERMILION if is_end else CB_BLUE
        ax.add_patch(Circle((x, y_lo), radius=r_node, facecolor=c_fill, edgecolor="white", linewidth=0.55, zorder=6))

    # Crisp UPWARD vertical spin arrows at BOTH end sites 1 and 8 (matching M_S = +1 triplet in (b))
    arr_bot = y_lo - 3.65
    arr_top = y_lo + 3.95
    for end_idx in (0, 7):
        ax.add_patch(
            FancyArrowPatch(
                (x_pos[end_idx], arr_bot),
                (x_pos[end_idx], arr_top),
                arrowstyle="-|>,head_length=3.1,head_width=1.85",
                color=VB_VERMILION,
                lw=1.30,
                zorder=5,
            )
        )

    # Dimension ticks/labels r_A (bond 1-2) and r_B (bond 2-3) cleanly over the lower delta > 0 chain
    draw_dim_tick(ax, x_pos[0], x_pos[1], y_lo + 5.55, r"$r_A$")
    draw_dim_tick(ax, x_pos[1], x_pos[2], y_lo + 5.55, r"$r_B$")

    # Site indices 1 ... 8 cleanly underneath the lower delta > 0 chain
    for idx, x in enumerate(x_pos, start=1):
        ax.text(x, 2.2, f"{idx}", fontsize=7.8, fontweight="normal", color=INK, ha="center", va="center")


def build_fig1(data_dir: Path = DATA_DIR) -> tuple[plt.Figure, list, list, dict]:
    chosen = configure_prb_style("/tmp/dimerized_h8_mplconfig")
    plt.rcParams["mathtext.cal"] = f"{chosen}:italic"
    plt.rcParams["mathtext.tt"] = chosen

    fig_w_mm = DOUBLE_COL_MM
    fig_h_mm = 94.0
    fig = plt.figure(figsize=(DOUBLE_COL_IN, fig_h_mm * MM), dpi=350)

    # Top row (a) compact schematic (~18% tighter vertically)
    add_panel_label_prb(fig, "a", 1.2, 1.5, fig_w_mm, fig_h_mm)
    w_a, h_a = 168.0, 29.8
    ax_a = axes_mm(fig, 5.5, 1.6, w_a, h_a, fig_w_mm, fig_h_mm)
    draw_panel_a(ax_a, w_a, h_a)

    # Bottom row (b) -> (c) -> (d): aligned top and bottom spines!
    row2_top = 38.5
    row2_h = 43.5
    tag_top = 34.0

    add_panel_label_prb(fig, "b", 1.2, tag_top, fig_w_mm, fig_h_mm)
    add_panel_label_prb(fig, "c", 54.6, tag_top, fig_w_mm, fig_h_mm)
    add_panel_label_prb(fig, "d", 122.6, tag_top, fig_w_mm, fig_h_mm)

    ax_b = axes_mm(fig, 13.4, row2_top, 38.0, row2_h, fig_w_mm, fig_h_mm)
    ax_c = axes_mm(fig, 67.6, row2_top, 38.0, row2_h, fig_w_mm, fig_h_mm)
    ax_d = axes_mm(fig, 136.8, row2_top, 38.7, row2_h, fig_w_mm, fig_h_mm)

    marker_audit: list = []
    highlights: dict = {}

    # ------------------------------------------------------------------
    # Panel (b): Site magnetization m_j in SSH vs Heisenberg limits
    # ------------------------------------------------------------------
    despine(ax_b)
    df_prof = pd.read_csv(data_dir / "analytical_limits/fig1_ssh_vs_heisenberg_profiles.csv")
    sites = df_prof["site"].to_numpy()
    m_ssh = df_prof["m_ssh_tA_over_tB_0p5"].to_numpy()
    m_heis = df_prof["m_heisenberg_JA_over_JB_0p25"].to_numpy()

    ax_b.axhline(0.0, color=MUTED, lw=0.50, ls=LS_SOLID, zorder=1)
    ax_b.plot(sites, m_ssh, **hollow_marker_kw(C_TEAL, marker="o", ms=4.35), label="SSH", zorder=3)
    ax_b.plot(sites, m_heis, **filled_marker_kw(C_NAVY, marker="o", ms=4.35), label="Heisenberg", zorder=4)

    ax_b.set_xlim(0.6, 8.4)
    ax_b.set_ylim(-0.11, 0.54)
    ax_b.set_xticks([1, 2, 3, 4, 5, 6, 7, 8])
    ax_b.set_yticks([-0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax_b.set_xlabel(r"Site, $j$", fontweight="normal")
    ax_b.set_ylabel(r"Site magnetization, $m_j$", fontweight="normal")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), handlelength=1.85, borderaxespad=0.25)

    for j, ys, yh in zip(sites, m_ssh, m_heis):
        marker_audit.append((ax_b, float(j), float(ys), 3.0, f"b:ssh_{j}"))
        marker_audit.append((ax_b, float(j), float(yh), 3.0, f"b:heis_{j}"))

    highlights["panel_b"] = {
        "ssh_m1_m2_m3_m4": [float(x) for x in m_ssh[:4]],
        "heis_m1_m2_m3_m4": [float(x) for x in m_heis[:4]],
    }

    # ------------------------------------------------------------------
    # Panel (c): Exact 8-site alternating Heisenberg vs J_A / J_B
    # ------------------------------------------------------------------
    despine(ax_c, top=True, right=True)
    df_h = pd.read_csv(data_dir / "analytical_limits/heisenberg_8site_continuous_curve.csv").sort_values("x_JA_over_JB")
    sub_h = df_h[(df_h["x_JA_over_JB"] >= 0.048) & (df_h["x_JA_over_JB"] <= 1.06)].copy()
    x_h = sub_h["x_JA_over_JB"].to_numpy()
    m2_h = sub_h["abs_m_2"].to_numpy()
    r_h = sub_h["R_gap_ratio"].to_numpy()

    idx_pk = df_h["abs_m_2"].idxmax()
    x_pk = float(df_h.loc[idx_pk, "x_JA_over_JB"])
    m2_pk = float(df_h.loc[idx_pk, "abs_m_2"])
    r_pk = float(df_h.loc[idx_pk, "R_gap_ratio"])

    ax_c.axvline(x_pk, color=LIGHT_GRAY, lw=0.60, ls=LS_DOTTED, zorder=1)

    x_pert = np.linspace(0.05, 0.45, 100)
    (ln_m2,) = ax_c.plot(x_h, m2_h, color=C_NAVY, lw=LW_THEORY, ls=LS_SOLID, label=r"$|m_2|$", zorder=3)
    (ln_pert,) = ax_c.plot(x_pert, 0.25 * x_pert, color=MUTED, lw=0.95, ls=(0, (2.2, 2.0)), label=r"$J_A / (4 J_B)$", zorder=5)

    ax_c.set_xlim(0.05, 1.05)
    ax_c.set_ylim(0.0, 0.145)
    ax_c.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_yticks([0.00, 0.04, 0.08, 0.12])
    ax_c.set_xlabel(r"$J_A / J_B$", fontweight="normal")
    ax_c.set_ylabel(r"Sub-end $|m_2|$", color=C_NAVY, fontweight="normal")
    ax_c.tick_params(axis="y", colors=C_NAVY)
    ax_c.spines["left"].set_color(C_NAVY)

    ax_cr = ax_c.twinx()
    ax_cr.spines["top"].set_visible(False)
    ax_cr.spines["left"].set_visible(False)
    ax_cr.spines["bottom"].set_visible(False)
    ax_cr.spines["right"].set_visible(True)
    ax_cr.spines["right"].set_linewidth(SPINE_LW)
    ax_cr.spines["right"].set_color(VB_VERMILION)
    ax_cr.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False, labeltop=False)

    (ln_r,) = ax_cr.plot(x_h, r_h, color=VB_VERMILION, lw=LW_PRIMARY, ls=LS_REF, label=r"$R$", zorder=4)
    # Anchor R = 4.71 right at the vertical hairline J_A / J_B = 0.6991
    ax_cr.plot(
        [x_pk], [r_pk],
        marker="o", ms=4.0, mfc=VB_VERMILION, mec="white", mew=0.55, ls="none", zorder=6,
    )
    ax_cr.set_yscale("log")
    ax_cr.set_ylim(0.6, 2.5e6)
    ax_cr.yaxis.set_major_locator(mticker.LogLocator(base=10.0, subs=(1.0,), numticks=10))
    ax_cr.set_yticks([1e0, 1e2, 1e4, 1e6])
    ax_cr.yaxis.set_minor_locator(mticker.NullLocator())
    ax_cr.set_ylabel(r"Gap ratio, $R$", color=VB_VERMILION, fontweight="normal")
    ax_cr.tick_params(axis="y", colors=VB_VERMILION)

    ax_c.legend(
        [ln_m2, ln_pert, ln_r],
        [r"$|m_2|$", r"$J_A / (4 J_B)$", r"$R$"],
        loc="center right",
        bbox_to_anchor=(0.99, 0.47),
        handlelength=1.85,
        labelspacing=0.28,
        borderaxespad=0.2,
    )

    highlights["panel_c"] = {
        "x_peak": x_pk,
        "abs_m2_peak": m2_pk,
        "R_at_peak_anchored": r_pk,
        "R_at_x005": float(np.interp(0.05, x_h, r_h)),
        "R_at_x100": float(df_h.loc[(df_h["x_JA_over_JB"] - 1.0).abs().idxmin(), "R_gap_ratio"]),
    }

    # ------------------------------------------------------------------
    # Panel (d): 18-Geometry Reference Parameter Plane
    # ------------------------------------------------------------------
    despine(ax_d)
    df18 = pd.read_csv(data_dir / "all18_pre_fitting_master.csv")
    df_rbar = df18[df18["in_rbar_scan_8"]].sort_values("r_bar_bohr", ascending=False)
    df_delta_pos = df18[df18["in_delta_scan_11"] & (df18["delta_bohr"] >= 0.0)].sort_values("delta_bohr")
    g4_row = df18[df18["geometry_id"] == "G4"].iloc[0]
    g2_row = df18[df18["geometry_id"] == "G2"].iloc[0]

    # Subtle vertical hairline at t_A^ref / t_B^ref = 1.0 separating dimerization signs
    ax_d.axvline(1.0, color=LIGHT_GRAY, lw=0.55, ls=LS_DOTTED, zorder=1)

    # 10-point delta >= 0 scan (connected open squares)
    ax_d.plot(
        df_delta_pos["t_A_over_t_B_ref"],
        df_delta_pos["ratio_4tB_over_U_minus_VB"],
        **hollow_marker_kw(VB_VERMILION, marker="s", ms=3.55, mew=0.90),
        label=r"$\delta$ scan",
        zorder=3,
    )
    # Isolated short-end G4 control (delta = -0.25 a0) with NO connecting line across delta < 0
    ax_d.plot(
        [g4_row["t_A_over_t_B_ref"]],
        [g4_row["ratio_4tB_over_U_minus_VB"]],
        marker="s",
        ms=4.1,
        mfc="white",
        mec=VB_VERMILION,
        mew=1.0,
        ls="none",
        zorder=4,
    )
    ax_d.text(
        float(g4_row["t_A_over_t_B_ref"]) - 0.038,
        float(g4_row["ratio_4tB_over_U_minus_VB"]),
        r"$\delta = -0.25\,a_0$",
        fontsize=FS_BASE,
        color=INK,
        ha="right",
        va="center",
        zorder=5,
    )
    # 8-point r_bar compression scan (connected filled circles)
    ax_d.plot(
        df_rbar["t_A_over_t_B_ref"],
        df_rbar["ratio_4tB_over_U_minus_VB"],
        **filled_marker_kw(C_NAVY, marker="o", ms=4.05),
        label=r"$\bar{r}$ scan",
        zorder=5,
    )
    # Frame shared anchor G2 cleanly with transparent-face square around navy circle
    ax_d.plot(
        [g2_row["t_A_over_t_B_ref"]],
        [g2_row["ratio_4tB_over_U_minus_VB"]],
        marker="s",
        ms=5.1,
        mfc="none",
        mec=VB_VERMILION,
        mew=0.95,
        ls="none",
        zorder=6,
    )

    handles_d, labels_d = ax_d.get_legend_handles_labels()
    ax_d.legend([handles_d[1], handles_d[0]], [labels_d[1], labels_d[0]], loc="upper right", handlelength=1.85, borderaxespad=0.3)

    ax_d.set_xlim(0.52, 1.36)
    ax_d.set_ylim(0.80, 3.32)
    ax_d.set_xticks([0.6, 0.8, 1.0, 1.2])
    ax_d.set_yticks([1.0, 1.5, 2.0, 2.5, 3.0])
    ax_d.set_xlabel(r"Hopping ratio, $t_A^{\mathrm{ref}}/t_B^{\mathrm{ref}}$", fontweight="normal")
    ax_d.set_ylabel(r"$4t_B^{\mathrm{ref}}/(U^{\mathrm{bare}} - V_B^{\mathrm{bare}})$", fontweight="normal")

    for _, row in df18.iterrows():
        gid = row["geometry_id"]
        marker_audit.append(
            (ax_d, float(row["t_A_over_t_B_ref"]), float(row["ratio_4tB_over_U_minus_VB"]), 2.8, f"d:{gid}")
        )

    highlights["panel_d"] = {
        "n_geometries": int(len(df18)),
        "rbar_scan_8pt": {
            "x_min_max": [float(df_rbar["t_A_over_t_B_ref"].min()), float(df_rbar["t_A_over_t_B_ref"].max())],
            "y_min_max": [float(df_rbar["ratio_4tB_over_U_minus_VB"].min()), float(df_rbar["ratio_4tB_over_U_minus_VB"].max())],
        },
        "delta_pos_scan_10pt": {
            "delta_0_D00": [
                float(df_delta_pos.iloc[0]["t_A_over_t_B_ref"]),
                float(df_delta_pos.iloc[0]["ratio_4tB_over_U_minus_VB"]),
            ],
            "delta_045_G6": [
                float(df_delta_pos.iloc[-1]["t_A_over_t_B_ref"]),
                float(df_delta_pos.iloc[-1]["ratio_4tB_over_U_minus_VB"]),
            ],
        },
        "G2_shared": [float(g2_row["t_A_over_t_B_ref"]), float(g2_row["ratio_4tB_over_U_minus_VB"])],
        "G4_isolated_control": [float(g4_row["t_A_over_t_B_ref"]), float(g4_row["ratio_4tB_over_U_minus_VB"])],
    }

    def check_twinx_and_curves(fig_obj: plt.Figure, rend) -> list[str]:
        errs: list[str] = []
        vis_twin_ticks = []
        lo, hi = sorted(ax_cr.yaxis.get_view_interval())
        for tick in ax_cr.yaxis.get_major_ticks():
            loc = tick.get_loc()
            if lo - 1e-9 <= loc <= hi + 1e-9:
                for lab in (tick.label1, tick.label2):
                    if lab.get_visible() and lab.get_text().strip():
                        vis_twin_ticks.append(lab)
        if len(vis_twin_ticks) < 4:
            errs.append(f"TWINX TICK CHECK FAILED: expected 4 visible ticks, got {len(vis_twin_ticks)}")
        leg = ax_c.get_legend()
        if leg is not None:
            lb = leg.get_window_extent(rend)
            pts_m2 = ax_c.transData.transform(np.column_stack([x_h, m2_h]))
            pts_r = ax_cr.transData.transform(np.column_stack([x_h, r_h]))
            pk_px = ax_cr.transData.transform((x_pk, r_pk))
            for name, pts in (("m2_curve", pts_m2), ("R_curve", pts_r)):
                hit = (pts[:, 0] >= lb.x0 - 1.5) & (pts[:, 0] <= lb.x1 + 1.5) & (pts[:, 1] >= lb.y0 - 1.5) & (pts[:, 1] <= lb.y1 + 1.5)
                if np.any(hit):
                    errs.append(f"LEGEND-CURVE OVERLAP in (c): {name}")
            if (lb.x0 - 3.5 <= pk_px[0] <= lb.x1 + 3.5) and (lb.y0 - 3.5 <= pk_px[1] <= lb.y1 + 3.5):
                errs.append("LEGEND-MARKER OVERLAP in (c): R_peak_dot")
        return errs

    return fig, marker_audit, [check_twinx_and_curves], highlights


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PRB Figure 1 (fig1_limits).")
    parser.add_argument("--no-deploy", action="store_true", help="Write outputs only to /tmp without deploying.")
    args = parser.parse_args()

    fig, marker_audit, extra_checks, highlights = build_fig1(DATA_DIR)
    min_pt, issues = audit_layout(fig, marker_audit=marker_audit, extra_checks=extra_checks)
    print(f"[fig1_limits] data_dir = {DATA_DIR}, min_font_pt = {min_pt:.2f}, issues = {issues}")
    if issues:
        raise RuntimeError(f"audit_layout failed on fig1_limits: {issues}")
    dest = [] if args.no_deploy else DEST_DIRS
    receipt = save_figure_safe(fig, TMP_OUT, dest, "fig1_limits")
    plt.close(fig)
    print(json.dumps({"receipt": receipt, "highlights": highlights}, indent=2))


if __name__ == "__main__":
    main()
