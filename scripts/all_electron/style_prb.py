from __future__ import annotations

import hashlib
import os
import shutil
from itertools import combinations
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from matplotlib import font_manager
from matplotlib.text import Text

# ---------------------------------------------------------------------------
# 1. PRB (revtex4-2 reprint) Exact Print Dimensions
# ---------------------------------------------------------------------------
MM: float = 1.0 / 25.4
SINGLE_COL_MM: float = 86.0    # APS PRB single column = 86.0 mm (3.386 in)
DOUBLE_COL_MM: float = 178.0   # APS PRB double column = 178.0 mm (7.008 in)
SINGLE_COL_IN: float = SINGLE_COL_MM * MM
DOUBLE_COL_IN: float = DOUBLE_COL_MM * MM

# ---------------------------------------------------------------------------
# 2. Mineral + High-Contrast Red/Blue Semantic Palette (Zero Purple, White BG)
# ---------------------------------------------------------------------------
BG_WHITE: str = "#FFFFFF"
INK: str = "#1E242B"           # Primary text, axes spines, analytical/theory curves
SLATE: str = "#4A5562"         # Secondary reference curves ONLY (never prose!)
MUTED: str = "#727E8C"         # Asymptotes, baseline guides ONLY (never prose!)
LIGHT_GRAY: str = "#CBD3DC"    # Subtle dividers, box outlines
GRID_HAIRLINE: str = "#E4E8EC" # Ultra-subtle 0.4 pt gridlines when strictly needed
PALE_GRAY: str = "#E6EBF0"     # Neutral background distribution fill

CB_BLUE: str = "#1D5B8A"       # Primary spin / Delta_ST / bulk channel
CB_FILL: str = "#A8C8E0"
CB_PALE: str = "#EDF4F9"
VB_VERMILION: str = "#B8432E"  # Contrast / E5-ET / edge-peak / d1 channel
VB_FILL: str = "#E8B5AA"
VB_PALE: str = "#FBF1EF"

C_NAVY: str = "#1B3B5F"
C_VERMILION: str = "#B6402B"
C_OCHRE: str = "#C27A1E"
C_TEAL: str = "#1E7F74"
C_SAGE: str = "#5D7A41"
C_CERULEAN: str = "#3A7CA5"
C_SLATE_BLUE: str = "#5A6E82"

OCEAN_4: list[str] = ["#8AB4D4", "#4A86B4", "#245C8A", "#102F4E"]
BLUE_TO_VERMILION_CMAP = LinearSegmentedColormap.from_list(
    "mineral_spin_charge",
    ["#1B3B5F", "#3A7CA5", "#9EC2D8", "#E8CFA8", "#D47A45", "#B6402B"],
    N=256,
)

# ---------------------------------------------------------------------------
# 3. Typography, Line Weights & Dash Tuples (1:1 Print Scale)
# ---------------------------------------------------------------------------
FS_BASE: float = 8.0
FS_LABEL: float = 8.5
FS_TICK: float = 7.8
FS_LEGEND: float = 7.5
FS_ANNOT: float = 7.5
FS_PANEL: float = 9.5

SPINE_LW: float = 0.60
LW_THEORY: float = 1.25
LW_PRIMARY: float = 1.20
LW_SECONDARY: float = 1.00
LW_REF: float = 0.85
LW_ERR: float = 0.85

LS_SOLID: str = "-"
LS_DASHED: tuple = (0, (2.8, 1.5))
LS_REF: tuple = (0, (3.6, 2.0))
LS_DOTTED: tuple = (0, (1.4, 1.6))
LS_DASHDOT: tuple = (0, (3.6, 1.5, 1.0, 1.5))


def configure_prb_style(mplconfigdir: str | Path | None = "/tmp/rdmd_figs_build_20261205/mplconfig") -> str:
    if mplconfigdir is not None:
        os.environ.setdefault("MPLCONFIGDIR", str(mplconfigdir))
    preferred = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
    avail = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((f for f in preferred if f in avail), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [chosen, "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": chosen,
        "mathtext.it": f"{chosen}:italic",
        "mathtext.bf": f"{chosen}:bold",
        "mathtext.sf": chosen,
        "font.size": FS_BASE,
        "axes.labelsize": FS_LABEL,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "legend.fontsize": FS_LEGEND,
        "axes.linewidth": SPINE_LW,
        "xtick.major.width": SPINE_LW,
        "ytick.major.width": SPINE_LW,
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.pad": 2.4,
        "ytick.major.pad": 2.4,
        "axes.labelpad": 3.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.facecolor": BG_WHITE,
        "figure.facecolor": BG_WHITE,
        "savefig.facecolor": BG_WHITE,
        "lines.linewidth": LW_PRIMARY,
        "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "round",
        "legend.frameon": False,
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "path.simplify": False,
    })
    return chosen


def despine(ax: plt.Axes, top: bool = True, right: bool = True,
            left: bool = False, bottom: bool = False) -> None:
    for name, hide in (("top", top), ("right", right), ("left", left), ("bottom", bottom)):
        sp = ax.spines[name]
        sp.set_visible(not hide)
        if not hide:
            sp.set_linewidth(SPINE_LW)
            sp.set_color(INK)


def axes_mm(fig: plt.Figure, left_mm: float, top_mm: float,
            width_mm: float, height_mm: float, fig_w_mm: float, fig_h_mm: float, **kw) -> plt.Axes:
    return fig.add_axes([
        left_mm / fig_w_mm,
        1.0 - (top_mm + height_mm) / fig_h_mm,
        width_mm / fig_w_mm,
        height_mm / fig_h_mm,
    ], **kw)


def add_panel_label_prb(fig: plt.Figure, letter: str, left_mm: float, top_mm: float,
                        fig_w_mm: float, fig_h_mm: float, fontsize: float = FS_PANEL) -> Text:
    tag = letter if letter.startswith("(") else f"({letter})"
    return fig.text(
        left_mm / fig_w_mm, 1.0 - top_mm / fig_h_mm, tag,
        fontsize=fontsize, fontweight="bold", ha="left", va="top", color=INK,
    )


def filled_marker_kw(color: str, marker: str = "o", ms: float = 4.6, **overrides) -> dict:
    kw = dict(marker=marker, ms=ms, color=color, mfc=color, mec="white", mew=0.55,
              lw=LW_PRIMARY, ls=LS_SOLID)
    kw.update(overrides)
    return kw


def hollow_marker_kw(color: str, marker: str = "s", ms: float = 4.5, **overrides) -> dict:
    kw = dict(marker=marker, ms=ms, color=color, mfc="white", mec=color, mew=1.05,
              lw=LW_SECONDARY, ls=LS_DASHED)
    kw.update(overrides)
    return kw


def audit_layout(
    fig: plt.Figure,
    *,
    min_pt: float = 7.2,
    marker_audit: list | None = None,
    leader_audit: list | None = None,
    extra_checks: list[Callable] | None = None,
    overlap_tol_px: float = 1.2,
) -> tuple[float, list[str]]:
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    Wpx, Hpx = fig.bbox.width, fig.bbox.height

    items: list[tuple[Text, str, plt.Axes | None]] = [(t, "figure", None) for t in fig.texts]
    for ax in fig.axes:
        if getattr(ax, "name", "") == "3d":
            continue
        items += [(t, "axes", ax) for t in ax.texts]
        leg = ax.get_legend()
        if leg is not None:
            items += [(t, "legend", ax) for t in leg.get_texts()]
        if ax.axison:
            items += [(ax.xaxis.label, "xlabel", ax), (ax.yaxis.label, "ylabel", ax)]
            for axis in (ax.xaxis, ax.yaxis):
                lo, hi = sorted(axis.get_view_interval())
                for tick in axis.get_major_ticks():
                    loc = tick.get_loc()
                    if lo - 1e-9 <= loc <= hi + 1e-9:
                        for lab in (tick.label1, tick.label2):
                            if lab.get_visible():
                                items.append((lab, "tick", ax))

    boxes = [
        (t, k, ax_ref, Text.get_window_extent(t, rend))
        for t, k, ax_ref in items
        if t.get_visible() and t.get_text().strip()
    ]
    min_found = min((t.get_fontsize() for t, _, _, _ in boxes), default=0.0)
    issues: list[str] = []

    for t, k, _, b in boxes:
        if t.get_fontsize() < min_pt - 1e-6:
            issues.append(f"TINY FONT ({t.get_fontsize():.1f} pt < {min_pt}): {t.get_text()!r}")
        if b.x0 < 1.0 or b.y0 < 1.0 or b.x1 > Wpx - 1.0 or b.y1 > Hpx - 1.0:
            issues.append(
                f"CLIPPED ({k}): {t.get_text()!r} bbox=({b.x0:.1f},{b.y0:.1f},{b.x1:.1f},{b.y1:.1f}) vs ({Wpx:.0f},{Hpx:.0f})"
            )

    for (t1, _, _, b1), (t2, _, _, b2) in combinations(boxes, 2):
        ix = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
        iy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
        if ix > overlap_tol_px and iy > overlap_tol_px:
            issues.append(f"TEXT OVERLAP ({ix:.1f}x{iy:.1f} px): {t1.get_text()!r} <-> {t2.get_text()!r}")

    px_per_pt = fig.dpi / 72.0
    if marker_audit:
        for ax_m, xm, ym, r_pt, tag in marker_audit:
            mx, my = ax_m.transData.transform((xm, ym))
            r_px = r_pt * px_per_pt
            for t, k, ax_t, b in boxes:
                if ax_t is not ax_m or k in ("xlabel", "ylabel", "tick"):
                    continue
                if (b.x0 - r_px < mx < b.x1 + r_px) and (b.y0 - r_px < my < b.y1 + r_px):
                    issues.append(f"TEXT-MARKER OVERLAP: {t.get_text()!r} <-> {tag} at ({xm:.2f}, {ym:.2f})")
            leg = ax_m.get_legend()
            if leg is not None:
                lb = leg.get_window_extent(rend)
                if (lb.x0 - r_px < mx < lb.x1 + r_px) and (lb.y0 - r_px < my < lb.y1 + r_px):
                    issues.append(f"LEGEND-MARKER OVERLAP: legend <-> {tag} at ({xm:.2f}, {ym:.2f})")

    for ax_l in fig.axes:
        leg = ax_l.get_legend()
        if leg is None:
            continue
        lb = leg.get_window_extent(rend)
        for t, k, ax_t, b in boxes:
            if ax_t is not ax_l or k in ("legend", "xlabel", "ylabel", "tick"):
                continue
            ix = min(lb.x1, b.x1) - max(lb.x0, b.x0)
            iy = min(lb.y1, b.y1) - max(lb.y0, b.y0)
            if ix > overlap_tol_px and iy > overlap_tol_px:
                issues.append(f"LEGEND-TEXT OVERLAP: legend <-> {t.get_text()!r}")

    if extra_checks:
        for fn in extra_checks:
            issues.extend(fn(fig, rend))

    return min_found, issues


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_figure_safe(
    fig: plt.Figure,
    tmp_dir: str | Path,
    dest_dirs: list[str | Path],
    stem: str,
    *,
    png_dpi: int = 350,
    pdf_dpi: int = 350,
) -> dict[str, object]:
    tmp_path = Path(tmp_dir)
    tmp_path.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, object] = {}
    for ext, dpi in (("png", png_dpi), ("pdf", pdf_dpi)):
        src_file = tmp_path / f"{stem}.{ext}"
        meta = {"CreationDate": None, "ModDate": None} if ext == "pdf" else None
        fig.savefig(src_file, dpi=dpi, facecolor=BG_WHITE, metadata=meta)
        assert src_file.is_file() and src_file.stat().st_size > 0, f"Empty render: {src_file}"
        src_sha = sha256_file(src_file)
        src_bytes = src_file.stat().st_size
        deployed = []
        for dd in dest_dirs:
            dst_path = Path(dd)
            dst_path.mkdir(parents=True, exist_ok=True)
            if ext == "png" and "overleaf" in str(dst_path):
                continue  # Keep Overleaf figures/ vector PDF only!
            staging = dst_path / f"{stem}.{ext}.new.tmp"
            final = dst_path / f"{stem}.{ext}"
            shutil.copy2(src_file, staging)
            assert staging.stat().st_size == src_bytes
            assert sha256_file(staging) == src_sha
            os.replace(staging, final)
            deployed.append(str(final))
        receipt[ext] = {"tmp": str(src_file), "bytes": src_bytes, "sha256": src_sha, "deployed": deployed}
    return receipt
