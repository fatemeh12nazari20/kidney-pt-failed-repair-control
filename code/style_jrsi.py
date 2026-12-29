"""Unified minimalist Matplotlib stylesheet for Journal of the Royal Society Interface (JRSI).

Enforces a single publication-grade visual language across all main and supplementary figures:
- Vector-safe editable PDF typography (Type 42 fonts, consistent hierarchy, Sentence-case titles)
- Colorblind-safe 4-color muted scientific palette + neutral grays
- Borderless bars (no thick black outlines), frameless legends, horizontal-only subtle gridlines
- Clean solid circle markers with thin white edges (replacing '*' data markers)
- Strict [ymin, 1.00] ROC-AUC axis formatting (never exceeding 1.0)
- Drop-in helpers for aligned panel labels, forest CI plots, and the geometric Fig. 2A schematic
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse


# Cohesive 4-color muted scientific palette (colorblind-friendly) + neutrals
PALETTE: dict[str, str] = {
    "navy": "#1F4E79",        # Primary / analytical / pooled
    "teal": "#2A8C82",        # Local / pure-nI / healthy / centered
    "coral": "#C84B31",       # Injured / empirical / sign-flip highlight
    "amber": "#D48C2A",       # Secondary / external / sensitivity
    "slate": "#5C6773",       # Reference / baseline / neutral data
    "light_gray": "#E5E7EB",  # Subtle gridlines & dividers
    "mid_gray": "#9CA3AF",    # Reference lines (chance / zero)
    "ink": "#1A1A1A",         # Primary text & axes
}

# Standard Royal Society Interface column widths in inches
SINGLE_COL_IN = 3.42   # ~87 mm
DOUBLE_COL_IN = 7.08   # ~180 mm


def apply_jrsi_style() -> None:
    """Apply unified minimalist JRSI rcParams globally."""
    mpl.rcParams.update(
        {
            # Editable vector text in PDF/PS (required by Royal Society production)
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",

            # Typography
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "semibold",
            "axes.titlepad": 7.0,
            "axes.labelsize": 8.5,
            "axes.labelweight": "normal",
            "axes.labelcolor": PALETTE["ink"],
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "text.color": PALETTE["ink"],

            # Axes & spines
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,

            # Horizontal-only subtle gridlines (matching clean editorial style)
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": PALETTE["light_gray"],
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.9,

            # Ticks
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.direction": "out",
            "ytick.direction": "out",

            # Bars & patches: zero heavy black outlines
            "patch.edgecolor": "none",
            "patch.linewidth": 0.0,

            # Lines & markers
            "lines.linewidth": 1.6,
            "lines.markersize": 5.0,

            # Frameless legends
            "legend.frameon": False,
            "legend.fontsize": 7.5,
            "legend.title_fontsize": 7.8,
            "legend.handlelength": 1.6,
            "legend.handletextpad": 0.5,
            "legend.borderaxespad": 0.4,

            # Export defaults
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def add_panel_label(
    ax: plt.Axes,
    letter: str,
    title: str | None = None,
    x: float = -0.12,
    y: float = 1.07,
) -> None:
    """Place a clean bold panel letter cleanly separated from a Sentence-case title."""
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=11.0,
        fontweight="bold",
        color=PALETTE["ink"],
        va="bottom",
        ha="left",
    )
    if title:
        ax.set_title(title, loc="left", pad=8.0, fontsize=9.2, fontweight="semibold")


def format_auc_axis(
    ax: plt.Axes,
    ymin: float = 0.45,
    horizontal: bool = False,
    show_chance: bool = True,
) -> None:
    """Cap ROC-AUC strictly at 1.00 (never 1.1) with clean ticks and optional 0.5 chance line."""
    ticks = [t for t in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0] if t >= ymin - 1e-9]
    if horizontal:
        ax.set_xlim(ymin, 1.02)
        ax.set_xticks(ticks)
        ax.xaxis.grid(True)
        ax.yaxis.grid(False)
        if show_chance:
            ax.axvline(0.5, color=PALETTE["mid_gray"], linestyle="--", linewidth=0.9, zorder=1)
    else:
        ax.set_ylim(ymin, 1.02)
        ax.set_yticks(ticks)
        ax.yaxis.grid(True)
        ax.xaxis.grid(False)
        if show_chance:
            ax.axhline(0.5, color=PALETTE["mid_gray"], linestyle="--", linewidth=0.9, zorder=1)


def scatter_clean(
    ax: plt.Axes,
    x: Sequence[float],
    y: Sequence[float],
    color: str = PALETTE["navy"],
    size: float = 34.0,
    alpha: float = 0.78,
    label: str | None = None,
    zorder: int = 3,
) -> None:
    """Plot clean solid circular data points with thin white halos (never '*' markers)."""
    ax.scatter(
        x,
        y,
        s=size,
        c=color,
        marker="o",
        alpha=alpha,
        edgecolors="white",
        linewidths=0.65,
        label=label,
        zorder=zorder,
    )


def bar_clean(
    ax: plt.Axes,
    positions: Sequence[float],
    heights: Sequence[float],
    color: str | Sequence[str] = PALETTE["navy"],
    width: float = 0.62,
    horizontal: bool = False,
    annotate: bool = True,
    fmt: str = "{:.2f}",
    label: str | None = None,
) -> None:
    """Draw borderless bars with clean optional value labels."""
    if horizontal:
        bars = ax.barh(positions, heights, height=width, color=color, edgecolor="none", linewidth=0, label=label)
        ax.xaxis.grid(True)
        ax.yaxis.grid(False)
        if annotate:
            for bar, val in zip(bars, heights):
                offset = 0.015 * max(abs(h) for h in heights) if heights else 0.01
                ax.text(
                    val + (offset if val >= 0 else -offset),
                    bar.get_y() + bar.get_height() / 2,
                    fmt.format(val),
                    va="center",
                    ha="left" if val >= 0 else "right",
                    fontsize=7.3,
                    color=PALETTE["ink"],
                )
    else:
        bars = ax.bar(positions, heights, width=width, color=color, edgecolor="none", linewidth=0, label=label)
        if annotate:
            for bar, val in zip(bars, heights):
                offset = 0.02 * max(abs(h) for h in heights) if heights else 0.01
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + (offset if val >= 0 else -offset),
                    fmt.format(val),
                    va="bottom" if val >= 0 else "top",
                    ha="center",
                    fontsize=7.3,
                    color=PALETTE["ink"],
                )


def forest_ci_plot(
    ax: plt.Axes,
    labels: Sequence[str],
    estimates: Sequence[float],
    ci_low: Sequence[float],
    ci_high: Sequence[float],
    colors: Sequence[str] | None = None,
    xmin: float = 0.45,
) -> None:
    """Clean dot-and-whisker forest plot for ROC-AUC + 95% CIs (avoids bar/CI visual overlap)."""
    y_pos = np.arange(len(labels))[::-1]
    if colors is None:
        colors = [PALETTE["navy"]] * len(labels)

    format_auc_axis(ax, ymin=xmin, horizontal=True, show_chance=True)
    for y, est, lo, hi, col in zip(y_pos, estimates, ci_low, ci_high, colors):
        if not (np.isnan(lo) or np.isnan(hi)):
            ax.plot([lo, hi], [y, y], color=col, linewidth=1.6, zorder=2)
            ax.plot([lo, lo], [y - 0.12, y + 0.12], color=col, linewidth=1.2, zorder=2)
            ax.plot([hi, hi], [y - 0.12, y + 0.12], color=col, linewidth=1.2, zorder=2)
        ax.scatter([est], [y], s=42, color=col, edgecolors="white", linewidths=0.7, zorder=4)
        ax.text(1.03, y, f"{est:.3f}", va="center", ha="left", fontsize=7.5, color=PALETTE["ink"])

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlim(xmin, 1.14)
    ax.set_xlabel("ROC-AUC")


def draw_simpson_geometry_schematic(ax: plt.Axes) -> None:
    """Minimalist geometric schematic for Figure 2A showing how between-state shift rotates/flips slope."""
    ax.grid(False)

    # Healthy (H) and Injured (I) ellipses with negative within-state slopes
    e_h = Ellipse(xy=(-1.15, -0.85), width=1.65, height=0.58, angle=-26,
                  facecolor=PALETTE["teal"], edgecolor=PALETTE["teal"], alpha=0.18, linewidth=1.2)
    e_i = Ellipse(xy=(1.15, 0.85), width=1.65, height=0.58, angle=-26,
                  facecolor=PALETTE["coral"], edgecolor=PALETTE["coral"], alpha=0.18, linewidth=1.2)
    ax.add_patch(e_h)
    ax.add_patch(e_i)

    # Pure-state means
    ax.scatter([-1.15], [-0.85], s=38, color=PALETTE["teal"], edgecolors="white", linewidths=0.7, zorder=5)
    ax.scatter([1.15], [0.85], s=38, color=PALETTE["coral"], edgecolors="white", linewidths=0.7, zorder=5)
    ax.text(-1.25, -1.35, r"Healthy ($\mu_H$)", color=PALETTE["teal"], fontsize=7.6, ha="center", fontweight="semibold")
    ax.text(1.25, 1.32, r"Injured ($\mu_I$)", color=PALETTE["coral"], fontsize=7.6, ha="center", fontweight="semibold")

    # Within-state (state-centered) slope lines
    xs_h = np.linspace(-1.85, -0.45, 20)
    ax.plot(xs_h, -0.85 - 0.48 * (xs_h + 1.15), color=PALETTE["teal"], linestyle="--", linewidth=1.4, label=r"Within-state slope $\bar{g}(p)$")
    xs_i = np.linspace(0.45, 1.85, 20)
    ax.plot(xs_i, 0.85 - 0.48 * (xs_i - 1.15), color=PALETTE["coral"], linestyle="--", linewidth=1.4)

    # Between-state shift vector Delta mu
    ax.annotate(
        "",
        xy=(1.08, 0.80),
        xytext=(-1.08, -0.80),
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=1.8),
        zorder=4,
    )
    ax.text(0.08, -0.22, r"Between-state shift $\Delta\mu$", color=PALETTE["navy"], fontsize=7.5, ha="left")

    # Pooled regression line (reversed positive slope)
    xs_p = np.linspace(-1.9, 1.9, 30)
    ax.plot(xs_p, 0.62 * xs_p, color=PALETTE["navy"], linewidth=1.8, label=r"Pooled slope $g_{\mathrm{pred}}(p)$")

    ax.set_xlim(-2.25, 2.25)
    ax.set_ylim(-1.65, 1.65)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel(r"TF expression ($x_j$)")
    ax.set_ylabel(r"Injury axis ($\ell(z) = w^\top z + b$)")
    ax.legend(loc="upper left", fontsize=7.0)


def save_jrsi_figure(fig: plt.Figure, stem: str | Path) -> tuple[Path, Path]:
    """Save figure as editable vector PDF and 300-DPI PNG preview."""
    stem_path = Path(stem)
    pdf_path = stem_path.with_suffix(".pdf")
    png_path = stem_path.with_suffix(".png")
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    return pdf_path, png_path