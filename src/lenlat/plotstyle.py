"""Shared figure style.

Colors: three categorical slots (blue / orange / aqua) validated all-pairs for
colour-vision deficiency with the dataviz palette validator (light surface:
worst CVD dE 12.6, worst normal-vision dE 23.0). Orange and aqua are below 3:1
contrast on white, so identity is never colour-alone: every arm also has its own
marker shape, a legend entry and (where it fits) a direct label, and every figure
has a CSV twin in results/.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#ffffff"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
NEUTRAL = "#9a9a9a"

ARM_COLOR = {"A_distributed": "#257de0", "B_clustered": "#f47230", "C_shuffled": "#00b894"}
ARM_MARKER = {"A_distributed": "o", "B_clustered": "s", "C_shuffled": "^"}
ARM_LABEL = {"A_distributed": "A distributed", "B_clustered": "B clustered", "C_shuffled": "C shuffled"}
ARM_SHORT = {"A_distributed": "A", "B_clustered": "B", "C_shuffled": "C"}
# Length groups are ordered (short -> long), not arms: a neutral two-step ramp keeps the
# arm hues (blue/orange/aqua) meaning "arm" everywhere.
GROUP_COLOR = {"short": "#b3b3b3", "long": "#4a4a4a"}


def apply_style() -> None:
    """Set matplotlib's global rcParams to the shared figure style.

    White surface, left-aligned bold titles, horizontal grid lines only, no top/right
    spines, no major tick marks; text stays text in SVG and fonts are embedded as
    TrueType in PDF. Affects every figure created afterwards in this process.
    """
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial", "Helvetica"],
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelsize": 9.5,
        "axes.edgecolor": AXIS, "axes.linewidth": 1.0, "axes.labelcolor": INK2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 1.0,
        "grid.linestyle": "-", "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "text.color": INK, "legend.frameon": False, "legend.fontsize": 8.5,
        "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "lines.markersize": 7, "svg.fonttype": "none", "pdf.fonttype": 42,
        "figure.dpi": 110, "savefig.dpi": 200,
    })


def save(fig, out_dir: Path, name: str) -> list[Path]:
    """Write PNG + SVG + PDF."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "svg", "pdf"):
        p = out_dir / f"{name}.{ext}"
        fig.savefig(p, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def caption(fig, text: str, y: float = -0.02) -> None:
    """Small wrapped caption under the figure (hardware / model / n / seeds)."""
    fig.text(0.01, y, text, ha="left", va="top", fontsize=7.6, color=INK2, wrap=True)


def log_axis(ax, which: str = "y") -> None:
    """Log axis with plain-number labels (0.1, 1, 10) instead of 10^x; minor ticks are
    labelled only at 2 and 5, and only when the axis spans less than ~1.5 decades."""
    from matplotlib.ticker import FuncFormatter

    axis = ax.yaxis if which == "y" else ax.xaxis
    (ax.set_yscale if which == "y" else ax.set_xscale)("log")

    def major(x, _):
        """Major tick label: the plain number (0.1, 1, 10)."""
        return f"{x:g}"

    def minor(x, _):
        """Minor tick label at mantissa 2 or 5, only while the visible range is narrow.

        The limits are read when the label is drawn, so the rule follows later zooming
        or autoscaling. Empty otherwise.
        """
        import math
        lo, hi = (ax.get_ylim() if which == "y" else ax.get_xlim())
        if lo <= 0 or hi / lo > 30:   # a factor of 30 is about 1.5 decades
            return ""
        # mantissa in [1, 10); rounded so float noise in tick positions still matches 2 / 5
        mant = round(x / 10 ** math.floor(math.log10(x)), 6)
        return f"{x:g}" if mant in (2.0, 5.0) else ""

    axis.set_major_formatter(FuncFormatter(major))
    axis.set_minor_formatter(FuncFormatter(minor))
