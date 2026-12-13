"""Shared matplotlib style for report figures (fixed categorical order, recessive axes)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "lines.markersize": 5,
    }
)


def grouped_bars(ax, categories, series: dict[str, list[dict]], ylabel: str) -> None:
    """Bars per category and series; each value is {'value', 'ci_low', 'ci_high'}."""
    n = len(series)
    width = 0.8 / n
    for i, (name, values) in enumerate(series.items()):
        xs = [c + (i - (n - 1) / 2) * width for c in range(len(categories))]
        ys = [v["value"] for v in values]
        err = [
            [v["value"] - v["ci_low"] for v in values],
            [v["ci_high"] - v["value"] for v in values],
        ]
        ax.bar(xs, ys, width * 0.92, color=SERIES[i], label=name, zorder=2)
        ax.errorbar(xs, ys, yerr=err, fmt="none", ecolor=TEXT, elinewidth=1, capsize=2, zorder=3)
    ax.set_xticks(range(len(categories)), categories)
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=min(n, 4))


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
