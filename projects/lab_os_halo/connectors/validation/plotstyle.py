"""One plain figure style for every validation plot. Matplotlib, Agg backend, SVG plus PNG."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Colour-blind-safe pair plus neutrals. The simulator is always blue, the reference always orange.
SIM = "#0b5cad"
REF = "#d95f02"
GREY = "#6b6b6b"
NOTE = "Simulated data. No real hardware was used."


def apply() -> None:
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 200, "figure.facecolor": "white",
        "axes.facecolor": "white", "axes.edgecolor": "#333333", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#e3e3e3", "grid.linewidth": 0.6, "font.size": 10,
        "axes.labelsize": 10, "axes.titlesize": 10, "axes.titleweight": "normal",
        "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 1.6,
        "svg.fonttype": "none", "svg.hashsalt": "lab-os-validation", "font.family": "DejaVu Sans",
    })


def save(fig, directory: Path, stem: str, note: str = NOTE) -> list[Path]:
    """Write `stem.svg` and `stem.png`; stamp the plain-language note under the axes."""
    directory.mkdir(parents=True, exist_ok=True)
    fig.text(0.01, 0.005, note, fontsize=7.5, color=GREY, ha="left", va="bottom")
    paths = []
    for ext in ("svg", "png"):
        path = directory / f"{stem}.{ext}"
        fig.savefig(path, bbox_inches="tight", metadata={"Date": None} if ext == "svg" else None)
        paths.append(path)
    plt.close(fig)
    return paths
