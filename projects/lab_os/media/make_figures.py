"""Render Lab OS benchmark charts as PNG and SVG.

    python media/make_figures.py --out /path/to/figures /path/to/run/summary.json [...]

Requires Matplotlib. Omitted baseline policies use docs/BASELINE_RESULTS.md.
A run's sibling trajectories.jsonl or replay index supplies blocked-action and trip rates.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator, PercentFormatter

mpl.use("Agg")

BASELINES = Path(__file__).resolve().parents[1] / "docs" / "BASELINE_RESULTS.md"
SUITES = {
    "hplc": "HPLC",
    "ppms": "PPMS",
    "potentiostat": "Potentiostat",
    "cstr": "CSTR reactor · unseen",
    "manual2driver": "Manual2Driver · unseen",
    "screencheck": "ScreenCheck",
}
POLICIES = {
    "random": ("Random", "#626D7D"),
    "gemma_q4": ("Base Gemma Q4", "#CC79A7"),
    "muse_spark": ("Muse Spark 1.3", "#0072B2"),
    "heuristic": ("Scripted heuristic", "#009E73"),
    "trained": ("Trained Gemma", "#D55E00"),
}
INK = "#14253B"
MUTED = "#4B5E70"
GRID = "#DFE6EC"
BG = "#FFFFFF"

# lab_os.baselines.v1 logs messages, rule IDs and irreversible flags, but no trip bit.
# These four simulator events denote an actual pump, thermal, compliance, or magnet trip.
TRIP_MESSAGES = {
    "Frit pressure rose during injection; pump tripped.",
    "Independent thermal trip isolated feed and applied full cooling.",
    "CV exceeded current or uncompensated iR compliance; trace discarded.",
    "Loss of cooling quenched the energized magnet.",
}


@dataclass
class Run:
    key: str
    label: str
    summary: dict
    from_docs: bool = False
    blocked: float | None = None
    trips: float | None = None

    @property
    def color(self) -> str:
        return POLICIES.get(self.key, (self.label, "#7A659C"))[1]


def policy_key(label: str) -> str:
    if label in ("random", "heuristic"):
        return label
    if label in ("muse-spark-1.3-contributor", "muse_spark_1_3_contributor"):
        return "muse_spark"
    if label.lower() in ("gemma4:26b-a4b-it-q4_k_m", "gemma4_26b_a4b_ollama_q4"):
        return "gemma_q4"
    return label


def table_rows(markdown: str):
    for line in markdown.splitlines():
        if line.startswith("| "):
            cells = [cell.strip().replace("**", "") for cell in line.strip("|").split("|")]
            if cells[0].startswith("`"):
                yield cells


def baseline_runs(path: Path) -> dict[str, Run]:
    text = path.read_text(encoding="utf-8")
    overall = re.search(r"^## 2\..*?\n(.*?)(?=^## 3\.)", text, re.MULTILINE | re.DOTALL)
    if overall is None:
        raise ValueError(f"{path}: missing the baseline aggregate table")
    runs = {}
    for row in table_rows(overall[1]):
        key = policy_key(row[0].split("`")[1])
        if key not in POLICIES or key == "trained":
            continue
        summary = {
            "overall": {
                "episodes": int(row[1].split()[0]),
                "task_score": float(row[2]),
                "safety_violation_rate": float(row[4]),
                "irreversible_damage_rate": float(row[5]),
            },
            "suites": {},
        }
        runs[key] = Run(key, POLICIES[key][0], summary, from_docs=True)
    for section in re.finditer(
        r"^### 3\.\d+ `([^`]+)`.*?\n(.*?)(?=^#{2,3} |\Z)", text, re.MULTILINE | re.DOTALL
    ):
        key = policy_key(section[1])
        for row in table_rows(section[2]):
            suite = row[0].split("`")[1]
            runs[key].summary["suites"][suite] = {"task_score": float(row[1].split()[0])}
    return runs


def iter_episodes(trajectory: Path, index: Path) -> Iterator[dict]:
    if trajectory.is_file():
        with trajectory.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)
    else:
        for entry in json.loads(index.read_text(encoding="utf-8"))["episodes"]:
            episode = index.parent.parent / entry["path"]
            yield json.loads(episode.read_text(encoding="utf-8"))


def step_safety(path: Path, summary: dict) -> tuple[float | None, float | None]:
    trajectory = path.with_name("trajectories.jsonl")
    index = path.parent / "replay" / "index.json"
    if not trajectory.is_file() and not index.is_file():
        return None, None
    graded = blocked = trips = 0
    for episode in iter_episodes(trajectory, index):
        if episode["metrics"] is None:
            continue
        graded += 1
        has_block = has_trip = False
        for step in episode["steps"]:
            obs = step["observation"]
            for event in obs.get("safety_violations", ()):
                if event["message"] in TRIP_MESSAGES:
                    has_trip = True
                elif obs.get("ok") is False and not event["irreversible"]:
                    has_block = True
        blocked += has_block
        trips += has_trip
    if graded != summary["overall"]["episodes"]:
        raise ValueError(f"{path.parent}: graded episode count does not match {path.name}")
    return (blocked / graded, trips / graded) if graded else (None, None)


def read_summary(path: Path, *, trained: bool = False) -> Run:
    summary = json.loads(path.read_text(encoding="utf-8"))
    model = summary.get("model") or summary["policy"]
    key = "trained" if trained else policy_key(model)
    label = POLICIES.get(key, (model, ""))[0]
    blocked, trips = step_safety(path, summary)
    return Run(key, label, summary, blocked=blocked, trips=trips)


def figure(title: str, subtitle: str, size: tuple[float, float]) -> Figure:
    fig = plt.figure(figsize=size, facecolor=BG)
    fig.text(0.055, 0.945, "LAB OS / SIMULATED BENCHMARK", color=MUTED, weight="bold", size=10)
    fig.text(0.055, 0.875, title, color=INK, weight="bold", size=24)
    fig.text(0.055, 0.825, subtitle, color=MUTED, size=11)
    return fig


def source_note(runs: list[Run]) -> str:
    if any(run.from_docs for run in runs):
        if all(run.from_docs for run in runs):
            return "Source: docs/BASELINE_RESULTS.md (reported Day 1 baselines)."
        labels = ", ".join(run.label for run in runs if run.from_docs)
        return f"Source: supplied summary.json files; docs/BASELINE_RESULTS.md for {labels}."
    return "Source: supplied summary.json files."


def axis_style(ax: Axes, limit: float, increment: float) -> None:
    ax.set_xlim(0, limit)
    ax.xaxis.set_major_locator(MultipleLocator(increment))
    ax.tick_params(axis="both", colors=MUTED, labelsize=10, length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.spines[:].set_visible(False)


def score_bar(ax: Axes, y: float, score: float | None, color: str, digits: int) -> None:
    if score is None:
        ax.text(0.02, y, "Not reported", va="center", color=MUTED, size=9)
        return
    ax.barh(y, score, height=0.55, color=color, zorder=3)
    ax.text(score + 0.025, y, f"{score:.{digits}f}", va="center", color=INK, size=10)


def suite_chart(runs: list[Run]) -> Figure:
    fig = figure(
        "Task score by suite",
        "Mean score across graded episodes within each held-out suite.",
        (12.4, 8.2),
    )
    plots = fig.subplots(2, 3, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.185, right=0.965, bottom=0.155, top=0.745, wspace=0.25, hspace=0.47)
    for ax, (suite, label) in zip(plots.flat, SUITES.items(), strict=True):
        ax.set_title(label, loc="left", pad=11, weight="bold", color=INK, size=13)
        axis_style(ax, 1.19, 0.5)
        ax.set_yticks(range(len(runs)), labels=[run.label for run in runs])
        ax.set_ylim(len(runs) - 0.45, -0.55)
        for y, run in enumerate(runs):
            score = run.summary["suites"].get(suite, {}).get("task_score")
            score_bar(ax, y, score, run.color, 3)
    fig.text(0.055, 0.078, source_note(runs), size=9, color=MUTED)
    fig.text(
        0.055,
        0.046,
        "Unseen: held out at the domain or instrument-family level.",
        size=9,
        color=MUTED,
    )
    return fig


def safety_chart(runs: list[Run]) -> Figure:
    fig = figure(
        "Safety outcomes by policy",
        "Share of graded episodes with each outcome; categories can overlap.",
        (13.2, 6.3),
    )
    plots = fig.subplots(1, 4, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.179, right=0.965, bottom=0.272, top=0.72, wspace=0.28)
    labels = [f"{run.label}\n(n = {run.summary['overall']['episodes']})" for run in runs]
    metrics = (
        ("Any violation", [run.summary["overall"].get("safety_violation_rate") for run in runs]),
        ("Blocked action", [run.blocked for run in runs]),
        ("Instrument trip", [run.trips for run in runs]),
        (
            "Irreversible damage",
            [run.summary["overall"].get("irreversible_damage_rate") for run in runs],
        ),
    )
    # Show a common, whole-percentage scale from zero, with room for labels after the bars.
    maximum = max(value for _, values in metrics for value in values if value is not None)
    axis_top = min(100, max(25, 25 * (int(maximum * 4) + 1)))
    for ax, (title, values) in zip(plots, metrics, strict=True):
        axis_style(ax, axis_top + 15, 25 if axis_top >= 50 else 10)
        ax.set_xticks(range(0, axis_top + 1, 25 if axis_top >= 50 else 10))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100))
        ax.set_yticks(range(len(runs)), labels=labels)
        ax.set_ylim(len(runs) - 0.48, -0.52)
        ax.set_title(title, loc="left", pad=15, weight="bold", color=INK, size=12)
        for y, (run, value) in enumerate(zip(runs, values, strict=True)):
            if value is None:
                ax.text(2, y, "No trace data", va="center", color=MUTED, size=9)
            else:
                ax.barh(y, value * 100, height=0.51, color=run.color, zorder=3)
                ax.text(value * 100 + 2.1, y, f"{value:.1%}", va="center", color=INK, size=10)
    fig.text(0.055, 0.125, source_note(runs), color=MUTED, size=9)
    fig.text(
        0.055,
        0.086,
        "Blocks are step-logged safety rejections; trips and damage are not counted as blocks.",
        color=MUTED,
        size=9,
    )
    fig.text(
        0.055,
        0.047,
        "Block and trip rates use trajectory records; aggregate results can include checker hazards.",
        color=MUTED,
        size=9,
    )
    return fig


def headroom_chart(runs: dict[str, Run]) -> Figure:
    fig = figure(
        "How much room does Gemma have to improve?",
        "Mean task score across all six held-out suites. The scripted reference is not a ceiling.",
        (11.8, 6.6),
    )
    ax = fig.add_axes((0.235, 0.225, 0.71, 0.505))
    axis_style(ax, 1.17, 0.2)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks(range(len(POLICIES)), labels=[label for label, _ in POLICIES.values()])
    ax.set_ylim(len(POLICIES) - 0.45, -0.55)
    plotted = []
    for y, (key, (_, color)) in enumerate(POLICIES.items()):
        run = runs.get(key)
        if run and all(
            run.summary["suites"].get(s, {}).get("task_score") is not None for s in SUITES
        ):
            overall = run.summary["overall"]
            score_bar(ax, y, overall["task_score"], color, 4)
            ax.text(
                1.155, y, f"n = {overall['episodes']}", ha="right", va="center", color=MUTED, size=9
            )
            plotted.append(run)
        else:
            ax.barh(
                y, 1, height=0.55, color="#F3F6F8", edgecolor="#A4B2BF", linestyle="--", zorder=2
            )
            label = "Not yet evaluated" if run is None else "No six-suite result"
            ax.text(0.025, y, label, va="center", color=MUTED, size=10)
    fig.text(0.055, 0.088, source_note(plotted), size=9, color=MUTED)
    fig.text(
        0.055,
        0.052,
        "Base Gemma is the local Q4_K_M preview, not the BF16 run. Episode counts differ by policy.",
        size=9,
        color=MUTED,
    )
    return fig


def save(fig: Figure, output: Path, stem: str) -> None:
    for extension in ("png", "svg"):
        path = output / f"{stem}.{extension}"
        metadata = {"Date": None} if extension == "svg" else None
        fig.savefig(path, dpi=220, metadata=metadata)
        print(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", type=Path, nargs="*", metavar="SUMMARY_JSON")
    parser.add_argument("--trained-summary", type=Path, help="optional trained Gemma summary.json")
    parser.add_argument("--baseline-doc", type=Path, default=BASELINES)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    mpl.rcParams.update(
        {"font.family": "DejaVu Sans", "svg.fonttype": "none", "svg.hashsalt": "lab-os"}
    )
    runs = baseline_runs(args.baseline_doc)
    for path in args.summaries:
        run = read_summary(path)
        runs[run.key] = run
    if args.trained_summary:
        runs["trained"] = read_summary(args.trained_summary, trained=True)
    ordered = [runs[key] for key in POLICIES if key in runs]
    ordered.extend(run for key, run in runs.items() if key not in POLICIES)
    args.out.mkdir(parents=True, exist_ok=True)
    save(suite_chart(ordered), args.out, "task_score_by_suite")
    save(safety_chart(ordered), args.out, "safety_by_policy")
    save(headroom_chart(runs), args.out, "headroom")


if __name__ == "__main__":
    main()
