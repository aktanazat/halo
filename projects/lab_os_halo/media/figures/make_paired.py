"""Render paired holdout task-score differences from a report summary."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from make_figures import configure_style, tabular_font

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from media.reel.report_gate import validate_report

SUITES = {
    "hplc": "HPLC",
    "ppms": "PPMS cryostat",
    "potentiostat": "Potentiostat",
    "cstr": "Stirred-tank reactor",
    "manual2driver": "Manual2Driver",
    "text": "Text",
    "screencheck_a": "ScreenCheck A",
    "screencheck_b": "ScreenCheck B",
    "text_supp": "Text supplement (secondary)",
    "screencheck": "ScreenCheck",
}
ORDER = list(SUITES)


def render(
    report,
    prefix,
    dark,
    *,
    font_family,
    resolved_font,
    no_title=False,
    no_footer=False,
    width=None,
    row_pitch=None,
    label_size=11.52,
):
    _, muted, grid, _, accent, _ = configure_style(dark)
    plt.rcParams["font.family"] = [font_family]
    source = report["source"]
    scope = source.get("scope", "")
    missing_text = scope.partition("missing suites:")[2].strip()
    missing = {name.strip() for name in missing_text.split(",") if name.strip()}
    if "strata" in report:
        strata = report["strata"]
        names = ["text", "screencheck_a", "screencheck_b"]
        if "text_supp" in strata:
            names.append("text_supp")
        rows = [("Overall", report["overall"])] + [(name, strata.get(name)) for name in names]
    else:
        suites = report["suites"]
        names = sorted(
            set(suites) | missing, key=lambda n: (ORDER.index(n) if n in SUITES else 99, n)
        )
        rows = [("Overall", report["overall"])] + [(name, suites.get(name)) for name in names]
    primary = report.get("status", {}).get("primary", {})
    partial = primary.get("partial", source.get("partial", True))
    eligible = source.get("primary_eligible", True)
    if not eligible:
        rows = [("Overall", None)]
        subtitle = "No eligible primary result."
    elif partial:
        subtitle = "Primary results are pending."
    else:
        subtitle = "Tuned minus base, 95% confidence interval"

    if width is None:
        width = 8
    height = 5.8 if row_pitch is None else 1.0 + len(rows) * row_pitch
    fig, ax = plt.subplots(figsize=(width, height))
    if row_pitch is None:
        fig.subplots_adjust(left=0.60, right=0.94, top=0.78, bottom=0.16)
    else:
        fig.subplots_adjust(left=0.60, right=0.94, top=1 - 0.3 / height, bottom=0.7 / height)
    if not no_title:
        fig.text(
            0.06, 0.92, "Task score difference by suite", fontsize=15.84, fontweight=600, ha="left"
        )
        fig.text(0.06, 0.865, subtitle, fontsize=11.52, color=muted, ha="left")
    if not eligible:
        reason = "; ".join(source["primary_ineligibility_reasons"])
        fig.text(0.06, 0.81, reason, fontsize=8.64, color=muted, ha="left", wrap=True)
    if not no_footer:
        footer = (
            "FIXTURE, not a result · Simulated benchmark"
            if report.get("fixture")
            else ("Simulated benchmark")
        )
        fig.text(0.06, 0.045, footer, fontsize=8.64, color=muted)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=8, labelsize=label_size)
    ax.axvline(0, color=muted, linewidth=1)
    ax.xaxis.grid(True, color=grid, linewidth=0.8)
    ax.set_xlabel("Tuned minus base, task score", fontsize=11.52, labelpad=10)
    ax.set_axisbelow(True)
    labels = []
    muted_rows = []
    values = [0.0]
    positions = [0 if index == 0 else index + 0.3 for index in range(len(rows))]
    if len(rows) > 1:
        ax.axhline(0.65, color=grid, linewidth=0.8)
    for index, (name, group) in enumerate(rows):
        y = positions[index]
        metric = group["metrics"]["task_score"] if group else None
        if index == 0 and (partial or not eligible):
            metric = None
        count = metric["paired_runs"] if metric else 0
        episodes = metric["episodes"] if metric else 0
        if not metric or metric["delta"] is None:
            state = "not eligible" if index == 0 and not eligible else "pending"
            labels.append(f"{SUITES.get(name, name)}: {state}")
            muted_rows.append(True)
        else:
            episode_word = "episode" if episodes == 1 else "episodes"
            labels.append(
                f"{SUITES.get(name, name)} ({episodes} {episode_word}, {count} matched runs)"
            )
            muted_rows.append(False)
        if count and metric["delta"] is not None:
            row_color = muted if partial or not eligible else accent
            delta = metric["delta"]
            values.append(delta)
            ci = metric["ci95"] if episodes > 1 else None
            if ci is not None:
                low, high = ci
                values.extend((low, high))
                ax.hlines(y, low, high, color=row_color, linewidth=2)
                ax.vlines((low, high), y - 0.10, y + 0.10, color=row_color, linewidth=1.5)
            ax.plot(delta, y, "o", color=row_color, markersize=6)
    span = max(values) - min(values)
    margin = max(span * 0.18, 0.05)
    ax.set_xlim(min(values) - margin, max(values) + margin)
    ax.set_yticks(positions, labels)
    for label, is_muted in zip(ax.get_yticklabels(), muted_rows):
        if is_muted:
            label.set_color(muted)
    ax.set_ylim(positions[-1] + 0.65, -0.65)
    suffix = "_dark" if dark else ""
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        f"{prefix}{suffix}.svg", metadata={"Date": None, "Description": f"Font: {resolved_font}"}
    )
    fig.savefig(f"{prefix}{suffix}.png", dpi=200, metadata={"Font": resolved_font})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out-prefix", type=Path, required=True)
    parser.add_argument("--no-title", action="store_true", help="omit title and subtitle")
    parser.add_argument("--no-footer", action="store_true", help="omit the simulation footer")
    parser.add_argument("--width", type=float, help="figure width in inches")
    parser.add_argument("--approved-report-sha256", help="owner-approved report SHA-256")
    parser.add_argument(
        "--review-fixture",
        action="store_true",
        help="render a marked fixture outside the repository",
    )
    parser.add_argument(
        "--allow-fallback",
        action="store_true",
        help="allow fallback fonts for fixture rendering, not committed figures",
    )
    args = parser.parse_args()
    if args.review_fixture:
        report = json.loads(args.summary.read_text(encoding="utf-8"))
        if report.get("fixture") != "FIXTURE, not a result" or args.no_footer:
            raise ValueError("Fixture review requires a marked report and visible fixture footer")
        prefix = args.out_prefix.absolute()
        if prefix.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
            raise ValueError("Fixture review output must be outside the repository")
        if any(
            p.is_symlink() or getattr(p, "is_junction", lambda: False)() for p in prefix.parents
        ):
            raise ValueError("Fixture review output cannot traverse links or junctions")
        if any(
            Path(f"{prefix}{suffix}.{extension}").exists()
            or Path(f"{prefix}{suffix}.{extension}").is_symlink()
            for suffix in ("", "_dark")
            for extension in ("svg", "png")
        ):
            raise ValueError("Fixture review outputs must be new files")
    else:
        report = validate_report(args.summary, args.approved_report_sha256)
    with tempfile.TemporaryDirectory(prefix="font-") as directory:
        font_family, resolved_font = tabular_font(directory, args.allow_fallback)
        for dark in (False, True):
            render(
                report,
                args.out_prefix,
                dark,
                font_family=font_family,
                resolved_font=resolved_font,
                no_title=args.no_title,
                no_footer=args.no_footer,
                width=args.width,
            )
        matplotlib.font_manager._get_font.cache_clear()


if __name__ == "__main__":
    main()
