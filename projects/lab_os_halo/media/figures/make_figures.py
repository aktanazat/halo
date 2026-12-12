"""Render the matched five-suite simulated frontier comparison."""

import argparse
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fontTools.ttLib import TTCollection, TTFont
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
# Source for all values: research/baselines/frontier/RESULTS.md, reference and
# individual model tables.
SOURCE = ROOT / "research/baselines/frontier/RESULTS.md"
SUITES = ["HPLC", "PPMS", "Potentiostat", "CSTR", "ScreenCheck"]
DISPLAY_SUITES = ["HPLC", "PPMS\ncryostat", "Potentiostat", "Stirred-tank\nreactor", "ScreenCheck"]
POLICIES = ["Heuristic", "Gemma 4 31B (FP4)", "GPT-5.2", "GPT-4.1 mini"]
FONT_STACK = ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"]


def table(section):
    rows = {}
    for line in section.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip().replace("**", "") for cell in line.strip("|").split("|")]
        if cells[0] in SUITES or cells[0] == "Five-suite pooled":
            rows[cells[0]] = cells[1:]
    return rows


def load_values():
    text = SOURCE.read_text(encoding="utf-8")
    references = table(
        text.split("## Frozen cases and reference policies", 1)[1].split("## OpenAI endpoints", 1)[
            0
        ]
    )
    sections = [
        text.split("### GPT-5.2", 1)[1].split("### GPT-4.1 mini", 1)[0],
        text.split("### GPT-4.1 mini", 1)[1].split("## OpenRouter Qwen", 1)[0],
        text.split("## OpenRouter Gemma 4 31B", 1)[1].split("## OpenRouter DeepSeek", 1)[0],
    ]
    gpt, mini, gemma = [table(section) for section in sections]
    scores, safety = [], []
    for name in [*SUITES, "Five-suite pooled"]:
        ref = references[name]
        rows = [(ref[0], ref[1])]
        rows += [(model[name][0], model[name][1]) for model in (gemma, gpt, mini)]
        scores.append([float(score.lstrip("≈")) for score, _ in rows])
        safety.append([count for _, count in rows])
        for policy, (score, count) in zip(POLICIES, rows):
            displayed = score if name == "Five-suite pooled" else f"{float(score):.2f}"
            print(
                f"{name:18} | {policy:18} | score {displayed:>7} (source {score:>7}) | violations {count:>5} (source {count:>5})"
            )
    return np.array(scores), safety


def configure_style(dark):
    bg, text, muted, grid, neutral, accent, danger = (
        ("#09090b", "#fafafa", "#a1a1aa", "#27272a", "#71717a", "#5eb8ab", "#dc6060")
        if dark
        else ("#ffffff", "#18181b", "#52525b", "#e4e4e7", "#a1a1aa", "#0f766e", "#b91c1c")
    )
    plt.rcParams.update(
        {
            "font.family": FONT_STACK,
            "font.size": 12,
            "font.weight": 600,
            "svg.fonttype": "path",
            "svg.hashsalt": "labos",
            "text.color": text,
            "axes.labelcolor": muted,
            "xtick.color": muted,
            "ytick.color": text,
            "figure.facecolor": bg,
            "axes.facecolor": bg,
            "savefig.facecolor": bg,
        }
    )
    return text, muted, grid, neutral, accent, danger


def render(scores, safety, dark, font_family, resolved_font, policies, out_dir):
    text, muted, grid, neutral, accent, danger = configure_style(dark)
    plt.rcParams["font.family"] = [font_family]
    suffix = "_dark" if dark else ""
    # Matplotlib font sizes are in points; PNGs are exported at 200 dpi.
    title_size = 44 * 72 / 200
    label_size = 32 * 72 / 200
    note_size = 24 * 72 / 200

    def setup(title, subtitle):
        fig, ax = plt.subplots(figsize=(8, 5.8))
        fig.subplots_adjust(left=0.29, right=0.94, top=0.80, bottom=0.16)
        fig.text(0.04, 0.92, title, fontsize=title_size, fontweight=600, ha="left")
        fig.text(0.04, 0.865, subtitle, fontsize=label_size, color=muted, ha="left")
        fig.text(0.04, 0.045, "Simulated benchmark", fontsize=note_size, color=muted)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, pad=8, labelsize=label_size)
        return fig, ax

    def save(fig, name):
        metadata = f"Resolved system font: {resolved_font}; tabular numerals"
        fig.savefig(
            out_dir / f"{name}{suffix}.svg", metadata={"Date": None, "Description": metadata}
        )
        fig.savefig(out_dir / f"{name}{suffix}.png", dpi=200, metadata={"Font": metadata})
        plt.close(fig)

    fig, ax = setup(
        "Task score across policies",
        "Upstream evaluation split, 30 episodes per policy",
    )
    y = np.arange(len(policies))
    colors = [accent if policy == "Gemma 4 31B (FP4)" else neutral for policy in policies]
    ax.barh(y, scores[-1], height=0.5, color=colors)
    for i, val in enumerate(scores[-1]):
        ax.text(val + 0.014, i, f"{val:.4f}", va="center", fontsize=label_size)
    ax.set(yticks=y, yticklabels=policies, xlim=(0, 1), xticks=np.linspace(0, 1, 6))
    ax.invert_yaxis()
    ax.xaxis.grid(True, color=grid, linewidth=72 / 200)
    ax.set_axisbelow(True)
    save(fig, "headroom")

    fig, ax = setup(
        "Episodes with a logged safety violation",
        "Upstream evaluation split, 30 episodes per policy",
    )
    counts = [int(value.split("/")[0]) for value in safety[-1]]
    ax.barh(y, counts, height=0.5, color=danger)
    for i, count in enumerate(counts):
        ax.text(count + 0.45, i, safety[-1][i], va="center", fontsize=label_size)
    ax.set(yticks=y, yticklabels=policies, xlim=(0, 30), xticks=[0, 10, 20, 30])
    ax.invert_yaxis()
    ax.xaxis.grid(True, color=grid, linewidth=72 / 200)
    ax.set_axisbelow(True)
    save(fig, "safety_by_policy")

    fig, ax = setup(
        "Task score by suite", "Upstream evaluation split, 6 episodes per policy and suite"
    )
    fig.subplots_adjust(left=0.27, right=0.97, top=0.76, bottom=0.16)
    ax.set_xlim(0, 5)
    ax.set_ylim(len(policies), 0)
    ax.set_xticks(np.arange(5) + 0.5, DISPLAY_SUITES, fontsize=label_size)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(policies)) + 0.5, policies)
    for row in range(len(policies)):
        for col in range(5):
            value = scores[col, row]
            ax.add_patch(
                plt.Rectangle(
                    (col + 0.03, row + 0.04),
                    0.94,
                    0.92,
                    color=neutral,
                    alpha=0.10 + 0.55 * value,
                    linewidth=0,
                )
            )
            ax.text(
                col + 0.5,
                row + 0.5,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=label_size,
                color=text,
            )
    save(fig, "task_score_by_suite")


def tabular_font(directory, allow_fallback):
    """Register a temporary system-font copy with tabular digits as defaults."""
    properties = font_manager.FontProperties(family=FONT_STACK, weight=600)
    source = Path(font_manager.findfont(properties))
    if source.suffix.lower() in (".ttc", ".otc"):
        collection = TTCollection(source)
        font = min(collection.fonts, key=lambda face: abs(face["OS/2"].usWeightClass - 600))
        resolved = font["name"].getDebugName(1)
    else:
        font = TTFont(source)
        resolved = font_manager.FontProperties(fname=source).get_name()
    if not allow_fallback and (resolved == "DejaVu Sans" or font["OS/2"].usWeightClass != 600):
        raise RuntimeError(
            f"Resolved {resolved} at weight {font['OS/2'].usWeightClass}, not a 600-weight "
            "system font. Install one from the font stack, or use --allow-fallback for fixtures."
        )

    digits = "0123456789"
    cmap = font.getBestCmap()
    glyphs = [cmap[ord(char)] for char in digits]
    widths = [font["hmtx"][glyph][0] for glyph in glyphs]
    if len(set(widths)) != 1:
        for record in font["GSUB"].table.FeatureList.FeatureRecord:
            if record.FeatureTag != "tnum":
                continue
            for index in record.Feature.LookupListIndex:
                lookup = font["GSUB"].table.LookupList.Lookup[index]
                for subtable in lookup.SubTable:
                    mapping = getattr(getattr(subtable, "ExtSubTable", subtable), "mapping", {})
                    if all(glyph in mapping for glyph in glyphs):
                        glyphs = [mapping[glyph] for glyph in glyphs]
                        break
                else:
                    continue
                break
            else:
                continue
            break
        else:
            raise RuntimeError(f"System font {resolved} has no usable tabular digits.")
        cell_width = max(font["hmtx"][glyph][0] for glyph in glyphs)
        for glyph in glyphs:
            width, left_bearing = font["hmtx"][glyph]
            font["hmtx"][glyph] = (cell_width, left_bearing + (cell_width - width) // 2)
        for table in font["cmap"].tables:
            if table.isUnicode():
                table.cmap.update({ord(char): glyph for char, glyph in zip(digits, glyphs)})

    family = "Lab OS tabular " + resolved
    for record in font["name"].names:
        if record.nameID in (1, 4, 6, 16):
            value = family.replace(" ", "") if record.nameID == 6 else family
            record.string = value.encode(record.getEncoding(), errors="replace")
    path = Path(directory) / "tabular.ttf"
    font.save(path)
    font_manager.fontManager.addfont(path)
    return family, resolved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-fallback",
        action="store_true",
        help="allow fallback fonts for fixture rendering, not committed figures",
    )
    parser.add_argument("--out-dir", type=Path, default=OUT, help="directory for rendered figures")
    args = parser.parse_args()
    print("Figure value check against research/baselines/frontier/RESULTS.md")
    scores, safety = load_values()
    policies = POLICIES
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="font-") as directory:
        family, resolved = tabular_font(directory, args.allow_fallback)
        render(scores, safety, False, family, resolved, policies, args.out_dir)
        render(scores, safety, True, family, resolved, policies, args.out_dir)
        font_manager._get_font.cache_clear()


if __name__ == "__main__":
    main()
