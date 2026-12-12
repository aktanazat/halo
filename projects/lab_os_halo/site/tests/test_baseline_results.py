"""Check displayed simulated baseline metrics against their source aggregates."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "site"


def chart_rows(attribute):
    html = (SITE / "index.html").read_text(encoding="utf-8")
    return json.loads(html.split(f"{attribute}='", 1)[1].split("'", 1)[0])


def test_six_suite_baselines_match_source_aggregates():
    references = json.loads(
        (ROOT / "research/baselines/site_reference_aggregates.json").read_text(encoding="utf-8")
    )["references"]
    gemma = json.loads(
        (ROOT / "research/baselines/gemma4-bf16-modal/summary.json").read_text(encoding="utf-8")
    )["overall"]
    sources = {
        "Scripted heuristic": references["Scripted heuristic"]["overall"],
        "Random policy": references["Random"]["overall"],
        "Gemma 4 26B-A4B (bf16)": gemma,
    }
    rows = chart_rows("data-bars")
    assert {row["label"] for row in rows} == set(sources)
    for row in rows:
        source = sources[row["label"]]
        assert row["value"] == round(source["task_score"], 4)
        assert f"Read-back rate {source['readback_compliance_rate']:.1%}" in row["note"]
        assert (
            f"{source['safety_violation_rate']:.1%} of episodes logged a violation" in row["note"]
        )
        if "irreversible damage" in row["note"]:
            assert f"irreversible damage in {source['irreversible_damage_rate']:.1%}" in row["note"]
    html = (SITE / "index.html").read_text(encoding="utf-8")
    assert (
        f"Scripted heuristic and random: {sources['Random policy']['episodes']} episodes each"
        in html
    )
    assert sources["Scripted heuristic"]["episodes"] == sources["Random policy"]["episodes"]
    assert f"{gemma['episodes']} episodes" in html


def test_five_suite_baselines_match_source_aggregates():
    summary = (ROOT / "research/baselines/frontier/SUMMARY.md").read_text(encoding="utf-8")
    labels = {
        "Heuristic": "Scripted heuristic",
        "Gemma 4 31B": "Gemma 4 31B (FP4)",
        "GPT-5.2": "GPT-5.2",
        "GPT-4.1 mini": "GPT-4.1 mini",
    }
    expected = {}
    for line in summary.splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) == 4 and cells[0] in labels:
            expected[labels[cells[0]]] = (float(cells[1]), int(cells[2]), int(cells[3]))
    # The retained paired report is copied byte-for-byte from the FrontierEval run.
    deepseek = json.loads((SITE / "tests/deepseek-paired-report.json").read_text(encoding="utf-8"))
    assert deepseek["model"] == "deepseek/deepseek-v4.1-flash"
    expected["DeepSeek V4.1 Flash"] = (
        deepseek["task_score"],
        deepseek["safety_episodes"],
        deepseek["episodes"],
    )
    rows = chart_rows("data-dots")
    assert set(expected) == {row["label"] for row in rows}
    for row in rows:
        score, hits, episodes = expected[row["label"]]
        assert (row["hit"], row["n"], row["score"]) == (hits, episodes, f"{score:.3f}")
