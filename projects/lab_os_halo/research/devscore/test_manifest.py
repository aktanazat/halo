"""Composition, label and seed separation of the 20-case devscore manifest.

devscore ranks checkpoints during development. It is a development set, not a held-out
benchmark: its seeds are disjoint from every documented training, development and sealed
seed range, but its families recur in training (CSTR excepted, see ``STRATA``).

Sealed manifests are never opened here. Their seed windows are the documented constants in
``DOCUMENTED_RANGES``; the frozen, public ``final_holdout.json`` is the only holdout file read.
Assertions compare counts, never raw seed sets.

``build()`` is the builder. Run it with the pinned Lab OS checkout and its ``src`` directory on
PYTHONPATH (it needs numpy, Pillow and SciPy, like ``research/holdout/build_manifest.py``):

    python research/devscore/test_manifest.py > manifest.json
"""

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parents[1]
HOLDOUT = REPOSITORY / "research" / "holdout"
SOURCE_PIN = REPOSITORY / "evals" / "halo" / "source_pin.py"
MANIFEST = ROOT / "manifest.json"
MANIFEST_SHA256 = "8203a8452c19e51ab1959e310be264e5d412f616a756c3f9b58de06a8c07b348"

COMMIT = "d5855c499ed4e601e1377a991d942e25f4689545"
SCHEMA = "labos.devscore_manifest.v1"
GRADE_VERSION = "upstream-v1"
DIFFICULTY = "standard"
POLICY_SEED = 0
LABEL = "preliminary, public self-test subset, 20 cases, seed 0"

# One search window for every case: above every documented range, after the sealed
# supplement's exclusive bound of 18,000,000, and below the 20,000,000 simulator namespace limit.
WINDOW = (18_001_000, 19_000_000)
COMPOSITION = {"hplc": 2, "ppms": 2, "potentiostat": 2, "cstr": 2, "screencheck": 12}
STRATUM_SIZES = {"text": 6, "cstr": 2, "screencheck": 12}
APP_QUOTA = 4
CELL_CAP = 2
TEXT_SEARCH_LIMIT = 1_000

# Documented seed namespaces as [start, last + 1). Sources: competition/DATA_AUDIT.md,
# research/holdout/README.md, research/holdout/SEALED_PRIVATE.md (ranges only),
# research/holdout/build_manifest.py (search windows) and train/sft docs.
DOCUMENTED_RANGES = {
    "rl_text_train": (0, 4_000),
    "gui_train": (0, 600),
    "trace_generator_train": (1_000_000, 10_000_000),
    "dataset_eval": (10_000_000, 10_000_120),
    "final_holdout_window": (11_000_000, 11_100_000),
    "sealed_v1_window": (15_000_000, 15_100_000),
    "sealed_v2_draw": (16_000_000, 17_000_000),
    "sealed_text_supplement_draw": (17_000_000, 18_000_000),
}
# The default Halo/baseline harness: 10,000,000 + 1,000 * outer_seed + episode_index.
# Outer seeds 0-2 with four episodes are the 12 default evaluation seeds per suite; the grid
# below also covers outer seeds 3-5 (the documented baseline and PR 9 groups).
HALO_EVAL_12 = frozenset(
    10_000_000 + 1_000 * outer + index for outer in range(3) for index in range(4)
)
BASELINE_GRID = frozenset(
    10_000_000 + 1_000 * outer + index for outer in range(6) for index in range(4)
)

STRATA = {
    "text": "HPLC, PPMS and potentiostat, two each. Families recur in training.",
    "screencheck": (
        "Twelve GUI cases in the three training apps. Families recur in GUI training. "
        "The eval-only cstr_monitor app is excluded."
    ),
    "cstr": (
        "Two CSTR physics cases, reported separately. The CSTR family is eval-only in the "
        "documented recipes."
    ),
}
SELECTION = [
    "All simulator seeds come from one window, [18,001,000, 19,000,000), above every "
    "documented training, development and sealed seed range and the frozen final_holdout. "
    "The window was fixed before any case was generated.",
    "Text suites in the order HPLC, PPMS, potentiostat, CSTR take two consecutive unused "
    "seeds each from the window start. HPLC, PPMS and potentiostat skip seeds whose "
    "simulator state is in the sealed v2 reserved cell (research/holdout/reserve_v2.py).",
    "ScreenCheck scans the seeds after the last text seed upward and keeps the naturally "
    "drawn eval-split app and fault, never forcing either. It keeps only the three training "
    "apps, skips the sealed v2 reserved cell (a training app with hidden_modal), and takes at "
    "most four per app and two per app and fault cell until twelve are chosen.",
    "No goal text, prompt, score or rollout was used to choose any case.",
]
LIMITATIONS = [
    "Seed separation is verified only against documented ranges and the frozen final_holdout. "
    "The seeds an actual training run consumed are not recorded, and mixed-batch calibration "
    "seeds are unrecorded.",
    "Seed separation does not prove novelty or semantic independence: HPLC, PPMS, "
    "potentiostat and ScreenCheck families, prompt templates and screens recur in training.",
    "CSTR physics is eval-only in the documented recipes. The two CSTR cases are a separate "
    "stratum (cstr); report them "
    "apart from the other 18 cases.",
    "Checkpoint ranking only. Twenty cases are not a held-out benchmark, and a result here "
    "is not evidence about the final or sealed holdouts.",
]


def canonical_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode(
        "utf-8"
    )


def build():
    """Replay the selection rule on the pinned simulator and return the manifest."""
    import lab_os.screencheck.env as screencheck_env  # noqa: F401  (fail early if absent)

    sys.path.insert(0, str(HOLDOUT))
    try:
        from build_manifest import check_disjoint, check_source, item
        from reserve_v2 import reserved_gui, reserved_text
    finally:
        sys.path.remove(str(HOLDOUT))
    from lab_os.screencheck.env import TRAIN_APPS, ScreenCheckEnv

    check_source()
    episodes = []
    seed = WINDOW[0]
    for suite in ("hplc", "ppms", "potentiostat", "cstr"):
        for _ in range(COMPOSITION[suite]):
            while suite != "cstr" and reserved_text(suite, seed):
                seed += 1
                if seed >= WINDOW[0] + TEXT_SEARCH_LIMIT:
                    raise ValueError("Text seed search exhausted")
            stratum = "cstr" if suite == "cstr" else "text"
            episodes.append({**item(suite, seed, {}), "stratum": stratum})
            seed += 1
    apps, cells = Counter(), Counter()
    for seed in range(seed, WINDOW[1]):
        env = ScreenCheckEnv()
        app = env.reset(seed, DIFFICULTY, split="eval")["app"]
        fault = env._fault
        if app not in TRAIN_APPS or reserved_gui(app, fault):
            continue
        if apps[app] >= APP_QUOTA or cells[(app, fault)] >= CELL_CAP:
            continue
        case = {"app": app, "fault": fault}
        episodes.append({**item("screencheck", seed, case), "stratum": "screencheck"})
        apps[app] += 1
        cells[(app, fault)] += 1
        if sum(apps.values()) == COMPOSITION["screencheck"]:
            break
    else:
        raise ValueError("ScreenCheck seed search exhausted")
    check_disjoint(episodes)
    if Counter(episode["suite"] for episode in episodes) != COMPOSITION:
        raise ValueError("Unexpected devscore composition")
    return {
        "schema": SCHEMA,
        "label": LABEL,
        "policy_seed": POLICY_SEED,
        "lab_os_commit": COMMIT,
        "grade_version": GRADE_VERSION,
        "difficulty": DIFFICULTY,
        "max_turns": 60,
        "sampling": {"temperature": 0, "top_p": None, "max_tokens": 4096},
        "strata": STRATA,
        "selection": SELECTION,
        "limitations": LIMITATIONS,
        "episodes": episodes,
    }


def load():
    return json.loads(MANIFEST.read_bytes())


def seeds():
    return [episode["episode_seed"] for episode in load()["episodes"]]


def overlap_count(values, forbidden):
    """Count collisions without leaving the colliding values in an assertion message."""
    return sum(1 for value in values if value in forbidden)


def test_bytes_schema_label_and_pinned_fields():
    raw = MANIFEST.read_bytes()
    manifest = json.loads(raw)
    assert raw == canonical_bytes(manifest)
    assert hashlib.sha256(raw).hexdigest() == MANIFEST_SHA256
    assert manifest["schema"] == SCHEMA
    assert manifest["label"] == LABEL
    assert LABEL == f"preliminary, public self-test subset, {len(manifest['episodes'])} cases, seed 0"
    assert manifest["policy_seed"] == POLICY_SEED == 0
    assert manifest["lab_os_commit"] == COMMIT
    assert manifest["grade_version"] == GRADE_VERSION
    assert manifest["difficulty"] == DIFFICULTY
    assert manifest["max_turns"] == 60
    assert manifest["sampling"] == {"temperature": 0, "top_p": None, "max_tokens": 4096}
    assert manifest["strata"] == STRATA
    assert manifest["selection"] == SELECTION
    assert manifest["limitations"] == LIMITATIONS


def test_label_never_claims_exclusion_from_actual_training():
    text = json.dumps(load(), ensure_ascii=False).replace(json.dumps(LABEL)[1:-1], "")
    text = text.lower()
    for phrase in (
        "excluded from training",
        "never seen",
        "never trained",
        "not in training",
        "unseen",
        "held out of training",
    ):
        assert phrase not in text
    assert "not prove novelty or semantic independence" in text
    assert "not recorded" in text
    assert "unrecorded" in text


def test_composition_and_separate_cstr_stratum():
    episodes = load()["episodes"]
    assert len(episodes) == 20
    assert Counter(episode["suite"] for episode in episodes) == COMPOSITION
    assert "manual2driver" not in {episode["suite"] for episode in episodes}
    assert Counter(episode["stratum"] for episode in episodes) == STRATUM_SIZES
    assert {episode["suite"] for episode in episodes if episode["stratum"] == "cstr"} == {"cstr"}
    assert all(
        episode["stratum"] != "cstr" for episode in episodes if episode["suite"] != "cstr"
    )
    assert all(episode["case"] == {} for episode in episodes if episode["suite"] != "screencheck")


def test_screencheck_cases_use_training_apps_without_forcing():
    gui = [e for e in load()["episodes"] if e["suite"] == "screencheck"]
    apps = Counter(e["case"]["app"] for e in gui)
    cells = Counter((e["case"]["app"], e["case"]["fault"]) for e in gui)
    assert all(set(e["case"]) == {"app", "fault"} for e in gui)
    assert len(apps) == 3 and set(apps.values()) == {APP_QUOTA}
    assert "cstr_monitor" not in apps
    assert max(cells.values()) <= CELL_CAP
    assert all(e["case"]["fault"] != "hidden_modal" for e in gui)


def test_manifest_loads_with_the_scorer_validator():
    spec = importlib.util.spec_from_file_location("devscore_source_pin", SOURCE_PIN)
    source_pin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source_pin)
    assert source_pin.LAB_OS_COMMIT == COMMIT
    manifest, digest = source_pin.load_manifest(MANIFEST, MANIFEST_SHA256)
    assert digest == MANIFEST_SHA256
    assert len(manifest["episodes"]) == 20
    with pytest.raises(ValueError):
        source_pin.load_manifest(MANIFEST, "0" * 64)


def test_ids_seeds_and_window():
    episodes = load()["episodes"]
    values = [episode["episode_seed"] for episode in episodes]
    assert all(type(value) is int for value in values)
    assert len(set(values)) == len(values) == 20
    assert [episode["id"] for episode in episodes] == [
        f"{episode['suite']}-{episode['episode_seed']}" for episode in episodes
    ]
    assert len({episode["id"] for episode in episodes}) == 20
    assert min(values) >= WINDOW[0]
    assert max(values) < WINDOW[1]
    assert WINDOW[1] <= 20_000_000


def test_window_is_above_every_documented_range():
    assert WINDOW[0] >= max(high for _, high in DOCUMENTED_RANGES.values())
    assert max(BASELINE_GRID) < min(seeds()) and HALO_EVAL_12 <= BASELINE_GRID


@pytest.mark.parametrize("name", sorted(DOCUMENTED_RANGES))
def test_disjoint_from_documented_ranges(name):
    low, high = DOCUMENTED_RANGES[name]
    count = overlap_count(seeds(), range(low, high))
    assert count == 0, name


@pytest.mark.parametrize("name", ["halo_eval_12", "baseline_grid"])
def test_disjoint_from_halo_eval_seeds(name):
    forbidden = {"halo_eval_12": HALO_EVAL_12, "baseline_grid": BASELINE_GRID}[name]
    assert len(HALO_EVAL_12) == 12
    count = overlap_count(seeds(), forbidden)
    assert count == 0, name


def test_disjoint_from_frozen_final_holdout():
    data = (HOLDOUT / "final_holdout.json").read_bytes()
    recorded = (HOLDOUT / "final_holdout.sha256").read_text(encoding="ascii").split()[0]
    assert hashlib.sha256(data).hexdigest() == recorded
    final = json.loads(data)["episodes"]
    assert len(final) == 92
    seed_count = overlap_count(seeds(), {episode["episode_seed"] for episode in final})
    id_count = overlap_count(
        (episode["id"] for episode in load()["episodes"]), {episode["id"] for episode in final}
    )
    assert seed_count == 0
    assert id_count == 0


def test_selection_replays_on_pinned_simulator(monkeypatch):
    for module in ("lab_os", "numpy", "PIL", "scipy"):
        pytest.importorskip(module)
    if shutil.which("git") is None or subprocess.run(["git", "rev-parse", "--git-dir"], cwd=REPOSITORY, capture_output=True).returncode != 0:
        pytest.skip("needs a git checkout (the pinned simulator revision is read from git); this tree has no .git")
    monkeypatch.syspath_prepend(str(HOLDOUT))
    from build_manifest import SourceRevisionMismatch

    try:
        actual = build()
    except SourceRevisionMismatch as exc:
        pytest.skip(str(exc))
    assert canonical_bytes(actual) == MANIFEST.read_bytes()


if __name__ == "__main__":
    sys.stdout.buffer.write(canonical_bytes(build()))
