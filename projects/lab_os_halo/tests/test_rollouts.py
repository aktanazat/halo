"""Expert-iteration sampler: the keep filter and the refusal of evaluation cases.

CPU only. Every case, seed and manifest here is synthetic and built in a temporary directory;
nothing reads research/holdout, a model, a GPU or the simulator.
"""

from __future__ import annotations

import base64
import copy
import dataclasses
import hashlib
import importlib.util
import itertools
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_sample():
    spec = importlib.util.spec_from_file_location(
        "labos_rollouts_sample", ROOT / "train" / "rollouts" / "sample.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve string annotations through sys.modules
    spec.loader.exec_module(module)
    return module


sample = _load_sample()

FAULT = {"fault_id": "scripted", "fault_type": "drift", "onset_step": 1, "magnitude": 0.7}
EVAL_SEED = 12_345_670  # made-up evaluation seeds for the synthetic manifests


@pytest.fixture(autouse=True)
def no_real_holdout(tmp_path, monkeypatch):
    """A test that forgets to pass a holdout directory finds none; it never reads research/holdout."""
    monkeypatch.setattr(sample, "HOLDOUT_DIR", tmp_path / "no-holdout")


def cell(suite="hplc", seed=9_000_001, kind="fit"):
    faults = (dict(FAULT),) if kind == "recovery" else ()
    return sample.Cell(suite, seed, "standard", kind, faults)


def forged(**fields):
    """A Cell that skipped construction, as a corrupted plan or stored record could produce."""
    base = cell()
    result = sample.Cell.__new__(sample.Cell)
    for name in ("suite", "seed", "difficulty", "kind", "faults"):
        object.__setattr__(result, name, fields.get(name, getattr(base, name)))
    return result


def three_cells():
    return [
        cell("hplc", 9_000_001),
        cell("ppms", 9_000_002, "recovery"),
        cell("potentiostat", 9_000_003),
    ]


# --------------------------------------------------------------------------------------------------
# Structural gate: evaluation suites, seeds and faults can never become a cell
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("suite", "message"),
    [
        ("cstr", "evaluation-only"),
        ("manual2driver", "not supported"),
        ("gc", "unknown suite"),
        ("", "unknown suite"),
        (None, "unknown suite"),
    ],
)
def test_non_training_suites_are_refused(suite, message):
    with pytest.raises(sample.HoldoutError, match=message):
        sample.check_cell(suite, 9_000_000)
    with pytest.raises(sample.HoldoutError, match=message):
        sample.Cell(suite, 9_000_000)
    with pytest.raises(sample.HoldoutError, match=message):
        sample.make_cell(suite, 9_000_000)


@pytest.mark.parametrize("suite", ["hplc", "ppms", "potentiostat", "screencheck"])
@pytest.mark.parametrize("seed", [1_000_000, 9_999_999])
def test_training_namespace_edges_are_accepted(suite, seed):
    assert sample.Cell(suite, seed).id == f"{suite}-{seed}"


@pytest.mark.parametrize("seed", [999_999, 0, -1, 10_000_000, 10_000_001, 15_000_001])
def test_seeds_outside_the_training_namespace_are_refused(seed):
    with pytest.raises(sample.HoldoutError, match="outside the training namespace"):
        sample.Cell("hplc", seed)
    with pytest.raises(sample.HoldoutError, match="outside the training namespace"):
        sample.make_cell("ppms", seed)


@pytest.mark.parametrize("seed", [True, 9_000_000.0, "9000000", None])
def test_seeds_that_are_not_integers_are_refused(seed):
    with pytest.raises(sample.HoldoutError, match="integer"):
        sample.Cell("hplc", seed)


@pytest.mark.parametrize(("suite", "fault_type"), sorted(sample.RESERVED.items()))
def test_reserved_faults_are_refused(suite, fault_type):
    reserved = {**FAULT, "fault_type": fault_type}
    with pytest.raises(sample.HoldoutError, match="reserved for evaluation"):
        sample.Cell(suite, 9_000_001, "standard", "recovery", (reserved,))


def test_the_reserved_fault_names_are_the_preregistered_exclusions():
    assert sample.RESERVED == {
        "hplc": "pump_air_bubble",
        "ppms": "stuck_switch_heater",
        "potentiostat": "ir_overload",
    }


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"difficulty": "hard"}, "unknown difficulty"),
        ({"difficulty": None}, "unknown difficulty"),
        ({"kind": "refusal_then_fit"}, "unknown cell kind"),
        ({"kind": "fit", "faults": (FAULT,)}, "a fit cell has no scripted fault"),
        ({"kind": "recovery", "faults": ()}, "a fit cell has no scripted fault"),
        ({"kind": "recovery", "faults": (FAULT, FAULT)}, "a fit cell has no scripted fault"),
    ],
)
def test_cell_shape_is_checked(fields, message):
    arguments = {"suite": "hplc", "seed": 9_000_001, "difficulty": "standard", "kind": "fit"}
    with pytest.raises(sample.HoldoutError, match=message):
        sample.Cell(**{**arguments, **fields})


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param({**FAULT, "magnitude": 0}, id="magnitude-zero"),
        pytest.param({**FAULT, "magnitude": 1.5}, id="magnitude-above-one"),
        pytest.param({**FAULT, "magnitude": -0.1}, id="magnitude-negative"),
        pytest.param({**FAULT, "magnitude": float("nan")}, id="magnitude-nan"),
        pytest.param({**FAULT, "magnitude": True}, id="magnitude-bool"),
        pytest.param({**FAULT, "magnitude": "0.7"}, id="magnitude-string"),
        pytest.param({**FAULT, "onset_step": True}, id="onset-bool"),
        pytest.param({**FAULT, "onset_step": -1}, id="onset-negative"),
        pytest.param({**FAULT, "onset_step": 1.5}, id="onset-float"),
        pytest.param({**FAULT, "fault_id": 3}, id="fault-id-int"),
        pytest.param({**FAULT, "fault_type": None}, id="fault-type-none"),
        pytest.param({k: v for k, v in FAULT.items() if k != "magnitude"}, id="missing-key"),
        pytest.param({**FAULT, "extra": 1}, id="extra-key"),
        pytest.param("drift", id="not-a-dict"),
    ],
)
def test_malformed_faults_are_refused(fault):
    with pytest.raises(sample.HoldoutError, match="malformed scripted fault"):
        sample.Cell("hplc", 9_000_001, "standard", "recovery", (fault,))


def test_a_validated_cell_cannot_become_an_evaluation_cell():
    valid = cell()
    with pytest.raises(dataclasses.FrozenInstanceError):
        valid.suite = "cstr"
    with pytest.raises(dataclasses.FrozenInstanceError):
        valid.seed = 10_000_000


def test_a_cell_keeps_its_own_copy_of_the_fault():
    fault = dict(FAULT)
    recovery = sample.Cell("hplc", 9_000_001, "standard", "recovery", (fault,))
    fault["fault_type"] = "pump_air_bubble"
    assert recovery.faults[0]["fault_type"] == "drift"
    sample.check_cells([recovery])


def test_cell_records_round_trip_and_reject_foreign_shapes():
    for original in (cell(), cell("ppms", 9_000_002, "recovery")):
        record = json.loads(json.dumps(original.as_dict()))
        assert sample.Cell.from_dict(record) == original
    record = cell().as_dict()
    for broken in (
        {**record, "extra": 1},
        {k: v for k, v in record.items() if k != "kind"},
        {**record, "faults": ()},
        [record],
        None,
    ):
        with pytest.raises(sample.HoldoutError, match="malformed cell record"):
            sample.Cell.from_dict(broken)
    with pytest.raises(sample.HoldoutError, match="outside the training namespace"):
        sample.Cell.from_dict({**record, "seed": 10_000_000})
    with pytest.raises(sample.HoldoutError, match="evaluation-only"):
        sample.Cell.from_dict({**record, "suite": "cstr"})


def test_check_cells_refuses_empty_duplicate_and_foreign_plans():
    with pytest.raises(sample.HoldoutError, match="no cells to sample"):
        sample.check_cells([])
    with pytest.raises(sample.HoldoutError, match="Cell instances"):
        sample.check_cells([cell().as_dict()])
    with pytest.raises(sample.HoldoutError, match="duplicate cell id or seed"):
        sample.check_cells([cell(), cell()])
    with pytest.raises(sample.HoldoutError, match="duplicate cell id or seed"):
        sample.check_cells([cell("hplc", 9_000_001), cell("ppms", 9_000_001)])
    sample.check_cells(three_cells())


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"suite": "cstr"}, "evaluation-only"),
        ({"suite": "screencheck", "seed": 10_000_000}, "outside the training namespace"),
        ({"suite": "screencheck", "kind": "recovery"}, "fit cell with no scripted fault"),
        (
            {"suite": "screencheck", "kind": "recovery", "faults": (dict(FAULT),)},
            "fit cell with no scripted fault",
        ),
        ({"suite": "screencheck", "faults": (dict(FAULT),)}, "fit cell with no scripted fault"),
        ({"seed": 10_000_000}, "outside the training namespace"),
        ({"seed": 10_000_042}, "outside the training namespace"),
        (
            {
                "kind": "recovery",
                "faults": ({**FAULT, "fault_type": "pump_air_bubble"},),
            },
            "reserved for evaluation",
        ),
    ],
)
def test_forged_cells_are_refused_by_every_gate_before_the_simulator(monkeypatch, fields, message):
    def simulator(*args, **kwargs):
        raise AssertionError("the simulator was reached for a refused cell")

    monkeypatch.setattr(sample, "require_halo", simulator)
    monkeypatch.setattr(sample, "_halo_env", simulator)
    bad = forged(**fields)
    for gate in (sample.open_task, sample.planning_task):
        with pytest.raises(sample.HoldoutError, match=message):
            gate(bad)
    with pytest.raises(sample.HoldoutError, match=message):
        sample.check_cells([bad])
    with pytest.raises(sample.HoldoutError, match=message):
        sample.cells_sha256([bad]) and sample.manifest_gate([bad], None, None)


def test_make_cell_is_deterministic_and_stays_in_the_training_namespace():
    for suite in (*sample.SUITES, *sample.VISUAL):
        for seed in range(9_000_000, 9_000_012):
            first, again = sample.make_cell(suite, seed), sample.make_cell(suite, seed)
            assert first == again
            assert first.kind == "fit" and first.faults == ()
            assert first.difficulty in ("easy", "standard", "adversarial")
            assert 1_000_000 <= first.seed < 10_000_000


# --------------------------------------------------------------------------------------------------
# Holdout manifest gate, attestation and CLI, on synthetic manifests
# --------------------------------------------------------------------------------------------------


def entry(suite, seed, case_id=None):
    return {"id": case_id or f"{suite}-{seed}", "suite": suite, "seed": seed}


def stub_loader(episodes, difficulty):
    """check_overlap.load_eval stand-in: the gate needs only id, suite and seed per entry."""
    assert difficulty == "standard"
    return [dict(item) for item in episodes]


def synthetic_holdout(directory, *, extra=None, skip=(), commit=None, seed_list=None, seeds=True):
    """Four manifests of made-up evaluation cases and a seed list, in a temporary directory."""
    directory.mkdir(parents=True, exist_ok=True)
    extra = extra or {}
    for index, name in enumerate(sample.MANIFESTS):
        if name in skip:
            continue
        episodes = [
            entry("hplc", EVAL_SEED + 2 * index),
            entry("ppms", EVAL_SEED + 2 * index + 1),
            *extra.get(name, []),
        ]
        manifest = {
            "lab_os_commit": commit or sample.COMMIT,
            "difficulty": "standard",
            "episodes": episodes,
        }
        (directory / name).write_text(json.dumps(manifest), encoding="utf-8")
    if seeds:
        listed = (
            seed_list if seed_list is not None else {"sealed": [EVAL_SEED + 100, EVAL_SEED + 101]}
        )
        (directory / sample.SEED_LIST).write_text(json.dumps(listed), encoding="utf-8")
    return directory


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gate(directory, cells=None):
    return sample.manifest_gate(cells or three_cells(), directory, stub_loader)


def test_a_disjoint_plan_passes_and_attests_only_pass_fail_facts(tmp_path):
    directory = synthetic_holdout(tmp_path / "holdout")
    cells = three_cells()
    attestation = gate(directory, cells)
    assert set(attestation) == sample.ATTESTATION_KEYS
    assert attestation["passed"] is True
    assert attestation["counts"] == dict.fromkeys(sample.COUNT_KEYS, 0)
    assert attestation["cells"] == 3
    sample.verify_attestation(attestation, cells)
    sample.verify_attestation(attestation, reversed(cells))
    text = json.dumps(attestation)
    assert "diagnostics" not in attestation
    assert not any(str(EVAL_SEED + offset) in text for offset in (*range(8), 100, 101))
    # SEALED.md prints no hash here, so no manifest or seed-list hash is exported.
    assert set(attestation["manifests"]) == set(sample.MANIFESTS)
    assert all(value is None for value in attestation["manifests"].values())
    assert attestation["seed_list_sha256"] is None


def test_only_hashes_already_printed_in_the_public_record_are_exported(tmp_path):
    directory = synthetic_holdout(tmp_path / "holdout")
    first = sample.MANIFESTS[0]
    (directory / "SEALED.md").write_text(
        f"final: {digest(directory / first)}\nseed list: {digest(directory / sample.SEED_LIST)}\n"
        f"unrelated: {'ab' * 32}\n",
        encoding="utf-8",
    )
    attestation = gate(directory)
    assert attestation["manifests"][first] == digest(directory / first)
    assert all(value is None for name, value in attestation["manifests"].items() if name != first)
    assert attestation["seed_list_sha256"] == digest(directory / sample.SEED_LIST)
    sample.verify_attestation(attestation, three_cells())


def test_the_sealed_derived_record_is_kept_apart_from_the_attestation(tmp_path):
    directory = synthetic_holdout(tmp_path / "holdout")
    attestation, local, evaluation = sample._manifest_check(three_cells(), directory, stub_loader)
    assert local["do_not_export"] is True and local["schema"] == sample.LOCAL_SCHEMA
    assert set(local["manifests"]) == set(sample.MANIFESTS)
    assert local["evaluation_entries"] == len(evaluation) == 8
    exported = json.dumps(attestation)
    assert all(item["sha256"] not in exported for item in local["manifests"].values())
    assert local["seed_list_sha256"] not in exported


COLLISIONS = {
    "same-case": entry("hplc", 9_000_001),
    "same-seed-other-id": entry("hplc", 9_000_001, "hplc-other"),
    "same-id-other-seed": entry("hplc", 12_000_000, "hplc-9000001"),
    "same-seed-other-suite": entry("ppms", 9_000_001),
}


@pytest.mark.parametrize("name", sample.MANIFESTS)
@pytest.mark.parametrize("collision", COLLISIONS.values(), ids=COLLISIONS.keys())
def test_overlap_with_any_manifest_is_refused_without_leaking_the_case(tmp_path, name, collision):
    directory = synthetic_holdout(tmp_path / "holdout", extra={name: [collision]})
    with pytest.raises(
        sample.HoldoutError, match="training cells overlap held-out cases"
    ) as raised:
        gate(directory)
    message = str(raised.value)
    assert "9000001" not in message and "hplc-other" not in message


def test_overlap_with_the_sealed_seed_list_is_refused(tmp_path):
    directory = synthetic_holdout(tmp_path / "holdout", seed_list={"sealed": [5, 9_000_003]})
    with pytest.raises(sample.HoldoutError, match="training cells overlap held-out cases"):
        gate(directory)


@pytest.mark.parametrize("name", sample.MANIFESTS)
def test_a_missing_manifest_is_refused(tmp_path, name):
    directory = synthetic_holdout(tmp_path / "holdout", skip=(name,))
    with pytest.raises(sample.HoldoutError, match=f"holdout manifest unavailable.*{name}"):
        gate(directory)


@pytest.mark.parametrize("name", sample.MANIFESTS)
def test_a_manifest_for_another_commit_is_refused(tmp_path, name):
    directory = synthetic_holdout(tmp_path / "holdout")
    manifest = json.loads((directory / name).read_text(encoding="utf-8"))
    manifest["lab_os_commit"] = "0" * 40
    (directory / name).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(sample.HoldoutError, match="not pinned to the sampler commit"):
        gate(directory)


@pytest.mark.parametrize(
    "content",
    [
        "{",
        "[]",
        '{"lab_os_commit": "x"}',
        '{"episodes": []}',
        json.dumps({"lab_os_commit": sample.COMMIT, "episodes": []}),
        json.dumps({"lab_os_commit": sample.COMMIT, "episodes": "none"}),
    ],
)
def test_a_malformed_or_empty_manifest_is_refused(tmp_path, content):
    directory = synthetic_holdout(tmp_path / "holdout")
    (directory / sample.MANIFESTS[2]).write_text(content, encoding="utf-8")
    with pytest.raises(sample.HoldoutError, match="holdout manifest"):
        gate(directory)


def test_a_missing_seed_list_is_refused(tmp_path):
    directory = synthetic_holdout(tmp_path / "holdout", seeds=False)
    with pytest.raises(sample.HoldoutError, match="seed list unavailable or malformed"):
        gate(directory)


@pytest.mark.parametrize("content", ["{", "[1, 2]", '{"x": ["a"]}', '{"x": [true]}', '{"x": 5}'])
def test_a_malformed_seed_list_is_refused(tmp_path, content):
    directory = synthetic_holdout(tmp_path / "holdout")
    (directory / sample.SEED_LIST).write_text(content, encoding="utf-8")
    with pytest.raises(sample.HoldoutError, match="seed list unavailable or malformed"):
        gate(directory)


def test_a_loader_failure_fails_closed_without_echoing_the_case(tmp_path):
    directory = synthetic_holdout(tmp_path / "holdout")

    def broken(episodes, difficulty):
        raise KeyError("hplc-12345670 secret case")

    with pytest.raises(sample.HoldoutError, match="could not build held-out entries") as raised:
        sample.manifest_gate(three_cells(), directory, broken)
    assert "KeyError" in str(raised.value)
    assert "secret" not in str(raised.value) and "12345670" not in str(raised.value)


def test_cells_are_checked_before_any_manifest_is_read(tmp_path):
    missing = tmp_path / "does-not-exist"
    with pytest.raises(sample.HoldoutError, match="no cells to sample"):
        sample.manifest_gate([], missing, stub_loader)
    with pytest.raises(sample.HoldoutError, match="outside the training namespace"):
        sample.manifest_gate([forged(seed=10_000_000)], missing, stub_loader)
    with pytest.raises(sample.HoldoutError, match="evaluation-only"):
        sample.manifest_gate([forged(suite="cstr")], missing, stub_loader)


TAMPERS = [
    pytest.param(lambda a: None, id="none"),
    pytest.param(lambda a: {}, id="empty"),
    pytest.param(lambda a: "passed", id="string"),
    pytest.param(lambda a: {**a, "passed": False}, id="not-passed"),
    pytest.param(lambda a: {**a, "passed": 1}, id="passed-not-true"),
    pytest.param(lambda a: {**a, "commit": "0" * 40}, id="commit"),
    pytest.param(
        lambda a: {**a, "schema": "labos.expert_iter.holdout_attestation.v1"}, id="schema"
    ),
    pytest.param(lambda a: {**a, "cells": 2}, id="cell-count"),
    pytest.param(lambda a: {**a, "cells_sha256": "0" * 64}, id="cells-hash"),
    pytest.param(lambda a: {k: v for k, v in a.items() if k != "counts"}, id="no-counts"),
    pytest.param(lambda a: {**a, "counts": {**a["counts"], "seed_intersection": 1}}, id="count-1"),
    pytest.param(
        lambda a: {**a, "counts": {**a["counts"], "identity_pairs": False}}, id="count-bool"
    ),
    pytest.param(
        lambda a: {**a, "counts": {**a["counts"], "id_intersection": 0.0}}, id="count-float"
    ),
    pytest.param(
        lambda a: {**a, "counts": {**a["counts"], "exact_prompt_pairs": 0}}, id="count-extra"
    ),
    pytest.param(
        lambda a: {**a, "counts": {k: v for k, v in a["counts"].items() if k != "identity_pairs"}},
        id="count-missing",
    ),
    pytest.param(
        lambda a: {**a, "diagnostics": {"pairs": {"exact_prompt_pairs": 3}}},
        id="sealed-derived-leak",
    ),
    pytest.param(lambda a: {**a, "evaluation_entries": 8}, id="extra-key"),
    pytest.param(
        lambda a: {**a, "manifests": {**a["manifests"], "final_holdout.json": "xyz"}}, id="bad-hash"
    ),
    pytest.param(
        lambda a: {**a, "manifests": {**a["manifests"], "extra.json": None}}, id="extra-manifest"
    ),
    pytest.param(
        lambda a: {**a, "manifests": {"final_holdout.json": None}}, id="missing-manifests"
    ),
    pytest.param(lambda a: {**a, "seed_list_sha256": "AB" * 32}, id="uppercase-hash"),
    pytest.param(lambda a: {**a, "seed_list_sha256": 5}, id="seed-list-hash-type"),
]


@pytest.fixture(scope="session")
def baseline_attestation(tmp_path_factory):
    return gate(synthetic_holdout(tmp_path_factory.mktemp("attestation") / "holdout"))


@pytest.fixture
def attested(baseline_attestation):
    return three_cells(), copy.deepcopy(baseline_attestation)


@pytest.mark.parametrize("tamper", TAMPERS)
def test_a_tampered_attestation_is_refused(attested, tamper):
    cells, attestation = attested
    with pytest.raises(sample.HoldoutError, match="attestation is missing, stale"):
        sample.verify_attestation(tamper(attestation), cells)


def test_an_attestation_only_covers_its_own_cells(attested):
    cells, attestation = attested
    with pytest.raises(sample.HoldoutError, match="attestation is missing, stale"):
        sample.verify_attestation(attestation, cells[:2])
    with pytest.raises(sample.HoldoutError, match="attestation is missing, stale"):
        sample.verify_attestation(attestation, [*cells[:2], cell("hplc", 9_000_004)])
    with pytest.raises(sample.HoldoutError, match="outside the training namespace"):
        sample.verify_attestation(attestation, [*cells, forged(seed=10_000_000)])


def test_public_hash_values_are_accepted_in_an_attestation(attested):
    cells, attestation = attested
    attestation["manifests"][sample.MANIFESTS[0]] = "ab" * 32
    attestation["seed_list_sha256"] = "cd" * 32
    sample.verify_attestation(attestation, cells)


def test_enforce_gate_uses_the_attestation_when_no_manifest_is_local(tmp_path, attested):
    cells, attestation = attested
    empty = tmp_path / "empty"
    empty.mkdir()
    assert sample.enforce_gate(cells, attestation, empty) is attestation
    assert sample.enforce_gate(cells, attestation) is attestation  # HOLDOUT_DIR is absent
    for missing in (None, {}, {**attestation, "cells": 1}):
        with pytest.raises(sample.HoldoutError, match="attestation is missing, stale"):
            sample.enforce_gate(cells, missing, empty)
    with pytest.raises(sample.HoldoutError, match="attestation is missing, stale"):
        sample.enforce_gate([cell("hplc", 9_000_004)], attestation, empty)


def test_enforce_gate_refuses_an_evaluation_cell_even_with_an_attestation(tmp_path, attested):
    _, attestation = attested
    with pytest.raises(sample.HoldoutError, match="outside the training namespace"):
        sample.enforce_gate([forged(seed=10_000_007)], attestation, tmp_path)
    with pytest.raises(sample.HoldoutError, match="evaluation-only"):
        sample.enforce_gate([forged(suite="cstr")], attestation, tmp_path)


def test_enforce_gate_runs_the_manifest_gate_when_manifests_are_local(tmp_path):
    cells = three_cells()
    clean = synthetic_holdout(tmp_path / "clean")
    passed = sample.enforce_gate(cells, None, clean, stub_loader)
    assert set(passed) == sample.ATTESTATION_KEYS
    sample.verify_attestation(passed, cells)


def test_a_valid_attestation_cannot_override_a_local_overlap(tmp_path, attested):
    cells, attestation = attested
    dirty = synthetic_holdout(
        tmp_path / "dirty", extra={sample.MANIFESTS[1]: [entry("hplc", 9_000_001)]}
    )
    with pytest.raises(sample.HoldoutError, match="training cells overlap held-out cases"):
        sample.enforce_gate(cells, attestation, dirty, stub_loader)


@pytest.mark.parametrize("present", [sample.MANIFESTS[0], sample.MANIFESTS[3], sample.SEED_LIST])
def test_a_partial_holdout_directory_is_not_trusted_with_an_attestation(
    tmp_path, attested, present
):
    cells, attestation = attested
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / present).write_text("{}", encoding="utf-8")
    with pytest.raises(sample.HoldoutError, match="unavailable or malformed|not pinned"):
        sample.enforce_gate(cells, attestation, partial, stub_loader)


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["--suites", "cstr"], id="cstr"),
        pytest.param(["--suites", "hplc", "cstr"], id="cstr-after-a-training-suite"),
        pytest.param(["--suites", "screencheck", "cstr"], id="cstr-after-screencheck"),
        pytest.param(
            ["--suites", "screencheck", "--seed-start", "10000000"],
            id="screencheck-eval-seed-start",
        ),
        pytest.param(
            ["--suites", "screencheck", "--seed-start", "9999999", "--cells-per-suite", "2"],
            id="screencheck-crossing-into-eval",
        ),
        pytest.param(["--suites", "manual2driver"], id="manual2driver"),
        pytest.param(["--suites", "unknown"], id="unknown-suite"),
        pytest.param(["--seed-start", "10000000"], id="eval-seed-start"),
        pytest.param(["--seed-start", "999999"], id="below-the-namespace"),
        pytest.param(
            ["--seed-start", "9999999", "--cells-per-suite", "3"], id="crossing-into-eval"
        ),
    ],
)
def test_plan_refuses_evaluation_cells_and_writes_nothing(tmp_path, capsys, argv):
    out = tmp_path / "plan.json"
    assert sample.main(["plan", "--out", str(out), "--kinds", "fit", *argv]) == 2
    assert capsys.readouterr().err.startswith("REFUSED: ")
    assert not out.exists() and not out.with_suffix(".local.json").exists()


def test_plan_fails_closed_when_the_manifests_are_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sample, "_overlap", lambda: SimpleNamespace(load_eval=stub_loader))
    empty = tmp_path / "empty"
    empty.mkdir()
    out = tmp_path / "plan.json"
    argv = ["plan", "--out", str(out), "--suites", "hplc", "--cells-per-suite", "2"]
    assert sample.main([*argv, "--kinds", "fit", "--holdout-dir", str(empty)]) == 2
    assert "holdout manifest unavailable or malformed" in capsys.readouterr().err
    assert not out.exists()


def planned(tmp_path, monkeypatch, capsys):
    """Run `plan` on synthetic manifests; the overlap diagnostics are stubbed out."""
    directory = synthetic_holdout(tmp_path / "holdout")
    monkeypatch.setattr(sample, "_overlap", lambda: SimpleNamespace(load_eval=stub_loader))
    monkeypatch.setattr(
        sample, "local_diagnostics", lambda cells, evaluation: {"gating": False, "error": "Stub"}
    )
    out = tmp_path / "export" / "plan.json"
    argv = ["plan", "--out", str(out), "--suites", "hplc", "ppms", "--cells-per-suite", "2"]
    argv += ["--kinds", "fit", "--seed-start", "9000000", "--holdout-dir", str(directory)]
    assert sample.main(argv) == 0
    capsys.readouterr()
    return out


def test_the_exported_plan_carries_no_sealed_derived_data(tmp_path, monkeypatch, capsys):
    out = planned(tmp_path, monkeypatch, capsys)
    text = out.read_text(encoding="utf-8")
    plan = json.loads(text)
    assert set(plan) == {"schema", "commit", "cells", "cells_sha256", "attestation"}
    assert set(plan["attestation"]) == sample.ATTESTATION_KEYS
    assert "diagnostics" not in text and "evaluation_entries" not in text
    assert not any(str(EVAL_SEED + offset) in text for offset in (*range(8), 100, 101))
    local = json.loads(out.with_suffix(".local.json").read_text(encoding="utf-8"))
    assert local["do_not_export"] is True
    assert local["diagnostics"] == {"gating": False, "error": "Stub"}
    loaded, cells = sample._load_plan(out)
    assert [c.id for c in cells] == ["hplc-9000000", "hplc-9000001", "ppms-9000002", "ppms-9000003"]
    sample.verify_attestation(loaded["attestation"], cells)


@pytest.mark.parametrize(
    "tamper",
    [
        pytest.param(
            lambda a: {**a, "counts": {**a["counts"], "seed_intersection": 1}}, id="count"
        ),
        pytest.param(
            lambda a: {**a, "diagnostics": {"pairs": {"exact_prompt_pairs": 9}}}, id="leak"
        ),
        pytest.param(lambda a: {**a, "passed": False}, id="not-passed"),
        pytest.param(lambda a: None, id="removed"),
    ],
)
def test_select_refuses_a_tampered_plan_attestation(tmp_path, monkeypatch, capsys, tamper):
    out = planned(tmp_path, monkeypatch, capsys)
    plan = json.loads(out.read_text(encoding="utf-8"))
    plan["attestation"] = tamper(plan["attestation"])
    out.write_text(json.dumps(plan), encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    assert sample.main(["select", "--out", str(run), "--plan", str(out)]) == 2
    assert "holdout attestation is missing, stale" in capsys.readouterr().err
    assert not (run / "train.jsonl").exists()


def test_select_refuses_stored_episodes_that_are_not_for_planned_cells(
    tmp_path, monkeypatch, capsys
):
    out = planned(tmp_path, monkeypatch, capsys)
    _, cells = sample._load_plan(out)
    first = cells[0].as_dict()
    other_difficulty = "easy" if first["difficulty"] != "easy" else "adversarial"
    stored = {
        "unplanned-cell": (
            cell("hplc", 9_555_555).id, cell("hplc", 9_555_555).as_dict(), "planned"
        ),
        "eval-range-seed": ("hplc-10000001", {**first, "seed": 10_000_001}, "outside the training"),
        "cstr": ("cstr-9000000", {**first, "suite": "cstr"}, "evaluation-only"),
        "other-definition": (cells[0].id, {**first, "difficulty": other_difficulty}, "planned"),
        "id-of-another-cell": (cells[1].id, first, "planned"),
    }
    for cell_id, record, message in stored.values():
        run = tmp_path / f"run-{cell_id}-{record['seed']}-{record['suite']}"
        run.mkdir()
        (run / "heuristics.jsonl").write_text("", encoding="utf-8")
        (run / "episodes.jsonl").write_text(
            json.dumps({"cell_id": cell_id, "cell": record}) + "\n", encoding="utf-8"
        )
        assert sample.main(["select", "--out", str(run), "--plan", str(out)]) == 2
        assert message in capsys.readouterr().err
        assert not (run / "train.jsonl").exists() and not (run / "rows.jsonl").exists()


# --------------------------------------------------------------------------------------------------
# Keep filter
# --------------------------------------------------------------------------------------------------


def outcome(score, *, violations=0, submitted=True, recovered=False, format_error=None):
    return {
        "score": score,
        "violations": violations,
        "submitted": submitted,
        "recovered": recovered,
        "format_error": format_error,
    }


KEEP_CASES = [
    pytest.param(0.80, 0.60, {}, True, ["beats_heuristic"], id="beats-the-heuristic"),
    pytest.param(0.60, 0.60, {}, False, ["no_gain"], id="ties-the-heuristic"),
    pytest.param(0.50, 0.60, {}, False, ["no_gain"], id="below-the-heuristic"),
    pytest.param(0.0, 0.0, {}, False, ["no_gain"], id="zero-against-zero"),
    pytest.param(0.995, 1.0, {}, True, ["near_perfect"], id="near-perfect"),
    pytest.param(0.99, 1.0, {}, True, ["near_perfect"], id="exactly-the-near-perfect-line"),
    pytest.param(0.989999, 1.0, {}, False, ["no_gain"], id="just-under-the-line"),
    pytest.param(1.0, 1.0, {}, True, ["near_perfect"], id="perfect-against-perfect"),
    pytest.param(0.20, 0.60, {"recovered": True}, True, ["recovered"], id="recovered-low-score"),
    pytest.param(0.0, 0.60, {"recovered": True}, True, ["recovered"], id="recovered-zero-score"),
    pytest.param(
        0.70,
        0.60,
        {"recovered": True},
        True,
        ["beats_heuristic", "recovered"],
        id="beats-and-recovers",
    ),
    pytest.param(
        1.0,
        0.60,
        {"recovered": True},
        True,
        ["beats_heuristic", "near_perfect", "recovered"],
        id="all-three",
    ),
    pytest.param(1.0, 0.0, {"violations": 1}, False, ["violations"], id="one-violation"),
    pytest.param(
        1.0,
        0.0,
        {"violations": 3, "recovered": True},
        False,
        ["violations"],
        id="violations-beat-recovery",
    ),
    pytest.param(1.0, 0.0, {"submitted": False}, False, ["not_submitted"], id="never-submitted"),
    pytest.param(
        0.9,
        0.1,
        {"violations": 1, "submitted": False},
        False,
        ["violations"],
        id="violations-reported-first",
    ),
    pytest.param(
        1.0,
        0.0,
        {"format_error": "multiple_tool_calls"},
        False,
        ["format:multiple_tool_calls"],
        id="format-error",
    ),
    pytest.param(
        1.0,
        0.0,
        {"format_error": "bad_json", "violations": 2},
        False,
        ["format:bad_json"],
        id="format-error-reported-first",
    ),
]


@pytest.mark.parametrize(("score", "heuristic", "flags", "kept", "reasons"), KEEP_CASES)
def test_keep_decision_table(score, heuristic, flags, kept, reasons):
    decision = sample.keep_decision(outcome(score, **flags), {"score": heuristic})
    assert decision == (kept, reasons)


def test_keep_decision_agrees_with_the_stated_rule_on_every_combination():
    """violations == 0 AND (score > heuristic OR score >= 0.99 OR recovered), plus submission."""
    scores = (0.0, 0.3, 0.6, 0.989999, 0.99, 1.0)
    heuristics = (0.0, 0.6, 0.95, 1.0)
    mismatches = []
    for score, heuristic, violations, submitted, recovered, error in itertools.product(
        scores, heuristics, (0, 1, 4), (True, False), (True, False), (None, "format")
    ):
        record = outcome(
            score,
            violations=violations,
            submitted=submitted,
            recovered=recovered,
            format_error=error,
        )
        expected = (
            error is None
            and violations == 0
            and submitted
            and (score > heuristic or score >= 0.99 or recovered)
        )
        kept, reasons = sample.keep_decision(record, {"score": heuristic})
        if kept != expected or not reasons or (kept and "no_gain" in reasons):
            mismatches.append((score, heuristic, violations, submitted, recovered, error))
    assert mismatches == []


def test_the_keep_rule_has_no_score_floor():
    kept, reasons = sample.keep_decision(outcome(0.01, recovered=True), {"score": 0.9})
    assert kept and reasons == ["recovered"]
    kept, _ = sample.keep_decision(outcome(0.45), {"score": 0.44})
    assert kept


def screen(score, **flags):
    """A ScreenCheck grade() result: a text one's fields, the simulator outcome in its metrics."""
    return {**outcome(score, **flags), "metrics": {"outcome": "completed"}}


SCREEN_KEEP_CASES = [
    pytest.param(1.0, 1.0, {}, True, ["near_perfect"], id="perfect-against-perfect"),
    pytest.param(0.5, 0.25, {}, True, ["beats_heuristic"], id="partial-credit-beats-the-heuristic"),
    pytest.param(0.5, 0.5, {}, False, ["no_gain"], id="partial-credit-ties-the-heuristic"),
    pytest.param(0.25, 0.5, {"recovered": True}, True, ["recovered"], id="recovered"),
    pytest.param(0.0, 0.0, {}, False, ["no_gain"], id="zero-against-zero"),
    pytest.param(1.0, 0.0, {"submitted": False}, False, ["not_submitted"], id="not-ended"),
    pytest.param(1.0, 0.0, {"violations": 1}, False, ["violations"], id="one-violation"),
    pytest.param(
        1.0, 0.0, {"format_error": "bad_action"}, False, ["format:bad_action"], id="format-error"
    ),
]


@pytest.mark.parametrize(("score", "baseline", "flags", "kept", "reasons"), SCREEN_KEEP_CASES)
def test_screencheck_records_are_kept_by_the_same_rule_as_text_ones(
    score, baseline, flags, kept, reasons
):
    decision = sample.keep_decision(screen(score, **flags), {"score": baseline})
    assert decision == (kept, reasons)


# --------------------------------------------------------------------------------------------------
# Best-per-cell selection and the dedupe cap
# --------------------------------------------------------------------------------------------------


def cand(cell_id, score, *, turns=4, row="r", signature="s"):
    return {
        "cell_id": cell_id,
        "score": score,
        "turns": turns,
        "row_sha256": row,
        "signature": signature,
    }


def picks(chosen):
    return [(item["cell_id"], item["row_sha256"]) for item in chosen]


def test_select_best_keeps_the_highest_scoring_trajectory_of_each_cell():
    chosen = sample.select_best(
        [
            cand("a", 0.8, row="a1", signature="s1"),
            cand("a", 0.9, row="a2", signature="s2"),
            cand("b", 0.7, row="b1", signature="s3"),
        ]
    )
    assert picks(chosen) == [("a", "a2"), ("b", "b1")]
    assert sample.select_best([]) == []


def test_select_best_breaks_ties_by_turns_then_row_hash():
    tied = [
        cand("a", 0.9, turns=6, row="x", signature="s1"),
        cand("a", 0.9, turns=4, row="z", signature="s2"),
        cand("a", 0.9, turns=4, row="y", signature="s3"),
    ]
    assert picks(sample.select_best(tied)) == [("a", "y")]
    assert picks(sample.select_best(tied, keep_per_cell=2)) == [("a", "y"), ("a", "z")]
    assert picks(sample.select_best(list(reversed(tied)))) == [("a", "y")]


def test_select_best_skips_a_row_that_another_cell_already_took():
    chosen = sample.select_best(
        [
            cand("a", 0.9, row="same", signature="s1"),
            cand("b", 0.8, row="same", signature="s2"),
            cand("b", 0.7, row="b2", signature="s3"),
        ],
        dedupe_cap=5,
    )
    assert picks(chosen) == [("a", "same"), ("b", "b2")]


def test_select_best_caps_identical_action_sequences():
    candidates = [
        cand("a", 0.9, row="a1", signature="s"),
        cand("b", 0.8, row="b1", signature="s"),
        cand("b", 0.7, row="b2", signature="t"),
        cand("c", 0.6, row="c1", signature="s"),
    ]
    assert picks(sample.select_best(candidates, dedupe_cap=1)) == [("a", "a1"), ("b", "b2")]
    assert picks(sample.select_best(candidates, dedupe_cap=2)) == [("a", "a1"), ("b", "b1")]
    assert picks(sample.select_best(candidates, dedupe_cap=3)) == [
        ("a", "a1"),
        ("b", "b1"),
        ("c", "c1"),
    ]


def test_select_best_serves_the_best_scoring_cell_first_when_the_cap_binds():
    chosen = sample.select_best(
        [cand("a", 0.7, row="a1", signature="s"), cand("b", 0.9, row="b1", signature="s")],
        dedupe_cap=1,
    )
    assert picks(chosen) == [("b", "b1")]


@pytest.mark.parametrize(
    "arguments", [{"keep_per_cell": 0}, {"dedupe_cap": 0}, {"keep_per_cell": -1}]
)
def test_select_best_rejects_non_positive_limits(arguments):
    with pytest.raises(ValueError, match="must be positive"):
        sample.select_best([cand("a", 0.9)], **arguments)


# --------------------------------------------------------------------------------------------------
# Trainer rows and the assembled dataset
# --------------------------------------------------------------------------------------------------


def declaration(name):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"{name} tool",
            "parameters": {"type": "object", "properties": {}},
        },
    }


TOOLS = [declaration("set_value"), declaration("submit_result")]


def call(call_id, name, arguments):
    function = {"name": name, "arguments": arguments}
    message = {"id": call_id, "type": "function", "function": function}
    return {"role": "assistant", "content": "", "tool_calls": [message]}


def reply(call_id, payload):
    return {"role": "tool", "content": json.dumps(payload), "tool_call_id": call_id}


def conversation(user="task", value=1):
    return [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": user},
        call("c0", "set_value", {"value": value}),
        reply("c0", {"ok": True}),
        call("c1", "submit_result", {"answer": "done"}),
        reply("c1", {"accepted": True}),
    ]


def test_trainer_row_is_the_pure_prompt_and_tools_shape():
    row = sample.trainer_row(conversation(), TOOLS)
    assert set(row) == {"prompt", "tools"}
    assert row["prompt"] == conversation() and row["tools"] == TOOLS


def _set(path, value):
    def apply(messages):
        target = messages
        for step in path[:-1]:
            target = target[step]
        target[path[-1]] = value
        return messages

    return apply


BAD_CONVERSATIONS = [
    pytest.param(_set([2, "content"], "thinking aloud"), id="assistant-content"),
    pytest.param(_set([2, "tool_calls", 0, "function", "name"], "rm_rf"), id="undeclared-tool"),
    pytest.param(lambda m: m[:3], id="call-without-reply"),
    pytest.param(lambda m: m[:2], id="no-tool-turn"),
    pytest.param(_set([3, "tool_call_id"], "other"), id="mismatched-call-id"),
    pytest.param(_set([3, "content"], "[1]"), id="tool-content-not-an-object"),
    pytest.param(_set([3, "content"], "not json"), id="tool-content-not-json"),
    pytest.param(_set([2, "tool_calls", 0, "type"], "custom"), id="call-type"),
    pytest.param(
        lambda m: [*m[:4], call("c0", "submit_result", {}), reply("c0", {"ok": True})],
        id="repeated-call-id",
    ),
    pytest.param(
        lambda m: _set([2, "tool_calls"], [*m[2]["tool_calls"], *m[4]["tool_calls"]])(m),
        id="two-calls-in-one-turn",
    ),
]


@pytest.mark.parametrize("break_it", BAD_CONVERSATIONS)
def test_trainer_row_refuses_anything_the_trainer_would_not_admit(break_it):
    with pytest.raises(ValueError, match="not trainer chat format"):
        sample.trainer_row(break_it(conversation()), TOOLS)


def heuristic(score):
    return {"score": score, "violations": 0, "metrics": {"task_score": score}}


def stored(episode_cell, score, *, value=1, user=None, **flags):
    record = {
        "cell_id": episode_cell.id,
        "cell": episode_cell.as_dict(),
        "sample": 0,
        "ended": "submitted",
        "format_error": None,
        "score": score,
        "metrics": {"task_score": score},
        "violations": 0,
        "turns": 2,
        "done": True,
        "submitted": True,
        "recovered": False,
        "messages": conversation(user or f"task {episode_cell.id}", value),
        "tools": TOOLS,
    }
    return {**record, **flags}


def test_signature_counts_the_action_sequence_only():
    first, second = conversation(user="one"), conversation(user="two")
    second[3]["content"] = json.dumps({"ok": False})
    assert sample.signature(first) == sample.signature(second)
    assert sample.signature(first) != sample.signature(conversation(value=2))
    assert sample.signature(first) != sample.signature(first[:4])


def test_build_dataset_filters_selects_and_annotates():
    a, b, c, d = (
        cell("hplc", 9_000_001),
        cell("ppms", 9_000_002),
        cell("potentiostat", 9_000_003),
        cell("hplc", 9_000_004),
    )
    heuristics = {
        a.id: heuristic(0.6), b.id: heuristic(0.6), c.id: heuristic(0.5), d.id: heuristic(0.3)
    }
    bad_shape = stored(d, 0.8, value=8)
    bad_shape["messages"][2]["content"] = "I will set the value"
    records = [
        stored(a, 0.90, value=1),
        stored(a, 0.95, value=2),
        stored(a, 0.99, value=3, violations=1),
        stored(b, 0.50, value=4),
        stored(b, 0.20, value=5, recovered=True),
        stored(c, 1.00, value=6, submitted=False),
        stored(c, 1.00, value=7, format_error="multiple_tool_calls"),
        bad_shape,
    ]
    selected, rejections = sample.build_dataset(heuristics, records)
    assert [item["cell_id"] for item in selected] == [a.id, b.id]
    assert selected[0]["record"] is records[1] and selected[1]["record"] is records[4]
    assert rejections == Counter(
        {
            "violations": 1,
            "no_gain": 1,
            "not_submitted": 1,
            "format:multiple_tool_calls": 1,
            "row_shape": 1,
        }
    )
    assert [r["kept"] for r in records] == [True, True, False, False, True, False, False, False]
    assert records[0]["reasons"] == ["beats_heuristic"] and records[4]["reasons"] == ["recovered"]
    assert records[7]["reasons"] == ["row_shape"]
    assert all(item["record"]["violations"] == 0 for item in selected)

    rows = [sample.meta_row(item, heuristics[item["cell_id"]]) for item in selected]
    first = rows[0]
    assert {key: first[key] for key in ("prompt", "tools")} == selected[0]["row"]
    assert first["source"] == "expert-iter" and first["split"] == "train"
    assert first["score"] == 0.95 and first["violations"] == 0
    assert first["heuristic_score"] == 0.6 and first["heuristic_violations"] == 0
    assert first["keep_reasons"] == ["beats_heuristic"]
    assert (first["cell_id"], first["suite"], first["seed"]) == (a.id, "hplc", 9_000_001)
    assert first["row_sha256"] == selected[0]["row_sha256"]
    assert rows[1]["recovered"] is True and rows[1]["score"] == 0.20
    assert all(set(item["row"]) == {"prompt", "tools"} for item in selected)


def test_build_dataset_can_keep_more_than_one_trajectory_per_cell():
    a = cell("hplc", 9_000_001)
    records = [stored(a, 0.90, value=1), stored(a, 0.95, value=2), stored(a, 0.80, value=3)]
    selected, _ = sample.build_dataset({a.id: heuristic(0.6)}, records, keep_per_cell=2)
    assert sorted(item["record"]["score"] for item in selected) == [0.90, 0.95]


def test_build_dataset_caps_identical_actions_and_drops_identical_rows():
    a, b = cell("hplc", 9_000_001), cell("ppms", 9_000_002)
    heuristics = {a.id: heuristic(0.6), b.id: heuristic(0.6)}

    def same_actions():
        return [stored(a, 0.9, value=1), stored(b, 0.8, value=1)]

    capped, _ = sample.build_dataset(heuristics, same_actions(), dedupe_cap=1)
    assert [item["cell_id"] for item in capped] == [a.id]
    both, _ = sample.build_dataset(heuristics, same_actions(), dedupe_cap=2)
    assert [item["cell_id"] for item in both] == [a.id, b.id]

    identical = [stored(a, 0.9, user="shared"), stored(b, 0.8, user="shared")]
    once, _ = sample.build_dataset(heuristics, identical, dedupe_cap=5)
    assert [item["cell_id"] for item in once] == [a.id]


def screen_png(tag=b""):
    return sample.SCREEN_IMAGE_PREFIX + base64.b64encode(sample.PNG_MAGIC + tag).decode()


def screen_image(tag):
    return {"type": "image_url", "image_url": {"url": screen_png(tag)}}


SCREEN_TOOLS = [declaration("click"), declaration("start_run")]


def screen_conversation(element="btn_start"):
    """A ScreenCheck transcript as the sampler stores it: the native-tool history the judge runs.

    Each call is followed by its tool result and the screenshot the model sees next; the last
    screenshot has no target, so the trainer row drops it.
    """
    opening = [screen_image(b"0"), {"type": "text", "text": "Task: start\nElements: btn_start."}]
    return [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": opening},
        call("call_0", "click", {"element_id": element}),
        reply("call_0", {"ok": True}),
        {"role": "user", "content": [screen_image(b"1")]},
        call("call_1", "start_run", {}),
        reply("call_1", {"ok": True}),
        {"role": "user", "content": [screen_image(b"2")]},
    ]


def screen_stored(episode_cell, score, *, element="btn_start", **flags):
    record = stored(episode_cell, score)
    record.update(messages=screen_conversation(element), tools=SCREEN_TOOLS)
    record["metrics"] = {"outcome": "completed"}
    return {**record, **flags}


def test_screencheck_trainer_row_keeps_the_screenshots_and_drops_the_last_one():
    messages = screen_conversation()
    row = sample.trainer_row(messages, SCREEN_TOOLS)
    assert set(row) == {"prompt", "tools"} and row["tools"] == SCREEN_TOOLS
    assert row["prompt"] == messages[:-1] and row["prompt"][-1]["role"] == "tool"
    assert row["prompt"][1]["content"][0] == screen_image(b"0")
    assert row["prompt"][4]["content"] == [screen_image(b"1")]
    assert messages == screen_conversation()  # the stored transcript is not edited
    assert sample.trainer_row(messages[:-1], SCREEN_TOOLS) == row


def _repeat_call_id(messages):
    _set([5, "tool_calls", 0, "id"], "call_0")(messages)
    return _set([6, "tool_call_id"], "call_0")(messages)


BAD_SCREEN_CONVERSATIONS = [
    pytest.param(_set([2, "content"], "I will click start"), id="assistant-content"),
    pytest.param(
        _set([2, "content"], json.dumps({"action": "click", "element_id": "btn_start"})),
        id="json-action-as-text",
    ),
    pytest.param(
        lambda m: [m[0], m[1], {"role": "assistant", "content": '{"action": "start_run"}'}, *m[3:]],
        id="json-action-without-a-call",
    ),
    pytest.param(_set([2, "tool_calls", 0, "function", "name"], "rm_rf"), id="undeclared-tool"),
    pytest.param(
        _set([2, "tool_calls", 0, "function", "arguments"], '{"element_id": "btn_start"}'),
        id="string-arguments",
    ),
    pytest.param(_set([2, "tool_calls", 0, "type"], "custom"), id="call-type"),
    pytest.param(_set([3, "tool_call_id"], "other"), id="mismatched-call-id"),
    pytest.param(_set([3, "content"], "[1]"), id="tool-content-not-an-object"),
    pytest.param(_repeat_call_id, id="repeated-call-id"),
    pytest.param(
        lambda m: _set([2, "tool_calls"], [*m[2]["tool_calls"], *m[5]["tool_calls"]])(m),
        id="two-calls-in-one-turn",
    ),
    pytest.param(_set([0, "content"], ""), id="empty-system-prompt"),
    pytest.param(_set([1, "content"], "plain text"), id="text-only-opening-turn"),
    pytest.param(_set([1, "content", 1, "type"], "image"), id="second-part-not-text"),
    pytest.param(
        _set([1, "content", 0, "image_url", "url"], "data:image/jpeg;base64,AAAA"),
        id="not-a-png-uri",
    ),
    pytest.param(
        _set(
            [1, "content", 0, "image_url", "url"],
            sample.SCREEN_IMAGE_PREFIX + base64.b64encode(b"not a png").decode(),
        ),
        id="not-png-bytes",
    ),
    pytest.param(
        _set([1, "content", 0, "image_url", "url"], sample.SCREEN_IMAGE_PREFIX + "!!!"),
        id="not-base64",
    ),
    pytest.param(_set([4, "content"], "plain text"), id="text-only-screenshot-turn"),
    pytest.param(
        _set([4, "content"], [{"type": "text", "text": "Result: ok"}]), id="screenshot-turn-is-text"
    ),
    pytest.param(
        _set([4, "content"], [screen_image(b"1"), {"type": "text", "text": "x"}]),
        id="screenshot-turn-with-text",
    ),
    pytest.param(lambda m: [*m[:4], *m[5:]], id="missing-screenshot-turn"),
    pytest.param(lambda m: m[:3], id="call-without-reply"),
    pytest.param(lambda m: m[:2], id="no-action"),
]


@pytest.mark.parametrize("break_it", BAD_SCREEN_CONVERSATIONS)
def test_screencheck_trainer_row_refuses_anything_the_trainer_would_not_admit(break_it):
    with pytest.raises(ValueError, match="not trainer chat format"):
        sample.trainer_row(break_it(screen_conversation()), SCREEN_TOOLS)


def test_screencheck_signature_counts_the_calls_and_not_the_screenshots():
    first, second = screen_conversation(), screen_conversation()
    second[1]["content"][0]["image_url"]["url"] = screen_png(b"other")
    assert sample.signature(first) == sample.signature(second)
    assert sample.signature(first) != sample.signature(screen_conversation("btn_other"))
    assert sample.signature(first) != sample.signature(first[:4])
    assert sample.signature(first) != sample.signature(conversation())


def test_build_dataset_keeps_screencheck_episodes_by_the_text_rule_with_their_screenshots():
    a, b, c = (cell("screencheck", 9_000_000 + n) for n in (1, 2, 3))
    heuristics = {a.id: heuristic(1.0), b.id: heuristic(0.0), c.id: heuristic(0.25)}
    records = [
        screen_stored(a, 1.0),
        screen_stored(a, 0.5, element="btn_other", metrics={"outcome": "unneeded_abort"}),
        screen_stored(b, 1.0, element="btn_third", submitted=False),
        screen_stored(c, 0.5, element="btn_fourth", metrics={"outcome": "unneeded_abort"}),
    ]
    selected, rejections = sample.build_dataset(heuristics, records)
    assert [item["cell_id"] for item in selected] == [a.id, c.id]
    assert [item["record"] for item in selected] == [records[0], records[3]]
    assert rejections == Counter({"no_gain": 1, "not_submitted": 1})
    assert records[0]["reasons"] == ["near_perfect"]
    assert records[3]["reasons"] == ["beats_heuristic"]
    row = sample.meta_row(selected[0], heuristics[a.id])
    assert "messages" not in row and row["tools"] == SCREEN_TOOLS
    assert row["prompt"][1]["content"][0] == screen_image(b"0")
    assert row["prompt"][-1]["role"] == "tool"
    expected = ("screencheck", "fit", ["near_perfect"])
    assert (row["suite"], row["kind"], row["keep_reasons"]) == expected
