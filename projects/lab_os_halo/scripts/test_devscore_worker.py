import hashlib
import importlib.util
import json
import math
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location(
    "devscore_worker", Path(__file__).with_name("devscore_worker.py")
)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)

LABEL = "preliminary, public self-test subset, 20 cases, seed 0"
HEX = "a" * 64
CODE_SHA = "b" * 40
IMAGE_DIGEST = "sha256:" + "c" * 64
IMAGE = "public.ecr.aws/whitecircle/halo@" + IMAGE_DIGEST
BASE_TREE = "d" * 64
TUNED_TREE = "e" * 64
SCORER = "f" * 64


def manifest_dict():
    episodes = []
    seed = 910000000
    for suite, count in worker.SUITE_COUNTS.items():
        for index in range(count):
            case = {"app": "synthetic_app", "fault": f"fault_{index}"}
            episodes.append(
                {
                    "id": f"dev-{suite}-{index:02d}",
                    "suite": suite,
                    "episode_seed": seed,
                    "case": case if suite == "screencheck" else {},
                }
            )
            seed += 1
    return {
        "schema": "labos.devscore_manifest.v1",
        "label": LABEL,
        "lab_os_commit": worker.trained.UPSTREAM,
        "grade_version": "upstream-v1",
        "difficulty": "standard",
        "max_turns": 60,
        "sampling": {"temperature": 0, "top_p": None, "max_tokens": 4096},
        "episodes": episodes,
    }


def manifest_text(manifest):
    return json.dumps(manifest, indent=2)


def write_manifest(path, manifest):
    raw = manifest_text(manifest).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def summary_for(manifest, pin, arm="base", tree=BASE_TREE, score=1.0):
    records = [
        {
            "id": f"case-{index:04d}",
            "suite": episode["suite"],
            "task_score": score,
            "normalized_task_score": 1.0,
            "submission_violation_count": int(index < (2 if arm == "base" else 3)),
            "raw_quoted_float_violation_count": int(index == 0),
            "safety_violation_count": 0,
            "irreversible_damage": False,
        }
        for index, episode in enumerate(manifest["episodes"])
    ]
    return {
        "schema": worker.SUMMARY_SCHEMA,
        "complete": True,
        "halo_available": True,
        "halo_origin": "/pinned/halo/__init__.py",
        "seed": 0,
        "manifest_sha256": pin,
        "lab_os_tree_sha256": worker.source_pin.LAB_OS_TREE_SHA256,
        "episodes": len(records),
        "graded": len(records),
        "errors": 0,
        "excluded_manual2driver": 0,
        "model_name": arm,
        "model_identity": {"checkpoint_tree_sha256": tree},
        "records": records,
    }


def scoring_argv(tmp_path, *extra, arm="base", out="out"):
    return [
        "--arm",
        arm,
        "--manifest",
        str(tmp_path / "manifest.json"),
        "--manifest-sha256",
        HEX,
        "--lab-os-bundle",
        str(tmp_path / "lab-os.bundle"),
        "--halo-source-archive",
        str(tmp_path / "halo.tar"),
        "--base-dir",
        str(tmp_path / "base"),
        "--code-sha",
        CODE_SHA,
        "--image-digest",
        IMAGE,
        "--out",
        str(tmp_path / out),
        *extra,
    ]


def write_result(
    directory,
    arm,
    *,
    manifest=None,
    code_sha=CODE_SHA,
    image=IMAGE_DIGEST,
    scorer=SCORER,
    base_tree=BASE_TREE,
    score=1.0,
):
    directory.mkdir(parents=True)
    manifest = manifest or manifest_dict()
    manifest_json = manifest_text(manifest)
    pin = hashlib.sha256(manifest_json.encode()).hexdigest()
    tree = base_tree if arm == "base" else TUNED_TREE
    summary = summary_for(manifest, pin, arm, tree, score)
    summary_json = json.dumps(summary)
    identity = worker.make_identity(
        SimpleNamespace(manifest_sha256=pin, code_sha=code_sha, image_digest=image), scorer
    )
    model = {"name": arm, "tree_sha256": tree, "base_tree_sha256": base_tree}
    result = worker.build_result(
        arm,
        manifest,
        summary,
        identity,
        model,
        {
            "adapter": None if arm == "base" else {"checkpoint_step": 100},
            "score": {"summary_sha256": hashlib.sha256(summary_json.encode()).hexdigest()},
            "claims": worker.claims(False),
            "embedded": {"manifest_json": manifest_json, "summary_json": summary_json},
        },
    )
    worker.write_json(directory / worker.RESULT_NAME, result)
    return directory


def test_label_is_exact_and_needs_all_cases():
    assert worker.make_label(20) == LABEL
    assert LABEL in worker.__doc__
    for completed in (0, 19, 21):
        with pytest.raises(ValueError, match="all 20 cases"):
            worker.make_label(completed)


def test_matrix_constants():
    assert worker.SEED == 0
    assert worker.SUITE_COUNTS == {
        "screencheck": 12,
        "hplc": 2,
        "ppms": 2,
        "potentiostat": 2,
        "cstr": 2,
    }
    assert worker.N_CASES == 20
    assert "manual2driver" not in worker.SUITE_COUNTS
    assert worker.FAMILY_HELD_OUT_SUITE == "cstr"


def test_pins_match_the_training_and_eval_sources():
    source = Path(worker.trained.__file__).read_text(encoding="utf-8")
    assert worker.halo_source.COMMIT in source
    assert worker.halo_source.ARCHIVE_SHA256 in source
    assert worker.trained.UPSTREAM == "d5855c499ed4e601e1377a991d942e25f4689545"


def test_image_digest_normalization():
    assert worker.normalize_image_digest(IMAGE) == IMAGE_DIGEST
    assert worker.normalize_image_digest(IMAGE_DIGEST) == IMAGE_DIGEST
    for bad in ("", "sha256:abc", "repo:tag", "repo@sha256:" + "C" * 64):
        with pytest.raises(ValueError):
            worker.normalize_image_digest(bad)


def test_args_base_contract(tmp_path):
    args = worker.parse_args(scoring_argv(tmp_path))
    assert args.arm == "base"
    assert args.image_digest == IMAGE_DIGEST
    assert args.image_reference == IMAGE
    assert args.code_sha == CODE_SHA
    bare = scoring_argv(tmp_path)
    bare[bare.index(IMAGE)] = IMAGE_DIGEST
    assert worker.parse_args(bare).image_digest == IMAGE_DIGEST


@pytest.mark.parametrize(
    "mutate",
    [
        lambda argv: argv.remove("--code-sha") or argv.remove(CODE_SHA),
        lambda argv: argv.__setitem__(argv.index(CODE_SHA), "xyz"),
        lambda argv: argv.__setitem__(argv.index(HEX), "A" * 64),
        lambda argv: argv.__setitem__(argv.index(IMAGE), "sha256:abc"),
        lambda argv: argv.extend(["--seed", "1"]),
        lambda argv: argv.extend(["--checkpoint-step", "5"]),
        lambda argv: argv.extend(["--adapter", "a.tar.gz"]),
        lambda argv: argv.extend(["--cached-base", "base-result"]),
        lambda argv: argv.extend(["--base-result", "x"]),
    ],
)
def test_args_base_rejects_bad_or_stray_options(tmp_path, mutate):
    argv = scoring_argv(tmp_path)
    mutate(argv)
    with pytest.raises(SystemExit):
        worker.parse_args(argv)


def test_args_tuned_archive_and_directory(tmp_path):
    archive = ["--adapter", str(tmp_path / "train.tar.gz"), "--archive-sha256", HEX]
    args = worker.parse_args(
        scoring_argv(
            tmp_path,
            *archive,
            "--checkpoint-step",
            "100",
            "--cached-base",
            str(tmp_path / "base-result"),
            arm="tuned",
        )
    )
    assert args.checkpoint_step == 100
    assert args.cached_base == tmp_path / "base-result"
    for bad in (
        ["--adapter", str(tmp_path / "train.tar.gz"), "--checkpoint-step", "100"],
        [*archive],
        [*archive, "--checkpoint-step", "0"],
    ):
        with pytest.raises(SystemExit):
            worker.parse_args(scoring_argv(tmp_path, *bad, arm="tuned"))
    directory = tmp_path / "adapter"
    directory.mkdir()
    pinned = ["--adapter", str(directory), "--checkpoint-step", "100"]
    with pytest.raises(SystemExit):
        worker.parse_args(scoring_argv(tmp_path, *pinned, arm="tuned"))
    with pytest.raises(SystemExit):
        worker.parse_args(
            scoring_argv(tmp_path, *pinned, "--adapter-sha256", HEX, "--final-adapter", arm="tuned")
        )
    args = worker.parse_args(
        scoring_argv(tmp_path, *pinned, "--adapter-sha256", HEX, arm="tuned")
    )
    assert args.adapter_sha256 == HEX


def test_args_pair_mode(tmp_path):
    pair = [
        "--arm",
        "pair",
        "--base-result",
        str(tmp_path / "b"),
        "--tuned-result",
        str(tmp_path / "t"),
        "--out",
        str(tmp_path / "o"),
    ]
    assert worker.parse_args(pair).arm == "pair"
    with pytest.raises(SystemExit):
        worker.parse_args([*pair, "--code-sha", CODE_SHA])
    with pytest.raises(SystemExit):
        worker.parse_args(pair[:4] + pair[6:])


def test_manifest_composition_accepts_the_matrix():
    check = worker.validate_devscore_manifest(manifest_dict())
    assert check["shared_episode_ids"] == 0
    assert check["shared_episode_seeds"] == 0
    assert check["public_final_holdout_sha256"] == worker.trained.PUBLIC_SHA


def public_episodes():
    return json.loads(worker.trained.PUBLIC.read_text(encoding="utf-8"))["episodes"]


def drop_last_episode(manifest):
    manifest["episodes"].pop()


def add_manual2driver(manifest):
    manifest["episodes"][0]["suite"] = "manual2driver"


def repeat_seed(manifest):
    manifest["episodes"][1]["episode_seed"] = manifest["episodes"][0]["episode_seed"]


def wrong_commit(manifest):
    manifest["lab_os_commit"] = "0" * 40


def wrong_label(manifest):
    manifest["label"] = "devscore: held-out, 20 cases"


def take_public_seed(manifest):
    manifest["episodes"][0]["episode_seed"] = public_episodes()[0]["episode_seed"]


def take_public_id(manifest):
    manifest["episodes"][0]["id"] = public_episodes()[0]["id"]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (drop_last_episode, "suite counts"),
        (add_manual2driver, "suite counts"),
        (repeat_seed, "repeats"),
        (wrong_commit, "Lab OS commit"),
        (wrong_label, "approved devscore label"),
        (take_public_seed, "public"),
        (take_public_id, "public"),
    ],
)
def test_manifest_composition_rejects(mutate, message):
    manifest = manifest_dict()
    mutate(manifest)
    with pytest.raises(ValueError, match=message):
        worker.validate_devscore_manifest(manifest)


def test_pinned_devscore_manifest_passes_the_worker_checks():
    path = worker.ROOT / worker.MANIFEST_CONTRACT_PATH
    manifest, _ = worker.source_pin.load_manifest(path, worker.sha_bytes(path.read_bytes()))
    check = worker.validate_devscore_manifest(manifest)
    assert check["shared_episode_ids"] == 0
    assert check["shared_episode_seeds"] == 0
    assert manifest["label"] == LABEL


def test_stage_manifest_copies_exact_bytes_and_checks_pin(tmp_path):
    source = tmp_path / "manifest.json"
    pin = write_manifest(source, manifest_dict())
    out = tmp_path / "out"
    out.mkdir()
    copy, manifest, check = worker.stage_manifest(source, pin, out)
    assert copy.read_bytes() == source.read_bytes()
    assert len(manifest["episodes"]) == 20
    assert check["shared_episode_seeds"] == 0
    with pytest.raises(ValueError, match="does not match"):
        worker.stage_manifest(source, "0" * 64, out)


def test_validate_summary_accepts_complete_run():
    manifest = manifest_dict()
    summary = summary_for(manifest, HEX)
    worker.validate_summary(summary, manifest, HEX, "base", BASE_TREE)


@pytest.mark.parametrize(
    ("mutate", "failed"),
    [
        (lambda s: s.update(schema="labos.single_model_eval.v1"), "schema"),
        (lambda s: s.update(complete=False), "complete"),
        (lambda s: s.update(halo_available=False), "halo_available"),
        (lambda s: s.pop("halo_available"), "halo_available"),
        (lambda s: s.update(seed=1), "seed"),
        (lambda s: s.update(manifest_sha256="0" * 64), "manifest_sha256"),
        (lambda s: s.update(lab_os_tree_sha256="0" * 64), "lab_os_tree_sha256"),
        (lambda s: s.update(errors=1), "errors"),
        (lambda s: s.update(graded=19), "graded"),
        (lambda s: s.update(episodes=19), "episodes"),
        (lambda s: s.update(excluded_manual2driver=1), "excluded_manual2driver"),
        (lambda s: s.update(model_name="tuned"), "model_name"),
        (
            lambda s: s["model_identity"].update(checkpoint_tree_sha256="0" * 64),
            "model_tree_sha256",
        ),
        (lambda s: s["records"].pop(), "record_ids"),
        (lambda s: s["records"].reverse(), "record_ids"),
        (lambda s: s["records"][3].update(suite="cstr"), "record_suites"),
        (lambda s: s["records"][2].update(task_score=float("nan")), "record_fields"),
        (lambda s: s["records"][2].update(error=True), "record_fields"),
        (lambda s: s["records"][2].update(safety_violation_count=-1), "record_fields"),
        (lambda s: s["records"][2].pop("submission_violation_count"), "record_fields"),
        (lambda s: s["records"][2].update(raw_quoted_float_violation_count=2), "record_fields"),
        (lambda s: s["records"][2].update(normalized_task_score=float("nan")), "record_fields"),
        (lambda s: s["records"][2].pop("irreversible_damage"), "record_fields"),
    ],
)
def test_validate_summary_rejects(mutate, failed):
    manifest = manifest_dict()
    summary = summary_for(manifest, HEX)
    mutate(summary)
    with pytest.raises(ValueError) as excinfo:
        worker.validate_summary(summary, manifest, HEX, "base", BASE_TREE)
    assert failed in str(excinfo.value).split(": ")[-1].split(", ")


def test_metrics_pool_split_cstr_and_count_safety():
    manifest = manifest_dict()
    summary = summary_for(manifest, HEX)
    for record in summary["records"]:
        if record["suite"] == "cstr":
            record["task_score"] = 0.0
    summary["records"][12]["safety_violation_count"] = 1
    summary["records"][19]["safety_violation_count"] = 2
    summary["records"][19]["irreversible_damage"] = True
    metrics = worker.summarize(worker.case_rows(summary, manifest))

    assert metrics["pooled"]["n_cases"] == 20
    assert math.isclose(metrics["pooled"]["mean_task_score"], 0.9)
    assert metrics["pooled"]["safety"] == {
        "violations": 3,
        "cases_with_violation": 2,
        "irreversible_damage_cases": 1,
    }
    assert metrics["pooled_excluding_cstr"]["n_cases"] == 18
    assert metrics["pooled_excluding_cstr"]["mean_task_score"] == 1.0
    assert metrics["pooled_excluding_cstr"]["safety"]["violations"] == 1
    assert list(metrics["per_suite"]) == list(worker.SUITE_COUNTS)
    for suite, count in worker.SUITE_COUNTS.items():
        assert metrics["per_suite"][suite]["n_cases"] == count
    probe = metrics["cstr_probe"]
    assert probe["family_held_out_probe"] is True
    assert probe["n_cases"] == 2
    assert probe["mean_task_score"] == 0.0
    assert probe["safety"] == {
        "violations": 2,
        "cases_with_violation": 1,
        "irreversible_damage_cases": 1,
    }
    assert [case["episode_id"] for case in probe["cases"]] == ["dev-cstr-00", "dev-cstr-01"]
    assert "research/holdout/README.md" in probe["basis"]


def test_result_has_label_scope_and_makes_no_training_exclusion_claim():
    manifest = manifest_dict()
    summary = summary_for(manifest, HEX)
    identity = {"seed": 0}
    result = worker.build_result("base", manifest, summary, identity, {"name": "base"}, {})
    assert result["label"] == LABEL
    assert result["n_cases"] == 20
    assert result["seed"] == 0
    assert "cstr_probe" in result["metrics"]
    assert "other 18 cases" in result["label_scope"]
    claims = worker.claims(False)
    assert claims["excluded_from_actual_training"].startswith("no claim")
    assert "launcher" in claims["code_sha"]
    assert worker.claims(True)["code_sha"].startswith("confirmed")
    short = dict(summary, records=summary["records"][:19])
    with pytest.raises(ValueError):
        worker.build_result("base", manifest, short, identity, {"name": "base"}, {})


def test_code_files_exist_and_digest_is_stable():
    digest, files = worker.code_identity()
    assert set(files) == set(worker.CODE_FILES)
    assert worker.code_identity()[0] == digest
    assert re.fullmatch(r"[0-9a-f]{64}", digest)


def test_code_digest_tracks_content_and_names(tmp_path):
    for name in worker.CODE_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    before, _ = worker.code_identity(tmp_path)
    (tmp_path / worker.CODE_FILES[0]).write_bytes(b"changed")
    changed, _ = worker.code_identity(tmp_path)
    assert changed != before
    (tmp_path / worker.CODE_FILES[-1]).unlink()
    with pytest.raises(ValueError, match="missing"):
        worker.code_identity(tmp_path)


def test_code_sha_unverifiable_without_git(tmp_path):
    assert worker.check_code_sha(CODE_SHA, tmp_path) is False


def test_pair_requires_matching_identity_and_base(tmp_path):
    base = write_result(tmp_path / "base", "base", score=0.5)
    tuned = write_result(tmp_path / "tuned", "tuned", score=0.75)
    out = tmp_path / "pair"
    out.mkdir()
    report = worker.pair_results(base, tuned, out)
    assert json.loads((out / worker.PAIR_NAME).read_text(encoding="utf-8")) == report
    assert report["label"] == LABEL
    assert report["base"]["tree_sha256"] == BASE_TREE
    assert report["tuned"]["adapter"] == {"checkpoint_step": 100}
    assert report["base"]["submission_violation_count"] == 2
    assert report["tuned"]["submission_violation_count"] == 3
    assert report["base"]["raw_quoted_float_violation_count"] == 1
    assert report["tuned"]["metrics"]["pooled"]["mean_normalized_task_score"] == 1.0
    assert math.isclose(report["delta_tuned_minus_base"]["pooled"]["mean_task_score"], 0.25)
    assert math.isclose(
        report["delta_tuned_minus_base"]["pooled_excluding_cstr"]["mean_task_score"], 0.25
    )
    assert report["delta_tuned_minus_base"]["cstr_probe"]["family_held_out_probe"] is True
    assert set(report["delta_tuned_minus_base"]["per_suite"]) == set(worker.SUITE_COUNTS)
    assert len(report["cases"]) == 20
    # A result file path works as well as its directory.
    assert worker.pair_results(base / worker.RESULT_NAME, tuned, out) == report


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"code_sha": "9" * 40}, "code_sha"),
        ({"image": "sha256:" + "9" * 64}, "image_digest"),
        ({"scorer": "9" * 64}, "scorer_files_sha256"),
        ({"base_tree": "9" * 64}, "different base tree"),
    ],
)
def test_pair_rejects_mismatched_tuned_run(tmp_path, override, message):
    base = write_result(tmp_path / "base", "base")
    tuned = write_result(tmp_path / "tuned", "tuned", **override)
    out = tmp_path / "pair"
    out.mkdir()
    with pytest.raises(ValueError, match=message):
        worker.pair_results(base, tuned, out)
    assert not (out / worker.PAIR_NAME).exists()


def test_pair_rejects_different_manifest(tmp_path):
    other = manifest_dict()
    other["episodes"][0]["case"]["fault"] = "another_fault"
    base = write_result(tmp_path / "base", "base")
    tuned = write_result(tmp_path / "tuned", "tuned", manifest=other)
    out = tmp_path / "pair"
    out.mkdir()
    with pytest.raises(ValueError, match="manifest_sha256"):
        worker.pair_results(base, tuned, out)


def tamper_summary(result):
    result["embedded"]["summary_json"] += "\n"


def tamper_manifest(result):
    result["embedded"]["manifest_json"] += "\n"


def tamper_metrics(result):
    result["metrics"]["pooled"]["mean_task_score"] = 0.0


def drop_case(result):
    result["cases"].pop()


def mark_failed(result):
    result["status"] = "failed"


def relabel(result):
    result["label"] = "devscore: held-out, 20 cases"


def drop_embedded(result):
    del result["embedded"]


def test_cached_base_is_one_self_contained_file(tmp_path):
    base = write_result(tmp_path / "base", "base")
    with pytest.raises(ValueError, match="not a complete seed-0 tuned"):
        worker.load_result(base, "tuned")
    cached = tmp_path / "cached-base.json"
    cached.write_bytes((base / worker.RESULT_NAME).read_bytes())
    assert worker.load_result(cached, "base")["label"] == LABEL


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        (tamper_summary, "summary_sha256"),
        (tamper_manifest, "Embedded manifest"),
        (tamper_metrics, "does not match its own summary"),
        (drop_case, "does not match its own summary"),
        (mark_failed, "not a complete"),
        (relabel, "not a complete"),
        (drop_embedded, "not a well-formed"),
    ],
)
def test_load_result_rejects_tampering(tmp_path, tamper, message):
    base = write_result(tmp_path / "base", "base")
    result = json.loads((base / worker.RESULT_NAME).read_text(encoding="utf-8"))
    tamper(result)
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        worker.load_result(broken, "base")


def test_failure_keeps_evidence_and_never_emits_a_label(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "0")
    monkeypatch.setenv("HF_TOKEN", "unset-by-test")
    assert worker.main(scoring_argv(tmp_path)) == 1
    out = tmp_path / "out"
    failure = json.loads((out / worker.FAILURE_NAME).read_text(encoding="utf-8"))
    assert failure["status"] == "failed"
    assert failure["label"] is None
    assert failure["arm"] == "base"
    assert failure["seed"] == 0
    assert failure["evidence_so_far"]["manifest_sha256"] == HEX
    assert not (out / worker.RESULT_NAME).exists()
    assert LABEL not in (out / worker.FAILURE_NAME).read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        worker.main(scoring_argv(tmp_path))


def test_canary_arguments_and_summary():
    manifest = manifest_dict()
    manifest["episodes"] = manifest["episodes"][:1]
    summary = summary_for(manifest, HEX)
    worker.validate_summary(summary, manifest, HEX, "base", BASE_TREE)


def test_canary_cli_is_base_only(tmp_path):
    assert worker.parse_args(scoring_argv(tmp_path, "--episodes", "1")).episodes == 1
    with pytest.raises(SystemExit):
        worker.parse_args(scoring_argv(tmp_path, "--episodes", "1", "--matrix"))
    with pytest.raises(SystemExit):
        worker.parse_args(scoring_argv(tmp_path, "--episodes", "1", arm="tuned"))


def test_launcher_emits_paired_canary_spec_and_preflights(tmp_path, monkeypatch):
    import importlib.util

    path = Path(__file__).with_name("devscore.py")
    spec = importlib.util.spec_from_file_location("devscore_launcher", path)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    manifest = launcher.ROOT / "research/devscore/manifest.json"
    raw = manifest.read_bytes()
    bundle = tmp_path / "bundle"
    halo = tmp_path / "halo"
    bundle.write_bytes(b"bundle")
    halo.write_bytes(b"halo")
    monkeypatch.setattr(launcher, "BUNDLE_SHA", launcher.sha(bundle))
    monkeypatch.setattr(launcher, "HALO_SHA", launcher.sha(halo))
    monkeypatch.setattr(launcher.subprocess, "check_output", lambda *a, **k: raw)
    calls = []
    monkeypatch.setattr(launcher, "run", lambda argv, env: calls.append(argv) or 0)
    out = tmp_path / "job"
    assert launcher.main([
        "--adapter-blob", "vault/final/slim.tar.gz", "--archive-sha256", HEX,
        "--checkpoint-step", "1", "--run-id", "devscore-test", "--ref", CODE_SHA,
        "--lab-os-bundle", str(bundle), "--halo-source-archive", str(halo),
        "--runner", "runner.py", "--preflight", "preflight.py",
        "--out-dir", str(out), "--dry-run",
    ]) == 0
    emitted = json.loads((out / "spec.json").read_text())
    assert emitted["kind"] == "eval"
    assert emitted["prefetch_seconds"] <= 900
    assert emitted["labels"]
    shell = emitted["command"][-1]
    assert shell.index("assert HALO_AVAILABLE") < shell.index("--episodes 1") < shell.index("--matrix")
    assert shell.index("eval/devscore/base/devscore.json") > shell.index("--episodes 1")
    assert "--arm base" in shell and "--arm tuned" in shell
    assert "LABOS_KEEP_EPISODES=1" in shell
    assert "preflight.py" in calls[0][1] and "--dry-run" in calls[1]
    assert len(calls) == 2
    preflight = os.environ.get("LABOS_RUNPOD_PREFLIGHT")
    if preflight:
        module_spec = importlib.util.spec_from_file_location("runpod_preflight", preflight)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        failures = [item for item in module.validate(emitted, out) if item[0] == "FAIL"]
        assert failures == []


def test_preflight_failure_prevents_runner(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("launcher_failure", Path(__file__).with_name("devscore.py"))
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    bundle, halo = tmp_path / "bundle", tmp_path / "halo"
    bundle.write_bytes(b"bundle")
    halo.write_bytes(b"halo")
    monkeypatch.setattr(launcher, "BUNDLE_SHA", launcher.sha(bundle))
    monkeypatch.setattr(launcher, "HALO_SHA", launcher.sha(halo))
    raw = (launcher.ROOT / "research/devscore/manifest.json").read_bytes()
    monkeypatch.setattr(launcher.subprocess, "check_output", lambda *a, **k: raw)
    calls = []
    monkeypatch.setattr(launcher, "run", lambda argv, env: calls.append(argv) or 1)
    assert launcher.main([
        "--adapter-blob", "vault/final/slim.tar.gz", "--archive-sha256", HEX,
        "--checkpoint-step", "1", "--run-id", "devscore-test", "--ref", CODE_SHA,
        "--lab-os-bundle", str(bundle), "--halo-source-archive", str(halo),
        "--runner", "runner.py", "--preflight", "preflight.py", "--out-dir", str(tmp_path / "out"),
    ]) == 1
    assert len(calls) == 1
