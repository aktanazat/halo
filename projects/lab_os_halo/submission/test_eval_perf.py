"""Offline regression guard for the six-arm dependency cache."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest


SCRIPT = Path(__file__).with_name("eval_command.sh")
STOCK_REV = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"


def exercise(script, root, *, shared, fail_once=False):
    root.mkdir(parents=True)
    bin_dir = root / "bin"
    bin_dir.mkdir()
    cache = root / "cache"
    cache.mkdir()
    trace = root / "trace.jsonl"
    real_python = shutil.which("python3") or shutil.which("python")
    fake = bin_dir / "python3"
    fake.write_text('''#!/usr/bin/env bash
if command -v cygpath >/dev/null; then export FAKE_DEPS="$(cygpath -w "${PYTHONPATH%%:*}")"; fi
exec "$REAL_PYTHON" "$FAKE_HANDLER" "$@"
''', encoding="utf-8")
    fake.chmod(0o755)
    handler = root / "handler.py"
    handler.write_text('''import json, os, pathlib, sys
args = sys.argv[1:]
trace = pathlib.Path(os.environ["TRACE"])
def emit(value):
    with trace.open("a") as f: f.write(json.dumps(value) + "\\n")
if args[:3] == ["-m", "pip", "--isolated"]:
    target = pathlib.Path(args[args.index("--target") + 1])
    emit({"kind":"install", "requirements":(target / "requirements.txt").read_text()})
    (target / "partial").write_text("data")
    marker = pathlib.Path(os.environ["FAIL_MARKER"])
    if os.environ.get("FAIL_ONCE") == "1" and not marker.exists():
        marker.touch(); sys.exit(42)
    (target / "scipy-bytes").write_bytes(b"verified wheel contents")
elif args[:3] == ["-m", "evals.serve_eval", "--arm"]:
    target = pathlib.Path(args[args.index("--out") + 1])
    dep = pathlib.Path(os.environ.get("FAKE_DEPS", os.environ["PYTHONPATH"].split(":")[0]))
    emit({"kind":"eval", "argv":args, "dependency":(dep / "scipy-bytes").read_text()})
    arm = args[3]
    (target / arm).mkdir()
    (target / arm / "summary.json").write_text("{}")
elif args[:1] == ["-c"]:
    print("/fake/merged-snapshot")
elif args[:1] == ["-"]:
    source = sys.stdin.read()
    if len(args) > 1:
        pathlib.Path(args[1]).write_text(json.dumps(args[2:]))
    elif "build_sandbox" in source:
        print("Manual2Driver sandbox preflight: isolated Bubblewrap, network disabled")
else:
    raise SystemExit("unexpected invocation: " + repr(args))
''', encoding="utf-8")
    env = os.environ.copy()
    env.update(PATH=str(bin_dir) + os.pathsep + env.get("PATH", ""),
               REAL_PYTHON=real_python, FAKE_HANDLER=str(handler), TRACE=str(trace),
               FAIL_MARKER=str(root / "failed"))
    env.pop("LABOS_SCIPY_CACHE", None)
    if shared:
        env["LABOS_SCIPY_CACHE"] = str(cache)
    if fail_once:
        env["FAIL_ONCE"] = "1"
    codes = []
    for seed in range(3):
        for arm in ("base", "tuned"):
            env.update(VLLM_MODEL="google/gemma-4-26B-A4B-it" if arm == "base" else "example/tuned",
                       VLLM_REVISION=STOCK_REV if arm == "base" else "a" * 40,
                       LABOS_EVAL_SEED=str(seed), LABOS_EVAL_OUT=str(root / f"{seed}-{arm}"))
            codes.append(subprocess.run(["bash", str(script)], env=env, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, timeout=20).returncode)
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    return codes, events, cache


def canonical_evals(events):
    result = []
    for event in events:
        if event["kind"] != "eval":
            continue
        argv = event["argv"][:]
        argv[argv.index("--out") + 1] = "<out>"
        result.append((argv, event["dependency"]))
    return result


@pytest.mark.skipif(os.name == "nt" or not shutil.which("bash"), reason="requires POSIX bash")
def test_cached_dependency_preserves_launches_and_retries_failed_install(tmp_path):
    baseline, before, _ = exercise(SCRIPT, tmp_path / "baseline", shared=False)
    after_codes, after, _ = exercise(SCRIPT, tmp_path / "after", shared=True)
    assert baseline == after_codes == [0] * 6
    assert len([x for x in before if x["kind"] == "install"]) == 6
    installs = [x for x in after if x["kind"] == "install"]
    assert len(installs) == 1
    assert all(x["requirements"] == installs[0]["requirements"] for x in before if x["kind"] == "install")
    assert canonical_evals(before) == canonical_evals(after)
    codes, events, cache = exercise(SCRIPT, tmp_path / "failure", shared=True, fail_once=True)
    assert codes == [42, 0, 0, 0, 0, 0]
    assert len([x for x in events if x["kind"] == "install"]) == 2
    assert (cache / "scipy" / "scipy-bytes").read_bytes() == b"verified wheel contents"
    assert sorted(p.name for p in cache.iterdir()) == ["scipy"]
