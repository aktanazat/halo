import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
COMMAND = ROOT / "projects/lab_os_halo/submission/eval_command.py"
STOCK = "google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
MOUNT_ERROR = "bwrap: Can't mount proc on /newroot/proc: Operation not permitted"
FIVE_SUITES = ["hplc", "ppms", "potentiostat", "cstr", "screencheck"]

pytestmark = pytest.mark.skipif(os.name != "posix" or not shutil.which("timeout"),
                                reason="the submitted command uses bash and GNU timeout")

# Stand in for dependency setup and the evaluator subprocess, not either submitted wrapper.
PYTHON_STUB = """
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
mode = os.environ["TEST_JAIL_MODE"]
if args == ["-"]:
    source = sys.stdin.read()
    if "build_sandbox" in source and mode == "smoke":
        sys.exit(os.environ["TEST_MOUNT_ERROR"])
    assert "build_sandbox" in source or "HALO_AVAILABLE" in source
elif args[:2] == ["-m", "pip"]:
    pass
elif args[:1] == ["-c"] and "snapshot_download" in args[1]:
    print("unused-model-snapshot")
elif args[:2] == ["-m", "evals.serve_eval"]:
    suites = ["hplc", "ppms", "potentiostat", "cstr", "screencheck"]
    if mode != "healthy":
        harness = args[args.index("--") + 1:]
        assert harness[:3] == ["python3", "-m", "evals.run_baselines"]
        assert harness[harness.index("--suites") + 1:] == suites
        assert harness[harness.index("--seeds") + 1] == "{seeds}"
        assert harness[harness.index("--out") + 1] == "{out}"
        assert "--vision" in harness
    else:
        assert "--" not in args
        suites.append("manual2driver")
    arm = args[args.index("--arm") + 1]
    seed = int(args[args.index("--seeds") + 1])
    episodes = int(args[args.index("--episodes") + 1])
    out = Path(args[args.index("--out") + 1]) / arm
    for slot, suite in enumerate(suites):
        path = out / "replay" / suite
        path.mkdir(parents=True)
        for index in range(episodes):
            replay = {
                "episode": {"suite": suite, "seed": seed, "index": index,
                            "episode_seed": 1000 + seed * 24 + slot * 4 + index},
                "metrics": {"task_score": 0.25 if arm == "base" else 0.5},
            }
            (path / f"seed{seed}-ep{index}.json").write_text(json.dumps(replay), encoding="utf-8")
    (out / "summary.json").write_text('{"halo_available": true}', encoding="utf-8")
else:
    os.execv(sys.executable, [sys.executable, *args])
"""


@pytest.mark.parametrize(("mode", "error"), [("missing", "missing bwrap"), ("smoke", MOUNT_ERROR),
                                               ("healthy", None)])
def test_submitted_command_keeps_five_suite_scores_when_jail_fails(tmp_path, mode, error):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("bash", "timeout", "mktemp", "rm", "cat", "mkdir"):
        (bin_dir / name).symlink_to(shutil.which(name))
    for name in ("bwrap", "unshare", "newuidmap", "newgidmap"):
        if mode != "missing" or name != "bwrap":
            (bin_dir / name).symlink_to(shutil.which("true"))
    stub = tmp_path / "python_stub.py"
    stub.write_text(PYTHON_STUB, encoding="utf-8")
    launcher = bin_dir / "python3"
    launcher.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -B {shlex.quote(str(stub))} "$@"\n',
                        encoding="utf-8")
    launcher.chmod(0o755)
    out = tmp_path / "result"
    child = subprocess.run(
        [sys.executable, "-B", str(COMMAND), "--seeds", "3", "--base", STOCK,
         "--trained", "example/model@" + "a" * 40, "--out", str(out)],
        cwd=ROOT, env=os.environ | {"PATH": str(bin_dir), "LABOS_PRIVATE_MERGE_DIR": "",
                                    "TEST_JAIL_MODE": mode, "TEST_MOUNT_ERROR": MOUNT_ERROR},
        capture_output=True, text=True, timeout=40, check=False,
    )
    assert child.returncode == 0, (child.stdout, child.stderr)
    receipt = json.loads((out / "receipt.json").read_text(encoding="utf-8"))
    aggregate = receipt["aggregate"]
    assert aggregate["matched_repeats"] == 3
    if error:
        assert child.stderr.count("Manual2Driver jail_unavailable") == 6
        assert error in child.stderr
        assert aggregate["suite_scores"]["manual2driver"] == {"base": 0, "tuned": 0, "delta": 0}
    else:
        assert "jail_unavailable" not in child.stderr
    for pair in receipt["pairs"]:
        assert pair["status"] == "matched"
        for arm, score in (("base", 0.25), ("tuned", 0.5)):
            suites = pair["arms"][arm]["suites"]
            for suite in FIVE_SUITES:
                assert suites[suite] == {"episodes": 4, "dispositions": {"scored": 4}, "score": score}
            m2d = suites["manual2driver"]
            if error:
                assert m2d["score"] == 0 and m2d["episodes"] == 0
                assert m2d["disposition"] == "jail_unavailable" and error in m2d["error"]
            else:
                assert m2d == {"episodes": 4, "dispositions": {"scored": 4}, "score": score}
    weight = 5 / 6 if error else 1
    assert aggregate["scores"] == pytest.approx({"baseline": 0.25 * weight, "value": 0.5 * weight,
                                                 "delta": 0.25 * weight})
