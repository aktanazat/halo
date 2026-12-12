#!/bin/sh
# CPU checks for the repository. Run on the Mac from any working directory.
set -eu
cd "$(CDPATH= cd "$(dirname "$0")/.." && pwd)"
mode=full
if [ "${1:-}" = "--fast" ]; then
    mode=fast
    shift
fi
if [ "$#" -ne 0 ]; then
    echo "Usage: sh scripts/check.sh [--fast]" >&2
    exit 2
fi

start=$(date +%s)
finish() {
    status=$?
    trap - 0
    printf '\nCheck wall time: %s seconds (exit %s)\n' "$(( $(date +%s) - start ))" "$status"
    exit "$status"
}
trap finish 0

run_stage() {
    stage_name=$1
    shift
    stage_start=$(date +%s)
    if "$@"; then
        stage_status=0
    else
        stage_status=$?
    fi
    printf 'Stage %s: %s seconds (exit %s)\n' \
        "$stage_name" "$(( $(date +%s) - stage_start ))" "$stage_status"
    return "$stage_status"
}

check_changed() {
    .v/bin/python - <<'PY'
import os
from pathlib import Path
import subprocess
import sys

roots = {"credits", "evals", "media", "research", "site", "train"}
commands = (
    ["git", "diff", "--name-only", "--diff-filter=ACMRTUXB", "-z", "HEAD", "--"],
    ["git", "ls-files", "--others", "--exclude-standard", "-z"],
)
paths = set()
for command in commands:
    for raw in subprocess.check_output(command).split(b"\0"):
        if not raw:
            continue
        path = Path(os.fsdecode(raw))
        if path.parts[0] in roots and path.suffix in {".py", ".pyi", ".ipynb"} and path.is_file():
            paths.add(str(path))
if not paths:
    print("No changed Python files to lint or format-check.")
    sys.exit(0)
files = sorted(paths)
result = 0
for args in (["check"], ["format", "--check"]):
    result |= subprocess.run(
        [".v/bin/ruff", *args, "--force-exclude", "--", *files], check=False
    ).returncode
sys.exit(result)
PY
}


if [ ! -x .v/bin/python ]; then
    uv venv --python 3.12 .v
fi
.v/bin/python -c 'import sys; assert sys.version_info[:2] == (3, 12), "Remove .v and recreate it with Python 3.12"'
run_stage setup uv pip install --python .v/bin/python -r requirements-check.txt
.v/bin/python -c 'import os; print("ruff path:", os.path.realpath(".v/bin/ruff"))'
.v/bin/ruff --version

status=0
if [ "$mode" = fast ]; then
    run_stage changed-ruff check_changed || status=1
else
    run_stage ruff .v/bin/ruff check credits evals media research site train || status=1
    run_stage format .v/bin/ruff format --check credits evals media research site train || status=1
fi
run_stage audit .v/bin/python submission/audit.py submission site || status=1
# Build from HEAD so local files, the sealed inventory and simulator cannot
# enter the judge tree. Keep private export metadata outside that tree.
public_export() (
    unset PYTHONPATH LAB_OS_SRC
    public_tmp=$(mktemp -d "${TMPDIR:-/tmp}/public.XXXXXXXX") || exit 1
    trap 'rm -rf "$public_tmp"' 0
    trap 'exit 1' HUP INT TERM
    PUBLIC_TMP=$public_tmp
    export PUBLIC_TMP
    PATH="$PWD/.v/bin:$PATH"
    export PATH
    HOME="$public_tmp/home"
    export HOME
    mkdir -p "$HOME" || exit 1
    python - <<'PY' || exit 1
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tarfile

tmp = Path(os.environ["PUBLIC_TMP"])
metadata = tmp / "metadata"
for name in ("submission/check_public.py", "submission/PUBLIC_ALLOWLIST.txt",
             "submission/SEALED_RELEASE.txt"):
    path = metadata / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(subprocess.check_output(["git", "show", "HEAD:" + name]))
sys.path.insert(0, str(metadata / "submission"))
import check_public

patterns, exemptions = check_public.read_allowlist(metadata, required=True)
release = check_public.read_release_paths(metadata)
tracked = subprocess.check_output(["git", "ls-tree", "-rz", "--name-only", "HEAD"])
paths = tracked.decode("utf-8").split("\0")
included = [
    p for p in paths if p and p not in release
    and any(check_public.path_matches(p, pattern) for pattern in patterns)
]
if not included:
    raise SystemExit("Empty public export")
archive = subprocess.check_output(["git", "archive", "HEAD", "--", *included])
export = tmp / "export"
export.mkdir()
with tarfile.open(fileobj=io.BytesIO(archive)) as tf:
    tf.extractall(export, filter="data")
if check_public.check(export, included, patterns, source_exemptions=exemptions,
                      release_paths=release, export=True):
    raise SystemExit("Public export validation failed")
PY
    cd "$public_tmp/export" || exit 1
    python -c 'import importlib.util,sys; sys.exit(importlib.util.find_spec("lab_os") is not None)' &&
        sh scripts/check_public_tests.sh
)
run_stage public public_export || status=1

if [ -z "${LAB_OS_SRC:-}" ] && [ -d "$HOME/sm/src/lab-os" ] &&
    [ "$(git -C "$HOME/sm/src/lab-os" rev-parse HEAD 2>/dev/null || :)" = d5855c499ed4e601e1377a991d942e25f4689545 ]; then
    LAB_OS_SRC="$HOME/sm/src/lab-os"
fi

set -- research train site media
if [ -n "${LAB_OS_SRC:-}" ]; then
    LAB_OS_SRC=$(CDPATH= cd "$LAB_OS_SRC" && pwd)
    revision=$(git -C "$LAB_OS_SRC" rev-parse HEAD)
    if [ "$revision" != d5855c499ed4e601e1377a991d942e25f4689545 ]; then
        echo "ERROR: LAB_OS_SRC must be a checkout at d5855c499ed4e601e1377a991d942e25f4689545 (found $revision)." >&2
        exit 1
    fi
    PYTHONPATH="$LAB_OS_SRC:$LAB_OS_SRC/src${PYTHONPATH:+:$PYTHONPATH}"
    export PYTHONPATH
else
    echo 'SKIPPING research/holdout/tests/test_paired_eval.py: set LAB_OS_SRC to the pinned Lab OS checkout.' >&2
    set -- "$@" --ignore=research/holdout/tests/test_paired_eval.py
fi

if [ -z "${PILOT_ASSETS:-}" ] && [ -n "${LAB_OS_SRC:-}" ]; then
    candidate="$HOME/.cache/huggingface/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
    if [ -f "$candidate/tokenizer_config.json" ] &&
        .v/bin/python -c 'import sys; sys.path.insert(0, "train/sft"); from pilot_native import native_contract; native_contract(sys.argv[1], sys.argv[2])' \
            "$LAB_OS_SRC/src/lab_os/screencheck/env.py" "$PWD/evals/modal/screencheck_native_tools.py" 2>/dev/null; then
        PILOT_ASSETS="$candidate"
    fi
fi

if [ -n "${LAB_OS_SRC:-}" ] && [ -n "${PILOT_ASSETS:-}" ]; then
    PILOT_ENV="$LAB_OS_SRC/src/lab_os/screencheck/env.py"
    PILOT_WRAPPER="$PWD/evals/modal/screencheck_native_tools.py"
    export PILOT_ENV PILOT_WRAPPER PILOT_ASSETS
else
    echo 'SKIPPING train/sft/tests/test_pilot_native.py: set LAB_OS_SRC and PILOT_ASSETS to the local pinned Gemma tokenizer snapshot.' >&2
    set -- "$@" --ignore=train/sft/tests/test_pilot_native.py
fi
if [ "$mode" = fast ]; then
    set -- "$@" -m "not slow"
fi
set -- "$@" -n "${LABOS_PYTEST_WORKERS:-2}" --dist=worksteal
run_stage pytest .v/bin/python -m pytest -x -q --durations=15 "$@" || status=1
exit "$status"
