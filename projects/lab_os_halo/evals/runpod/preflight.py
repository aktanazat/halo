"""Conservative static checks for RunPod job specs; never executes their commands."""

import argparse
import json
import math
import re
import shlex
import sys
from pathlib import Path

LIMIT = 2_500_000_000


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def shell_text(command):
    if isinstance(command, str):
        return command
    if isinstance(command, list) and all(isinstance(x, str) for x in command):
        for i, arg in enumerate(command[:-1]):
            if arg in ("-c", "-lc"):
                return command[i + 1]
        return shlex.join(command)
    return ""


def validate(spec, base, models=1, per_model=52):
    results = []

    def check(ok, name, detail):
        results.append(("PASS" if ok else "FAIL", name, detail))

    def warn(name, detail):
        results.append(("WARN", name, detail))

    disk = spec.get("disk_gb")
    required = max(400, models * per_model + 50)
    check(number(disk) and disk >= required, "disk", f"disk_gb must be >= {required:g} GB")
    env = spec.get("env", {})
    if not isinstance(env, dict):
        env = {}
        check(False, "env", "env must be an object")
    command = shell_text(spec.get("command"))
    xet = env.get("HF_HUB_DISABLE_XET") == "1" or bool(re.search(r"(?:^|[;\s])(?:export\s+)?HF_HUB_DISABLE_XET=['\"]?1['\"]?(?=\s|;|$)", command))
    check(xet, "xet", "set HF_HUB_DISABLE_XET=1")
    home = env.get("HF_HOME")
    if home is None:
        match = re.search(r"(?:^|[;\s])(?:export\s+)?HF_HOME=['\"]?([^\s;'\"]+)", command)
        home = match.group(1) if match else ""
    check(isinstance(home, str) and (home == "/tmp" or home.startswith("/tmp/")) and ".." not in home.split("/"), "hf_home", "HF_HOME must be an absolute /tmp path")
    unsafe_snapshot = bool(re.search(r"/workspace/[^\s;'\"]*(?:snapshot|models--)", command, re.IGNORECASE))
    check(not unsafe_snapshot, "snapshot", "snapshot paths must not use /workspace; verify dynamic paths manually")
    first = command.strip().split(";", 1)[0].strip()
    df = bool(re.fullmatch(r"df\s+-h\s+/tmp\s+/workspace", first))
    # Recognize a fail-fast Python assertion on shutil.disk_usage; do not infer shell arithmetic.
    guard = bool(re.search(r"assert\s+shutil\.disk_usage\(['\"]/(?:tmp)['\"]\)\.free\s*>=\s*150\s*\*\s*1024\s*\*\*\s*3", command))
    guard_pos = command.find("assert ")
    guarded = df and guard and guard_pos > 0 and bool(re.search(r"(?:^|;)\s*set\s+-[a-z]*e[a-z]*\s*;", command[:guard_pos]))
    check(guarded, "tmp_guard", "first shell step must be df -h /tmp /workspace and a fail-fast 150 GiB guard")
    inputs = spec.get("blob_inputs", [])
    sizes = spec.get("blob_input_sizes", {})
    if not isinstance(inputs, list) or not isinstance(sizes, dict):
        check(False, "blob_inputs", "blob_inputs must be a list and blob_input_sizes an object")
        inputs, sizes = [], {}
    total = 0
    unknown = False
    archives = []
    for item in inputs:
        if not isinstance(item, dict):
            check(False, "blob_inputs", "each blob input must be an object")
            continue
        blob = item.get("blob", "")
        if not isinstance(blob, str):
            check(False, "blob_inputs", "blob name must be text")
            continue
        if re.search(r"(?:^|/)(?:outputs?|training[-_]?outputs?)(?:\.|[-_])", blob, re.IGNORECASE):
            archives.append(blob)
        size = sizes.get(blob)
        if size is None and isinstance(item.get("path"), str):
            try:
                size = (base / item["path"]).stat().st_size
            except OSError:
                pass
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            unknown = True
        else:
            total += size
    check(not archives, "output_archives", "full outputs archives forbidden; transfer final adapter files only")
    if total > LIMIT:
        check(False, "blob_size", f"declared bytes {total} exceed {LIMIT}")
    elif unknown:
        warn("blob_size", f"at least {total} bytes; one or more sizes unknown")
    else:
        check(True, "blob_size", f"declared bytes {total} <= {LIMIT}")
    budget = spec.get("prefetch_seconds")
    check(number(budget) and budget <= 900 and budget * 5_000_000 >= total, "prefetch", "prefetch_seconds <= 900 and >= declared bytes / 5 MB/s")
    if inputs and unknown:
        warn("prefetch_size", "unknown input sizes prevent proving transfer budget sufficient")
    if inputs:
        warn("prefetch_enforcement", "use a runner that enforces prefetch_seconds; older runners ignore it")
    timeout, cap = spec.get("timeout_seconds"), spec.get("max_cost_usd")
    check(number(timeout) and number(cap), "budget", "positive timeout_seconds and max_cost_usd required")
    rate = spec.get("gpu_hourly_rate_usd")
    count = spec.get("gpu_count", 1)
    if rate is None:
        warn("rate", "GPU hourly rate absent; cost consistency unverified")
    else:
        check(number(rate) and number(count) and number(timeout) and number(cap) and cap >= rate * count * timeout / 3600, "rate", "cap must cover GPU rate x count x timeout; excludes overhead and disk")
    check(isinstance(spec.get("run_id"), str) and bool(spec["run_id"].strip()), "run_id", "run_id required")
    labels = spec.get("labels")
    check(isinstance(labels, dict) and bool(labels) and all(isinstance(k, str) and k and isinstance(v, str) and v for k, v in labels.items()), "labels", "nonempty labels object required")
    kind = spec.get("kind")
    check(kind in (None, "eval", "train"), "kind", "kind must be 'eval' or 'train' when set")
    is_eval = kind == "eval" or (kind is None and bool(re.search(r"eval|judge", str(spec.get("run_id", "")) + " " + command, re.IGNORECASE)))
    if is_eval:
        keep = env.get("LABOS_KEEP_EPISODES") == "1" or bool(re.search(r"LABOS_KEEP_EPISODES=['\"]?1(?:['\"]|\s|;|$)", command))
        check(keep, "episodes", "eval must set LABOS_KEEP_EPISODES=1")
        halo = re.search(r"assert\s+(?:lab_os\.halo_env\.)?HALO_AVAILABLE", command)
        imported = "lab_os.halo_env" in command
        canary = re.search(r"--(?:episodes|num-episodes|max-episodes)(?:=|\s+)1\b", command)
        full = re.search(r"--full\b|--matrix\b", command)
        check(bool(halo and imported and canary and (not full or canary.start() < full.start()) and halo.start() < canary.start()), "canary", "assert HALO_AVAILABLE, then run one-episode canary before matrix")
    unsafe = [k for k, v in env.items() if isinstance(k, str) and re.search(r"KEY|TOKEN|SECRET|PASSWORD", k, re.IGNORECASE) and v not in (None, "")]
    check(not unsafe, "env_secrets", "sensitive env names must not have nonempty values")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--expect-gb-per-model", type=float, default=52)
    parser.add_argument("--models", type=int, default=1)
    args = parser.parse_args()
    if not number(args.expect_gb_per_model) or not number(args.models):
        parser.error("model count and size must be positive")
    try:
        spec = json.loads(args.spec.read_text(encoding="utf-8"))
        if not isinstance(spec, dict):
            raise ValueError("spec must be an object")
        results = validate(spec, args.spec.parent, args.models, args.expect_gb_per_model)
    except (OSError, ValueError) as exc:
        print(f"FAIL spec: {type(exc).__name__}")
        return 1
    for status, name, detail in results:
        print(f"{status} {name}: {detail}")
    return int(any(status == "FAIL" for status, _, _ in results))


if __name__ == "__main__":
    sys.exit(main())
