import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

MODULE = Path(__file__).with_name("preflight.py")
spec = importlib.util.spec_from_file_location("runpod_preflight", MODULE)
preflight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preflight)


def valid():
    return {
        "run_id": "eval-123", "labels": {"project": "labos"},
        "disk_gb": 400, "gpu_count": 1, "gpu_hourly_rate_usd": 4,
        "timeout_seconds": 3600, "max_cost_usd": 5,
        "env": {"HF_HUB_DISABLE_XET": "1", "HF_HOME": "/tmp/hf", "LABOS_KEEP_EPISODES": "1"},
        "blob_inputs": [{"blob": "runs/final/adapter_model.safetensors", "dest": "inputs/model", "sha256": "a" * 64}],
        "blob_input_sizes": {"runs/final/adapter_model.safetensors": 975_000_000},
        "prefetch_seconds": 300,
        "command": ["bash", "-c", "df -h /tmp /workspace; set -eu; python -c 'import shutil; assert shutil.disk_usage(\"/tmp\").free >= 150 * 1024**3'; python -c 'import lab_os.halo_env; assert lab_os.halo_env.HALO_AVAILABLE'; python eval.py --episodes 1 && python eval.py --full"],
    }


def statuses(data, tmp_path, **kwargs):
    return {name: status for status, name, _ in preflight.validate(data, tmp_path, **kwargs)}


def test_good_spec_and_model_capacity(tmp_path):
    data = valid()
    result = statuses(data, tmp_path)
    assert not [name for name, status in result.items() if status == "FAIL"]
    assert result["prefetch_enforcement"] == "WARN"
    assert statuses(data, tmp_path, models=7)["disk"] == "FAIL"


@pytest.mark.parametrize("change,field", [
    (lambda s: s["env"].pop("HF_HUB_DISABLE_XET"), "xet"),
    (lambda s: s["env"].update(HF_HOME="/workspace/hf"), "hf_home"),
    (lambda s: s.update(disk_gb=300), "disk"),
    (lambda s: s.update(command=["bash", "-c", "echo start; df -h /tmp /workspace"]), "tmp_guard"),
    (lambda s: s.update(command=["bash", "-c", "df -h /tmp /workspace; echo no guard"]), "tmp_guard"),
    (lambda s: s["blob_input_sizes"].update({"runs/final/adapter_model.safetensors": 2_600_000_000}), "blob_size"),
    (lambda s: s["blob_inputs"][0].update(blob="runs/a/outputs.tar.gz"), "output_archives"),
    (lambda s: s.update(prefetch_seconds=100), "prefetch"),
    (lambda s: s.update(prefetch_seconds=901), "prefetch"),
    (lambda s: s.update(max_cost_usd=3), "rate"),
    (lambda s: s.pop("timeout_seconds"), "budget"),
    (lambda s: s.pop("labels"), "labels"),
    (lambda s: s.pop("run_id"), "run_id"),
    (lambda s: s["env"].pop("LABOS_KEEP_EPISODES"), "episodes"),
    (lambda s: s.update(command=["bash", "-c", s["command"][2].replace("--episodes 1", "--episodes 2")]), "canary"),
    (lambda s: s["env"].update(HF_TOKEN="literal"), "env_secrets"),
    (lambda s: s.update(command=["bash", "-c", s["command"][2] + "; echo /workspace/models--foo/snapshots/bar"]), "snapshot"),
])
def test_independent_failures(tmp_path, change, field):
    data = valid()
    change(data)
    assert statuses(data, tmp_path)[field] == "FAIL"


def test_missing_size_warns_and_local_size_is_used(tmp_path):
    data = valid()
    data["blob_input_sizes"] = {}
    assert statuses(data, tmp_path)["blob_size"] == "WARN"
    local = tmp_path / "adapter.safetensors"
    local.write_bytes(b"abc")
    data["blob_inputs"][0]["path"] = str(local)
    assert statuses(data, tmp_path)["blob_size"] == "PASS"


def test_training_spec_skips_eval_gates(tmp_path):
    data = valid()
    data.update(run_id="labos-halo-c1-train", command=["bash", "-c", data["command"][2].split("; python -c 'import lab_os")[0] + "; sh train/halo/c1_run.sh"])
    data["env"].pop("LABOS_KEEP_EPISODES")
    result = statuses(data, tmp_path)
    assert "episodes" not in result and "canary" not in result
    data["kind"] = "eval"
    assert statuses(data, tmp_path)["episodes"] == "FAIL"


def test_cli_failure_does_not_print_sensitive_value(tmp_path):
    data = valid()
    data["env"]["API_KEY"] = "do-not-print-this"
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(data))
    proc = subprocess.run([sys.executable, str(MODULE), "--spec", str(path)], text=True, capture_output=True)
    assert proc.returncode == 1
    assert "FAIL env_secrets" in proc.stdout
    assert "do-not-print-this" not in proc.stdout
