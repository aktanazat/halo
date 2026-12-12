"""Local test inputs shared across the Lab OS Halo suites."""

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent


def pytest_configure(config):
    # Preserve the caller's pinned simulator. Also expose the team sibling to CLI tests.
    source = PROJECT.parent / "lab_os"
    if not (source / "src" / "lab_os").is_dir():
        return
    paths = [str(source)]
    spec = importlib.util.find_spec("lab_os")
    if spec is None or spec.origin is None:
        paths.append(str(source / "src"))
    sys.path.extend(path for path in paths if path not in sys.path)
    inherited = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    patch = pytest.MonkeyPatch()
    patch.setenv("PYTHONPATH", os.pathsep.join(filter(None, dict.fromkeys([*inherited, *paths]))))
    config.add_cleanup(patch.undo)


@pytest.fixture(scope="session")
def sealed_holdout_path():
    path = PROJECT / "research" / "holdout" / "sealed_holdout_v2.json"
    try:
        path.stat()
    except FileNotFoundError:
        pytest.skip("private sealed_holdout_v2.json is unavailable")
    return path


@pytest.fixture
def valid_production_report(sealed_holdout_path):
    """Build a fresh synthetic report bound to the release manifest."""
    data = sealed_holdout_path.read_bytes()
    manifest = json.loads(data)
    digest = hashlib.sha256(data).hexdigest()

    def group(n):
        return {
            "requested_episodes": n,
            "metrics": {
                "task_score": {
                    "base": 0.2,
                    "tuned": 0.3,
                    "delta": 0.1,
                    "ci95": [0.05, 0.15],
                    "episodes": n,
                    "paired_runs": n * 3,
                }
            },
        }

    return {
        "schema": "labos.paired_holdout.report.v2",
        "primary": "overall",
        "status": {
            "primary": {
                "partial": False,
                "partial_reasons": [],
                "primary_eligible": True,
                "primary_ineligibility_reasons": [],
            }
        },
        "source": {
            "schema": "labos.paired_holdout.v1",
            "manifest_sha256": digest,
            "lab_os_commit": manifest["lab_os_commit"],
            "grade_version": manifest["grade_version"],
            "seeds": [0, 1, 2],
            "observed_seeds": [0, 1, 2],
            "partial": False,
            "primary_eligible": True,
            "primary_ineligibility_reasons": [],
            "driver_sandbox": {
                "provider": "modal",
                "app_id": "ap-test",
                "image_id": "im-test",
                "image_definition_sha256": "1" * 64,
                "evaluator_sha256": "2" * 64,
                "modal_sdk_version": "1.0",
            },
            "scope": "full manifest",
            "policies": {
                "base": {"policy": "openai", "url": "http://base.test/v1", "model": "base"},
                "tuned": {"policy": "openai", "url": "http://tuned.test/v1", "model": "tuned"},
            },
        },
        "overall": group(92),
        "strata": {"text": group(20), "screencheck_a": group(36), "screencheck_b": group(36)},
        "primary_task_score_ci": {"method": "paired_t", "n": 92, "df": 91, "ci95": [0.04, 0.16]},
    }
