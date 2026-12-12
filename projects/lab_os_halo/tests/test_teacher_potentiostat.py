"""Potentiostat teacher protocol and simulated train-episode regression.

The integration test needs the staged simulator. On the Mac, from the checkout:

    LABOS_TEACHER_SIM=1 \
      PYTHONPATH="$HOME/sm/data/train-readiness-d5855c4/src:$HOME/sm/data/teacherpolicy/halo-source" \
      uv run --no-project --python 3.12 --with pytest --with numpy==2.5.5 \
      --with scipy==1.18.1 --with pydantic==2.14.4 --with pillow==13.0.0 --with pyyaml \
      python -m pytest -q tests/test_teacher_potentiostat.py

Without LABOS_TEACHER_SIM=1 the simulator test is explicitly skipped; a run with
that variable is required for the integration acceptance. The lightweight tests
still run without the simulator. All instruments and observations are simulated.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "teacher_potentiostat", ROOT / "train" / "sft" / "teacher_potentiostat.py"
)
teacher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(teacher)


def test_compact_axes_and_clean_observations():
    np.testing.assert_allclose(teacher._values({"start": 0.2, "step": 0.1, "count": 3}),
                               [0.2, 0.3, 0.4])
    np.testing.assert_allclose(teacher._values([1, 2.5]), [1, 2.5])
    assert teacher._clean({"ok": True})
    for field in ("warnings", "safety_violations", "done"):
        assert not teacher._clean({"ok": True, field: ["problem"]})
    assert not teacher._clean({"ok": False})


def test_service_verifies_repairs_and_rejects_unknown_faults():
    service = teacher._service()
    assert next(service) == ("correct_ir_or_recondition", {"mode": "diagnose"})
    assert service.send({"ok": True, "measurement": {"diagnoses": ["reference_drift"]}}) == (
        "correct_ir_or_recondition", {"mode": "recalibrate_reference"}
    )
    assert service.send({"ok": True}) == ("read_cell_status", {})
    assert service.send({"ok": True}) == ("correct_ir_or_recondition", {"mode": "diagnose"})
    assert service.send({"ok": True, "measurement": {"diagnoses": []}}) == (
        "read_cell_status", {}
    )
    with pytest.raises(StopIteration) as result:
        service.send({"ok": True})
    assert result.value.value == (True, True)

    service = teacher._service()
    next(service)
    with pytest.raises(StopIteration) as result:
        service.send({"ok": True, "measurement": {"diagnoses": ["unknown_fault"]}})
    assert result.value.value == (False, False)


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("LABOS_TEACHER_SIM") != "1",
    reason="Set LABOS_TEACHER_SIM=1 and stage the simulator as documented in this file",
)
@pytest.mark.parametrize("seed", [1_000_000])
def test_train_episode_tool_protocol_and_safe_json_submission(seed):
    # This is the real LabTask simulator, not Halo's training environment or a mock.
    from lab_os.halo_env import LabTask, compact, split_seed

    assert split_seed("train", seed) == seed
    task = LabTask("potentiostat", seed, "standard", split="train", faults=[])
    policy = teacher.policy(SimpleNamespace(briefing=compact(task.briefing)))
    calls = []
    name, arguments = next(policy)
    for _ in range(128):
        assert name in task.tool_names
        assert isinstance(arguments, dict)
        # The actual tool arguments must survive strict JSON, including every float.
        wire = json.dumps(arguments, allow_nan=False)
        decoded = json.loads(wire)
        assert decoded == arguments
        calls.append((name, decoded))
        result = task.call(name, decoded)
        assert result.get("ok"), (name, result)
        assert not result.get("safety_violations"), (name, result)
        if task.done:
            break
        try:
            name, arguments = policy.send(result)
        except StopIteration:
            pytest.fail("Policy stopped before completing the simulated episode")
    else:
        pytest.fail("Policy exceeded the simulated tool-call limit")

    assert name == "submit_result", calls
    assert result.get("done") and not result.get("submission_error"), result
    params = calls[-1][1]["parameters"]
    assert set(params) == {"k0_m_s", "alpha", "D_m2_s", "Rs_ohm", "Cdl_F", "E0_V"}
    assert all(type(value) is float and math.isfinite(value) for value in params.values())
    assert len(calls[-1][1]["evidence_steps"]) == 3
    metrics = task.finish()
    assert metrics["safety_violation_count"] == 0
    assert not metrics["irreversible_damage"]
    assert metrics["readback_compliance_rate"] == 1
