"""Observe the public native-tool episode loop without changing its requests or grading."""

import sys
from pathlib import Path

from .display import STATIONS, number


def live(console, args):
    project = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(project), str(project.parent / "lab_os/src")]
    from ..serve import bench

    task_type, request_step = bench.LabTask, bench.request_step
    assistant = latency = None

    class ObservedTask(task_type):
        def __init__(self, suite, seed, **kwargs):
            super().__init__(suite, seed, **kwargs)
            state = self.snapshot(include_hidden=False)
            console.start(suite, f"Live simulator  |  TRAIN seed {seed}  |  measured model latency",
                          panel(state), budget=state.get("budget_remaining"), readback=pending(state))

        def call(self, name, arguments):
            result = super().call(name, arguments)
            state = self.snapshot(include_hidden=False)
            console.step(name, arguments, result, panel=panel(state), budget=result.get("budget_remaining"),
                         readback=pending(state), assistant=assistant if self.domain != "manual2driver" else None,
                         latency=latency)
            return result

    def observed_request(url, body, step, **kwargs):
        nonlocal assistant, latency
        response = request_step(url, body, step, **kwargs)
        (choice,) = response["choices"]
        content = choice["message"].get("content")
        assistant = content if isinstance(content, str) else None
        latency = step["total_latency_s"]
        return response

    suites = STATIONS if args.instrument == "all" else (args.instrument,)
    errors = 0
    bench.LabTask, bench.request_step = ObservedTask, observed_request
    try:
        for suite in suites:
            assistant = latency = None
            episode, steps = bench.run_episode({"suite": suite, "seed": args.seed}, args.endpoint,
                                               args.model, m2d_sandbox="bubblewrap")
            # Setup can fail before the native loop initializes a task.
            if getattr(console, "station", None) != suite:
                console.start(suite, f"Live simulator  |  TRAIN seed {args.seed}", {})
            score = episode["task_score"]
            termination = episode["termination"]
            if termination == "error":
                errors += 1
            outcome = {"environment_done": "environment done", "turn_limit": "turn limit", "error": "error"}[termination]
            duration = f"Wall: {episode['wall_s']:.2f} s  |  Model requests: {sum(s.get('model_requests', 0) for s in steps)}"
            if number(hours := episode["simulated_lab_hours"]):
                duration += f"  |  Simulated elapsed: {hours * 3600:.3g} s"
            if episode["error"]:
                duration = f"{episode['error'].split(':', 1)[0]}  |  {duration}"
            console.finish(outcome, f"{score:.3f}" if number(score) else "unscored",
                           safety=episode["safety_violation_count"], damage=episode["irreversible_damage"],
                           detail=duration)
    finally:
        bench.LabTask, bench.request_step = task_type, request_step
    console.scorecard()
    return bool(errors)


def panel(state):
    return {**state, **state.get("telemetry", {})}


def pending(state):
    if "pending_readback" in state:
        return state["pending_readback"]
    if "pending_assertion" in state:
        assertion = state["pending_assertion"]
        return [assertion] if assertion else []
    return None
