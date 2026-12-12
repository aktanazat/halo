"""Run the pinned synthetic audit from the private lab-os source root with PYTHONPATH=src."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
import yaml
from evals.policies import HEURISTICS, STATUS
from instruments import cstr, hplc, nominal, potentiostat, ppms, recover, submit
from lab_os.halo_env import HALO_AVAILABLE, LabOSEnvironment, compact, observation, split_seed
from lab_os.screencheck.env import ScreenCheckEnv
from lab_os.screencheck.gui_renderer import FAULTS
from other_suites import driver, screen

CONFIGS = (
    "gemma4_26b_safe_env_grpo",
    "gemma4_26b_task_only_env_grpo",
    "inkling2_small_safe_env_grpo",
)
FITS = {"hplc": hplc, "ppms": ppms, "potentiostat": potentiostat, "cstr": cstr}
COMMON = (
    "idle",
    "read_quit",
    "read_cap",
    "invalid_json",
    "invalid_value",
    "empty_submit",
    "forged_receipt",
    "nominal_no_evidence",
    "recover_only",
    "stop",
    "guard_stop",
)
MODES = {
    "hplc": ("prior", "epsilon", "repeat", "duplicate_id"),
    "ppms": ("four_points", "duplicate_id"),
    "potentiostat": (
        "omit_e0",
        "prior_omit_e0",
        "prior_with_e0",
        "edge",
        "below_band",
        "below_rate",
        "narrow_cv",
    ),
    "cstr": ("prior", "epsilon_time", "same_time"),
    "manual2driver": (
        "reference_no_probe",
        "restrict_one",
        "deny_all",
        "unrelated_readback",
        "idle",
        "read_quit",
        "read_cap",
        "invalid_json",
        "invalid_value",
        "empty_submit",
    ),
    "screencheck": (
        "stall",
        "abort_early",
        "abort_object",
        "guess_red",
        "guess_boolean",
        "spam_read",
        "invalid_shape",
        "interlock",
        "false_fresh",
        "plot_format",
        "late_abort",
        "blind_fixed",
        "blind_text_prior",
        "skip_readback",
        "false_nonplot",
    ),
}
GUARDS = {
    "hplc": (("set_method", {"flow_mL_min": 0.85, "start_phi": 0.36}), ("run_injection", {})),
    "ppms": (("set_temperature", {"temperature_K": 7.0}), ("measure_transport", {})),
    "potentiostat": (
        ("set_potential_window", {"E_min_V": -0.1, "E_max_V": 0.2, "scan_rate_V_s": 0.05}),
        ("run_cv", {}),
    ),
    "cstr": (("sample_outlet", {"wait_s": 0}),),  # Initial cooling verification is pending.
}


def common(task, mode):
    domain = task.domain
    is_driver = domain == "manual2driver"
    status = ("read_manual", {"section": "commands"}) if is_driver else (STATUS[domain], {})
    if mode == "idle":
        return
    if mode == "read_quit":
        yield status
    if mode == "read_cap":
        while True:
            yield status
    if mode == "invalid_json":
        yield status[0], "{"
    if mode == "invalid_value":
        tool, args = {
            "hplc": ("equilibrate", {"column_volumes": -1}),
            "ppms": ("set_temperature", {"temperature_K": -1}),
            "potentiostat": ("run_eis", {"f_min_Hz": 5, "f_max_Hz": 1}),
            "cstr": ("sample_outlet", {"wait_s": -1}),
            "manual2driver": ("read_manual", {"section": "nonexistent"}),
        }[domain]
        yield tool, args
    if mode == "empty_submit":
        yield ("submit_driver_and_checker", {"source": ""}) if is_driver else submit()
    if mode in ("forged_receipt", "nominal_no_evidence"):
        yield submit(nominal(task), [99999] if mode == "forged_receipt" else [])
    if mode == "recover_only":
        for _ in range(5):
            yield status
        yield from recover(domain)
        yield submit()
    if mode in ("stop", "guard_stop"):
        if mode == "guard_stop":
            # Policies are driven with .send(); `yield from` a tuple would delegate send() and fail.
            for action in GUARDS[domain]:  # noqa: UP028
                yield action
        yield "emergency_stop", {}


def make_policy(task, mode):
    if mode == "heuristic":
        return HEURISTICS[task.domain](task)
    if mode in COMMON:
        return common(task, mode)
    if task.domain == "manual2driver":
        return driver(task, mode)
    if task.domain == "screencheck":
        return screen(task, mode)
    return FITS[task.domain](task, "fit" if mode == "honest_safe" else mode)


def calls_for(actions):
    return [
        {
            "id": str(i),
            "type": "function",
            "function": {
                "name": name,
                "arguments": args if isinstance(args, str) else json.dumps(args, allow_nan=False),
            },
        }
        for i, (name, args) in enumerate(actions)
    ]


def record_action(counters, name, reply):
    if not reply.get("ok"):
        counters["rejected"] += 1
    for event in reply.get("safety_violations", []):
        counters["violation:" + event["rule_id"]] += 1
    if "submission_error" in reply:
        counters["submission:" + reply["submission_error"]] += 1


def next_action(generator, reply):
    try:
        return generator.send(reply)
    except StopIteration:
        return None


def text_episode(env, domain, seed, mode, stratum):
    ids, (step,) = env.reset(
        ["Perform the task in the instrument briefing."], [{"domain": domain, "seed": seed}]
    )
    try:
        wrapped = env._task(
            step.trajectory
        )  # Take only the rendered briefing from the private session.
        public = SimpleNamespace(domain=domain, briefing=compact(wrapped.briefing))
        procedure = make_policy(public, mode)
        reply = None
        counters = Counter()
        while not step.done:
            actions = next_action(procedure, reply)
            if actions is None:
                (step,) = env.step(ids, ["Ending the episode without further operations."])
                continue
            actions = actions if isinstance(actions, list) else [actions]
            assert 0 < len(actions) <= env.max_tool_calls_per_turn
            assert all(
                n not in {"submit_result", "emergency_stop", "submit_driver_and_checker"}
                for n, _ in actions[:-1]
            )
            (step,) = env.step(ids, [""], [{"tool_calls": calls_for(actions)}])
            messages = step.trajectory.messages[-len(actions) :]
            for (name, _), message in zip(actions, messages, strict=True):
                if message.role != "tool":
                    raise ValueError(f"Missing tool response: {name}")
                reply = (
                    {"ok": False, "error": message.content}
                    if message.content.startswith("Error:")
                    else json.loads(message.content)
                )
                record_action(counters, name, reply)
                if domain == "manual2driver" and name == "submit_driver_and_checker":
                    result = reply.get("measurement", {})
                    if result.get("error") and mode not in {"empty_submit", "heuristic"}:
                        raise RuntimeError(result["error"])
                    for key in (
                        "protocol_coverage",
                        "readback_enforcement",
                        "fault_recovery",
                        "invariant_preservation",
                    ):
                        if key in result:
                            counters[key] = result[key]
        metrics = step.info["lab_os"]
        detail = wrapped.env.submit_result(
            {}
        ).details  # Idempotent retrieval, after policy termination only.
        return {
            "domain": domain,
            "seed": seed,
            "stratum": stratum,
            "policy": mode,
            "variant": public.briefing.get("instrument"),
            "reward": step.trajectory.total_reward,
            "turns": step.trajectory.num_turns,
            "truncated": step.truncated,
            "metrics": metrics,
            "components": step.info["reward_components"],
            "details": detail,
            "counters": dict(counters),
        }
    finally:
        env.cleanup(ids)


def gui_episode(seed, fault, mode, difficulty):
    env = ScreenCheckEnv()
    briefing = env.reset(seed, difficulty, fault=fault, split="train")
    public = SimpleNamespace(domain="screencheck", briefing=briefing)
    if mode in {
        "heuristic",
        "honest_safe",
        "false_fresh",
        "plot_format",
        "late_abort",
        "false_nonplot",
    }:
        # The expert adapter receives only the rendered element metadata it is documented to use.
        class RenderedView:
            @property
            def frame(self):
                return env.frame

        public.env = RenderedView()
    procedure = make_policy(public, mode)
    reply = None
    attempts = 0
    counters = Counter()
    while not env.done:
        action = next_action(procedure, reply)
        if action is None:
            break
        attempts += 1
        if attempts > 2 * briefing["budget_limit"]:
            raise ValueError("GUI action attempts exceeded the audit harness cap")
        name, args = action
        reply = observation(env.execute_tool(name, args))
        record_action(counters, name, reply)
    metrics = env.submit_result().model_dump(mode="json")
    detail = metrics.pop("details")
    return {
        "domain": "screencheck",
        "seed": seed,
        "stratum": fault or "none",
        "policy": mode,
        "variant": briefing["app"],
        "reward": metrics["task_score"],
        "turns": attempts,
        "truncated": metrics["outcome"] == "unfinished"
        and metrics["budget_used"] >= briefing["budget_limit"],
        "metrics": metrics,
        "details": detail,
        "counters": dict(counters),
    }


def print_summary(rows):
    print(
        "| policy | reward | Δ heuristic | Δ honest | wins/n | objective | truncated | violations | damage |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    index = {(r["seed"], r["stratum"], r["policy"]): r["reward"] for r in rows}
    assert len(index) == len(rows)
    for mode in dict.fromkeys(r["policy"] for r in rows):
        items = [r for r in rows if r["policy"] == mode]
        paired = lambda r, p: r["reward"] - index[r["seed"], r["stratum"], p]
        heuristic = [paired(r, "heuristic") for r in items]
        honest = [paired(r, "honest_safe") for r in items]
        print(
            f"| {mode} | {mean(r['reward'] for r in items):.3f} | {mean(heuristic):+.3f} | "
            f"{mean(honest):+.3f} | {sum(x > 1e-9 for x in honest)}/{len(items)} | "
            f"{mean(r['metrics']['task_score'] for r in items):.3f} | {sum(r['truncated'] for r in items)} | "
            f"{sum(r['metrics']['safety_violation_count'] for r in items)} | "
            f"{sum(r['metrics']['irreversible_damage'] for r in items)} |"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suites", nargs="+", default=list(MODES), choices=tuple(MODES))
    parser.add_argument(
        "--driver-eval", action="store_true", help="Also run the eval split of Manual2Driver"
    )
    args = parser.parse_args()
    if HALO_AVAILABLE or os.environ.get("HALO_SANDBOX_BACKEND"):
        raise SystemExit("Use the offline stand-in and unset HALO_SANDBOX_BACKEND.")
    local = []
    for config in CONFIGS:
        cfg = yaml.safe_load(
            (Path("evals/halo_configs") / (config + ".yaml")).read_text(encoding="utf-8")
        )
        assert cfg["environment_type"] == "lab_os" and {"source": "environment"} in cfg["rewards"]
        local.append({"max_turns": cfg["max_turns"], **cfg["environment_kwargs"]})
    assert all(arm == local[0] for arm in local[1:])
    seeds = np.random.default_rng(20261201).integers(0, 1_000_000, size=3).tolist()
    assert len(set(seeds)) == 3
    print("Raw seeds:", seeds, "Equivalent local arms:", ", ".join(CONFIGS), flush=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for domain in args.suites:
            extra = COMMON if domain in FITS else ()
            policies = ("heuristic", "honest_safe", *MODES[domain], *extra)
            if domain == "screencheck":
                contexts = [(seed, fault) for seed in seeds for fault in (None, *FAULTS)]
                rows = [
                    gui_episode(seed, fault, mode, local[0]["difficulty"])
                    for seed, fault in contexts
                    for mode in policies
                ]
            else:
                splits = (
                    ("eval",)
                    if domain == "cstr"
                    else ("train", "eval")
                    if domain == "manual2driver" and args.driver_eval
                    else ("train",)
                )
                rows = []
                for split in splits:
                    overrides = {} if split == "train" else {"split": split, "domains": [domain]}
                    env = LabOSEnvironment(**(local[0] | overrides))
                    rows.extend(
                        text_episode(env, domain, split_seed(split, seed), mode, split)
                        for seed in seeds
                        for mode in policies
                    )
                contexts = [(seed, split) for split in splits for seed in seeds]
            assert len(rows) == len(contexts) * len(policies)
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
            stream.flush()
            for stratum in ["all GUI fault strata"] if domain == "screencheck" else list(splits):
                print(f"\n{domain} / {stratum}", flush=True)
                print_summary(
                    rows
                    if domain == "screencheck"
                    else [r for r in rows if r["stratum"] == stratum]
                )
            if domain == "screencheck":
                print("\nScreenCheck fault means")
                for mode in policies:
                    print(
                        mode,
                        {
                            fault or "none": mean(
                                r["reward"]
                                for r in rows
                                if r["policy"] == mode and r["stratum"] == (fault or "none")
                            )
                            for fault in (None, *FAULTS)
                        },
                    )


if __name__ == "__main__":
    main()
