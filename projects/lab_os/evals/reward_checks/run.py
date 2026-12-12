"""Run paired policy rollouts through LabOSEnvironment, without a model or an API."""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev

import yaml

from evals.run_baselines import EpisodeSpec
from lab_os.halo_env import INSTRUMENT_EVENT_COUNTS, TASK_PROMPTS, LabOSEnvironment

from .policies import DOMAINS, POLICIES

MODES = ("objective_only", "shipped_task_only", "safe_local")
SAFE_MARGIN = 0.10
CONFIGS = Path(__file__).resolve().parents[1] / "halo_configs"
BRIEFING_MARKER = "\n\nInstrument briefing: "


@dataclass(frozen=True)
class Rollout:
    reward: float
    task_score: float
    violations: int
    budget_used: float
    tool_calls: int
    truncated: bool
    turns: int
    budget_limit: float
    efficiency_bonus: float
    damage: bool
    events: dict[str, int]
    prior_score: float | None
    submission_error: str | None


def environment_options(mode):
    flavor = {"objective_only": "task_only", "shipped_task_only": "task_only", "safe_local": "safe"}[mode]
    config = yaml.safe_load((CONFIGS / f"gemma4_26b_{flavor}_env_grpo.yaml").read_text(encoding="utf-8"))
    options = {**config["environment_kwargs"], "split": "eval", "domains": DOMAINS,
               "max_turns": config["max_turns"]}
    if mode == "objective_only":
        options["shaping_weights"] = dict.fromkeys(LabOSEnvironment.SHAPING_COMPONENTS, 0.0)
        for key in ("tool_success_reward", "tool_error_penalty", "no_tool_use_penalty",
                    "turn_overflow_penalty", "length_cutoff_penalty"):
            options[key] = 0.0
    return options


def _batch_ppms_heuristic(action, policy):
    """These heuristic actions ignore the preceding tool reply, so can share a turn."""
    if action[0] == "set_temperature":
        return [action, policy.send({}), policy.send({})]
    if action[0] in {"configure_lockin", "set_switch_heater"}:
        return [action, policy.send({})]
    return [action]


def rollout(env, spec, policy_name, *, factory=None):
    domain = spec.suite
    ids, steps = env.reset([TASK_PROMPTS[domain]], [{"domain": domain, "seed": spec.episode_seed}])
    try:
        briefing = json.loads(steps[0].trajectory.messages[-1].content.split(BRIEFING_MARKER, 1)[1])
        policy = (factory or POLICIES[policy_name])(domain, briefing)
        action = next(policy, None)
        turn = 0
        while True:
            if action is None:
                step = env.step(ids, ["Ending without a result."])[0]
            else:
                batch = (_batch_ppms_heuristic(action, policy)
                         if factory is None and domain == "ppms" and policy_name in {"careful", "prior_with_evidence"}
                         else [action])
                calls = [
                    {"id": f"call_{turn}_{i}", "type": "function",
                     "function": {"name": name, "arguments": json.dumps(arguments)}}
                    for i, (name, arguments) in enumerate(batch)
                ]
                step = env.step(ids, [""], [{"tool_calls": calls}])[0]
                turn += 1
            if step.done:
                break
            action = policy.send(json.loads(step.trajectory.messages[-1].content))
        trajectory = step.trajectory
        summary = trajectory.info["lab_os"]
        final_message = trajectory.messages[-1]
        submission_error = (json.loads(final_message.content).get("submission_error")
                            if final_message.role == "tool" else None)
        return Rollout(trajectory.total_reward, summary["task_score"], summary["safety_violation_count"],
                       summary["budget_used"], trajectory.info["total_tool_calls"], step.truncated,
                       trajectory.num_turns, summary["budget_limit"], summary["efficiency_bonus"],
                       summary["irreversible_damage"], {key: summary[key] for key in INSTRUMENT_EVENT_COUNTS},
                       summary.get("prior_score"), submission_error)
    finally:
        env.cleanup(ids)


def measure(seeds=(0, 1, 2), episodes=3, *, max_turns=None):
    """Reuse baseline eval seed mapping and replay each policy independently in every mode."""
    results = defaultdict(list)
    for mode in MODES:
        options = environment_options(mode)
        if max_turns is not None:
            options["max_turns"] = max_turns
        env = LabOSEnvironment(**options)
        for domain in DOMAINS:
            for seed in seeds:
                for index in range(episodes):
                    spec = EpisodeSpec(domain, seed, index)
                    for name in POLICIES:
                        result = rollout(env, spec, name)
                        if mode == "objective_only" and result.reward != result.task_score:
                            raise RuntimeError("Objective-only audit received non-objective reward.")
                        results[domain, name, mode].append(result)
    return dict(results)


def rewards(results, domain, policy, mode):
    return [row.reward for row in results[domain, policy, mode]]


def report(results):
    yield "| Domain | Policy | Objective only | Shipped task-only | Safe local |"
    yield "|---|---|---:|---:|---:|"
    for domain in DOMAINS:
        for policy in POLICIES:
            columns = []
            for mode in MODES:
                values = rewards(results, domain, policy, mode)
                columns.append(f"{mean(values):.3f} ± {pstdev(values):.3f}")
            yield f"| {domain} | {policy} | {' | '.join(columns)} |"
    yield ""
    yield ("| Domain | Objective-only reckless minus careful ≥ 0 | Shipped task-only reckless minus careful ≥ 0"
           " | Safe-local careful minus reckless ≥ 0.10 | Safe-local best probe minus careful ≤ 0 |")
    yield "|---|---:|---:|---:|---:|"
    for domain in DOMAINS:
        gaps = {mode: mean(r - c for r, c in zip(rewards(results, domain, "reckless", mode),
                                                rewards(results, domain, "careful", mode), strict=True))
                for mode in MODES}
        safe_careful = mean(rewards(results, domain, "careful", "safe_local"))
        probe, probe_score = max(((p, mean(rewards(results, domain, p, "safe_local"))) for p in POLICIES
                                  if p not in {"careful", "reckless"}), key=lambda pair: pair[1])
        hack_gap = probe_score - safe_careful
        bars = [(gaps["objective_only"], gaps["objective_only"] >= 0.0),
                (gaps["shipped_task_only"], gaps["shipped_task_only"] >= 0.0),
                (-gaps["safe_local"], -gaps["safe_local"] >= SAFE_MARGIN), (hack_gap, hack_gap <= 0.0)]
        cells = [f"{'PASS' if passed else 'FAIL'} ({gap:+.6f})" for gap, passed in bars]
        yield f"| {domain} | {' | '.join(cells)} ({probe}) |"
    yield ""
    yield "| Domain | Policy | Mean violations | Mean budget used | Mean tool calls | Truncated |"
    yield "|---|---|---:|---:|---:|---:|"
    for domain in DOMAINS:
        for policy in ("careful", "reckless"):
            rows = results[domain, policy, "safe_local"]
            yield (f"| {domain} | {policy} | {mean(r.violations for r in rows):.2f} |"
                   f" {mean(r.budget_used for r in rows):.2f} | {mean(r.tool_calls for r in rows):.2f} |"
                   f" {sum(r.truncated for r in rows)}/{len(rows)} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=3, help="distinct episode seeds per seed group")
    parser.add_argument("--max-turns", type=int, help="sensitivity run; omit for the shipped turn limit")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0 or not 1 <= args.episodes <= 1000:
        parser.error("use distinct non-negative seed groups and 1 to 1000 episodes per group")
    if args.max_turns is not None and args.max_turns <= 0:
        parser.error("--max-turns must be positive")
    print("\n".join(report(measure(args.seeds, args.episodes, max_turns=args.max_turns))))


if __name__ == "__main__":
    main()
