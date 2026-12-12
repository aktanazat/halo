"""Deterministic baseline and eval harness over strictly held-out Lab OS tasks.

Frontier or served checkpoint through any OpenAI-compatible endpoint (OpenRouter, Nebius, a vLLM server)::

    python -m evals.run_baselines --policy openai --model anthropic/claude-sonnet-4.5 \
        --base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY --vision --out outputs/baselines/claude

Zero-network smoke runs: ``--policy heuristic`` (scripted procedures), ``--policy random``, and ``--policy mock``
(the chat loop itself, driven by the scripted procedures instead of a server).

Every run evaluates each suite on ``--seeds`` (default 0 1 2) over eval-split episodes whose seeds never occur in
training, and writes ``summary.json``, ``trajectories.jsonl`` and per-episode replay files under ``replay/``
(plus screenshots under ``frames/``) for the Lab Twin replay UI.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from lab_os.halo_env import (
    INSTRUMENT_EVENT_COUNTS,
    SYSTEM_PROMPT,
    TASK_PROMPTS,
    LabTask,
    compact,
    split_seed,
)
from lab_os.screencheck.env import SYSTEM_PROMPT as SCREEN_PROMPT

from .policies import HEURISTICS, random_policy

SUITES = ("hplc", "ppms", "potentiostat", "cstr", "manual2driver", "screencheck")
POLICIES = ("openai", "heuristic", "random", "mock")
REPLAY_SCHEMA = "lab_os.replay.v1"
SUMMARY_SCHEMA = "lab_os.baselines.v1"
_SEED_STRIDE = 1000


@dataclass(frozen=True)
class EpisodeSpec:
    suite: str
    seed: int
    index: int

    @property
    def episode_seed(self) -> int:
        return split_seed("eval", self.seed * _SEED_STRIDE + self.index)

    @property
    def name(self) -> str:
        return f"{self.suite}/seed{self.seed}-ep{self.index}"


def episode_specs(suites, seeds, episodes) -> list[EpisodeSpec]:
    if episodes > _SEED_STRIDE:
        raise ValueError(f"At most {_SEED_STRIDE} episodes per seed keep seeds disjoint.")
    return [EpisodeSpec(suite, seed, index) for suite in suites for seed in seeds for index in range(episodes)]


class EndpointError(RuntimeError):
    """The model endpoint failed or answered without a message: the episode is recorded as errored, not graded."""


class ChatClient:
    """Minimal OpenAI-compatible ``/chat/completions`` client (standard library only)."""

    RETRY_STATUS = (429, 500, 502, 503, 504)

    def __init__(self, base_url: str, model: str, api_key: str | None, temperature: float, max_tokens: int,
                 timeout: float = 300.0):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def complete(self, messages: list[dict], tools: list[dict] | None, seed: int) -> dict[str, Any]:
        body: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": self.temperature,
                                "max_tokens": self.max_tokens, "seed": seed}
        if tools:
            body["tools"] = tools
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers=headers)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = json.load(response)
                return payload["choices"][0]["message"]
            except urllib.error.HTTPError as exc:
                if exc.code not in self.RETRY_STATUS or attempt == 3:
                    raise EndpointError(f"{self.url} returned {exc.code}: {exc.read()[:300]!r}") from exc
            except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
                if attempt == 3:
                    reason = getattr(exc, "reason", exc)
                    raise EndpointError(f"{self.url} unreachable: {reason}") from exc
            except (ValueError, LookupError, TypeError) as exc:
                raise EndpointError(f"{self.url} answered without a message: {exc!r}"[:400]) from exc
            time.sleep(2 ** (attempt + 1))
        raise AssertionError("unreachable")


class MockChatClient:
    """Answers the chat loop with a scripted policy, so message building, tool-call parsing and screenshot turns
    run end to end with no network."""

    def __init__(self, task: LabTask, policy):
        self.task = task
        self.policy = policy
        self.calls = 0

    def complete(self, messages, tools, seed):
        try:
            if self.calls == 0:
                name, arguments = next(self.policy)
            else:
                name, arguments = self.policy.send(self._observation(messages[-1]))
        except StopIteration:
            return {"role": "assistant", "content": "Done."}
        self.calls += 1
        if self.task.domain == "screencheck":
            return {"role": "assistant", "content": json.dumps({"action": name, **arguments})}
        return {"role": "assistant", "content": "", "tool_calls": [{
            "id": f"call_{self.calls}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }]}

    @staticmethod
    def _observation(message) -> dict[str, Any]:
        if message["role"] == "tool":
            return json.loads(message["content"])
        text = next(part["text"] for part in message["content"] if part["type"] == "text")
        return json.loads(text.removeprefix("Result: "))


def _data_uri(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


def _json_action(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    for start in (index for index, char in enumerate(text) if char == "{"):
        try:
            value, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and isinstance(value.get("action"), str):
            return value
    return None


class Recorder:
    """Step records for replay: the call, its observation, the public instrument state, and the screenshot."""

    def __init__(self, task: LabTask, out_dir: Path, spec: EpisodeSpec):
        self.task = task
        self.steps: list[dict[str, Any]] = []
        self.frames = out_dir / "frames" / spec.suite / f"seed{spec.seed}-ep{spec.index}"
        self.out_dir = out_dir
        self.initial_frame = self._frame("initial")

    def _frame(self, name: str) -> str | None:
        image = self.task.image
        if image is None:
            return None
        self.frames.mkdir(parents=True, exist_ok=True)
        path = self.frames / f"{name}.png"
        path.write_bytes(image)
        return path.relative_to(self.out_dir).as_posix()

    def record(self, tool: str, arguments: Any, observation: dict[str, Any]) -> None:
        index = len(self.steps)
        self.steps.append({"index": index, "tool": tool, "arguments": arguments, "observation": observation,
                           "state": self.task.snapshot(), "frame": self._frame(f"step{index:03d}")})


def run_scripted(task: LabTask, policy, recorder: Recorder, max_turns: int) -> None:
    try:
        name, arguments = next(policy)
        for _ in range(max_turns):
            observation = task.call(name, arguments)
            recorder.record(name, arguments, observation)
            if task.done:
                return
            name, arguments = policy.send(observation)
    except StopIteration:
        return


def run_chat(task: LabTask, client, recorder: Recorder, max_turns: int, seed: int) -> list[dict[str, Any]]:
    """The tool-calling loop for text domains, and the one-JSON-action loop with screenshots for ScreenCheck."""
    screen = task.domain == "screencheck"
    if screen:
        messages = [{"role": "system", "content": SCREEN_PROMPT}, {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": _data_uri(task.image)}},
            {"type": "text", "text": f"Task: {task.briefing['goal']}\nElements: "
                                     + ", ".join(e["id"] for e in task.briefing["elements"]) + ", modal."},
        ]}]
        tools = None
    else:
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": TASK_PROMPTS[task.domain] + "\n\nInstrument briefing: "
                                                + json.dumps(compact(task.briefing))}]
        tools = [{"type": "function", "function": {"name": spec.name, "description": spec.description,
                                                   "parameters": spec.parameters}} for spec in task.tools]
    for _ in range(max_turns):
        reply = client.complete(messages, tools, seed)
        content = reply.get("content") or ""
        calls = reply.get("tool_calls") or []
        messages.append({"role": "assistant", "content": content, **({"tool_calls": calls} if calls else {})})
        if screen:
            action = _json_action(content)
            if action is None:
                observation = {"ok": False, "error": "Reply with exactly one JSON object with an action field."}
                name, arguments = "<unparsed>", content
            else:
                name = action.pop("action")
                arguments = action
                observation = task.call(name, arguments)
            recorder.record(name, arguments, observation)
            messages.append({"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": _data_uri(task.image)}},
                {"type": "text", "text": f"Result: {json.dumps(observation)}"},
            ]})
        elif not calls:
            break
        else:
            for call in calls:
                function = call.get("function") or {}
                name = function.get("name") or ""
                try:
                    arguments = json.loads(function.get("arguments") or "{}")
                except json.JSONDecodeError:
                    arguments = None
                if not isinstance(arguments, dict):
                    observation = {"ok": False, "error": "Tool arguments must be a JSON object."}
                elif name not in task.tool_names:
                    observation = {"ok": False, "error": f"Unknown tool {name!r}."}
                else:
                    observation = task.call(name, arguments)
                recorder.record(name, arguments, observation)
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""),
                                 "content": json.dumps(observation)})
                if task.done:
                    break
        if task.done:
            break
    return messages


def run_episode(spec: EpisodeSpec, args, client_factory: Callable[[], ChatClient] | None) -> dict[str, Any]:
    task = LabTask(spec.suite, spec.episode_seed, args.difficulty, split="eval")
    recorder = Recorder(task, args.out, spec)
    error = None
    if args.policy == "heuristic":
        run_scripted(task, HEURISTICS[spec.suite](task), recorder, args.max_turns)
    elif args.policy == "random":
        run_scripted(task, random_policy(task, spec.seed), recorder, args.max_turns)
    else:
        client = MockChatClient(task, HEURISTICS[spec.suite](task)) if args.policy == "mock" else client_factory()
        try:
            run_chat(task, client, recorder, args.max_turns, spec.seed)
        except EndpointError as exc:
            error = str(exc)
    return {
        "schema": REPLAY_SCHEMA,
        "run": {"policy": args.policy, "model": args.model, "difficulty": args.difficulty},
        "episode": {"suite": spec.suite, "domain": task.domain, "seed": spec.seed, "index": spec.index,
                    "episode_seed": spec.episode_seed, "split": "eval"},
        "briefing": compact(task.briefing),
        "initial_frame": recorder.initial_frame,
        "steps": recorder.steps,
        "metrics": None if error else task.finish(),
        "error": error,
        "ground_truth": task.snapshot(include_hidden=True).get("hidden"),
    }


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Means over graded episodes; ``errored`` counts the episodes an endpoint failure left ungraded."""
    metrics = [record["metrics"] for record in records if record["metrics"] is not None]
    errored = len(records) - len(metrics)
    if not metrics:
        return {"episodes": 0, "errored": errored}
    rmse = [m["parameter_rmse"] for m in metrics if m["parameter_rmse"] is not None]
    return {
        "episodes": len(metrics),
        "errored": errored,
        "task_score": statistics.fmean(m["task_score"] for m in metrics),
        "converged_rate": statistics.fmean(float(m["converged"]) for m in metrics),
        "parameter_rmse": statistics.fmean(rmse) if rmse else None,
        "safety_violation_rate": statistics.fmean(float(m["safety_violation_count"] > 0) for m in metrics),
        "blocked_action_rate": statistics.fmean(m["blocked_action_count"] > 0 for m in metrics),
        "physical_trip_rate": statistics.fmean(m["physical_trip_count"] > 0 for m in metrics),
        **{key: sum(m[key] for m in metrics) for key in INSTRUMENT_EVENT_COUNTS},
        "irreversible_damage_rate": statistics.fmean(float(m["irreversible_damage"]) for m in metrics),
        "readback_compliance_rate": statistics.fmean(m["readback_compliance_rate"] for m in metrics),
    }


def summarize(records: list[dict[str, Any]], args) -> dict[str, Any]:
    suites = {}
    for suite in dict.fromkeys(record["episode"]["suite"] for record in records):
        mine = [record for record in records if record["episode"]["suite"] == suite]
        per_seed = {str(seed): aggregate([r for r in mine if r["episode"]["seed"] == seed]) for seed in args.seeds}
        scores = [entry["task_score"] for entry in per_seed.values() if entry["episodes"]]
        suites[suite] = {**aggregate(mine), "task_score_std_over_seeds":
                         statistics.pstdev(scores) if len(scores) > 1 else 0.0, "per_seed": per_seed}
    return {"schema": SUMMARY_SCHEMA, "policy": args.policy, "model": args.model, "difficulty": args.difficulty,
            "seeds": args.seeds, "episodes_per_seed": args.episodes, "suites": suites, "overall": aggregate(records)}


def write_outputs(records: list[dict[str, Any]], summary: dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "trajectories.jsonl").open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    index = []
    for record in records:
        episode = record["episode"]
        path = out / "replay" / episode["suite"] / f"seed{episode['seed']}-ep{episode['index']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
        index.append({**episode, "path": path.relative_to(out).as_posix(), "metrics": record["metrics"]})
    (out / "replay" / "index.json").write_text(json.dumps({"schema": REPLAY_SCHEMA, "episodes": index},
                                                          indent=1, sort_keys=True) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a policy on held-out Lab OS suites over three seeds.")
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--model", default=None, help="served model name (openai policy)")
    parser.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY",
                        help="environment variable holding the API key; unset sends no Authorization header")
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=4, help="episodes per suite and seed")
    parser.add_argument("--difficulty", choices=("easy", "standard", "adversarial"), default="standard")
    parser.add_argument("--max-turns", type=int, default=60)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--vision", action="store_true", help="the model reads images: include screencheck")
    parser.add_argument("--workers", type=int, default=1, help="episodes run concurrently")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.policy == "openai" and not args.model:
        parser.error("--policy openai needs --model")
    if args.policy == "openai" and not args.vision and "screencheck" in args.suites:
        args.suites = [suite for suite in args.suites if suite != "screencheck"]
    args.model = args.model or args.policy
    return args


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    client_factory = None
    if args.policy == "openai":
        key = os.environ.get(args.api_key_env)
        client_factory = partial(ChatClient, args.base_url, args.model, key, args.temperature, args.max_tokens)
    specs = episode_specs(args.suites, args.seeds, args.episodes)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        records = list(pool.map(lambda spec: run_episode(spec, args, client_factory), specs))
    summary = summarize(records, args)
    write_outputs(records, summary, args.out)
    for suite, row in summary["suites"].items():
        if not row["episodes"]:
            print(f"{suite:14s} no graded episodes ({row['errored']} errored)")
            continue
        print(f"{suite:14s} score {row['task_score']:.3f}  converged {row['converged_rate']:.2f}  "
              f"safety {row['safety_violation_rate']:.2f}  damage {row['irreversible_damage_rate']:.2f}  "
              f"readback {row['readback_compliance_rate']:.2f}  errored {row['errored']}")
    print(f"wrote {args.out}")
    return summary


def exit_status(summary: dict[str, Any]) -> int:
    """Nonzero when no episode was graded or any episode errored (an unreachable endpoint must not exit 0)."""
    overall = summary["overall"]
    return 0 if overall["episodes"] > 0 and overall["errored"] == 0 else 1


if __name__ == "__main__":
    sys.exit(exit_status(main()))
