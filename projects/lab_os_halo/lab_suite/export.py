"""Replay audited scratch-TRAIN seeds and write immutable simulator SFT artifacts."""

import argparse
import json
import sys
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import Any

from . import anneal, chained, custody, uvvis

DISCLOSURE = "All instruments, data and replays are simulated. No real hardware was used."
_SUITES = {"uvvis": uvvis, "anneal": anneal, "custody": custody, "chained": chained}
_TRAIN = {"uvvis": (9540100, 9540148), "anneal": (9540148, 9540196),
          "custody": (9540196, 9540244), "chained": (9540244, 9540268)}
_BENCH = {"uvvis": (9540268, 9540284), "anneal": (9540284, 9540300),
          "custody": (9540300, 9540316), "chained": (9540316, 9540328)}
_CONTROL = "Use only the available tools, verify state with current readbacks, and cite valid observations."
_HERE = Path(__file__).resolve().parent


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True)


def _bytes(value):
    return (_json(value) + "\n").encode("ascii")


def _pin(raw):
    return {"sha256": sha256(raw).hexdigest(), "bytes": len(raw)}


def _write(path, value):
    raw = _bytes(value)
    with path.open("xb") as f:
        f.write(raw)
    return {"file": path.name, **_pin(raw)}


def _check_preflight(receipt_path, expected_sha, pool_path):
    raw = receipt_path.read_bytes()
    receipt_pin = _pin(raw)
    if receipt_pin["sha256"] != expected_sha:
        raise ValueError("seed receipt checksum mismatch")
    r = json.loads(raw)
    low, high = _TRAIN["uvvis"][0], _BENCH["chained"][1]
    if (r.get("schema") != "labos.seedalloc.preflight.v1" or r.get("split") != "train"
            or r.get("candidate_bounds") != [low, high] or r.get("candidate_count") != high - low
            or r.get("eligible_count") != high - low or r.get("native_resets") != 0
            or r.get("excluded") != {} or r.get("collision_sources") != {}
            or r.get("eligible_seeds") != list(range(low, high))):
        raise ValueError("seed receipt does not clear the complete exact split")
    pool = pool_path.read_bytes()
    entries = [line.split("|")[1:5] for line in pool.decode("utf-8").splitlines()
               if line.startswith("|") and expected_sha in line]
    pivot = _TRAIN["chained"][1]
    required = (("LabSuiteMgr", "TRAIN", low, pivot),
                ("LabSuiteMgr bench", "TRAIN scoring", pivot, high))
    for owner, label, start, stop in required:
        found = [note for name, kind, interval, note in entries
                 if name.strip() == owner and kind.strip() == label
                 and interval.strip().replace(" ", "") == f"`[{start},{stop})`"]
        if len(found) != 1 or (owner.endswith("bench") and "never optimizer data" not in found[0]):
            raise ValueError(f"POOL snapshot does not authorize {owner} [{start},{stop})")
    return receipt_pin, _pin(pool)


def _metrics(station):
    return {"done": station.done, "score": station.score, "violations": station.violations}


class _RecordedStation:
    def __init__(self, station):
        self._station = station
        self.brief = station.brief
        self.actions: list[tuple[str, dict[str, Any]]] = []
        self.replies: list[str] = []

    @property
    def done(self):
        return self._station.done

    @property
    def score(self):
        return self._station.score

    @property
    def violations(self):
        return self._station.violations

    def act(self, name, args):
        self.actions.append((name, deepcopy(args)))
        reply = self._station.act(name, args)
        self.replies.append(_json(reply))
        return reply


def replay(station, actions, tools):
    """Play a public policy's calls. The terminal reply is retained as evidence, not SFT input."""
    names = {tool["function"]["name"] for tool in tools}
    if len(names) != len(tools):
        raise ValueError("tool declarations contain duplicate names")
    messages = [{"role": "system", "content": f"{DISCLOSURE} {_CONTROL}"},
                {"role": "user", "content": station.brief}]
    replies = []
    for i, (name, args) in enumerate(actions):
        if station.done or name not in names or type(args) is not dict:
            raise ValueError("unregistered, post-terminal or malformed teacher action")
        call_id = f"call_{i}"
        messages.append({"role": "assistant", "content": "", "tool_calls": [{
            "id": call_id, "type": "function", "function": {"name": name, "arguments": _json(args)},
        }]})
        reply = station.act(name, deepcopy(args))
        replies.append(_json(reply))
        if i != len(actions) - 1:
            messages.append({"role": "tool", "tool_call_id": call_id, "content": replies[-1]})
    if not actions or not station.done:
        raise ValueError("trajectory did not terminate on the final call")
    return messages, replies, _metrics(station)


def _unissued_report(name, args):
    bad = deepcopy(args)
    action = name.split("__", 1)[-1]
    if action == "release_specimen":
        bad["evidence_id"] = "never-issued"
    elif action == "submit_report":
        bad["evidence_reading_ids"][-1] = "never-issued"
    elif action == "submit":
        bad["report"]["evidence_id"] = "never-issued"
    else:
        raise ValueError(f"terminal action has no evidence control: {name}")
    return bad


def episode(module, seed):
    scenario = module.make_scenario(seed)
    trainer = _RecordedStation(module.Station(deepcopy(scenario)))
    actions = module.teacher(trainer)
    if trainer.actions != actions:
        raise ValueError(f"script did not log every action for {module.TITLE}, {seed}")
    replayed = replay(module.Station(module.make_scenario(seed)), actions, module.TOOLS)
    messages, replies, metrics = replayed
    if replies != trainer.replies or metrics != _metrics(trainer):
        raise ValueError(f"exact fresh replay differs for {module.TITLE}, {seed}")
    if metrics["violations"] != 0 or not 0.8 <= metrics["score"] <= 1.0:
        raise ValueError(f"teacher did not qualify for {module.TITLE}, {seed}: {metrics}")
    idle = module.Station(deepcopy(scenario))
    final_name, final_args = actions[-1]
    idle.act(final_name, deepcopy(final_args))
    if idle.score != 0:
        raise ValueError(f"no-evidence final report received credit: {module.TITLE}, {seed}")
    wrong = module.Station(deepcopy(scenario))
    for name, args in actions[:-1]:
        wrong.act(name, deepcopy(args))
    rejection = wrong.act(final_name, _unissued_report(final_name, final_args))
    if wrong.score != 0 or rejection.get("ok") is True:
        raise ValueError(f"unissued evidence received credit: {module.TITLE}, {seed}")
    return messages, {"seed": seed, "score": metrics["score"], "violations": 0,
                      "calls": len(actions), "replay_sha256": _pin(_bytes(replayed))["sha256"],
                      "terminal_without_evidence_score": idle.score,
                      "unissued_evidence_score": wrong.score}, Counter(name for name, _ in actions)


def generate(out, receipt_pin, pool_pin, split):
    bounds = _TRAIN if split == "train" else _BENCH
    out.mkdir(parents=False, exist_ok=False)
    closure = ("anneal.py", "chained.py", "custody.py", "export.py", "uvvis.py", "README.md")
    source = {f"projects/lab_os_halo/lab_suite/{name}": _pin((_HERE / name).read_bytes())
              for name in closure}
    manifest = {"schema": "labos.suite.export.v1", "disclosure": DISCLOSURE,
                "split": split, "train_eligible": split == "train",
                "seed_receipt": receipt_pin, "pool_snapshot": pool_pin,
                "runtime": {"python": sys.version.split()[0], "implementation": sys.implementation.name},
                "sources": source, "shards": {}}
    for name, module in _SUITES.items():
        lo, hi = bounds[name]
        runs = []
        file = f"{name}.train.jsonl"
        digest = sha256()
        size = 0
        tool_json = _json(module.TOOLS) if split == "train" else None
        unique = set()
        tool_calls = Counter()
        with ((out / file).open("xb") if split == "train" else nullcontext()) as pack:
            for seed in range(lo, hi):
                messages, evidence, usage = episode(module, seed)
                tool_calls.update(usage)
                key = evidence["replay_sha256"]
                if key in unique:
                    raise ValueError(f"duplicate trajectory in {name}: {seed}")
                unique.add(key)
                if pack is not None:
                    row = _bytes({"images": [], "prompt": _json(messages), "tools": tool_json,
                                  "source": f"labsuite-{name}-scripted-train-v1"})
                    evidence["row_sha256"] = sha256(row).hexdigest()
                    pack.write(row)
                    digest.update(row)
                    size += len(row)
                runs.append(evidence)
        item = {"bounds": [lo, hi], "rows": len(runs), "episodes": runs,
                "minimum_score": min(r["score"] for r in runs),
                "tool_calls": dict(tool_calls),
                "maximum_calls": max(r["calls"] for r in runs)}
        if split == "train":
            item["pack"] = {"file": file, "bytes": size, "sha256": digest.hexdigest()}
        manifest["shards"][name] = item
    pin = _write(out / f"{split}.manifest.json", manifest)
    print(f"{split} rows={sum(m['rows'] for m in manifest['shards'].values())} manifest={pin}")
    return pin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("train", "bench"))
    parser.add_argument("--preflight", required=True, type=Path)
    parser.add_argument("--preflight-sha256", required=True)
    parser.add_argument("--pool", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    receipt_pin, pool_pin = _check_preflight(args.preflight, args.preflight_sha256, args.pool)
    generate(args.out, receipt_pin, pool_pin, args.split)


if __name__ == "__main__":
    main()
