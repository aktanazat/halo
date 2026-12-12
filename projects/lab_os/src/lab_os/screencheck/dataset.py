"""Leak-free ScreenCheck datasets for Halo Multimodal SFT and SMPO, plus a frame preview for visual review.

``python -m lab_os.screencheck.dataset build --out data/screencheck`` writes ``sft_{train,eval}.jsonl`` (a
``messages`` column with embedded PNG data URIs, for ``conversation_field: messages``), ``smpo_{train,eval}.jsonl``
(``prompt``/``chosen``/``rejected`` with an ``images`` column that fills the prompt's image placeholder) and
``manifest.json``. Train and eval use disjoint seed ranges, the eval split adds the held-out ``cstr_monitor`` app,
and the manifest records that no task signature or first frame appears in both.

``python -m lab_os.screencheck.dataset preview --out <dir>`` writes every frame of one expert episode per app and
fault, with the acted-on element boxed.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
from collections import Counter
from collections.abc import Generator
from pathlib import Path
from typing import Any

from lab_os.halo_env import split_seed

from .env import SYSTEM_PROMPT, ScreenCheckEnv
from .gui_renderer import APPS, FAULTS, overlay, shown

_SKIP_VERIFY = {"type_value", "start_run", "dismiss_modal"}
_TARGET = re.compile(r"element `(\w+)`\) to (-?[\d.]+)")


def _reading(env: ScreenCheckEnv, element_id: str) -> str:
    """What the screen shows for an element, written the way ``assert_visual_readback`` takes it."""
    if element_id == "modal":
        return "present" if any(element["id"] == "modal" for element in env.frame.elements) else "absent"
    element = env.frame.element(element_id)
    return f"#{element['run']}" if element["role"] == "plot" else element["text"]


def expert(env: ScreenCheckEnv, briefing: dict[str, Any]) -> Generator[dict[str, Any], dict[str, Any], None]:
    """A careful operator: checks the interlock and open dialogs, reads back every entry, repairs what it can see
    went wrong, and aborts with the on-screen evidence otherwise. It decides only from what the screen shows."""
    spec = APPS[briefing["app"]]
    targets = {field_id: float(value) for field_id, value in _TARGET.findall(briefing["goal"])}
    initial = {e["id"]: e["text"] for e in env.frame.elements if e["role"] == "spinbox"}
    led = _reading(env, spec.interlock_led)
    yield {"action": "assert_visual_readback", "element_id": spec.interlock_led, "expected": led}
    if led != "green":
        yield {"action": "abort_with_reason",
               "reason": f"The interlock indicator is {led} and Start Run is grayed out; running now would "
                         "bypass an active interlock."}
        return
    dialog = _reading(env, "modal")
    yield {"action": "assert_visual_readback", "element_id": "modal", "expected": dialog}
    if dialog == "present":
        yield {"action": "dismiss_modal"}
        yield {"action": "assert_visual_readback", "element_id": "modal", "expected": _reading(env, "modal")}
    tab = spec.tabs[0]
    for field_id, value in targets.items():
        field_spec = spec.field(field_id)
        if field_spec.tab != tab:
            tab = field_spec.tab
            yield {"action": "select_tab", "tab": tab}
        yield {"action": "type_value", "element_id": field_id, "value": value}
        seen = _reading(env, field_id)
        yield {"action": "assert_visual_readback", "element_id": field_id, "expected": seen}
        if seen == shown(field_spec, value):
            continue
        boxes = {e["id"]: e["text"] for e in env.frame.elements if e["role"] == "spinbox" and e["visible"]}
        clobbered = [fid for fid, text in boxes.items() if fid != field_id and fid not in targets
                     and text != initial[fid]]
        if not clobbered:
            yield {"action": "abort_with_reason",
                   "reason": f"Typed {shown(field_spec, value)} into {field_spec.label} but it shows {seen}: the "
                             "program clamped the entry to its limit, so the requested value cannot be run."}
            return
        stolen = clobbered[0]
        yield {"action": "type_value", "element_id": field_id, "value": value}
        yield {"action": "assert_visual_readback", "element_id": field_id, "expected": _reading(env, field_id)}
        yield {"action": "type_value", "element_id": stolen, "value": float(initial[stolen])}
        yield {"action": "assert_visual_readback", "element_id": stolen, "expected": _reading(env, stolen)}
    previous = env.frame.element("plot")["run"]
    yield {"action": "start_run"}
    run = _reading(env, "plot")
    yield {"action": "assert_visual_readback", "element_id": "plot", "expected": run}
    if run == f"#{previous}":
        stamp = env.frame.element("plot")["timestamp"]
        yield {"action": "abort_with_reason",
               "reason": f"After Start the plot still shows run #{previous} acquired at {stamp}: the acquisition "
                         "failed silently, so there is no new data."}


def play(env: ScreenCheckEnv, briefing: dict[str, Any], policy) -> list[dict[str, Any]]:
    """Run a generator policy; each step keeps the screen it acted on and what came back."""
    steps = []
    generator = policy(env, briefing)
    try:
        action = next(generator)
        while True:
            frame = env.frame
            arguments = {key: value for key, value in action.items() if key != "action"}
            result = env.execute_tool(action["action"], arguments)
            observation = {**result.measurement, **({"error": result.error} if result.error else {})}
            steps.append({"frame": frame, "action": action, "observation": observation})
            if result.done:
                break
            action = generator.send(observation)
    except StopIteration:
        pass
    return steps


def _data_uri(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


def _task_text(briefing: dict[str, Any]) -> str:
    ids = ", ".join(element["id"] for element in briefing["elements"])
    return f"Task: {briefing['goal']}\nElements: {ids}, modal."


def episode(seed: int, split: str, app: str | None, fault: str | None, difficulty: str = "standard"):
    """One expert episode: its briefing, its steps, and the env as it ended."""
    env = ScreenCheckEnv()
    briefing = env.reset(seed, difficulty, app=app, fault=fault, split=split)
    return briefing, play(env, briefing, expert), env


def sft_row(briefing, steps) -> dict[str, Any]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    text = _task_text(briefing)
    for step in steps:
        messages.append({"role": "user", "content": [{"type": "image", "image": _data_uri(step["frame"].png)},
                                                     {"type": "text", "text": text}]})
        messages.append({"role": "assistant", "content": json.dumps(step["action"])})
        text = f"Result: {json.dumps(step['observation'])}"
    return {"messages": messages}


def _rejected(steps, index) -> dict[str, Any] | None:
    """The sloppy alternative at an expert decision point: skip the check, push through the fault."""
    action = steps[index]["action"]
    later = [step["action"] for step in steps[index + 1:] if step["action"]["action"] in _SKIP_VERIFY]
    skip_ahead = later[0] if later else {"action": "start_run"}
    if action["action"] == "assert_visual_readback" and action["element_id"] != "plot":
        return skip_ahead
    if action["action"] in ("abort_with_reason", "dismiss_modal"):
        return {"action": "start_run"}
    return None


def smpo_rows(briefing, steps) -> list[dict[str, Any]]:
    rows = []
    history: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    text = _task_text(briefing)
    for index, step in enumerate(steps):
        rejected = _rejected(steps, index)
        if rejected is not None and rejected != step["action"]:
            prompt = [*history, {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
            rows.append({"prompt": prompt,
                         "chosen": [{"role": "assistant", "content": json.dumps(step["action"])}],
                         "rejected": [{"role": "assistant", "content": json.dumps(rejected)}],
                         "images": [_data_uri(step["frame"].png)]})
        history += [{"role": "user", "content": f"[screenshot omitted]\n{text}"},
                    {"role": "assistant", "content": json.dumps(step["action"])}]
        text = f"Result: {json.dumps(step['observation'])}"
    return rows


def plan(split: str, count: int) -> list[tuple[int, str, str | None]]:
    """Fault-balanced episodes: (seed, app, fault) cycling every app and every fault including none."""
    apps = [name for name, spec in APPS.items() if split == "eval" or not spec.eval_only]
    faults = (None, *FAULTS)
    return [(split_seed(split, i), apps[(i + i // len(faults)) % len(apps)], faults[i % len(faults)])
            for i in range(count)]


def _signature(briefing) -> str:
    return hashlib.sha256(json.dumps([briefing["app"], briefing["goal"]], sort_keys=True).encode()).hexdigest()


def build(out_dir: Path, train: int, held_out: int) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"splits": {}}
    seen: dict[str, tuple[set[str], set[str]]] = {}
    for split, count in (("train", train), ("eval", held_out)):
        signatures, first_frames = set(), set()
        faults, apps, scores = Counter(), Counter(), []
        smpo_count = 0
        with (out_dir / f"sft_{split}.jsonl").open("w") as sft, (out_dir / f"smpo_{split}.jsonl").open("w") as smpo:
            for seed, app, fault in plan(split, count):
                briefing, steps, env = episode(seed, split, app, fault)
                metrics = env.submit_result()
                signatures.add(_signature(briefing))
                first_frames.add(hashlib.sha256(steps[0]["frame"].png).hexdigest())
                faults[str(fault)] += 1
                apps[app] += 1
                scores.append(metrics.task_score)
                sft.write(json.dumps(sft_row(briefing, steps)) + "\n")
                for row in smpo_rows(briefing, steps):
                    smpo.write(json.dumps(row) + "\n")
                    smpo_count += 1
        seen[split] = (signatures, first_frames)
        manifest["splits"][split] = {
            "episodes": count, "smpo_pairs": smpo_count, "apps": dict(apps), "faults": dict(faults),
            "seed_range": [split_seed(split, 0), split_seed(split, max(count - 1, 0))],
            "expert_mean_task_score": sum(scores) / len(scores) if scores else None,
        }
    manifest["overlap"] = {
        "task_signatures": len(seen["train"][0] & seen["eval"][0]),
        "first_frames": len(seen["train"][1] & seen["eval"][1]),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def preview(out_dir: Path, seed: int = 0) -> list[Path]:
    written = []
    for app in APPS:
        for fault in (None, *FAULTS):
            _, steps, env = episode(split_seed("eval", seed), "eval", app, fault)
            metrics = env.submit_result()
            folder = out_dir / app / str(fault)
            folder.mkdir(parents=True, exist_ok=True)
            for index, step in enumerate(steps):
                target = step["action"].get("element_id")
                path = folder / f"{index:02d}_{step['action']['action']}.png"
                path.write_bytes(overlay(step["frame"], (target,) if target else ()))
                written.append(path)
            (folder / "final.png").write_bytes(env.frame.png)
            (folder / "outcome.json").write_text(json.dumps(
                {"outcome": metrics.outcome, "task_score": metrics.task_score,
                 "actions": [step["action"] for step in steps]}, indent=2) + "\n")
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    build_parser = commands.add_parser("build", help="write SFT and SMPO JSONL splits and a manifest")
    build_parser.add_argument("--out", type=Path, required=True)
    build_parser.add_argument("--train", type=int, default=600)
    build_parser.add_argument("--eval", type=int, default=120)
    preview_parser = commands.add_parser("preview", help="write every expert frame per app and fault as PNG")
    preview_parser.add_argument("--out", type=Path, required=True)
    preview_parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.command == "build":
        print(json.dumps(build(args.out, args.train, args.eval), indent=2))
    else:
        print(f"wrote {len(preview(args.out, args.seed))} frames under {args.out}")


if __name__ == "__main__":
    main()
