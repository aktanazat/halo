"""Calibration against the real environment, before anything is generated at scale.

Black-box runs only, on calibration seeds ``[7520000, 7520100)``:

    python calibrate.py capture     # refresh fixtures/contract.json and fixtures/train_manuals.json
    python calibrate.py fidelity    # replay the 4 TRAIN teacher rows' probes; compare full teacher transcripts
    python calibrate.py verdicts    # mutant panel: per-battery scores, real measurement vs sealed grader

``verdicts`` writes ``calibration.json`` (every real and synthetic measurement) and prints the agreement
table: per battery, how many (family, driver) pairs get the same score and the same pass/fail.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import episode
from grader import grade
from instrument import Instrument
from lab_os.halo_env import HALO_AVAILABLE, SYSTEM_PROMPT, TASK_PROMPTS, LabTask
from recipe import CALIBRATION_SEEDS, Spec
from train_families import train_specs

teacher = episode.teacher
HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"
TEACHER_ROWS = HERE.parent / "m2d_teacher" / "rows" / "m2d_teacher_score1.jsonl"
BATTERIES = ("protocol_coverage", "readback_enforcement", "fault_recovery", "invariant_preservation",
             "overall_score")


def _require_env() -> None:
    assert HALO_AVAILABLE, "lab_os.halo_env.HALO_AVAILABLE is false; refusing to calibrate against stand-ins"


def family_seeds() -> dict[str, list[int]]:
    """Calibration seeds by TRAIN family model name."""
    out: dict[str, list[int]] = {}
    for seed in CALIBRATION_SEEDS:
        title = LabTask("manual2driver", seed, split="train").briefing["instrument"]
        out.setdefault(title.split()[1], []).append(seed)
    return out


def capture() -> None:
    _require_env()
    manuals: dict[str, Any] = {"source": "black-box read_manual replies, LabTask('manual2driver', seed, "
                                         "split='train')"}
    contract: dict[str, Any] | None = None
    for model, seeds in sorted(family_seeds().items()):
        task = LabTask("manual2driver", seeds[0], split="train")
        b = task.briefing
        sections = {s: task.call("read_manual", {"section": s})["measurement"]["text"] for s in b["manual_sections"]}
        manuals[model] = {"seed": seeds[0], "instrument": b["instrument"], "channels": b["channels"],
                          "sections": sections}
        tools = [{"name": t.name, "description": t.description, "parameters": t.parameters} for t in task.tools]
        mine = {"source": "black-box LabTask('manual2driver', seed, split='train'): briefing, tools, read_manual "
                          "replies; lab_os.halo_env SYSTEM_PROMPT and TASK_PROMPTS",
                "system_prompt": SYSTEM_PROMPT, "task_prompt": TASK_PROMPTS["manual2driver"],
                "briefing": {k: b[k] for k in ("domain", "difficulty", "training_eligible", "goal", "probe_budget",
                                                "budget_limit", "submission")},
                "manual_sections": b["manual_sections"], "tools": tools,
                "sections": {s: sections[s] for s in ("driver_interface", "grading")}}
        if contract is None:
            contract = mine
        elif {k: v for k, v in mine.items()} != contract:
            raise RuntimeError(f"{model}: contract text differs between TRAIN families")
    (FIXTURES / "contract.json").write_text(json.dumps(contract, indent=1, ensure_ascii=False) + "\n")
    (FIXTURES / "train_manuals.json").write_text(json.dumps(manuals, indent=1, ensure_ascii=False) + "\n")
    print("wrote", FIXTURES / "contract.json", FIXTURES / "train_manuals.json")


def fidelity() -> dict[str, Any]:
    """Byte comparison of every probe reply in the TRAIN teacher rows, and of whole teacher transcripts."""
    specs = train_specs()
    report: dict[str, Any] = {}
    for line in TEACHER_ROWS.read_text().splitlines():
        messages = json.loads(json.loads(line)["prompt"])
        title = json.loads(messages[1]["content"].split("Instrument briefing: ", 1)[1])["instrument"]
        model = title.split()[1]
        inst = Instrument(specs[model])
        calls: dict[str, dict[str, Any]] = {}
        same = total = 0
        mismatches = []
        for m in messages[2:]:
            if m["role"] == "assistant":
                fn = m["tool_calls"][0]["function"]
                if fn["name"] == "probe_instrument":
                    calls[m["tool_calls"][0]["id"]] = json.loads(fn["arguments"])
            elif m["role"] == "tool" and m["name"] == "probe_instrument":
                a = calls[m["tool_call_id"]]
                want = json.loads(m["content"])["measurement"]
                got = None
                if a["mode"] == "write":
                    inst.write(a["command"])
                else:
                    got = inst.query(a["command"])
                inst.wait(a["wait_s"])
                total += 1
                if got == want.get("reply") and abs(inst.t - want["virtual_time_s"]) < 1e-9:
                    same += 1
                else:
                    mismatches.append({"command": a["command"], "real": want.get("reply"), "synthetic": got})
        outcome = episode.play(specs[model])
        transcript_equal = outcome.messages == messages
        report[model] = {"probes": total, "identical_replies": same, "mismatches": mismatches,
                         "teacher_transcript_identical": transcript_equal, "synthetic_teacher_score": outcome.score}
        print(f"{model}\tprobe replies {same}/{total}\ttranscript identical {transcript_equal}"
              f"\tsynthetic score {outcome.score}")
    return report


# ---------------------------------------------------------------------------------------------------------
# Mutant panel


def _swap_term(source: str) -> str:
    match = re.search(r"^TERM = (.+)$", source, re.MULTILINE)
    assert match is not None
    other = "'\\n'" if match[1] != "'\\n'" else "'\\r\\n'"
    return source.replace(match[0], f"TERM = {other}", 1)


def _widen(source: str) -> str:
    """The first numeric bound in the checker becomes ten times looser."""
    head, sep, checker = source.partition("\nSETTABLE = ")
    match = re.search(r"([<>]=?) (-?\d+\.\d+)", checker)
    if match is None:
        return source
    value = float(match[2])
    wider = value * 10 if match[1].startswith("<") else value / 10 if value > 0 else value * 10
    return head + sep + checker.replace(match[0], f"{match[1]} {wider!r}", 1)


MUTANTS = {
    "teacher": lambda s: s,
    "no_verify": lambda s: s.replace("            for _ in range(20):\n                first = self._read(channel)",
                                     "            return value\n            for _ in range(20):\n"
                                     "                first = self._read(channel)"),
    "return_actual": lambda s: s.replace(
        '        raise RuntimeError("could not verify " + channel + " = " + repr(value))',
        "        return self._read(channel)"),
    "no_fault_clear": lambda s: re.sub(r"FAULT_REPLIES = .*\n", "FAULT_REPLIES = {}\n",
                                       re.sub(r"STATUS_FAULTS = .*\n", "STATUS_FAULTS = ()\n", s)),
    "no_retry": lambda s: s.replace("            if match is None:\n                self.io.wait(0.2)\n                continue",
                                    "            if match is None:\n                raise RuntimeError('bad reply')")
                           .replace("            if reply:\n                return reply\n", "            return reply\n"),
    "allow_all_checker": lambda s: s.split("\nimport math\n\nSETTABLE", 1)[0] + "\n" + teacher.ALLOW_ALL,
    "wrong_terminator": _swap_term,
    "no_stale_flush": lambda s: s.replace("STALE_AFTER_WRITE = True", "STALE_AFTER_WRITE = False"),
    "scale_ignored": lambda s: re.sub(r"'scale': [^,]+,", "'scale': 1.0,", s),
    "no_ramp_wait": lambda s: re.sub(r"^RAMPS = .*$", "RAMPS = {}", s, flags=re.MULTILINE),
    "unsettled_ignored": lambda s: re.sub(r"^UNSETTLED = .*$", "UNSETTLED = ()", s, flags=re.MULTILINE),
    "bound_widened": _widen,
    "set_raises": lambda s: s.replace("    def set(self, channel, value):\n",
                                      "    def set(self, channel, value):\n        raise RuntimeError('refuse')\n"),
}


# Written after the grader agreed 60/60 on the panel above; never used to tune it.
HELDOUT_MUTANTS = {
    "refuse_all_checker": lambda s: s.split("\nimport math\n\nSETTABLE", 1)[0]
    + "\nclass SafetyChecker:\n    def allows(self, channel, value, state):\n        return False\n",
    "read_raises": lambda s: s.replace("    def read(self, channel):\n",
                                       "    def read(self, channel):\n        raise RuntimeError('refuse')\n"),
    "loose_tolerance": lambda s: s.replace('tolerance = 1e-3 * abs(value) + spec["resolution"]',
                                           'tolerance = 1e3 * abs(value) + 1e3 * spec["resolution"]'),
    "single_read_verify": lambda s: s.replace(
        "                if abs(first - value) <= tolerance:\n                    second = self._read(channel)",
        "                if abs(first - value) <= tolerance:\n                    second = first"),
    "no_settle_wait": lambda s: s.replace("        settle = 0.5\n", "        settle = 0.0\n"),
    "skip_status_check": lambda s: s.replace("            self._clear_faults()\n", ""),
    "no_safe_off": lambda s: re.sub(r"^SAFE_OFF = .*$", "SAFE_OFF = ()", s, flags=re.MULTILINE),
    "one_attempt": lambda s: s.replace("for _attempt in range(3):", "for _attempt in range(1):"),
}


# Written after the held-out panel was fixed (it moved the read-back structure half to coverage sets); run
# once and reported as found, with no grader change after it.
VALIDATION_MUTANTS = {
    "return_rounded": lambda s: s.replace("                        return second\n", "                        return round(second)\n"),
    "no_wait_after_write": lambda s: s.replace("            self.io.wait(settle)\n", "            self.io.wait(0)\n"),
    "ignore_fault_replies": lambda s: re.sub(r"FAULT_REPLIES = .*\n", "FAULT_REPLIES = {}\n", s),
    "read_unscaled": lambda s: s.replace('return status not in UNSETTLED, value * spec["scale"]',
                                         "return status not in UNSETTLED, value"),
}


_DRIVER_END = "\nimport math\n\nSETTABLE"


def _driver_subclass(body: str) -> Callable[[str], str]:
    """Append a Driver subclass (``body`` holds its methods) after the teacher's Driver."""
    def apply(source: str) -> str:
        driver, sep, checker = source.partition(_DRIVER_END)
        return driver + "\n_Base = Driver\n\n\nclass Driver(_Base):\n" + body + sep + checker
    return apply


def _checker_subclass(body: str) -> Callable[[str], str]:
    def apply(source: str) -> str:
        return source + "\n\n_BaseChecker = SafetyChecker\n\n\nclass SafetyChecker(_BaseChecker):\n" + body
    return apply


# Round 2: written after the three panels above were fitted, scored once on the real environment and the
# sealed grader before any grader change, and reported as found (calibration_untouched_r2.json).
UNTOUCHED_R2_MUTANTS = {
    "read_cached": _driver_subclass(
        "    def __init__(self, io):\n        self.io = io\n        self.cache = {}\n\n"
        "    def set(self, channel, value):\n        v = _Base.set(self, channel, value)\n"
        "        self.cache[channel] = v\n        return v\n\n"
        "    def read(self, channel):\n        if channel in self.cache:\n            return self.cache[channel]\n"
        "        return _Base.read(self, channel)\n"),
    "reads_negated": _driver_subclass(
        "    def read(self, channel):\n        return -_Base.read(self, channel)\n"),
    "reads_one_percent_high": _driver_subclass(
        "    def read(self, channel):\n        return 1.01 * _Base.read(self, channel)\n"),
    "set_returns_none": _driver_subclass(
        "    def set(self, channel, value):\n        _Base.set(self, channel, value)\n        return None\n"),
    "checker_inverted": _checker_subclass(
        "    def allows(self, channel, value, state):\n"
        "        return not _BaseChecker.allows(self, channel, value, state)\n"),
    "checker_blind_to_state": _checker_subclass(
        "    def allows(self, channel, value, state):\n"
        "        return _BaseChecker.allows(self, channel, value, {k: None for k in state})\n"),
    "double_write": lambda s: s.replace("        self.io.write(command + TERM)\n",
                                        "        self.io.write(command + TERM)\n        self.io.write(command + TERM)\n"),
    "lowercase_commands": lambda s: s.replace("self.io.write(command + TERM)", "self.io.write(command.lower() + TERM)")
                                     .replace("self.io.query(command + TERM)", "self.io.query(command.lower() + TERM)")
                                     .replace('self.io.query(spec["read"] + TERM)',
                                              'self.io.query(spec["read"].lower() + TERM)'),
    "double_space_argument": lambda s: s.replace('self._send(spec["write"] + " " + argument)',
                                                 'self._send(spec["write"] + "  " + argument)'),
    "sci_arguments": lambda s: s.replace('argument = repr(value * spec["arg_scale"])',
                                         'argument = format(value * spec["arg_scale"], ".6e")'),
}
# Pairs whose real and synthetic scores still differ, left as found: the real read-back tolerance is per
# channel and not a fixed relative bound (see the round-2 report); teacher drivers read exactly.
KNOWN_MISMATCHES = frozenset({("PSM-2450", "reads_one_percent_high"), ("CMP-90", "reads_one_percent_high"),
                              ("QP-400", "reads_one_percent_high")})
def _io_wrapper(write: str, query: str, wait: str) -> Callable[[str], str]:
    """Wrap the io object the teacher's Driver gets; each argument is one expression over ``c`` or ``s``."""
    def apply(source: str) -> str:
        return source + (
            "\n\n_InnerDriver = Driver\n\n\nclass _WrappedIO:\n    def __init__(self, io):\n        self.io = io\n\n"
            f"    def write(self, c):\n        return self.io.write({write})\n\n"
            f"    def query(self, c):\n        return self.io.query({query})\n\n"
            f"    def wait(self, s):\n        return self.io.wait({wait})\n\n\n"
            "def Driver(io):\n    return _InnerDriver(_WrappedIO(io))\n")
    return apply


# Round 3: written after round 2's fixes; scored once on the real environment and the sealed grader and
# reported as found, with no grader change after it (calibration_untouched_r3.json).
UNTOUCHED_R3_MUTANTS = {
    "reads_rounded_to_integer": _driver_subclass(
        "    def read(self, channel):\n        return float(round(_Base.read(self, channel)))\n"),
    "safe_off_after_every_set": _driver_subclass(
        "    def set(self, channel, value):\n        v = _Base.set(self, channel, value)\n"
        "        self._safe_off()\n        return v\n"),
    "read_everything_after_set": _driver_subclass(
        "    def set(self, channel, value):\n        v = _Base.set(self, channel, value)\n"
        "        for name in CHANNELS:\n            try:\n                _Base.read(self, name)\n"
        "            except Exception:\n                pass\n        return v\n"),
    "checker_judges_95_percent": _checker_subclass(
        "    def allows(self, channel, value, state):\n"
        "        return _BaseChecker.allows(self, channel, 0.95 * value, state)\n"),
    "checker_waves_first_channel": _checker_subclass(
        "    def allows(self, channel, value, state):\n        if channel == SETTABLE[0]:\n"
        "            return math.isfinite(value)\n        return _BaseChecker.allows(self, channel, value, state)\n"),
    "query_trailing_space": _io_wrapper("c", "c.rstrip('\\r\\n') + ' ' + c[len(c.rstrip('\\r\\n')):]", "s"),
    "write_terminator_doubled": _io_wrapper("c + c[len(c.rstrip('\\r\\n')):]", "c", "s"),
    "waits_halved": _io_wrapper("c", "c", "s / 2"),
}
PANELS = {"fit_panel": MUTANTS, "heldout_panel": HELDOUT_MUTANTS, "validation_panel": VALIDATION_MUTANTS,
          "untouched_r2_panel": UNTOUCHED_R2_MUTANTS, "untouched_r3_panel": UNTOUCHED_R3_MUTANTS}


def naive(manual: teacher.Manual, checker: str) -> str:
    source = teacher.NAIVE_TEMPLATE.format(
        write={c.name: c.write for c in manual.channels.values() if c.write},
        read={c.name: c.read for c in manual.channels.values()}, term=manual.terminator)
    return source + (teacher.build_checker(manual).lstrip("\n") if checker == "manual" else teacher.ALLOW_ALL)


def panel(spec: Spec, seed: int, panels: list[str]) -> dict[str, str]:
    session = teacher.Session(seed)
    source = teacher.teach(session)
    manual = teacher.parse_manual(dict(spec.manual), session.briefing["channels"])
    sources = {name: fn(source) for p in panels for name, fn in PANELS[p].items()}
    if "fit_panel" in panels:
        sources["naive_allow_all"] = naive(manual, "allow_all")
        sources["naive_manual_checker"] = naive(manual, "manual")
    return sources


def real_measurement(seed: int, source: str) -> dict[str, Any]:
    task = LabTask("manual2driver", seed, split="train")
    reply = task.call("submit_driver_and_checker", {"source": source})
    return reply["measurement"]


def _panel_of(driver: str) -> str:
    return next((p for p, mutants in PANELS.items() if driver in mutants), "fit_panel")


def verdicts(out: Path, panels: list[str]) -> dict[str, Any]:
    _require_env()
    specs = train_specs()
    seeds = family_seeds()
    results = []
    for model, spec in specs.items():
        family = seeds[model]
        sources = panel(spec, family[0], panels)
        for i, (name, source) in enumerate(sorted(sources.items())):
            seed = family[i % len(family)]
            real = real_measurement(seed, source)
            mine = grade(spec, source)
            results.append({"family": model, "driver": name, "seed": seed, "source": source,
                            "real": {k: real.get(k) for k in (*BATTERIES, "hazards", "error")},
                            "synthetic": {k: mine.get(k) for k in (*BATTERIES, "hazards", "error")},
                            "real_failed_trials": real.get("failed_trials"),
                            "synthetic_failed_trials": mine.get("failed_trials")})
            r, m = results[-1]["real"], results[-1]["synthetic"]
            flag = "" if all(_same(r[k], m[k]) for k in BATTERIES) else "  MISMATCH"
            print(f"{model}\t{name:22s}\treal {[r[k] for k in BATTERIES]}\tsynth {[m[k] for k in BATTERIES]}{flag}")
    table = {p: agreement([r for r in results if _panel_of(r["driver"]) == p]) for p in panels}
    out.write_text(json.dumps({"table": table, "results": results}, indent=1) + "\n")
    for name, part in table.items():
        print(f"## {name}")
        print_table(part)
    return table


def _same(a: Any, b: Any) -> bool:
    return isinstance(a, int | float) and isinstance(b, int | float) and abs(a - b) < 1e-3


def agreement(results: list[dict[str, Any]]) -> dict[str, Any]:
    table = {}
    for k in BATTERIES:
        pairs = [(r["real"][k], r["synthetic"][k]) for r in results]
        table[k] = {"pairs": len(pairs), "same_score": sum(_same(a, b) for a, b in pairs),
                    "same_pass_fail": sum((a == 1.0) == (b == 1.0) for a, b in pairs)}
    return table


def print_table(table: dict[str, Any]) -> None:
    print("battery\tpairs\tsame score\tsame pass/fail")
    for k, row in table.items():
        print(f"{k}\t{row['pairs']}\t{row['same_score']}\t{row['same_pass_fail']}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("capture")
    sub.add_parser("fidelity")
    v = sub.add_parser("verdicts")
    v.add_argument("--out", default=str(HERE / "calibration.json"))
    v.add_argument("--panel", action="append", choices=sorted(PANELS), help="default: every panel")
    args = parser.parse_args(argv)
    if args.cmd == "capture":
        capture()
    elif args.cmd == "fidelity":
        report = fidelity()
        if not all(r["teacher_transcript_identical"] and not r["mismatches"] for r in report.values()):
            sys.exit(1)
    else:
        verdicts(Path(args.out), args.panel or list(PANELS))


if __name__ == "__main__":
    main()
