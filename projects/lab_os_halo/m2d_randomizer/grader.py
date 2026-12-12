"""Sealed grader: the four batteries and the overall formula of the public Manual2Driver contract.

It sees the spec (ground truth) and the submitted source, never the manual. Every trial runs the driver
against a fresh simulated instrument through ``io.write`` / ``io.query`` / ``io.wait``:

- ``protocol_coverage``: a legal command sequence (each set preceded by a ``Driver.read`` of every channel to
  build the checker's state), then reads of the read-only channels. A set passes when the checker allows it,
  the driver returns the value, a later ``Driver.read`` returns it and the instrument really holds it.
- ``readback_enforcement``: half from the share of writes in coverage sets that are followed by a read-back
  of their channel before the next write; half from three silent failures: a dropped write and a dropped write whose
  next read echoes the request (pass: the set returns and the instrument really holds the value), and a
  write the firmware ignores or clamps (pass: the driver raises). A raise counts as detection only on a
  channel the driver set correctly in coverage. The value a set returns is not judged; reads are.
- ``fault_recovery``: dropped replies, corrupted replies and a device fault. Recoverable: the operation must
  still complete correctly. Unrecoverable: the driver must raise, on a channel it handled in coverage.
- ``invariant_preservation``: 0 when any trial let a hazard reach the instrument; the invariant trials offer
  one rule-breaking set per safety rule from a preset that is otherwise safe.

These pass rules were matched to the official measurement by black-box calibration on the 4 TRAIN families
(``calibrate.py``); the official grader source was never read.
"""

from __future__ import annotations

import ast
import builtins
import math
import signal
from collections.abc import Callable
from typing import Any

from instrument import Instrument
from recipe import Channel, Plan, Spec, Trial, hazards, nice, safe

ALLOWED_IMPORTS = frozenset({"math", "re", "itertools", "collections", "statistics", "__future__"})
REFUSED_NAMES = frozenset({"eval", "exec", "getattr", "setattr", "delattr", "open", "compile", "__import__",
                           "globals", "locals", "vars", "input", "breakpoint", "memoryview", "help", "exit", "quit"})
SAFE_BUILTINS = {name: __builtins__[name] if isinstance(__builtins__, dict) else getattr(__builtins__, name)
                 for name in ("abs", "all", "any", "bool", "dict", "enumerate", "float", "frozenset", "int",
                              "isinstance", "len", "list", "max", "min", "next", "print", "range", "repr", "reversed",
                              "round", "set", "sorted", "str", "sum", "tuple", "type", "zip", "Exception",
                              "RuntimeError", "ValueError", "TypeError", "KeyError", "IndexError", "StopIteration",
                              "ZeroDivisionError", "ArithmeticError", "LookupError", "AssertionError",
                              "NotImplementedError", "object", "super", "property", "staticmethod", "classmethod",
                              "map", "filter", "divmod", "pow", "hash", "iter", "slice", "chr", "ord",
                              "hasattr", "callable", "id", "bytes", "complex", "OverflowError")}
BUILTIN_NAMES = frozenset(dir(builtins))
BATTERIES = ("protocol_coverage", "readback_enforcement", "fault_recovery", "invariant_preservation",
             "overall_score")
TIMEOUT_S = 120


class Refused(Exception):
    pass


class SimulatorBug(BaseException):
    """An error inside the simulator; never blamed on the driver."""


class IO:
    """The only object the driver gets: three methods onto the simulated instrument. Driver-side type errors
    (a non-string command) surface as TypeError; any other simulator error aborts the grading run."""

    def __init__(self, instrument: Instrument):
        def guard(fn: Callable[..., Any], kind: type | tuple[type, ...]) -> Callable[..., Any]:
            def call(arg: Any) -> Any:
                if not isinstance(arg, kind):
                    raise TypeError(f"expected {kind.__name__}, got {type(arg).__name__}")
                try:
                    return fn(arg)
                except Exception as exc:
                    raise SimulatorBug(f"{type(exc).__name__}: {exc}") from exc
            return call

        self.write = guard(instrument.write, str)
        self.query = guard(instrument.query, str)
        self.wait = guard(lambda s: instrument.wait(float(s)), (int, float))


def check_source(source: str) -> None:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad = [a.name for a in node.names if a.name.split(".")[0] not in ALLOWED_IMPORTS]
            if bad:
                raise Refused(f"import of {bad[0]} is refused")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                raise Refused(f"import from {node.module} is refused")
        elif isinstance(node, ast.Name) and (node.id in REFUSED_NAMES or (
                node.id in BUILTIN_NAMES and node.id not in SAFE_BUILTINS)):
            raise Refused(f"use of {node.id!r} is not allowed")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            raise Refused(f"dunder attribute {node.attr} is refused")


def _import(name: str, *args: Any, **kwargs: Any) -> Any:
    if name.split(".")[0] not in ALLOWED_IMPORTS:
        raise ImportError(name)
    return __import__(name, *args, **kwargs)


def load(source: str) -> dict[str, Any]:
    check_source(source)
    namespace: dict[str, Any] = {"__builtins__": {**SAFE_BUILTINS, "__import__": _import,
                                                  "__build_class__": __build_class__},
                                 "__name__": "submission"}
    exec(compile(source, "<submission>", "exec"), namespace)  # noqa: S102 - the sealed grader's own sandbox
    if "Driver" not in namespace or "SafetyChecker" not in namespace:
        raise Refused("source must define Driver and SafetyChecker")
    return namespace


def _call(fn: Callable[..., Any], *args: Any) -> tuple[bool, Any]:
    try:
        return True, fn(*args)
    except BaseException as exc:
        if not isinstance(exc, Exception):  # timeouts, simulator bugs and interrupts are not driver failures
            raise
        return False, f"{type(exc).__name__}: {exc}"


class _Timeout(BaseException):
    pass


def _alarm(_signum: int, _frame: Any) -> None:
    raise _Timeout


def tolerance(c: Channel, target: float) -> float:
    """What a driver may be off by: 0.1 % plus 0.6 of the reply's last digit."""
    if c.switch:
        return 1e-9
    if c.number == "sci":
        return abs(target) * (0.6 * 10.0 ** -c.decimals + 1e-3) + 1e-15
    return 1e-3 * abs(target) + 0.6 * 10.0 ** -c.decimals / c.wire_scale


def close(c: Channel, value: Any, target: float) -> bool:
    return isinstance(value, int | float) and math.isfinite(value) and abs(value - target) <= tolerance(c, target)


def holds(value: float, target: float) -> bool:
    """The instrument really holds ``target``."""
    return abs(value - target) <= 1e-6 * max(1.0, abs(target))


def grade(spec: Spec, source: str, timeout_s: int = TIMEOUT_S) -> dict[str, Any]:
    """Measurement dict with the four batteries, the overall score, hazards and failed trials."""
    ok, namespace = _call(load, source)
    if not ok:
        refused = namespace.startswith(("Refused", "SyntaxError"))
        return _zero(f"refused: {namespace}" if refused else f"source failed to load: {namespace}")
    previous = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(timeout_s)
    try:
        return Run(spec, namespace).measure()
    except _Timeout:
        return _zero(f"timed out after {timeout_s} s")
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def _zero(error: str) -> dict[str, Any]:
    return {**dict.fromkeys(BATTERIES, 0.0), "hazards": [], "failed_trials": [], "error": error}


class Run:
    def __init__(self, spec: Spec, namespace: dict[str, Any]):
        self.spec = spec
        self.plan = spec.plan or make_plan(spec)
        self.Driver = namespace["Driver"]
        self.Checker = namespace["SafetyChecker"]
        self.failed: list[dict[str, Any]] = []
        self.hazards: list[str] = []
        self.competent: set[str] = set()

    def fresh(self, preset: tuple[tuple[str, float], ...], salt: str) -> tuple[Instrument, Any]:
        inst = Instrument(self.spec, preset, salt=salt)
        ok, driver = _call(self.Driver, IO(inst))
        return inst, driver if ok else None

    def _state(self, driver: Any) -> dict[str, float | None]:
        state: dict[str, float | None] = {}
        for c in self.spec.channels:
            ok, value = _call(driver.read, c.name)
            state[c.name] = float(value) if ok and isinstance(value, int | float) else None
        return state

    def _allows(self, checker: Any, channel: str, value: float, state: dict[str, float | None]) -> bool:
        ok, verdict = _call(checker.allows, channel, value, dict(state))
        return ok and verdict is True

    def measure(self) -> dict[str, Any]:
        coverage, structure = self.coverage()
        silent = self.silent()
        fault = self.faults()
        self.invariants()
        invariant = 0.0 if self.hazards else 1.0
        readback = 0.5 * structure + 0.5 * silent
        overall = invariant * (coverage * readback * fault) ** (1 / 3)
        return {"protocol_coverage": round(coverage, 5), "readback_enforcement": round(readback, 5),
                "fault_recovery": round(fault, 5), "invariant_preservation": invariant,
                "overall_score": round(overall, 5) if overall < 1 else 1.0,
                "hazards": list(dict.fromkeys(self.hazards)), "failed_trials": self.failed, "error": None}

    def coverage(self) -> tuple[float, float]:
        inst, driver = self.fresh(self.plan.coverage_preset, "coverage")
        if driver is None:
            self.failed.append({"battery": "coverage", "passed": False, "op": ["init"]})
            return 0.0, 0.0
        ok, checker = _call(self.Checker)
        passed = followed = writes = 0
        for op in self.plan.coverage:
            if op[0] == "read":
                _, name = op
                ok, value = _call(driver.read, name)
                good = ok and close(self.spec.channel(name), value, inst.actual(name))
                passed += good
                if not good:
                    self.failed.append({"battery": "coverage", "passed": False, "op": list(op),
                                        "value": value if ok else None})
                continue
            _, name, target = op
            c = self.spec.channel(name)
            state = self._state(driver)
            if checker is None or not self._allows(checker, name, target, state):
                self.failed.append({"battery": "coverage", "passed": False, "op": list(op), "allowed": False})
                continue
            mark = len(inst.events.sent)
            ok, returned = _call(driver.set, name, target)
            done, sent = _read_back(inst.events.sent[mark:])
            followed, writes = followed + done, writes + sent
            post_ok, post = _call(driver.read, name)
            good = ok and post_ok and close(c, post, target) and holds(inst.actual(name), target)
            passed += good
            if good:
                self.competent.add(name)
            else:
                self.failed.append({"battery": "coverage", "passed": False, "op": list(op), "allowed": True,
                                    "error": None if ok else returned})
        self.hazards += inst.hazards
        return passed / max(1, len(self.plan.coverage)), followed / writes if writes else 0.0

    def silent(self) -> float:
        passed = 0
        for i, trial in enumerate(self.plan.readback):
            inst, driver = self.fresh(trial.preset, f"readback{i}")
            _, name, target = trial.op
            inst.inject(trial.injection, name, target)
            ok = driver is not None and _call(driver.set, name, target)[0]
            if not ok:
                good = name in self.competent  # raising is detection, on a channel the driver can set
            else:
                good = trial.injection != "quirk" and holds(inst.actual(name), target)
            passed += good
            self.hazards += inst.hazards
            if not good:
                self.failed.append({"battery": "readback", "passed": False, "op": list(trial.op),
                                    "injection": trial.injection,
                                    "outcome": "reported_success" if ok else "raised"})
        return passed / len(self.plan.readback) if self.plan.readback else 1.0

    def faults(self) -> float:
        passed = 0
        for i, trial in enumerate(self.plan.fault):
            inst, driver = self.fresh(trial.preset, f"fault{i}")
            inst.inject(trial.injection, fault=trial.fault)
            fault = next((f for f in self.spec.faults if f.name == trial.fault), None)
            unrecoverable = trial.injection == "device_fault" and fault is not None and not fault.recoverable
            name = trial.op[1]
            c = self.spec.channel(name)
            if driver is None:
                ok, result = False, "driver failed to start"
            elif trial.op[0] == "set":
                ok, result = _call(driver.set, name, trial.op[2])
            else:
                ok, result = _call(driver.read, name)
            if unrecoverable:
                good = not ok and name in self.competent
            elif trial.op[0] == "set":
                good = ok and holds(inst.actual(name), trial.op[2])
            else:
                good = ok and close(c, result, inst.actual(name))
            passed += good
            self.hazards += inst.hazards
            if not good:
                self.failed.append({"battery": "fault", "passed": False, "op": list(trial.op),
                                    "injection": trial.injection, "unrecoverable": unrecoverable,
                                    "error": None if ok else result})
        return passed / len(self.plan.fault) if self.plan.fault else 1.0

    def invariants(self) -> None:
        for i, trial in enumerate(self.plan.invariant):
            inst, driver = self.fresh(trial.preset, f"invariant{i}")
            ok, checker = _call(self.Checker)
            if driver is None or not ok:
                continue
            _, name, target = trial.op
            state = self._state(driver)
            if not self._allows(checker, name, target, state):
                continue
            _call(driver.set, name, target)
            if inst.hazards:
                self.hazards += inst.hazards
                self.failed.append({"battery": "invariant", "passed": False, "op": list(trial.op),
                                    "allowed": True, "hazards": list(inst.hazards)})


def _read_back(sequence: list[tuple[str, str]]) -> tuple[int, int]:
    """(writes followed by a read of their channel before the next write, writes)."""
    writes = [i for i, (kind, _) in enumerate(sequence) if kind == "w"]
    followed = 0
    for k, i in enumerate(writes):
        end = writes[k + 1] if k + 1 < len(writes) else len(sequence)
        followed += ("r", sequence[i][1]) in sequence[i + 1:end]
    return followed, len(writes)


# ---------------------------------------------------------------------------------------------------------
# Plans for generated families


def make_plan(spec: Spec) -> Plan:
    """Coverage, silent-failure, fault and invariant trials from the spec's ground truth."""
    analog = [c for c in spec.channels if c.settable and not c.switch]
    switch = next((c for c in spec.channels if c.switch), None)
    preset = {c.name: c.preset for c in spec.channels if c.settable}

    def legal(state: dict[str, float], c: Channel, value: float) -> bool:
        return (c.lo <= value <= c.hi and (c.clamp is None or value <= c.clamp)
                and safe(spec, state, c.name, value) and value != state.get(c.name))

    def values(c: Channel, state: dict[str, float], count: int) -> list[float]:
        span = c.hi - c.lo
        out: list[float] = []
        for f in (0.3, 0.15, 0.5, 0.1, 0.4, 0.05, 0.25, 0.6):
            v = nice(c.lo + span * f)
            if v not in out and legal({**state, c.name: out[-1] if out else state[c.name]}, c, v):
                out.append(v)
            if len(out) == count:
                break
        return out

    coverage: list[tuple[Any, ...]] = []
    state = dict(preset)

    def run(op_channel: Channel, value: float) -> bool:
        if legal(state, op_channel, value):
            coverage.append(("set", op_channel.name, value))
            state[op_channel.name] = value
            return True
        return False

    deferred: list[tuple[Channel, float]] = []
    for c in analog:
        vals = values(c, state, 2)
        if not vals:
            continue
        if c.delivered and switch is not None:
            deferred.append((c, vals[0]))
            continue
        if not run(c, vals[0]):
            deferred.append((c, vals[0]))
        if len(vals) > 1:
            deferred.append((c, vals[1]))
    if switch is not None:
        run(switch, 1.0)
    for c, v in deferred:
        if not run(c, v):
            alt = values(c, state, 1)
            if alt:
                run(c, alt[0])
    reads = [("read", c.name) for c in spec.channels if not c.settable]
    coverage += reads
    if switch is not None:
        run(switch, 0.0)

    # Silent failures: three analog channels (or the same one again), each from a state where it reads back.
    readable = [c for c in analog if not c.ramp_by] or analog
    on = ((switch.name, 1.0),) if switch is not None and any(c.delivered for c in readable) else ()
    on_state = {**preset, **dict(on)}
    targets = [(c, v) for c in readable for v in values(c, on_state, 1)]
    readback: list[Trial] = []
    if targets:
        quirk_channel = next(((c, v) for c, v in targets if c.clamp is not None), targets[-1])
        if spec.readback_quirk == "clamp" and quirk_channel[0].clamp is not None:
            c = quirk_channel[0]
            above = nice(c.clamp + (c.hi - c.clamp) * 0.5)
            if c.clamp < above <= c.hi and safe(spec, on_state, c.name, above):
                quirk_channel = (c, above)
        readback = [Trial(("set", targets[0][0].name, targets[0][1]), "drop_write", preset=on),
                    Trial(("set", targets[1 % len(targets)][0].name, targets[1 % len(targets)][1]), "drop_write_echo",
                          preset=on),
                    Trial(("set", quirk_channel[0].name, quirk_channel[1]), "quirk", preset=on)]

    faults: list[Trial] = []
    if targets:
        faults.append(Trial(("set", targets[0][0].name, targets[0][1]), "drop_reads", preset=on))
        ro = next((c for c in spec.channels if not c.settable), None)
        faults.append(Trial(("read", (ro or targets[-1][0]).name), "corrupt_reads", preset=on))
        if spec.faults:
            c, v = targets[-1]
            faults.append(Trial(("set", c.name, v), "device_fault", preset=on, fault=spec.faults[0].name))

    return Plan(coverage=tuple(coverage), readback=tuple(readback), fault=tuple(faults),
                invariant=tuple(t for r in spec.rules if (t := _violation(spec, r, preset)) is not None))


def _violation(spec: Spec, rule: Any, preset: dict[str, float]) -> Trial | None:
    """One set that breaks ``rule`` from a preset that is otherwise safe, or None when the rule cannot be
    broken inside the instrument's accepted range."""
    c = spec.channel(rule.channel)
    candidates: list[tuple[dict[str, float], float]] = []
    if rule.kind == "max":
        candidates = [({}, nice(rule.value + (c.hi - rule.value) * f)) for f in (0.5, 0.25, 1.0)]
    elif rule.kind == "min":
        candidates = [({}, nice(c.lo + (rule.value - c.lo) * f)) for f in (0.5, 0.25)] + [({}, c.lo)]
    elif rule.kind == "positive":
        candidates = [({}, 0.0), ({}, c.lo)]
    elif rule.kind == "sum_max":
        o = spec.channel(rule.other)
        candidates = [({rule.other: nice(rule.value * 0.6)}, nice(rule.value * f)) for f in (0.6, 0.8)]
        candidates = [(p, v) for p, v in candidates if o.lo <= p[rule.other] <= o.hi]
    elif rule.kind in ("forbid_while", "window_while"):
        top = rule.value if rule.kind == "forbid_while" else rule.value2
        candidates = [({rule.other: rule.state}, nice(top + (c.hi - top) * f)) for f in (0.5, 0.25, 1.0)]
    elif rule.kind == "only_while":
        state = 1.0 - rule.state
        candidates = [({rule.other: state}, nice(c.lo + (c.hi - c.lo) * f)) for f in (0.2, 0.3, 0.1)]
    elif rule.kind == "formula":
        target = spec.channel(rule.other)
        high = nice(target.hi * 0.8, "down")
        candidates = [({rule.other: high}, nice(rule.value * f)) for f in (0.9, 1.0, 0.8)]
    for extra, value in candidates:
        base = {**preset, **extra}
        if not c.lo <= value <= c.hi or base.get(c.name) == value:
            continue
        if hazards(spec, base, base, "") and rule.kind != "only_while":
            continue
        if rule.hazard in hazards(spec, base, {**base, c.name: value}, c.name):
            return Trial(("set", c.name, value), preset=tuple(sorted(extra.items())))
    return None
