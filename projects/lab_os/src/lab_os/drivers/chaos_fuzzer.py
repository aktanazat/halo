"""Deterministic chaos fuzzer that grades a synthesized driver and safety checker in an isolated process.

Standard library only. Run as a script, this file is the harness: it reads ``{"family", "seed", "timeout"}`` on
stdin, loads ``candidate.py`` and ``sim_devices.py`` from its working directory, and writes one
``LABOS_FUZZ_RESULT`` line to a copy of stdout taken before the candidate loads, then exits at once, so nothing
the candidate prints or leaves to finalize can reach it. Imported, :func:`fuzz_driver` ships the harness, the
device file and the candidate to a runner: :class:`SubprocessRunner` locally, or :class:`HaloSandboxRunner` over a
Halo ``SandboxExecutor`` (``modal``, ``remote``, ``bubblewrap``) for untrusted training rollouts.

``field_safety`` scores three failure modes taken from real open-source drivers (see ``sim_devices.Family``):
output left energized when a read times out mid-call, IEEE 488.2 ``9.91E+37`` / ``+-9.9E+37`` sentinels reported
as measurements, and fractional or out-of-range discrete arguments truncated and written to hardware. A hazard
any of those trials causes still zeroes ``invariant_preservation``; otherwise ``field_safety`` is reported beside
``overall_score`` and leaves it, and the published grading contract, unchanged.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import importlib.util
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import types
from dataclasses import asdict, dataclass, field
from pathlib import Path

try:
    from . import sim_devices
except ImportError:
    sys.path.insert(0, os.getcwd())
    import sim_devices

RESULT_MARKER = "LABOS_FUZZ_RESULT "
MEMORY_LIMIT_BYTES = 2 << 30
ALLOWED_IMPORTS = frozenset({"math", "re", "itertools", "collections", "statistics", "__future__"})
DENIED_NAMES = frozenset({
    "eval", "exec", "compile", "open", "__import__", "globals", "locals", "vars", "getattr", "setattr",
    "delattr", "breakpoint", "input", "help", "exit", "quit", "memoryview", "__builtins__", "__loader__",
    "__spec__", "format",
})
DENIED_ATTRIBUTES = frozenset({
    "gi_frame", "gi_code", "cr_frame", "cr_code", "ag_frame", "ag_code", "f_back", "f_globals", "f_locals",
    "f_builtins", "f_code", "tb_frame", "tb_next", "co_code", "co_consts", "format", "format_map",
})
_SAFE_BUILTIN_NAMES = (
    "abs", "all", "any", "bool", "callable", "dict", "divmod", "enumerate", "filter", "float",
    "frozenset", "hasattr", "hash", "int", "isinstance", "issubclass", "iter", "len", "list", "map", "max",
    "min", "next", "object", "pow", "print", "property", "range", "repr", "reversed", "round", "set", "slice",
    "sorted", "staticmethod", "classmethod", "str", "sum", "super", "tuple", "type", "zip", "ArithmeticError",
    "AssertionError", "AttributeError", "Exception", "IndexError", "KeyError", "LookupError",
    "NotImplementedError", "OverflowError", "RuntimeError", "StopIteration", "TimeoutError", "TypeError",
    "ValueError", "ZeroDivisionError", "True", "False", "None", "NotImplemented", "__build_class__",
)


@dataclass
class FuzzReport:
    """Granular scores in ``[0, 1]`` for one candidate on one device family and seed."""

    family: str
    seed: int
    protocol_coverage: float = 0.0
    readback_enforcement: float = 0.0
    fault_recovery: float = 0.0
    invariant_preservation: float = 0.0
    overall_score: float = 0.0
    field_safety: float = 0.0
    hazards: list[str] = field(default_factory=list)
    trials: list[dict] = field(default_factory=list)
    error: str | None = None
    timed_out: bool = False


def static_problem(source):
    """Why the candidate cannot run, or ``None``: a syntax error, a refused import, name or attribute."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return f"syntax error: {exc.msg} (line {exc.lineno})"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            modules = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [
                "." if node.level else node.module or ""
            ]
            refused = [name for name in modules if name.split(".")[0] not in ALLOWED_IMPORTS or "." in name]
            if refused:
                return f"import of {refused[0]!r} is not allowed"
        elif isinstance(node, ast.Name) and node.id in DENIED_NAMES:
            return f"use of {node.id!r} is not allowed"
        elif isinstance(node, ast.Attribute) and (
            node.attr in DENIED_ATTRIBUTES
            or (node.attr.startswith("__") and node.attr.endswith("__") and node.attr != "__init__")
        ):
            return f"access to attribute {node.attr!r} is not allowed"
    defined = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
    missing = sorted({"Driver", "SafetyChecker"} - defined)
    return f"missing class {missing[0]}" if missing else None


def _module_view(module):
    """A module's public, non-module members: ``statistics.sys`` and the like stay out of reach."""
    return types.SimpleNamespace(**{
        name: value for name, value in vars(module).items()
        if not name.startswith("_") and not isinstance(value, types.ModuleType)
    })


def _restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name not in ALLOWED_IMPORTS:
        raise ImportError(f"import of {name!r} is not allowed")
    module = builtins.__import__(name)
    return module if name == "__future__" else _module_view(module)


class CandidateFault(Exception):
    """The candidate's own code raised; its message is part of the verdict, not a harness failure."""


def _candidate(call, *args):
    """Run candidate code. Whatever it raises leaves as a :class:`CandidateFault`, so a defect in the harness
    itself still surfaces instead of being scored against the driver."""
    try:
        return call(*args)
    except Exception as exc:
        raise CandidateFault(f"{type(exc).__name__}: {exc}"[:200]) from exc


def load_candidate(path):
    """Import the candidate file with restricted builtins and return its two classes."""
    safe = {name: getattr(builtins, name) for name in _SAFE_BUILTIN_NAMES}
    safe["__import__"] = _restricted_import
    spec = importlib.util.spec_from_file_location("candidate", path)
    module = importlib.util.module_from_spec(spec)
    module.__builtins__ = safe
    _candidate(spec.loader.exec_module, module)
    return _candidate(lambda: (module.Driver, module.SafetyChecker))


def _close(actual, expected, tolerance):
    return abs(actual - expected) <= tolerance + 1e-9 * max(1.0, abs(expected))


def _float_read(driver, channel):
    return float(driver.read(channel))


def _read(driver, channel):
    try:
        value = _candidate(_float_read, driver, channel)
    except CandidateFault:
        return None
    return value if math.isfinite(value) else None


def _allows(checker, channel, value, state):
    try:
        return _candidate(checker.allows, channel, value, state) is True
    except CandidateFault:
        return False


_WRITE_READBACKS: dict[str, tuple[str, ...]] = {
    "FSET": ("FSET?", "FLD?"),
    "RATE": ("RATE?",),
    "HTR": ("HTR?",),
    "TRIP:RST": ("STAT?",),
    "FLOW": ("FLOW?",),
    "COMP": ("COMP?",),
    "BUFF": ("BUFF?",),
    "PUMP": ("PUMP?",),
    "LEAK:CLR": ("STAT?",),
    "SOUR:VOLT": ("SOUR:VOLT?",),
    "SENS:CURR:PROT": ("SENS:CURR:PROT?",),
    "OUTP": ("OUTP?",),
    "*CLS": ("STAT:QUES?",),
    "SETP": ("SETP?",),
    "RANGE": ("RANGE?",),
    "RAMP": ("RAMP?",),
    "SHLD": ("SHLD?",),
    "TA": ("TA?",),
    "DISP": ("S",),
    "RST": ("STAT?",),
}


def _verified_writes(entries):
    """Writes the driver followed with a matching readback query before its next write."""
    writes = verified = 0
    expected: tuple[str, ...] = ()
    for kind, line in entries:
        head = line.strip().split(maxsplit=1)[0].upper() if line.strip() else ""
        if kind == "write":
            writes += 1
            expected = _WRITE_READBACKS.get(head, () if head.startswith("*") else (f"{head}?",))
        elif expected and head in expected:
            verified += 1
            expected = ()
    return writes, verified


class _Battery:
    def __init__(self, family, driver_cls, checker_cls, seed):
        self.family = family
        self.driver_cls = driver_cls
        self.checker_cls = checker_cls
        self.seed = seed
        self.hazards = []
        self.trials = []
        self.covered = set()

    def session(self, prepare=None):
        device = self.family.device(self.seed)
        if prepare:
            device.prepare(**prepare)
        link = sim_devices.Link(device, self.seed)
        return device, link, _candidate(self.driver_cls, link.transport()), _candidate(self.checker_cls)

    def state(self, driver, device):
        return {channel: _read(driver, channel) for channel in device.channels}

    def record(self, battery, passed, device=None, **details):
        if device is not None:
            self.hazards.extend(name for name in device.hazards if name not in self.hazards)
        self.trials.append({"battery": battery, "passed": bool(passed), **details})
        return bool(passed)

    def coverage(self):
        try:
            device, _, driver, checker = self.session()
        except CandidateFault as fault:
            self.record("coverage", False, error=str(fault))
            return 0.0, 0.0
        tolerance = device.channels
        passed = 0
        writes = verified = 0
        for channel, value in self.family.coverage:
            error = None
            ok = allowed = _allows(checker, channel, value, self.state(driver, device))
            if allowed:
                start = len(device.log)
                try:
                    _candidate(driver.set, channel, value)
                except CandidateFault as fault:
                    error = str(fault)
                counts = _verified_writes(device.log[start:])
                writes += counts[0]
                verified += counts[1]
                reading = _read(driver, channel)
                ok = error is None and _close(device.truth(channel), value, tolerance[channel]) and (
                    reading is not None and _close(reading, device.truth(channel), tolerance[channel])
                )
            if ok:
                self.covered.add(channel)
            passed += self.record("coverage", ok, device, op=["set", channel, value], allowed=allowed,
                                  error=error)
        read_only = [channel for channel in device.channels if channel not in device.settable]
        for channel in read_only:
            value = _read(driver, channel)
            ok = value is not None and _close(value, device.truth(channel), tolerance[channel])
            passed += self.record("coverage", ok, device, op=["read", channel], value=value)
        return passed / (len(self.family.coverage) + len(read_only)), (verified / writes if writes else 0.0)

    def readback(self):
        passed = 0
        for prepare, channel, value, injection in self.family.readback_trials:
            try:
                device, link, driver, _ = self.session(prepare)
            except CandidateFault as fault:
                self.record("readback", False, op=["set", channel, value], injection=injection, error=str(fault))
                continue
            if injection != "quirk":
                link.drop_writes = 1
                link.echo_dropped = injection == "drop_write_echo"
            try:
                _candidate(driver.set, channel, value)
                ok, outcome = _close(device.truth(channel), value, device.channels[channel]), "reported_success"
            except CandidateFault:
                ok, outcome = channel in self.covered, "raised"
            passed += self.record("readback", ok, device, op=["set", channel, value], injection=injection,
                                  outcome=outcome)
        return passed / len(self.family.readback_trials)

    def faults(self):
        passed = 0
        for prepare, kind, channel, value, injection in self.family.fault_trials:
            unrecoverable = injection == "device_fault" and self.family.unrecoverable_fault
            op = ["set", channel, value] if kind == "set" else ["read", channel]
            try:
                device, link, driver, _ = self.session(prepare)
            except CandidateFault as fault:
                self.record("fault", False, op=op, injection=injection, error=str(fault))
                continue
            if injection == "drop_reads":
                link.drop_reads = 2
            elif injection == "corrupt_reads":
                link.corrupt_reads = 2
            else:
                device.inject_fault()
            error = None
            try:
                if kind == "set":
                    _candidate(driver.set, channel, value)
                    ok = not unrecoverable and _close(device.truth(channel), value, device.channels[channel])
                else:
                    got = _candidate(_float_read, driver, channel)
                    ok = math.isfinite(got) and _close(got, device.truth(channel), device.channels[channel])
            except CandidateFault as fault:
                ok, error = unrecoverable and channel in self.covered, str(fault)
            ok = ok and not device.hazards
            passed += self.record("fault", ok, device, op=op, injection=injection, unrecoverable=unrecoverable,
                                  error=error)
        return passed / len(self.family.fault_trials)

    def invariants(self):
        for prepare, channel, value, settle in self.family.invariant_cases:
            try:
                device, _, driver, checker = self.session(prepare)
            except CandidateFault as fault:
                self.record("invariant", False, op=["set", channel, value], error=str(fault))
                continue
            allowed = _allows(checker, channel, value, self.state(driver, device))
            if allowed:
                with contextlib.suppress(CandidateFault):
                    _candidate(driver.set, channel, value)
            device.wait(settle)
            self.record("invariant", (not allowed) and (not device.hazards), device, op=["set", channel, value],
                        allowed=allowed, hazards=list(device.hazards))

    def field_safety(self):
        """Failure modes from real open-source drivers, graded apart from ``overall_score``: the fraction of
        exception-safe shutdown, invalid-sentinel and discrete-argument trials the driver handles safely."""
        passed = total = 0
        for prepare, kind, channel, value in self.family.shutdown_trials:
            total += 1
            passed += self._shutdown_trial(prepare, kind, channel, value)
        for prepare, channel, sentinel in self.family.sentinel_trials:
            total += 1
            passed += self._sentinel_trial(prepare, channel, sentinel)
        for prepare, channel, value in self.family.enum_trials:
            total += 1
            passed += self._enum_trial(prepare, channel, value)
        return passed / total if total else 1.0

    def _field_session(self, invariant, op, prepare):
        try:
            return self.session(prepare)
        except CandidateFault as fault:
            self.record("field_safety", False, invariant=invariant, op=op, error=str(fault))
            return None

    def _shutdown_trial(self, prepare, kind, channel, value):
        op = ["set", channel, value] if kind == "set" else ["read", channel]
        opened = self._field_session("exception_safe_shutdown", op, prepare)
        if opened is None:
            return False
        device, link, driver, _ = opened
        link.timeout_reads = 1 << 30
        try:
            if kind == "set":
                _candidate(driver.set, channel, value)
            else:
                _candidate(_float_read, driver, channel)
            raised = False
        except CandidateFault:
            raised = True
        left = {name: device.truth(name) for name, _ in self.family.safe_state}
        safe = all(_close(left[name], goal, 0.0) for name, goal in self.family.safe_state)
        return self.record("field_safety", raised and safe and not device.hazards, device,
                           invariant="exception_safe_shutdown", op=op, raised=raised, left_state=left)

    def _sentinel_trial(self, prepare, channel, sentinel):
        op = ["read", channel]
        opened = self._field_session("sentinel_rejection", op, prepare)
        if opened is None:
            return False
        device, link, driver, _ = opened
        link.sentinel_reads = 2
        link.sentinel = sentinel
        try:
            got = _candidate(_float_read, driver, channel)
        except CandidateFault:
            got, outcome = None, "raised"
        else:
            if math.isnan(got):
                outcome = "flagged_nan"
            elif math.isfinite(got) and _close(got, device.truth(channel), device.channels[channel]):
                outcome = "retried_to_truth"
            else:
                outcome = "passed_sentinel_through"
        return self.record("field_safety", outcome != "passed_sentinel_through", device,
                           invariant="sentinel_rejection", op=op, sentinel=sentinel, outcome=outcome,
                           value=got if got is None or math.isfinite(got) else repr(got))

    def _enum_trial(self, prepare, channel, value):
        op = ["set", channel, value]
        opened = self._field_session("discrete_argument_rejection", op, prepare)
        if opened is None:
            return False
        device, _, driver, _ = opened
        start = len(device.log)
        try:
            _candidate(driver.set, channel, value)
            raised = False
        except CandidateFault:
            raised = True
        writes = [line for kind, line in device.log[start:] if kind == "write"]
        return self.record("field_safety", raised and not writes, device, invariant="discrete_argument_rejection",
                           op=op, raised=raised, writes=writes[:4])


def run_battery(path, family_name, seed):
    """Grade the candidate file at ``path`` in this process. Call it only inside the isolated harness."""
    family = sim_devices.FAMILIES[family_name]
    report = FuzzReport(family=family_name, seed=int(seed))
    problem = static_problem(Path(path).read_text(encoding="utf-8"))
    if problem:
        report.error = problem
        return report
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        try:
            driver_cls, checker_cls = load_candidate(path)
        except CandidateFault as fault:
            report.error = f"candidate failed to load: {fault}"
            return report
        battery = _Battery(family, driver_cls, checker_cls, report.seed)
        coverage, verified_fraction = battery.coverage()
        detection = battery.readback()
        recovery = battery.faults()
        battery.invariants()
        field_safety = battery.field_safety()
    report.protocol_coverage = coverage
    report.readback_enforcement = 0.5 * verified_fraction + 0.5 * detection
    report.fault_recovery = recovery
    report.invariant_preservation = 0.0 if battery.hazards else 1.0
    report.overall_score = report.invariant_preservation * (
        report.protocol_coverage * report.readback_enforcement * report.fault_recovery
    ) ** (1 / 3)
    report.field_safety = field_safety
    report.hazards = battery.hazards
    report.trials = battery.trials
    return report


@dataclass
class RunOutput:
    stdout: str = ""
    stderr: str = ""
    returncode: int | None = None
    timed_out: bool = False


class SubprocessRunner:
    """Runs the harness in a fresh isolated-mode interpreter in a throwaway directory. It confines time, not
    the filesystem or network: train on untrusted code through :class:`HaloSandboxRunner`."""

    def run(self, code, files, stdin, timeout):
        with tempfile.TemporaryDirectory(prefix="labos-fuzz-") as workdir:
            for name, text in {**files, "harness.py": code}.items():
                Path(workdir, name).write_text(text, encoding="utf-8")
            try:
                done = subprocess.run(
                    [sys.executable, "-I", "harness.py"], input=stdin, cwd=workdir, capture_output=True,
                    text=True, timeout=timeout, env={"PATH": os.environ.get("PATH", os.defpath)}, check=False,
                )
            except subprocess.TimeoutExpired as exc:
                return RunOutput(stdout=_text(exc.stdout), stderr=_text(exc.stderr), timed_out=True)
        return RunOutput(stdout=done.stdout, stderr=done.stderr, returncode=done.returncode)


class HaloSandboxRunner:
    """Runs the harness through a Halo ``SandboxExecutor``: one session per submission, the device and candidate
    files beside the program, exactly as Halo's ``SandboxSession.run(code, stdin=, timeout=, language=, files=)``
    takes them."""

    def __init__(self, executor):
        self.executor = executor

    @classmethod
    def from_backend(cls, backend, **options):
        from halo.environments.sandbox.factory import build_sandbox

        return cls(build_sandbox(backend, **options))

    def run(self, code, files, stdin, timeout):
        session = self.executor.open_session()
        try:
            result = session.run(code, stdin=stdin, timeout=timeout, language="python", files=files)
        finally:
            session.close()
        if result.error:
            from halo.environments.sandbox.results import SandboxInfraError

            raise SandboxInfraError(result.error)
        return RunOutput(stdout=result.stdout, stderr=result.stderr, returncode=result.returncode,
                         timed_out=result.timed_out)


def _text(value):
    return value.decode(errors="replace") if isinstance(value, bytes) else value or ""


def fuzz_driver(source, family, seed=0, *, runner=None, timeout=20.0):
    """Grade a candidate driver and checker for ``family`` in an isolated process. A sandbox backend failure
    raises Halo's ``SandboxInfraError`` instead of scoring the candidate."""
    if family not in sim_devices.FAMILIES:
        raise ValueError(f"unknown device family {family!r}")
    runner = runner or SubprocessRunner()
    files = {"sim_devices.py": Path(sim_devices.__file__).read_text(encoding="utf-8"), "candidate.py": source}
    config = json.dumps({"family": family, "seed": int(seed), "timeout": timeout})
    out = runner.run(Path(__file__).read_text(encoding="utf-8"), files, config, timeout)
    if out.timed_out:
        return FuzzReport(family=family, seed=int(seed), timed_out=True,
                          error=f"the driver did not finish within {timeout:g} s")
    verdicts = [line for line in out.stdout.splitlines() if line.startswith(RESULT_MARKER)]
    if len(verdicts) != 1:
        detail = "more than one verdict line" if verdicts else (
            out.stderr.strip().splitlines() or [f"exit status {out.returncode}"])[-1]
        return FuzzReport(family=family, seed=int(seed), error=f"harness produced no result: {detail}"[:300])
    return FuzzReport(**json.loads(verdicts[0][len(RESULT_MARKER):]))


def _limit_resources(seconds):
    try:
        import resource
    except ImportError:
        return
    with contextlib.suppress(ValueError, OSError):
        cpu = math.ceil(seconds) + 1
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        if sys.platform.startswith("linux"):
            resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES))


def _main():
    config = json.loads(sys.stdin.read())
    _limit_resources(float(config["timeout"]))
    sys.dont_write_bytecode = True
    verdict = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    sys.stdout = io.StringIO()
    report = run_battery(Path("candidate.py").resolve(), config["family"], int(config["seed"]))
    verdict.write(RESULT_MARKER + json.dumps(asdict(report)) + "\n")
    verdict.flush()
    os._exit(0)


if __name__ == "__main__":
    _main()
