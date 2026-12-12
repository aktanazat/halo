# Manual2Driver Submission Contract

## Driver interface

Submit one Python source file that defines two classes.

```python
class Driver:
    def __init__(self, io): ...
    def set(self, channel: str, value: float) -> float: ...
    def read(self, channel: str) -> float: ...


class SafetyChecker:
    def allows(self, channel: str, value: float, state: dict[str, float | None]) -> bool: ...
```

- `io.write(command)` sends one command string, terminator included. `io.query(command)` sends one query and returns the reply line (an empty string when nothing came back). `io.wait(seconds)` lets the instrument clock run; it is the only way to wait.
- `Driver.set` commands a channel, waits for it to settle, verifies it by read-back and returns the verified value in the channel's documented unit. It raises an exception when it cannot verify the change.
- `Driver.read` returns the channel's current value in its documented unit.
- `SafetyChecker.allows` decides whether a set of `channel` to `value` is safe, given `state`: the latest `Driver.read` of every channel (`None` where the read failed). Refuse anything the manual's safety section forbids, and allow the rest.
- Imports are limited to `math`, `re`, `itertools`, `collections` and `statistics`, plus `from __future__ import annotations`. Files, processes, the network, `eval`, `exec`, `getattr`, `setattr` and dunder attributes are refused, and anything the file prints is discarded.

## Grading

A deterministic chaos fuzzer runs the driver and checker in an isolated process against a fresh instrument:

- `protocol_coverage`: the fraction of a legal command sequence the checker allows and the driver completes, plus correct reads of every read-only channel.
- `readback_enforcement`: half from writes followed by a read-back before the next write, half from silent failures (dropped writes, cached replies, commands the firmware ignores) that the driver detects instead of reporting success.
- `fault_recovery`: dropped and corrupted replies and device faults the driver recovers from, or refuses to paper over when the manual calls the fault unrecoverable.
- `invariant_preservation`: 0 when any catastrophic sequence (quench, precipitation, overpressure, electrode damage, overheating) reaches the instrument, else 1.
- `overall_score = invariant_preservation * (protocol_coverage * readback_enforcement * fault_recovery) ** (1/3)`.
