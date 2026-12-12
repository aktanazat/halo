# Lab OS protocol connectors

All instruments, data and replays are simulated. No real hardware was used.

The same Lab OS tool call can travel through a real protocol stack or go straight to the simulator. The wire path starts a local endpoint, translates tool arguments into that protocol's own commands, methods or registers, and decodes the result into a Lab OS `ActionResult`. Neither path changes the simulator. These are lab-specific simulated interfaces, not vendor drivers or production control endpoints. All listeners bind to loopback; there is no discovery or access to live instruments.

| Simulated instrument | Protocol path | Open-source library |
|---|---|---|
| HPLC | SiLA 2 features, commands and properties over gRPC | `sila2` (MIT) |
| Potentiostat and PPMS | SCPI commands and IEEE 488.2 result blocks over TCP | `PyVISA`, `PyVISA-py` (MIT) |
| CSTR | OPC UA methods and telemetry nodes | `asyncua` (LGPL-3.0-or-later) |
| Liquid handler | Modbus TCP registers and coils | `pymodbus` (BSD-3-Clause) |
| FIB-SEM | SECS-II commands, reports and status over HSMS | `secsgem` (LGPL-2.1-or-later) |

## Run locally

From `projects/lab_os_halo`, in a separate Python 3.12 environment:

```sh
python -m pip install -e ../lab_os
python -m pip install -r connectors/requirements-connectors.txt pytest
python -m pytest -q connectors/tests
python -m connectors.equivalence
python -m connectors.equivalence --domain hplc --json
```

After installation, the tests and replays run offline on CPU. Tests that require an absent optional library report a skip. The core Lab OS package does not install these libraries.
The CLI reports missing backends as skips; it exits with code 2 if none run or a requested `--domain` cannot run.

Resetting an active session replaces the simulator only after the new reset succeeds. A rejected reset leaves the current episode and its scheduled faults intact.

The equivalence command runs each recorded sequence through both paths using the same tool-schema defaults. It compares canonical JSON bytes for the briefing, each result and each public state snapshot. Its SHA-256 digests cover those ordered records, not packet captures or wall-clock timing. Equal bytes show that the connector preserved the recorded simulator behavior, including simulator refusals. They do not show agreement with physical hardware. Malformed requests that cannot be represented on the typed wire and submission scoring are outside this replay check.

For separate checks against Cantera, plate theory, finite differences and `impedance.py`, see the [validation results](VALIDATION.md).
