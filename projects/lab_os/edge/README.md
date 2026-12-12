# Lab OS edge sidecar

**Simulated demo.** Lab OS sends TCP bytes to the vendor-inspired temperature controller and balance simulators. All instruments, data and replays are simulated. No real hardware was used. The recording does not validate a physical instrument, Raspberry Pi or hosted model. PySerial provides a path to local serial hardware, and PyVISA-py provides a path to ASCII TCPIP VISA hardware. Swapping the endpoint and a reviewed instrument profile does not change the controller or the gate, and does not make the simulated command sets hardware-compatible.

For a separate loopback-only demo of simulated instruments with SiLA 2, SCPI/VISA, OPC UA, Modbus TCP and SECS/GEM, see the [Lab OS protocol connectors](../../lab_os_halo/connectors/README.md). Those endpoints are not used by this sidecar.

## Run from `projects/lab_os`

```sh
python3 -m venv .venv-edge
. .venv-edge/bin/activate
python -m pip install -r edge/requirements-dev.txt
export PYTHONPATH=src
python -m edge.demo                         # Simulated SCPI controller over TCP
python -m edge.demo --sim balance           # Simulated SICS-style balance over TCP
python -m edge.demo --sim temp_controller --json
python -m pytest -q edge/tests
python -m ruff check edge
python -m edge.record /path/to/edge-sidecar.gif
```

The scripted demo reads a channel, refuses an out-of-range setpoint without sending it, sends one allowed setpoint, reads back twice, refuses a too-fast follow-on write and reads the final setpoint. The renderer stages the exact live stdout for legibility and saves it alongside the GIF. It is silent. Use `--json` for timestamped results and instrument fault/refusal codes. A simulated setpoint read-back is not evidence that a physical process reached the target.

### Optional model

```sh
# Run this on the Pi or developer machine; serve the model elsewhere if needed.
python -m edge.demo --sim temp_controller \
  --endpoint http://127.0.0.1:11434/v1 --model YOUR_OLLAMA_TOOL_MODEL \
  --task 'Read temperature, propose a 12 K setpoint, and report only verified changes.'
```

Any endpoint that supports OpenAI Chat Completions function tools and single proposals can be used. For [Ollama](https://docs.ollama.com/api/openai-compatibility), choose a tool-capable model. For [vLLM](https://docs.vllm.ai/en/stable/features/tool_calling/), configure auto tool calling and the chat template/parser for the served model. Outside loopback, use HTTPS; for local serving on another machine, use a lab-approved SSH port forward or authenticated HTTPS endpoint. Use `LAB_OS_MODEL_API_KEY` from a private environment only for HTTPS, not on the command line or in a committed file. With plain HTTP loopback the key must be unset. The sidecar sends the task, allowed tool schemas and structured results to the selected endpoint; use local serving during the pilot unless data egress is separately approved. It discards model prose and does not send raw instrument replies or identity. Model and scripted actions both use the same gate. Runs stop on link fault, model error, or after at most ten model requests, without silently switching to the scripted policy.

## Safety gate and device profiles

- An operator specifies the serial port or TCPIP `INSTR`/`SOCKET` resource, exact identity response, and a local TOML profile. The sidecar checks identity before any tool actions. Profiles are trusted configuration, not model output. The shipped simulated profiles are not permitted on live CLI runs.
- Models have no passthrough, shell, reset, address selection or arbitrary SCPI tool. By default, real runs expose only read tools. A supervised run with `--approve-set CHANNEL VALUE` authorizes at most one exact proposal for two minutes, and only on a writable channel with an audited policy. With no model, the scripted policy reads all channels, then proposes that approved value. Do not put arming or model keys in the systemd unit.
- The gate uses Lab OS `ToolSpec`, `ActionResult` and `SafetyViolation`. A proposed write must pass absolute bounds, fresh prerequisite reads, a fresh in-bounds baseline, a maximum delta, a rate limit, and the session budget. No write is sent when the value is already within tolerance. Each actual write is sent once and verified by two subsequent instrument queries. Malformed/missing data, missing acknowledgement or unconfirmed read-back stops the session: the hardware state may be unknown. No automatic retry, reset, rollback or restart. Use the local instrument controls and the lab's stop procedure.
- Write `query` and `identity_query` as exact read-only ASCII commands. `reply` is a full-line regex with a named `value` group; apply `scale` and `offset` to normalize wire units. Define a write only if the device owner verifies `[channels.NAME.set]`: one `{value}` substitution in `command`, approved `low`/`high`, `max_delta`, `tolerance`, `settle_s`, and any `requires` ranges on other channels. An optional `ack` regex consumes one write response for devices that reply; absent `ack`, the write must return no bytes. Specify the exact line `terminator` and, if verified for the instrument, a `sync_query`/`sync_reply` barrier to prevent stale reads. Check that the instrument accepts plain ASCII numeric formats, never sends unsolicited lines, and has a safe read timeout. The current serial driver supports one or two stop bits, configured parity and no flow control. Do not use it for devices that require hardware flow control, binary packets or external safety interlock logic.
- This is not a certified interlock, deterministic real-time controller, watchdog or emergency stop. A verified register can be stale or different from the physical quantity unless the hardware-specific read path is independently checked. Another controller can race the gate. Use a dedicated connection, exclusive physical supervision and independent hardware limits.

**Vendor-manual candidates, exercised only in simulation.** `lake_shore_336.toml` uses CRLF and guards heater 1 on input A: 70 to 90 K, at most 2 K per setpoint change, off or low heater range, and an enabled 0.1 to 1 K/min setpoint ramp. The ramp does not bound the measured sample's rate of change.

`keithley_2400.toml` uses RS-232 with CR termination and no flow control. Voltage (±1 V) and compliance (1 µA to 1 mA) may only be changed with the output off. A separate approval for `output 1` verifies fixed voltage sourcing, live compliance and one-shot `CURR,STAT` acquisition settings before enabling; it checks output read-back twice, takes one `:READ?`, and sends `:OUTP OFF`. After identity matches, the same fixed OFF command is sent on refusal and at close, even without write approval. Sending OFF does not confirm output state or isolate the terminals. These profiles do not authorize pilot writes or replace independent hardware limits and a local stop procedure.

## Raspberry Pi 5 gateway (arm64)

Use Raspberry Pi OS 64-bit (`uname -m` should report `aarch64`), Python 3.12+, a rated power supply and a lab-approved isolated USB-serial adapter with the correct electrical standard and pinout. The Pi runs the transport and gate, not the 26B model. This deployment does not run or validate Gemma 4 26B-A4B on a Pi; inference belongs on a laptop, GPU host or approved cloud endpoint.

Place this checkout in `/opt/lab-os`, owned by the administrator and readable by the service account. Create the unprivileged account and install dependencies and the **read-only** service:

```sh
sudo useradd --system --no-create-home --shell /usr/sbin/nologin lab-os-edge
sudo python3 -m venv /opt/lab-os/.venv
sudo /opt/lab-os/.venv/bin/python -m pip install -r /opt/lab-os/edge/requirements.txt
sudo install -d -m 0755 /etc/lab-os-edge
sudo install -m 0644 /opt/lab-os/edge/mt_sics_readonly.toml /etc/lab-os-edge/readonly.toml
sudo install -m 0644 /opt/lab-os/edge/lab-os-edge.service /etc/systemd/system/
sudoedit /etc/lab-os-edge/instrument.env
```

Enter the real `/dev/serial/by-id/...` port, baud rate and framing agreed with the lab. `LAB_OS_IDENTITY` is the exact stable identity reply, not the device model label. Example syntax (replace both sample values, and confirm settings rather than assuming the defaults):

```ini
LAB_OS_PORT=/dev/serial/by-id/REPLACE_WITH_REVIEWED_DEVICE
LAB_OS_BAUD=9600
LAB_OS_FRAMING=8N1
LAB_OS_IDENTITY='I4 A "REPLACE_WITH_REVIEWED_SERIAL"'
```

```sh
sudo chmod 0600 /etc/lab-os-edge/instrument.env
sudo systemctl daemon-reload
sudo systemctl start lab-os-edge.service
sudo journalctl -u lab-os-edge.service -n 30 --no-pager
```

The unit is manually started, runs once in read-only mode, and does not retry. For TCP, use a reviewed profile and `--visa 'TCPIP0::BENCH_HOST::PORT::SOCKET'` in place of serial options; the installed service is specifically the serial example. The candidate MT-SICS profile uses `I4` (identity) and `S` (stable net weight in grams) per the [vendor reference manual, pp. 6-7, 56, 170](https://www.mt.com/dam/product_organizations/laboratory_weighing/WEIGHING_SOLUTIONS/PRODUCTS/MT-SICS/MANUALS/en/Excellence-SICS-BA-en-11780711D.pdf). Check actual firmware, units, stable time, transport configuration and identity with an operator. If the initial pilot is balance-only, the shipped real-hardware profile intentionally cannot write.

## Prior art and reuse decision

| Checked | What it already covers | Choice for this sidecar |
|---|---|---|
| [PyVISA-sim](https://pyvisa.readthedocs.io/projects/pyvisa-sim/en/latest/) | In-process VISA backend, including YAML-defined simulations | Reuse the Lab OS stateful simulators and run PyVISA over a real socket instead of substituting an `@sim` backend. |
| [PyMeasure](https://pymeasure.readthedocs.io/en/latest/) | Instrument classes, adapters and measurement procedures | Use a matching PyMeasure driver in an established setup; neither simulated instrument needs a second driver/package here. |
| [InstrumentKit](https://github.com/instrumentkit/InstrumentKit) | Driver catalogue, serial/network/VISA abstractions | Reuse its existing drivers when a real model requires them. For these line protocols, pySerial/PyVISA and a reviewed profile suffice. |
| [Bluesky](https://blueskyproject.io/bluesky/) / [Ophyd](https://blueskyproject.io/ophyd/) | Experiment orchestration/data and high-level device operations | Keep the sidecar to single-device actions; use Bluesky/Ophyd where the lab already uses them for multi-device runs. |
| [SiLA 2](https://sila-standard.com/standards/) | Interoperable feature commands and properties over gRPC | Use a native SiLA device or gateway when present; no replacement discovery or gRPC stack here. |
| [LADS OPC UA](https://reference.opcfoundation.org/specs/OPC-30500-1/1) | Vendor-independent OPC UA information model for analytical/lab equipment | Use a native UA layer when deployed; this demo covers direct legacy serial/TCP. |

The small new layer is model proposal validation, operator authorization, hardware-facing read-back and refusal audit. It does not replace the transport, simulator or lab orchestration libraries.
