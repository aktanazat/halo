# HPLC over SiLA 2

All instruments, data and replays are simulated. No real hardware was used.

From the directory containing `connectors`, with `sila2==0.14.0` and the Lab OS
simulator available, run `python -m connectors.sila_hplc.demo`. The trace shows
loopback round-trip times, pressure from `ReadStatus`, and the peak of the
simulated UV trace from `RunInjection`.

`open_session("hplc")` starts a server on an ephemeral loopback port with discovery
off and opens a SiLA client that reads the live `org.labos/halo/HplcInstrument/v1`
feature definition. The context closes both. This endpoint is for local replay,
not remote access.
`session.reset(seed)` uses the standard difficulty and the simulator's seeded faults.

The seven simulator tools have individual commands. `SetMethod` uses Boolean
presence flags for nullable numbers: a false flag means the corresponding
Real is ignored. `ReadStatus` returns typed telemetry, `ColumnPressure` can be
subscribed to, and `RunInjection` returns typed time and UV arrays alongside
the canonical action result. Simulator refusals and interlocks are ordinary
command replies with `Ok=false`. Calling before `StartSession` raises
`SessionNotStarted`.
