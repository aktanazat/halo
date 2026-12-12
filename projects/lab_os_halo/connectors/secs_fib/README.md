# FIB-SEM over SECS/GEM

All instruments, data and replays are simulated. No real hardware was used.

The secsgem host opens HSMS on loopback and subscribes to command-completion reports from one simulated equipment process. This is a fixture for the messages below, not a claim of GEM compliance or compatibility with a vendor tool. Run it as a module or from a Python script with a module-entry guard so the equipment subprocess can start.

| Message | Simulated endpoint interface |
|---|---|
| S1F13 / S1F14 | Both peers may request communication at selection. An accepted acknowledgement arriving after a peer has entered the communicating state completes its pending exchange without another reply. |
| S2F41 / S2F42 | `START_SESSION` takes `SEED`, `DIFFICULTY` and `FAULTS`. Each simulator tool is its own remote command with separately named parameters. Acknowledgement 4 indicates later completion. |
| S6F11 / S6F12 | Collection event 5001 reports completion. Data variable 4001 holds the canonical result, including simulator refusals, or `ERROR ` followed by a JSON string when the command cannot run. Data variable 4002 counts commands that returned a result. |
| S1F3 / S1F4 | Status variable 2001 carries the canonical snapshot. Status variables beginning at 2100 carry individual telemetry values; S1F11 provides their names. |

The secsgem command-parameter type accepts integers, Booleans, strings and binary, but not a floating-point item. Double-valued command parameters therefore carry their shortest round-trip decimal text; telemetry uses native F8. Only one session issues commands, with one command in flight. Disconnecting or leaving the context closes the host and stops the isolated equipment process.

The equipment process binds an ephemeral loopback listener, publishes its port, and closes the listener after accepting one host. The accepted stream uses secsgem's TCP receiver and HSMS/GEM handlers; no passive listener is left to shut down when the session ends.
