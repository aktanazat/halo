# Liquid handler over Modbus TCP

All instruments, data and replays are simulated. No real hardware was used.

`open_session("liquid_handler")` runs a pymodbus 3.8.6 server and client on an ephemeral `127.0.0.1` port. All addresses below are zero based, in decimal, for unit 1. Bytes within a word and words within a value are big endian. This is a single-writer mailbox; other connections can monitor it.

| Table and address | Type | Meaning |
| --- | --- | --- |
| Holding 0 | UINT16 | Staged command code. |
| Holding 1 | UINT16 | Status: 0 idle, 1 busy, 2 done, 3 error. |
| Holding 2-3 | UINT32 | Sequence counter, incremented on every completion. |
| Holding 4-5 | Two UINT16 | Result byte length, latest snapshot byte length. |
| Holding 6, 7-8, 9 | UINT16, UINT32, UINT16 | Simulator result Ok, Step, Done. Ok and Done are 0 or 1. |
| Holding 10 | UINT16 | Completed command code. |
| Holding 16-18 | Three UINT16 | Reset chunk byte length, difficulty (1 easy, 2 standard, 3 adversarial), continuation flag (0 starts a transfer; 1 appends). |
| Holding 32-2079 | Packed bytes | Reset transfer window, up to 4096 bytes per chunk. Concatenated chunks contain the hexadecimal seed, a line feed, and optional fault JSON. No fault text selects the simulator's seeded faults; `[]` disables them. |
| Holding 4096-20479 | Packed bytes | Canonical briefing, ActionResult, or command error string, depending on command and status. |
| Holding 20480-24575 | Packed bytes | Canonical snapshot, refreshed at completion. |
| Input 0-1, 2-5, 6-9 | UINT32, FLOAT64, FLOAT64 | Simulator step, budget remaining, and held volume in uL (0 if no tip). |
| Input 10-33 | Six FLOAT64 | Well volumes in uL, ordered A1, A2, A3, B1, B2, B3. |
| Input 34-36 | Three UINT16 | Clean p20 tips, clean p300 tips, attached pipette (0 none, 1 p20, 2 p300). |
| Discrete inputs 0-3 | Bits | Tip present, episode done, irreversible damage, pending deck readback. |
| Coil 0 | Bit | Execute on a rising edge. Write false after completion to acknowledge and return to idle. |

| Command | Tool | Holding arguments, in order |
| --- | --- | --- |
| 1 | Start session | Reset block above. |
| 2 | Append reset chunk | Same reset block. Stores an intermediate chunk without changing simulator state. |
| 16 | `lh_read_deck` | None. |
| 17 | `lh_pick_up_tip` | 2576: pipette (1 p20, 2 p300). |
| 18 | `lh_drop_tip` | None. |
| 19 | `lh_aspirate` | 2608: source well (1-6 in input-table order), volume. |
| 20 | `lh_dispense` | 2624: destination well (1 B1, 2 B2, 3 B3), volume. |
| 21 | `lh_mix` | 2640: destination well, volume, cycles (INT64). |
| 22 | `lh_inspect_output` | None. |
| 23 | `lh_service` | 2672: mode (1 diagnose, 2 home deck, 3 calibrate tip sensor). |
| 24 | `emergency_stop` | None. |

Each enum takes one UINT16. Unrecognized enum text maps to 0 and is refused by the simulator. Volume takes one tag plus four words: tag 0 carries a FLOAT64, tag 1 an INT64, preserving the numeric representation used by the simulator. Tool arguments do not contain nullable fields in this simulator.

Stage arguments and the command using FC06 or FC16, then set coil 0 with FC05. Poll the status and sequence with FC03. While busy, argument and coil writes are rejected; live reads show the last completed state. A simulator refusal completes with status 2 and Ok=0; status 3 denotes a mailbox error. Read the two-byte-per-word result or snapshot in FC03 pages of at most 125 registers and trim each assembled payload to its advertised byte length. A trailing padding byte is not part of the payload.

The Python client's `read_live()` checks the completion sequence before and after its FC04 and FC02 reads. If the sequence changes, it raises rather than returning fields from different completed states.

Write each reset chunk in FC16 pages of at most 123 registers. For a multi-chunk reset, acknowledge each intermediate command 2 before reusing the window. Command 1 appends the final chunk and calls the simulator. It also handles a one-chunk reset with continuation set to 0.

Run `python -m connectors.modbus_lh.demo` for a replay that prepares and inspects two dye mixes. `test_modbus_lh.py` checks byte equivalence, typed readback and an independent reader observing a busy command and its completion.
