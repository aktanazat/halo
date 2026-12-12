# Simulated potentiostat and PPMS over SCPI

All instruments, data and replays are simulated. No real hardware was used.

`open_session("potentiostat")` and `open_session("ppms")` start an ephemeral listener on
`127.0.0.1` and use PyVISA's `@py` backend with a TCPIP `SOCKET` resource. The Lab OS headers
are styled after SCPI (Keithley-style trees and Lake Shore / Quantum Design-style mnemonics),
not vendor command sets. The simulated identity is returned by `*IDN?`.

- **Potentiostat:** `:INIT:OCP`, `:INIT:EIS`, and `:INIT:CV` trigger acquisitions. Set up a
  sweep with `:SOUR:VOLT:STAR -0.2`, `:SOUR:VOLT:STOP 0.35`, `:SOUR:VOLT:SLEW 0.1`, then
  `:SOUR:VOLT:WIND:APPL`. `:INIT:CELL` is the simulator's status/readback tool;
  `:SENS:VOLT:OCP?` only observes the last measured OCP.
- **PPMS:** `SETP 16.0`, `FIELD:RAMP 3.0,0.019`, and `XPORT:MEAS` are tool commands.
  `TELE:READ` is the simulator's status/readback tool; `KRDG? A` and `KRDG? B` observe
  chamber and sample temperature. `PSW:CURR NULL` stages an absent supply current.

The session extension stages `:SYST:SESS:SEED`, `:SYST:SESS:DIFF`, and `:SYST:SESS:FAUL`
(quoted fault-list JSON or `NULL`), then executes `:SYST:SESS:INIT`. `*RST` only clears staged
interface settings and the result buffer. `:SYST:SESS:BRIEF?`, `:SYST:SNAP?`, and
`:SYST:TOOL:LIST?` return JSON in IEEE definite-length blocks. `:FETC` and `LAST` expose
`RES?`, `OK?`, `STEP?`, `DONE?`, `BUDG?`, `SCAL? "key"`, and `ARR? "key"`.
`RES?` returns the canonical action result in an IEEE block; `ARR?` uses big-endian binary64.
Results are fetched separately from other queries. A refused simulator action adds `-221`
to `:SYST:ERR?` and still produces its result. Bad queries add an error and return no reply.

Messages end in a newline. Header forms are case-insensitive, with each mnemonic in its short
or long form. Units separated by `;` start from the root, not the prior unit's path. Floats
use shortest round-trip decimal text. Strings use quotes with doubled embedded quotes;
`HEX_` followed by UTF-8 hex preserves non-ASCII and control characters on the ASCII stream.

Leaving the session closes the listener and waits for the connection threads to exit.

Run `python -m connectors.scpi.demo` for an ASCII trace of the simulated CV acquisition.
The dynamic tests compare full simulator transcripts byte for byte with the direct path.
The static `identity_sim.yaml` fixture uses `@sim` to test only the identity and error-queue
client helpers on a second backend, not the dynamic simulator.
