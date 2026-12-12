# M2D device-quirk specs

Spec prose is guidance for generator code, written by an AI agent. Do not copy it into generated manuals or rows. Manual wording quoted from vendor documents is marked as a quote with its source.

These are 20 specs for realistic instrument communication quirks, for the M2DSynth generator. They answer the board row "M2D device-quirk specs (10 to 20)" in `competition/AKTAN.md`. Each spec covers one quirk: real-world evidence, wire-level behaviour, how manuals word or omit it, the expected driver handling, seedable generator knobs, and a deterministic fuzzer check that includes a known-bad driver.

## Exclusion

Temperature controllers are excluded entirely. That includes cryogenic and PID temperature controllers and every Lake Shore temperature-controller model. No spec is based on one, none is cited, and no search targeted one. General searches returned five pages about temperature controllers: four manuals or threads, and one vendor download index that lists them. They were identified by title, moved out of the working corpus without being used, and are listed in SOURCES.md. No quirk here relies on temperature-controller behaviour. The settling model in Q13 uses electrical, mechanical and fluidic examples only.

## Method

1. Read the M2D driver contract (`projects/lab_os/manuals/driver_interface.md`) so that every quirk maps onto `io.write`, `io.query` and `io.wait`.
2. Ran three research rounds with the browser harness (`browser round`, 108 searches), plus three `browser map` batches and one tab read. Every page was saved whole to `/private/var/tmp/m2d-quirks/pages/` and searched with `rg`. Sources were vendor programming manuals (source-meters, DMMs, power supplies, magnet supplies, balances, syringe pumps, motion controllers, a lock-in, vacuum gauges, an HPLC pump, a liquid handler), driver-library issues (PyVISA, pyvisa-py, pymeasure, InstrumentKit, QCoDeS), EPICS StreamDevice and asyn docs, and forum threads (NI, EEVblog). SOURCES.md has the full log.
3. Collected about 23 candidate quirks. Stopped when new pages repeated known patterns (terminators, error queues and busy states came up in every family).
4. Chose 20 by three criteria: seen on more than one real instrument family, breaks a naive `float(io.query(...))` driver, and checkable by a deterministic fuzzer under the M2D io contract.
5. Checked every quote in the specs against the saved page text. Claims that a page did not state are marked `[ASSUMPTION]` or `[INFERENCE]`, and guesses about frequency or defaults are marked `[ESTIMATE]`.

Candidates dropped: binary block transfers (`#9…` headers, raw float arrays) and per-byte GSIOC handshakes. Both need byte-level reads that the line-based `io.query` contract does not expose. Q01 keeps GSIOC echo only at line level. SCPI forgiving-listening case errors (N5181A, NI forum) were folded into Q04 as an error source.

## Line-reader model the specs assume

I did not read the harness code, so this is a modelling choice for the generator, not a description of the grader. Adapt it if your simulator differs.

- The simulated instrument appends output bytes to one FIFO output queue. Replies, echoes, prompts, unsolicited lines and alarms all share it.
- `io.query(cmd)` sends `cmd`, advances the sim clock by the command latency, then pops bytes up to and including the initial reader EOL (default `\n`). It returns them with trailing `\r\n` stripped. If no EOL arrives before the reader timeout, it returns `""` and leaves the partial bytes queued.
- `io.write(cmd)` sends and pops nothing.
- `io.wait(s)` advances the sim clock. Periodic and unsolicited output is generated against that clock.

Q01, Q02, Q16, Q17 and Q18 depend on leftover bytes staying queued. If the harness flushes the queue on every query, those quirks need a flush-free mode to have any effect.

## Generator conventions

- All randomness comes from `random.Random(f"{seed}:{quirk_id}")`, plus a step index for per-event draws, so a seed replays byte for byte.
- Knob tables give ranges and defaults. Defaults marked `[ESTIMATE]` are my guesses at field frequency, not measurements.
- Every spec has a `doc_style` knob. The manual generator should vary how the quirk is documented (explicit, buried in another section, or omitted but probe-discoverable), because real manuals do all three.
- Quirks compose. [ESTIMATE] Three to six active quirks per synthetic family looks realistic: every real family above showed at least three.

## Index

| id | quirk | category | real instruments seen on | how often it shows up |
|---|---|---|---|---|
| [Q01](Q01-command-echo.md) | Command echo before the reply, including echoes of set commands | echo | Cryomagnetics 4G (USB), Thorlabs LCC25, Harvard PHD ULTRA (echo setting), Gilson GSIOC devices | [ESTIMATE] about 1 in 4 serial ASCII lab instruments; common on USB-serial and terminal-style firmware |
| [Q02](Q02-mixed-terminators.md) | Asymmetric, configurable, inverted and wrong-terminator handling | terminators | Newport ESP302, SRS SR830, AMI 430, Harvard PHD ULTRA, Ohaus PR, Keithley 2400, Thorlabs serial devices, Agilent 34401A, Keithley 2260B, Rigol DSA815 | Very common. The initial-contact failure in most driver-library issues I read |
| [Q03](Q03-status-prefix-and-latched-alarm.md) | Status character in every reply, latched alarms, reset side effects | framing / state / reset | New Era NE-1000, Braintree BS-500, Hamilton PSD/6, Zaber ASCII devices, Harvard PHD ULTRA | Common in syringe pumps and motion. [ESTIMATE] most pump protocols |
| [Q04](Q04-silent-error-queue.md) | Errors not in the reply; a bounded, read-once error queue | error queues | Newport ESP301/ESP302, Keithley 2400, Keysight 34461A, Rigol DSA815, Agilent N5181A, SCPI-99 devices generally | Universal for SCPI instruments (standard-mandated); also non-SCPI motion controllers |
| [Q05](Q05-inline-error-tokens.md) | Error tokens in place of the value | error replies | Mettler Toledo MT-SICS balances, NE-1000, PHD ULTRA, Thorlabs LCC25, Cryomagnetics 4G, Zaber, Gilson GSIOC | Very common in non-SCPI ASCII protocols |
| [Q06](Q06-busy-not-ready.md) | Busy or not-ready replies; commands dropped while busy; rate limits | busy states | Hamilton PSD/6, MT-SICS, Zaber, NE-1000, Gilson GSIOC, SRS SR830, PHD ULTRA | Common in pumps, balances and motion |
| [Q07](Q07-unstable-reading-flag.md) | Stability flag in the reading; fields that appear only when unstable | format by state | MT-SICS balances, Ohaus PR, Pfeiffer TPG 36x, Keithley 2400 status word | Every balance; most gauges |
| [Q08](Q08-unit-suffixes-and-unit-modes.md) | Unit suffixes, autoranged prefixes, units changed by side effects, implicit units | unit suffixes | Cryomagnetics 4G, AMI 430, NE-1000, PHD ULTRA, MT-SICS, Pfeiffer TPG 36x, Keithley 2400 | Common. [ESTIMATE] about 40 % of ASCII instruments put a unit in the reply |
| [Q09](Q09-overflow-and-nan-sentinels.md) | Overflow and NaN sentinels that parse as floats; fake values | reply values | Keithley 2400, SCPI-99 devices, Pfeiffer TPG 36x, MT-SICS, Cryomagnetics 4G (quench zero) | Universal for SCPI meters and SMUs |
| [Q10](Q10-multi-field-replies.md) | Multi-field replies whose layout depends on configuration | format by mode | Keithley 2400, Cryomagnetics 4G, Pfeiffer TPG 362, Zaber, MT-SICS | Common in SMUs, gauges and multi-axis devices |
| [Q11](Q11-stale-cached-reading.md) | Stale or cached readings; setpoint vs measured ambiguity | stale replies | Keithley 2400 `FETCh?`, Cryomagnetics 4G persistent mode, NE-1000 rate query, MT-SICS `SI`, Rigol DSA815, Bronkhorst Flexi-Flow | Common. [ESTIMATE] most instruments do not say whether `X?` returns the setpoint |
| [Q12](Q12-non-blocking-operations.md) | Commands return before the operation finishes; OPC that lies | OPC / *WAI / done polling | Newport ESP302, AMI 430, Cryomagnetics 4G, Hamilton PSD/6, Keysight (OPC), Rigol DSA815 and other Rigol models, Keithley 2400 | Nearly universal for motion, ramps and pumps |
| [Q13](Q13-slew-settling-overshoot.md) | Slew, settling and overshoot after the command is accepted | settling | Keithley 6482, Keithley 2400, Keysight N6700, Newport ESP301, MT-SICS balances | Universal physically. Overshoot [ESTIMATE] in about 30 % of channels |
| [Q14](Q14-silent-clamp-or-ignore.md) | Sets clamped or ignored without an error | silent failures | Cryomagnetics 4G, NE-1000, Keithley 2400 compliance, Rigol DSA815, AMI 430, Zaber | Common. Every family I read had at least one silent path |
| [Q15](Q15-remote-mode-gate.md) | Remote-mode gate and reply routing | session handshakes | Agilent E3633A, Keysight 34461A, Cryomagnetics 4G, SRS SR830, PHD ULTRA, NE-1000 | [ESTIMATE] 15 to 25 %; older RS-232 SCPI supplies and lock-ins |
| [Q16](Q16-multi-line-reply-residue.md) | Multi-line replies that leave residue, so later replies come off by one | buffered replies | HP 3562A, Siglent SDS1104X-E, MT-SICS, PHD ULTRA, Zaber, Yokogawa AQ6370D, Rigol DSA815 | Occasional, but severe when hit |
| [Q17](Q17-ack-enq-two-step-query.md) | ACK/NAK then ENQ two-step queries | ACK/NAK handshakes | Pfeiffer TPG 361/362, TPG 256 A, Gilson GSIOC, Hamilton PSD/6 (sequence and repeat bit) | Rare overall, near-universal in vacuum gauge controllers |
| [Q18](Q18-unsolicited-output-and-watchdog.md) | Unsolicited output: power-on streaming, auto-alarms, watchdogs | unsolicited data | Pfeiffer TPG 36x, NE-1000 Safe Mode, MT-SICS `SIR`/`SR`, Thorlabs APT, Zaber alerts | Occasional. [ESTIMATE] about 20 % |
| [Q19](Q19-input-buffer-limits-partial-writes.md) | Input-buffer limits, truncated lines, flow-control stalls | partial writes / XON/XOFF / RTS-CTS | Cryomagnetics 4G, SRS SR830, Zaber, Newport ESP302, Agilent E3633A, PHD ULTRA, UNI-T UTG932E | Occasional; bites drivers that batch commands |
| [Q20](Q20-firmware-and-model-dialects.md) | Firmware and model dialects behind one manual | firmware differences | MT-SICS balances, Zaber, Rigol DSA815, Keithley 2450 vs 2400, Cryomagnetics 4G, Keysight 34461A, Agilent 34401A | Common |

## Files

- `Q01` to `Q20`: one spec per quirk.
- `SOURCES.md`: the searches, the counts, what was read, and what could not be reached.
