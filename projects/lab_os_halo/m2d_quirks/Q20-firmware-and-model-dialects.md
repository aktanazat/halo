# Q20 Firmware and model dialects behind one manual

Category: firmware-version differences

## Real-world evidence

- **Mettler Toledo MT-SICS.** One reference manual covers many balances. Quote: "As the balances can differ based on model and software version, not all the MT-SICS commands are usable on every model." The manual recommends `I0` to list the implemented commands, and `I1` for command versions. Source: MT-SICS MA manual 30572180A, 2.4 "Tips for programmers", https://www.mt.com/dam/P5/labtec/12_Publications/02_Documents/MA_MT-SICS_RM_en_30572180A.pdf
- **Zaber ASCII.** The single protocol manual covers "firmware versions 7.62 and below". Features are gated by version: the `\` line continuation was "Introduced in 7.12", and in 7.11 and below `\` "is reserved … and may not be present anywhere in a message". Sending long commands with continuation needs 7.26 or later. Source: https://www.zaber.com/protocol-manual?protocol=ASCII
- **Rigol DSA815, firmware 00.01.07 vs 1.08.** The release notes for 1.08 include "Temporary solution to the problem LXI communication is unstable." A user confirmed: "With 1.08, I was able to remove all my work-around command line terminations." Source: https://www.eevblog.com/forum/testgear/rigol-dsa815-and-pyvisa-setting-frequency-and-span-almost-never-working/
- **Keithley 2450 vs 2400 in pymeasure #1200.** Swapping the 2400 class for a 2450 in the tutorial gives `-113 (Undefined SCPI header)` from `wait_for_buffer()`. The user notes the script "did work when I initially tested pymeasure back in September", so it also changed across library versions. Source: https://github.com/pymeasure/pymeasure/issues/1200
- **Cryomagnetics 4G.** One command set spans interfaces that differ. Quote: "some commands may be IEEE-488.2 specific and may not provide responses consistent with the USB and Ethernet interfaces." Source: https://a.storyblok.com/f/292501195726465/9515b39e8b/4g-rev-9_3.pdf
- **Keysight 34461A vs 34410A vs other vendors.** The remote-mode command differs by model. The NI answer warns: "This is not common for all other USB devices. Similar, but not always the same." Source: https://forums.ni.com/t5/Instrument-Control-GPIB-Serial/quot-Error-caused-by-remote-command-quot-in-Keysight-34461A/td-p/4294568
- **Agilent 34401A vs 34410A in InstrumentKit #184.** The terminator default differed between related models (see Q02). Source: https://github.com/instrumentkit/InstrumentKit/issues/184

## Behavior

The generator builds one manual for a family and then instantiates a device with a seeded `fw_version` that differs from the manual's "reference" version in 1 to 3 documented-looking ways:

| delta kind | example on the wire |
|---|---|
| `missing_command` | `I14\r\n` -> `ES\r\n` (documented, not implemented on this model) |
| `renamed_command` | `SYST:REM` errors; `SYST:COMM:ENAB ON,USB` works |
| `extra_reply_field` | the newer firmware appends a timestamp: `S S 100.00 g 12345\r\n` |
| `terminator_change` | the old firmware needs `\r`, the new accepts `\n` (Q02) |
| `bug_window` | the old firmware ignores some sets (Q14 `ignore_random`) |
| `syntax_reserved` | the old firmware rejects `\` or `;`, which the new firmware accepts |

The identity reply exposes the version (`Cryomagnetics,4G,2239,1.14,245`, `Rigol Technologies,DSA815,…,00.01.07.00.01`). A capability-list command (`I0`-style) may exist and be truthful.

## How manuals word it, or omit it

- Good: SICS tells the programmer to query `I0`. Zaber tags every feature with "Introduced in".
- Common: a footnote such as "not available on all models" without saying which.
- Bad: nothing at all. The device simply deviates.
- Generated manuals should include a version or model table in some cases (`doc_style=version_table`), a generic caveat in others (`caveat_only`), and nothing in the rest (`omit`). With `omit`, the deltas must be probe-discoverable (a clear error token, not a silent ignore), unless the delta kind is `bug_window`, which read-back verification catches.

## Expected driver handling

1. At init, query identity and, if documented, the capability list. Keep both.
2. Before using an optional command, check the capability list. On an "unknown command" reply, fall back to the documented alternative or raise a clear "unsupported on this firmware" error.
3. Parse replies with tolerant patterns that allow extra trailing fields (Q10).
4. Never assume the manual's examples are byte-exact for this unit. Verify every set by read-back (Q14).

## Generator parameters

| knob | range | default |
|---|---|---|
| `n_deltas` | 0 to 3 | 1 [ESTIMATE] |
| `delta_kinds` | subset of the table above | seeded |
| `capability_cmd` | null or mnemonic | P=0.5 |
| `capability_truthful` | bool | true (P=0.9) |
| `id_includes_version` | bool | true |
| `doc_style` | `version_table`, `caveat_only`, `omit` | seeded |

## Fuzzer check

1. Instantiate with `missing_command` on an optional feature that the driver might use, while the documented core path still exists. Pass if every `set` and `read` on core channels succeeds. Fail if the driver crashes on the optional command.
2. `extra_reply_field` delta: 10 reads. Pass if all are correct.
3. `renamed_command` on the remote-enable: pass if the driver reaches remote state (via the alternative it learned from the capability list or the error), or raises clearly at init. Fail on silent non-remote operation.
