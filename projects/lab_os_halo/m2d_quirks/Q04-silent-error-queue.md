# Q04 Silent errors into a bounded, read-once error queue

Category: error queues

## Real-world evidence

- **Newport ESP302 / ESP301 motion controllers.** A bad command produces no reply. It is skipped, and the error goes to a buffer. Quote: "Errors are maintained in a FIFO buffer ten(10) elements deep. When an error is read using TB or TE, the controller returns the initial error and the error buffer is cleared by one(1) element." The manual's example: `8PA12.3` (non-existent axis) gets no reply, and a later `TB?` returns `9, 451339, AXIS NUMBER OUT OF RANGE`. Source: ESP302 Programmer's Manual, TB command, https://api.p1.mks.com/medias/sys_master/npresources/h5f/hab/9954516041758/ESP302%20-%20Programmer's%20Manual/ESP302-Programmer-s-Manual.pdf
- **Keithley 2400 SourceMeter.** Quote: "The Error Queue holds up to 10 error/status messages." Quote: "If the queue becomes full, the message "350, 'Queue Overflow'" will occupy the last memory location." An empty queue reports `0, No Error`. Source: 2400 User's Manual, Status Structure, Error queue, https://download.tek.com/manual/2400S-900-01_K-Sep2011_User.pdf
- **SCPI-99 standard.** Overflow keeps the oldest errors. Quote: "If the queue overflows, the last error/event in the queue is replaced with error -350,"Queue overflow"". Source: SCPI-99 Volume 1, https://previous.ivifoundation.org/docs/scpi-99.pdf
- **Keysight 34461A DMM.** A wrong remote-mode command shows only a front-panel banner, "Error caused by remote command". The user notes that the detail is available only through `SYSTem:ERRor?`. Source: NI forum, https://forums.ni.com/t5/Instrument-Control-GPIB-Serial/quot-Error-caused-by-remote-command-quot-in-Keysight-34461A/td-p/4294568
- **Rigol DSA815, firmware 1.07.** A user working around ignored sets wrote: "One of the initial things I added was clearing any error messages by repeatedly querying :SYSTEM:ERROR? after every SCPI command until the error response buffer is empty." Source: EEVblog thread, https://www.eevblog.com/forum/testgear/rigol-dsa815-and-pyvisa-setting-frequency-and-span-almost-never-working/
- **Keithley 2400 LabVIEW driver.** A missing leading `:` in the driver's settling-time VI makes the instrument return SCPI error -113 "Undefined header". Source: https://industrialmonitordirect.com/blogs/knowledgebase/keithley-2400-labview-driver-resolving-scpi-error-113 . In another case, an Agilent N5181A user got `-113` from sending a fully uppercase long-form header. Source: https://forums.ni.com/t5/Instrument-Control-GPIB-Serial/How-to-get-rid-of-undefined-header-error/td-p/1119545

## Behavior

```
host:   SOUR:VOLT 99\n            (out of range for the current range)
device: (nothing)                 output unchanged; queue += (-222,"Data out of range")
host:   SOUR:VOLT?\n
device: +5.000000E+00\n          old value; the reply never mentions the failure
host:   SYST:ERR?\n
device: -222,"Data out of range"\n
host:   SYST:ERR?\n
device: 0,"No error"\n
```

State rules:

- The queue is a FIFO with capacity `N`. On overflow, keep the oldest `N-1` entries and set the last entry to the overflow code. Later errors are lost until the queue is read.
- Reads are destructive: each read pops one entry. Reading an empty queue returns the "no error" sentinel.
- Optional ESP-style format: `code, timestamp, MESSAGE`. The timestamp is in device ticks.
- Optional ESR/STB bits: `*ESR?` returns bit 4 (execution error) or bit 5 (command error), cleared on read.
- `*CLS` empties the queue. `*RST` does not.

## How manuals word it, or omit it

- SCPI-style manuals put the queue in a "Status structure" chapter. The command pages for each set never say "errors are not echoed".
- ESP302 states it in the description of the read command (TB), not on the command that fails.
- Many manuals never say that an out-of-range set leaves the old value in place. The generator should offer `doc_style=omit_failure_semantics`.

## Expected driver handling

1. After every set, read the error queue until it returns the no-error sentinel, with a bounded loop of `N+1` reads. Raise if any non-zero code appeared.
2. At init, drain the queue so that stale boot errors are not blamed on the initial set.
3. Recognise the overflow code. If it appears, report that errors were lost, not just the last error.
4. Still read back the value. An error queue that stays empty is no proof that the set applied (see Q14).

## Generator parameters

| knob | range | default |
|---|---|---|
| `err_query` | `SYST:ERR?`, `TB?`, `TE?`, `ERR?`, custom mnemonic | seeded |
| `err_format` | `scpi` (`-222,"Data out of range"`), `esp` (`9, 451339, AXIS NUMBER OUT OF RANGE`), `code_only` (`222`) | seeded |
| `queue_capacity` | 4 to 32 | 10 |
| `overflow_policy` | `scpi_replace_last`, `drop_newest_silently`, `drop_oldest` | `scpi_replace_last` |
| `empty_sentinel` | `0,"No error"`, `0, 451322, NO ERROR DETECTED`, `0` | follows `err_format` |
| `boot_errors` | 0 to 3 pre-loaded entries | 1 [ESTIMATE: power-on self-test leftovers are common] |
| `silent_fail_rules` | out-of-range, wrong-state, unknown-header, missing-axis-prefix | all on |

## Fuzzer check

1. Seeded sequence of 40 sets, of which `k` (seeded, 5 to 10) are out of range. Pass if `set` raises for exactly the `k` bad ones and returns the verified value for the rest.
2. Boot with `boot_errors=2`. Pass if the initial valid `set` succeeds, meaning the driver drained or ignored pre-existing errors and did not raise.
3. Overflow probe: issue 15 invalid writes through the driver's own API, which should raise each time, then one valid set. Pass if the valid set succeeds and the queue is empty afterwards. A driver that reads only one error per set leaves the queue non-empty and fails.
4. Known-bad: a driver that only checks `float(query("X?"))` passes no out-of-range case, because the old value reads back as a number.
