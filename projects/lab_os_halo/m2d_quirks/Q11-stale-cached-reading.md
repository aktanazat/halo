# Q11 Stale or cached readings returned as if fresh

Category: stale replies

## Real-world evidence

- **Keithley 2400 `:FETCh?`.** Quote: "Note that this command can repeatedly return the same readings. Until there are new readings, this command continues to return the old readings." `:READ?` triggers a new measurement; `:FETCh?` does not. Source: 2400 User's Manual, :FETCh?, https://download.tek.com/manual/2400S-900-01_K-Sep2011_User.pdf
- **Cryomagnetics 4G `IMAG?` in persistent mode.** Quote: "If the persistent switch heater is off, the magnet current will be the value of the power supply output current when the persistent switch heater was last turned off." The reply is a remembered value, not a measurement. Source: https://a.storyblok.com/f/292501195726465/9515b39e8b/4g-rev-9_3.pdf
- **New Era NE-1000 rate query.** Quote: "When the pumping rate is queried while pumping, the response will be the current pumping rate and units. Otherwise, the response will be the rate setting and units, if applicable." The same query returns setpoint or actual depending on state. Source: https://www.syringepump.com/download/NE-1000%20Syringe%20Pump%20User%20Manual.pdf
- **MT-SICS `SI`.** It returns "the last built-in weight value (stable or dynamic) before receipt of the command SI". Source: https://www.mt.com/dam/P5/labtec/12_Publications/02_Documents/MA_MT-SICS_RM_en_30572180A.pdf
- **Rigol DSA815, firmware 1.07.** A set that did not apply left the old value in place, and the read-back returned the reset default (`750000000`) every time. Source: https://www.eevblog.com/forum/testgear/rigol-dsa815-and-pyvisa-setting-frequency-and-span-almost-never-working/
- **Bronkhorst Flexi-Flow over ProPar.** A user's inlet and outlet pressure parameters "measure something but it's apparently static", with no change under external influence. Source: https://forums.ni.com/t5/LabVIEW/Bronkhorst-ProPar-Issue/td-p/4474760

## Behavior

Each measured channel has a `last_sample` with a timestamp and a set of query verbs with different freshness:

| verb | semantics |
|---|---|
| `MEAS?` / `READ?` | trigger a conversion (cost `conv_ms`), return the fresh value |
| `FETC?` | return `last_sample`, however old; while acquiring, block until idle (Keithley) |
| `X?` (the set mnemonic `X` with `?`) | return the setpoint, not the measured value |
| `IMAG?` in hold mode | return the frozen value captured at the mode change |

Stale traps the generator should create:

1. A set of `X` to 5 followed by `X?` returns 5 (the setpoint) even when the output is disabled, clamped (Q14) or faulted. Only the measure query shows reality.
2. After the physical quantity changes (drift, a load step or a fault), `FETC?` keeps returning the old sample until something triggers a new one.
3. Mode-dependent meaning: the same query returns the setpoint when idle and the actual value when running.

## How manuals word it, or omit it

- Keithley states it plainly, but in the reference for `FETCh?`, which a model reaches only if it reads that page.
- The 4G puts the persistent-mode caveat in the IMAG? description.
- Most manuals do not say whether `X?` returns the setpoint or the measurement. The generator should seed `setpoint_query_semantics` and document it only some of the time.

## Expected driver handling

1. Verify sets with a measure-type query that triggers a new conversion, or with a documented "actual value" query, never by echoing back the setpoint query alone.
2. If only a cached reading exists, force freshness: trigger (`INIT`, `READ?`), or wait at least one sample period (`io.wait`) and confirm that a timestamp or counter element changed.
3. Know the mode-dependent meaning and branch on state (running vs idle).
4. Treat a read-back that never changes across sets with different targets as a fault (stuck value). Raise instead of returning it.

## Generator parameters

| knob | range | default |
|---|---|---|
| `setpoint_query_semantics` | `setpoint`, `measured`, `state_dependent` | seeded, weights 0.5/0.3/0.2 [ESTIMATE] |
| `has_fetch_cache` | bool | P=0.4 |
| `conv_ms` | 1 to 500 | seeded |
| `hold_mode_channels` | 0 to 1 channel with a frozen-value mode (persistent switch, hold, pause) | P=0.3 |
| `stuck_sensor_fault` | seeded window in which the measured channel freezes at its last value | P=0.2 |
| `timestamp_element` | bool; a TIME element or counter exists that proves freshness | P=0.5 |

## Fuzzer check

1. Clamp case: configure a limit so the device clamps a set (Q14), then `set(ch, v)`. Pass if `set` raises. Fail if the driver verified against the setpoint query and returned `v`.
2. Stuck-sensor window: during the window, `set` to three different targets. Pass if the driver raises at least once inside the window. Outside the window, all three must pass.
3. Hold mode: put the channel in hold (fuzzer action), change the real value through the sim, then `read(ch)`. Pass if the driver returns the true value, or raises because it is in hold. Fail if it returns the frozen value as current.
