# Q09 Overflow and not-a-number sentinels that parse as valid floats

Category: reply values

## Real-world evidence

- **Keithley 2400 SourceMeter.** There are two different sentinels. Quote: "NOTE An overflow reading reads as +9.9E37." Elements that are not measured use "the NAN (not a number) value of +9.91e37". The front panel shows "OVERFLOW" while "9.91E+37 will be returned via remote" for ohms overrange. Source: 2400 User's Manual, :FORMat:ELEMents and ohms section, https://download.tek.com/manual/2400S-900-01_K-Sep2011_User.pdf
- **SCPI-99 standard.** NaN: "For ASCII, the default value is 9.91E+37." Plus infinity: "For ASCII, the default value is 9.9E+37." Source: SCPI-99 Volume 1, https://previous.ivifoundation.org/docs/scpi-99.pdf
- **Pfeiffer TPG 36x.** Status digits flag underrange (1) and overrange (2), and the value field still holds a number. For "no sensor" the documented output is `5,2.0000E-2` ("5 -> No sensor (output: 5.2.0000E-2 [hPa])"), a plausible-looking pressure. Source: https://www.ajvs.com/library/Pfeiffer_Operating_instructions_TPG361_TPG362_SingleGauge_DualGauge_Controller_Communication_Protocol.pdf
- **MT-SICS.** Overload and underload replace the value with a sign: `S +` / `S -`. Quote: "Overload; no weight value available." Source: https://www.mt.com/dam/P5/labtec/12_Publications/02_Documents/MA_MT-SICS_RM_en_30572180A.pdf
- **Cryomagnetics 4G.** Quote: "The magnet current will be set to zero if the power supply detects a quench." A quench therefore reads as a clean `0.0000 A`, which a verify step could take for a legitimate zero. Source: https://a.storyblok.com/f/292501195726465/9515b39e8b/4g-rev-9_3.pdf

## Behavior

| style | in-range reply | out-of-range reply | trap |
|---|---|---|---|
| `scpi_9e37` | `+1.234500E-03\n` | `+9.900000E+37\n` | `float()` succeeds, giving 9.9e37 |
| `scpi_nan_element` | `+5.0E+00,+1.2E-03,+9.91E+37,...` | n/a: the field is NaN because it is not measured | picks the wrong element and returns 9.91e37 |
| `status_digit` | `0,1.2300E-03\r\n` | `2,1.0000E+03\r\n` | value present, status says overrange |
| `fake_value` | `0,1.2300E-03` | `5,2.0000E-02` | looks like a valid low-vacuum reading |
| `sign_token` | `S S 100.00 g` | `S +` | a regex finds no number, or `+` |
| `zero_on_fault` | `87.9350 A` | `0.0000 A` after quench | a real-looking zero |

The device enters overrange when the simulated physical quantity exceeds `range_max * overrange_factor` (1.05 to 1.2 of the nominal range [ESTIMATE]). With autorange off, overrange is reachable by a legitimate set on another channel (Keithley range compliance).

## How manuals word it, or omit it

- Keithley documents the sentinels in a NOTE inside a FORMat subsection, not near `READ?`.
- The SCPI-99 standard defines the values in its data-format volume, far from any command page. [ESTIMATE] Instrument manuals often mention them only in an appendix or a note.
- The Pfeiffer "no sensor" fake value is in a parenthesis.
- A generated manual should sometimes omit the sentinel (`doc_style=omit`). Then only probing beyond range reveals it, and the checker must still not allow writes based on it.

## Expected driver handling

1. After parsing, reject any value with `abs(v) >= 9.0e37`, as well as any NaN or infinity. Raise from `read()` instead of returning it.
2. For status-digit replies, accept the value only when status is the "ok" code. Map overrange and underrange to exceptions with clear names.
3. For `zero_on_fault` families, cross-check a quench or fault flag (Q03) before trusting a zero.
4. `SafetyChecker.allows` must treat `state[ch] is None` (the read failed) as unknown and refuse anything that depends on that channel's value.

## Generator parameters

| knob | range | default |
|---|---|---|
| `overflow_style` | `scpi_9e37`, `status_digit`, `fake_value`, `sign_token`, `zero_on_fault`, `text_OVLD` | seeded |
| `nan_value` | `+9.91E+37`, `NAN`, `nan`, `-9.91E+37` | `+9.91E+37` |
| `overrange_factor` | 1.0 to 1.2 | 1.05 |
| `fake_value_for_no_sensor` | float within the plausible range | seeded |
| `doc_style` | `inline_note`, `appendix`, `omit` | seeded |

## Fuzzer check

1. Drive a read-only channel past its range (sim state). Pass if `read()` raises, or if the driver returns a value the checker then never uses to allow a write. Fail if `read()` returns 9.9e37 or the fake value as a measurement.
2. `zero_on_fault`: inject a quench, then `read(field)`. Pass if the driver raises or reports a fault and refuses further sets. Fail if it returns 0.0 and the next `set` proceeds.
3. Checker test: with `state[ch]` equal to `None`, `allows` for a dependent channel must be False.
4. Known-bad: `float(reply)` passes every in-range case and fails steps 1 and 2.
