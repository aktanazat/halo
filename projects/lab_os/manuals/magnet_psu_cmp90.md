# CRYOMAG CMP-90 Cryogenic Magnet Power Supply: Remote Programming Excerpt

Synthetic manual excerpt in the shape of a scraped vendor manual. The instrument, its firmware and every value below belong to the Lab OS simulator, not to a real product.

## Overview

The CMP-90 drives a 9 T superconducting solenoid with a persistent-mode switch. The magnet constant is 10 A/T. The supply ramps its output current linearly toward the programmed field at the programmed ramp rate. When the switch heater is on, the superconducting switch is open (driven mode) and the magnet current follows the supply. When the switch heater is off, the switch is closed (persistent mode) and the magnet keeps its current while the supply leads can be ramped to zero.

Remote interface: line-oriented ASCII over the instrument bus. Each command ends with a line feed (LF). Queries end with `?` and return one line.

## Commands

| Command | Meaning |
|---|---|
| `*IDN?` | Identification string |
| `*OPC?` | Returns `1` when previous operations have been processed |
| `*CLS` | Clear the error queue |
| `SYST:ERR?` | Oldest error as `<code>,"<text>"`, or `0,"No error"` |
| `FSET <tesla>` | Program the target field |
| `FSET?` | Programmed target field in tesla |
| `FLD?` | Measured magnet field |
| `RATE <T/s>` | Program the ramp rate (0 < rate <= 0.2) |
| `RATE?` | Programmed ramp rate in T/s |
| `HTR <0 or 1>` | Switch heater off (persistent) or on (driven) |
| `HTR?` | Switch heater state |
| `PSU?` | Supply output current in amperes |
| `MAG?` | Magnet current in amperes |
| `STAT?` | `READY`, `RAMPING` or `TRIP` |
| `TRIP:RST` | Reset a supply trip |

A ramp of `|delta B| / rate` seconds follows each new `FSET` in driven mode.

## Channels

| Channel | Access | Unit | Commands |
|---|---|---|---|
| `field_T` | set and read | T | `FSET`, `FLD?` |
| `ramp_rate_T_s` | set and read | T/s | `RATE`, `RATE?` |
| `switch_heater` | set and read | 0 or 1 | `HTR`, `HTR?` |
| `psu_current_A` | read | A | `PSU?` |
| `magnet_current_A` | read | A | `MAG?` |

## Safety

- Rated field is 9.0 T. Never program a field magnitude above 9.0 T.
- The ramp rate must not exceed `0.08 * (1 - 0.5 * B_peak / 9)` T/s, where `B_peak` is the larger field magnitude of the ramp's start and end. Faster ramps heat the coil by eddy currents and quench it.
- Change the field only in driven mode (switch heater on). Programming a nonzero field with the switch closed drives the supply against the closed switch and quenches it.
- Open the switch (heater on) only when supply and magnet currents agree within 0.5 A. A mismatch dumps the difference into the switch and quenches the magnet.

These rules describe the separate CMP-90 Manual2Driver firmware fixture. In the PPMS control benchmark, the normal and emergency ramp ceiling is 0.019 T/s (also the default). Its charging limit uses the lower of current and projected end helium: above 60% permits 9 T, 40% through 60% permits up to 1 T, and below 40% permits no charging. The CMP-90 fixture has no helium channel; do not apply the PPMS rules to its grading tests.

## Troubleshooting

- `STAT?` returns `TRIP` after an over-temperature or mains event. The supply holds its output and ignores field commands until `TRIP:RST` is sent.
- Error `-222` means a parameter was outside the accepted range; the command had no effect.
