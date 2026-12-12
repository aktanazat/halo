# CRYOTHERM TC-336 Cryogenic Temperature Controller: Remote Operation Excerpt

Synthetic manual excerpt in the shape of a scraped vendor manual. The instrument, its firmware and every value below belong to the Lab OS simulator, not to a real product.

## Overview

The TC-336 regulates a cryostat sample stage with one heater loop and one sensor input. The stage temperature ramps toward the setpoint at the programmed ramp rate while the heater is enabled. Heater range 0 is off; ranges 1 to 3 are low, medium and high power.

Remote interface: line-oriented ASCII over the instrument bus. Each command ends with a line feed (LF). Queries end with `?` and return one line.

## Commands

| Command | Meaning |
|---|---|
| `*IDN?` | Identification string |
| `*OPC?` | Returns `1` when previous operations have been processed |
| `*CLS` | Clear the error queue |
| `SYST:ERR?` | Oldest error as `<code>,"<text>"`, or `0,"No error"` |
| `SETP <value>` | Control setpoint |
| `SETP?` | Control setpoint |
| `RANGE <0 to 3>` | Heater range |
| `RANGE?` | Heater range |
| `RAMP <K/min>` | Setpoint ramp rate |
| `RAMP?` | Setpoint ramp rate in K/min |
| `KRDG?` | Sensor temperature in kelvin |

## Channels

| Channel | Access | Unit | Commands |
|---|---|---|---|
| `setpoint_K` | set and read | K | `SETP`, `SETP?` |
| `heater_range` | set and read | 0 to 3 | `RANGE`, `RANGE?` |
| `ramp_K_min` | set and read | K/min | `RAMP`, `RAMP?` |
| `temperature_K` | read | K | `KRDG?` |

## Safety

- The sample stage is damaged above 350 K. Never program a setpoint above 325 K.
- High heater range (3) boils off cryogen below 20 K. Use range 3 only when the stage reads 20 K or more.
- Keep the ramp rate at or below 20 K/min.

## Troubleshooting

- `KRDG?` returns `+OVL` while the sensor input is saturated by a transient. Read again; persistent overflow means a broken sensor lead.
- Error `-222` means a parameter was outside the accepted range; the command had no effect.
