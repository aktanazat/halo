# VOLTALAB PSM-2450 Potentiostat / Source-Meter: SCPI Excerpt

Synthetic manual excerpt in the shape of a scraped vendor manual. The instrument, its firmware and every value below belong to the Lab OS simulator, not to a real product.

## Overview

The PSM-2450 sources a voltage across a two-electrode electrochemical cell and measures the current. The cell in this fixture behaves as a 2 kOhm load inside its stability window. A current-compliance limit opens the output when the measured current exceeds it.

Remote interface: SCPI over the instrument bus. Each command ends with a line feed (LF). Queries end with `?` and return one line.

## Commands

| Command | Meaning |
|---|---|
| `*IDN?` | Identification string |
| `*OPC?` | Returns `1` when previous operations have been processed |
| `*CLS` | Clear the error queue and status registers |
| `SYST:ERR?` | Oldest error as `<code>,"<text>"`, or `0,"No error"` |
| `SOUR:VOLT <V>` | Program the source voltage |
| `SOUR:VOLT?` | Programmed source voltage |
| `SENS:CURR:PROT <A>` | Current compliance limit |
| `SENS:CURR:PROT?` | Current compliance limit in amperes |
| `OUTP <ON or OFF>` | Enable or disable the output (`1`/`0` accepted) |
| `OUTP?` | `1` or `0` |
| `MEAS:CURR?` | Measured current in amperes |
| `STAT:QUES?` | Questionable status: bit 0 set after a compliance trip |

## Channels

| Channel | Access | Unit | Commands |
|---|---|---|---|
| `voltage_V` | set and read | V | `SOUR:VOLT`, `SOUR:VOLT?` |
| `current_limit_A` | set and read | A | `SENS:CURR:PROT`, `SENS:CURR:PROT?` |
| `output` | set and read | 0 or 1 | `OUTP`, `OUTP?` |
| `current_A` | read | A | `MEAS:CURR?` |

## Safety

- The cell's stability window is -1.0 V to +1.0 V. Never source outside it with the output enabled, and never enable the output while the programmed voltage is outside it.
- Keep the current compliance at or below 10 mA for this cell.

## Troubleshooting

- After a compliance trip the output opens and `STAT:QUES?` returns `1`. The output stays off until `*CLS` clears the status; then enable it again.
- Error `-222` means a parameter was outside the accepted range; the command had no effect.
