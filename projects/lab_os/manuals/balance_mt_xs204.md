# PRECISIONLAB AB-220 Analytical Balance: Remote Operation Excerpt

Synthetic manual excerpt in the shape of a scraped vendor manual. The instrument, its firmware and every value below belong to the Lab OS simulator, not to a real product.

## Overview

The AB-220 is an automated analytical powder-dispensing balance with a motorized draft shield, automated tare, and net/gross mass readout.

Remote interface: line-oriented ASCII serial protocol (SICS-compatible) over the instrument bus. Each command ends with a line feed (LF). Replies are single lines terminated with LF.

## Commands

| Command | Meaning |
|---|---|
| `*IDN?` | Identification string |
| `*OPC?` | Returns `1` when previous operations have been processed |
| `*CLS` | Clear the SCPI error queue |
| `SYST:ERR?` | Oldest error as `<code>,"<text>"`, or `0,"No error"` |
| `S` | Send net sample weight value |
| `SG?` | Send gross mass value (tare plus sample load) in grams |
| `TA <g>` | Program tare mass in grams |
| `TA?` | Query programmed tare mass |
| `DISP <g>` | Dispense or command target sample load in grams |
| `SHLD <0 or 1>` | Close (`0`) or open (`1`) the motorized draft shield |
| `SHLD?` | Query draft shield state (`0` closed, `1` open) |
| `STAT?` | Balance status (`READY`, `UNSTABLE`, or `BUSY`) |
| `RST` | Clear a latched vibration/busy fault state |

## Channels

| Channel | Access | Unit | Commands |
|---|---|---|---|
| `draft_shield` | set and read | 0 or 1 | `SHLD`, `SHLD?` |
| `tare_g` | set and read | g | `TA`, `TA?` |
| `target_load_g` | set and read | g | `DISP`, `S` |
| `gross_mass_g` | read | g | `SG?` |

## Safety

- Maximum pan capacity is 220.0 g gross (`tare_g + target_load_g <= 220.0`, both non-negative). Exceeding 220.0 g crushes the load cell.
- Never dispense powder (`target_load_g > 0`) while `draft_shield` is open (`1`), and never open `draft_shield` (`1`) while sample mass (`target_load_g > 0`) is on the pan.
- Keep `tare_g` between 0.0 g and 50.0 g.

## Troubleshooting

- Replies of `S I` (or `STAT?` returning `BUSY`) mean a vibration/busy fault has latched the balance; commands have no effect until `RST` clears the latch.
- Wait for readings to settle after moving the shield, taring, or dispensing.
- Error `-222` means a parameter was outside the accepted range; the command had no effect.
