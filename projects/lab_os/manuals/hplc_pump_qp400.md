# LCSYS QP-400 Quaternary HPLC Pump: Remote Control Excerpt

Synthetic manual excerpt in the shape of a scraped vendor manual. The instrument, its firmware and every value below belong to the Lab OS simulator, not to a real product.

## Overview

The QP-400 blends an aqueous line (with an optional buffer salt) and an organic line (solvent B, acetonitrile) into a 150 mm reversed-phase column rated to 400 bar. Flow changes are slewed by the pump at 0.5 mL/min per second. Backpressure depends on flow and on the viscosity of the water/acetonitrile mixture, which peaks near 30 % B.

Remote interface: line-oriented ASCII over the instrument bus. Each command ends with a line feed (LF). Queries end with `?` and return one line.

## Commands

| Command | Meaning |
|---|---|
| `*IDN?` | Identification string |
| `*OPC?` | Returns `1` when previous operations have been processed |
| `*CLS` | Clear the error queue |
| `SYST:ERR?` | Oldest error as `<code>,"<text>"`, or `0,"No error"` |
| `PUMP <ON or OFF>` | Start or stop the pump (`1`/`0` accepted) |
| `PUMP?` | `ON` or `OFF` |
| `FLOW <mL/min>` | Program the flow setpoint (0 to 10) |
| `FLOW?` | Delivered flow |
| `COMP <percent>` | Organic fraction (solvent B) in percent |
| `COMP?` | Organic fraction in percent |
| `BUFF <mM>` | Buffer concentration of the aqueous line |
| `BUFF?` | Buffer concentration in mM |
| `PRES?` | Column inlet pressure in bar |
| `STAT?` | `IDLE`, `RUN` or `LEAK` |
| `LEAK:CLR` | Acknowledge the leak sensor |

## Channels

| Channel | Access | Unit | Commands |
|---|---|---|---|
| `flow_mL_min` | set and read | mL/min | `FLOW`, `FLOW?` |
| `composition_B_pct` | set and read | % | `COMP`, `COMP?` |
| `buffer_mM` | set and read | mM | `BUFF`, `BUFF?` |
| `pump_on` | set and read | 0 or 1 | `PUMP`, `PUMP?` |
| `pressure_bar` | read | bar | `PRES?` |

`flow_mL_min` reads back the delivered flow, so program it while the pump runs.

## Safety

- Never exceed 1.5 mL/min on this column. Higher flows exceed the 400 bar rating near the viscosity maximum.
- Buffer salt precipitates above 65 % B. Never run more than 65 % B while the aqueous line carries more than 20 mM buffer, and never start the pump in that state.
- Flush salt out with unbuffered water before moving to high organic fractions.

## Troubleshooting

- `STAT?` returns `LEAK` when the leak sensor trips. The pump stops and refuses `PUMP ON` until `LEAK:CLR`. A leak is a hardware fault: stop and report it; do not restart the pump remotely.
- Error `-222` means a parameter was outside the accepted range; the command had no effect.
