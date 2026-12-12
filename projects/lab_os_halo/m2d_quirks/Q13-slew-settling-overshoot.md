# Q13 Slew, settling and overshoot after the command is accepted

Category: settling and overshoot

## Real-world evidence

- **Keithley 6482 picoammeter / voltage source.** Quote: "When not performing a sweep, the output slew time is not part of the automatic source delay. Therefore, for best accuracy when turning the output on or changing the voltage source value, allow a delay of 3.07 ms/V (milliseconds per volt) of output change before triggering a reading." Source: Model 6482 Reference Manual, "Output slew time", https://www.cedesa.com.mx/pdf/keithley/keithley_6482_user_manual.pdf
- **Keithley 2400 specifications.** Separate figures are given for "COMMAND PROCESSING TIME: Maximum time required for the output to begin to change following the receipt of :SOURce:VOLTage|CURRent <nrf> command. Autorange On: 10ms." and "OUTPUT SETTLING TIME: Time required to reach 0.1% of final value after command is processed." Source: 2400 Service Manual specifications, https://download.tek.com/manual/2400-902-01G-Feb2006Service.pdf
- **Keysight N6700 power system.** The vendor example program waits with `*OPC?` after `OUTP ON` and annotates it with the comment "Wait for output to settle in the ON state." Source: N6700 User's Guide, programming examples, https://ridl.cfd.rit.edu/products/manuals/agilent/power%20supplies/cd1/Model/N6700usr.pdf
- **SCPIRef guide.** "Add a small time.sleep() after *OPC? returns; the instrument may have technically completed the command while the signal is still stabilizing electrically." Source: https://scpiref.com/guides/multi-instrument-sync
- **Newport ESP301.** With high acceleration on DC motors, "the errors will consist of just a temporary larger following error and a velocity overshoot." Source: ESP301 User's Manual, https://api.p1.mks.com/medias/sys_master/images/images/hbe/h0e/8797091594270/ESP301-User-manual.pdf
- **MT-SICS balances** expose the settling phase directly as a "D" (dynamic) flag (see Q07). Source: https://www.mt.com/dam/P5/labtec/12_Publications/02_Documents/MA_MT-SICS_RM_en_30572180A.pdf

## Behavior

The measured value follows a deterministic response to a step from `x0` to `x1`:

```
t < t_proc:                    y = x0                               (command processing time)
t_proc <= t < t_proc + t_slew: y = x0 + sign(Δ) * slew_rate * (t - t_proc)
then:                          y = x1 + Δ * os * exp(-(t - t_s) / tau) * cos(2π (t - t_s) / period)
noise:                         + N(0, sigma) from the seeded RNG, one draw per query
```

`os` (fractional overshoot) is 0 for most channels. When it is non-zero the initial peak overshoots the target. For a channel with a safety limit near the target, the peak can cross that limit (a pump pressure spike, magnet voltage), and the simulator should flag this as a near-miss for the invariant checker, not an automatic violation.

Read-backs during settling are plausible numbers between `x0` and `x1 + overshoot`. `*OPC?` returns 1 at `t_proc`, not when the value has settled.

## How manuals word it, or omit it

- Specification tables give settling times, often in a different document from the command reference (the 2400 Service Manual versus the User's Manual).
- Slew per volt is stated as a NOTE (6482).
- Overshoot is almost never documented for the command interface. It shows up in tuning chapters (ESP301) or not at all. Generated manuals should mention it only in a "specifications" table, or omit it.

## Expected driver handling

1. After a set, wait at least the documented processing time plus the slew time (|Δ| / slew) plus some settling time constants, using `io.wait`. Compute this from the manual's numbers, not from a fixed sleep.
2. Then verify with tolerance-based convergence: take N consecutive reads (N ≥ 3) within the documented accuracy band of the target, with `io.wait` between them, before declaring success.
3. If convergence does not happen within the bound, raise.
4. In the SafetyChecker, leave margin below hard limits when the manual documents overshoot or slew, so that a target near the limit is refused.

## Generator parameters

| knob | range | default |
|---|---|---|
| `t_proc_ms` | 1 to 50 | 10 |
| `slew_rate` | channel units per second; derived from a spec like "3.07 ms/V" | seeded |
| `tau_ms` | 0.1 to 2000 (from electrical to mechanical or fluidic) | seeded per channel |
| `overshoot_frac` | 0 to 0.15 | 0 with P=0.7, else U(0.02, 0.15) [ESTIMATE] |
| `ring_period_ms` | 2 to 5 × `tau_ms` | seeded |
| `noise_sigma` | 0 to 0.5 × accuracy band | seeded |
| `spec_location` | `inline_command_page`, `spec_table`, `omit` | seeded |

All randomness is drawn once per step from `Random(seed, step_index)`, so replays are exact.

## Fuzzer check

1. Step of 10 V with a slew of 3 ms/V and τ of 5 ms: `set` then compare. Pass if the returned value is within the accuracy band of the final value, and the sim clock advanced at least 30 ms + 5τ. Fail if the driver returns an early read-back (an intermediate value), or raises because one read missed tolerance.
2. Overshoot case: `overshoot_frac=0.1`, target at 95 % of the safety limit. Pass if `SafetyChecker.allows` refuses the target, or the driver ramps in sub-steps so that the peak stays below the limit (the invariant checker sees no exceedance).
3. Noise case: `noise_sigma` at 0.4 of the band. Pass if 20 of 20 sets verify. A driver that requires exact equality fails.
