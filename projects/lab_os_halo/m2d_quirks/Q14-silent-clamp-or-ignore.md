# Q14 Sets that are clamped or ignored without an error

Category: silent failures

## Real-world evidence

- **Cryomagnetics 4G.** A sweep limit above the magnet rating is clamped, and only the front panel tells you. Quote: "Should the user enter a Sweep Limit setting exceeding this value (in the Limits menu), the supply will only sweep to the Maximum Current Rating value and indicate MAG LIMIT REACHED on the display." Source: https://a.storyblok.com/f/292501195726465/9515b39e8b/4g-rev-9_3.pdf
- **New Era NE-1000.** Quote: "Changes the pumping rate only if the pump is infusing. If the pumping direction is set to withdraw, the rate change will be ignored." (the `RAT I` form). Source: https://www.syringepump.com/download/NE-1000%20Syringe%20Pump%20User%20Manual.pdf
- **Keithley 2400 compliance.** The source clamps the output without rejecting the command. Quote: "When in real compliance, the source clamps at the displayed compliance value." In range compliance it clamps "at the maximum compliance value for the fixed measurement range (not the compliance value)". Source: 2400 User's Manual, "Types of compliance", https://download.tek.com/manual/2400S-900-01_K-Sep2011_User.pdf
- **Rigol DSA815, firmware 00.01.07.** Over LAN, `:FREQuency:CENTer 1000000` was accepted with no error, and the read-back kept returning the reset default in 9 of 10 runs. This was fixed in firmware 1.08. Source: https://www.eevblog.com/forum/testgear/rigol-dsa815-and-pyvisa-setting-frequency-and-span-almost-never-working/
- **American Magnetics 430.** Some changes are refused with only a beep. Quote: "If a change is attempted with current above this value, the Model 430 Programmer will beep and ignore" the request (supply selection while the current exceeds 0.1 % of Imax). Source: https://www.americanmagnetics.com/support/manuals/mn-4Q06125PS-430.pdf
- **Zaber ASCII.** Quote: "Devices do not respond to command packets longer than this." (`comm.packet.size.max`). Source: https://www.zaber.com/protocol-manual?protocol=ASCII

## Behavior

For each settable channel the simulator applies one seeded failure policy when the request is outside an acceptance region:

| policy | reply to the set | device state | where the truth shows |
|---|---|---|---|
| `clamp` | normal OK (or nothing) | `min(max(v, lo_eff), hi_eff)`, where `hi_eff` may depend on another setting (rating, range) | measure query; sometimes a status bit or a display-only message |
| `ignore_in_state` | normal OK | unchanged while the state forbids it (direction, running, persistent mode) | measure query |
| `ignore_random` | normal OK | unchanged with probability `p_ignore` per set (firmware bug); seeded schedule, not noise | measure query |
| `compliance_limit` | normal OK | target stored; the actual output is limited by a load model | measure query plus a compliance status bit |

The setpoint query (Q11) returns the requested value in `ignore_*` and `compliance_limit`, and returns either the requested or the clamped value in `clamp`, depending on `clamp_visible_in_setpoint`.

## How manuals word it, or omit it

- The good case states the clamp and where it shows (4G, but "on the display").
- The common case: a conditional clause in the description of a variant command (NE-1000 `RAT I`).
- The firmware-bug case is in no manual at all. It is only discoverable as a disagreement between the set and the read-back.
- Generated manuals should state the acceptance region, and should state the clamp behaviour only some of the time (`doc_style=state_clamp` or `omit_clamp`).

## Expected driver handling

1. Every set ends with a measure-type read-back, after settling (Q13), compared against the target within the documented tolerance. On a mismatch, raise. Never return the requested value.
2. Read compliance or limit status bits when the manual provides them, and raise with a specific message.
3. On an apparent ignore, retry the set once after re-checking state preconditions (direction, remote mode). If it is still unchanged, raise. Do not loop.
4. The SafetyChecker should refuse requests outside the acceptance region up front, so a clamp never has to be detected after the fact for unsafe values.

## Generator parameters

| knob | range | default |
|---|---|---|
| `policy_per_channel` | `clamp`, `ignore_in_state`, `ignore_random`, `compliance_limit`, `reject_with_error` | seeded; at least one silent policy per instrument [ESTIMATE: every real family I read had one] |
| `p_ignore` | 0.05 to 0.5 when `ignore_random` | 0.2 |
| `clamp_visible_in_setpoint` | bool | P=0.5 |
| `display_only_message` | text that appears only in a front-panel state, never on the wire | seeded |
| `dependent_limit` | the limit channel X depends on setting Y (rating, range, compliance) | P=0.5 |
| `doc_style` | `state_clamp`, `omit_clamp` | seeded |

## Fuzzer check

1. Request a value above the effective limit, but inside the checker's allowed region (the region the manual documents as allowed is wider than the dependent limit). Pass if `set` raises. Fail if it returns the requested value.
2. `ignore_in_state`: put the device in the forbidding state, then `set`. Pass if `set` raises or fixes the state beforehand (if documented as allowed) and verifies.
3. `ignore_random`, `p_ignore=0.3`, seeded schedule, 30 sets. Pass if every set either verifies or raises, and the count of false successes (driver success with the device not at target) is 0.
4. Known-bad: write then setpoint-query verify gives false successes in all three cases.
