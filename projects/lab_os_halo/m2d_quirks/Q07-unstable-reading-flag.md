# Q07 Stability flag in the reading, and fields that come and go

Category: reply format by state

## Real-world evidence

- **Mettler Toledo MT-SICS.** `SI` (immediate) returns `S S <value> <unit>` when stable and `S D <value> <unit>` when dynamic. `S` (stable) waits for stability and returns `S I` on timeout. Quote: "The weight value is unstable (dynamic, "D") and is currently 129.07 g." The weight field is "a right aligned string with 10 characters including the decimal point". Source: MT-SICS MA manual 30572180A, `S` and `SI`, https://www.mt.com/dam/P5/labtec/12_Publications/02_Documents/MA_MT-SICS_RM_en_30572180A.pdf
- MT-SICS `SI` returns the last value measured before the command arrived. Quote: "The balance response to the command SI with the last built-in weight value (stable or dynamic) before receipt of the command SI." Same source.
- **Ohaus PR series balances.** Quote: "The Stability field contains the "?" character if the weight reading is not stable. The Stability field and the following Space field are omitted if the weight reading is stable." The field count therefore changes with state. Source: PR Series manual 7.2, https://ohaus.ca/product/pdf/PR_series_man.pdf
- **Pfeiffer TPG 361/362 gauge controllers.** The status digit before each value gives 0 ok, 1 underrange, 2 overrange, 3 sensor error, 4 sensor off, 5 no sensor, 6 identification error. Source: TPG 36x communication protocol BG 5510 BEN, https://www.ajvs.com/library/Pfeiffer_Operating_instructions_TPG361_TPG362_SingleGauge_DualGauge_Controller_Communication_Protocol.pdf
- **Keithley 2400.** The status word in `:FORM:ELEM STAT` carries compliance bits. The NI thread shows users hitting range compliance in practice. Sources: https://download.tek.com/manual/2400S-900-01_K-Sep2011_User.pdf ; https://forums.ni.com/t5/LabVIEW/Compliance-Issue-with-Keithley-2400/td-p/3672026

## Behavior

After a disturbance (a set, tare or step load), the value follows the settling model of Q13, and the reply marks it unstable until the value stays within `stable_band` for `stable_hold_ms`:

```
t=0.0  SI\r\n  ->  S D     129.07 g\r\n
t=0.4  SI\r\n  ->  S D     128.41 g\r\n
t=1.2  SI\r\n  ->  S S     128.30 g\r\n
       S\r\n   ->  (blocks until stable or timeout) S S     128.30 g\r\n  |  S I\r\n
```

Ohaus variant: stable `      128.30 g N\r\n`, unstable `      129.07 g ? N\r\n`. A split-on-whitespace parser that takes field 2 as the gross/net flag gets `?` when the reading is unstable.

The unstable value is a real, plausible number near the target. That is the trap: a naive verify passes with an inaccurate value.

## How manuals word it, or omit it

- SICS documents both commands and the `D` flag precisely. The difference between "send stable" (blocking, may time out) and "send immediately" is easy to miss.
- Ohaus states the optional field in a numbered footnote under the format table.
- Generated manuals should sometimes document only the immediate command (`doc_style=immediate_only`), so the model must find the flag.

## Expected driver handling

1. Parse the stability token positionally from the left, then take the value and unit. Do not rely on a fixed field count.
2. `read()` for verification: poll the immediate command with `io.wait` until a stable flag appears, or use the blocking stable command and handle its timeout token. Bound the wait by the documented stabilization timeout.
3. `set()` verification compares only a stable reading to the target.
4. If stability never arrives, raise rather than return the last dynamic value.
5. For status-digit families (Pfeiffer), accept the value only with status 0.

## Generator parameters

| knob | range | default |
|---|---|---|
| `stability_style` | `sics_SD`, `optional_question_mark`, `status_digit`, `status_word_bit` | seeded |
| `stable_band` | 0.5 to 5 display digits | 2 digits |
| `stable_hold_ms` | 200 to 2000 | 600 |
| `stable_timeout_ms` | 2000 to 30000 (for the blocking variant) | 8000 |
| `noise_sigma` | 0 to 3 display digits; seeded Gaussian from the instrument RNG | 1 |
| `never_stable_windows` | seeded list of intervals (draft or vibration events) | empty, or 1 window with P=0.3 |
| `doc_style` | `both_commands`, `immediate_only`, `stable_only` | seeded |

## Fuzzer check

1. Seeded set to a new target, immediately followed by `read`. The sim settles in 1.2 s, and its initial 3 replies are dynamic with an offset of +0.6 %. Pass if the value `read` returns is within `stable_band` of the final value. Fail if it equals a dynamic sample.
2. Inject `never_stable_windows=[0, 20 s]`. Pass if `set` raises within the documented timeout budget and does not return a dynamic number.
3. Ohaus variant: alternate stable and unstable states over 10 reads. Pass if every parsed value is correct regardless of whether the `?` field is present.
