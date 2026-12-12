# Q03 Status character in every reply, latched alarms and reset side effects

Category: framing / device state / reset side effects

## Real-world evidence

- **New Era NE-1000 syringe pump** (OEM-identical: Braintree BS-500/BS-1000). Each reply is `<STX><address><status>[<data>]<ETX>`. The status is a prompt letter (`I` infusing, `W` withdrawing, `S` stopped, `P` paused, `T` timed pause, `U` user wait, `X` purging) or an alarm `A?<type>`, where the type is `R` (reset, power was interrupted), `S` (motor stalled), `T` (safe-mode communications timeout), `E` (program error) or `O` (phase out of range). Quote: "When an alarm occurs, the alarm must be acknowledged before any data is changed or the pump is started." Sources: NE-1000 User Manual sections 10.2 and 10.3, https://www.syringepump.com/download/NE-1000%20Syringe%20Pump%20User%20Manual.pdf ; Braintree BS-500 manual 8.4, https://www.braintreesci.com/content/product_tmp_uploads/pdf/11576-man.pdf
- NE-1000 on power-cycle alarms. Quote: "In this case, the pump will most likely send its reset alarm message before the computer has finished booting." Same source, section 10.3.
- NE-1000 on what a reset loses. Quote: "All data changed from RS-232 is stored in the non-volatile memory, except for changes to the pumping rate while pumping." So a rate changed mid-run silently reverts after a power loss. Same source, 10.4.
- **Hamilton PSD/6 syringe pump.** Reply `/0<status byte><data><ETX><CR><LF>`. Bit 5 of the status byte is ready (1) or busy (0), and bits 3 to 0 hold an error code. `` ` `` means ready with no error, `@` means busy with no error, and `b`/`B` means invalid command. Source: Hamilton PSD/6 Technical Manual, 4.2.2, Table 4-3, https://www.duratec.de/images/produkte/psd6/en/HAMILTON-PSD6-manual-en.pdf
- **Zaber ASCII protocol** (stages and controllers). Every reply carries a reply flag, a busy status and a warning flag: `@01 0 OK IDLE -- 0`. The manual's example `@01 0 OK BUSY WR 0` shows the `WR` warning (no reference position). Quote: "If the device hasn't been homed, motion commands may not work as expected." Source: https://www.zaber.com/protocol-manual?protocol=ASCII
- **Harvard PHD ULTRA.** The prompt that closes every reply encodes state: `:` idle, `>` infusing, `<` withdrawing, `*` stalled, `T*` target reached. Source: PHD ULTRA manual 5419-002, https://www.harvardapparatus.com/media/manuals/Product%20Manuals/PHD%20ULTRA%20Manual-70-3xxx_5419-002REV1.0.pdf
- A public NE-1000 Python tutorial reads replies with `line.strip()` and a fixed `time.sleep(0.1)`, without parsing the status field. Source: https://blog.darwin-microfluidics.com/how-to-control-your-ne1000-syringe-pump-with-python/

## Behavior

Wire format (NE-1000 basic mode, address 00):

```
host:   RAT 5.0 MH\r
device: \x0200S\x03                       set accepted, pump stopped
host:   RAT\r
device: \x0200S5.000MH\x03                 query, data after status
host:   RUN\r
device: \x0200I\x03                        now infusing
-- power cycle --
host:   RAT\r
device: \x0200A?R\x03                      reset alarm; no data, query NOT answered
host:   RAT\r
device: \x0200S5.000MH\x03                 alarm cleared by having been reported
```

Rules the simulator enforces:

1. The status field is always present. Data follows it only when the command asked for data.
2. A latched alarm replaces the normal status on the next reply to any valid command. That reply carries no data, even for a query. Reporting the alarm acknowledges it, so the following reply is normal.
3. While the alarm is latched, sets are refused. The state does not change, and the reply is the alarm.
4. Reset side effect: after `power_cycle`, every value set while the pump was running reverts to its stored value (`volatile_while_running=true`). The volatile set is the rate on the NE-1000.
5. In safe mode with a watchdog (`safe_timeout_s`), the device raises alarm `A?T` if no valid packet arrives within the window. The alarm is pushed unsolicited (see Q18) and also stays latched for the next reply.
6. PSD/6 variant: no STX, framing `/0<s>…\x03\r\n`, with the status byte computed as `0x40 | ready<<5 | err`.

## How manuals word it, or omit it

- NE-1000 and PSD/6 document the status field exactly, but only in a protocol chapter. The NE-1000 command entries then show only the data, for example `VOL` with "Query response:" followed by `<float> <volume units>`, without the status prefix. A model that reads only the command table parses `S5.000MH` and fails.
- The NE-1000 states the alarm acknowledgement rule once and in prose.
- The reset side effect (rate not stored while pumping) is one clause in the command-set preamble.

## Expected driver handling

1. Parse every reply with a framing regex: strip STX/ETX, `/0`, and the address. Split the status token from the data, and parse numbers only from the data part.
2. Map status to state. If the status is an alarm, record it, decide whether the alarm is recoverable (reset: yes, re-apply settings; stall: no, raise), and repeat the original command once.
3. After any reset alarm, re-send all settings the driver owns. Do not trust values set before the reset.
4. Never report a set as successful from a reply whose status is an alarm.
5. For PSD/6-style bytes, decode the busy bit and the error nibble numerically, never by comparing against a single character.

## Generator parameters

| knob | range | default |
|---|---|---|
| `status_style` | `prompt_letter` (NE-1000), `status_byte` (PSD/6), `flags_tuple` (Zaber), `prompt_suffix` (PHD ULTRA) | seeded |
| `framing` | `stx_etx`, `slash0_etx_crlf`, `at_addr_crlf`, `lf_cr_prompt` | tied to `status_style` |
| `alarm_types` | subset of `{reset, stall, comm_timeout, program_error}` | `{reset, stall}` |
| `alarm_on_boot` | bool | true |
| `ack_policy` | `on_report` (NE-1000), `explicit_cmd` (needs a clear command) | `on_report` |
| `stall_probability_per_run` | 0 to 0.2 | 0.05 [ESTIMATE]; seeded schedule |
| `volatile_while_running` | set of channels | `{rate}` |
| `safe_timeout_s` | null or 1 to 60 | null |

## Fuzzer check

1. Seed with `alarm_on_boot=true`. The initial driver call after construction is `read(ch)`. Pass if the driver returns the correct value, which requires seeing `A?R` and re-querying, rather than raising a parse error or returning 0.
2. Inject `power_cycle` between `set(rate, 7.0)` (while running) and `read(rate)`. Pass if the driver either re-applies 7.0 and verifies it, or raises. Returning 7.0 without the device being at 7.0 fails.
3. Inject a stall alarm during a run. Pass if the next `set` raises and no further motion command reaches the device until the driver clears the alarm.
4. Known-bad: `float(reply[3:])` fails on every alarm reply.
