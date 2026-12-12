# Q06 Busy or not-ready replies, and commands dropped while busy

Category: busy states / rate limits

## Real-world evidence

- **Hamilton PSD/6 syringe pump.** Bit 5 of the status byte means ready (1) or busy (0). Busy and no error is `@`; ready and no error is `` ` ``. Quote: "While the pump is busy with the current task it will only respond to Query and Asynchronous commands." Hamilton recommends polling `Q` with a 100 ms delay. Source: Hamilton PSD/6 Technical Manual, 4.2.2 and 4.2.3, https://www.duratec.de/images/produkte/psd6/en/HAMILTON-PSD6-manual-en.pdf
- **Mettler Toledo MT-SICS.** `S I` and `Z I` mean "Command understood but currently not executable (balance is currently executing another command, e.g., taring, or timeout as stability was not reached)." Source: MT-SICS MA manual 30572180A, S and Z commands, https://www.mt.com/dam/P5/labtec/12_Publications/02_Documents/MA_MT-SICS_RM_en_30572180A.pdf
- **Zaber ASCII.** `RJ ... STATUSBUSY` means the command needs IDLE but the axis is BUSY. `RJ ... AGAIN` means "The device cannot process the command right now. Send the command again." Source: https://www.zaber.com/protocol-manual?protocol=ASCII
- **New Era NE-1000.** Quote: "After a command is sent to the pump, the pump will not accept any further communications until the current command has been processed." The manual adds that keypad use delays processing. Source: https://www.syringepump.com/download/NE-1000%20Syringe%20Pump%20User%20Manual.pdf
- **Gilson GSIOC.** Quote: "If a slave is busy performing a buffered command, it responds with the pound sign (# = 23 hexadecimal). The master continues to send the line feed character until the slave responds with a line feed character." Source: https://www.gilsoncn.com/media/pdf/321322Pumps_UG_LT801384C.pdf
- **SRS SR830.** While a command executes, "no other commands will be processed. Commands received during this time are stored in the buffer to be processed later." Only GPIB serial poll sees the Interface Ready bit. Source: https://www.thinksrs.com/downloads/pdfs/manuals/SR830m.pdf
- **Harvard PHD ULTRA.** The fastest rate change is "as fast as 50 ms rate changes", and only with GUI updates and NVRAM writes turned off. Source: https://www.harvardapparatus.com/media/manuals/Product%20Manuals/PHD%20ULTRA%20Manual-70-3xxx_5419-002REV1.0.pdf

## Behavior

The device has a `busy_until` clock. A command arriving while `now < busy_until` gets one of four seeded responses:

| policy | reply | effect |
|---|---|---|
| `busy_token` (SICS, Zaber) | `S I\r\n` / `@01 0 RJ BUSY -- STATUSBUSY\r\n` | command discarded |
| `busy_bit` (PSD/6) | `/0@\x03\r\n` (busy, no error) | sets are discarded; `Q` and other queries still answered |
| `queue` (SR830) | nothing until busy ends, then the normal reply | command runs late; a short reader timeout sees `""` |
| `drop` (NE-1000 keypad, rate-limited firmware) | nothing at all | command lost silently |

What makes a device busy: taring or zeroing (`busy_ms` 300 to 3000), valve or plunger moves (proportional to distance), `*RST` or init (1 to 10 s; DSA815 users needed several seconds after `:SYSTem:PRESet`), NVRAM writes (20 to 80 ms per stored set), and a minimum inter-command gap (`min_gap_ms`).

## How manuals word it, or omit it

- PSD/6 is explicit (status byte table plus a recommended poll loop).
- SICS hides busy inside the "not executable" response, in the same row as "timeout as stability was not reached", so busy and unstable are indistinguishable on the wire.
- NE-1000 and SR830 state the rule once in an interface overview.
- Many manuals omit busy entirely. Generator `doc_style=omit` should be allowed only with the `busy_token` or `busy_bit` policy, so that it remains discoverable.

## Expected driver handling

1. Recognise the busy token or bit. Retry with `io.wait(backoff)` and an exponential backoff starting at about the documented poll period, capped by a total budget derived from the manual's worst-case time (not an arbitrary constant).
2. For `queue` devices, use one query with a long enough wait instead of resending. Resending queues duplicates.
3. For `drop` devices, follow every set with a read-back and re-send only if the read-back shows the old value. A blind resend is dangerous for relative moves; use absolute commands where they exist.
4. Space commands by at least the documented minimum gap.
5. Do not count busy retries as errors in the error queue logic (Q04).

## Generator parameters

| knob | range | default |
|---|---|---|
| `busy_policy` | `busy_token`, `busy_bit`, `queue`, `drop` | seeded |
| `busy_sources` | subset of `{tare, move, reset, nvram_write, keypad}` | seeded, at least one |
| `busy_ms` | per source: tare 300 to 3000, reset 1000 to 10000, nvram 20 to 80, move = distance / speed | seeded within range |
| `min_gap_ms` | 0 to 100 | 0 (P=0.6), else seeded [ESTIMATE] |
| `queries_allowed_while_busy` | bool | true for `busy_bit`, false for `drop` |
| `keypad_busy_events` | seeded schedule of 0 to 3 windows, 0.5 to 5 s each | 0 |

## Fuzzer check

1. Seeded schedule: right after `set(A)` (which starts a 2 s move), call `set(B)`. Pass if `B` is eventually verified on the device and `A`'s final state is consistent with `A` then `B`. Fail if `set(B)` returns success while the device never applied `B`.
2. `busy_policy=drop` with `min_gap_ms=50`: 20 back-to-back sets. Pass if all 20 are applied, or the driver raises for exactly the ones that were dropped.
3. Relative-move guard: with `busy_policy=queue`, a `move relative +1` must not be executed twice. Pass if the final position equals the start plus 1.
4. Budget: inject a permanent busy (fault). Pass if `set` raises within the budget the manual implies, rather than hanging forever (bounded number of `io.wait` calls).
