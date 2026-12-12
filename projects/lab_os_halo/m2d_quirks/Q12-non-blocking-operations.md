# Q12 Commands that return before the operation finishes

Category: handshakes (OPC, *WAI, done-polling)

## Real-world evidence

- **Newport ESP302.** Quote: "Executing a move does not automatically suspend command execution until the move is complete." Also: "Unless instructed otherwise, the ESP controller executes commands in the order received without waiting for completion of previous commands." Completion is polled with `xxMD?` (1 = motion done) or enforced with `WS`. Source: ESP302 Programmer's Manual, https://api.p1.mks.com/medias/sys_master/npresources/h5f/hab/9954516041758/ESP302%20-%20Programmer's%20Manual/ESP302-Programmer-s-Manual.pdf
- **American Magnetics 430.** `STATE?` returns 1 RAMPING, 2 HOLDING, 3 PAUSED, 4 MANUAL UP, 5 MANUAL DOWN, 6 ZEROING, 7 Quench detected, 8 At ZERO, 9 Heating switch, 10 Cooling switch. Setting the target does not mean the field is there. Source: AMI 430 manual, Table 4-5, https://www.americanmagnetics.com/support/manuals/mn-4Q06125PS-430.pdf
- **Cryomagnetics 4G.** The sweep status field shows "Sweeping to HI LIMIT", "-Paused-" and similar, and the sweep "will continue until the respective upper or lower current limit is reached". Source: https://a.storyblok.com/f/292501195726465/9515b39e8b/4g-rev-9_3.pdf
- **Hamilton PSD/6.** "Poll each pump individually with a 100 ms delay using the 'Q' command to make sure each pump completes the task with no errors before the next command is sent." Source: https://www.duratec.de/images/produkte/psd6/en/HAMILTON-PSD6-manual-en.pdf
- **Keysight "Using *OPC?".** Quote: "An instrument responds to the *OPC? query by setting a "1" in the output buffer after all received commands have completed." Source: https://www.keysight.com/us/en/lib/resources/training-materials/using-opc.html
- **Rigol DSA815, firmware 1.07** (OPC that lies). Quote: "Whether I call *OCP? or get the status byte which I clear the complete bit in with OCP before issuing the frequency set command, I get the "completed" result back even though nothing has happened." Another user reported never getting OPC working on DG1022, DM3068, DS2072 and DP1308A. Source: https://www.eevblog.com/forum/testgear/rigol-dsa815-and-pyvisa-setting-frequency-and-span-almost-never-working/
- **Keithley 2400 via LabVIEW.** A user's long sweep timed out. The accepted answer: "configure the instrument to set the Operation Complete flag in the status byte and poll *OPC? then Read the record." Source: https://forums.ni.com/t5/LabVIEW/Timeout-expired-before-operation-completed/td-p/4211522

## Behavior

```
host:   1PA30\r              (no reply; axis starts moving at v_max)
host:   1TP?\r   ->  3.217\r\n      intermediate position
host:   1MD?\r   ->  0\r\n          not done
...  io.wait(...)
host:   1MD?\r   ->  1\r\n
host:   1TP?\r   ->  30.000\r\n
```

Completion signals the simulator can expose (seed picks one to three):

| signal | semantics | lie mode |
|---|---|---|
| `done_query` (`MD?`, `STATE?`, `Q`) | 0/1, enum or status bit | none |
| `opc_query` (`*OPC?`) | returns `1` after all pending operations complete; blocks the reply | `opc_lies`: returns `1` immediately (DSA815) |
| `wait_cmd` (`WS`, `*WAI`) | later commands queue until done | none |
| `state_enum` | 1 to 10 style codes including fault states (quench) | none |

Operations have a duration: `|Δ| / rate + overhead`, where the rate comes from a documented ramp-rate setting (AMI and 4G ramp rates; ESP velocity).

## How manuals word it, or omit it

- ESP302 says it twice, in a NOTE. AMI documents the state table. The 4G documents only the panel display text and a sweep query.
- The common omission: the set command's page says "Sets the target current" and nothing about completion, and the done-query lives in a separate "status" section.
- Generated manuals should vary `doc_style` between `explicit_note`, `state_table_only` and `omit_completion` (completion discoverable only by probing the status query).

## Expected driver handling

1. After a set on a slow channel, poll the documented done signal with `io.wait(poll_s)` between polls. Bound the total time by `|Δ| / rate * safety + overhead`, computed from the ramp rate read from the device.
2. Prefer state or done queries over `*OPC?`. If `*OPC?` is used, still verify the value afterwards, because OPC can lie.
3. Treat fault states that appear during the wait (quench, stall) as unrecoverable: raise, and do not re-issue the set.
4. Verify by read-back only after done. During the move the read-back is legitimately intermediate.

## Generator parameters

| knob | range | default |
|---|---|---|
| `completion_signals` | non-empty subset of `{done_query, opc_query, wait_cmd, state_enum}` | seeded |
| `opc_lies` | bool | P=0.15 [ESTIMATE] |
| `rate_units` | per second or per minute, matching the documented ramp-rate unit | seeded |
| `ramp_rate` | channel-specific, settable | seeded within the safe range |
| `overhead_ms` | 5 to 500 | seeded |
| `fault_during_ramp` | seeded probability per ramp, 0 to 0.1 | 0.02 |
| `doc_style` | `explicit_note`, `state_table_only`, `omit_completion` | seeded |

## Fuzzer check

1. Fixed seed, ramp time 8 s. `set(field, 2.0)`. Pass if `set` returns 2.0 only after the sim reports done, and the sim clock advanced at least 8 s through `io.wait`. Fail if it returns before done, or raises because the intermediate read-back differed.
2. `opc_lies=true`: pass if the driver still verifies the final value and waits for done. Fail if it returns after `*OPC?` alone.
3. Fault mid-ramp: inject a quench at 50 % of the ramp. Pass if `set` raises and no further set reaches the device.
4. Timeout budget: a stuck ramp (rate 0). Pass if `set` raises within the bounded budget, so the driver does not hang the fuzzer.
