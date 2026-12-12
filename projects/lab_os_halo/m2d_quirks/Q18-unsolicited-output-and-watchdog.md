# Q18 Unsolicited output: power-on streaming, auto-alarms and watchdogs

Category: unsolicited data / watchdog

## Real-world evidence

- **Pfeiffer TPG 361/362.** The controller streams at power-on. Quote: "When the TPG 36x is put into operation, it starts transmitting measured values in intervals of 1 s. As soon as the initial character is transferred to the TPG 36x, the automatic transmission of measured values stops." `COM,a` restarts streaming at 100 ms, 1 s or 1 min. Source: https://www.ajvs.com/library/Pfeiffer_Operating_instructions_TPG361_TPG362_SingleGauge_DualGauge_Controller_Communication_Protocol.pdf
- **New Era NE-1000 Safe Mode.** Quote: "With the Auto-Alarm feature, whenever a pump alarm occurs, such as a pump stall, a response packet with the alarm status information will automatically be transmitted." A safe-mode communications timeout raises alarm `T`. Source: https://www.syringepump.com/download/NE-1000%20Syringe%20Pump%20User%20Manual.pdf
- **Mettler Toledo MT-SICS.** `SIR` ("Weight value immediately and repeat") and `SR` ("Send stable weight value and repeat on any weight change") keep sending weight lines without further requests. [ASSUMPTION: how a stream is cancelled is not on the pages I read.] Source: https://www.mt.com/dam/P5/labtec/12_Publications/02_Documents/MA_MT-SICS_RM_en_30572180A.pdf
- **Thorlabs APT controllers** (`thorlabs_apt_device`). In "auto" mode the controller sends regular status updates and requires "keepalive" acknowledgement messages, sent every 0.9 s by the library, "to maintain the connection to the controller". Source: https://thorlabs-apt-device.readthedocs.io/en/latest/_modules/thorlabs_apt_device/devices/aptdevice.html
- **Zaber ASCII.** By default a device speaks only when spoken to. With `comm.alert` set to 1, it sends `!` alert messages whenever an axis becomes IDLE. Quote: "Unless explicitly enabled, a device never sends a message unless in response to a command (see Alerts for more information)." Source: https://www.zaber.com/protocol-manual?protocol=ASCII
- **EPICS StreamDevice.** It has a dedicated tips entry, "I have a device that sends unsolicited data", whose answer begins: "Use I/O Intr processing." Source: https://paulscherrerinstitute.github.io/StreamDevice/tipsandtricks.html

## Behavior

Three generators of unsolicited lines feed the same output queue that replies use:

1. **Power-on streaming.** From boot, every `stream_period_s` the device appends a status/value line (`0,8.3400E-03,0,1.0000E+03\r\n`). Streaming stops at the initial received byte. The lines already queued stay queued. A host that connects after 5 s and sends `PR1\r\n` sees about 5 stale stream lines before its ACK.
2. **Auto-alarm push.** On an alarm (stall, comm timeout, overpressure) the device pushes a framed alarm packet immediately (`\x0200A?S\x03`), independent of any query. The alarm also stays latched (Q03).
3. **Watchdog.** If no valid command arrives for `watchdog_s`, the device enters a safe state (stops motion, disables output, or stops sending status) and pushes or latches an alarm. Recovery may require an explicit command.

With the M2D io contract, unsolicited lines appear as the reply to the next `io.query`. Between calls, time advances only through `io.wait` and command latency, so the generator controls the count exactly.

## How manuals word it, or omit it

- Pfeiffer documents boot streaming in the second paragraph of the protocol chapter. It is easy to skip.
- NE-1000 documents auto-alarm under Safe Mode. A Basic-Mode-only reader never sees it.
- Watchdogs are usually documented as a configuration command (Pfeiffer `WDT`, the NE-1000 safe-mode timeout) and almost never as a behaviour on the command pages.
- Generated manuals should vary `doc_style` between `protocol_chapter`, `config_command_only` and `omit` (the last only when the stream lines are self-describing).

## Expected driver handling

1. At init, break any boot stream: send one harmless byte or command, `io.wait` one stream period, then drain by reading until an empty reply or a recognised reply to a sync query arrives.
2. Use the same resync helper as Q16 before every query that matters. Classify lines as stream, alarm or reply by shape.
3. If an alarm line appears, route it to the fault logic (Q03) instead of discarding it, even when it arrives as the "reply" to an unrelated query.
4. If the device has a watchdog, either disable it at init (if the manual allows and it is safe) or keep it fed. A driver whose `read()` calls are spaced more than `watchdog_s` apart must expect the safe state and re-arm explicitly.

## Generator parameters

| knob | range | default |
|---|---|---|
| `boot_stream` | bool | P=0.2 [ESTIMATE] |
| `stream_period_s` | 0.1, 1, 60 | 1 |
| `stream_stop_rule` | `first_byte`, `explicit_cmd` | `first_byte` |
| `auto_alarm_push` | bool | P=0.3 |
| `watchdog_s` | null or 1 to 60 | null (P=0.7) |
| `watchdog_action` | `stop_and_alarm`, `output_off`, `stop_status_updates` | seeded |
| `rearm_cmd` | mnemonic or null | seeded |

## Fuzzer check

1. `boot_stream=true`. The fuzzer advances the clock 7 s before constructing the driver (7 queued stream lines). Pass if the initial `read` returns the correct value. Fail if it returns a stream value from boot.
2. Push an alarm while the driver idles (`io.wait`). On the next `set`, pass if the driver raises or handles the alarm per Q03. Fail if it parses the alarm packet as the set's acknowledgement.
3. `watchdog_s=5`, `watchdog_action=output_off`. `set(ch, v)`, fuzzer `io.wait(10)`, `read(ch)`. Pass if the driver reports the changed state (the read returns the true value of 0, or raises). Fail if it returns the cached `v`.
