# Q19 Input-buffer limits, truncated lines and flow-control stalls

Category: partial writes / handshakes (hardware and XON/XOFF)

## Real-world evidence

- **Cryomagnetics 4G.** Quote: "Command strings are normally limited to 60 characters when the USB and Ethernet interfaces are used. A <RETURN> will be generated internally when any line longer than the maximum is encountered, and any valid commands in the received line prior to the internally generated <RETURN> will be processed." Source: https://a.storyblok.com/f/292501195726465/9515b39e8b/4g-rev-9_3.pdf
- **SRS SR830.** Quote: "If either buffer overflows, both buffers are cleared and an error reported." Both buffers are 256 characters. Source: https://www.thinksrs.com/downloads/pdfs/manuals/SR830m.pdf
- **Zaber ASCII.** Quote: "Devices do not respond to command packets longer than this." Line continuation for long commands exists only "In firmware versions 7.26 and above". Source: https://www.zaber.com/protocol-manual?protocol=ASCII
- **Newport ESP302.** RTS/CTS flow control. Quote: "As soon as its command buffer is full, the controller de-asserts CTS." Source: https://api.p1.mks.com/medias/sys_master/npresources/h5f/hab/9954516041758/ESP302%20-%20Programmer's%20Manual/ESP302-Programmer-s-Manual.pdf
- **Agilent/Keysight E3633A.** DTR/DSR deadlock. Quote: "The power supply holds the DTR line FALSE while output is suspended. A form of interface deadlock exists until the bus controller asserts the DSR line TRUE to allow the power supply to complete the transmission." Source: https://www.manualslib.com/manual/1210452/Keysight-E3633a.html
- **Harvard PHD ULTRA.** In poll mode the pump adds an XON character after the prompt: "If the pump is in poll ON mode, a XON character is added after the prompt." Source: https://www.harvardapparatus.com/media/manuals/Product%20Manuals/PHD%20ULTRA%20Manual-70-3xxx_5419-002REV1.0.pdf
- **UNI-T UTG932E function generator, pyvisa-py #432.** A waveform upload with `write_raw()` fails silently from a Raspberry Pi. Quote: "There are no errors given, the name in the command is properly shown on the device (also using write_raw()) but the data is not set." Source: https://github.com/pyvisa/pyvisa-py/issues/432

## Behavior

The simulator models the input side with three knobs:

1. `max_line` (for example 60): bytes beyond it get an internal terminator. The initial `max_line` bytes execute as a command, and the remainder becomes a second, usually invalid, command (`truncate_split`). Alternative policies: `drop_whole` (Zaber: no reply at all) and `overflow_clear` (SR830: clear both queues, push error code `INP overflow`).
2. `in_buffer` (for example 256): commands written with `io.write` faster than they execute accumulate. When the buffer is full, the `overflow_clear` policy fires.
3. Flow-control residue: with `xon_in_replies=true`, replies carry `\x11` (XON) or `\x13` (XOFF) bytes, for example `\n:\x11`, which break naive `strip()`-and-compare.

Example (4G, `max_line=60`):

```
host: CHAN 1;UNITS A;ULIM 50.0;LLIM -50.0;RATE 0 0.02;RATE 1 0.01;SWEEP UP\r     (70 bytes)
dev:  executes only bytes 1 through 60: "CHAN 1;UNITS A;ULIM 50.0;LLIM -50.0;RATE 0 0.02;RATE 1 0.01;"
      then "SWEEP UP" arrives as a separate command -> runs (or errors), unexpected ordering
```

Compound lines that are cut mid-parameter (`ULIM 50.` / `0`) set a wrong value silently, which overlaps with Q14.

## How manuals word it, or omit it

- The limit appears once, in the interface section (4G, SR830, Zaber).
- Flow control appears as a wiring and settings topic (DTR/DSR, RTS/CTS), with no programming consequence spelled out.
- Generated manuals should sometimes give only "keep commands short" (`doc_style=vague`) instead of the number.

## Expected driver handling

1. Send one command per line. Never batch with `;` unless the manual requires it, and then keep the line under the documented limit, with margin.
2. Validate the formatted command length before sending, and raise if it exceeds the documented limit.
3. Do not stream many writes without reading. Interleave a verification query, which also lets the input buffer drain.
4. Strip `\x11` and `\x13` along with terminators when parsing replies.
5. After any overflow error, assume all pending commands were lost: re-send state and verify.

## Generator parameters

| knob | range | default |
|---|---|---|
| `max_line` | 32 to 256, or null | null P=0.6, else seeded [ESTIMATE] |
| `long_line_policy` | `truncate_split`, `drop_whole`, `overflow_clear` | seeded |
| `in_buffer` | 64 to 1024 bytes | 256 |
| `exec_ms_per_cmd` | 1 to 50 | seeded |
| `xon_in_replies` | bool | P=0.1 |
| `doc_style` | `exact_number`, `vague`, `omit` | seeded |

## Fuzzer check

1. `max_line=48`, `truncate_split`. Pass if, across 20 sets with long parameter values (for example many decimal digits that the driver may format), every set verifies. A driver that formats `f"{v:.12f}"` and chains commands with `;` fails.
2. `in_buffer=64`, `overflow_clear`. The fuzzer forces 10 rapid `set` calls through the driver. Pass if every set either verifies or raises. Any false success fails.
3. `xon_in_replies=true`. Pass if 20 reads parse correctly.
