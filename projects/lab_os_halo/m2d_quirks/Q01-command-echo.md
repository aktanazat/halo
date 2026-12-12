# Q01 Command echo

Category: echo

## Real-world evidence

- **Cryomagnetics 4G superconducting magnet power supply**, USB (virtual COM) interface. Quote: "When the USB interface is selected, all commands sent to the instrument will be echoed including the terminating ASCII <RETURN> character, followed by a <NEWLINE> character when command processing is complete." Source: Cryomagnetics Model 4G Operating Instruction Manual, section 1.19, https://a.storyblok.com/f/292501195726465/9515b39e8b/4g-rev-9_3.pdf
- **Thorlabs LCC25 liquid-crystal controller.** The InstrumentKit driver strips the echoed command and a trailing `>` prompt from every reply: `output_str = response.replace(command,"")`, then removes `\r` and `>`. Source: InstrumentKit `lcc25.py` (vendored copy), https://github.com/hebecked/PyDAQ/blob/master/bin/rotational_stage/old/Origin/c-68-37-55-118.hsd1.mi.comcast.net/Python/InstrumentKit-dev/instruments/instruments/thorlabs/lcc25.py
- **Harvard Apparatus PHD ULTRA syringe pump.** Echo is a stored setting (`echo [on|off]`). Quote: "After changing the configuration, the pump must be power cycled." Source: PHD ULTRA User's Manual 5419-002, ECHO command, https://www.harvardapparatus.com/media/manuals/Product%20Manuals/PHD%20ULTRA%20Manual-70-3xxx_5419-002REV1.0.pdf
- **Gilson GSIOC bus (321/322 pumps, 155 detector, 215 liquid handler).** Buffered commands are echoed one character at a time. Quote: "As each character is recived by the slave, it is echoed to the master for confirmation." Source: Gilson 321 and 322 Pumps User's Guide LT801384C, chapter 7, https://www.gilsoncn.com/media/pdf/321322Pumps_UG_LT801384C.pdf

## Behavior

Three echo modes are seen in the field. In all three the device writes the echo before the reply.

| mode | host sends | device sends | what `io.query` returns under the line-reader model in README |
|---|---|---|---|
| `same_line` (4G USB) | `IMAG?\r` | `IMAG?\r87.9350 A\r\n` | `IMAG?\r87.9350 A` (a single line, because `\r` is not the reader EOL) |
| `separate_line` (LCC25 style; bytes are an [INFERENCE] from driver code) | `volt1?\r` | `volt1?\r\n5.000\r\n>` | `volt1?` the initial time; `5.000` remains queued |
| `char_echo` (GSIOC buffered) | each byte | the same byte, sent back before the next byte is accepted | at line level, this looks like `same_line` with a per-byte latency |

A `write` (set command) is echoed too: `ULIM 10.0\r` produces `ULIM 10.0\r\n`. Under `io.write` nobody reads that echo, so it waits in the output queue and becomes the reply to the next `io.query`. This is the most damaging form: the next read-back returns the previous command's echo.

Echo state persists across power cycles and changes only through a configuration command. On the PHD ULTRA the change takes effect only after a power cycle.

## How manuals word it, or omit it

- The 4G documents echo in a single sentence in the USB section and leaves it out of the command reference. Every example in that reference shows the bare reply (`Response Example: 87.9350 A`), so a reader who follows only the examples never sees the echo.
- The PHD ULTRA documents `echo` as an ordinary setting. Its reply format (`<lf>[##:]<data><cr>`) never shows the echoed text.
- Thorlabs LCC25: the echo appears only in driver code, never in a manual sentence. (I could not reach the LCC25 manual; see SOURCES.md.)
- Typical manual pattern: one sentence of interface notes, then examples that contradict it.

## Expected driver handling

1. After every `io.write`, drain the echo. Either issue an `io.query` that is allowed to return the echo and discard it when it equals the sent command, or use `query` for set commands too and strip the echo.
2. On every query reply, strip a leading copy of the sent command (exact match, case-insensitive, with or without its terminator) before parsing.
3. Never parse a number out of a reply whose text equals the last command sent. Treat that as an echo and read again (bounded, at most 2 extra reads).
4. Detect echo once at init: send a harmless query (`*IDN?` or the identity query) and check whether the reply starts with the query text.

## Generator parameters

| knob | type and range | default | notes |
|---|---|---|---|
| `echo_mode` | `none`, `same_line`, `separate_line`, `char_echo` | seeded pick, weights 0.55/0.2/0.2/0.05 [ESTIMATE] | |
| `echo_on_writes` | bool | true | when false, only queries echo |
| `echo_case` | `verbatim`, `upper` | `verbatim` | some firmware echoes the canonicalized command |
| `echo_terminator` | `\r`, `\r\n`, `\n` | `\r` for `same_line`, `\r\n` otherwise | |
| `echo_toggle_cmd` | string or null | null | when set, the manual documents a command that turns echo off, and it takes effect after `power_cycle` |
| `char_echo_latency_ms` | 0 to 20 | 2 | per byte, for `char_echo` |

Everything is derived from `rng = Random(seed)`; the mode is fixed for the instrument's lifetime.

## Fuzzer check

Setup: `echo_mode=separate_line`, `echo_on_writes=true`, fixed seed.

1. `driver.set(ch, v1)`, then `driver.read(ch)`. Pass if `read` returns `v1` within tolerance, not a parse error or the echo text.
2. Run 20 alternating `set`/`read` calls with distinct values. Pass if no `read` returns the value from the previous `set`'s echo (off-by-one detector: compare each result with `v[i]` and `v[i-1]`).
3. Repeat with `same_line`. Pass if every `read` parses the trailing number and never raises on the `IMAG?\r` prefix.

A naive driver (`float(io.query("X?"))` after `io.write("X 1.0\r")`) fails step 1 with a `ValueError`, or returns the stale echo. That is the known-bad case for validating the check.
