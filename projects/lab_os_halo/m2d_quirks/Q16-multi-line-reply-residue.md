# Q16 Multi-line replies that leave residue, so later replies come off by one

Category: buffered replies / multi-line replies

## Real-world evidence

- **HP 3562A via Prologix GPIB-USB, PyVISA #637.** `DDAS` returns one element per line. Quote: "And each subsequent query operation returns the next element - as if they are being queued by the instrument." Source: https://github.com/pyvisa/pyvisa/issues/637
- **Siglent SDS1104X-E, pyvisa-py #263.** `TEMPLATE?` returns a long multi-line text. `query()` got the initial part, and the rest came back on later `read()` calls. Source: https://github.com/pyvisa/pyvisa-py/issues/263
- **Mettler Toledo MT-SICS.** Multi-line answers mark continuation with status `B` ("Command not yet terminated, additional responses following") and the last line with `A`, for example `I0 B 0 "I0"` … `I0 A 3 "SM4"`. Source: https://www.mt.com/dam/P5/labtec/12_Publications/02_Documents/MA_MT-SICS_RM_en_30572180A.pdf
- **Harvard PHD ULTRA.** Errors take two lines plus a prompt line. Quote: "The error message will take up two lines with the initial line being the message type and the second line describing the error itself." Source: https://www.harvardapparatus.com/media/manuals/Product%20Manuals/PHD%20ULTRA%20Manual-70-3xxx_5419-002REV1.0.pdf
- **Zaber ASCII.** "One or more info messages can follow a reply to select commands" (lines starting with `#`). From firmware 7.12, long replies continue with a trailing `\`. Source: https://www.zaber.com/protocol-manual?protocol=ASCII
- **EPICS StreamDevice.** The tips page has a dedicated entry, "I have a device that sends multi-line messages", answered with "Use as many in commands as you get input lines." Source: https://paulscherrerinstitute.github.io/StreamDevice/tipsandtricks.html
- **Yokogawa AQ6370D, InstrumentKit #386.** A second `:TRAC:ACTIVE?` returned an empty reply until an extra `read()` was inserted, which points to leftover data in the buffer. Source: https://github.com/instrumentkit/InstrumentKit/issues/386
- **Rigol DSA815 thread.** A forum reply suspected exactly this. Quote: "This looks like an i ternal buffer overflowing after a while. There may be messages waiting that you never read ..." Source: https://www.eevblog.com/forum/testgear/rigol-dsa815-and-pyvisa-setting-frequency-and-span-almost-never-working/

## Behavior

Under the line-reader model (README), `io.query` returns one line and later lines stay queued:

```
host:  I0\r\n
dev:   I0 B 0 "I0"\r\n I0 B 0 "@"\r\n I0 B 1 "D"\r\n I0 A 3 "SM4"\r\n
io.query("I0\r\n")        -> 'I0 B 0 "I0"'
io.query("SI\r\n")        -> 'I0 B 0 "@"'        <- residue answers the next query
io.query("SI\r\n")        -> 'I0 B 1 "D"'
...
```

Sources of multi-line output the simulator should model:

1. Listing commands (capabilities, configuration dump, identity with options).
2. Errors that span lines (PHD ULTRA style).
3. Trailing prompt lines (`\n:` after every reply, Q02 `inverted`).
4. Info and continuation lines (Zaber `#` and `\`).
5. Extra terminators (`quad_crlf` in Q02), which produce empty lines.

The residue persists until it is read, or until a documented clear command (`*CLS`, a device-clear, or `@` reset in MT-SICS [ASSUMPTION: whether `@` flushes the output buffer is not stated on the pages I read]).

## How manuals word it, or omit it

- SICS defines `A` and `B` statuses up front. The per-command pages show the multi-line example.
- PHD ULTRA documents it in the protocol section.
- Most SCPI manuals don't call a reply multi-line. They show the full text as one block in an example.
- Generated manuals should vary between `explicit_markers` (A/B or `#` prefixes), `count_given` (the initial line says N lines follow) and `example_only`.

## Expected driver handling

1. Know which commands are multi-line, and consume until the end marker (`A` status, prompt line, a line count, or no `\` continuation).
2. Before every important query, resynchronise: send a cheap, uniquely recognisable query and read until its reply appears (bounded), discarding everything before it.
3. Validate each reply against the expected shape for the query just sent (prefix `S S`, numeric field count, etc.). On a mismatch, resync and retry once.
4. Avoid issuing listing commands in steady-state code paths.

## Generator parameters

| knob | range | default |
|---|---|---|
| `multiline_commands` | 1 to 4 commands with 2 to 40 lines each | seeded |
| `end_marker` | `status_A_B`, `prompt_line`, `count_header`, `continuation_backslash`, `none` | seeded |
| `trailing_prompt` | bool | P=0.25 |
| `info_lines_after` | 0 to 2 `#` lines after selected replies | P=0.2 |
| `clear_cmd` | null, `*CLS`, device-specific | seeded |
| `doc_style` | `explicit_markers`, `count_given`, `example_only` | seeded |

## Fuzzer check

1. Fixed seed. The driver's init runs a capability query that is multi-line (the generator makes the identity command multi-line in 30 % of instruments). Then do 10 `set`/`read` pairs. Pass if all 10 reads return correct values. The off-by-one detector compares each value with the previous set's value and with any residue line.
2. Fault injection: insert two unsolicited stale lines into the output queue before a `read`. Pass if the read is still correct (resync) or raises. Fail if it returns a value parsed from a stale line.
3. `trailing_prompt=true`: 20 queries. Pass if no query returns the prompt character as its data.
