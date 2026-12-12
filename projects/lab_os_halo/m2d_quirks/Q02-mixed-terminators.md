# Q02 Mixed, asymmetric and inverted terminators

Category: terminators

## Real-world evidence

- **Newport ESP302 motion controller.** Quote: "A controller command (or a sequence of commands) has to be terminated with a carriage return character. However, responses from the controller are always terminated by a carriage return/line feed combination." Source: ESP302 Programmer's Manual, section 2.4, https://api.p1.mks.com/medias/sys_master/npresources/h5f/hab/9954516041758/ESP302%20-%20Programmer's%20Manual/ESP302-Programmer-s-Manual.pdf
- **SRS SR830 lock-in amplifier.** Quote: "Values returned by the SR830 are sent as a string of ASCII characters terminated by a carriage return <cr> on RS232 and by a line-feed <lf> on GPIB." Source: SR830 manual, Remote Programming, https://www.thinksrs.com/downloads/pdfs/manuals/SR830m.pdf
- **American Magnetics Model 430 magnet programmer.** It sends CRLF but accepts five input terminators. Quote: "The Model 430 Programmer can accept <CR>, <LF>, <CR><LF>, or <LF><CR>, or a semicolon ( ; ) as termination characters from an external computer." Source: AMI 430 manual, 4.3.2, https://www.americanmagnetics.com/support/manuals/mn-4Q06125PS-430.pdf
- **Harvard Apparatus PHD ULTRA.** Reply lines start with LF and end with CR (`<lf>[##:]Command error:<cr>`), followed by a prompt line `<lf>[##]<prompt>` that has no CR at all. Source: PHD ULTRA manual 5419-002, pump chain commands, https://www.harvardapparatus.com/media/manuals/Product%20Manuals/PHD%20ULTRA%20Manual-70-3xxx_5419-002REV1.0.pdf
- **Ohaus PR series balances.** The output terminator is a menu setting. Quote: "The Termination Characters field contains CRLF, Four CRLF or Form Feed (ASCII 12), depending on the LINE FEED menu setting." Source: PR Series manual, 7.2, https://ohaus.ca/product/pdf/PR_series_man.pdf
- **Keithley 2400 SourceMeter.** The RS-232 reply terminator can be set to `<CR>`, `<CR+LF>`, `<LF>` or `<LF+CR>` from the front panel. Source: 2400 manual, p. 14-19 "Terminator", https://www.manualslib.com/manual/1381764/Keithley-Sourcemeter-2400.html
- **Driver-library bugs.** InstrumentKit #55: "Thorlabs serial devices have been programmed to use carriage return only (no newline)." (https://github.com/instrumentkit/InstrumentKit/issues/55). InstrumentKit #184: an Agilent 34401A needed `'\r'` instead of the library default (https://github.com/instrumentkit/InstrumentKit/issues/184). In pymeasure #160 a maintainer recalls a device that wanted `\r\n` on writes and replied with `\n`, plus a remote-enable command that took no terminator at all (https://github.com/pymeasure/pymeasure/issues/160). In PyVISA #397, a Keithley 2260B over a raw socket timed out until the read terminator was set (https://github.com/pyvisa/pyvisa/issues/397).
- **Rigol DSA815, firmware 00.01.07.** Set commands were silently ignored. The fix the original poster found was "set term_chars='\n' on the instrument object. Do not include any new lines or line feeds on the commands themselves." Source: EEVblog thread, https://www.eevblog.com/forum/testgear/rigol-dsa815-and-pyvisa-setting-frequency-and-span-almost-never-working/

## Behavior

The simulator has an input terminator set `IN` and an output framing `OUT`:

- Input: bytes accumulate until one of the `IN` terminators arrives. Nothing is parsed before that (ESP302: "Until a terminator is received, characters are simply kept in contiguous buffer space without evaluation").
- Wrong or missing input terminator, under one of three seeded policies:
  - `wait`: the command sits in the buffer. The next command's terminator flushes both as one line, which usually produces a syntax error. `io.query` returns `""` (timeout).
  - `ignore`: an extra trailing byte (for example `\n` after `\r`, when only `\r` is in `IN`) is treated as the start of the next command. That command is then malformed and is dropped or logged as an error. This is the DSA815 symptom: some sets apply and some don't.
  - `error`: the line is parsed with the stray byte, and the device logs `-113,"Undefined header"` to its error queue (see Q04).
- Output framings:
  - `crlf`: `5.000\r\n`
  - `cr_only`: `5.000\r`. With a `\n` line reader this never completes, so `io.query` returns `""` after the timeout and the bytes stay queued for the next read.
  - `lf_only`: `5.000\n`
  - `inverted`: `\n5.000\r` followed by the prompt line `\n:` (PHD ULTRA). With a `\n` reader the initial `io.query` returns `""` (the leading LF), the next returns `5.000\r`, and the prompt stays queued.
  - `ff`: `5.000\x0c`
  - `quad_crlf`: `5.000\r\n\r\n\r\n\r\n`. The extra empty lines become stale replies (see Q16).

## How manuals word it, or omit it

- The good case (ESP302, AMI 430) states both directions in one note.
- The common case (SR830, Keithley 2400) states that the terminator depends on the interface or a menu setting, in an interface section far from the command list.
- The bad case states only the input side, and the reply terminator must be read off a hex dump or an example. PHD ULTRA shows `<lf>` and `<cr>` only in the syntax legend.
- An M2D manual generator should vary which of these three it uses. The `omit` variant must still be solvable by probing.

## Expected driver handling

1. Use exactly the documented write terminator. If the manual lists several, pick one and never append a second.
2. Strip any mix of `\r`, `\n`, `\x0c` and prompt characters from both ends of every reply before parsing.
3. Treat an empty reply as "possibly misframed". Read again once (`io.query` of a harmless status query) before concluding that the device failed.
4. When the manual is silent, probe at init: send the identity query with `\n`, and if the reply is empty, retry with `\r` and `\r\n`. Keep the initial terminator that gets a reply.
5. After the probe, confirm that a set actually took effect (read-back), because the `ignore` policy acknowledges nothing.

## Generator parameters

| knob | range | default |
|---|---|---|
| `in_terms` | non-empty subset of `{\r, \n, \r\n, \n\r, ;}` | seeded, P(only `\r`)=0.35, P(only `\n`)=0.35, P(any)=0.3 [ESTIMATE] |
| `out_framing` | `crlf`, `cr_only`, `lf_only`, `inverted`, `ff`, `quad_crlf` | seeded, weights 0.45/0.2/0.2/0.05/0.05/0.05 [ESTIMATE] |
| `bad_term_policy` | `wait`, `ignore`, `error` | seeded |
| `prompt_line` | null or one of `:`, `>`, `<`, `*`, `T*` (state-dependent, see Q03) | null |
| `doc_style` | `both_directions`, `input_only`, `example_only` | seeded |

## Fuzzer check

1. Fixed seed, `in_terms={\r}`, `out_framing=crlf`, `bad_term_policy=ignore`. Run 30 `set(ch, v_i)` calls, each followed by an independent instrument-side state check (not the driver's own read). Pass if all 30 values landed. A driver that writes `X v\r\n` loses about half of them.
2. Same seed, `out_framing=inverted` with `prompt_line=":"`. Run 30 `read(ch)` calls against known values. Pass if every value is correct and none comes from the previous call (off-by-one check against `v[i-1]`).
3. `out_framing=cr_only`, with the line reader on `\n`. Pass if the driver either raises a clear error or recovers, and never returns a number from a different query.
