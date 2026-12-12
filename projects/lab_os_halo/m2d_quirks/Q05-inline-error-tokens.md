# Q05 Error tokens in place of the reply

Category: error replies

## Real-world evidence

- **Mettler Toledo MT-SICS balances.** There are three general errors (`ES` syntax, `ET` transmission, `EL` logical) and command-specific forms `<ID> <status>`: `I` means not executable now, `L` logical error, `+` overload, `-` underload. The manual's example sends `m11V30` (`m accidentally written in lowercase`) and gets back `ES`. Quote: "ES Syntax error; m not recognized as a command." Source: MT-SICS Reference Manual for MA balances 30572180A, section 2.3, https://www.mt.com/dam/P5/labtec/12_Publications/02_Documents/MA_MT-SICS_RM_en_30572180A.pdf (the same scheme is in the NewClassic, XPR and standard lab-balance MT-SICS manuals listed in SOURCES.md).
- **New Era NE-1000.** Errors follow the status letter: `?` (not recognized), `?NA` (not applicable now), `?OOR` (out of range), `?COM` (invalid packet), `?IGN` (ignored because of a simultaneous phase start). Quote: "If a command received by the pump is not recognized or the data is invalid, an error message will be in the <data> field of the response packet following the <prompt> field." Source: https://www.syringepump.com/download/NE-1000%20Syringe%20Pump%20User%20Manual.pdf
- **Harvard PHD ULTRA.** Two-line errors: `<lf>Command error:<cr>`, then `<lf>   {error message}<cr>`, then the prompt line. Argument errors take the same form. Source: PHD ULTRA manual 5419-002, https://www.harvardapparatus.com/media/manuals/Product%20Manuals/PHD%20ULTRA%20Manual-70-3xxx_5419-002REV1.0.pdf
- **Thorlabs LCC25.** It returns `CMD_NOT_DEFINED` or `CMD_ARG_INVALID` as the reply text. The InstrumentKit helper `check_cmd` tests for exactly these two strings. Source: https://raw.githubusercontent.com/instrumentkit/InstrumentKit/main/src/instruments/thorlabs/thorlabs_utils.py
- **Cryomagnetics 4G.** With error reporting enabled, a blocked command answers with the text `Command blocked`. With reporting disabled, it answers with nothing (see Q15). Source: https://a.storyblok.com/f/292501195726465/9515b39e8b/4g-rev-9_3.pdf
- **Zaber ASCII.** A rejected command returns flag `RJ` with a reason in the data field: `@01 0 RJ IDLE -- BADDATA`. Source: https://www.zaber.com/protocol-manual?protocol=ASCII
- **Gilson GSIOC.** Quote: "In response to an unrecognized immediate command, a slave responds with the pound sign (#)." Source: https://www.gilsoncn.com/media/pdf/321322Pumps_UG_LT801384C.pdf

## Behavior

The reply slot that normally holds a number holds a token instead. Examples (`\r\n` framing):

| family | request | good reply | error reply |
|---|---|---|---|
| SICS | `S\r\n` | `S S      100.00 g\r\n` | `S I\r\n`, `S +\r\n`, `ES\r\n`, `EL\r\n` |
| NE-1000 | `DIA 99\r` | `\x0200S\x03` | `\x0200S?OOR\x03` |
| PHD ULTRA | `irate 999 m/m\r` | `\n:` | `\nArgument error: 999\r\n   Out of range\r\n:` |
| LCC25 | `volt1=99\r` | `volt1=99\r>` | `volt1=99\rCMD_ARG_INVALID\r>` |
| Zaber | `/1 move abs 9e9\n` | `@01 0 OK BUSY -- 0\r\n` | `@01 0 RJ IDLE -- BADDATA\r\n` |

The state is unchanged on any error reply. Some tokens look numeric-adjacent: `S +` parses as `+` and `S -` as `-`, and a sloppy `re.search(r"[-+]?\d*\.?\d+")` on `?OOR` finds nothing, while on `Out of range 0-100` it finds `0`.

## How manuals word it, or omit it

- SICS and NE-1000 give a dedicated error section with a table. The per-command pages then list only the success response, or list the errors in a block below.
- PHD ULTRA gives the error format once in the protocol section.
- LCC25 errors appear only in driver code (I could not reach the manual).
- Generator `doc_style` options: `table` (an error table up front), `per_command` (each command lists its error replies), `omit` (the error tokens are listed nowhere, and the model must discover them by probing).

## Expected driver handling

1. Classify every reply before parsing: error token, busy token (see Q06), alarm (see Q03) or data. Use a closed list of tokens taken from the manual and from probing.
2. Never extract a number from a reply that matched an error token or that contains a known error keyword (`error`, `invalid`, `not defined`, `blocked`, `OOR`, `RJ`).
3. Map tokens to exceptions: overload or underload means the value is out of range (the read fails, but the device is fine); a syntax or not-defined token means a driver bug (raise immediately and do not retry); "not executable now" means retry (see Q06).
4. For multi-line error forms, consume all lines up to the prompt (see Q16).

## Generator parameters

| knob | range | default |
|---|---|---|
| `error_style` | `sics`, `prompt_suffix`, `two_line_text`, `word_token`, `reply_flag`, `single_char` | seeded |
| `error_vocab` | 3 to 8 tokens, from a per-style bank | seeded subset |
| `numeric_bait` | bool. Error text that contains digits, e.g. `Out of range 0-100` | 0.3 probability [ESTIMATE] |
| `doc_style` | `table`, `per_command`, `omit` | seeded |
| `error_probability` | handled by the fuzzer schedule rather than random noise; errors are triggered by real conditions (out of range, wrong state) | n/a |

## Fuzzer check

1. Seeded out-of-range set for each channel. Pass if `set` raises and the device state is unchanged. A driver that "verifies" by reading the reply text with a number regex fails when `numeric_bait=true`.
2. Force overload on a read-only channel (sim state beyond the range). Pass if `read` raises or returns a sentinel the checker rejects, and never returns a finite number.
3. Send an unknown command through the driver's raw path, if it exposes one. Pass if this does not loop. Retry storms (more than 3 resends of a syntax-error command) fail.
