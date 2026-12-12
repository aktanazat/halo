# Q17 ACK/NAK then ENQ: queries that take two exchanges

Category: handshakes (ACK/NAK, ENQ)

## Real-world evidence

- **Pfeiffer TPG 361/362 gauge controllers.** Quote: "After each ASCII string, the HOST must wait for a report signal (<ACK><CR><LF> or <NAK> <CR><LF>)." Quote: "<ENQ> must be transmitted to request the transmission of an ASCII string. Additional strings, according to the last selected mnemonic, are read out by repetitive transmission of <ENQ>." And: "If <ENQ> is received without a valid request, the ERROR word is transmitted." Source: TPG 36x Communication Protocol BG 5510 BEN, section 1.3, https://www.ajvs.com/library/Pfeiffer_Operating_instructions_TPG361_TPG362_SingleGauge_DualGauge_Controller_Communication_Protocol.pdf
- The same scheme is in the older **Pfeiffer TPG 256 A** manual (saved and searched). Source: https://www.elettra.eu/images/Documents/Materials%20Science/manuals/download/TPG256A.pdf
- **Pfeiffer ETX.** Quote: "<ETX> (CTRL C) clears the input buffer in the TPG 36x." Same source as the initial bullet.
- **Gilson GSIOC.** Immediate commands: the master sends ACK (0x06) after each character until it receives a character with the high bit set. Quote: "If the character's value is less than 128, it responds to the slave with an ACK character (06 hexa-decimal)." Source: https://www.gilsoncn.com/media/pdf/321322Pumps_UG_LT801384C.pdf
- **Hamilton PSD/6 OEM protocol.** Uses sequence numbers with a repeat bit so that a resent command is acknowledged but not run twice. Quote: "If the command was already received the pump acknowledges the command but does not execute it." Source: https://www.duratec.de/images/produkte/psd6/en/HAMILTON-PSD6-manual-en.pdf

## Behavior

```
host:  PR1\r\n
dev:   \x06\r\n                      ACK: mnemonic accepted, nothing measured yet
host:  \x05                          ENQ (single byte, no terminator)
dev:   0,8.3400E-03\r\n
host:  \x05                          ENQ again
dev:   0,8.3100E-03\r\n              a fresh value for the same mnemonic
host:  XYZ\r\n
dev:   \x15\r\n                      NAK: unknown mnemonic
host:  \x05
dev:   ERROR word, e.g. 0001\r\n     ("If <ENQ> is received without a valid request")
host:  UNI,1\r\n  -> \x06\r\n        a set is complete after ACK; ENQ then returns the new setting
```

Mapping onto the M2D io contract: `io.query("PR1\r\n")` returns `"\x06"` (or `"\x06\r"` depending on stripping). The driver must then call `io.query("\x05")` to get the data. A driver that parses the initial reply sees a control character.

State: the device remembers `last_mnemonic`. ENQ without a prior accepted mnemonic gives the ERROR word. Any other character received cancels it. The ETX byte (0x03) flushes the input buffer.

## How manuals word it, or omit it

- Pfeiffer describes it once, in a protocol section with arrow diagrams. Every mnemonic page then repeats `Transmit: ... Receive: <ACK><CR><LF> Transmit: <ENQ> Receive: ...`.
- In generated manuals, the variant `doc_style=protocol_section_only` drops the per-mnemonic repetition, and the model must apply the rule globally.

## Expected driver handling

1. Implement a `_xfer(mnemonic)` helper: send the mnemonic, expect ACK; on NAK raise a protocol error; on ACK send ENQ and return the data line.
2. For sets, ACK alone is the acknowledgement. Still verify by a following query.
3. On anything other than ACK or NAK (garbage, an empty reply), send ETX to flush and retry the whole exchange once.
4. Never send ENQ blindly as a "read" without the mnemonic beforehand.

## Generator parameters

| knob | range | default |
|---|---|---|
| `handshake` | `ack_enq`, `ack_only_for_sets` (ACK for sets, direct reply for queries), `none` | seeded, `ack_enq` P=0.15 [ESTIMATE: rare outside vacuum gauges, but nearly universal in them] |
| `ack_bytes` / `nak_bytes` | `\x06`, `\x15`, optionally ASCII `ACK`/`NAK` | control chars |
| `ack_terminator` | `\r\n`, none | `\r\n` |
| `enq_repeats_fresh` | bool; repeated ENQ triggers a new measurement | true |
| `flush_byte` | `\x03`, null | `\x03` |
| `doc_style` | `per_mnemonic`, `protocol_section_only` | seeded |

## Fuzzer check

1. Fixed seed, `handshake=ack_enq`. 10 `read(ch)` against known values. Pass if all are correct. Known-bad (`float(io.query("PR1\r\n"))`) fails on the initial one.
2. Fault: corrupt one ACK into an empty reply (`""`). Pass if the driver recovers (ETX then retry) and returns the correct value, or raises. Fail on returning a stale or garbage value.
3. Sets: 10 `set` calls with the device NAKing one seeded set (out-of-range parameter). Pass if exactly that one raises.
