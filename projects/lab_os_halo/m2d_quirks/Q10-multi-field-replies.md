# Q10 Multi-field replies whose layout depends on configuration

Category: reply format by mode

## Real-world evidence

- **Keithley 2400.** `:READ?`, `:FETCh?` and `:MEASure?` return the elements selected by `:FORMat:ELEMents` (VOLT, CURR, RES, TIME, STAT) as a comma-separated list. Unselected or unmeasured slots hold `+9.91e37`. Quote: "You can specify from one to all five elements." Source: 2400 User's Manual, "Data elements", https://download.tek.com/manual/2400S-900-01_K-Sep2011_User.pdf
- Keithley also notes that which element holds a measurement depends on the source and measure mode. Quote: "If the SourceMeter is instead programmed to Source V and Measure V, the voltage reading will be the V-Measure reading (not the programmed V-Source value)." Same source, :FETCh?.
- **Cryomagnetics 4G.** Compound commands return compound replies. Quote: "Responses to each subcommand are separated by semicolons." Example: `*IDN?;*ESE 12;*ESE?` returns `Cryomagnetics,4G,2239,1.14,245;12`. Source: https://a.storyblok.com/f/292501195726465/9515b39e8b/4g-rev-9_3.pdf
- **Pfeiffer TPG 362.** `PRX` returns both gauges, `b,sx.xxxxEsxx,c,sy.yyyyEsyy`, so a status and a value per channel. Source: https://www.ajvs.com/library/Pfeiffer_Operating_instructions_TPG361_TPG362_SingleGauge_DualGauge_Controller_Communication_Protocol.pdf
- **Zaber ASCII.** A device-level query returns one value per axis, with `NA` for axes that lack the setting, as in the manual's example `@01 0 OK IDLE -- 12345 NA 0`. Source: https://www.zaber.com/protocol-manual?protocol=ASCII
- **MT-SICS.** `SIX1` returns gross, net and tare in one reply (command list in the MA manual). Source: https://www.mt.com/dam/P5/labtec/12_Publications/02_Documents/MA_MT-SICS_RM_en_30572180A.pdf
- **pymeasure Keithley 2400 discussion #466.** A user reads sweep data over RS-232 with `:FETCh?` and asks how to enlarge it. This shows that long comma lists are the normal read path. Source: https://github.com/pymeasure/pymeasure/discussions/466

## Behavior

```
:FORM:ELEM VOLT,CURR\n     ; :READ?\n  ->  +5.000000E+00,+1.234567E-03\n
:FORM:ELEM CURR\n          ; :READ?\n  ->  +1.234567E-03\n
(after *RST: all five)       :READ?\n  ->  +5.000000E+00,+1.234567E-03,+9.910000E+37,+1.234560E+02,+2.150800E+04\n
PRX\r\n -> \x06\r\n ; \x05 -> 0,1.2000E-03,5,2.0000E-02\r\n
/get pos\n  ->  @01 0 OK IDLE -- 153600 NA\r\n
```

The rules that break drivers:

1. Element order can be fixed by the device rather than by the order the host sends. [ASSUMPTION: the Keithley pages I read list the elements in V, I, R, TIME, STAT order but do not state whether the host's order matters. Seed both behaviours.]
2. A reset may restore the default element list, so a driver that configured elements once at init gets a different layout afterwards. [ASSUMPTION: typical SCPI `*RST` behaviour, not verified on a page I read.]
3. Separators: `,` (SCPI), `;` (compound), whitespace (Zaber), mixed `status,value` pairs.
4. Empty or NA slots.

## How manuals word it, or omit it

- Keithley: the order rule and the NaN filler are in the FORMat chapter, while `READ?` points to it by cross-reference only.
- 4G: the semicolon rule is in the general syntax section.
- Generated manuals should vary between `explicit_layout` (a field table at the query), `cross_ref` (the layout lives in another section) and `example_only` (one example reply, no table).

## Expected driver handling

1. Configure the layout explicitly at init and after any reset, or query the layout (`:FORM:ELEM?`) and build the index map from the reply.
2. Index fields by name through that map, never by a fixed position learned from one example.
3. Validate the field count. On a mismatch, re-query the layout once, then raise.
4. Apply Q09 sentinel checks to the selected field.
5. Send one query per line unless the manual guarantees compound replies.

## Generator parameters

| knob | range | default |
|---|---|---|
| `layout_style` | `scpi_elements`, `semicolon_compound`, `status_value_pairs`, `per_axis_ws` | seeded |
| `element_bank` | 2 to 6 named fields per multi-field query | seeded |
| `order_rule` | `device_fixed`, `host_order` | `device_fixed` P=0.7 [ESTIMATE] |
| `default_after_reset` | `all_elements`, `first_only` | `all_elements` |
| `na_token` | `+9.91E+37`, `NA`, empty string | per style |
| `doc_style` | `explicit_layout`, `cross_ref`, `example_only` | seeded |

## Fuzzer check

1. The driver configures elements, the fuzzer injects `*RST` (power-cycle event), and then the driver calls `read(current)`. Pass if the returned value equals the device current. Fail if it returns the voltage (index 0) or 9.91e37.
2. With `order_rule=device_fixed`, the driver requests `CURR,VOLT`. Pass if `read(voltage)` and `read(current)` are both correct.
3. Zaber-style `NA` in one axis: pass if reading the other axis is correct and reading the NA axis raises.
