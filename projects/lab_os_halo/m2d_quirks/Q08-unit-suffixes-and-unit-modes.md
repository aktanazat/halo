# Q08 Unit suffixes, unit modes and units that change behind the driver's back

Category: unit suffixes and scale prefixes

## Real-world evidence

- **Cryomagnetics 4G magnet supply.** `IMAG?` replies `<Magnet Current> <Units>`, for example `87.9350 A`, "in the present units". `UNITS A|G` selects amps or gauss. Quote: "Units may be set to Amps or Gauss. The unit will autorange to display Gauss, Kilogauss or tesla." So the scale prefix of the reply follows the magnitude. Source: 4G manual, IMAG? and UNITS, https://a.storyblok.com/f/292501195726465/9515b39e8b/4g-rev-9_3.pdf
- **American Magnetics 430.** Field units are kilogauss or tesla. Quote: "The selected option also applies to remote interface commands. The default setting is kilogauss." Source: AMI 430 manual, https://www.americanmagnetics.com/support/manuals/mn-4Q06125PS-430.pdf
- **New Era NE-1000.** Volume queries reply `<float> <volume units>`. Quote: "Setting the syringe diameter also sets the units for "Volume to be Dispensed" and "Volume Dispensed"." So a `DIA` set silently changes the unit, mL vs µL, of later `VOL` replies. Rate replies carry `UM`, `MM`, `UH` or `MH` (µL/min, mL/min, µL/h, mL/h). Source: https://www.syringepump.com/download/NE-1000%20Syringe%20Pump%20User%20Manual.pdf
- **Harvard PHD ULTRA.** Rates carry compound unit suffixes in both directions, for example `12irat 3.2 u/m`. Source: https://www.harvardapparatus.com/media/manuals/Product%20Manuals/PHD%20ULTRA%20Manual-70-3xxx_5419-002REV1.0.pdf
- **MT-SICS.** Weight replies carry the display unit (`12.34 lb` in the manual's own examples). The `SU`/`SIU` variants use the display unit, while `S`/`SI` use the "unit actually set". Source: https://www.mt.com/dam/P5/labtec/12_Publications/02_Documents/MA_MT-SICS_RM_en_30572180A.pdf
- **Pfeiffer TPG 36x.** The opposite case: the reply carries no unit at all. Values are "[in current pressure unit]", set by `UNI` (mbar, Torr, Pa, micron, hPa, V). Source: https://www.ajvs.com/library/Pfeiffer_Operating_instructions_TPG361_TPG362_SingleGauge_DualGauge_Controller_Communication_Protocol.pdf
- **Keithley 2400 Series.** SCPI readings use exponent notation (`+1.000000E-03`), so milliamps arrive as `E-03`, not as an `m` prefix. Source: https://download.tek.com/manual/2400S-900-01_K-Sep2011_User.pdf

## Behavior

The simulator stores the canonical value in SI and formats it on output:

```
UNITS A      ;  IMAG?  ->  87.9350 A\r\n
UNITS G      ;  IMAG?  ->  7.6058 kG\r\n            (coil constant 0.0865 kG/A)
DIA 4.78     ;  VOL?   ->  \x0200S2.500ML\x03
DIA 1.0      ;  VOL?   ->  \x0200S2500UL\x03         same volume, new unit, set by DIA
UNI,1        ;  PR1    ->  0,7.5006E+02               (Torr, no unit in the reply)
```

Variants:

- `suffix_attached`: `87.9350A` (no space)
- `si_prefix`: `12.5 mA`, `12.5 uA`, `12.5 µA`, with the micro sign encoded as `u`, `µ` (U+00B5) or `μ` (U+03BC)
- `compound`: `u/m`, `ml/hr`, `MH`
- `implicit`: no unit, the value follows a settable mode
- `exponent_only`: `+1.250000E-02`

Unit changes happen through an explicit unit command, through a side effect of another set (`DIA`, range changes), or through a front-panel action (seeded event) that a remote driver cannot see.

## How manuals word it, or omit it

- The reply format line shows the suffix. The side effect (`DIA` sets the volume units) sits in the description of a different command.
- Implicit units (TPG) appear once, as "[in current pressure unit]", without saying where the unit is set.
- Default unit after reset: AMI 430 states it; many manuals do not.

## Expected driver handling

1. Parse value and unit with a regex that tolerates an optional space and case differences, and that accepts `u`, `µ` and `μ`.
2. Convert to the channel's documented unit with an explicit table. On an unknown unit, raise; do not assume.
3. At init, set the unit mode explicitly, and re-set it after any command documented to change it (or after a reset).
4. For implicit-unit families, query the unit mode before trusting values, or pin it at init and re-check it periodically.
5. Verify a set by converting the read-back to the same unit as the target before comparing.

## Generator parameters

| knob | range | default |
|---|---|---|
| `unit_style` | `suffix_space`, `suffix_attached`, `si_prefix`, `compound`, `implicit`, `exponent_only` | seeded |
| `micro_encoding` | `u`, `µ`, `μ` | seeded |
| `unit_case` | `as_documented`, `upper`, `lower` | seeded |
| `unit_side_effects` | 0 to 2 (command X changes unit of channel Y) | 1 with P=0.4 [ESTIMATE] |
| `panel_unit_change_events` | seeded schedule, 0 to 1 | 0 |
| `default_unit_documented` | bool | P=0.6 |
| `auto_prefix` | bool; reply prefix follows magnitude (`950 uA` vs `1.2 mA`) | P=0.3 |

## Fuzzer check

1. With `auto_prefix=true`, set values that cross decades (0.9 mA, 1.1 mA, 9 µA). Pass if every `read` returns the value in the documented unit within tolerance. Fail on 1000x errors.
2. Side-effect case: `set(diameter, d2)`, then `read(volume)`. Pass if the returned volume equals the device's SI volume converted to the documented unit.
3. Inject a panel unit change between two reads. Pass if the second read is still correct, either because the driver re-pinned the unit or because it converted the new unit.
4. Known-bad: `float(reply.split()[0])` passes step 1 only when no prefix changes and fails steps 2 and 3.
