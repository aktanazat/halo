# Instrument catalog

One JSON file per non-thermal instrument type, in the shared contract read by the randomizer builder.
Every command token, unit, range, status token and clear command comes from a cited driver library or vendor manual. `validate.py` checks the schema; run `python validate.py`.

Optional keys beyond the contract: `status_query_variants`, `error_query_variants`, `error_tokens`, `terminators`, `thermal_adjacent`. Safety-rule numbers are typical limits taken from the cited ranges; the generator should randomize inside them.

## Types

| Type | Sources | Channels | Dialects |
|---|---|---|---|
| balance | 3 | 3 | sics, terse |
| dc_power_supply | 7 | 4 | scpi, terse, terse_colon |
| digital_multimeter | 4 | 5 | scpi, legacy_gpib |
| electrometer | 4 | 4 | scpi, legacy_gpib |
| electronic_load | 4 | 6 | scpi |
| frequency_counter | 4 | 5 | scpi, legacy_gpib |
| function_generator | 4 | 5 | scpi |
| gaussmeter | 2 | 3 | scpi_short, scpi, terse |
| high_voltage_supply | 3 | 3 | binary_framed, terse |
| hplc_pump | 3 | 5 | terse_colon |
| laser_diode_driver | 4 | 5 | scpi_short, terse |
| lcr_meter | 4 | 5 | scpi, terse |
| lockin_amplifier | 4 | 7 | scpi_short, terse |
| magnet_power_supply | 5 | 5 | scpi, terse, legacy_gpib |
| mass_flow_controller | 4 | 5 | address_prefix, keyword_eq, binary_framed |
| motion_controller | 5 | 5 | address_prefix, terse |
| optical_power_meter | 5 | 5 | scpi, terse |
| peristaltic_pump | 4 | 4 | address_prefix, terse |
| pressure_controller | 3 | 5 | namur, terse |
| rf_signal_generator | 5 | 5 | scpi, legacy_gpib |
| shutter_filter_wheel | 2 | 5 | keyword_eq |
| source_meter | 5 | 5 | scpi |
| stepper_driver | 2 | 5 | address_prefix, terse |
| stirrer_shaker | 5 | 4 | namur, terse |
| syringe_pump | 4 | 4 | terse, address_prefix |
| vacuum_gauge_controller | 4 | 4 | address_prefix, binary_framed, terse |
| valve_controller | 5 | 4 | address_prefix, terse |

27 types.

## Dialect coverage

| Dialect | Types |
|---|---|
| address_prefix | 7: mass_flow_controller, motion_controller, peristaltic_pump, stepper_driver, syringe_pump, vacuum_gauge_controller, valve_controller |
| binary_framed | 3: high_voltage_supply, mass_flow_controller, vacuum_gauge_controller |
| keyword_eq | 2: mass_flow_controller, shutter_filter_wheel |
| legacy_gpib | 5: digital_multimeter, electrometer, frequency_counter, magnet_power_supply, rf_signal_generator |
| namur | 2: pressure_controller, stirrer_shaker |
| scpi | 12: dc_power_supply, digital_multimeter, electrometer, electronic_load, frequency_counter, function_generator, gaussmeter, lcr_meter, magnet_power_supply, optical_power_meter, rf_signal_generator, source_meter |
| scpi_short | 3: gaussmeter, laser_diode_driver, lockin_amplifier |
| sics | 1: balance |
| terse | 17: balance, dc_power_supply, gaussmeter, high_voltage_supply, laser_diode_driver, lcr_meter, lockin_amplifier, magnet_power_supply, motion_controller, optical_power_meter, peristaltic_pump, pressure_controller, stepper_driver, stirrer_shaker, syringe_pump, vacuum_gauge_controller, valve_controller |
| terse_colon | 2: dc_power_supply, hplc_pump |

Unused dialect names in `validate.py`: bang_query.

## Thermal-adjacent decisions for the team

Excluded outright: temperature controllers, chillers, baths, thermal streams, environmental chambers, cryostats and heater stages (e.g. pymeasure temptronic, thermotron, fluke7341, hcp tc038; Lakeshore 3xx; Oxford ITC; Huber; Julabo; Thermotek; Cryocon).

Kept, with the thermal part dropped (team to confirm):

- `electronic_load`: Rigol PS bit also covers over-temperature; kept as a generic shutdown only
- `high_voltage_supply`: Spellman XRV reports a temperature monitor and X-ray filament preheat; dropped
- `laser_diode_driver`: drivers bundle a TEC loop (TEC, tecon, rtset, :TEMP:SET); all dropped
- `laser_diode_driver`: Koheron tprot thermal protection flag dropped
- `magnet_power_supply`: persistent switch heater (PSwitch, H1/H0) is a heater; keep as on/off only
- `magnet_power_supply`: superconducting magnets sit in a cryostat; no temperature channel kept
- `mass_flow_controller`: Hastings TEMP query and G22 reference temperature dropped
- `pressure_controller`: CVC3000 coolant valve error and Vapourtec EBPR temperature field dropped
- `pressure_controller`: Mensor gas temperature head-correction entry dropped
- `stirrer_shaker`: IKA RCT and Heidolph MR hotplates: heater channels (OUT_SP_1, START_1) dropped
- `stirrer_shaker`: IKA IN_PV_3 (internal PT1000) dropped
- `stirrer_shaker`: Heidolph 'Motor Temperature!' kept as a fault message only
- `vacuum_gauge_controller`: ion gauge degas heats the filament; never a setpoint
- `ph_meter`/`conductivity_meter` were not added: Orion Star replies carry a temperature field and Atlas EZO has a temperature-compensation command; decide whether to keep them with that field fixed.
- `optical_power_meter`: thermopile heads measure optical power via heat; no temperature channel is kept.
- Lake Shore 421 gaussmeter is kept (field only) although the vendor is known for temperature controllers.

## Not yet covered

oscilloscope (scalar), monochromator, pH and conductivity meters, potentiostat, centrifuge. Pages for several are saved under `/private/var/tmp/m2d-rand/` (Sutter Lambda 10-3, Uniblitz VMM-D3, SMC100, Orion Star A, Atlas EZO, pyLabLib Thorlabs serial).
