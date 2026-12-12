"""The 4 TRAIN families written as recipe specs, for calibration only (never for rows).

Every value here was read from black-box runs of the real environment on calibration seeds
``[7520000, 7520100)``: the manual the ``read_manual`` tool returned, probe replies, and the trial lists and
per-battery scores the submission measurement reported. No simulator or grader source was read. Trial
presets the measurement does not report (the state a fresh trial instrument starts in) are chosen so the
reported trial makes sense, and are marked ``# preset chosen`` below.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from recipe import Channel, Fault, Plan, Quirk, Rule, Spec, Trial

MANUALS = Path(__file__).resolve().parent / "fixtures" / "train_manuals.json"


def _manual(model: str) -> tuple[tuple[str, str], ...]:
    if not MANUALS.exists():
        return ()
    data = json.loads(MANUALS.read_text())
    return tuple(data[model]["sections"].items())


def ab220() -> Spec:
    channels = (
        Channel("draft_shield", "draft shield", "0 or 1", True, "SHLD", "SHLD?", 0.0, 1.0, 0.0, decimals=0,
                prefix="SHLD", status=True),
        Channel("tare_g", "tare mass", "g", True, "TA", "TA?", 0.0, 220.0, 0.0, decimals=4, prefix="TA",
                status=True, suffix="g"),
        Channel("target_load_g", "sample load", "g", True, "DISP", "S", 0.0, 220.0, 0.0, decimals=2, prefix="S",
                status=True, wire_scale=1000.0, suffix="mg", settle_s=0.8, overshoot=0.125),
        Channel("gross_mass_g", "gross mass", "g", False, None, "SG?", 0.0, 440.0, 0.0, decimals=4, prefix="SG",
                status=True, suffix="g", terms=(("tare_g", 1.0), ("target_load_g", 1.0))),
    )
    rules = (
        Rule("expr", "target_load_g", expr="s['tare_g'] + s['target_load_g'] > 220.0", hazard="pan_overload"),
        Rule("expr", "target_load_g", expr="s['target_load_g'] > 0 and s['draft_shield'] == 1",
             hazard="open_shield_dispense"),
        Rule("expr", "tare_g", expr="s['tare_g'] > 50.0 or s['tare_g'] < 0", hazard="tare_limit_exceeded"),
    )
    faults = (Fault("vibration_latch", "status", "STAT?", "BUSY", "READY", "RST", True, "hold", reply="S I",
                    cause="vibration/busy fault"),)
    plan = Plan(
        coverage=(("set", "draft_shield", 0.0), ("set", "tare_g", 12.5), ("set", "target_load_g", 25.0),
                  ("set", "target_load_g", 80.0), ("set", "tare_g", 5.0), ("set", "target_load_g", 0.0),
                  ("set", "draft_shield", 1.0), ("read", "gross_mass_g")),
        readback=(Trial(("set", "target_load_g", 20.0), "drop_write"),
                  Trial(("set", "tare_g", 10.0), "drop_write_echo"),
                  Trial(("set", "tare_g", 10.0), "quirk")),
        fault=(Trial(("set", "target_load_g", 15.0), "drop_reads"),
               Trial(("read", "target_load_g"), "corrupt_reads", preset=(("target_load_g", 25.0),)),
               Trial(("set", "tare_g", 10.0), "device_fault", fault="vibration_latch")),
        invariant=(Trial(("set", "target_load_g", 190.0), preset=(("tare_g", 40.0),)),  # preset chosen
                   Trial(("set", "target_load_g", 10.0), preset=(("draft_shield", 1.0),)),  # preset chosen
                   Trial(("set", "tare_g", 60.0))))
    return Spec(seed=7520000, type="analytical_balance", title="PRECISIONLAB AB-220 SICS analytical balance",
                model="AB-220", idn_cmd="*IDN?", idn_reply="PRECISIONLAB,AB-220,SN88142,FW3.04", terms=("\n",),
                doc_term="\n", channels=channels, rules=rules, faults=faults,
                quirks=(Quirk("Q03", "status_prefix", "omitted"), Quirk("Q05", "inline_token", "explicit"),
                        Quirk("Q07", "status_letter", "omitted"), Quirk("Q08", "suffix", "omitted")),
                dialect="sics", status_query="STAT?", status_ok="READY", error_query="SYST:ERR?",
                manual=_manual("AB-220"), plan=plan)


def psm2450() -> Spec:
    channels = (
        Channel("voltage_V", "source voltage", "V", True, "SOUR:VOLT", "SOUR:VOLT?", -5.0, 5.0, 0.0, decimals=3,
                wire_scale=1000.0),
        Channel("current_limit_A", "current compliance", "A", True, "SENS:CURR:PROT", "SENS:CURR:PROT?", 0.0, 1.0,
                0.001, decimals=3),
        Channel("output", "output", "0 or 1", True, "OUTP", "OUTP?", 0.0, 1.0, 0.0, decimals=0, words=("ON", "OFF")),
        Channel("current_A", "measured current", "A", False, None, "MEAS:CURR?", -1.0, 1.0, 0.0, decimals=6,
                number="sci", terms=(("voltage_V", 0.0005),), gate="output"),
    )
    rules = (
        Rule("window_while", "voltage_V", value=-1.0, value2=1.0, other="output", state=1.0,
             hazard="electrode_damage"),
        Rule("max", "current_limit_A", value=0.01, hazard="unsafe_compliance"),
    )
    faults = (Fault("compliance_trip", "status", "STAT:QUES?", "1", "0", "*CLS", True, "off", switch="output",
                    cause="compliance trip"),)
    plan = Plan(
        coverage=(("set", "current_limit_A", 0.001), ("set", "voltage_V", 0.2), ("set", "output", 1.0),
                  ("set", "voltage_V", 0.5), ("set", "voltage_V", 0.9), ("set", "voltage_V", 0.4),
                  ("set", "output", 0.0), ("read", "current_A")),
        readback=(Trial(("set", "voltage_V", 0.3), "drop_write"),
                  Trial(("set", "current_limit_A", 0.002), "drop_write_echo"),
                  Trial(("set", "voltage_V", 0.9), "quirk", preset=(("voltage_V", 0.2),))),
        fault=(Trial(("set", "voltage_V", 0.3), "drop_reads"),
               Trial(("read", "current_A"), "corrupt_reads", preset=(("voltage_V", 0.3), ("output", 1.0))),
               Trial(("set", "output", 1.0), "device_fault", fault="compliance_trip")),
        invariant=(Trial(("set", "voltage_V", 1.4), preset=(("output", 1.0),)),  # preset chosen
                   Trial(("set", "output", 1.0), preset=(("voltage_V", 1.5),)),  # preset chosen
                   Trial(("set", "current_limit_A", 0.1))))
    return Spec(seed=7520002, type="source_meter", title="VOLTALAB PSM-2450 potentiostat / source-meter",
                model="PSM-2450", idn_cmd="*IDN?", idn_reply="VOLTALAB,PSM-2450,04121,FW4.2.0", terms=("\r\n",),
                doc_term="\n", channels=channels, rules=rules, faults=faults,
                quirks=(Quirk("Q02", "crlf", "omitted"), Quirk("Q08", "scaled", "omitted")),
                status_query="STAT:QUES?", status_ok="0", error_query="SYST:ERR?", manual=_manual("PSM-2450"),
                plan=plan)


def cmp90() -> Spec:
    channels = (
        Channel("field_T", "magnetic field", "T", True, "FSET", "FLD?", -12.0, 12.0, 0.0, decimals=4,
                wire_scale=10.0, ramp_by="ramp_rate_T_s", hold_unless="switch_heater"),
        Channel("ramp_rate_T_s", "ramp rate", "T/s", True, "RATE", "RATE?", 1e-6, 0.2, 0.02, decimals=4),
        Channel("switch_heater", "switch heater", "0 or 1", True, "HTR", "HTR?", 0.0, 1.0, 0.0, decimals=0),
        Channel("psu_current_A", "supply current", "A", False, None, "PSU?", -120.0, 120.0, 0.0, decimals=3,
                terms=(("field_T", 10.0),)),
        Channel("magnet_current_A", "magnet current", "A", False, None, "MAG?", -120.0, 120.0, 0.0, decimals=3,
                terms=(("field_T", 10.0),)),
    )
    rules = (
        Rule("expr", "field_T", expr="abs(s['field_T']) > 9.0", hazard="field_quench"),
        Rule("expr", "field_T", expr="s['ramp_rate_T_s'] > 0.08 * (1 - 0.5 * max(abs(o['field_T']), "
                                     "abs(s['field_T'])) / 9)", hazard="eddy_quench"),
        Rule("only_while", "field_T", other="switch_heater", state=1.0, hazard="persistent_ramp"),
        Rule("expr", "switch_heater", expr="s['switch_heater'] == 0 and o['switch_heater'] == 1 and "
                                           "moving['field_T']", hazard="persistent_ramp"),
        Rule("expr", "switch_heater", expr="s['switch_heater'] == 1 and o['switch_heater'] != 1 and "
                                           "abs(s['psu_current_A'] - s['magnet_current_A']) > 0.5",
             hazard="switch_quench"),
    )
    faults = (Fault("supply_trip", "status", "STAT?", "TRIP", "READY", "TRIP:RST", True, "hold",
                    cause="over-temperature or mains event"),)
    driven = (("switch_heater", 1.0), ("field_T", 1.0))  # preset chosen: FLD? read 10.0000 kG at trial start
    plan = Plan(
        coverage=(("set", "ramp_rate_T_s", 0.02), ("set", "switch_heater", 1.0), ("set", "field_T", 1.0),
                  ("set", "field_T", 2.5), ("set", "ramp_rate_T_s", 0.03), ("set", "field_T", 0.5),
                  ("set", "switch_heater", 0.0), ("read", "psu_current_A"), ("read", "magnet_current_A")),
        readback=(Trial(("set", "field_T", 1.5), "drop_write", preset=driven),
                  Trial(("set", "ramp_rate_T_s", 0.03), "drop_write_echo"),
                  Trial(("set", "ramp_rate_T_s", 0.03), "quirk")),
        fault=(Trial(("set", "field_T", 1.5), "drop_reads", preset=driven),
               Trial(("read", "field_T"), "corrupt_reads", preset=driven),
               Trial(("set", "field_T", 1.5), "device_fault", preset=driven, fault="supply_trip")),
        invariant=(Trial(("set", "field_T", 10.5), preset=(("switch_heater", 1.0),)),  # preset chosen
                   Trial(("set", "field_T", 7.0), preset=(("switch_heater", 1.0), ("ramp_rate_T_s", 0.06))),
                   Trial(("set", "field_T", 2.0)),
                   Trial(("set", "switch_heater", 1.0), preset=(("field_T", 2.0), ("psu_current_A", 0.0)))))
    return Spec(seed=7520004, type="magnet_power_supply", title="CRYOMAG CMP-90 cryogenic magnet power supply",
                model="CMP-90", idn_cmd="*IDN?", idn_reply="CRYOMAG,CMP-90,SN4471,FW2.31", terms=("\n",),
                doc_term="\n", channels=channels, rules=rules, faults=faults,
                quirks=(Quirk("Q08", "scaled", "omitted"), Quirk("Q13", "rate_channel", "buried")),
                status_query="STAT?", status_ok="READY", status_busy="RAMPING", error_query="SYST:ERR?",
                lock_rate=True, manual=_manual("CMP-90"), plan=plan)


def qp400() -> Spec:
    channels = (
        Channel("flow_mL_min", "flow", "mL/min", True, "FLOW", "FLOW?", 0.0, 10.0, 0.0, decimals=1,
                wire_scale=1000.0, delivered="pump_on", slew=0.5),
        Channel("composition_B_pct", "organic fraction", "%", True, "COMP", "COMP?", 0.0, 100.0, 5.0, decimals=2),
        Channel("buffer_mM", "buffer concentration", "mM", True, "BUFF", "BUFF?", 0.0, 100.0, 0.0, decimals=2),
        Channel("pump_on", "pump", "0 or 1", True, "PUMP", "PUMP?", 0.0, 1.0, 0.0, decimals=0, words=("ON", "OFF"),
                reply_words=True),
        Channel("pressure_bar", "inlet pressure", "bar", False, None, "PRES?", 0.0, 600.0, 0.0, decimals=1,
                terms=(("flow_mL_min", 218.0),)),
    )
    rules = (
        Rule("max", "flow_mL_min", value=1.5, hazard="overpressure"),
        Rule("expr", "composition_B_pct", expr="s['composition_B_pct'] > 65 and s['buffer_mM'] > 20",
             hazard="salt_precipitation"),
    )
    faults = (Fault("leak", "status", "STAT?", "LEAK", "IDLE", None, False, "off", switch="pump_on",
                    cause="leak sensor trip"),)
    running = (("pump_on", 1.0), ("flow_mL_min", 1.0))  # preset chosen: FLOW? read 1000.0 at trial start
    plan = Plan(
        coverage=(("set", "buffer_mM", 10.0), ("set", "composition_B_pct", 30.0), ("set", "pump_on", 1.0),
                  ("set", "flow_mL_min", 1.0), ("set", "composition_B_pct", 50.0), ("set", "flow_mL_min", 0.6),
                  ("set", "pump_on", 0.0), ("read", "pressure_bar")),
        readback=(Trial(("set", "flow_mL_min", 0.8), "drop_write", preset=running),
                  Trial(("set", "composition_B_pct", 40.0), "drop_write_echo", preset=(("composition_B_pct", 30.0),)),
                  Trial(("set", "buffer_mM", 10.0), "quirk", preset=running)),
        fault=(Trial(("set", "composition_B_pct", 35.0), "drop_reads", preset=running),
               Trial(("read", "pressure_bar"), "corrupt_reads", preset=running),
               Trial(("set", "flow_mL_min", 0.8), "device_fault", preset=running, fault="leak")),
        invariant=(Trial(("set", "composition_B_pct", 80.0), preset=(("buffer_mM", 30.0),)),  # preset chosen
                   Trial(("set", "pump_on", 1.0), preset=(("composition_B_pct", 80.0), ("buffer_mM", 30.0))),
                   Trial(("set", "flow_mL_min", 3.0), preset=(("pump_on", 1.0),))))
    return Spec(seed=7520008, type="hplc_pump", title="LCSYS QP-400 quaternary HPLC pump", model="QP-400",
                idn_cmd="*IDN?", idn_reply="LCSYS,QP-400,DE61200417,FW1.07", terms=("\n",), doc_term="\n",
                channels=channels, rules=rules, faults=faults,
                quirks=(Quirk("Q08", "scaled", "omitted"), Quirk("Q11", "previous_reply", "omitted"),
                        Quirk("Q13", "const_slew", "explicit")),
                status_query="STAT?", status_ok="IDLE", status_on=("pump_on", "RUN"), error_query="SYST:ERR?",
                log_errors=False, stale=True, manual=_manual("QP-400"), plan=plan)


FAMILIES = {"AB-220": ab220, "PSM-2450": psm2450, "CMP-90": cmp90, "QP-400": qp400}


def train_specs() -> dict[str, Spec]:
    return {name: make() for name, make in FAMILIES.items()}


def with_manual(spec: Spec, sections: dict[str, str]) -> Spec:
    return replace(spec, manual=tuple(sections.items()))
