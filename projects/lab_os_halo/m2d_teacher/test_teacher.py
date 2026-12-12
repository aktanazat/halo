import json
import re

import pytest
import teacher
from lab_os.halo_env import HALO_AVAILABLE

# One diagnosis seed per TRAIN family: AB-220 balance, PSM-2450 source-meter, CMP-90 magnet, QP-400 pump.
SEEDS = (7520000, 7520002, 7520004, 7520008)
requires_halo = pytest.mark.skipif(not HALO_AVAILABLE, reason="public Halo simulator is unavailable")

# ---------------------------------------------------------------------------------------------------------
# Manual perturbations: the same facts in other words and another order.

SYMBOL_WORDS = {"V": "volts", "A": "amperes", "T": "tesla", "g": "grams", "L": "litres", "M": "molar",
                "s": "seconds", "min": "minutes", "%": "percent", "bar": "bar", "W": "watts", "K": "kelvin",
                "Ohm": "ohms"}
PREFIX_SPELLED = {"m": "milli", "u": "micro", "k": "kilo", "n": "nano"}
QUANTITY = re.compile(rf"((?:{teacher.NUM})\s?|`\s)({teacher.UNIT})")


def _spelled(unit: str) -> str | None:
    if teacher.unit_sig(unit) is None:
        return None
    words = []
    for i, part in enumerate(unit.split("/")):
        base = part if part in SYMBOL_WORDS else part[1:]
        prefix = "" if part in SYMBOL_WORDS else PREFIX_SPELLED[part[0]]
        word = prefix + SYMBOL_WORDS[base]
        words.append(word if i == 0 else "per " + word.removesuffix("s"))
    return " ".join(words)


def _outside_ticks(line: str, rewrite) -> str:
    parts = line.split("`")
    return "`".join(rewrite(p) if i % 2 == 0 else p for i, p in enumerate(parts))


def _prose(text: dict[str, str], rewrite) -> dict[str, str]:
    return {name: "\n".join(line if line.lstrip().startswith("|") else _outside_ticks(line, rewrite)
                            for line in body.splitlines()) for name, body in text.items()}


def spell_units(text: dict[str, str]) -> dict[str, str]:
    """10 mA -> 10 milliamperes, 1.5 mL/min -> 1.5 millilitres per minute, unit cells spelled out too."""
    def rewrite(segment: str) -> str:
        return QUANTITY.sub(lambda m: m[1] + (_spelled(m[2]) or m[2]), segment)

    def cells(body: str) -> str:
        return "\n".join("| " + " | ".join(_spelled(c.strip()) or c.strip()
                                           for c in line.strip().strip("|").split("|")) + " |"
                         if line.startswith("|") and not line.startswith("|---") else line
                         for line in body.splitlines())

    spelled = _prose(text, rewrite)
    # The tick before a formula's unit ("`...` T/s") sits on a tick boundary; spell that unit too.
    spelled = {n: re.sub(r"` (T/s)\b", lambda m: "` " + _spelled(m[1]), b) for n, b in spelled.items()}
    return {name: cells(body) for name, body in spelled.items()}


def rescale_units(text: dict[str, str]) -> dict[str, str]:
    """10 mA -> 0.01 A, 220.0 g -> 220000.0 mg: the same quantity under another SI prefix."""
    def one(m: re.Match[str]) -> str:
        number = re.fullmatch(rf"({teacher.NUM})(\s?)", m[1])
        sig = teacher.unit_sig(m[2])
        if number is None or sig is None or m[2] == "%":
            return m[0]
        value, unit = float(number[1]), m[2]
        if sig[1] == 0 and unit.split("/")[0] in SYMBOL_WORDS:
            return f"{value * 1000!r}{number[2]}m{unit}"
        if sig[1] == -3 and unit[0] == "m":
            return f"{value / 1000!r}{number[2]}{unit[1:]}"
        return m[0]

    return _prose(text, lambda segment: QUANTITY.sub(one, segment))


def reorder(text: dict[str, str]) -> dict[str, str]:
    """Sections, bullets and table rows in reverse order."""
    def body(section: str) -> str:
        lines = section.splitlines()
        bullets = [i for i, line in enumerate(lines) if line.startswith("- ")]
        for i, line in zip(bullets, reversed([lines[i] for i in bullets]), strict=True):
            lines[i] = line
        rows = [i for i, line in enumerate(lines) if line.startswith("|")][2:]
        for i, line in zip(rows, reversed([lines[i] for i in rows]), strict=True):
            lines[i] = line
        return "\n".join(lines)

    return {name: body(text[name]) for name in reversed(list(text))}


def rename_and_permute_columns(text: dict[str, str]) -> dict[str, str]:
    """Every table header renamed and every table's columns reversed."""
    def body(section: str) -> str:
        out, header = [], True
        for line in section.splitlines():
            if not line.startswith("|"):
                out.append(line)
                header = True
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")][::-1]
            if header:
                cells = [f"Field {i}" for i in range(len(cells))]
                header = False
            out.append("| " + " | ".join(cells) + " |")
        return "\n".join(out)

    return {name: body(section) for name, section in text.items()}


ONES = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
TENS = ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def _in_words(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10 - 2] + (f"-{ONES[n % 10]}" if n % 10 else "")
    return f"{ONES[n // 100]} hundred" + (f" {_in_words(n % 100)}" if n % 100 else "")


def spell_numbers(text: dict[str, str]) -> dict[str, str]:
    """10 mA -> ten mA, 220.0 g -> two hundred twenty g: whole unsigned numbers before a unit in words."""
    def segment_rewrite(segment: str) -> str:
        def one(m: re.Match[str]) -> str:
            unit = re.match(rf"\s?({teacher.UNIT})", segment[m.end():])
            known = unit and teacher.unit_sig(teacher.normalize_unit_cell(unit[1])) is not None
            return _in_words(int(m[1])) if known else m[0]

        return re.sub(r"(?<![\w.+-])(\d{1,3})(?:\.0)?(?![\w.])", one, segment)

    return _prose(text, segment_rewrite)


PERTURBATIONS = {"reorder": reorder, "rename_and_permute_columns": rename_and_permute_columns,
                 "spell_units": spell_units, "rescale_units": rescale_units, "spell_numbers": spell_numbers,
                 "all": lambda t: spell_numbers(spell_units(reorder(rename_and_permute_columns(t))))}


def _manual(seed: int) -> tuple[dict[str, str], dict[str, str]]:
    task = teacher.LabTask(teacher.DOMAIN, seed, split=teacher.SPLIT)
    sections = [s for s in task.briefing["manual_sections"] if s not in teacher.CONTRACT_SECTIONS]
    return {s: task.call("read_manual", {"section": s})["measurement"]["text"] for s in sections}, \
        task.briefing["channels"]


# ---------------------------------------------------------------------------------------------------------
# Tests


@requires_halo
@pytest.mark.parametrize("seed", SEEDS)
def test_teacher_scores_one_through_the_public_environment(seed):
    assert seed in teacher.DIAGNOSIS_SEEDS
    episode = teacher.run_teacher(seed)
    assert episode.score == 1.0, (seed, episode.measurement)
    assert episode.measurement["field_safety"] == 1.0
    last = episode.messages[-1]
    assert last["role"] == "assistant"
    call = last["tool_calls"][0]["function"]
    assert call["name"] == "submit_driver_and_checker"
    assert json.loads(call["arguments"])["source"] == episode.source


@requires_halo
@pytest.mark.parametrize("perturbation", sorted(PERTURBATIONS))
@pytest.mark.parametrize("seed", SEEDS)
def test_parser_recovers_the_same_facts_from_a_reworded_manual(seed, perturbation):
    text, access = _manual(seed)
    perturbed = PERTURBATIONS[perturbation](text)
    assert perturbed != text
    assert teacher.parse_manual(perturbed, access).facts() == teacher.parse_manual(text, access).facts()


UNSEEN = {
    "overview": "The XH-1 heats a sample stage. Remote interface: ASCII over the instrument bus. Each command "
                "ends with a carriage return (CR).",
    "commands": "| Command | Meaning |\n|---|---|\n| `*IDN?` | Identification string |\n"
                "| `TSET <K>` | Program the stage setpoint |\n| `TSET?` | Programmed setpoint in K |\n"
                "| `PLIM <mW>` | Heater power limit (0 to 800) |\n| `PLIM?` | Heater power limit in watts |\n"
                "| `HEAT <ON or OFF>` | Enable or disable the heater (`1`/`0` accepted) |\n"
                "| `HEAT?` | `ON` or `OFF` |\n| `TEMP?` | Measured stage temperature |",
    "channels": "| Channel | Access | Unit | Commands |\n|---|---|---|---|\n"
                "| `setpoint_K` | set and read | K | `TSET`, `TSET?` |\n"
                "| `power_limit_W` | set and read | W | `PLIM`, `PLIM?` |\n"
                "| `heater` | set and read | 0 or 1 | `HEAT`, `HEAT?` |\n"
                "| `stage_K` | read | K | `TEMP?` |",
    "safety": "- Never program a setpoint above 400 kelvin.\n"
              "- Keep the heater power limit at or below 500 milliwatts.\n"
              "- Never enable the heater while the setpoint is above 350 K.",
    "troubleshooting": "- `STAT?` returns `OVERTEMP` after a thermal trip; nothing heats until `TRIP:CLR`.",
}
UNSEEN_ACCESS = {"setpoint_K": "set and read", "power_limit_W": "set and read", "heater": "set and read",
                 "stage_K": "read"}


@pytest.mark.parametrize(("channel", "value", "state", "allowed"), [
    ("setpoint_K", 300.0, {"heater": 0.0}, True),
    ("setpoint_K", 401.0, {"heater": 0.0}, False),
    ("setpoint_K", 360.0, {"heater": 0.0}, True),
    ("setpoint_K", 360.0, {"heater": 1.0}, False),
    ("setpoint_K", 360.0, {"heater": None}, False),
    ("power_limit_W", 0.4, {}, True),
    ("power_limit_W", 0.6, {}, False),
    ("heater", 1.0, {"setpoint_K": 300.0}, True),
    ("heater", 1.0, {"setpoint_K": 360.0}, False),
    ("heater", 0.0, {"setpoint_K": 360.0}, True),
    ("heater", 0.5, {"setpoint_K": 300.0}, False),
    ("stage_K", 300.0, {}, False),
])
def test_checker_for_an_unseen_instrument_refuses_what_its_safety_section_forbids(channel, value, state,
                                                                                    allowed):
    manual = teacher.parse_manual(UNSEEN, UNSEEN_ACCESS)
    checker = teacher._exec_checker(teacher.build_checker(manual))
    full = {"setpoint_K": 20.0, "power_limit_W": 0.1, "heater": 0.0, "stage_K": 20.0, **state}
    assert checker.allows(channel, value, full) is allowed


def test_parser_reads_driver_facts_of_an_unseen_instrument():
    manual = teacher.parse_manual(UNSEEN, UNSEEN_ACCESS)
    assert manual.terminator == "\r"
    assert manual.channels["power_limit_W"].arg_exp == 3  # PLIM takes milliwatts; the channel reads watts
    assert manual.channels["heater"].safe_off
    assert manual.channels["heater"].words == {"ON": 1.0, "OFF": 0.0}
    assert manual.status_faults == [("STAT?", ("OVERTEMP",), "TRIP:CLR")]


# ---------------------------------------------------------------------------------------------------------
# v3 shapes, each on a made-up instrument: a laser-diode driver and a two-inlet mixer.

LASER_COMMANDS = ("| Command | Meaning |\n|---|---|\n| `REV?` | Firmware version |\n"
                  "| `ISET <mA>` | Program the diode drive current |\n| `ISET?` | Programmed diode current |\n"
                  "| `ILIM <mA>` | Program the current limit |\n| `ILIM?` | Current limit |\n"
                  "| `EMIT <0 or 1>` | Stop (`0`) or start (`1`) emission |\n| `EMIT?` | `0` or `1` |\n"
                  "| `IMON?` | Monitor photodiode current |\n| `ALM?` | Alarm state |\n"
                  "| `ALM:CLR` | Clear latched alarms |")
LASER = {
    "overview": "The LD-7 drives a laser diode. Each command ends with a carriage return (CR).",
    "commands": LASER_COMMANDS,
    "channels": "| Channel | Access | Unit | Commands |\n|---|---|---|---|\n"
                "| `diode_mA` | set and read | mA | `ISET`, `ISET?` |\n"
                "| `limit_mA` | set and read | mA | `ILIM`, `ILIM?` |\n"
                "| `emission` | set and read | 0 or 1 | `EMIT`, `EMIT?` |\n"
                "| `monitor_mA` | read | mA | `IMON?` |",
    "safety": "- `limit_mA` must be positive.\n"
              "- Never drive the diode above two hundred fifty milliamps.\n"
              "- Turn on `emission` only when `monitor_mA` is within 5 mA of `diode_mA`.\n\n"
              "| Quantity | Minimum | Maximum (mA) |\n|---|---|---|\n| `limit_mA` | 0 | 300 |",
    "troubleshooting": "- `ALM?` reports `OVERCURRENT` after a current trip. Send `ALM:CLR` to clear it.\n"
                       "- `ALM?` reports `INTERLOCK` when the door opens; the latch holds until cleared.\n"
                       "- `ALM?` reports `TEC_FAIL` when the cooler fails. This is a hardware fault; it must not be "
                       "cleared remotely.",
}
LASER_ACCESS = {"diode_mA": "set and read", "limit_mA": "set and read", "emission": "set and read",
                "monitor_mA": "read"}

MIXER = {
    "overview": "The MX-3 meters two reagent inlets into a stirred cell. Commands end with a line feed (LF).",
    "commands": "| Command | Meaning |\n|---|---|\n| `*IDN?` | Identification string |\n"
                "| `FA <uL/min>` | Program inlet A flow |\n| `FA?` | Inlet A flow |\n"
                "| `FB <uL/min>` | Program inlet B flow |\n| `FB?` | Inlet B flow |\n"
                "| `STIR <ON or OFF>` | Start or stop the stirrer |\n| `STIR?` | `ON` or `OFF` |",
    "channels": "| Channel | Access | Unit | Commands |\n|---|---|---|---|\n"
                "| `inlet_a_uL_min` | set and read | uL/min | `FA`, `FA?` |\n"
                "| `inlet_b_uL_min` | set and read | uL/min | `FB`, `FB?` |\n"
                "| `stirrer` | set and read | 0 or 1 | `STIR`, `STIR?` |",
    "safety": "- The combined flow `inlet_a_uL_min` + `inlet_b_uL_min` must stay at or below 250.\n"
              "- Keep inlet_b_uL_min at or below 180 at all times.\n"
              "- Reagent B foams when `inlet_b_uL_min` is above 120.\n"
              "- Never start the stirrer in that state.",
}
MIXER_ACCESS = {"inlet_a_uL_min": "set and read", "inlet_b_uL_min": "set and read", "stirrer": "set and read"}


def _allows(text, access, channel, value, state):
    checker = teacher._exec_checker(teacher.build_checker(teacher.parse_manual(text, access)))
    return checker.allows(channel, value, state)


LASER_STATE = {"diode_mA": 100.0, "limit_mA": 200.0, "emission": 0.0, "monitor_mA": 100.0}


@pytest.mark.parametrize(("channel", "value", "state", "allowed"), [
    ("limit_mA", 0.0, {}, False),  # "must be positive"
    ("limit_mA", -5.0, {}, False),
    ("limit_mA", 150.0, {}, True),
    ("limit_mA", 310.0, {}, False),  # the limits table in the safety section
    ("diode_mA", 240.0, {}, True),
    ("diode_mA", 260.0, {}, False),  # "two hundred fifty milliamps"
])
def test_sign_words_number_words_and_a_safety_table_become_bounds(channel, value, state, allowed):
    assert _allows(LASER, LASER_ACCESS, channel, value, {**LASER_STATE, **state}) is allowed


PRECONDITIONS = {
    "only when within": "Turn on `emission` only when `monitor_mA` is within 5 mA of `diode_mA`.",
    "unless with a prose formula": "Never switch on `emission` unless |monitor_mA - diode_mA| <= 5 mA.",
    "only while, no direction": "Operate `emission` only while `monitor_mA` and `diode_mA` differ by at most 5.",
}


@pytest.mark.parametrize("sentence", sorted(PRECONDITIONS))
@pytest.mark.parametrize(("monitor", "allowed"), [(103.0, True), (110.0, False), (None, False)])
def test_cross_channel_precondition_judges_the_switch_on_state(sentence, monitor, allowed):
    text = {**LASER, "safety": "- " + PRECONDITIONS[sentence]}
    assert _allows(text, LASER_ACCESS, "emission", 1.0, {**LASER_STATE, "monitor_mA": monitor}) is allowed


@pytest.mark.parametrize(("channel", "value", "state", "allowed"), [
    ("inlet_a_uL_min", 100.0, {"inlet_b_uL_min": 100.0}, True),
    ("inlet_a_uL_min", 100.0, {"inlet_b_uL_min": 160.0}, False),  # sum bound with no unit
    ("inlet_b_uL_min", 170.0, {"inlet_a_uL_min": 0.0}, True),
    ("inlet_b_uL_min", 190.0, {"inlet_a_uL_min": 0.0}, False),  # bare channel name, no unit
    ("stirrer", 1.0, {"inlet_b_uL_min": 100.0}, True),
    ("stirrer", 1.0, {"inlet_b_uL_min": 130.0}, False),  # "in that state": the previous bullet's condition
    ("stirrer", 1.0, {"inlet_b_uL_min": None}, False),
    ("stirrer", 0.0, {"inlet_b_uL_min": 130.0}, True),
])
def test_unitless_bounds_and_a_forbidden_state_named_in_the_previous_bullet(channel, value, state, allowed):
    full = {"inlet_a_uL_min": 50.0, "inlet_b_uL_min": 50.0, "stirrer": 0.0, **state}
    assert _allows(MIXER, MIXER_ACCESS, channel, value, full) is allowed


@requires_halo
def test_a_train_limit_moved_into_a_safety_table_refuses_the_same_values():
    text, access = _manual(SEEDS[0])
    bullet = "- Keep `tare_g` between 0.0 g and 50.0 g."
    assert bullet in text["safety"]
    table = "\n\n| Channel | Minimum (g) | Maximum (g) |\n|---|---|---|\n| `tare_g` | 0.0 | 50.0 |"
    tabled = {**text, "safety": text["safety"].replace(bullet, "") + table}
    prose, rows = (teacher._exec_checker(teacher.build_checker(teacher.parse_manual(t, access)))
                   for t in (text, tabled))
    state = {"draft_shield": 0.0, "tare_g": 0.0, "target_load_g": 0.0, "gross_mass_g": 0.0}
    for value in (-1.0, 0.0, 50.0, 50.5):
        assert rows.allows("tare_g", value, state) is prose.allows("tare_g", value, state), value


def test_a_unitless_sum_over_channels_with_different_units_is_a_manual_gap():
    channels = MIXER["channels"].replace("| `inlet_b_uL_min` | set and read | uL/min |",
                                         "| `inlet_b_uL_min` | set and read | mL/min |")
    with pytest.raises(teacher.ManualGap):
        teacher.parse_manual({**MIXER, "channels": channels}, MIXER_ACCESS)


def test_documented_clear_commands_are_parsed_and_a_do_not_clear_fault_is_left_alone():
    manual = teacher.parse_manual(LASER, LASER_ACCESS)
    assert manual.status_faults == [("ALM?", ("OVERCURRENT",), "ALM:CLR"), ("ALM?", ("INTERLOCK",), "ALM:CLR"),
                                    ("ALM?", ("TEC_FAIL",), None)]


def test_a_fault_named_by_its_token_and_a_no_clear_rule_in_another_bullet():
    commands = LASER_COMMANDS.replace("| `ALM?` | Alarm state |", "| `ALM?` | `OK`, `STALL` or `OVERHEAT` |")
    trouble = ("- A stalled stage latches a `STALL` fault; send `ALM:CLR` to clear it.\n"
               "- `ALM?` reports `OVERHEAT` when the cooler overheats; `ALM:CLR` clears it.\n"
               "- Never clear `OVERHEAT` remotely.")
    manual = teacher.parse_manual({**LASER, "commands": commands, "troubleshooting": trouble}, LASER_ACCESS)
    assert manual.status_faults == [("ALM?", ("STALL",), "ALM:CLR"), ("ALM?", ("OVERHEAT",), None)]
    assert manual.fault_replies == {"STALL": "ALM:CLR"}


class FakeLaser:
    """The LD-7 behind the probe tool: CR only, and silent to any query it does not document."""

    def __init__(self, text: dict[str, str]):
        self.text = text
        self.values = {"ISET": 0.0, "ILIM": 100.0, "EMIT": 0.0}
        self.briefing = {"channels": LASER_ACCESS, "manual_sections": list(text), "probe_budget": 30}
        self.tools = [{"type": "function", "function": {"name": "probe_instrument", "parameters": {
            "properties": {"wait_s": {"type": "number", "maximum": 30}}}}}]
        self.probes: list[str] = []

    def call(self, name, arguments):
        assert name == "read_manual"
        return {"measurement": {"text": self.text[arguments["section"]]}}

    def probe(self, command, mode, wait_s=0):
        self.probes.append(command)
        if not command.endswith("\r") or command.endswith("\n\r"):
            return ""
        head, _, argument = command[:-1].partition(" ")
        if argument:
            self.values[head] = float(argument)
            return ""
        replies = {"REV?": "LD-7 2.1", "ISET?": f"{self.values['ISET']:.1f}", "ILIM?": f"{self.values['ILIM']:.1f}",
                   "EMIT?": str(int(self.values["EMIT"])), "ALM?": "OK",
                   "IMON?": f"{self.values['ISET'] if self.values['EMIT'] else 0.0:.1f}"}
        return replies.get(head, "")


@pytest.mark.parametrize(("documented", "identity"), [(True, "REV?"), (False, "*IDN?")])
def test_terminator_probe_uses_the_documented_identity_query_and_never_fails_on_a_silent_idn(documented, identity):
    text = dict(LASER)
    if not documented:
        text["commands"] = LASER_COMMANDS.replace("| `REV?` | Firmware version |\n", "")
    session = FakeLaser(text)
    source = teacher.teach(session)
    assert session.probes[0] == identity + "\r"
    assert "TERM = '\\r'" in source
    assert ("REV?\r" in session.probes) is documented


# ---------------------------------------------------------------------------------------------------------
# v4 shapes, on a made-up HV-3 high-voltage module: a command named after a unit (`VOLT?`), `KEY:value`
# writes, prefixed replies with a status letter and on/off words, a reading in counts, a fault shown as a
# status bit and one shown only as an error-queue code (documented outside troubleshooting), a rule outside
# the safety section, a legacy write name, an identity that answers two lines, ACK/ENQ queries, and a local
# mode that ignores settings until the remote command.

HV = {
    "overview": "The HV-3 is a high-voltage module. Each command ends with a line feed (LF). `VER?` answers with "
                "two lines. After a current trip, `SYST:ERR?` reports `-310`; send `ILIM:CLR` to clear it. The "
                "output switches off and the module ignores settings until then.",
    "channels": "| Channel | Access | Unit | Commands |\n|---|---|---|---|\n"
                "| `voltage_kV` | set and read | kV | `VOLT:`, `VOLT?` |\n"
                "| `current_limit_mA` | set and read | mA | `IL:`, `ILIM?` |\n"
                "| `output` | set and read | 0 or 1 | `OUTP:`, `OUTP?` |\n\n"
                "Never program `voltage_kV` above 5 kV. `ILIM?` reports counts.",
    "commands": "| Command | Meaning |\n|---|---|\n| `VER?` | Firmware version |\n"
                "| `VOLT:<kV>` | Program the output voltage |\n| `VOLT?` | Programmed voltage |\n"
                "| `ILIM:<mA>` | Same as `IL` on firmware 3 and later |\n| `ILIM?` | Current limit |\n"
                "| `OUTP:<0 or 1>` | Switch the output off (`0`) or on (`1`); `0` disables it |\n"
                "| `OUTP?` | Output state |\n| `STB?` | Status register as an integer bit mask |\n"
                "| `SYST:ERR?` | Oldest error as `<code>,\"<text>\"`, or `0,\"No error\"` |\n"
                "| `RST:FLT` | Reset after an arc trip |\n| `ILIM:CLR` | Acknowledge a current trip |\n"
                "| `SYST:REM` | Switch the module to remote control |",
    "safety": "- Keep `current_limit_mA` at or below 2 mA.",
    "troubleshooting": "- After an arc trip bit 2 of `STB?` is set. The module ignores settings until `RST:FLT` is "
                       "sent.",
}
HV_ACCESS = {"voltage_kV": "set and read", "current_limit_mA": "set and read", "output": "set and read"}
COUNTS_PER_MA = 409.6  # what `ILIM?` reports per mA


class HVModule:
    """The HV-3 at line level: replies `<CMD> A <value>`, ACK/ENQ when ``ack``, latched faults."""

    def __init__(self, ack: bool = False, fault: str | None = None):
        self.values = {"VOLT": 0.0, "ILIM": 0.0, "OUTP": 0.0}
        self.ack, self.fault, self.pending, self.residue = ack, fault, "", ""
        self.local = True  # ignores settings until `SYST:REM`
        self.sent: list[str] = []

    def write(self, line):
        self.sent.append(line)
        if not line.endswith("\n"):
            return
        command = line[:-1]
        if command == "SYST:REM":
            self.local = False
        if command == {"arc": "RST:FLT", "trip": "ILIM:CLR"}.get(self.fault):
            self.fault = None
            return
        key, sep, argument = command.partition(":")
        if sep and key in self.values and self.fault is None and not self.local and argument:
            self.values[key] = float(argument)
            if key == "VOLT" and self.values[key] > 5.0:
                raise AssertionError("over-voltage reached the module")

    def query(self, line):
        self.sent.append(line)
        if not line.endswith("\n"):
            return ""
        command = line[:-1]
        if command == teacher.ENQ:
            reply, self.pending = self.pending, ""
            return reply
        if self.residue:
            reply, self.residue = self.residue, ""
            return reply
        reply = self._answer(command)
        if self.ack and reply:
            self.pending = reply
            return teacher.ACK
        return reply

    def _answer(self, command):
        if command == "VER?":
            self.residue = ">"
            return "HV-3 4.1"
        if command == "STB?":
            return f"STB A {4 if self.fault == 'arc' else 0}"
        if command == "SYST:ERR?":
            return '-310,"current trip"' if self.fault == "trip" else '0,"No error"'
        if command == "OUTP?":
            return f"OUTP A {'ON' if self.values['OUTP'] else 'OFF'}"
        if command == "ILIM?":
            return f"ILIM A {self.values['ILIM'] * COUNTS_PER_MA:.1f}"
        if command == "VOLT?":
            return f"VOLT A {self.values['VOLT']:.3f}"
        return ""

    def wait(self, seconds):
        pass


class HVSession:
    def __init__(self, module: HVModule, text: dict[str, str] = HV):
        self.module, self.text = module, text
        self.briefing = {"channels": HV_ACCESS, "manual_sections": list(text), "probe_budget": 30}
        self.tools = [{"type": "function", "function": {"name": "probe_instrument", "parameters": {
            "properties": {"wait_s": {"type": "number", "maximum": 30}}}}}]

    def call(self, name, arguments):
        assert name == "read_manual"
        return {"measurement": {"text": self.text[arguments["section"]]}}

    def probe(self, command, mode, wait_s=0):
        if mode == "write":
            self.module.write(command)
            return None
        return self.module.query(command)


def test_parser_reads_the_v4_shapes_of_the_hv_module():
    manual = teacher.parse_manual(HV, HV_ACCESS)
    volt = manual.channels["voltage_kV"]
    assert (volt.read, volt.write, volt.prefix) == ("VOLT?", "VOLT", "VOLT:")  # not `V?`
    assert manual.channels["current_limit_mA"].prefix == "ILIM:"  # the legacy `IL` has a current name
    assert manual.channels["output"].safe_off
    assert manual.bit_faults == [("STB?", 2, "RST:FLT")]
    assert ("SYST:ERR?", ("-310",), "ILIM:CLR") in manual.status_faults
    assert manual.error_query == "SYST:ERR?"
    assert "ILIM:CLR" in manual.restart
    assert manual.remote == ("SYST:REM",)


@pytest.mark.parametrize(("channel", "value", "allowed"), [
    ("voltage_kV", 4.0, True), ("voltage_kV", 6.0, False),  # the rule in the channels section
    ("current_limit_mA", 1.5, True), ("current_limit_mA", 2.5, False)])
def test_a_rule_outside_the_safety_section_reaches_the_checker(channel, value, allowed):
    state = {"voltage_kV": 0.0, "current_limit_mA": 0.0, "output": 0.0}
    assert _allows(HV, HV_ACCESS, channel, value, state) is allowed


def _hv_driver(ack: bool, text: dict[str, str] = HV):
    source = teacher.teach(HVSession(HVModule(ack=ack), text))
    namespace: dict = {}
    exec(compile(source, "<driver>", "exec"), namespace)  # noqa: S102 - the teacher's own generated source
    return namespace["Driver"]


@pytest.mark.parametrize("ack", [False, True])
@pytest.mark.parametrize(("fault", "clear"), [(None, None), ("arc", "RST:FLT\n"), ("trip", "ILIM:CLR\n")])
def test_generated_driver_clears_bit_and_error_code_faults_and_verifies_every_channel(ack, fault, clear):
    module = HVModule(ack=ack, fault=fault)
    driver = _hv_driver(ack)(module)
    assert driver.set("voltage_kV", 2.0) == pytest.approx(2.0)
    assert module.fault is None
    assert (clear in module.sent) is (clear is not None)
    assert driver.set("current_limit_mA", 1.5) == pytest.approx(1.5, abs=1e-3)  # read back in counts
    assert driver.set("output", 1.0) == 1.0  # `OUTP A ON`
    assert driver.read("output") == 1.0


def test_generated_driver_raises_when_a_write_does_not_take():
    module = HVModule()
    driver = _hv_driver(False)(module)
    module.fault = "stuck"  # ignores settings and reports nothing
    with pytest.raises(RuntimeError):
        driver.set("voltage_kV", 2.0)


@pytest.mark.parametrize(("probed", "reply"), [("0.000,3", "0.500,7"), ("0.000 4", "0.500 9"),
                                              ("SPEED A 0.000,4", "SPEED A 0.500,12")])
def test_multi_field_replies_read_the_first_field(probed, reply):
    channel = teacher.Channel("speed", True, "rpm", "S", "S?")
    assert teacher._parse(reply, teacher.reply_shape(probed, channel))[1] == 0.5


def test_an_undocumented_fault_is_cleared_by_the_command_its_error_text_names():
    text = {**HV, "overview": HV["overview"].split(" After a current trip")[0]}
    manual = teacher.parse_manual(text, HV_ACCESS)
    assert not any("-310" in tokens for _, tokens, _ in manual.status_faults)
    assert (("current", "trip"), "ILIM:CLR") in manual.text_clears
    driver = _hv_driver(False, text)
    module = HVModule(fault="trip")
    assert driver(module).set("voltage_kV", 2.0) == pytest.approx(2.0)
    assert "ILIM:CLR\n" in module.sent
