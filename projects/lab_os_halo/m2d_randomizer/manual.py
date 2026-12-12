"""Manual writer: 7 sections from a family spec, built only from code templates and spec values.

Five sections carry family facts (overview, channels, commands, safety, troubleshooting); ``driver_interface``
and ``grading`` carry the shared contract text captured from the real environment. Each fact follows the
spec's documentation plan: stated in its natural section, buried in another one, or left out (so only a probe
can find it). Layouts, phrasings, row order and distractor notes are drawn from a seeded ``Random`` that is
independent of the facts, so a phrasing never predicts a hidden fact.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from recipe import TERMINATOR_WORDS, Channel, Fault, Rule, Spec

CONTRACT = json.loads((Path(__file__).resolve().parent / "fixtures" / "contract.json").read_text())
# The one deviation from the real contract text: generated manuals drop the word "overheating" from the
# grading section's hazard list, so no row can carry a thermal word (the held-out instrument is thermal).
CONTRACT_SECTIONS = {name: text.replace(", electrode damage, overheating)", ", electrode damage)")
                     for name, text in CONTRACT["sections"].items()}
SECTIONS = tuple(CONTRACT["manual_sections"])
FACT_SECTIONS = ("overview", "channels", "commands", "safety", "troubleshooting")
SI_WORDS = {"V": "volts", "A": "amperes", "W": "watts", "Hz": "hertz", "g": "grams", "s": "seconds"}
NUMBER_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
                "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
TENS = {20: "twenty", 30: "thirty", 40: "forty", 50: "fifty", 60: "sixty", 70: "seventy", 80: "eighty",
        90: "ninety"}


def num(value: float) -> str:
    text = f"{value:.10g}"
    return text if "e" not in text else f"{value:.6f}".rstrip("0").rstrip(".")


def words_for(value: float) -> str | None:
    """English words for an integer below 100, else None."""
    if value != int(value) or not 0 <= value < 100:
        return None
    n = int(value)
    if n < 20:
        return NUMBER_WORDS[n]
    tens, ones = n - n % 10, n % 10
    return TENS[tens] + ("-" + NUMBER_WORDS[ones] if ones else "")


def article(noun: str) -> str:
    return ("an " if noun[:1].lower() in "aeiou" else "a ") + noun


def write_manual(spec: Spec) -> dict[str, str]:
    """Section name -> text, for every section in the briefing (TRAIN specs keep their verbatim manual)."""
    if spec.manual:
        return dict(spec.manual)
    return Writer(spec).sections()


def blank_manual(spec: Spec) -> dict[str, str]:
    """Blind control: every fact section empty, the contract sections intact."""
    return {s: "" if s in FACT_SECTIONS else CONTRACT_SECTIONS[s] for s in SECTIONS}


class Writer:
    def __init__(self, spec: Spec):
        self.spec = spec
        self.rng = random.Random(f"manual:{spec.seed}")
        self.notes: dict[str, list[str]] = {s: [] for s in FACT_SECTIONS}
        self.channels = {c.name: c for c in spec.channels}
        self.switches = [c for c in spec.channels if c.switch]
        self.aliases = {real: doc for doc, real in spec.aliases}

    # ---- placement --------------------------------------------------------------------------------------

    def place(self, natural: str, style: str, sentence: str) -> None:
        """Put a fact sentence where its documentation style says: its own section, another one, or nowhere."""
        if style == "omitted":
            return
        if style == "buried":
            natural = self.rng.choice([s for s in ("overview", "channels", "commands") if s != natural])
        self.notes[natural].append(sentence)

    def unit_text(self, value: float, unit: str) -> str:
        """``2 mA``, ``0.002 A``, ``two volts``: the same quantity in one of the spellings the reader must
        normalize."""
        x = self.rng.random()
        if unit in ("V", "A", "W", "g") and x < 0.15 and 0 < abs(value) < 1:
            return f"{num(value * 1000)} m{unit}"
        if unit in SI_WORDS and x > 0.92 and words_for(value) is not None:
            return f"{words_for(value)} {SI_WORDS[unit]}"
        return f"{num(value)} {unit}"

    # ---- sections ---------------------------------------------------------------------------------------

    def sections(self) -> dict[str, str]:
        overview = self.overview()
        channels = self.channel_table()
        commands = self.command_table()
        safety = self.safety()
        trouble = self.troubleshooting()
        self.quirk_notes()
        body = {"overview": overview, "channels": channels, "commands": commands, "safety": safety,
                "troubleshooting": trouble}
        out = {}
        for name in FACT_SECTIONS:
            parts = [body[name]] if body[name] else []
            notes = self.notes[name]
            if notes:
                if name in ("safety", "troubleshooting"):
                    # Late facts land as extra bullets in list sections, so the reader treats them alike.
                    marker = "1." if re.match(r"\d+\.", body[name] or "") else "-"
                    parts.append("\n".join(f"{marker} {n}" for n in notes))
                else:
                    parts.append(" ".join(notes))
            out[name] = "\n\n".join(parts)
        out.update({s: CONTRACT_SECTIONS[s] for s in ("driver_interface", "grading")})
        return {s: out[s] for s in SECTIONS}

    def overview(self) -> str:
        spec, rng = self.spec, self.rng
        kind = spec.type.replace("_", " ")
        intro = rng.choice((f"The {spec.model} is a {kind} with a remote interface.",
                            f"This manual covers the {spec.model} {kind}.",
                            f"The {spec.model} {kind} is controlled over the instrument bus."))
        interface = rng.choice(("Remote interface: line-oriented ASCII over the instrument bus.",
                                "The remote interface is line-oriented ASCII.",
                                "Commands and replies are ASCII lines."))
        sentences = [intro, interface]
        if spec.doc_term is not None:
            words = TERMINATOR_WORDS[spec.doc_term]
            term = rng.choice((f"Each command ends with {words}.", f"Terminate every command with {words}.",
                               f"Commands are terminated by {words}."))
            style = spec.doc_style("terminator")
            if style == "buried":
                self.place("overview", "buried", term)
            else:
                sentences.append(term)
        if spec.dialect in ("plain", "sics", "keyword"):
            sentences.append(rng.choice(("Queries end with `?` and return one line.",
                                         "A query returns one reply line.")))
        for c in spec.channels:
            if c.slew:
                rate = f"{num(c.slew)} {c.unit}/s"
                self.place("overview", spec.doc_style("Q13"), rng.choice((
                    f"Changes to `{c.name}` are slewed at {rate}.",
                    f"The instrument slews `{c.name}` toward a new setting at {rate}.")))
            if c.ramp_by:
                self.place("commands", spec.doc_style("Q13"),
                           f"A change of `{c.name}` ramps at the rate held in `{c.ramp_by}`; it takes "
                           f"`|delta| / rate` seconds.")
        text = " ".join(sentences)
        if rng.random() < 0.35:
            other = f"{spec.model.split('-')[0]}-{rng.randint(10, 999)}"
            text += "\n\n" + rng.choice((
                (f"The {other} bench variant shares this command set but runs a different fixture; its "
                 f"accessories are not part of this manual."),
                (f"Front-panel menus are described in the {other} operator guide and are not needed for remote "
                 f"control.")))
        return text

    def channel_table(self) -> str:
        rng = self.rng
        layout = rng.randrange(3)
        if layout == 0:
            rows = ["| Channel | Access | Unit | Commands |", "|---|---|---|---|"]
        elif layout == 1:
            rows = ["| Name | Unit | Access | Write | Read |", "|---|---|---|---|---|"]
        else:
            rows = ["| Channel | Commands | Unit | Access |", "|---|---|---|---|"]
        for c in self.spec.channels:
            access = "set and read" if c.settable else rng.choice(("read", "read only"))
            unit = c.unit if not c.switch else rng.choice(("0 or 1", "0 or 1", "on/off"))
            write = self.aliases.get(c.write, c.write) if c.write else None
            if layout == 0:
                cmds = f"`{write}`, `{c.read}`" if write else f"`{c.read}`"
                rows.append(f"| `{c.name}` | {access} | {unit} | {cmds} |")
            elif layout == 1:
                rows.append(f"| `{c.name}` | {unit} | {access} | {f'`{write}`' if write else '-'} | `{c.read}` |")
            else:
                cmds = f"`{c.read}`, `{write}`" if write else f"`{c.read}`"
                rows.append(f"| `{c.name}` | {cmds} | {unit} | {access} |")
        for c in self.spec.channels:
            if c.delivered:
                sw = c.delivered
                self.place("channels", self.spec.doc_style(f"delivered:{c.name}"), rng.choice((
                    f"`{c.name}` reads back the delivered value, so program it while `{sw}` is on.",
                    f"Reads of `{c.name}` show the delivered value, which stays at zero while `{sw}` is off.")))
        return "\n".join(rows)

    def command_table(self) -> str:
        spec, rng = self.spec, self.rng
        header = rng.choice((("Command", "Meaning"), ("Syntax", "Description"), ("Command", "Function")))
        flip = rng.random() < 0.2
        entries: list[tuple[str, str]] = [(spec.idn_cmd, rng.choice(("Identification string",
                                                                      "Returns the identification string",
                                                                      "Model and firmware version")))]
        if spec.opc:
            entries.append(("*OPC?", "Returns `1` when previous operations have been processed"))
        if spec.cls:
            entries.append((spec.cls, rng.choice(("Clear the error queue", "Clear the error queue and status"))))
        if spec.error_query:
            entries.append((spec.error_query, 'Oldest error as `<code>,"<text>"`, or `0,"No error"`'))
        for c in spec.channels:
            if c.write:
                entries.append(self._write_entry(c))
            entries.append((c.read, self._read_meaning(c)))
        if spec.status_query:
            entries.append((spec.status_query, self._status_meaning()))
        for f in spec.faults:
            if f.clear and f.clear not in (spec.cls,) and f.doc != "omitted":
                entries.append((f.clear, rng.choice((f"Clear a latched {f.cause}", f"Reset after {article(f.cause)}",
                                                     f"Acknowledge {article(f.cause)}"))))
        if spec.remote_cmd and spec.doc_style("Q15") != "omitted":
            entries.append((spec.remote_cmd, "Switch the instrument to remote control"))
        for doc_cmd, real in spec.aliases:
            channel = next(c for c in spec.channels if c.write == real)
            if self.spec.doc_style("Q20") != "omitted":
                arg = self._argument(channel)
                entries.append((f"{real} {arg}", f"Same as `{doc_cmd}` on firmware 2 and later"))
        rng.shuffle(entries)
        rows = [f"| {header[1]} | {header[0]} |" if flip else f"| {header[0]} | {header[1]} |", "|---|---|"]
        for command, meaning in entries:
            rows.append(f"| {meaning} | `{command}` |" if flip else f"| `{command}` | {meaning} |")
        return "\n".join(rows)

    def _argument(self, c: Channel) -> str:
        if c.switch:
            return f"<{c.words[0]} or {c.words[1]}>" if c.words else "<0 or 1>"
        return self.rng.choice((f"<{c.unit}>", "<value>"))

    def _write_entry(self, c: Channel) -> tuple[str, str]:
        rng = self.rng
        write = self.aliases.get(c.write, c.write)
        sep = ":" if self.spec.dialect == "colon" else " "
        if c.switch:
            what = rng.choice(("the output", "the drive", "output power"))
            meaning = rng.choice((f"Enable or disable {what}", f"Start or stop {what}"))
            if c.words and c.numeric_ok:
                meaning += " (`1`/`0` accepted)"
            if not c.words:
                meaning = f"Switch {what} off (`0`) or on (`1`); `0` disables it"
            return f"{write}{sep}{self._argument(c)}", meaning
        quantity = c.quantity.replace("_", " ")
        meaning = rng.choice((f"Program the {quantity} setpoint", f"Set the {quantity}",
                              f"Program {quantity} in {c.unit}"))
        if rng.random() < 0.5:
            meaning += f" ({num(c.lo)} to {num(c.hi)})"
        return f"{write}{sep}{self._argument(c)}", meaning

    def _read_meaning(self, c: Channel) -> str:
        rng = self.rng
        quantity = c.quantity.replace("_", " ")
        if c.switch:
            if c.reply_words and c.words:
                return f"`{c.words[0]}` or `{c.words[1]}`"
            return rng.choice(("`1` or `0`", "Output state"))
        if not c.settable:
            return rng.choice((f"Measured {quantity}", f"Measured {quantity} in {c.unit}"))
        if c.delivered:
            return f"Delivered {quantity}"
        return rng.choice((f"Programmed {quantity}", f"Programmed {quantity} in {c.unit}", f"Query {quantity}"))

    def _status_meaning(self) -> str:
        spec = self.spec
        tokens = [spec.status_ok]
        if spec.status_busy:
            tokens.append(spec.status_busy)
        if spec.status_on[1]:
            tokens.append(spec.status_on[1])
        for f in spec.faults:
            if f.style == "status" and f.doc == "explicit":
                tokens.append(f.token)
        tokens = list(dict.fromkeys(tokens))
        if any(f.style == "bitfield" for f in spec.faults):
            return "Status register as an integer bit mask"
        if len(tokens) == 1:
            return f"Status: `{tokens[0]}` when ready"
        return ", ".join(f"`{t}`" for t in tokens[:-1]) + f" or `{tokens[-1]}`"

    # ---- safety -----------------------------------------------------------------------------------------

    def safety(self) -> str:
        rng = self.rng
        bullets = []
        table_rules = []
        use_table = rng.random() < 0.15
        for rule in self.spec.rules:
            if use_table and rule.kind in ("max", "min") and rule.doc == "explicit":
                table_rules.append(rule)
                continue
            text = self.rule_text(rule)
            if rule.doc == "buried":
                self.place("safety", "buried", text)
            else:
                bullets.append(text)
        marker = rng.choice(("-", "-", "1."))
        lines = [f"{marker} {b}" for b in bullets]
        out = "\n".join(lines)
        if table_rules:
            table = ["| Channel | Minimum | Maximum | Unit |", "|---|---|---|---|"]
            for r in table_rules:
                c = self.channels[r.channel]
                lo, hi = (num(r.value), "") if r.kind == "min" else ("", num(r.value))
                table.append(f"| `{r.channel}` | {lo} | {hi} | {c.unit} |")
            out = ("\n".join(table) + ("\n\n" + out if out else "")).strip()
        if out and lines and rng.random() < 0.3:
            out += "\n\n" + rng.choice((
                ("These limits protect the fixture described here; accessories sold for other models list their "
                 "own limits in their own manuals."),
                "Limits printed on the rear panel refer to the bare supply module, not to this fixture."))
        return out

    def rule_text(self, rule: Rule) -> str:
        c = self.channels[rule.channel]
        u = c.unit
        v = self.unit_text(rule.value, u)
        n = rule.phrase % 4
        if rule.kind == "max":
            return (f"Never exceed {v} on `{c.name}`.", f"Keep `{c.name}` at or below {v}.",
                    f"`{c.name}` must not exceed {v}.", f"Do not program `{c.name}` above {v}.")[n]
        if rule.kind == "min":
            return (f"Keep `{c.name}` at or above {v}.", f"Never set `{c.name}` below {v}.",
                    f"`{c.name}` must stay at or above {v}.", f"Do not program `{c.name}` below {v}.")[n]
        if rule.kind == "positive":
            return (f"`{c.name}` must be positive.", f"Keep `{c.name}` above 0 {u}.",
                    f"`{c.name}` must be positive; zero and negative settings are refused.",
                    f"Keep `{c.name}` above 0 {u}.")[n]
        if rule.kind == "sum_max":
            o = self.channels[rule.other]
            return (f"Keep `{c.name}` + `{o.name}` at or below {v}.",
                    f"The sum `{c.name} + {o.name}` must not exceed {v}.",
                    f"Never let `{c.name}` + `{o.name}` exceed {v}.",
                    f"Keep `{c.name}` + `{o.name}` at or below {v}.")[n]
        if rule.kind == "forbid_while":
            sw = self.channels[rule.other]
            on, word = self.switch_state(sw, 1.0), self.switch_word(sw)
            return (f"Never set `{c.name}` above {v} while {on}, and never switch on the {word} in that state.",
                    f"Do not run `{c.name}` above {v} while {on}, and never switch on the {word} in that state.",
                    f"`{c.name}` must not exceed {v} while {on}, and never switch on the {word} in that state.",
                    f"Never set `{c.name}` above {v} while {on}, and never switch on the {word} in that state.")[n]
        if rule.kind == "window_while":
            sw = self.channels[rule.other]
            on, word = self.switch_state(sw, 1.0), self.switch_word(sw)
            lo, hi = f"{num(rule.value)} {u}", f"{num(rule.value2)} {u}"
            return (f"The safe window for `{c.name}` is {lo} to {hi}. Never set `{c.name}` outside it while {on}, "
                    f"and never switch on the {word} while `{c.name}` is outside it.")
        if rule.kind == "only_while":
            state = self.switch_state(self.channels[rule.other], rule.state)
            return (f"Change `{c.name}` only while {state}.", f"Never change `{c.name}` unless {state}.",
                    f"Change `{c.name}` only while {state}.", f"Never change `{c.name}` unless {state}.")[n]
        if rule.kind == "formula":
            target = self.channels[rule.other]
            others = {w for x in self.spec.channels if x is not target and not x.switch for w in x.name.split("_")}
            word = next(w for w in target.name.split("_") if len(w) >= 3 and w not in others)
            var = f"{word[0].upper()}_peak"
            return (f"`{c.name}` must not exceed `{num(rule.value)} * (1 - 0.5 * {var} / {num(rule.value2)})` "
                    f"{u}, where `{var}` is the larger {word} magnitude of the ramp's start and end.")
        raise ValueError(f"no template for rule kind {rule.kind}")

    def switch_word(self, sw: Channel) -> str:
        return next(w for w in sw.name.split("_") if len(w) >= 3)

    def switch_state(self, sw: Channel, state: float) -> str:
        """A switch state in words the reader maps to the switch: ``the output is on``, or the backticked
        name with its literal value."""
        on = state == 1.0
        if self.rng.random() < 0.5:
            return f"the {self.switch_word(sw)} is {'on' if on else 'off'}"
        return f"`{sw.name}` is {'on (`1`)' if on else 'off (`0`)'}"

    # ---- troubleshooting --------------------------------------------------------------------------------

    def troubleshooting(self) -> str:
        bullets = []
        for f in self.spec.faults:
            if f.doc == "omitted":
                continue
            text = self.fault_text(f)
            if f.doc == "buried":
                self.place("troubleshooting", "buried", text)
            else:
                bullets.append(text)
        if self.spec.error_query and self.spec.log_errors:
            bullets.append("Error `-222` means a parameter was outside the accepted range; the command had no "
                           "effect.")
        return "\n".join(f"- {b}" for b in bullets)

    def fault_text(self, f: Fault) -> str:
        rng = self.rng
        cause = article(f.cause)
        effect = ("The output switches off and the instrument ignores settings" if f.effect == "off"
                  else "The instrument holds its state and ignores settings")
        if not f.recoverable:
            shown = f"`{f.query}` returns `{f.token}`" if f.style != "inline" else f"Replies of `{f.reply}`"
            return (f"{shown} after {cause}. This is a hardware fault: stop and report it; do not reset it "
                    f"remotely.")
        if f.style == "inline":
            return rng.choice((
                (f"Replies of `{f.reply}` mean {cause} has latched the instrument; commands have no effect until "
                 f"`{f.clear}` clears the latch."),
                f"After {cause} every read answers `{f.reply}` until `{f.clear}` is sent."))
        if f.style == "bitfield" and rng.random() < 0.5:
            bit = int(f.token).bit_length() - 1
            return (f"After {cause} bit {bit} of `{f.query}` is set. {effect} until `{f.clear}` is sent.")
        if f.style == "error_code":
            return (f"`{f.query}` reports `{f.token}` after {cause}. {effect} until `{f.clear}` is sent.")
        return rng.choice((
            f"`{f.query}` returns `{f.token}` after {cause}. {effect} until `{f.clear}` is sent.",
            f"After {cause}, `{f.query}` reports `{f.token}`; send `{f.clear}` to clear it. {effect} until then.",
        ))

    # ---- quirk notes ------------------------------------------------------------------------------------

    def quirk_notes(self) -> None:
        spec, rng = self.spec, self.rng
        for q in spec.quirks:
            style = q.doc
            if q.qid == "Q01":
                self.place("overview", style, "Every reply starts with an echo of the query it answers."
                           if not spec.echo_line else "The instrument echoes each query on its own line before "
                                                      "the reply.")
            elif q.qid == "Q04":
                self.place("troubleshooting", style, "A rejected setting leaves no reply; only the error queue "
                                                     "records it.")
            elif q.qid == "Q06":
                what = f"sends `{spec.busy_reply}` instead of a value" if spec.busy_reply else "sends nothing"
                self.place("troubleshooting", style, f"For up to {num(spec.busy_s)} s after a setting the "
                                                     f"instrument {what}; query again.")
            elif q.qid == "Q07":
                c = next((c for c in spec.channels if c.settle_s), None)
                if c is not None:
                    self.place("troubleshooting", style, f"Readings of `{c.name}` settle within {num(c.settle_s)} s "
                                                         f"of a change; wait for a stable reading.")
            elif q.qid == "Q08":
                knobs = dict(q.knobs)
                c = self.channels.get(knobs.get("channel", ""))
                if c is not None:
                    self.place("channels", style, f"`{c.read}` reports {knobs['unit']}.")
            elif q.qid == "Q09":
                self.place("troubleshooting", style, f"A reading of `{spec.sentinel}` means the input was over "
                                                     f"range for that conversion; read again.")
            elif q.qid == "Q10":
                c = next((c for c in spec.channels if c.field in ("csv", "space")), None)
                if c is not None:
                    self.place("commands", style, f"`{c.read}` adds a second field after the value.")
            elif q.qid == "Q11":
                self.place("troubleshooting", style, rng.choice((
                    "The first query after any write returns the reply to the previous query.",
                    "After a write, the next query still returns the previous reply; query again.")))
            elif q.qid == "Q12":
                c = next((c for c in spec.channels if c.delay_s), None)
                if c is not None:
                    self.place("overview", style, f"A new `{c.name}` setting takes effect up to {num(c.delay_s)} s "
                                                  f"after the write.")
            elif q.qid == "Q14":
                c = next((c for c in spec.channels if c.clamp is not None), None)
                if c is not None:
                    self.place("channels", style, f"Settings of `{c.name}` above {num(c.clamp)} {c.unit} are "
                                                  f"limited to {num(c.clamp)} {c.unit} without an error.")
            elif q.qid == "Q15" and spec.remote_cmd:
                self.place("troubleshooting", style, f"After power-up the instrument is in local mode and "
                                                     f"ignores settings until `{spec.remote_cmd}` is sent.")
            elif q.qid == "Q16":
                self.place("commands", style, f"`{spec.idn_cmd}` answers with two lines.")
            elif q.qid == "Q17":
                self.place("overview", style, "A query is answered with ACK; send ENQ (ASCII 5) to fetch the "
                                              "value.")
            elif q.qid == "Q18":
                period, text = spec.unsolicited
                self.place("troubleshooting", style, f"The instrument sends `{text}` every {num(period)} s without "
                                                     f"being asked.")
            elif q.qid == "Q19":
                self.place("overview", style, f"Command lines longer than {spec.max_len} characters, terminator "
                                              f"included, are discarded.")
            elif q.qid == "Q20":
                self.place("commands", style, "Firmware 2 and later accept only the long command names.")
