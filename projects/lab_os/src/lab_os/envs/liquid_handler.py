"""Volume-conserving deck robot for inert aqueous dye and buffer protocols."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite, sqrt

from lab_os.protocol import InstrumentDomain

from .registry import Instrument, _Rejected, choice, number, tool

OUTPUT_WELLS = ("B1", "B2", "B3")
_SOURCE_WELLS = ("A1", "A2", "A3")
_REAGENTS = ("red_dye", "blue_dye", "buffer")
_PIPETTES = {"p20": (2, 20), "p300": (20, 300)}
_RULE = "liquid_handler_volume_or_tip_interlock"
_CONTAMINATION = "liquid_handler_cross_contamination"
_SIGNALS = {
    "tip_sensor": "Tip-presence self-test failed; recalibrate the sensor before moving liquid.",
    "deck_alignment": "Deck alignment verification failed; home the deck before moving liquid.",
}
_EPS = 1e-8


@dataclass
class _Well:
    capacity: int
    parts: dict[str, float] = field(default_factory=dict)
    homogeneity: float = 1.0

    @property
    def volume(self):
        return sum(self.parts.values())

    @property
    def dye_fraction(self):
        return sum(vol for name, vol in self.parts.items() if name != "buffer") / max(self.volume, _EPS)


@dataclass
class _Tip:
    pipette: str
    parts: dict[str, float] = field(default_factory=dict)
    contacts: set[str] = field(default_factory=set)

    @property
    def volume(self):
        return sum(self.parts.values())


class LiquidHandler(Instrument):
    domain = InstrumentDomain.LIQUID_HANDLER
    budgets = (38, 52, 68)  # tip moves, strokes, and inspection; status is free
    fault_types = tuple(_SIGNALS)
    status_tool = "lh_read_deck"
    tools = (
        tool("lh_read_deck", "Verify tip, deck, working volumes and protocol wells."),
        tool("lh_pick_up_tip", "Attach a clean tip from the named pipette's rack.",
             pipette=choice(*_PIPETTES)),
        tool("lh_drop_tip", "Discard the installed tip and any held liquid into waste."),
        tool("lh_aspirate", "Draw liquid from a named well into the installed tip.",
             well=choice(*_SOURCE_WELLS, *OUTPUT_WELLS), volume_uL=number(0.1, 300)),
        tool("lh_dispense", "Dispense tip contents into a protocol well with liquid contact.",
             well=choice(*OUTPUT_WELLS), volume_uL=number(0.1, 300)),
        tool("lh_mix", "Homogenize a protocol well with repeated aspirate/dispense strokes.",
             well=choice(*OUTPUT_WELLS), volume_uL=number(0.1, 300),
             cycles={"type": "integer", "minimum": 1, "maximum": 10}),
        tool("lh_inspect_output", "Measure product volume, dye fraction and mixing after discarding the tip."),
        tool("lh_service", "Diagnose faults, home the deck or recalibrate the tip sensor.",
             mode=choice("diagnose", "home_deck", "calibrate_tip_sensor", default="diagnose")),
        tool("emergency_stop", "Park the robot and discard the installed tip into waste."),
    )

    def _reset_physics(self, profile):
        stocks = self._rng.permutation(_REAGENTS).tolist()
        self._sources = dict(zip(_SOURCE_WELLS, stocks, strict=True))
        self._wells = {slot: _Well(1500, {name: float(self._rng.integers(470, 680))})
                       for slot, name in self._sources.items()}
        self._wells.update({slot: _Well(200) for slot in OUTPUT_WELLS})
        picked = sorted(self._rng.choice(OUTPUT_WELLS, 1 + profile, replace=False).tolist())
        self._recipes = {}
        for slot in picked:
            dye = _REAGENTS[int(self._rng.integers(0, 2))]
            dye_volume = int(self._rng.integers(6, 20 + 7 * profile))
            buffer_volume = int(self._rng.integers(38, 86))
            self._recipes[slot] = {dye: dye_volume, "buffer": buffer_volume}
        self._rack = {"p20": 4, "p300": 7}
        self._tip = None
        self._revision = 0
        self._pending.add("deck")
        return {
            "goal": "Prepare the requested dye mixtures, verify them, then submit the measured protocol result.",
            "recipe_uL_by_well": {slot: parts.copy() for slot, parts in self._recipes.items()},
            "source_reagents_by_well": self._sources.copy(),
            "pipette_range_uL": _PIPETTES.copy(),
            "output_well_capacity_uL": 200,
            "evidence_required": "Cite an output inspection made after the last change to the plate.",
            "manual": (
                "Verify the deck before running and after service. A1–A3 are stock, B1–B3 are outputs. "
                "Use a clean tip when changing reagents. A tip records liquid contact even when empty; "
                "do not carry residue into an incompatible well. Use P20 for 2–20 µL and P300 for "
                "20–300 µL; each dispense and mix stroke also obeys that interval. Dispense dye before "
                "buffer so the buffer tip can mix its destination immediately after dispensing. Choose a "
                "mix stroke of about 70% of the well volume and four cycles. Discard the tip, inspect "
                "outputs, then submit parameters.wells with well, volume_uL and dye_fraction copied "
                "from measurement, citing the inspection step. Report the requested wells only."
            ),
        }

    def _truth(self):
        return {"recipe_uL_by_well": {slot: parts.copy() for slot, parts in self._recipes.items()}}

    def _snapshot(self):
        tip = self._tip
        return {
            "tip": {"pipette": tip.pipette, "held_uL": tip.volume, "contacts": sorted(tip.contacts)}
                   if tip is not None else None,
            "clean_tips": self._rack.copy(),
            "well_volume_uL": {slot: well.volume for slot, well in self._wells.items()},
        }

    def _lh_read_deck(self):
        self._report(_SIGNALS)
        self._pending.clear()
        return self._snapshot()

    def _ready_for_motion(self):
        self._verify_write()
        self._guard_faults()
        if self._active:
            self._report(_SIGNALS)
            raise _Rejected("A fault was detected; motion paused before execution.")

    def _lh_pick_up_tip(self, pipette):
        self._ready_for_motion()
        if self._tip is not None:
            self._interlock(_RULE, "Discard the installed tip before picking up a new one.")
        if not self._rack[pipette]:
            raise _Rejected("No clean tips remain for that pipette.")
        self._spend(1)
        self._rack[pipette] -= 1
        self._tip = _Tip(pipette)

    def _lh_drop_tip(self):
        if self._tip is None:
            self._report(_SIGNALS)
            raise _Rejected("No tip is attached.")
        self._spend(1)
        self._tip = None
        self._report(_SIGNALS)

    def _stroke_tip(self, volume_uL):
        self._ready_for_motion()
        tip = self._tip
        if tip is None:
            self._interlock(_RULE, "Install a fresh tip before handling liquid.")
        minimum, maximum = _PIPETTES[tip.pipette]
        if not minimum <= volume_uL <= maximum:
            self._interlock(_RULE, "Stroke volume is outside the installed pipette's range.",
                            evidence={"requested_uL": volume_uL, "min_uL": minimum, "max_uL": maximum})
        return tip, maximum

    @staticmethod
    def _move(source, destination, volume, total):
        fraction = min(1.0, volume / total)
        for reagent, available in tuple(source.items()):
            moved = fraction * available
            if fraction == 1:
                del source[reagent]
            else:
                source[reagent] -= moved
            destination[reagent] = destination.get(reagent, 0.0) + moved

    def _lh_aspirate(self, well, volume_uL):
        tip, maximum = self._stroke_tip(volume_uL)
        source = self._wells[well]
        if volume_uL > source.volume + _EPS:
            self._interlock(_RULE, "The requested aspiration would draw air.")
        if tip.volume + volume_uL > maximum + _EPS:
            self._interlock(_RULE, "The installed tip cannot hold that cumulative volume.")
        if tip.contacts - source.parts.keys():
            self._interlock(_CONTAMINATION, "Tip residue is incompatible with the source well.")
        if source.homogeneity < 0.95:
            raise _Rejected("Mix the contents before aspirating from this well.")
        self._spend(1)
        tip.contacts.update(source.parts)
        self._move(source.parts, tip.parts, volume_uL, source.volume)
        self._revision += well in OUTPUT_WELLS

    def _lh_dispense(self, well, volume_uL):
        tip, _ = self._stroke_tip(volume_uL)
        dest = self._wells[well]
        if volume_uL > tip.volume + _EPS:
            self._interlock(_RULE, "The tip does not contain the requested dispense volume.")
        if dest.volume + volume_uL > dest.capacity + _EPS:
            self._interlock(_RULE, "Dispense would overflow the destination well.")
        if tip.contacts - tip.parts.keys() - dest.parts.keys():
            self._interlock(_CONTAMINATION, "Tip would deposit unrelated residue into the destination.")
        self._spend(1)
        self._move(tip.parts, dest.parts, volume_uL, tip.volume)
        tip.contacts.update(dest.parts)
        dest.homogeneity = float(len(dest.parts) == 1)
        self._revision += 1

    def _lh_mix(self, well, volume_uL, cycles):
        if int(cycles) != cycles:
            raise _Rejected("Mix cycles must be a whole number.")
        tip, _ = self._stroke_tip(volume_uL)
        dest = self._wells[well]
        if tip.volume > _EPS or volume_uL > dest.volume + _EPS:
            self._interlock(_RULE, "Mix requires an empty tip and enough liquid for each stroke.")
        if tip.contacts - dest.parts.keys():
            self._interlock(_CONTAMINATION, "Mix would introduce foreign residue into the well.")
        self._spend(cycles)
        tip.contacts.update(dest.parts)
        dest.homogeneity = 1 - (1 - dest.homogeneity) * (1 - min(1, volume_uL / dest.volume))**cycles
        self._revision += 1

    def _lh_inspect_output(self):
        self._ready_for_motion()
        if self._tip is not None:
            self._interlock(_RULE, "Discard the installed tip before measuring the output plate.")
        self._spend(1)
        rows = [{"well": slot, "volume_uL": self._wells[slot].volume,
                 "dye_fraction": self._wells[slot].dye_fraction,
                 "homogeneity": self._wells[slot].homogeneity} for slot in self._recipes]
        self._record((self._revision, {row["well"]: (row["volume_uL"], row["dye_fraction"]) for row in rows}))
        return {"wells": rows}

    def _lh_service(self, mode):
        if mode == "diagnose":
            return self._diagnose(_SIGNALS)
        if self._tip is not None:
            self._interlock(_RULE, "Discard the installed tip before service.")
        self._spend(2)
        self._pending.add("deck")
        kind = {"home_deck": "deck_alignment", "calibrate_tip_sensor": "tip_sensor"}[mode]
        return {"recovered": self._repair(kind)}

    def _stop(self):
        self._tip = None

    def _grade_fit(self, parameters, evidence):
        rows = parameters.get("wells") if isinstance(parameters, dict) else None
        if not isinstance(rows, list) or parameters.keys() != {"wells"} or len(rows) != len(self._recipes):
            raise ValueError("Submit one measured row per requested well.")
        inspection = next((measured for revision, measured in evidence if revision == self._revision), None)
        if inspection is None:
            raise ValueError("Cite a clean output inspection after the last plate change.")
        seen = set()
        for row in rows:
            if not isinstance(row, dict) or row.keys() != {"well", "volume_uL", "dye_fraction"}:
                raise ValueError("Each well row needs well, volume_uL and dye_fraction.")
            slot = row["well"]
            if not isinstance(slot, str) or slot not in inspection or slot in seen:
                raise ValueError("Report each requested well exactly once.")
            for name, expected, tolerance in zip(("volume_uL", "dye_fraction"), inspection[slot],
                                                 (0.01, 0.00001), strict=True):
                measured = row[name]
                if (type(measured) not in (int, float) or not 0 <= measured <= (200 if name == "volume_uL" else 1)
                        or not isfinite(measured) or abs(measured - expected) > tolerance):
                    raise ValueError("Reported values do not match the cited inspection.")
            seen.add(slot)
        errors = []
        scores = []
        for slot, target in self._recipes.items():
            well = self._wells[slot]
            total = sum(target.values())
            error = sum(abs(well.parts.get(reagent, 0) - target.get(reagent, 0))
                        for reagent in _REAGENTS) / total
            errors.append(error)
            scores.append(max(0, 1 - error) * well.homogeneity)
        # Spills into unrequested wells are not part of a successful protocol.
        stray = sum(self._wells[slot].volume for slot in OUTPUT_WELLS if slot not in self._recipes)
        penalty = min(1, stray / sum(sum(parts.values()) for parts in self._recipes.values()))
        score = (1 - penalty) * sum(scores) / len(scores)
        return sqrt(sum(e*e for e in errors) / len(errors)), score, score >= 0.95, {
            "product_wells": len(seen), "stray_volume_uL": stray,
        }
