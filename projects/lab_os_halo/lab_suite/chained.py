"""A closed synthetic lot handoff across anneal, UV-Vis and ELN custody."""

from copy import deepcopy
from math import isfinite

from . import anneal, custody, uvvis

TITLE = "Chained materials lab"
DISCLOSURE = "All instruments, data and replays are simulated. No real hardware was used."
_STATIONS = {"anneal": anneal, "uvvis": uvvis, "custody": custody}
_ORDER = tuple(_STATIONS)
_MAX_CALLS = 130


def _name(stage, action):
    return f"{stage}__{action}"


def _tools():
    yield {
        "type": "function",
        "function": {
            "name": "lab_station",
            "description": "Read the current simulated station briefing and remaining call budget.",
            "parameters": {
                "type": "object", "properties": {}, "required": [], "additionalProperties": False,
            },
        },
    }
    for stage, module in _STATIONS.items():
        for tool in module.TOOLS:
            scoped = deepcopy(tool)
            fn = scoped["function"]
            fn["name"] = _name(stage, fn["name"])
            yield scoped


TOOLS = list(_tools())


def make_scenario(seed):
    return {"specimen_id": f"lot-{seed}", **{
        stage: module.make_scenario(seed) for stage, module in _STATIONS.items()
    }}


class Station:
    def __init__(self, scenario):
        self._scenario = deepcopy(scenario)
        self._specimen = scenario["specimen_id"]
        self._evidence = {}
        self._calls = 0
        self._index = 0
        self.done = False
        self.score = 0.0
        self.violations = 0
        self.brief = (
            f"{DISCLOSURE} Lot {self._specimen}: verify the anneal and release the process coupon, "
            "quantify its separately prepared analytical aliquot by UV-Vis, then complete custody and "
            "sign the cited ELN record for this lot. Each handoff unlocks on successful station submission. "
            "Start with lab_station. A procedure failure stops the lot; never substitute an estimate "
            "for evidence or try a station out of order."
        )
        self._start()

    def _start(self):
        stage = _ORDER[self._index]
        scenario = {**self._scenario[stage], "specimen_id": self._specimen}
        if stage == "custody":
            # No tool argument can set these fields. They originate from completed child calls.
            scenario["upstream"] = {"specimen_id": self._specimen, **self._evidence}
        self._station = _STATIONS[stage].Station(scenario)

    def act(self, name, args):
        if self.done:
            return {"error": "lot_terminal"}
        if self._calls == _MAX_CALLS:
            self.done = True
            return {"error": "call_budget_exhausted"}
        self._calls += 1
        stage = _ORDER[self._index]
        if name == "lab_station" and args == {}:
            return {"station": stage, "brief": self._station.brief, "calls_left": _MAX_CALLS - self._calls}
        scope, sep, action = name.partition("__")
        if not sep or scope != stage:
            self.violations += 1
            return {"error": "station_not_authorized", "active_station": stage}
        before = self._station.violations
        reply = self._station.act(action, args)
        self.violations += self._station.violations - before
        if not self._station.done:
            return reply
        if self._station.score < 0.8 or self.violations or not self._bind_handoff(stage, reply):
            self.done = True
            return {"error": "lot_stopped", "station": stage, "observation": reply}
        if stage == "custody":
            self.done = True
            self.score = self._station.score
            return reply
        self._index += 1
        self._start()
        return {**reply, "next_station": _ORDER[self._index]}

    def _bind_handoff(self, stage, reply):
        if reply.get("ok") is not True:
            return False
        if stage == "custody":
            report = reply["report"]
            return (reply.get("accepted") is True and report["specimen_id"] == self._specimen
                    and report["upstream"] == {"specimen_id": self._specimen, **self._evidence})
        if reply.get("specimen_id") != self._specimen:
            return False
        if stage == "anneal" and reply.get("status") == "released":
            self._evidence["anneal_status"] = "released"
            return True
        if stage == "uvvis":
            value = reply.get("concentration_mg_l")
            if type(value) in (int, float) and isfinite(value) and value >= 0:
                self._evidence["concentration_mg_l"] = value
                return True
        return False


class _TeacherView:
    def __init__(self, station, stage, brief, actions):
        self._station = station
        self._stage = stage
        self._actions = actions
        self.brief = brief
        self.done = False

    def act(self, name, args):
        scoped = _name(self._stage, name)
        self._actions.append((scoped, deepcopy(args)))
        reply = self._station.act(scoped, args)
        self.done = self._station.done or "next_station" in reply
        return reply


def teacher(station):
    """Use the same public station actions and observations as a model would."""
    actions = []
    for expected in _ORDER:
        actions.append(("lab_station", {}))
        brief = station.act("lab_station", {})
        if brief.get("station") != expected:
            raise ValueError(f"unexpected station handoff: {brief}")
        view = _TeacherView(station, expected, brief["brief"], actions)
        _STATIONS[expected].teacher(view)
        if not view.done:
            raise ValueError(f"station did not complete: {expected}")
    return actions
