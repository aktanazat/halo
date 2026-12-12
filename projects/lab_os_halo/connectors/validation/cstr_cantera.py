"""Lab OS stirred-tank simulator against the same tank built in Cantera.

The simulator is driven only through its public tool calls (`execute_tool`). Its three hidden
rate parameters (`_k0`, `_ea`, `_dh`) and its right-hand-side function (`_balance`) are read, never
changed. The reference is a Cantera `ReactorNet`:

- an `ideal-condensed` phase of three species A, B, S with equal molar volume, molar mass and
  constant heat capacity, so density and volumetric heat capacity are constant, as in the simulator;
- an irreversible Arrhenius reaction A => B, linear in the concentration of A;
- a 1 L `ConstPressureReactor`, a mass flow controller for the feed, and a pressure controller
  for the outlet. Two walls connect the tank to a coolant reservoir and a tiny sensor reactor.

The coolant wall is linear by default. An `after_eval_walls` hook limits its heat removal
without changing the native mass or energy balances.

Shared theory family: both sides solve the same model, so agreement tests the simulator's
implementation (units, integration, event handling), not an independent experiment.

All instruments, data and replays are simulated. No real hardware was used.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

import cantera as ct
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

from connectors.core import DISCLOSURE
from connectors.validation import plotstyle

from lab_os.envs.registry import make_instrument  # isort: skip

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "cstr_cantera.json"
FIGURES = HERE / "figures"
MOLAR_VOLUME = 0.018
MOLAR_MASS = 18.0
SENSOR_MASS = 1e-10
TOLERANCES = {
    "timeseries_C_max_abs_mol_L": 2e-5,
    "timeseries_T_true_max_abs_K": 2e-4,
    "timeseries_T_sensor_max_abs_K": 2e-3,
    "timeseries_T_sensor_rmse_K": 1e-3,
    "timeseries_Q_max_abs_W": 0.02,
    "steady_conversion_abs": 1e-5,
    "steady_T_abs_K": 1e-4,
    "settled_C_abs_mol_L": 2e-4,
    "settled_T_abs_K": 2e-3,
    "alarm_time_abs_s": 0.02,
    "scurve_T_max_abs_K": 1e-4,
    "scurve_fold_coolant_max_abs_K": 1e-4,
    "rhs_vs_cantera_T_max_abs_K": 2e-4,
    "rhs_vs_cantera_C_max_abs_mol_L": 2e-5,
    "branch_dynamic_final_T_max_abs_K": 0.01,
    "branch_dynamic_final_C_max_abs_mol_L": 0.001,
    "cold_start_tight_T_sensor_max_abs_K": 1e-5,
}


@dataclass(frozen=True)
class Plant:
    """Simulator constants, read from the public briefing, plus the hidden rate parameters."""

    k0: float
    ea: float
    dh: float
    volume_L: float
    rho_cp: float
    ua_max: float
    q_max: float
    lag_s: float

    @classmethod
    def from_simulator(cls, sim, briefing) -> Plant:
        const, bounds = briefing["constants"], briefing["safety_bounds"]
        return cls(sim._k0, sim._ea, sim._dh, const["volume_L"],
                   const["volumetric_heat_capacity_J_L_K"], bounds["UA_max_W_K"],
                   bounds["jacket_limit_W"], const["nominal_thermocouple_lag_s"])

    def describe(self):
        values = asdict(self)
        values["log10_k0_per_s"] = float(np.log10(values.pop("k0")))
        return values


def mechanism(plant: Plant) -> str:
    """In-code Cantera mechanism. Concentrations in kmol/m3 equal mol/L."""
    cp = plant.rho_cp * 1000.0 * MOLAR_VOLUME
    thermo = f"{{model: constant-cp, T0: 298.15, s0: 0.0, cp0: {cp!r}, h0: %s}}"
    eos = f"{{model: constant-volume, molar-volume: {MOLAR_VOLUME}}}"
    species = "".join(
        f"- name: {name}\n  composition: {{Xx: 1}}\n  thermo: {thermo % h0}\n"
        f"  equation-of-state: {eos}\n"
        for name, h0 in (("A", "0.0"), ("B", repr(plant.dh * 1000.0)), ("S", "0.0"))
    )
    return (
        "units: {length: m, quantity: kmol, activation-energy: J/mol}\n"
        f"elements:\n- symbol: Xx\n  atomic-weight: {MOLAR_MASS}\n"
        "phases:\n- name: liquid\n  thermo: ideal-condensed\n  elements: [Xx]\n"
        "  species: [A, B, S]\n  kinetics: bulk\n  reactions: all\n"
        "  standard-concentration-basis: species-molar-volume\n"
        "  state: {T: 300.0, P: 101325.0, X: {S: 1.0}}\n"
        f"species:\n{species}"
        "reactions:\n- equation: A => B\n"
        f"  rate-constant: {{A: {plant.k0!r}, b: 0.0, Ea: {plant.ea!r}}}\n"
    )


class JacketedReactor(ct.ExtensibleConstPressureReactor):
    """Constant-pressure reactor whose linear wall is corrected to the saturating jacket law."""

    ua = 0.0
    coolant_K = 300.0
    q_max = 0.0

    def after_eval_walls(self, t):
        delta = self.T - self.coolant_K
        self.heat_rate += self.ua * delta - jacket_removal(
            self.T, self.coolant_K, self.ua, self.q_max)


def jacket_removal(temperature, coolant, ua, q_max):
    return min(q_max, ua * max(0.0, temperature - coolant))


class CanteraCstr:
    """The reference tank. Times are seconds since construction; setpoints apply immediately."""

    def __init__(self, plant: Plant, concentration: float, temperature: float):
        self.plant = plant
        yaml = mechanism(plant)
        self.solution = ct.Solution(yaml=yaml)
        self.solution.TPX = temperature, ct.one_atm, self._mole_fractions(concentration)
        self._feed_sol = ct.Solution(yaml=yaml)
        self._coolant_sol = ct.Solution(yaml=yaml)
        sensor_sol = ct.Solution(yaml=yaml)
        sensor_sol.TPX = temperature, ct.one_atm, {"S": 1.0}
        self._feed_res = ct.Reservoir(self._feed_sol, clone=False)
        self._coolant_res = ct.Reservoir(self._coolant_sol, clone=False)
        outlet = ct.Reservoir(ct.Solution(yaml=yaml), clone=False)
        self.reactor = JacketedReactor(self.solution, volume=plant.volume_L * 1e-3,
                                       name="tank", clone=False)
        sensor_volume = SENSOR_MASS / (MOLAR_MASS / MOLAR_VOLUME)
        self.sensor = ct.ConstPressureReactor(sensor_sol, volume=sensor_volume, name="tc",
                                              clone=False)
        self._feed_valve = ct.MassFlowController(self._feed_res, self.reactor)
        ct.PressureController(self.reactor, outlet, primary=self._feed_valve, K=1e-5)
        self.jacket = ct.Wall(self.reactor, self._coolant_res, A=1.0, U=0.0)
        cp_mass = self.solution.cp_mass
        ct.Wall(self.reactor, self.sensor, A=1.0, U=SENSOR_MASS * cp_mass / plant.lag_s)
        self.reactor.q_max = plant.q_max
        self.net = ct.ReactorNet([self.reactor, self.sensor])
        self.net.rtol, self.net.atol = 1e-10, 1e-13
        self.set_feed(1 / 60, 5.0, 350.0)
        self.set_cooling(280.0, 1.0)

    def _mole_fractions(self, concentration):
        return {"A": concentration * MOLAR_VOLUME, "S": 1.0 - concentration * MOLAR_VOLUME}

    def set_feed(self, flow_L_s, concentration, temperature):
        self._feed_sol.TPX = temperature, ct.one_atm, self._mole_fractions(concentration)
        self._feed_res.syncState()
        self._feed_valve.mass_flow_rate = flow_L_s * 1e-3 * self.solution.density
        self.feed = (flow_L_s, concentration, temperature)
        self.net.reinitialize()

    def set_cooling(self, coolant_K, duty):
        self._coolant_sol.TP = coolant_K, ct.one_atm
        self._coolant_res.syncState()
        ua = self.plant.ua_max * duty
        self.jacket.heat_transfer_coeff = ua
        self.reactor.ua, self.reactor.coolant_K = ua, coolant_K
        self.cooling = (coolant_K, duty)
        self.net.reinitialize()

    @property
    def time(self):
        return self.net.time

    def advance(self, seconds):
        self.net.advance(self.net.time + seconds)

    def state(self):
        t = self.reactor.T
        return {
            "t": self.net.time, "C": float(self.reactor.phase.concentrations[0]),
            "T_true": t, "T_sensor": self.sensor.T,
            "Q_W": jacket_removal(t, self.reactor.coolant_K, self.reactor.ua, self.plant.q_max),
        }

    def dTdt(self):
        """Temperature derivative from Cantera thermodynamics and kinetics at the current state."""
        watts = heat_balance_W(self.reactor.phase, self.feed[0], self.feed[2], self.cooling[0],
                               self.reactor.ua, self.plant)
        return watts / (self.plant.rho_cp * self.plant.volume_L)


def heat_balance_W(sol, flow_L_s, feed_K, coolant_K, ua, plant: Plant) -> float:
    """Sensible inlet mixing, reaction heating and jacket removal, in W."""
    flow = flow_L_s * 1e-3 * sol.density
    reaction = sol.heat_release_rate * plant.volume_L * 1e-3
    jacket = jacket_removal(sol.T, coolant_K, ua, plant.q_max)
    return flow * sol.cp_mass * (feed_K - sol.T) + reaction - jacket


@dataclass
class Scenario:
    name: str
    title: str
    seed: int
    ops: tuple
    difficulty: str = "easy"


def run_public(scn: Scenario):
    """Drive the simulator with `scn.ops`; return per-read rows and the hidden plant."""
    sim = make_instrument("cstr")
    briefing = sim.reset(scn.seed, scn.difficulty, [])
    plant = Plant.from_simulator(sim, briefing)
    initial = briefing["telemetry"]
    rows, setpoints = [], []

    def call(tool, **arguments):
        result = sim.execute_tool(tool, arguments)
        if not result.ok:
            raise RuntimeError(f"{scn.name}: {tool} {arguments} refused: {result.error}")
        return result

    def read(wait_s=0):
        telemetry = call("read_reactor_state", wait_s=wait_s).telemetry
        rows.append({
            "t": telemetry["elapsed_s"], "C": telemetry["C_A"], "T_sensor": telemetry["T"],
            "T_true": telemetry["T"] + plant.lag_s * telemetry["dT_dt"],
            "Q_W": telemetry["jacket_heat_W"], "alarm": telemetry["thermal_alarm"],
            "reason": telemetry["thermal_warning_reason"],
            "time_alarm": telemetry["thermal_warning_time_s"],
        })

    read()
    t0 = {"C": initial["C_A"], "T": initial["T"]}
    for op, *args in scn.ops:
        now = rows[-1]["t"]
        if op == "feed":
            call("set_feed", flow_L_s=args[0], concentration_mol_L=args[1], temperature_K=args[2])
            setpoints.append((now, "feed", tuple(args)))
            call("read_reactor_state", wait_s=0)
        elif op == "cool":
            call("set_cooling", coolant_K=args[0], jacket_duty=args[1])
            setpoints.append((now, "cool", tuple(args)))
            call("read_reactor_state", wait_s=0)
        elif op == "read":
            if not rows[-1]["alarm"]:
                read(wait_s=args[0])
        elif op == "quench":
            setpoints.append((now, "quench", ()))
            call("quench_cool", mode="quench", wait_s=args[0])
            read()
        else:
            raise ValueError(op)
    return sim, plant, rows, setpoints, t0, briefing["safety_bounds"]


def replay_in_cantera(plant: Plant, t0, setpoints, times):
    """Advance the Cantera tank through the same setpoints to each public read time."""
    tank = CanteraCstr(plant, t0["C"], t0["T"])
    events = list(setpoints)
    states = []
    for target in times:
        while events and events[0][0] < target:
            start = events[0][0]
            if start > tank.time:
                tank.advance(start - tank.time)
            _, kind, args = events.pop(0)
            if kind == "feed":
                tank.set_feed(*args)
            elif kind == "cool":
                tank.set_cooling(*args)
            else:
                tank.set_feed(0.0, tank.feed[1], tank.feed[2])
                tank.set_cooling(275.0, 1.0)
        if target > tank.time:
            tank.advance(target - tank.time)
        states.append(tank.state())
    return states


class Point(NamedTuple):
    flow: float
    concentration: float
    feed_K: float
    coolant_K: float
    duty: float

    def inputs(self, plant):
        return (self.flow / plant.volume_L, self.concentration, self.feed_K, self.coolant_K,
                self.duty * plant.ua_max, plant.lag_s)

    def configure(self, tank):
        tank.set_feed(self.flow, self.concentration, self.feed_K)
        tank.set_cooling(self.coolant_K, self.duty)


BASE = Point(1 / 60, 5.0, 350.0, 280.0, 1.0)
STEP_TARGET = Point(1 / 45, 3.0, 340.0, 285.0, 0.85)
LOW_LOAD = Point(1 / 75, 2.0, 330.0, 290.0, 0.75)
ALARM_POINT = BASE._replace(duty=0.4)
BRANCH_POINT = BASE._replace(coolant_K=290.0, duty=0.7)


def holds(seconds, count):
    return (("read", seconds),) * count


SCENARIOS = (
    Scenario("cold_start", "Cold startup", 3, holds(10, 12) + holds(30, 24)),
    Scenario("feed_and_cooling_step", "Feed and cooling step", 7, holds(10, 12) + (
        ("feed", *STEP_TARGET[:3]), ("cool", *STEP_TARGET[3:]),
    ) + holds(10, 12) + holds(30, 20)),
    Scenario("low_load", "Lower feed load", 12, (
        ("feed", *LOW_LOAD[:3]), ("cool", *LOW_LOAD[3:]),
    ) + holds(10, 12) + holds(30, 24)),
    Scenario("warning_and_quench", "Thermal warning and quench", 0, (
        ("cool", *ALARM_POINT[3:]),
    ) + holds(5, 40) + (("quench", 5),) + holds(5, 19), "standard"),
)


def error_metrics(observed, reference):
    expected = np.asarray(reference)
    error = np.asarray(observed) - expected
    return {"max_abs": float(np.max(np.abs(error))),
            "max_relative": float(np.max(np.abs(error) / np.abs(expected))),
            "rmse": float(np.sqrt(np.mean(error**2)))}


def thermal_balances(sim, plant):
    """Return temperature-to-equilibrium concentration and residual functions in mol/L and W."""
    sol = ct.Solution(yaml=mechanism(plant))

    def sim_balance(t, point):
        inputs = point.inputs(plant)
        source = sim._balance((0, t, t), inputs)[0]
        slope = sim._balance((1, t, t), inputs)[0] - source
        c = -source / slope
        return c, sim._balance((c, t, t), inputs)[1] * plant.rho_cp * plant.volume_L

    def cantera_balance(t, point):
        sol.TP = t, ct.one_atm
        dilution = point.flow / plant.volume_L
        c = dilution * point.concentration / (dilution + sol.forward_rate_constants[0])
        sol.X = {"A": c * MOLAR_VOLUME, "S": 1 - c * MOLAR_VOLUME}
        return float(c), heat_balance_W(sol, point.flow, point.feed_K, point.coolant_K,
                                       point.duty * plant.ua_max, plant)

    return sim_balance, cantera_balance


def equilibria(balance, point):
    """Bracket all isolated equilibria in the temperature range searched."""
    def residual(t):
        return balance(t, point)[1]

    grid = np.linspace(270.0, 475.0, 821)
    values = [residual(t) for t in grid]
    roots = [brentq(residual, left, right, xtol=1e-10)
             for left, right, x, y in zip(grid[:-1], grid[1:], values[:-1], values[1:], strict=True)
             if x * y < 0]
    roots.extend(t for t, value in zip(grid, values, strict=True) if value == 0)
    return [(t, balance(t, point)[0]) for t in sorted(roots)]


def alarm_comparison(plant, initial, expected_time, bounds):
    """Bracket the warning independently on a Cantera trace, then interpolate its time."""
    tank = CanteraCstr(plant, initial["C"], initial["T"])
    ALARM_POINT.configure(tank)
    warning = bounds["warning_temperature_K"]
    rate_start = bounds["rate_warning_temperature_K"]
    threshold = bounds["rate_warning_K_s"]

    def criterion():
        return max((tank.reactor.T - warning) / 20,
                   min((tank.reactor.T - rate_start) / 20, tank.dTdt() / threshold - 1))

    dt = 0.02
    previous = criterion()
    while tank.time < expected_time + 2.0:
        tank.advance(dt)
        current = criterion()
        if previous < 0 <= current:
            time = tank.time - dt * current / (current - previous)
            return {"simulator_s": expected_time, "cantera_s": time,
                    "absolute_error_s": abs(expected_time - time), "bracket_s": dt}
        previous = current
    raise RuntimeError("Cantera trace did not reach the warning threshold")


def evaluate(scenario):
    sim, plant, rows, setpoints, initial, bounds = run_public(scenario)
    reference = replay_in_cantera(plant, initial, setpoints, [r["t"] for r in rows])
    fields = ("C", "T_true", "T_sensor", "Q_W")
    trace_errors = {
        k: error_metrics([r[k] for r in rows], [r[k] for r in reference]) for k in fields
    }
    metrics = {
        "timeseries_C_max_abs_mol_L": trace_errors["C"]["max_abs"],
        "timeseries_T_true_max_abs_K": trace_errors["T_true"]["max_abs"],
        "timeseries_T_sensor_max_abs_K": trace_errors["T_sensor"]["max_abs"],
        "timeseries_T_sensor_rmse_K": trace_errors["T_sensor"]["rmse"],
        "timeseries_Q_max_abs_W": trace_errors["Q_W"]["max_abs"],
    }
    report = {"case": scenario.name, "seed": scenario.seed, "difficulty": scenario.difficulty,
              "plant": plant.describe(), "samples": len(rows), "last_sample_s": rows[-1]["t"],
              "setpoint_changes": setpoints, "time_series_errors": trace_errors}
    if scenario.name == "cold_start":
        times = [row["t"] for row in rows]
        tight = integrate_balance(sim, plant, BASE, (initial["C"], initial["T"]), times)
        comparisons = {
            "public_vs_tight": error_metrics([r["T_sensor"] for r in rows], tight[2]),
            "tight_vs_cantera": error_metrics(tight[2], [r["T_sensor"] for r in reference]),
        }
        report["cold_start_sensor_integration_K"] = comparisons
        metrics["cold_start_tight_T_sensor_max_abs_K"] = comparisons["tight_vs_cantera"]["max_abs"]
    if scenario.name == "warning_and_quench":
        alarm = next(row for row in rows if row["alarm"])
        comparison = alarm_comparison(plant, initial, alarm["time_alarm"], bounds)
        report["warning"] = {"reason": alarm["reason"], **comparison}
        report["warning"]["cleared_after_quench"] = not rows[-1]["alarm"]
        metrics["alarm_time_abs_s"] = comparison["absolute_error_s"]
    else:
        point = {"cold_start": BASE, "feed_and_cooling_step": STEP_TARGET,
                 "low_load": LOW_LOAD}[scenario.name]
        left, right = thermal_balances(sim, plant)
        t_sim, c_sim = equilibria(left, point)[0]
        t_ct, c_ct = equilibria(right, point)[0]
        metrics.update({
            "steady_conversion_abs": abs(c_ct - c_sim) / point.concentration,
            "steady_T_abs_K": abs(t_ct - t_sim),
            "settled_C_abs_mol_L": abs(rows[-1]["C"] - c_ct),
            "settled_T_abs_K": abs(rows[-1]["T_true"] - t_ct),
        })
        report["equilibrium"] = {"point": point._asdict(), "simulator_T_K": t_sim,
                                 "cantera_T_K": t_ct, "simulator_C_mol_L": c_sim,
                                 "cantera_C_mol_L": c_ct, "simulator_terminal_T_K": rows[-1][
                                     "T_true"], "simulator_terminal_C_mol_L": rows[-1]["C"]}
    report["metrics"] = metrics
    return report, (rows, reference)


def branch_folds(balance, plant):
    """Find extrema of coolant temperature along the unsaturated jacket's equilibrium curve."""
    no_jacket = BRANCH_POINT._replace(duty=0)
    ua = BRANCH_POINT.duty * plant.ua_max

    def coolant_for(t):
        return t - balance(t, no_jacket)[1] / ua

    grid = np.linspace(315, 385, 141)
    y = [coolant_for(t) for t in grid]
    folds = {}
    for i in range(1, len(grid) - 1):
        high, low = y[i] > max(y[i - 1], y[i + 1]), y[i] < min(y[i - 1], y[i + 1])
        if high or low:
            sign = -1 if high else 1
            t = minimize_scalar(lambda t, sign=sign: sign * coolant_for(t), method="bounded",
                                bounds=(grid[i - 1], grid[i + 1]), options={"xatol": 1e-9}).x
            if 0 < balance(t, no_jacket)[1] < plant.q_max:
                folds["ignition" if high else "extinction"] = {"coolant_K": coolant_for(t),
                                                             "reactor_K": float(t)}
    return folds


def integrate_balance(sim, plant, point, initial, times):
    inputs = point.inputs(plant)
    tight = solve_ivp(lambda _, y: sim._balance(y, inputs), (times[0], times[-1]),
                      (*initial, initial[1]), t_eval=times, method="DOP853",
                      rtol=1e-11, atol=1e-12, max_step=5.0)
    if not tight.success:
        raise RuntimeError(tight.message)
    return tight.y


def balance_trajectory(sim, plant, point, initial, duration):
    """Compare the tool-free integrations from hot and cold initial states."""
    times = np.linspace(0, duration, 141)
    tight = integrate_balance(sim, plant, point, initial, times)

    tank = CanteraCstr(plant, *initial)
    point.configure(tank)
    ref = [tank.state()]
    for t in times[1:]:
        tank.advance(t - tank.time)
        ref.append(tank.state())
    return tight, ref


def evaluate_branches(coolants=None):
    sim = make_instrument("cstr")
    plant = Plant.from_simulator(sim, sim.reset(0, "standard", []))
    left, right = thermal_balances(sim, plant)
    if coolants is None:
        coolants = np.linspace(275, 305, 121)
    rows = []
    for coolant in coolants:
        point = BRANCH_POINT._replace(coolant_K=float(coolant))
        roots_sim, roots_ct = equilibria(left, point), equilibria(right, point)
        for (ts, cs), (tr, cr) in zip(roots_sim, roots_ct, strict=True):
            y = np.array([cs, ts, ts])
            inputs = point.inputs(plant)
            step = 1e-4
            perturb = np.eye(3) * step
            jac = np.column_stack([(np.array(sim._balance(y + h, inputs))
                                    - sim._balance(y - h, inputs)) / (2 * step) for h in perturb])
            stable = bool(np.max(np.linalg.eigvals(jac).real) < 0)
            rows.append({"coolant_K": float(coolant), "simulator_K": ts, "cantera_K": tr,
                         "simulator_mol_L": cs, "cantera_mol_L": cr, "stable": stable})

    folds = {"simulator": branch_folds(left, plant), "cantera": branch_folds(right, plant)}
    fold_error = max(abs(folds["simulator"][key]["coolant_K"] - folds["cantera"][key]["coolant_K"])
                     for key in ("ignition", "extinction"))
    roots = equilibria(right, BRANCH_POINT)
    trajectories = []
    # The edge case crosses both jacket limits because its feed is colder than its coolant.
    cases = (
        ("cold_branch", BRANCH_POINT, (4.8, 305.0), 900, roots[0]),
        ("hot_branch", BRANCH_POINT, (0.5, 382.0), 4200, roots[-1]),
        ("jacket_limits", Point(1 / 60, 1.0, 290.0, 310.0, 1.0), (0.08, 388.0), 900, None),
    )
    for name, point, initial, duration, target in cases:
        rhs, ref = balance_trajectory(sim, plant, point, initial, duration)
        c_error = error_metrics(rhs[0], [r["C"] for r in ref])
        t_error = error_metrics(rhs[1], [r["T_true"] for r in ref])
        s_error = error_metrics(rhs[2], [r["T_sensor"] for r in ref])
        trajectories.append({"case": name, "point": point._asdict(), "initial_C_mol_L": initial[0],
                             "initial_T_K": initial[1], "samples": len(ref), "duration_s": duration,
                             "C_mol_L": c_error, "T_K": t_error, "sensor_K": s_error,
                             "jacket_range_W": [min(r["Q_W"] for r in ref),
                                                max(r["Q_W"] for r in ref)]})
        if target is not None:
            trajectories[-1]["final_T_abs_K"] = abs(target[0] - ref[-1]["T_true"])
            trajectories[-1]["final_C_abs_mol_L"] = abs(target[1] - ref[-1]["C"])
    metrics = {
        "scurve_T_max_abs_K": max(abs(r["simulator_K"] - r["cantera_K"]) for r in rows),
        "scurve_fold_coolant_max_abs_K": fold_error,
        "rhs_vs_cantera_T_max_abs_K": max(r["T_K"]["max_abs"] for r in trajectories),
        "rhs_vs_cantera_C_max_abs_mol_L": max(r["C_mol_L"]["max_abs"] for r in trajectories),
        "branch_dynamic_final_T_max_abs_K": max(r["final_T_abs_K"] for r in trajectories[:2]),
        "branch_dynamic_final_C_max_abs_mol_L": max(r["final_C_abs_mol_L"]
                                                   for r in trajectories[:2]),
    }
    return {"point": BRANCH_POINT._asdict(), "seed": 0, "difficulty": "standard",
            "plant": plant.describe(), "search_range_K": [270, 475],
            "roots": rows, "folds": folds, "trajectories": trajectories, "metrics": metrics}


def passes(metrics):
    return {key: bool(value <= TOLERANCES[key]) for key, value in metrics.items()}


def figures(runs, branches):
    plotstyle.apply()
    plt = plotstyle.plt
    fig, axes = plt.subplots(2, 2, figsize=(9, 5), layout="constrained")
    selected = zip(SCENARIOS[1::2], runs[1::2], strict=True)
    for i, (case, (report, (rows, ref))) in enumerate(selected):
        for ax, key, label in zip(axes[:, i], ("T_true", "C"),
                                  ("Outlet temperature (K)", "Outlet A (mol/L)"), strict=True):
            ax.plot([r["t"] for r in rows], [r[key] for r in rows], color=plotstyle.SIM,
                    label="Simulator")
            ax.plot([r["t"] for r in ref], [r[key] for r in ref], "--", color=plotstyle.REF,
                    label="Cantera")
            if warning := report.get("warning"):
                ax.axvline(warning["simulator_s"], color=plotstyle.GREY, linestyle=":",
                           label="Warning and quench")
            ax.set_ylabel(label)
        axes[0, i].set_title(case.title)
        axes[-1, i].set_xlabel("Time (s)")
        axes[0, i].legend()
    fig.suptitle("CSTR outlet temperature and concentration")
    plotstyle.save(fig, FIGURES, "cstr_outlet_transients")

    fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
    for scenario, (_, (rows, ref)) in zip(SCENARIOS, runs, strict=True):
        if scenario.name == "warning_and_quench":
            continue
        ax.plot([r["t"] for r in rows],
                [1e3 * (a["T_sensor"] - b["T_sensor"]) for a, b in zip(rows, ref, strict=True)],
                label=scenario.title)
    ax.axhline(0, color=plotstyle.REF, linestyle="--", linewidth=0.8)
    ax.set(title="Thermocouple residuals at public read times", xlabel="Time (s)",
           ylabel="Simulator minus Cantera (mK)")
    ax.legend(ncols=3)
    plotstyle.save(fig, FIGURES, "cstr_thermocouple_residuals")

    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    roots = branches["roots"]
    for index, (key, color, marker, label) in enumerate((
        ("simulator_K", plotstyle.SIM, "o", "Simulator"),
        ("cantera_K", plotstyle.REF, "+", "Cantera"),
    )):
        for stable in (True, False):
            rows = [r for r in roots if r["stable"] == stable]
            size = 13 if stable else 8
            ax.scatter([r["coolant_K"] for r in rows], [r[key] for r in rows], s=size,
                       marker=marker, color=color, alpha=0.9 if stable else 0.4,
                       label=f"{label}, {'stable' if stable else 'unstable'}", zorder=3 + index)
    for name, fold in branches["folds"]["cantera"].items():
        right = name == "ignition"
        ax.annotate(name.capitalize(), (fold["coolant_K"], fold["reactor_K"]),
                    xytext=(22 if right else -22, 0), textcoords="offset points",
                    va="center", ha="left" if right else "right", color=plotstyle.GREY,
                    arrowprops={"arrowstyle": "-", "color": plotstyle.GREY, "lw": 0.8})
    ax.axhline(350, color=plotstyle.GREY, linewidth=0.8, linestyle=":")
    ax.text(304.5, 351, "350 K warning threshold", ha="right", color=plotstyle.GREY, fontsize=8)
    ax.set(title="CSTR steady temperatures as coolant temperature changes",
           xlabel="Coolant temperature (K)", ylabel="Reactor temperature (K)")
    ax.legend(ncols=2, loc="upper left")
    plotstyle.save(fig, FIGURES, "cstr_steady_branches")


def main():
    runs = [evaluate(scenario) for scenario in SCENARIOS]
    branches = evaluate_branches()
    metrics = dict(branches["metrics"])
    for report, _ in runs:
        for key, value in report["metrics"].items():
            metrics[key] = max(value, metrics.get(key, 0.0))
    pass_flags = passes(metrics)
    report = {"disclosure": DISCLOSURE, "versions": {"cantera": ct.__version__,
              "numpy": np.__version__, "scipy": scipy.__version__},
              "metrics": metrics, "tolerances": TOLERANCES, "pass_flags": pass_flags,
              "passed": all(pass_flags.values()), "cases": [r for r, _ in runs],
              "branches": branches}
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                       encoding="utf-8")
    figures(runs, branches)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
