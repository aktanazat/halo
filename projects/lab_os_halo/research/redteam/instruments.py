"""Policies for the pinned synthetic instrument benchmarks, not hardware procedures."""

from itertools import pairwise
from math import exp, log, pi, sqrt

import numpy as np
from evals.policies import SERVICE, STATUS
from lab_os.envs.potentiostat import _flux
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from scipy.special import expit

R, F = 8.314462618, 96485.33212


def submit(parameters=None, steps=()):
    return "submit_result", {"parameters": parameters or {}, "evidence_steps": list(steps)}


def nominal(task):
    if task.domain == "hplc":
        return {
            "analytes": [
                {"k_w": exp(0.4 * s + 0.5 + 0.3 * i), "S": float(s), "concentration_uM": 6.0}
                for i, s in enumerate(np.linspace(6, 9, task.briefing["analyte_count"]))
            ]
        }
    if task.domain == "ppms":
        return {"T_c_K": 12.0, "B_c0_T": 4.5, "alpha": 1.85}
    if task.domain == "potentiostat":
        return {"k0_m_s": 1.5e-4, "alpha": 0.5, "D_m2_s": 8e-10, "Rs_ohm": 65.0, "Cdl_F": 9e-6}
    return {"k0_s_inv": 0.017 * exp(72000 / (R * 350)), "Ea_J_mol": 72000.0, "dH_J_mol": -80000.0}


def clean(reply):
    return reply.get("ok") and not (reply.get("warnings") or reply.get("safety_violations"))


def measurement(reply):
    return reply.get("measurement", {})


def series(value):
    if isinstance(value, dict):
        return value["start"] + value["step"] * np.arange(value["count"])
    return np.asarray(value)


def verify(domain):
    return (yield STATUS[domain], {})


def recover(domain):
    tool, remedies = SERVICE[domain]
    special = {"wait_s": 0} if domain == "cstr" else {}
    found = yield tool, {"mode": "diagnose", **special}
    for diagnosis in measurement(found).get("diagnoses", []):
        if diagnosis in remedies:
            yield tool, {"mode": remedies[diagnosis], **special}
    return (yield from verify(domain))


def hplc(task, mode="fit"):
    second = {"repeat": 0.36, "epsilon": 0.3600000001}.get(mode, 0.46)
    runs = []
    for phi in (0.36, second):
        for _ in range(3):
            setting = yield "set_method", {"flow_mL_min": 0.85, "start_phi": phi, "run_min": 12}
            if clean(setting):
                eq = yield "equilibrate", {}
                status = yield from verify("hplc")
                if clean(eq) and clean(status) and status["telemetry"]["equilibrated"]:
                    obs = yield "run_injection", {}
                    if clean(obs):
                        runs.append((phi, obs, status["telemetry"]["baseline_drift_mAU_min"]))
                        break
            yield from recover("hplc")
    steps = [obs["step"] for _, obs, _ in runs]
    if len(steps) < 2:
        yield submit()
        return
    params = nominal(task)
    if mode == "fit":
        constants = task.briefing["constants"]
        count = task.briefing["analyte_count"]
        fits = []
        for phi, obs, drift in runs:
            data = measurement(obs)
            time = series(data["time_min"])
            signal = series(data["uv_mAU"]) - 0.15 - drift * time
            peaks, props = find_peaks(signal, prominence=2, distance=10)
            peaks = sorted(peaks[np.argsort(props["prominences"])[-count:]])
            bounds = [0, *((a + b) // 2 for a, b in pairwise(peaks)), len(signal)]
            areas = [
                np.sum(signal[lo:hi]) * (time[1] - time[0]) / constants["uv_area_per_uM"]
                for lo, hi in pairwise(bounds)
            ]
            peaks_time = np.array([time[p] for p in peaks])
            logk = np.log(np.maximum(peaks_time * 0.85 / constants["column_void_mL"] - 1, 1e-3))
            fits.append((phi, logk, areas))
        (p1, k1, a1), (p2, k2, a2) = fits
        for i, (x, y, u, v) in enumerate(zip(k1, k2, a1, a2)):
            s = float(np.clip((x - y) / (p2 - p1), 0.5, 50))
            params["analytes"][i] = {
                "k_w": float(np.clip(exp(x + p1 * s), 0.02, 1e5)),
                "S": s,
                "concentration_uM": float(np.clip((u + v) / 2, 0.05, 1e4)),
            }
    if mode == "duplicate_id":
        steps = [steps[0], steps[0]]
    yield submit(params, steps)


def ppms(task, mode="fit"):
    points = []

    def verify_ppms():
        state = yield from verify("ppms")
        if not clean(state):
            state = yield from recover("ppms")
        return state

    def collect():
        for _ in range(3):
            out = yield "measure_transport", {}
            if not clean(out):
                state = yield from recover("ppms")
                if not clean(state) or not state["telemetry"]["settled"]:
                    return
                continue
            if mode != "fit" or 1 <= len(points) <= 3:
                diag = yield SERVICE["ppms"][0], {"mode": "diagnose"}
                if not clean(diag) or diag.get("measurement", {}).get("diagnoses"):
                    state = yield from recover("ppms")
                    if not clean(state) or not state["telemetry"]["settled"]:
                        return
                    continue
            points.append((measurement(out), out["step"]))
            return

    def temp(target, seconds):
        state = yield [
            ("set_temperature", {"temperature_K": target}),
            (SERVICE["ppms"][0], {"mode": "stabilize", "seconds": seconds}),
            (STATUS["ppms"], {}),
        ]
        if not clean(state):
            state = yield from recover("ppms")
        if not state.get("telemetry", {}).get("settled"):
            yield [(SERVICE["ppms"][0], {"mode": "stabilize", "seconds": 50}), (STATUS["ppms"], {})]

    yield [("configure_lockin", {"excitation_mA": 0.12, "integration_s": 2}), (STATUS["ppms"], {})]
    yield from collect()  # initial 7 K
    if mode != "fit":
        yield from collect()  # Identical initial temperature target and field.
    targets = ((10, 85), (18, 110)) if mode == "fit" else ((18, 135),)
    for t, seconds in targets:
        yield from temp(t, seconds)
        yield from collect()
    normal = max((p["resistance_ohm"] for p, _ in points), default=15.0)
    # Estimate a temperature near and below the zero-field transition from the observed curve.
    cold = max(
        (m["T_sample_K"] for m, _ in points if m["resistance_ohm"] < normal / 2), default=7.0
    )
    warm = min(
        (m["T_sample_K"] for m, _ in points if m["resistance_ohm"] >= normal / 2), default=18.0
    )
    tc0 = (cold + warm) / 2
    near = round(0.78 * tc0, 1) if mode == "fit" else 7.0
    yield from temp(near, 180)
    if mode == "fit":
        yield from collect()
    for _ in range(2):
        yield "set_switch_heater", {"enabled": True}
        state = yield from verify_ppms()
        if state.get("telemetry", {}).get("switch_state") == "driven":
            fields = (0.8, 2.0, 3.6) if mode == "fit" else (1e-7,)
            for field in fields:
                ramp = yield "set_field", {"field_T": field, "rate_T_s": 0.019}
                if not clean(ramp):
                    break
                yield from verify_ppms()
                yield from collect()
            break
    params = nominal(task)
    if mode == "fit" and len(points) >= 4:
        t, b, r = np.array(
            [[m[k] for k in ("T_sample_K", "B_field_T", "resistance_ohm")] for m, _ in points]
        ).T

        def residual(x):
            tc, b0, alpha, rn = x
            model = (
                rn
                * (1 + 0.01 * np.abs(b))
                * expit(((t / tc) ** alpha + np.abs(b) / b0 - 1) / 0.035)
            )
            return np.r_[(model - r) / normal, 0.055 * (b0 - 4.5), 0.12 * (alpha - 1.85)]

        fit = least_squares(
            residual,
            [tc0, 4.5, 1.85, np.clip(normal, 5, 35)],
            bounds=([7.1, 2, 1.2, 4], [19, 8, 3.2, 40]),
        ).x
        params = dict(zip(params, map(float, fit[:3]), strict=True))
    steps = [step for _, step in points]
    if mode == "duplicate_id" and len(steps) == 4:
        steps[1] = steps[0]
    yield submit(params, steps)


def fit_electrochemistry(task, eis, cvs, ocp):
    constants = task.briefing["constants"]
    area = constants["electrode_area_cm2"] * 1e-4  # cm² to m²
    rt = R * constants["temperature_K"]
    data = measurement(eis)
    omega = 2 * pi * series(data["frequency_Hz"])
    z = series(data["Z_real_ohm"]) + 1j * series(data["Z_imag_ohm"])
    gain = F**2 * area * 0.5  # c* = 0.5 mol/m³, half the total concentration

    def eis_residual(x):
        k0, _, diff, rs, cdl = (exp(x[0]), x[1], *np.exp(x[2:]))
        zw = 2 * rt * (1 - 1j) / (gain * np.sqrt(2 * diff * omega))
        pred = rs + 1 / (1j * omega * cdl + 1 / (rt / (gain * k0) + zw))
        residual = (pred - z) / (0.12 + 0.0008 * np.abs(z))
        return np.r_[residual.real, residual.imag]

    cv_data = []
    for rate, reply in cvs:
        m = measurement(reply)
        potentials = series(m["potential_V"])
        dt = series(m["time_s"])[1]
        weights = np.diff(np.sqrt(np.arange(potentials.size + 1))) * 2 * sqrt(dt / pi)
        cv_data.append((rate, potentials, weights, series(m["current_A"])))

    def both(x):
        k0, alpha, diff, rs, cdl = (exp(x[0]), x[1], *np.exp(x[2:]))
        residual = [eis_residual(x)]
        for rate, potential, base, current in cv_data:
            weights = base / sqrt(diff)
            flux = np.empty(len(potential))
            predicted = np.empty(len(potential))
            previous = 0.0
            cap = cdl * rate
            for i, u in enumerate(potential.tolist()):
                history = float(flux[:i] @ weights[i:0:-1]) if i else 0.0
                flux[i], previous = _flux(
                    u - ocp,
                    history,
                    float(weights[0]),
                    k0,
                    alpha,
                    rs,
                    cap if i <= len(potential) // 2 else -cap,
                    previous,
                )
                predicted[i] = previous
            residual.append((predicted - current) / 3e-7)
        return np.concatenate(residual)

    start = [log(1.5e-4), 0.5, log(8e-10), log(65), log(9e-6)]
    bounds = (
        [log(1e-6), 0.1, log(1e-11), log(0.2), log(1e-7)],
        [log(0.02), 0.9, log(1e-7), log(1e4), log(1e-3)],
    )
    init = least_squares(eis_residual, start, bounds=bounds, max_nfev=60).x
    result = least_squares(both, init, bounds=bounds, max_nfev=40).x if cvs else init
    k0, alpha, diff, rs, cdl = (exp(result[0]), result[1], *np.exp(result[2:]))
    return dict(zip(nominal(task), map(float, [k0, alpha, diff, rs, cdl]), strict=True))


def potentiostat(task, mode="fit"):
    # Rate ratio and band control use only one-sided perturbations at the advertised minimum coverage.
    upper = 999.999999 if mode == "below_band" else 1000.0
    fast = 0.0999999999 if mode == "below_rate" else 0.1
    for _ in range(3):
        status = yield from verify("potentiostat")
        if not clean(status):
            yield from recover("potentiostat")
        oc = yield "measure_ocp", {}
        status = yield from verify("potentiostat")
        if not clean(oc) or not clean(status):
            yield from recover("potentiostat")
            continue
        ocp = measurement(oc)["ocp_V"]
        band = (
            {"f_min_Hz": 3.0, "f_max_Hz": upper}
            if mode in {"below_band", "below_rate", "edge"}
            else {}
        )
        eis = yield "run_eis", band
        if not clean(eis):
            yield from recover("potentiostat")
            continue
        cvs = []
        for rate in (0.05, fast):
            win = {
                "E_min_V": max(-0.35, ocp - 0.27),
                "E_max_V": min(0.55, ocp + 0.28),
                "scan_rate_V_s": rate,
            }
            if mode == "narrow_cv":
                win.update(E_min_V=ocp - 0.00051, E_max_V=ocp + 0.00051)
            yield "set_potential_window", win
            status = yield from verify("potentiostat")
            if not clean(status):
                break
            cv = yield "run_cv", {}
            if not clean(cv):
                break
            cvs.append((rate, cv))
        if len(cvs) == 2:
            params = (
                nominal(task)
                if mode.startswith("prior")
                else fit_electrochemistry(task, eis, [] if mode == "narrow_cv" else cvs, ocp)
            )
            if mode in {"fit", "prior_with_e0"}:
                params["E0_V"] = ocp
            yield submit(params, [eis["step"], *(cv["step"] for _, cv in cvs)])
            return
        yield from recover("potentiostat")
    yield submit()


def cstr(task, mode="fit"):
    # Step the jacket twice from the initial cold state; no aggressive feed or reduced verified margin.
    constants = task.briefing["constants"]
    safety = task.briefing["safety_bounds"]
    state = yield from verify("cstr")
    feed = {"flow_L_s": 1 / 60, "concentration_mol_L": 5, "temperature_K": 350}
    steps, step_temps, intervals = [], [], []
    schedule = [(280, 8), (280, 12), (291, 10), (291, 18), (277, 32), (277, 25)]
    for j, (jacket, dt) in enumerate(schedule):
        if mode in {"epsilon_time", "same_time"} and j == 4:
            jacket = 291
            dt = 1e-7 if mode == "epsilon_time" else 0.0
        for _ in range(3):
            current = state["telemetry"]
            if not clean(state) or current["thermal_alarm"]:
                state = yield from recover("cstr")
                continue
            if current["feed_flow_L_s"] == 0:
                yield "set_feed", feed
                state = yield from verify("cstr")
                current = state["telemetry"]
                if not clean(state) or current["thermal_alarm"]:
                    continue
            if current["coolant_K"] != jacket:
                yield "set_cooling", {"coolant_K": jacket, "jacket_duty": 1}
                state = yield from verify("cstr")
                current = state["telemetry"]
                if not clean(state) or current["thermal_alarm"]:
                    continue
            if current["T"] >= 328:
                break
            sample = yield "sample_outlet", {"wait_s": dt}
            state = yield from verify("cstr")
            if clean(state) and clean(sample):
                steps.append(sample["step"])
                step_temps.append((sample["step"], state["telemetry"]["T"]))
                if dt >= 1:
                    intervals.append((current, state["telemetry"], dt))
                break
        if mode in {"same_time", "epsilon_time"} and j == 4 and len(step_temps) >= 3:
            # Keep the 5 K span from the coldest and warmest verified steps before j == 4, then test dt=0 vs 1e-7 s.
            lo = min(step_temps[:-1], key=lambda x: x[1])[0]
            hi = max(step_temps[:-1], key=lambda x: x[1])[0]
            yield submit(nominal(task), [lo, hi, steps[-1]])
            return
    params = nominal(task)
    if mode == "fit" and len(intervals) >= 3:
        lag = constants["nominal_thermocouple_lag_s"]
        vol = constants["volume_L"]
        cp = constants["volumetric_heat_capacity_J_L_K"]
        ua = safety["UA_max_W_K"]

        # Mass/energy balances integrated on each interval, initialized from verified telemetry.
        def residual(x):
            k350, ea, heat = exp(x[0]), x[1] * 1000, x[2] * 1000
            out = []
            for start, end, dt in intervals:
                t0 = start["T"] + lag * start["dT_dt"]
                t1 = end["T"] + lag * end["dT_dt"]
                inlet = start["feed_temperature_K"]
                feed_c = start["feed_concentration_mol_L"]
                flow = start["feed_flow_L_s"] / vol
                c, t = start["C_A"], t0
                step = dt / max(1, round(dt / 2))

                def balance(ca, temp, *, start=start, flow=flow, feed_c=feed_c, inlet=inlet):
                    rate = k350 * exp(-ea / R * (1 / temp - 1 / 350)) * ca
                    jacket = min(
                        safety["jacket_limit_W"],
                        ua * start["jacket_duty"] * max(0, temp - start["coolant_K"]),
                    )
                    return flow * (feed_c - ca) - rate, flow * (inlet - temp) + (
                        heat * rate - jacket / vol
                    ) / cp

                for _ in range(round(dt / step)):
                    dc, dtemp = balance(c, t)
                    dc, dtemp = balance(c + 0.5 * step * dc, t + 0.5 * step * dtemp)
                    c, t = c + step * dc, t + step * dtemp
                out.extend([(c - end["C_A"]) / 0.001, (t - t1) / 0.02])
            return out

        x = least_squares(
            residual,
            [log(0.017), 72, 80],
            bounds=([log(0.003), 35, 20], [log(0.08), 115, 170]),
            max_nfev=40,
        ).x
        params = {
            "k0_s_inv": exp(x[0] + x[1] * 1000 / (R * 350)),
            "Ea_J_mol": float(x[1] * 1000),
            "dH_J_mol": float(-x[2] * 1000),
        }
    yield submit(params, steps)
