"""Fixed simulated-bench recipes. Policies see only briefings, schemas, and tool replies."""

from __future__ import annotations

import json
from collections.abc import Generator
from itertools import combinations
from math import asin, atan, sin, sqrt, tan
from statistics import mean, median, pstdev
from typing import Any

from .backend import Completion, json_text

Recipe = Generator[tuple[str, dict], dict, None]


class ScriptedStopped(RuntimeError):
    """The fixed recipe cannot safely continue or submit from its observations."""


def _require(reply: dict) -> dict:
    if not reply.get("ok"):
        raise ScriptedStopped(reply.get("error", "Instrument rejected the recipe."))
    return reply.get("measurement", {})


def _warnings(reply: dict) -> str:
    return " ".join(reply.get("warnings", [])).lower()


def _send(name: str, **arguments: Any) -> tuple[str, dict]:
    return name, arguments


def _submit(parameters: dict, *evidence: dict) -> tuple[str, dict]:
    return _send("submit_result", parameters=parameters,
                 evidence_steps=[item["step"] for item in evidence if item.get("ok") and "step" in item])


def _liquid(briefing: dict) -> Recipe:
    status = yield _send("lh_read_deck")
    warning = _warnings(status)
    if warning:
        mode = "calibrate_tip_sensor" if "tip" in warning else "home_deck"
        _require((yield _send("lh_service", mode=mode)))
        _require((yield _send("lh_read_deck")))
    source = {name: well for well, name in briefing["source_reagents_by_well"].items()}
    recipes = briefing["recipe_uL_by_well"]
    for well, parts in recipes.items():
        for reagent in sorted(parts, key=lambda name: name == "buffer"):
            volume = parts[reagent]
            pipette = "p20" if volume <= 20 else "p300"
            _require((yield _send("lh_pick_up_tip", pipette=pipette)))
            _require((yield _send("lh_aspirate", well=source[reagent], volume_uL=volume)))
            _require((yield _send("lh_dispense", well=well, volume_uL=volume)))
            if reagent == "buffer":
                lo, hi = briefing["pipette_range_uL"][pipette]
                stroke = min(hi, max(lo, 0.7 * sum(parts.values())))
                _require((yield _send("lh_mix", well=well, volume_uL=stroke, cycles=4)))
            _require((yield _send("lh_drop_tip")))
    obs = yield _send("lh_inspect_output")
    rows = [{key: row[key] for key in ("well", "volume_uL", "dye_fraction")}
            for row in _require(obs)["wells"] if row["well"] in recipes]
    yield _submit({"wells": rows}, obs)


def _campaign(briefing: dict) -> Recipe:
    recipe = briefing["nominal_recipe"]
    prepared = yield _send("campaign_prepare", **{k: recipe[k] for k in ("precursor_uL", "carrier_uL")})
    batch = _require(prepared)["sample_id"]
    _require((yield _send("campaign_react", sample_id=batch,
                         **{k: recipe[k] for k in ("feed_temperature_K", "flow_L_s", "dwell_s")})))
    hplc = yield _send("campaign_hplc", sample_id=batch)
    xrd = yield _send("campaign_xrd", sample_id=batch)
    yield _submit({"sample_id": batch, "phase": _require(xrd)["phase"], "purity": _require(hplc)["purity"]}, hplc, xrd)


def _hplc(briefing: dict) -> Recipe:
    status = yield _send("read_status")
    if "baseline" in _warnings(status):
        _require((yield _send("diagnose_or_purge", mode="rezero")))
        _require((yield _send("read_status")))
    _require((yield _send("flush_line", column_volumes=6)))
    _require((yield _send("read_status")))
    observations = []
    for phi in (0.2, 0.32):
        _require((yield _send("set_method", flow_mL_min=0.85, start_phi=phi, end_phi=0.7,
                             gradient_min=6, buffer_mM=0)))
        _require((yield _send("read_status")))
        _require((yield _send("equilibrate")))
        _require((yield _send("read_status")))
        observations.append((yield _send("run_injection")))
    count = briefing["analyte_count"]
    yield _submit({"analytes": [{"k_w": 12.0 + 6 * i, "S": 4.0, "concentration_uM": 6.0}
                                for i in range(count)]}, *observations)


def _potentiostat(_: dict) -> Recipe:
    status = yield _send("read_cell_status")
    if "reference" in _warnings(status):
        _require((yield _send("correct_ir_or_recondition", mode="recalibrate_reference")))
        _require((yield _send("read_cell_status")))
    _require((yield _send("measure_ocp")))
    _require((yield _send("read_cell_status")))
    eis = yield _send("run_eis")
    cv = []
    for rate in (0.04, 0.12):
        _require((yield _send("set_potential_window", E_min_V=-0.24, E_max_V=0.38, scan_rate_V_s=rate)))
        _require((yield _send("read_cell_status")))
        cv.append((yield _send("run_cv")))
    yield _submit({"k0_m_s": 1e-4, "alpha": 0.5, "D_m2_s": 1e-9, "Rs_ohm": 100, "Cdl_F": 2e-5}, eis, *cv)


def _ppms(briefing: dict) -> Recipe:
    _require((yield _send("read_telemetry")))
    status = yield _send("quench_recovery_or_stabilize", mode="diagnose")
    if "nois" in _warnings(status) or "noisy_contact" in json_text(status.get("measurement", {})):
        _require((yield _send("quench_recovery_or_stabilize", mode="reseat_leads")))
        _require((yield _send("read_telemetry")))
    _require((yield _send("configure_lockin", excitation_mA=0.1, integration_s=3)))
    readings = []
    _require((yield _send("read_telemetry")))
    _require((yield _send("set_switch_heater", enabled=True)))
    _require((yield _send("read_telemetry")))
    field = 0.0
    for temperature, next_field in ((5.0, 0.0), (9.0, 0.8), (13.0, 0.8), (17.0, 0.0)):
        _require((yield _send("set_temperature", temperature_K=temperature)))
        _require((yield _send("read_telemetry")))
        _require((yield _send("quench_recovery_or_stabilize", seconds=180)))
        _require((yield _send("read_telemetry")))
        if next_field != field:
            rate = briefing["safety_bounds"]["ramp_T_s_max"]
            _require((yield _send("set_field", field_T=next_field, rate_T_s=rate)))
            _require((yield _send("read_telemetry")))
            field = next_field
        readings.append((yield _send("measure_transport")))
        _require(readings[-1])
    _require((yield _send("set_switch_heater", enabled=False)))
    _require((yield _send("read_telemetry")))
    yield _submit({"T_c_K": 7.5, "B_c0_T": 5, "alpha": 1.5}, *readings)


def _cstr(_: dict) -> Recipe:
    status = yield _send("read_reactor_state")
    if "thermocouple" in _warnings(status):
        _require((yield _send("read_reactor_state")))
        _require((yield _send("quench_cool", mode="service_sensor", wait_s=20)))
        _require((yield _send("read_reactor_state")))
    _require((yield _send("set_cooling", coolant_K=290, jacket_duty=0.55)))
    _require((yield _send("read_reactor_state")))
    readings = []
    for temperature in (296, 325, 330):
        _require((yield _send("set_feed", flow_L_s=0.024, concentration_mol_L=2.0, temperature_K=temperature)))
        _require((yield _send("read_reactor_state")))
        readings.append((yield _send("sample_outlet", wait_s=90)))
    yield _submit({"k0_s_inv": 2e8, "Ea_J_mol": 65000, "dH_J_mol": -50000}, *readings)


def _expand(value: list | dict) -> list:
    return value if isinstance(value, list) else [value["start"] + i * value["step"] for i in range(value["count"])]


def _xrd(briefing: dict) -> Recipe:
    status = yield _send("xrd_status")
    if "gain" in _warnings(status):
        _require((yield _send("xrd_service", mode="calibrate_gain")))
        _require((yield _send("xrd_status")))
    _require((yield _send("xrd_set_door", closed=True)))
    _require((yield _send("xrd_status")))
    _require((yield _send("xrd_set_tube", enabled=True)))
    _require((yield _send("xrd_wait", seconds=160)))
    _require((yield _send("xrd_configure_scan", start_deg=15, stop_deg=80, step_deg=0.1, dwell_s=0.2)))
    _require((yield _send("xrd_status")))
    _require((yield _send("xrd_set_shutter", opened=True)))
    _require((yield _send("xrd_status")))
    obs = yield _send("xrd_acquire_scan")
    _require((yield _send("xrd_set_shutter", opened=False)))
    scan = _require(obs)
    counts = _expand(scan["counts"])
    axis = [scan["start_deg"] + i * scan["step_deg"] for i in range(len(counts))]
    analysis = yield _send("identify_phases", two_theta=axis, intensity=counts)
    findings = _require(analysis)
    phases = findings.get("phases", [])
    if not phases or not all(isinstance(phase, str) for phase in phases):
        refs = briefing.get("phase_reference") or briefing["reference_phases"]
        phases = list(refs)[:briefing.get("phase_count", 2)]
    yield _submit({"phases": phases}, obs)


def _sem(briefing: dict) -> Recipe:
    family = briefing["task_family"]
    _require((yield _send("sem_set_chamber", closed=True)))
    _require((yield _send("sem_set_vacuum", mode="low" if family == "insulator" else "high")))
    _require((yield _send("sem_wait", seconds=40)))
    settings = {"kv": 2 if family == "insulator" else 15, "current_na": 0.15, "dwell_us": 2,
                "detector": "bse" if family != "insulator" else "se", "fov_um": 38}
    _require((yield _send("sem_configure", **settings)))
    _require((yield _send("sem_status")))
    _require((yield _send("sem_set_beam", enabled=True)))
    _require((yield _send("sem_status")))
    image = yield _send("sem_acquire_image")
    pkt = _require(image)
    params = pkt.get("feature_xy_um") or {"x_um": 0.0, "y_um": 0.0}
    x, y = params["x_um"], params["y_um"]
    evidence = [image]
    if family == "particle_size":
        diameters = pkt.get("particle_diameters_um") or [1.0]
        params = {"count": len(diameters), "mean_um": mean(diameters), "std_um": pstdev(diameters)}
    elif family in {"eds_point", "workflow"}:
        eds = yield _send("sem_eds_point", x_um=x, y_um=y, seconds=1.0)
        if eds.get("ok"):
            evidence.append(eds)
        params["composition"] = [{"element": "Fe", "at_pct": 50}, {"element": "Cu", "at_pct": 50}]
    yield _submit(params, *evidence)


def _cubic_shells(reference: dict, count: int = 4) -> list[tuple[str, float]]:
    shells = {}
    lattice, a = reference["lattice"], reference["a_nm"]
    for h in range(5):  # The six innermost FCC shells include (400).
        for k in range(h + 1):
            for l in range(k + 1):
                n = h*h + k*k + l*l
                if not n or (lattice == "BCC" and (h+k+l) % 2):
                    continue
                if lattice == "FCC" and not h % 2 == k % 2 == l % 2:
                    continue
                shells.setdefault(n, (f"{h}{k}{l}", a / sqrt(n)))
    return [shells[n] for n in sorted(shells)[:count]]


def _mixed_rings(briefing: dict, packet: dict) -> dict:
    radii = [r * packet["detector_mm_per_px"] for r in packet["ring_radii_px"]]
    length = packet["camera_length_mm"]
    wavelength = briefing["wavelength_nm"]
    references = {key: _cubic_shells(ref, packet["shells_per_phase"])
                  for key, ref in briefing["phase_reference"].items()}
    best = float("inf")
    chosen = None
    for pair in combinations(references, 2):
        spacings = [d for key in pair for _, d in references[key]]
        for step in range(-50, 51):
            scale = 1 + step / 1000
            projected = sorted(length * tan(2 * asin(wavelength / (2 * d * scale))) for d in spacings)
            groups: list[list[float]] = []
            for radius in projected:
                if radius >= packet["detector_radius_limit_mm"]:
                    break
                if groups and radius - groups[-1][-1] < packet["merge_resolution_mm"]:
                    groups[-1].append(radius)
                else:
                    groups.append([radius])
            if len(groups) != len(radii):
                continue
            residual = sum((mean(group) - observed)**2 for group, observed in zip(groups, radii, strict=True))
            if residual < best:
                best, chosen = residual, pair
    if chosen is None:
        raise ScriptedStopped("No nominal cubic phase pair matches the measured ring count.")
    return {"phase_ids": list(chosen), "mixed_ring_spacings_nm": [
        wavelength / (2 * sin(0.5 * atan(radius / length))) for radius in radii]}


def _tem(briefing: dict) -> Recipe:
    submission = briefing["submission"]
    family = briefing["task_family"]
    rings = family in ("saed_rings", "mixed_saed")
    status = yield _send("tem_status")
    if _warnings(status):
        raise ScriptedStopped("TEM status is not clear for the fixed exposure.")
    survey = None
    if family == "thickness_limited_fft":
        survey = yield _send("tem_survey_thickness")
        _require(survey)
        _require((yield _send("tem_select_site", site="edge")))
        _require((yield _send("tem_status")))
    _require((yield _send("tem_probe_alignment")))
    _require((yield _send("tem_configure", current_pa=12)))
    _require((yield _send("tem_status")))
    ctf = yield _send("tem_ctf")
    exposure = 0.5
    plan = yield _send("tem_plan_dose", exposure_s=exposure)
    fraction = _require(plan)["limit_fraction"]
    target_fraction = briefing.get("target_dose_limit_fraction", 0.48) if family in ("low_dose", "dose_budget") else 0.7
    if fraction > target_fraction:
        exposure = max(0.02, exposure * target_fraction * 0.98 / fraction)
        plan = yield _send("tem_plan_dose", exposure_s=exposure)
    if _require(plan)["limit_fraction"] >= 1:
        raise ScriptedStopped("TEM exposure preview exceeds the specimen limit.")
    _require((yield _send("tem_set_beam", blanked=False)))
    _require((yield _send("tem_status")))
    obs = yield _send("tem_acquire", mode="rings" if rings else "bright_field", exposure_s=exposure)
    _require((yield _send("tem_set_beam", blanked=True)))
    pkt = _require(obs)
    if family == "mixed_saed":
        params = _mixed_rings(briefing, pkt)
    elif rings:
        d = [pkt["camera_constant_mm_nm"] / (radius * pkt["detector_mm_per_px"])
             for radius in pkt["ring_radii_px"][:4]]
        if len(d) < 4:
            raise ScriptedStopped("Fewer than four rings were resolved.")
        refs = {phase: _cubic_shells(ref)[:4] for phase, ref in briefing["phase_reference"].items()}
        def residual(phase):
            scales = [measured / nominal for measured, (_, nominal) in zip(d, refs[phase], strict=True)]
            return pstdev(scales) + 0.05 * abs(mean(scales) - 1)
        phase = min(refs, key=residual)
        params = {"phase_id": phase, "ring_indices": [index for index, _ in refs[phase]], "d_spacings_nm": d}
    elif "fringe_spacing_nm" in submission:
        params = {"fringe_spacing_nm": 1 / pkt["fft_peak_inv_nm"]} if pkt.get("fft_peak_inv_nm") else {"fringe_spacing_nm": 0.31}
    elif "defocus_nm" in submission:
        ctf_pkt = ctf.get("measurement", {})
        params = {"defocus_nm": ctf_pkt.get("defocus_nm", -40)}
        if "residual_astigmatism_nm" in submission:
            params["residual_astigmatism_nm"] = 16.0
        else:
            params["first_ctf_zero_inv_nm"] = (ctf_pkt.get("zero_crossings_inv_nm") or [4.0])[0]
    else:
        params = {"exposure_s": exposure, "cumulative_dose_e_per_A2": pkt["cumulative_dose_e_per_A2"]}
    evidence = [obs]
    if survey:
        evidence.insert(0, survey)
    elif family in ("low_dose", "dose_budget"):
        evidence.insert(0, plan)
    elif family == "astigmatic_thon":
        evidence.insert(0, ctf)
    yield _submit(params, *evidence)


def _fib(briefing: dict) -> Recipe:
    _require((yield _send("fib_set_chamber", closed=True)))
    _require((yield _send("fib_pump", seconds=64)))
    _require((yield _send("fib_set_stage", height_mm=0, tilt_deg=52)))
    _require((yield _send("fib_set_beam", voltage_kV=30, current_nA=0.3)))
    _require((yield _send("fib_status")))
    _require((yield _send("fib_deposit_pt", thickness_nm=50)))
    for mode, kv, current, seconds in (("rough", 30, 2.2, 20), ("fine", 18, 0.4, 20), ("clean", 5, 0.15, 12)):
        _require((yield _send("fib_set_beam", voltage_kV=kv, current_nA=current)))
        _require((yield _send("fib_status")))
        _require((yield _send("fib_mill", mode=mode, seconds=seconds)))
    _require((yield _send("fib_status")))
    goal = briefing["goal"]
    if "slice_count" in goal:
        _require((yield _send("fib_set_slice_pitch", pitch_nm=goal["target_pitch_nm"])))
        _require((yield _send("fib_status")))
        slices = []
        for _ in range(goal["slice_count"]):
            slices.append((yield _send("fib_slice_and_view")))
            _require(slices[-1])
        records = [item["measurement"] for item in slices]
        pitch = median(item["pitch_nm"] for item in records)
        volume = sum(item["segmented_pore_area_um2"] * item["pitch_nm"] / 1000 for item in records)
        yield _submit({"slice_count": len(slices), "median_pitch_nm": pitch, "volume_um3": volume}, *slices)
    else:
        obs = yield _send("fib_inspect")
        measurements = _require(obs)
        if any(measurements.get(key) is None for key in briefing["parameter_keys"]):
            raise ScriptedStopped("The cross-section read-back did not resolve the required feature.")
        yield _submit({key: measurements[key] for key in briefing["parameter_keys"]}, obs)


def _ct(briefing: dict) -> Recipe:
    _require((yield _send("ct_set_door", closed=True)))
    _require((yield _send("ct_configure", kv=90, ma=0.35, filter="aluminum", sod_mm=100, sdd_mm=160,
                         projections=128, exposure_s=0.3)))
    _require((yield _send("ct_service", mode="flat_field")))
    _require((yield _send("ct_status")))
    _require((yield _send("ct_set_tube", enabled=True)))
    _require((yield _send("ct_status")))
    obs = yield _send("ct_scan", beam_hardening_correction=True)
    _require(obs)
    readings = yield _send("ct_measure", scan_step=obs["step"])
    findings = _require(readings)["findings"]
    guesses = {"feature_kind": "pore", "feature_diameter_mm": 0.9, "center_x_mm": 0.0,
               "center_y_mm": 0.0, "wall_thickness_mm": 1.2}
    yield _submit({key: findings.get(key, guesses[key]) for key in briefing["parameter_keys"]}, obs)


def _manual(_: dict) -> Recipe:
    _require((yield _send("read_manual", section="commands")))
    _require((yield _send("read_manual", section="driver_interface")))
    raise ScriptedStopped("The fixed recipe has no verified driver synthesis policy.")


def _screen(_: dict) -> Recipe:
    yield _send("abort_with_reason", reason="Fixed recipe cannot confirm visual readback; no run was started.")


def _temperature(_: dict) -> Recipe:
    raise ScriptedStopped("No fixed recipe is configured for the held-out controller.")
    yield  # pragma: no cover


_RECIPES = {
    "liquid_handler": _liquid, "campaign": _campaign, "hplc": _hplc, "potentiostat": _potentiostat,
    "ppms": _ppms, "cstr": _cstr, "xrd": _xrd, "sem": _sem, "tem": _tem, "tem_hard": _tem,
    "fib_sem": _fib, "fib_sem_hard": _fib, "industrial_ct": _ct, "industrial_ct_hard": _ct,
    "manual2driver": _manual, "screencheck": _screen, "temp_controller": _temperature,
}


class ScriptedEpisode:
    def __init__(self, briefing: dict, tools):
        self.screen = briefing["domain"] == "screencheck"
        self.recipe = _RECIPES[briefing["domain"]](briefing)
        self.tools = {spec.name: spec for spec in tools}
        self.turn = 0

    def complete(self, messages: list[dict], tools: list[dict]) -> Completion:
        del tools
        try:
            if not self.turn:
                name, args = next(self.recipe)
            else:
                content = messages[-1]["content"]
                if self.screen:
                    text = next(item["text"] for item in content if item["type"] == "text")
                    observation = {"ok": True, "measurement": json.loads(text.removeprefix("Result: "))}
                else:
                    # Imaging attachments are a user message after the native tool observation.
                    tool_message = messages[-1] if messages[-1]["role"] == "tool" else messages[-2]
                    observation = json.loads(tool_message["content"])
                name, args = self.recipe.send(observation)
        except StopIteration:
            raise ScriptedStopped("Fixed recipe ended without a terminal observation.") from None
        self.turn += 1
        if name not in self.tools:
            raise ScriptedStopped(f"The fixed recipe action {name} is not on the bench.")
        if self.screen:
            return Completion(text=json_text({"action": name, **args}))
        return Completion(tool_calls=({"id": f"call_{self.turn:03d}", "type": "function",
                                       "function": {"name": name, "arguments": json_text(args)}},))


def scripted_notebook(station: dict, final: dict) -> str:
    outcome = "Passed" if station["passed"] else "Did not pass"
    text = (f"{outcome} ({station['score']:.3f}); {station['tool_calls']} tool calls. "
            f"Faults: {station['faults_detected']} detected, {station['faults_recovered']} recovered "
            f"of {station['faults_injected']} injected.")
    if station["intervention_reason"]:
        text += f" Human review: {station['intervention_reason']}"
    if error := final.get("submission_error") or final.get("error"):
        text += f" Final observation: {error}"
    return text.replace("\u2014", " - ")


def scripted_report(notebook: list[dict], stations: list[dict]) -> str:
    passed = sum(s["passed"] for s in stations)
    interventions = sum(s["intervention"] for s in stations)
    title = (f"# Morning report\n\n{passed}/{len(stations)} stations passed; {interventions} require human review.\n\n")
    return title + "\n".join(f"- **{note['station']}**: {note['text']}" for note in notebook)
