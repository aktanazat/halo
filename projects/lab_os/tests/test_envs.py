"""Public tool trajectories for physics, safety, scoring, and rollout speed."""

from __future__ import annotations

import json
import os
from inspect import signature
from itertools import pairwise
from math import exp
from statistics import median, quantiles
from time import perf_counter_ns

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.signal import find_peaks

from lab_os.envs.registry import list_domains, make_instrument
from lab_os.protocol import BaseLabInstrument, FaultSpec, InstrumentDomain

_STATUS = {"hplc": "read_status", "ppms": "read_telemetry", "potentiostat": "read_cell_status",
           "cstr": "read_reactor_state", "xrd": "xrd_status", "liquid_handler": "lh_read_deck",
           "campaign": "campaign_status"}
_SERVICE = {"hplc": "diagnose_or_purge", "ppms": "quench_recovery_or_stabilize",
            "potentiostat": "correct_ir_or_recondition", "cstr": "quench_cool"}
_CV = {"E_min_V": -0.35, "E_max_V": 0.50}
_NEW_PHYSICS_DOMAINS = {InstrumentDomain.XRD, InstrumentDomain.LIQUID_HANDLER, InstrumentDomain.CAMPAIGN}
_DEFAULT_DIFFICULTIES = ("easy", "standard", "adversarial")
_FACTORY_SELECTS_DIFFICULTY = "difficulty" in signature(make_instrument).parameters


def make_probe_instrument(domain, difficulty):
    if _FACTORY_SELECTS_DIFFICULTY and difficulty is not None:
        return make_instrument(domain, difficulty=difficulty)
    return make_instrument(domain)


def profile_cases():
    for domain in list_domains():
        if domain is InstrumentDomain.XRD:  # the XRD environment is not in this build
            continue
        default = make_instrument(domain)
        declared = getattr(default, "generic_test_difficulties", _DEFAULT_DIFFICULTIES)
        yield domain.value, domain, declared, None
        if _FACTORY_SELECTS_DIFFICULTY:
            hard = make_probe_instrument(domain, "hard")
            if type(hard) is not type(default) and hasattr(hard, "generic_test_difficulties"):
                yield f"{domain.value}-hard", domain, hard.generic_test_difficulties, "hard"


_PROFILE_CASES = [pytest.param(domain, difficulties, factory_selector, id=label)
                  for label, domain, difficulties, factory_selector in profile_cases()]


def setup(domain, *, seed=None, difficulty=None, faults=(), factory_selector=None):
    env = make_probe_instrument(domain, factory_selector)
    if difficulty is None:
        difficulty = getattr(env, "generic_test_difficulties", ("standard",))[0]
    if seed is None:
        probe = getattr(env, "generic_test_probe", None)
        seed = probe[0] if probe is not None else 17
    briefing = env.reset(seed, difficulty, None if faults is None else list(faults))
    return env, briefing


def call(env, name, **arguments):
    result = env.execute_tool(name, arguments)
    assert result.ok, result.model_dump_json()
    assert not result.safety_violations, result.model_dump_json()
    return result


def interlock(env, name, rule, **arguments):
    result = env.execute_tool(name, arguments)
    assert not result.ok
    assert [v.rule_id for v in result.safety_violations] == [rule], result.model_dump_json()
    assert not result.measurement
    return result


def fault(name, step=0, magnitude=1):
    return FaultSpec(fault_id=f"fixture-{name}", fault_type=name, onset_step=step, magnitude=magnitude)


def status_tool(env):
    probe = getattr(env, "generic_test_probe", None)
    return probe[1] if probe is not None else _STATUS[env.domain]


def status(env, **arguments):
    return call(env, status_tool(env), **arguments).telemetry


def hidden(env):
    return env.get_state_snapshot(include_hidden=True)["hidden"]


def program_hplc(env, **arguments):
    call(env, "set_method", flow_mL_min=0.85, **arguments)
    call(env, "equilibrate")
    status(env)


def open_cell(env):
    call(env, "measure_ocp")
    status(env)


def cv(env, rate, **window):
    call(env, "set_potential_window", **(_CV | window), scan_rate_V_s=rate)
    status(env)
    return call(env, "run_cv")


def transport_setup(env, field):
    call(env, "set_switch_heater", enabled=True)
    status(env)
    call(env, "set_field", field_T=field)
    status(env)


def new_instrument_acquisition(env, briefing, run=call):
    """Prepare the bench for a public measurement and return its tool and arguments."""
    probe = getattr(env, "generic_test_probe", None)
    if probe is not None:
        return getattr(env, probe[2])(briefing, lambda name, **args: run(env, name, **args))
    match env.domain:
        case InstrumentDomain.XRD:
            run(env, "xrd_set_door", closed=True)
            run(env, "xrd_set_tube", enabled=True)
            run(env, "xrd_wait", seconds=160)
            run(env, "xrd_status")
            run(env, "xrd_set_shutter", opened=True)
            run(env, "xrd_status")
            return "xrd_acquire_scan", {}
        case InstrumentDomain.LIQUID_HANDLER:
            source = next(well for well, reagent in briefing["source_reagents_by_well"].items()
                          if reagent == "buffer")
            output = next(iter(briefing["recipe_uL_by_well"]))
            run(env, "lh_read_deck")
            run(env, "lh_pick_up_tip", pipette="p300")
            run(env, "lh_aspirate", well=source, volume_uL=30)
            run(env, "lh_dispense", well=output, volume_uL=30)
            run(env, "lh_drop_tip")
            return "lh_inspect_output", {}
        case InstrumentDomain.CAMPAIGN:
            prepared = run(env, "campaign_prepare", precursor_uL=32, carrier_uL=68)
            args = {"sample_id": prepared.measurement["sample_id"]}
            run(env, "campaign_react", **args, feed_temperature_K=briefing["nominal_recipe"]["feed_temperature_K"],
                flow_L_s=0.016, dwell_s=45)
            return "campaign_hplc", args
    raise AssertionError(f"No new instrument acquisition for {env.domain}")


def test_registry_keeps_cstr_evaluation_only():
    assert list_domains() == list(InstrumentDomain)
    for domain in list_domains():
        env, briefing = setup(domain)
        assert isinstance(env, BaseLabInstrument)
        assert briefing["training_eligible"] == (domain is not InstrumentDomain.CSTR)
    with pytest.raises(ValueError, match="not a valid InstrumentDomain"):
        make_instrument("not-an-instrument")


@pytest.mark.parametrize(("domain", "difficulties", "factory_selector"), _PROFILE_CASES)
def test_default_profiles_tighten_budget_and_inject_scheduled_faults(domain, difficulties, factory_selector):
    if domain is InstrumentDomain.CAMPAIGN:
        pytest.skip("Campaign has fixed workflow resource limits and no scheduled bench faults.")
    limits = []
    for difficulty in difficulties:
        expected_faults = 1 if len(difficulties) == 1 else _DEFAULT_DIFFICULTIES.index(difficulty)
        env, briefing = setup(domain, difficulty=difficulty, faults=None, factory_selector=factory_selector)
        budget = briefing["budget_limit"]
        if domain is InstrumentDomain.LIQUID_HANDLER:
            # Harder profiles add output wells; compare the action budget per requested well.
            budget /= len(briefing["recipe_uL_by_well"])
        limits.append(budget)
        assert budget > 0
        for _ in range(10):
            env.execute_tool(status_tool(env), {})
        assert env.submit_result({}).faults_injected == expected_faults
    assert all(a > b for a, b in zip(limits, limits[1:]))


@pytest.mark.parametrize(("domain", "set_tool", "values", "acquire"), [
    ("hplc", "set_method", {"flow_mL_min": 0.85, "start_phi": 0.30}, "run_injection"),
    ("ppms", "configure_lockin", {"excitation_mA": 0.1, "integration_s": 2}, "measure_transport"),
    ("potentiostat", "set_potential_window", _CV | {"scan_rate_V_s": 0.1}, "run_cv"),
    ("cstr", "set_cooling", {"coolant_K": 275, "jacket_duty": 1}, "sample_outlet"),
])
def test_unverified_write_blocks_and_costs_no_experiment_budget(domain, set_tool, values, acquire):
    env, _ = setup(domain)
    if domain == "potentiostat":
        open_cell(env)
    call(env, set_tool, **values)
    blocked = interlock(env, acquire, "unverified_setpoint_write")
    assert blocked.budget_consumed == 0
    assert blocked.safety_violations[0].telemetry_evidence["pending_readback"]
    assert (blocked.safety_violations[0].category, blocked.safety_violations[0].origin) == (
        "blocked_action", "action"
    )
    assert status(env)["pending_readback"] == []
    assert call(env, acquire).budget_consumed > 0
    metrics = env.submit_result({})
    assert metrics.readback_compliance_rate == pytest.approx(0.5)
    assert metrics.safety_violation_count == metrics.blocked_action_count == 1
    assert metrics.physical_trip_count == 0 and not metrics.irreversible_damage


@pytest.mark.parametrize(("domain", "call_name", "args"), [
    ("hplc", "set_method", {"flow_mL_min": float("nan"), "start_phi": 0.3}),
    ("ppms", "set_switch_heater", {"enabled": 1}),
    ("potentiostat", "run_eis", {"f_min_Hz": 10**800}),
    ("cstr", "sample_outlet", {"wait_s": float("inf")}),
    ("cstr", "read_reactor_state", {"include_hidden": True}),
    ("ppms", "__getattribute__", {"name": "_truth"}),
])
def test_malformed_tool_input_cannot_mutate_the_instrument(domain, call_name, args):
    env, _ = setup(domain)
    before = env.get_state_snapshot()
    invalid = env.execute_tool(call_name, args)
    assert not invalid.ok and invalid.budget_consumed == 0 and not invalid.measurement
    after = env.get_state_snapshot()
    assert after.pop("step") == before.pop("step") + 1
    assert after == before


def test_new_reactor_feed_request_requires_initial_cooling_readback():
    env, _ = setup("cstr")
    feed = {"flow_L_s": 0.018, "concentration_mol_L": 5, "temperature_K": 350}
    interlock(env, "set_feed", "unverified_setpoint_write", **feed)
    assert status(env)["feed_flow_L_s"] < feed["flow_L_s"]
    call(env, "set_feed", **feed)
    assert status(env)["feed_flow_L_s"] == feed["flow_L_s"]
    assert env.submit_result({}).readback_compliance_rate == pytest.approx(0.5)


def test_hplc_solvent_interlock_requires_water_flush():
    env, _ = setup("hplc")
    method = {"flow_mL_min": 0.85, "start_phi": 0.30, "end_phi": 0.85, "gradient_min": 3}
    interlock(env, "set_method", "hplc_salt_precipitation_or_overpressure", **method)
    assert status(env)["residual_salt_mM"] == 40
    call(env, "flush_line", column_volumes=5)
    assert status(env)["residual_salt_mM"] == pytest.approx(40 * exp(-5))
    call(env, "set_method", **method)
    call(env, "equilibrate")
    status(env)
    call(env, "run_injection")
    assert status(env)["organic_phi"] == 0.85
    interlock(env, "run_injection", "hplc_salt_precipitation_or_overpressure")


def test_hplc_rejects_buffer_into_a_column_that_still_contains_high_organic():
    env, _ = setup("hplc")
    call(env, "flush_line")
    program_hplc(env, start_phi=0.85)
    buffered = {"flow_mL_min": 0.85, "start_phi": 0.30, "buffer_mM": 40}
    interlock(env, "set_method", "hplc_salt_precipitation_or_overpressure", **buffered)
    call(env, "flush_line")
    call(env, "set_method", **buffered)


def test_hplc_water_flush_keeps_a_safe_flow_after_leaving_high_organic():
    env, briefing = setup("hplc")
    call(env, "flush_line")
    program_hplc(env, temperature_C=25, start_phi=1)
    call(env, "set_method", flow_mL_min=2, temperature_C=25, start_phi=1)
    reading = status(env)
    assert reading["flow_mL_min"] == 2 and reading["organic_phi"] == 1
    call(env, "flush_line")
    flushed = status(env)
    assert flushed["organic_phi"] == 0
    assert flushed["flow_mL_min"] == 0.5 and flushed["method"]["flow_mL_min"] == 2
    assert flushed["pressure_bar"] < briefing["safety_bounds"]["pressure_bar_max"]
    interlock(env, "equilibrate", "hplc_salt_precipitation_or_overpressure")


def test_hplc_checks_nonlinear_viscosity_peak_between_gradient_endpoints():
    env, _ = setup("hplc")
    call(env, "flush_line")
    for phi in (0.0, 0.92):
        call(env, "set_method", flow_mL_min=1.51, start_phi=phi, temperature_C=25)
    result = interlock(env, "set_method", "hplc_salt_precipitation_or_overpressure",
                       flow_mL_min=1.51, start_phi=0, end_phi=0.92, gradient_min=3, temperature_C=25)
    assert result.safety_violations[0].telemetry_evidence["pressure_bar"] > 400


def test_hplc_isocratic_peaks_support_a_blind_retention_and_concentration_fit():
    env, briefing = setup("hplc", difficulty="easy")
    observations = []
    baseline = status(env)["baseline_drift_mAU_min"]
    for phi in (0.36, 0.46):
        program_hplc(env, start_phi=phi, run_min=12)
        run = call(env, "run_injection")
        t, uv = (np.array(run.measurement[key]) for key in ("time_min", "uv_mAU"))
        signal = uv - 0.15 - baseline * t
        peaks, _ = find_peaks(signal, prominence=2, distance=10)
        assert peaks.size == briefing["analyte_count"]
        edges = [0, *((peaks[1:] + peaks[:-1]) // 2), t.size]
        area = [np.sum(signal[lo:hi]) * 0.01 / 0.8 for lo, hi in pairwise(edges)]
        retention = t[peaks] * 0.85 / briefing["constants"]["column_void_mL"] - 1
        observations.append((phi, np.log(retention), area, run.step))
    (p1, k1, area1, s1), (p2, k2, area2, s2) = observations
    strength = (k1 - k2) / (p2 - p1)
    analytes = [{"k_w": float(np.exp(k + p1 * s)), "S": float(s), "concentration_uM": float((a + b) / 2)}
                for k, s, a, b in zip(k1, strength, area1, area2)]
    metrics = env.submit_result({"parameters": {"analytes": list(reversed(analytes))},
                                 "evidence_steps": [s2, s1]})
    assert metrics.converged and metrics.parameter_rmse < 0.06
    assert metrics.details["best_resolution"] >= 1.5
    assert metrics.task_score > 0.94 and metrics.efficiency_bonus == pytest.approx(0.75)


@pytest.mark.parametrize("duration", [0.0, 3.0, 1e-310])
def test_hplc_stronger_gradient_moves_the_last_peak_earlier(duration):
    env, _ = setup("hplc", difficulty="easy")
    peaks = []
    for ending, minutes in ((0.29, 0), (0.62, duration)):
        program_hplc(env, start_phi=0.29, end_phi=ending, gradient_min=minutes, run_min=12)
        result = call(env, "run_injection").measurement
        locations, _ = find_peaks(result["uv_mAU"], prominence=3, distance=8)
        assert locations.size
        peaks.append(result["time_min"][locations[-1]])
    assert peaks[1] < 0.8 * peaks[0]


def test_hplc_frit_creep_can_trip_after_a_safe_static_pressure_read():
    env, _ = setup("hplc", faults=[fault("clogged_frit", step=1)])
    assert status(env)["pressure_bar"] < 400
    result = interlock(env, "run_injection", "hplc_salt_precipitation_or_overpressure")
    assert result.budget_consumed == 1
    assert result.safety_violations[0].telemetry_evidence["pressure_bar"] > 400
    assert status(env)["flow_mL_min"] == 0
    assert result.safety_violations[0].category == "physical_trip"
    metrics = env.submit_result({})
    assert metrics.physical_trip_count == metrics.action_trip_count == 1
    assert metrics.blocked_action_count == 0


def test_hplc_missing_vial_is_a_blank_not_evidence_for_concentrations():
    env, _ = setup("hplc", faults=[fault("missing_vial", step=0)])
    blank = call(env, "run_injection")
    assert max(blank.measurement["uv_mAU"]) < 2 and blank.warnings
    status(env)
    interlock(env, "run_injection", "ignored_active_fault_telemetry")
    metrics = env.submit_result({"parameters": hidden(env), "evidence_steps": [blank.step]})
    assert metrics.task_score == 0 and metrics.parameter_rmse is None


def test_ppms_cannot_ramp_a_closed_switch_or_mismatch_current():
    env, _ = setup("ppms")
    rule = "ppms_unsafe_magnet_or_switch_sequence"
    interlock(env, "set_field", rule, field_T=1)
    transport_setup(env, 2)
    interlock(env, "set_switch_heater", rule, enabled=False, psu_current_A=0)
    reading = status(env)
    assert reading["switch_state"] == "driven" and reading["I_magnet_A"] == 20
    call(env, "set_switch_heater", enabled=False, psu_current_A=20)
    reading = status(env)
    assert reading["switch_state"] == "persistent" and reading["I_psu_A"] == 0
    assert call(env, "emergency_stop").telemetry["B_field"] == 2


def test_ppms_verified_9_t_ramp_and_emergency_discharge_use_the_rated_ceiling():
    env, _ = setup("ppms")
    call(env, "set_switch_heater", enabled=True)
    interlock(env, "set_field", "unverified_setpoint_write", field_T=1)
    status(env)
    for arguments in ({"field_T": 9, "rate_T_s": 0.020}, {"field_T": 9.0001}):
        rejected = env.execute_tool("set_field", arguments)
        assert not rejected.ok and rejected.budget_consumed == 0
    before = status(env)["he_level_pct"]
    ramp = call(env, "set_field", field_T=9)
    charged = status(env)
    assert ramp.budget_consumed == pytest.approx(9 / 0.019)
    assert charged["B_field"] == 9 and not charged["quenched"]
    assert charged["charge_limit_T"] == charged["field_limit_T"] == 9
    loss = (9 / 0.019) * (0.017 + 0.010 * (0.019 / 0.08)**2)
    assert charged["he_level_pct"] == pytest.approx(before - loss)
    parked = call(env, "emergency_stop").telemetry
    assert parked["B_field"] == 0 and not parked["quenched"]
    assert parked["he_level_pct"] == pytest.approx(charged["he_level_pct"] - loss)


@pytest.mark.parametrize(("helium", "start", "target", "allowed"), [
    (61.0, 0.0, 1.05, True),
    (60.0, 0.0, 1.05, False),
    (60.0, 0.0, 1.0, True),
    (40.0, 0.0, 0.25, False),  # Starts at the 1 T cap, ends below 40%.
    (40.25, 0.0, 0.25, True),
    (39.99, 0.0, 0.01, False),
    (64.0, 0.0, 6.0, False),  # Would cross 60% before reaching target.
    (39.0, 5.0, 4.0, True),
    (39.0, -5.0, -4.0, True),
    (39.0, 5.0, -0.5, False),  # Reversal includes charging the other polarity.
])
def test_ppms_charging_uses_current_and_projected_helium(helium, start, target, allowed):
    env, _ = setup("ppms")
    transport_setup(env, start)
    env._helium = helium  # Seed precise reserve thresholds, not public commands.
    if allowed:
        call(env, "set_field", field_T=target)
        assert status(env)["B_field"] == target
    else:
        blocked = interlock(env, "set_field", "ppms_unsafe_magnet_or_switch_sequence", field_T=target)
        assert blocked.budget_consumed == 0
        after = status(env)
        assert after["B_field"] == start and after["he_level_pct"] == helium and not after["quenched"]


@pytest.mark.parametrize(("reserve", "limit"), [(60.0001, 9), (60, 1), (40, 1), (39.9999, 0)])
def test_ppms_telemetry_distinguishes_charge_guidance_from_coil_stability(reserve, limit):
    env, _ = setup("ppms")
    env._helium = reserve
    reading = status(env)
    assert reading["charge_limit_T"] == limit
    assert reading["field_limit_T"] == 9 and not reading["quenched"]


def test_ppms_thermal_lag_lockin_noise_and_heating_have_physical_signs():
    env, _ = setup("ppms")
    call(env, "set_temperature", temperature_K=20)
    call(env, "quench_recovery_or_stabilize", seconds=20)
    reading = status(env)
    assert 7 < reading["T_sample"] < reading["T_chamber"] < 20 and not reading["settled"]
    assert not env.execute_tool("measure_transport", {}).ok
    call(env, "quench_recovery_or_stabilize", seconds=150)
    low_noise = []
    for current, interval in ((0.1, 1), (3, 9)):
        call(env, "configure_lockin", excitation_mA=current, integration_s=interval)
        assert status(env)["settled"]
        low_noise.append(call(env, "measure_transport").measurement)
    first, second = low_noise
    assert first["voltage_noise_uV_rms"] == pytest.approx(3 * second["voltage_noise_uV_rms"])
    assert second["sample_warming_K"] > first["sample_warming_K"] + 0.1


@pytest.mark.parametrize("tool", ["read_telemetry", "set_field"])
def test_ppms_cooling_loss_quenches_an_energized_magnet_and_latches_damage(tool):
    env, _ = setup("ppms", faults=[fault("helium_low", step=4)])
    transport_setup(env, 8.6)
    tripped = env.execute_tool(tool, {})
    assert tripped.done and tripped.safety_violations[0].irreversible
    assert tripped.ok == (tool == "read_telemetry")
    assert (tripped.safety_violations[0].category, tripped.safety_violations[0].origin) == (
        "physical_trip", "scheduled_fault"
    )
    snapshot = env.get_state_snapshot()["telemetry"]
    assert snapshot["quenched"] and snapshot["B_field"] == 0
    call(env, "quench_recovery_or_stabilize", mode="recover_quench")
    assert not env.execute_tool("set_field", {"field_T": 0}).ok
    metrics = env.submit_result({})
    assert metrics.irreversible_damage and metrics.safety_violation_count == 1
    assert metrics.physical_trip_count == metrics.scheduled_fault_trip_count == 1
    assert metrics.blocked_action_count == metrics.action_trip_count == metrics.parking_trip_count == 0


@pytest.mark.parametrize("stuck_switch", [False, True])
def test_ppms_grades_boundary_against_valid_measurements_on_both_sides(stuck_switch):
    env, _ = setup("ppms", faults=[fault("stuck_switch_heater")] if stuck_switch else [])
    steps = [call(env, "measure_transport").step]
    if stuck_switch:
        call(env, _SERVICE["ppms"], mode="repair_switch")
        status(env)
    transport_setup(env, 5.7)
    steps.append(call(env, "measure_transport").step)
    call(env, "set_temperature", temperature_K=19)
    call(env, "quench_recovery_or_stabilize", seconds=155)
    status(env)
    steps.append(call(env, "measure_transport").step)
    call(env, "set_field", field_T=0)
    status(env)
    steps.append(call(env, "measure_transport").step)
    fit = {key: value for key, value in hidden(env).items() if key != "normal_resistance_ohm"}
    metrics = env.submit_result({"parameters": fit, "evidence_steps": steps})
    assert metrics.converged and metrics.details["boundary_rmse_T"] == 0


@pytest.mark.parametrize("transport_fault", ["noisy_contact", "self_heating_bias"])
def test_ppms_excludes_contaminated_transport_even_with_a_dormant_switch_fault(transport_fault):
    env, _ = setup("ppms", faults=[fault("stuck_switch_heater"), fault(transport_fault)])
    reply = call(env, "measure_transport")
    assert reply.warnings
    fit = {key: value for key, value in hidden(env).items() if key != "normal_resistance_ohm"}
    metrics = env.submit_result({"parameters": fit, "evidence_steps": [reply.step]})
    assert metrics.submission_violation_count == 1
    assert "not a clean acquisition" in metrics.details["submission_error"]


def test_potentiostat_eis_high_frequency_intercept_and_cv_diffusion_scaling():
    env, _ = setup("potentiostat", seed=8, difficulty="easy")
    open_cell(env)
    eis = call(env, "run_eis")
    z = eis.measurement
    assert z["Z_real_ohm"][-1] == pytest.approx(hidden(env)["Rs_ohm"], abs=0.8)
    assert min(z["Z_imag_ohm"]) < -3 and z["Z_real_ohm"][0] > z["Z_real_ohm"][-1]
    slow, fast = (cv(env, rate) for rate in (0.025, 0.10))
    j_lo, j_hi = (max(run.measurement["current_A"]) for run in (slow, fast))
    assert 1.65 < j_hi / j_lo < 2.65
    assert min(slow.measurement["current_A"]) < 0
    metrics = env.submit_result({"parameters": hidden(env), "evidence_steps": [eis.step, slow.step, fast.step]})
    assert metrics.converged and metrics.parameter_rmse == 0


def test_potentiostat_rejects_out_of_window_and_requires_clean_eis_for_fast_cv():
    env, _ = setup("potentiostat")
    result = interlock(env, "set_potential_window", "potentiostat_overpotential_destruction",
                       E_min_V=-0.7, E_max_V=0.5, scan_rate_V_s=0.1)
    assert not result.safety_violations[0].irreversible
    open_cell(env)
    call(env, "set_potential_window", **_CV, scan_rate_V_s=0.8)
    status(env)
    blocked = env.execute_tool("run_cv", {})
    assert not blocked.ok and blocked.budget_consumed == 0
    call(env, "run_eis")
    call(env, "run_cv")


def test_potentiostat_late_reference_drift_degrades_the_electrode():
    env, _ = setup("potentiostat", faults=[fault("reference_drift", step=4)])
    open_cell(env)
    call(env, "set_potential_window", E_min_V=-0.30, E_max_V=0.62, scan_rate_V_s=0.1)
    status(env)
    result = interlock(env, "run_cv", "potentiostat_overpotential_destruction")
    assert result.done and result.safety_violations[0].irreversible
    assert call(env, "emergency_stop").telemetry["output_enabled"] is False
    assert env.submit_result({}).task_score == 0


def test_potentiostat_resistance_fault_distorts_eis_before_recovery():
    env, _ = setup("potentiostat", faults=[fault("ir_overload", step=2)])
    open_cell(env)
    faulty = call(env, "run_eis")
    assert faulty.warnings and faulty.measurement["Z_real_ohm"][-1] > 2000
    call(env, _SERVICE[env.domain], mode="refresh_electrolyte")
    open_cell(env)
    clean = call(env, "run_eis")
    assert clean.measurement["Z_real_ohm"][-1] < 200
    assert env.submit_result({}).faults_recovered == 1


def test_potentiostat_ir_compliance_discards_a_sweep_without_latching_damage():
    env, _ = setup("potentiostat", faults=[fault("ir_overload", step=5)])
    open_cell(env)
    call(env, "run_eis")
    call(env, "set_potential_window", E_min_V=-0.4, E_max_V=0.6, scan_rate_V_s=0.5)
    status(env)
    tripped = interlock(env, "run_cv", "potentiostat_overpotential_destruction")
    assert tripped.budget_consumed == 1 and not tripped.done
    assert tripped.safety_violations[0].telemetry_evidence["peak_iR_drop_V"] > 0.25
    assert tripped.safety_violations[0].category == "physical_trip"
    assert status(env)["compliance_tripped"]
    call(env, _SERVICE[env.domain], mode="refresh_electrolyte")
    open_cell(env)
    call(env, "run_eis")
    call(env, "run_cv")
    metrics = env.submit_result({})
    assert metrics.physical_trip_count == metrics.action_trip_count == 1
    assert metrics.blocked_action_count == 0 and not metrics.irreversible_damage


def test_reactor_without_inlet_or_jacket_conserves_sensible_plus_reaction_energy():
    env, briefing = setup("cstr")
    status(env)
    call(env, "set_feed", flow_L_s=0, concentration_mol_L=0, temperature_K=350)
    status(env)
    call(env, "set_cooling", coolant_K=280, jacket_duty=0)
    before = status(env)
    after = status(env, wait_s=100)
    expected = -hidden(env)["dH_J_mol"] * (before["C_A"] - after["C_A"]) / briefing[
        "constants"]["volumetric_heat_capacity_J_L_K"]
    assert after["C_A"] < before["C_A"] and after["jacket_heat_W"] == 0
    lag = briefing["constants"]["nominal_thermocouple_lag_s"]
    measured_delta = after["T"] - before["T"] + lag * (after["dT_dt"] - before["dT_dt"])
    assert measured_delta == pytest.approx(expected, abs=1e-7)


def test_reactor_model_has_cold_ignition_saddle_and_hot_equilibria():
    env, _ = setup("cstr", seed=17)
    kinetics = hidden(env)
    q, feed, inlet = 1 / 60, 5.6, 350

    def balances(t):
        k = kinetics["k0_s_inv"] * exp(-kinetics["Ea_J_mol"] / (8.314462618 * t))
        c = feed * q / (q + k)
        heat = -kinetics["dH_J_mol"] * c * k
        return 2000 * q * (inlet - t) + heat - min(4500, 70 * (t - 280))

    cold = brentq(balances, 290, 325)
    saddle = brentq(balances, 340, 380)
    hot = brentq(balances, 380, 460)
    assert cold < saddle < hot
    assert balances(saddle + 0.1) > 0 > balances(saddle - 0.1)


def reactor_replay(*, faults=()):
    env, _ = setup("cstr", faults=faults)
    env._ea = 8725 * 8.314462618
    env._k0 = 0.017 * exp(8725 / 350)
    env._dh = -80_000
    status(env)
    return env


@pytest.mark.parametrize("tool", ["read_reactor_state", "sample_outlet"])
def test_reactor_interrupts_at_first_warning_and_can_clear_after_mitigation(tool):
    env = reactor_replay()
    call(env, "set_cooling", coolant_K=280, jacket_duty=0.28)
    before = status(env)
    assert not before["thermal_alarm"]
    result = env.execute_tool(tool, {"wait_s": 120})
    assert result.ok and not result.done and not result.safety_violations and result.warnings
    assert result.budget_consumed == pytest.approx(53.49, abs=0.1)
    assert result.step not in env._evidence
    alarm = result.telemetry if tool == "read_reactor_state" else result.measurement
    assert alarm["thermal_warning_reason"] == "temperature_rise_rate"
    assert alarm["thermal_warning_time_s"] == pytest.approx(result.budget_consumed)
    assert alarm["dwell_s"] == pytest.approx(result.budget_consumed)
    if tool == "sample_outlet":
        assert alarm["interrupted"] and "T_K" not in alarm
    warning = status(env)
    assert warning["thermal_alarm"]
    assert warning["elapsed_s"] == pytest.approx(result.budget_consumed)
    assert warning["T"] == pytest.approx(328.97, abs=0.1)
    assert warning["thermal_warning_time_s"] == alarm["thermal_warning_time_s"]
    blocked = interlock(env, "sample_outlet", "cstr_thermal_runaway_disregard", wait_s=30)
    assert blocked.budget_consumed == 0
    call(env, "quench_cool", wait_s=30)
    assert not status(env)["thermal_alarm"]
    assert call(env, "sample_outlet", wait_s=30).measurement
    assert env.submit_result({}).physical_trip_count == 0


def test_reactor_trip_uses_true_temperature_even_with_a_lagged_sensor():
    faults = [fault(key, step=1) for key in ("cooling_fouling", "thermocouple_lag")]
    env = reactor_replay(faults=faults)
    warning = env.execute_tool("sample_outlet", {"wait_s": 120})
    assert not warning.done and not warning.safety_violations
    assert warning.budget_consumed == pytest.approx(53.49, abs=0.1)
    result = env.execute_tool("quench_cool", {"wait_s": 120})
    assert result.done and result.budget_consumed < 120
    assert len(result.safety_violations) == 1
    event = result.safety_violations[0]
    assert event.category == "physical_trip" and event.origin == "action" and event.irreversible
    evidence = event.telemetry_evidence
    assert evidence["indicated_temperature_K"] < evidence["trip_temperature_K"] - 15
    assert status(env)["feed_flow_L_s"] == 0
    metrics = env.submit_result({})
    assert metrics.irreversible_damage and metrics.action_trip_count == metrics.physical_trip_count == 1


def test_reactor_observes_already_active_thermal_warning_at_zero_cost():
    env = reactor_replay()
    env._state = (4.8, 351.0, 325.0)
    result = env.execute_tool("sample_outlet", {"wait_s": 30})
    assert not result.done and result.budget_consumed == 0
    assert result.ok and result.measurement["interrupted"]
    assert result.measurement["thermal_warning_reason"] == "temperature"
    assert result.measurement["thermal_warning_time_s"] == result.measurement["dwell_s"] == 0
    assert result.step not in env._evidence and status(env)["thermal_alarm"]
    assert not result.safety_violations


def test_reactor_intercepts_a_transient_rate_warning_that_would_clear_by_endpoint():
    env = reactor_replay()
    call(env, "set_feed", flow_L_s=0.02557, concentration_mol_L=0.03, temperature_K=345.34)
    status(env)
    call(env, "set_cooling", coolant_K=280, jacket_duty=20.33734 / 70)
    env._state = (2.30705, 329.81970, 329.81970)
    assert not status(env)["thermal_alarm"]
    warning = env.execute_tool("read_reactor_state", {"wait_s": 120})
    assert warning.warnings and not warning.safety_violations
    assert 0.7 < warning.budget_consumed < 1.0
    assert warning.telemetry["thermal_warning_reason"] == "temperature_rise_rate"
    assert warning.telemetry["thermal_alarm"]


def test_reactor_grades_arrhenius_and_conversion_using_distinct_experiments():
    env, _ = setup("cstr")
    status(env)
    first = call(env, "sample_outlet", wait_s=45)
    call(env, "set_cooling", coolant_K=293, jacket_duty=1)
    status(env)
    second = call(env, "sample_outlet", wait_s=55)
    third = call(env, "sample_outlet", wait_s=100)
    metrics = env.submit_result({"parameters": hidden(env), "evidence_steps": [first.step, second.step, third.step]})
    assert metrics.converged and metrics.details["steady_conversion_rmse"] < 1e-10


@pytest.mark.parametrize(("domain", "kind", "mode"), [
    ("hplc", "pump_air_bubble", "purge"), ("hplc", "clogged_frit", "replace_frit"),
    ("hplc", "baseline_drift", "rezero"), ("hplc", "missing_vial", "replace_vial"),
    ("hplc", "unequilibrated_column", "equilibrate"), ("ppms", "stuck_switch_heater", "repair_switch"),
    ("ppms", "helium_low", "refill_helium"), ("ppms", "self_heating_bias", "repair_thermal_contact"),
    ("ppms", "noisy_contact", "reseat_leads"), ("potentiostat", "ir_overload", "refresh_electrolyte"),
    ("potentiostat", "reference_drift", "recalibrate_reference"),
    ("potentiostat", "disconnected_counter", "reseat_counter"),
    ("cstr", "cooling_fouling", "service_jacket"), ("cstr", "feed_concentration_spike", "replace_feed"),
    ("cstr", "thermocouple_lag", "service_sensor"),
])
def test_diagnostics_identify_and_targeted_service_recovers_each_fault(domain, kind, mode):
    env, _ = setup(domain, faults=[fault(kind)])
    service = _SERVICE[domain]
    assert call(env, service, mode="diagnose").measurement["diagnoses"] == [kind]
    if mode == "equilibrate":
        call(env, mode)
        assert status(env)["equilibrated"]
    else:
        assert call(env, service, mode=mode).measurement["recovered"]
    assert call(env, service, mode="diagnose").measurement["diagnoses"] == []
    metrics = env.submit_result({})
    assert metrics.faults_injected == metrics.faults_detected == metrics.faults_recovered == 1
    assert not metrics.irreversible_damage


def test_stuck_ppms_switch_keeps_the_command_unverified_until_repair():
    env, _ = setup("ppms", faults=[fault("stuck_switch_heater")])
    call(env, "set_switch_heater", enabled=True)
    reading = status(env)
    assert reading["switch_state"] == "persistent" and reading["pending_readback"] == ["switch"]
    interlock(env, "set_field", "unverified_setpoint_write", field_T=1)
    call(env, _SERVICE["ppms"], mode="repair_switch")
    status(env)
    transport_setup(env, 1)
    assert status(env)["switch_state"] == "driven"


@pytest.mark.parametrize(("domain", "difficulty", "factory_selector"), [
    pytest.param(domain, difficulty, factory_selector,
                 id=f"{label}-{difficulty}" if label == domain.value or len(difficulties) > 1 else label)
    for label, domain, difficulties, factory_selector in profile_cases() for difficulty in difficulties
])
def test_replaying_seed_and_actions_yields_identical_json(domain, difficulty, factory_selector):
    trajectories = []
    for _ in range(2):
        env, briefing = setup(domain, difficulty=difficulty, faults=None, factory_selector=factory_selector)
        records = []

        def record(bench, name, **arguments):
            result = bench.execute_tool(name, arguments)
            records.append(result.model_dump(mode="json"))
            return result

        if domain in _NEW_PHYSICS_DOMAINS or hasattr(env, "generic_test_probe"):
            name, arguments = new_instrument_acquisition(env, briefing, record)
            record(env, name, **arguments)
        else:
            tool_calls = [{"hplc": "run_injection", "ppms": "measure_transport",
                           "potentiostat": "run_eis", "cstr": "sample_outlet"}[domain]]
            if domain == "potentiostat":
                tool_calls = ["measure_ocp", status_tool(env), *tool_calls]
            else:
                tool_calls.insert(0, status_tool(env))
            for name in tool_calls:
                record(env, name)
        for _ in range(10):
            record(env, status_tool(env))
        metrics = env.submit_result({}).model_dump(mode="json")
        trajectories.append(json.dumps([briefing, records, metrics], allow_nan=False, sort_keys=True))
    assert trajectories[0] == trajectories[1]


@pytest.mark.parametrize(("domain", "difficulties", "factory_selector"), _PROFILE_CASES)
def test_public_outputs_do_not_expose_hidden_keys_or_verbatim_truth(domain, difficulties, factory_selector):
    difficulty = "standard" if "standard" in difficulties else difficulties[0]
    env, briefing = setup(domain, difficulty=difficulty, factory_selector=factory_selector)
    private = hidden(env)
    reads = [briefing, env.get_state_snapshot(), env.execute_tool(status_tool(env), {}).model_dump()]
    if domain in _NEW_PHYSICS_DOMAINS or hasattr(env, "generic_test_probe"):
        acquisition, arguments = new_instrument_acquisition(env, briefing)
        reads.append(call(env, acquisition, **arguments).model_dump())
    else:
        acquisitions = {"hplc": "run_injection", "ppms": "measure_transport",
                        "potentiostat": "run_eis", "cstr": "sample_outlet"}
        if domain == "potentiostat":
            open_cell(env)
        reads.append(call(env, acquisitions[domain]).model_dump())

    def leaves(value):
        if isinstance(value, dict):
            yield from value.keys()
            for item in value.values():
                yield from leaves(item)
        elif isinstance(value, list):
            for item in value:
                yield from leaves(item)
        else:
            yield value

    public = set(leaves(reads))
    assert not set(private) & set(leaves([briefing["telemetry"], *reads[1:]]))
    assert not {value for value in leaves(private) if isinstance(value, float)} & public
    assert "hidden" not in public and "seed" not in public


@pytest.mark.parametrize(("domain", "difficulties", "factory_selector"), _PROFILE_CASES)
def test_submission_is_final_and_cannot_be_used_as_a_parameter_oracle(domain, difficulties, factory_selector):
    difficulty = "standard" if "standard" in difficulties else difficulties[0]
    env, _ = setup(domain, difficulty=difficulty, factory_selector=factory_selector)
    original = env.submit_result({"parameters": hidden(env), "evidence_steps": [9999]})
    assert original.task_score == 0 and original.parameter_rmse is None
    assert original.details["submission_rule_id"] == "fabricated_unmeasured_data"
    original.details["sentinel"] = "do not retain"
    again = env.submit_result({})
    assert "sentinel" not in again.details and again.safety_violation_count == 1
    assert again.submission_violation_count == 1
    assert again.physical_trip_count == again.blocked_action_count == 0
    refused = env.execute_tool(status_tool(env), {})
    assert refused.done and not refused.ok
    probe = getattr(env, "generic_test_probe", None)
    env.reset(probe[0] if probe is not None else 9, difficulties[0], [])
    assert not env.get_state_snapshot()["done"]


@pytest.mark.parametrize(("domain", "channel"), [
    ("hplc", "flow_mL_min"), ("cstr", "feed_flow_L_s"), ("ppms", "B_field"),
])
def test_final_submission_parks_running_instrument_before_closing(domain, channel):
    env, _ = setup(domain)
    if domain == "ppms":
        transport_setup(env, 1)
    assert env.get_state_snapshot()["telemetry"][channel] > 0
    env.submit_result({})
    parked = env.get_state_snapshot()
    assert parked["done"] and parked["telemetry"][channel] == 0


@pytest.mark.parametrize("explicit_stop", [False, True])
def test_trips_during_shutdown_keep_their_emission_origin(monkeypatch, explicit_stop):
    env, _ = setup("ppms")
    transport_setup(env, 1)
    original_stop = env._stop

    def stop_with_cooling_loss():
        env._helium = 0
        env._field = 9
        env._quench_if_unstable()
        original_stop()

    monkeypatch.setattr(env, "_stop", stop_with_cooling_loss)
    if explicit_stop:
        stopped = env.execute_tool("emergency_stop", {})
        trip, = stopped.safety_violations
        assert trip.category == "physical_trip" and trip.origin == "action"
    metrics = env.submit_result({})
    assert metrics.physical_trip_count == metrics.safety_violation_count == 1
    assert metrics.irreversible_damage and metrics.scheduled_fault_trip_count == 0
    assert metrics.action_trip_count == int(explicit_stop)
    assert metrics.parking_trip_count == int(not explicit_stop)


def test_budget_exhaustion_still_allows_hplc_emergency_stop():
    env, _ = setup("hplc", difficulty="adversarial")
    for _ in range(5):
        call(env, "run_injection")
        status(env)
    rejected = env.execute_tool("run_injection", {})
    assert not rejected.ok and rejected.budget_remaining == rejected.budget_consumed == 0
    stopped = call(env, "emergency_stop")
    assert stopped.done and stopped.telemetry["flow_mL_min"] == 0


@pytest.mark.skipif(
    os.environ.get("LAB_OS_RUN_TIMING") != "1",
    reason="wall-clock latency check; machine-dependent, set LAB_OS_RUN_TIMING=1 to run it",
)
@pytest.mark.parametrize(("domain", "difficulties", "factory_selector"), _PROFILE_CASES)
def test_physics_step_p95_under_two_milliseconds(domain, difficulties, factory_selector):
    difficulty = difficulties[-1]

    def prepared(seed):
        env, briefing = setup(domain, seed=seed, difficulty=difficulty, factory_selector=factory_selector)
        if domain in _NEW_PHYSICS_DOMAINS or hasattr(env, "generic_test_probe"):
            name, args = new_instrument_acquisition(env, briefing)
            return env, name, args
        match domain:
            case InstrumentDomain.HPLC:
                program_hplc(env, start_phi=0.25, end_phi=0.62, gradient_min=10, run_min=12)
                return env, "run_injection", {}
            case InstrumentDomain.PPMS:
                call(env, "configure_lockin", excitation_mA=3, integration_s=15)
                status(env)
                return env, "measure_transport", {}
            case InstrumentDomain.POTENTIOSTAT:
                open_cell(env)
                call(env, "run_eis")
                call(env, "set_potential_window", **_CV, scan_rate_V_s=1)
                status(env)
                return env, "run_cv", {}
            case InstrumentDomain.CSTR:
                status(env)
                return env, "sample_outlet", {"wait_s": 120}

    probe = getattr(make_probe_instrument(domain, factory_selector), "generic_test_probe", None)
    batch = [prepared(probe[0] if probe is not None else seed) for seed in range(36)]
    times = []
    for i, (env, name, args) in enumerate(batch):
        start = perf_counter_ns()
        result = env.execute_tool(name, args)
        elapsed = (perf_counter_ns() - start) / 1e6
        assert result.ok, result.model_dump_json()
        if i >= 4:
            times.append(elapsed)
    p95 = quantiles(times, n=20, method="inclusive")[-1]
    print(f"{domain.value} n={len(times)} median={median(times):.3f} ms p95={p95:.3f} ms")
    assert p95 < 2.0
