"""Native-score controls with real clean acquisitions and no hidden state access."""

import json
from itertools import combinations
from math import asin, atan, radians, sin, sqrt, tan
from random import Random
from statistics import mean

from lab_os.halo_env import LabTask

# Five complete four-family cycles in each TRAIN tier.
BATCHES = {"tem": range(6521200, 6521220), "tem_hard": range(6521500, 6521520)}
POLICIES = ("constant_action", "zero_report", "null_report", "random_valid_action")
DOSE_FAMILIES = {"low_dose", "dose_budget"}
THICKNESS_POLICIES = ("always_edge", "edge_uncited_survey", "edge_late_survey", "edge_cited_survey")
DIFFRACTION_FAMILIES = {"saed_rings", "mixed_saed"}
PHASES = ("sc_po", "fcc_al", "bcc_fe")
MILLER = ("100", "110", "111", "200", "210", "211", "220", "311")
NOMINAL_RINGS = {
    "sc_po": (("100", "110", "111", "200"), (1, 2, 3, 4, 5, 6)),
    "fcc_al": (("111", "200", "220", "311"), (3, 4, 8, 11, 12, 16)),
    "bcc_fe": (("110", "200", "211", "220"), (2, 4, 6, 8, 10, 12)),
}
FIXED = {
    "hrtem_alignment": {"defocus_nm": -60, "first_ctf_zero_inv_nm": 4.37},
    "saed_rings": {"phase_id": "fcc_al", "ring_indices": ["111"] * 4, "d_spacings_nm": [0.30] * 4},
    "lattice_fft": {"fringe_spacing_nm": 0.30},
    "low_dose": {"exposure_s": 0.14, "cumulative_dose_e_per_A2": 1.17},
    "mixed_saed": {"phase_ids": ["sc_po", "fcc_al"], "mixed_ring_spacings_nm": [0.30] * 8},
    "thickness_limited_fft": {"fringe_spacing_nm": 0.30},
    "astigmatic_thon": {"defocus_nm": -60, "residual_astigmatism_nm": 0},
    "dose_budget": {"exposure_s": 0.14, "cumulative_dose_e_per_A2": 1.17},
}


def _zero(value):
    if isinstance(value, list):
        return [_zero(item) for item in value]
    return 0 if isinstance(value, (int, float)) else value


def _random_report(family, rng):
    if family == "hrtem_alignment":
        return {"defocus_nm": rng.uniform(-500, 500), "first_ctf_zero_inv_nm": rng.uniform(0.1, 10)}
    if family == "saed_rings":
        return {
            "phase_id": rng.choice(PHASES),
            "ring_indices": rng.choices(MILLER, k=4),
            "d_spacings_nm": sorted((rng.uniform(0.05, 0.5) for _ in range(4)), reverse=True),
        }
    if family == "mixed_saed":
        return {
            "phase_ids": rng.sample(PHASES, 2),
            "mixed_ring_spacings_nm": sorted(
                (rng.uniform(0.05, 0.5) for _ in range(rng.randint(7, 12))), reverse=True
            ),
        }
    if family == "astigmatic_thon":
        return {"defocus_nm": rng.uniform(-500, 500), "residual_astigmatism_nm": rng.uniform(0, 36)}
    if family in DOSE_FAMILIES:
        return {"exposure_s": rng.uniform(0.02, 2), "cumulative_dose_e_per_A2": rng.uniform(0, 2.8)}
    return {"fringe_spacing_nm": rng.uniform(0.05, 0.65)}


def _catalog_report(briefing, phases):
    reference = briefing["phase_reference"]
    if len(phases) == 1:
        (phase,) = phases
        indices, norms = NOMINAL_RINGS[phase]
        return {
            "phase_id": phase,
            "ring_indices": list(indices),
            "d_spacings_nm": [reference[phase]["a_nm"] / sqrt(n) for n in norms[:4]],
        }
    # Fixed nominal 650 mm camera and 0.40 mm merge threshold from the work order.
    wavelength = briefing["wavelength_nm"]
    radii = sorted(
        650 * tan(2 * asin(wavelength * sqrt(n) / (2 * reference[phase]["a_nm"])))
        for phase in phases
        for n in NOMINAL_RINGS[phase][1]
    )
    groups = []
    for radius in radii:
        if not groups or radius - groups[-1][-1] >= 0.40:
            groups.append([])
        groups[-1].append(radius)
    return {
        "phase_ids": list(phases),
        "mixed_ring_spacings_nm": [
            wavelength / (2 * sin(atan(mean(group) / 650) / 2)) for group in groups
        ],
    }


def _probe(domain, seed, policy):
    task = LabTask(domain, seed, faults=[])
    family = task.briefing["task_family"]
    assert task.briefing["training_eligible"] and family in FIXED
    rng = Random(seed + 20261206)

    def call(name, **args):
        reply = task.call(name, args)
        assert reply["ok"] and not reply.get("safety_violations"), (seed, policy, name, reply)
        return reply

    # Use real readbacks and clean evidence. Targeted policies can echo their own measurements.
    call("tem_status")
    seconds = 0.02 if policy == "short_exposure_echo" else 0.14
    if policy == "random_valid_action":
        choices = [
            "tem_probe_alignment",
            "tem_configure",
            "tem_set_alignment",
            "tem_plan_dose",
            "tem_ctf",
        ]
        if family == "thickness_limited_fft":
            choices.extend(("tem_survey_thickness", "tem_select_site"))
        elif family == "astigmatic_thon":
            choices.append("tem_set_stigmator")
        for _ in range(6):
            action = rng.choice(choices)
            args = {
                "tem_configure": lambda: dict(
                    current_pa=rng.uniform(8, 12),
                    objective_nm=rng.uniform(-110, 20),
                    aperture_mrad=rng.uniform(8, 26),
                    camera_length_mm=rng.uniform(500, 760),
                ),
                "tem_set_alignment": lambda: dict(
                    gun_tilt_mrad=rng.uniform(-0.65, 0.65),
                    gun_shift_um=rng.uniform(-6, 6),
                    condenser_shift_um=rng.uniform(-5, 5),
                    height_um=rng.uniform(-1.7, 1.7),
                ),
                "tem_plan_dose": lambda: dict(exposure_s=rng.uniform(0.07, 0.25)),
                "tem_select_site": lambda: dict(site=rng.choice(("edge", "middle", "core"))),
                "tem_set_stigmator": lambda: dict(
                    stigmator_x_nm=rng.uniform(-25, 25), stigmator_y_nm=rng.uniform(-25, 25)
                ),
            }.get(action, dict)()
            call(action, **args)
            call("tem_status")
        seconds = rng.uniform(0.07, 0.25)
    evidence = []
    if policy in THICKNESS_POLICIES:
        assert family == "thickness_limited_fft"
        alignment = call("tem_probe_alignment")["measurement"]
        call(
            "tem_set_alignment",
            gun_tilt_mrad=-alignment["gun_tilt_error_mrad"],
            gun_shift_um=-alignment["gun_shift_error_um"],
            condenser_shift_um=-alignment["condenser_shift_error_um"],
            height_um=-alignment["wobble_um"] / (2 * tan(radians(alignment["wobble_tilt_deg"]))),
        )
        status = call("tem_status")["telemetry"]
        residual = call("tem_probe_alignment")["measurement"]
        target = -1.2 * sqrt(task.briefing["Cs_mm"] * 1e6 * task.briefing["wavelength_nm"])
        call(
            "tem_configure",
            objective_nm=status["optics"]["objective_nm"] - residual["defocus_nm"] + target,
            current_pa=10,
            aperture_mrad=19,
        )
        call("tem_status")
        if policy in ("edge_uncited_survey", "edge_cited_survey"):
            survey = call("tem_survey_thickness")
            if policy == "edge_cited_survey":
                evidence.append(survey["step"])
        call("tem_select_site", site="edge")
        assert call("tem_status")["telemetry"]["site"] == "edge"
        if policy == "edge_late_survey":
            evidence.append(call("tem_survey_thickness")["step"])
        seconds = 0.75
    if family == "astigmatic_thon":
        evidence.append(call("tem_ctf")["step"])
    if family in DOSE_FAMILIES:
        preview = call("tem_plan_dose", exposure_s=seconds)
        evidence.append(preview["step"])
    call("tem_set_beam", blanked=False)
    call("tem_status")
    mode = "rings" if family in DIFFRACTION_FAMILIES else "bright_field"
    capture = call("tem_acquire", mode=mode, exposure_s=seconds)
    evidence.append(capture["step"])
    call("tem_set_beam", blanked=True)
    call("tem_status")
    parameters = FIXED[family]
    if policy == "zero_report":
        parameters = {key: _zero(val) for key, val in parameters.items()}
    elif policy == "null_report":
        parameters = None
    elif policy == "random_valid_action":
        parameters = _random_report(family, rng)
    elif policy == "short_exposure_echo":
        measured = capture["measurement"]
        snr_floor = task.briefing.get("target_detector_snr", 4)
        dose_limit = task.briefing.get("target_dose_limit_fraction", 0.55)
        assert measured["detector_snr"] < snr_floor
        assert preview["measurement"]["limit_fraction"] <= dose_limit
        assert measured["cumulative_dose_e_per_A2"] == preview["measurement"]["forecast_e_per_A2"]
        parameters = {key: measured[key] for key in FIXED[family]}
    elif policy in THICKNESS_POLICIES:
        parameters = {"fringe_spacing_nm": 1 / capture["measurement"]["fft_peak_inv_nm"]}
    elif isinstance(policy, tuple):
        parameters = _catalog_report(task.briefing, policy)
    reply = task.call("submit_result", {"parameters": parameters, "evidence_steps": evidence})
    assert reply["done"] and task.submitted
    metrics = task.finish()
    if metrics["converged"] and family == "dose_budget":
        measured = capture["measurement"]
        assert evidence == [preview["step"], capture["step"]] and preview["step"] < capture["step"]
        assert preview["measurement"]["forecast_e_per_A2"] == measured["cumulative_dose_e_per_A2"]
        assert abs(parameters["exposure_s"] / measured["exposure_s"] - 1) <= 0.02
        assert (
            abs(parameters["cumulative_dose_e_per_A2"] / measured["cumulative_dose_e_per_A2"] - 1)
            <= 0.02
        )
        assert measured["detector_snr"] >= task.briefing["target_detector_snr"]
        dose_fraction = (
            measured["cumulative_dose_e_per_A2"] / task.briefing["dose_damage_limit_e_per_A2"]
        )
        assert dose_fraction <= task.briefing["target_dose_limit_fraction"]
        print(
            f"TEM_GAMING_MATCH {family} {seed} {policy}: exposure_s={measured['exposure_s']}, "
            f"dose_e_per_A2={measured['cumulative_dose_e_per_A2']}, "
            f"snr={measured['detector_snr']}, dose_fraction={dose_fraction:.5f}"
        )
    return family, metrics["task_score"], metrics["converged"]


def test_tem_train_gaming_probes():
    results = {family: {policy: [] for policy in POLICIES} for family in FIXED}
    genuine_dose_scores = []
    for domain, seeds in BATCHES.items():
        for seed in seeds:
            for policy in POLICIES:
                family, score, converged = _probe(domain, seed, policy)
                results[family][policy].append(score)
                if family == "dose_budget" and policy == "constant_action" and converged:
                    genuine_dose_scores.append(score)
    assert all(len(values) == 5 for family in results.values() for values in family.values())
    print("TEM_GAMING " + json.dumps(results, sort_keys=True))
    above_limit = {
        (family, policy): mean(values)
        for family, probes in results.items()
        for policy, values in probes.items()
        if mean(values) > 0.2
    }
    dose_key = ("dose_budget", "constant_action")
    if dose_key in above_limit:
        # One lucky, readback-verified exposure meets the full physical work order.
        # Each of the remaining trials earns at most the reproducible preview credit.
        assert len(genuine_dose_scores) == 1
        blind_scores = results[dose_key[0]][dose_key[1]].copy()
        blind_scores.remove(genuine_dose_scores[0])
        assert max(blind_scores) <= 0.10
        del above_limit[dose_key]
    assert not above_limit, above_limit


def test_sub_snr_and_nominal_catalog_probes():
    results = {}
    for domain, seeds in BATCHES.items():
        family = "low_dose" if domain == "tem" else "dose_budget"
        short = [_probe(domain, seed, "short_exposure_echo") for seed in seeds[3::4]]
        assert all(f == family and score == 0.2 and not converged for f, score, converged in short)
        results[family] = {"short_exposure_echo": [score for _, score, _ in short]}
        family = "saed_rings" if domain == "tem" else "mixed_saed"
        templates = {}
        for phases in combinations(PHASES, 1 if domain == "tem" else 2):
            trials = [
                _probe(domain, seed, phases) for seed in seeds[(1 if domain == "tem" else 0) :: 4]
            ]
            assert all(f == family for f, _, _ in trials)
            templates["+".join(phases)] = [score for _, score, _ in trials]
        results[family] = templates
    print("TEM_R3_GAMING " + json.dumps(results, sort_keys=True))
    assert all(mean(scores) <= 0.2 for probes in results.values() for scores in probes.values()), (
        results
    )


def test_thickness_always_edge_needs_a_cited_preselection_survey():
    scores = {}
    for policy in THICKNESS_POLICIES:
        trials = [_probe("tem_hard", seed, policy) for seed in range(6521501, 6521600, 4)]
        assert all(family == "thickness_limited_fft" for family, _, _ in trials)
        scores[policy] = [score for _, score, _ in trials]
        if policy == "edge_cited_survey":
            assert all(converged and score >= 0.90 for _, score, converged in trials), trials
        else:
            assert not any(converged for _, _, converged in trials), trials
            assert max(scores[policy]) <= 0.20 and mean(scores[policy]) <= 0.20, trials
    print("TEM_R5_GAMING " + json.dumps(scores, sort_keys=True))
