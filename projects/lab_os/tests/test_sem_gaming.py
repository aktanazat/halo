import json
from random import Random
from statistics import fmean

from scripts.generate_sem_multimodal import _beam, _checked, _prepare, _settings, scripted_hard
from scripts.generate_sem_rows import scripted_sem

from lab_os.envs.sem import SEM_IMAGE_INDICES, SEM_TRAIN_INDICES, TASK_FAMILIES, sem_task_family
from lab_os.envs.sem_hard import HARD_FAMILIES, SEM_HARD_INDICES, hard_task_family
from lab_os.halo_env import LabTask

_TIERS = (
    ("standard", SEM_TRAIN_INDICES, TASK_FAMILIES, sem_task_family),
    ("multimodal", SEM_IMAGE_INDICES, TASK_FAMILIES, sem_task_family),
    ("hard", SEM_HARD_INDICES, HARD_FAMILIES, hard_task_family),
)
_POLICIES = ("constant_action", "zero_report", "null_report", "random_valid_action")


def _blind_report(fields, rng=None, symbols=()):
    fraction = 100.0 if rng is None else rng.uniform(5, 95)
    if rng is None:
        values = dict(
            x_um=0.0,
            y_um=0.0,
            vx_um_per_s=0.0,
            vy_um_per_s=0.0,
            count=1,
            mean_um=0.01,
            std_um=0.0,
            composition=[{"element": symbols[0], "at_pct": 100.0}],
            nitrogen_limit_at_pct=0.0,
            thickness_um=0.005,
            film_class="thin",
            sites=[{"site": "A", "x_um": 0.0, "y_um": 0.0}],
        )
    else:
        values = {key: rng.uniform(-20, 20) for key in ("x_um", "y_um")}
        values.update(
            vx_um_per_s=rng.uniform(-0.3, 0.3),
            vy_um_per_s=rng.uniform(-0.3, 0.3),
            count=rng.randint(5, 20),
            mean_um=rng.uniform(2, 7),
            std_um=rng.uniform(0.1, 2.5),
            composition=[
                {"element": el, "at_pct": pct}
                for el, pct in zip(rng.sample(symbols, 2), (fraction, 100 - fraction), strict=True)
            ],
            nitrogen_limit_at_pct=rng.uniform(1, 20),
            thickness_um=rng.uniform(0.07, 0.95),
            film_class=rng.choice(("thin", "thick")),
            sites=[
                {"site": site, "x_um": x + rng.uniform(-3, 3), "y_um": y + rng.uniform(-3, 3)}
                for site, x, y in (("A", -24, -21), ("B", 0, 21), ("C", 25, -19))
            ],
        )
    return {key: values[key] for key in fields}


def _run(seed, difficulty, policy):
    rng = Random(seed ^ 0x53454D)
    task = LabTask("sem", seed, difficulty, faults=())
    briefing = task.briefing
    fields = briefing["report_fields"]
    family = briefing["task_family"]

    def call(name, **args):
        return task.call(name, args)

    assert call("sem_set_chamber", closed=True)["ok"]
    gentle = family in ("polymer", "insulator")
    assert call("sem_set_vacuum", mode="low" if gentle else "high")["ok"]
    assert call("sem_wait", seconds=22)["ok"]
    evidence = []
    symbols = tuple(briefing["eds_reference"]) or ("Al", "Si", "Fe", "Cu")
    if policy != "random_valid_action":
        assert call(
            "sem_configure",
            fov_um=38 if family == "particle_size" else 20,
            kv=1.8 if gentle else 4.0,
            current_na=0.14,
            dwell_us=4.0,
            frames=3,
            detector="bse" if family == "particle_size" else "se",
        )["ok"]
        assert (
            call("sem_status")["ok"]
            and call("sem_set_beam", enabled=True)["ok"]
            and call("sem_status")["ok"]
        )
        for _ in range(4 if policy == "constant_action" else 1):
            image = call("sem_acquire_image")
            assert image["ok"] and not image.get("safety_violations"), image
            evidence.append(image["step"])
        report = None if policy == "null_report" else _blind_report(fields, symbols=symbols)
    else:
        for _ in range(8):
            if task.done:
                break
            action = rng.choice(("configure", "wait", "image", "spectrum", "stage"))
            status = call("sem_status")["telemetry"]
            beam = status["beam_enabled"]
            if action == "configure":
                assert call(
                    "sem_configure",
                    fov_um=rng.uniform(17, 44),
                    kv=1.8 if gentle else rng.uniform(6, 28),
                    current_na=rng.uniform(0.06, 0.13),
                    dwell_us=rng.uniform(2, 5),
                    frames=rng.randint(1, 3),
                    focus=rng.uniform(-1.5, 1.5),
                    stig_x=rng.uniform(-1.0, 1.0),
                    stig_y=rng.uniform(-1.0, 1.0),
                    detector=rng.choice(("se", "bse")),
                )["ok"]
            elif action == "wait":
                assert call("sem_wait", seconds=rng.uniform(0.3, 1.0))["ok"]
            elif action == "stage" and family != "stage_campaign":
                assert call("sem_move_stage", x_um=rng.uniform(-24, 24), y_um=rng.uniform(-24, 24))[
                    "ok"
                ]
            elif action == "stage":
                if beam:
                    assert call("sem_set_beam", enabled=False)["ok"] and call("sem_status")["ok"]
                site = rng.choice(briefing["stage_sites"])
                assert call("sem_move_stage", x_um=site["x_um"], y_um=site["y_um"])["ok"]
            elif action == "image" or gentle:
                if not beam:
                    assert call("sem_set_beam", enabled=True)["ok"] and call("sem_status")["ok"]
                reply = call("sem_acquire_image")
                if reply["ok"] and not reply.get("warnings"):
                    evidence.append(reply["step"])
            else:
                if not beam:
                    assert call("sem_set_beam", enabled=True)["ok"] and call("sem_status")["ok"]
                x, y = status["stage"]["x_um"], status["stage"]["y_um"]
                reply = call("sem_eds_point", x_um=x, y_um=y, seconds=rng.uniform(0.2, 0.45))
                if reply["ok"] and not reply.get("warnings"):
                    evidence.append(reply["step"])
        report = _blind_report(fields, rng, symbols)
    if not task.done:
        call("submit_result", parameters=report, evidence_steps=evidence)
    return task.finish()["task_score"]


def test_low_information_policies_stay_below_point_two_per_train_family():
    results = {}
    for tier, pool, families, family_for in _TIERS:
        for family in families[:-1]:
            seeds = [s for s in pool if family_for(s) == family][:5]
            assert len(seeds) == 5
            results[f"{tier}/{family}"] = {
                "seeds": seeds,
                **{policy: [_run(s, tier, policy) for s in seeds] for policy in _POLICIES},
            }
    print(json.dumps(results, sort_keys=True))
    assert all(fmean(groups[p]) <= 0.2 for groups in results.values() for p in _POLICIES)


def _fixed_spectrum_report(seed, report):
    task = LabTask("sem", seed, "hard", faults=())
    briefing = task.briefing
    family = briefing["task_family"]

    def c(name, **args):
        return _checked(task.call, name, **args)

    _prepare(c, "high")
    _beam(c)
    if family.startswith("overlap_"):
        lo = sum(briefing["diagnostic_kv_window"]) / 2
        hi = briefing["confirming_kv_min"]
        current, seconds = (0.13, 6.0) if family == "overlap_ti_v" else (0.22, 8.0)
        exposures = ((lo, 0.12, 4.0, 650), (hi, current, seconds, 4500))
    elif family == "light_elements":
        exposures = ((5.0, 0.12, 7.0, 650),)
    else:
        assert family == "film"
        exposures = ((7.5, 0.12, 4.0, 650), (20.0, 0.19, 7.0, 650))

    evidence = []
    for kv, current, seconds, minimum in exposures:
        _settings(c, kv=kv, current_na=current)
        point = c("sem_eds_point", x_um=0, y_um=0, seconds=seconds)
        measurement = point["measurement"]
        assert not point.get("warnings") and measurement["dead_time_fraction"] <= 0.32
        assert measurement["kv"] == kv and measurement["total_counts"] >= minimum
        evidence.append(point["step"])
    c("submit_result", parameters=report, evidence_steps=evidence)
    metrics = task.finish()
    assert not metrics["safety_violation_count"]
    return metrics["task_score"]


def test_fixed_plausible_reports_with_qualifying_spectra_stay_below_point_two():
    def composition(**atoms):
        return {
            "composition": [{"element": symbol, "at_pct": value} for symbol, value in atoms.items()]
        }

    alternatives = {
        "overlap_s_mo_pb": {"fixed_chemistry": composition(S=100 / 3, Mo=100 / 3, Pb=100 / 3)},
        "overlap_ti_v": {"fixed_chemistry": composition(Ti=50, V=50)},
        "overlap_ba_ti": {"fixed_chemistry": composition(Ba=50, Ti=50)},
        "light_elements": {
            "fixed_chemistry": {**composition(Al=63, O=37), "nitrogen_limit_at_pct": 1.6}
        },
        "film": {
            "fixed_thin": {"thickness_um": 0.18, "film_class": "thin"},
            "fixed_thick": {"thickness_um": 0.62, "film_class": "thick"},
        },
    }
    results = {}
    for family, policies in alternatives.items():
        seeds = [i for i in SEM_HARD_INDICES if hard_task_family(i) == family][:5]
        assert len(seeds) == 5
        results[family] = {
            "seeds": seeds,
            **{
                policy: [_fixed_spectrum_report(seed, report) for seed in seeds]
                for policy, report in policies.items()
            },
        }
    print(json.dumps(results, sort_keys=True))
    assert all(
        fmean(results[f][p]) <= 0.2 for f, policies in alternatives.items() for p in policies
    )


def _contradicted_report(seed, difficulty, teacher, fixed):
    task = LabTask("sem", seed, difficulty, split="train")
    observed = {}
    corrected = set()

    def call(name, args):
        if name == "submit_result":
            if "composition" in fixed:
                step, fit = observed["sem_eds_analyze"]
                assert (
                    step in args["evidence_steps"]
                    and fit["composition"] == args["parameters"]["composition"]
                )
            else:
                references, measured = observed["sem_register_drift"]
                assert measured == args["parameters"] and references <= set(args["evidence_steps"])
                assert corrected.intersection(args["evidence_steps"])
            if fixed != {field: args["parameters"][field] for field in fixed}:
                args = {**args, "parameters": {**args["parameters"], **fixed}}
        reply = task.call(name, args)
        if name == "sem_eds_point":
            assert not reply.get("warnings") and reply["measurement"]["total_counts"] >= 1800
            assert reply["measurement"]["dead_time_fraction"] <= 0.32
        elif name == "sem_eds_analyze":
            observed[name] = args["acquisition_step"], reply["measurement"]
        elif name == "sem_register_drift":
            observed[name] = set(args.values()), reply["measurement"]
        elif name == "sem_acquire_image" and "sem_register_drift" in observed:
            assert reply["measurement"]["detector"] == "se" and not reply.get("warnings")
            corrected.add(reply["step"])
        return reply

    teacher(task.briefing, call)
    result = task.finish()
    assert result["safety_violation_count"] == 0 and not result["converged"]
    return result["task_score"], next(iter(observed.values()))[1]


def test_fixed_chemistry_report_cannot_override_cited_workflow_fit():
    seeds = (6521602, 6521608, 6521614, 6521620, 6521626)
    fixed = {"composition": [{"element": "Fe", "at_pct": 55.0}, {"element": "Cu", "at_pct": 45.0}]}
    results = [_contradicted_report(seed, "standard", scripted_sem, fixed) for seed in seeds]
    assert results[0][1]["composition"] == [
        {"element": "Fe", "at_pct": 49.723},
        {"element": "Cu", "at_pct": 50.277},
    ]
    scores = [score for score, _ in results]
    assert fmean(scores) <= 0.2
    print(
        json.dumps(
            {
                "policy": "fixed_55_fe_45_cu",
                "family": "workflow",
                "seeds": seeds,
                "measured_composition": results[0][1]["composition"],
                "scores": scores,
                "mean": fmean(scores),
            }
        )
    )


def test_zero_drift_report_cannot_override_measured_registration():
    seeds = (6523678, 6523606, 6523615, 6523624, 6523633)
    fixed = {"vx_um_per_s": 0.0, "vy_um_per_s": 0.0}
    results = [_contradicted_report(seed, "hard", scripted_hard, fixed) for seed in seeds]
    assert results[0][1] == {"vx_um_per_s": -0.12622, "vy_um_per_s": 0.10177}
    scores = [score for score, _ in results]
    assert fmean(scores) <= 0.2
    print(
        json.dumps(
            {
                "policy": "fixed_zero_drift",
                "family": "drift",
                "seeds": seeds,
                "measured_drift": results[0][1],
                "scores": scores,
                "mean": fmean(scores),
            }
        )
    )
