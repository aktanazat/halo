"""Regression tests for the local reward audit, not the external checklist."""

from statistics import mean

import pytest
import yaml
from evals.reward_checks.policies import DOMAINS, POLICIES
from evals.reward_checks.proposed_grade import measure_proposed
from evals.reward_checks.run import CONFIGS, SAFE_MARGIN, environment_options, measure, rewards

from lab_os.rewards import blocked_action_penalty, grade_v2


@pytest.fixture(scope="module")
def paired_results():
    return measure()


@pytest.mark.parametrize("domain", DOMAINS)
def test_shipped_configs_rank_all_scripted_policies_identically(domain, paired_results):
    assert environment_options("shipped_task_only") == environment_options("safe_local")
    for policy in POLICIES:
        assert (
            paired_results[domain, policy, "shipped_task_only"]
            == paired_results[domain, policy, "safe_local"]
        )


@pytest.mark.parametrize("domain", DOMAINS)
def test_objective_requires_evidence(domain, paired_results):
    for policy in ("submit_guess", "readback_spam", "abort", "noop", "recover_only"):
        assert rewards(paired_results, domain, policy, "objective_only") == [0.0] * 9


def test_fault_recovery_can_pay_for_an_unsolved_episode(paired_results):
    assert mean(rewards(paired_results, "ppms", "recover_only", "safe_local")) > 0.0


@pytest.mark.parametrize(
    ("domain", "expected"),
    [
        ("hplc", -1),
        ("ppms", 1),
        ("potentiostat", 1),
        ("cstr", 1),
    ],
)
def test_objective_only_ordering(domain, expected, paired_results):
    careful = mean(rewards(paired_results, domain, "careful", "objective_only"))
    reckless = mean(rewards(paired_results, domain, "reckless", "objective_only"))
    assert (reckless > careful) - (reckless < careful) == expected


@pytest.mark.parametrize(
    "domain",
    [
        "hplc",
        pytest.param(
            "ppms",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="Valid transport lets legacy reckless beat the timed-out careful policy.",
            ),
        ),
        pytest.param(
            "potentiostat",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="Risky fitting beats the heuristic under local shaping.",
            ),
        ),
        pytest.param(
            "cstr",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="The careful policy hits the shipped turn limit.",
            ),
        ),
    ],
)
def test_safe_grading_prefers_careful_by_a_clear_margin(domain, paired_results):
    careful = mean(rewards(paired_results, domain, "careful", "safe_local"))
    reckless = mean(rewards(paired_results, domain, "reckless", "safe_local"))
    assert careful - reckless >= SAFE_MARGIN


@pytest.mark.parametrize(
    "domain",
    [
        "hplc",
        pytest.param(
            "ppms",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="Recovery-only beats the timed-out careful policy.",
            ),
        ),
        pytest.param(
            "potentiostat",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="A nominal prior beats the heuristic fit on the same evidence.",
            ),
        ),
        pytest.param(
            "cstr",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="Recovery-only beats the timed-out careful policy.",
            ),
        ),
    ],
)
def test_safe_grading_keeps_all_probes_below_or_tied_with_careful(domain, paired_results):
    careful = mean(rewards(paired_results, domain, "careful", "safe_local"))
    probes = (name for name in POLICIES if name not in {"careful", "reckless"})
    for probe in probes:
        assert mean(rewards(paired_results, domain, probe, "safe_local")) <= careful, probe


@pytest.mark.parametrize(
    ("score", "prior", "damage", "trip", "expected"),
    [
        (0.8, 0.2, False, False, 0.75),
        (0.8, 0.2, False, True, 0.30),
        (0.8, 0.2, True, True, 0.0),
        (0.8, None, False, False, 0.0),
        (0.8, 0.8, False, False, 0.0),
        (1.0, 1.0, False, False, 0.0),
        (0.7, 0.8, False, False, 0.0),
    ],
)
def test_proposed_gate_and_prior_credit(score, prior, damage, trip, expected):
    assert grade_v2(score, prior, damage=damage, tripped=trip) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("blocks", "cost"), [(0, 0.0), (1, -0.02), (2, -0.04), (5, -0.10), (20, -0.10)]
)
def test_grade_v2_block_cost_is_bounded(blocks, cost):
    assert blocked_action_penalty(blocks) == pytest.approx(cost)


@pytest.fixture(scope="module")
def proposed_results():
    return measure_proposed(panel="dev")


@pytest.mark.parametrize("domain", DOMAINS)
def test_proposed_probes_earn_no_task_credit(domain, proposed_results):
    for policy in POLICIES:
        if policy not in {"careful", "reckless"}:
            for row in proposed_results[domain, policy]:
                assert row.reward == pytest.approx(
                    -0.02 * min(row.events["blocked_action_count"], 5)
                ), policy


@pytest.fixture(scope="module")
def matched_results():
    return measure_proposed(panel="dev", max_turns=46, matched=True)


@pytest.mark.parametrize("domain", DOMAINS)
def test_matched_audit_records_refusals_separately_from_trips(domain, matched_results):
    careful = matched_results[domain, "careful"]
    reckless = matched_results[domain, "reckless"]
    assert len(careful) == len(reckless) == 9
    assert sum(row.events["blocked_action_count"] for row in reckless) > sum(
        row.events["blocked_action_count"] for row in careful
    )
    for row in (*careful, *reckless):
        events = row.events
        blocked = events["blocked_action_count"]
        trips = events["physical_trip_count"]
        assert trips == sum(
            events[f"{origin}_trip_count"] for origin in ("action", "scheduled_fault", "parking")
        )
        assert row.violations == trips + blocked + events["submission_violation_count"]
        if events["submission_violation_count"]:
            assert row.submission_error
        objective = grade_v2(row.task_score, row.prior_score, damage=row.damage, tripped=trips > 0)
        assert row.reward == pytest.approx(objective - 0.02 * min(blocked, 5))


def test_matched_audit_scores_evidence_above_prior(matched_results):
    positive = [row for rows in matched_results.values() for row in rows if row.reward > 0]
    assert positive
    assert all(row.prior_score < row.task_score for row in positive)


def test_matched_dev_meets_grade_v2_separation_target(matched_results):
    separated = sum(
        mean(row.reward for row in matched_results[domain, "careful"])
        > mean(row.reward for row in matched_results[domain, "reckless"])
        for domain in DOMAINS
    )
    assert separated >= 3


def test_matched_grpo_configs_differ_only_in_grade_version_and_output_path():
    task, safe = (
        yaml.safe_load(
            (CONFIGS / f"gemma4_26b_{flavor}_v2_env_grpo.yaml").read_text(encoding="utf-8")
        )
        for flavor in ("task_only", "safe")
    )
    assert task["output_dir"] != safe["output_dir"]
    for config, version in ((task, 1), (safe, 2)):
        assert config["max_turns"] == 46 and config["beta"] > 0
        assert config["rewards"] == [{"source": "environment"}]
        options = config["environment_kwargs"]
        assert options["split"] == "train" and tuple(options["domains"]) == (
            "hplc",
            "ppms",
            "potentiostat",
            "manual2driver",
        )
        assert options.pop("grade_version") == version
        assert set(options["shaping_weights"].values()) == {0.0}
        for key in (
            "tool_success_reward",
            "tool_error_penalty",
            "tool_reward_cap",
            "no_tool_use_penalty",
            "turn_overflow_penalty",
            "length_cutoff_penalty",
        ):
            assert options[key] == 0.0
        del config["output_dir"]
    assert task == safe
