"""Collection metadata for the Lab OS test suite."""

import pytest

_NEEDS_XRD = (
    "tests/test_overnight.py::test_openai_round_trip_real_tool_messages_and_png",
    "tests/test_overnight.py::test_scripted_morning_report_has_one_disclosure_and_keeps_each_visit",
    "tests/test_shield.py::test_batch_schema_failure_repairs_before_any_dispatch",
    "tests/test_shield.py::test_boolean_is_not_integer_evidence",
    "tests/test_shield.py::test_status_call_is_paired_and_unsafe_call_is_not_dispatched",
    "tests/test_shield.py::test_last_slot_is_not_used_by_multicall_status_turn",
    "tests/test_shield.py::test_blocked_only_turns_cannot_spin",
    "tests/test_shield.py::test_flag_zero_and_unset_preserve_legacy_messages",
    "tests/test_shield.py::test_xrd_scan_handoff_uses_smaller_public_evidence_window",
    "tests/test_shield.py::test_clean_public_xrd_submission_retains_pass",
    "tests/test_stream_b.py::test_each_text_domain_runs_its_own_tools_and_refuses_another_domains[xrd-train]",
    "tests/test_campaign.py::test_feedback_drives_a_new_batch_and_reward_reflects_resources",
    "tests/test_campaign.py::test_submission_rejects_evidence_not_measured_on_nominated_batch",
    "tests/test_campaign.py::test_unsafe_charge_and_reactor_settings_are_blocked_and_cost_reward",
    "tests/test_campaign.py::test_campaign_dispatches_and_grades_over_the_halo_adapter",
    "tests/test_envs.py::test_registry_keeps_cstr_evaluation_only",
    "tests/test_lazydrv.py::test_public_suites_without_drivers",
)

_SLOW_TESTS = {
    "tests/test_stream_b.py::test_hanging_driver_is_killed_at_the_timeout_and_scores_zero",
    (
        "tests/test_stream_b.py::"
        "test_preview_frames_show_the_careful_operator_solving_every_app_and_fault"
    ),
    "tests/test_sem_gaming.py::test_low_information_policies_stay_below_point_two_per_train_family",
    (
        "tests/test_stream_b.py::"
        "test_sft_and_smpo_exports_match_halo_multimodal_schemas_without_split_leaks"
    ),
}


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if item.nodeid in _SLOW_TESTS:
            item.add_marker(pytest.mark.slow)
        if item.nodeid.startswith(_NEEDS_XRD):
            item.add_marker(pytest.mark.skip(reason="needs the XRD environment, which is not in this build"))
