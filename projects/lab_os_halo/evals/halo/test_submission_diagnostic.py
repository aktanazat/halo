from types import SimpleNamespace

from submission_diagnostic import TerminalSubmissionDiagnostic, normalize_submission_payload


def test_alternate_grade_never_changes_raw_dispatch_or_instrument():
    def submit(instrument, payload):
        value = payload["parameters"]["T_c_K"]
        instrument.events.append(value)
        if isinstance(value, float):
            return SimpleNamespace(details={}, task_score=0.75)
        return SimpleNamespace(details={"submission_rule_id": "fabricated_unmeasured_data"}, task_score=0)

    instrument = SimpleNamespace(events=[])
    payload = {"parameters": {"T_c_K": "43.514"}, "evidence_steps": [2]}
    diagnostic = TerminalSubmissionDiagnostic(submit)
    diagnostic.briefing = {"parameter_keys": ["T_c_K"]}
    assert diagnostic.capture(instrument, payload).task_score == 0
    assert instrument.events == ["43.514"]
    assert payload["parameters"]["T_c_K"] == "43.514"
    assert diagnostic.report() == {
        "submission_violation_count": 1,
        "quoted_numeric_field_count": 1,
        "raw_quoted_float_violation_count": 1,
        "normalized_task_score": 0.75,
    }


def test_only_declared_finite_fit_numbers_are_converted():
    payload = {"parameters": {"T_c_K": "43.514", "B_c0_T": "1e2", "alpha": True, "junk": "7", "d": "1e999"}}
    normalized, count = normalize_submission_payload(payload, {
        "parameter_keys": ["T_c_K", "alpha", "d"], "optional_parameter_keys": ["B_c0_T"],
    })
    assert count == 2
    assert normalized["parameters"] == {"T_c_K": 43.514, "B_c0_T": 100.0, "alpha": True, "junk": "7", "d": "1e999"}
    assert payload["parameters"]["T_c_K"] == "43.514"


def test_nested_fit_rows_preserve_unknown_and_invalid_values():
    payload = {"parameters": {"analytes": [{"k_w": "1.23", "S": " 2.1", "unrelated": "1"}, {"k_w": "NaN", "S": 2.1}]}}
    normalized, count = normalize_submission_payload(payload, {"parameter_keys": {"analytes": ["k_w", "S"]}})
    assert count == 1
    assert normalized["parameters"]["analytes"] == [{"k_w": 1.23, "S": " 2.1", "unrelated": "1"}, {"k_w": "NaN", "S": 2.1}]
    assert payload["parameters"]["analytes"][0]["k_w"] == "1.23"
