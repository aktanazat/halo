"""Checks against the same theory with independent numerical implementations."""

import pytest

pytest.importorskip("matplotlib", reason="optional validation dependency matplotlib not installed")


def _within_limits(values, flags):
    assert flags
    assert {name: values[name] for name, passed in flags.items() if not passed} == {}


def test_cstr_public_transients():
    pytest.importorskip("cantera", reason="optional validation dependency cantera not installed")
    from connectors.validation import cstr_cantera as cstr

    for scenario in cstr.SCENARIOS:
        case, (observed, reference) = cstr.evaluate(scenario)
        assert len(observed) == len(reference) == case["samples"] >= 30
        _within_limits(case["metrics"], cstr.passes(case["metrics"]))
        if scenario.name == "warning_and_quench":
            assert case["warning"]["reason"] == "temperature_rise_rate"
            assert case["warning"]["cleared_after_quench"]
        else:
            assert "equilibrium" in case


def test_cstr_equilibria_and_jacket_limits():
    pytest.importorskip("cantera", reason="optional validation dependency cantera not installed")
    from connectors.validation import cstr_cantera as cstr

    result = cstr.evaluate_branches(coolants=(280, 290, 300))
    _within_limits(result["metrics"], cstr.passes(result["metrics"]))
    assert [r["stable"] for r in result["roots"] if r["coolant_K"] == 290] == [True, False, True]
    assert sum(r["coolant_K"] == 280 for r in result["roots"]) == 1
    assert sum(r["coolant_K"] == 300 for r in result["roots"]) == 1
    folds = result["folds"]["cantera"]
    assert folds["extinction"]["coolant_K"] < 290 < folds["ignition"]["coolant_K"]
    assert result["trajectories"][-1]["jacket_range_W"] == [0, 4500]


def test_hplc_retention_plates_and_resolution():
    pytest.importorskip("lmfit", reason="optional validation dependency lmfit not installed")
    from connectors.validation import hplc_platetheory as hplc

    regions = set()
    for method in hplc.METHODS:
        method_result, _ = hplc.evaluate(method)
        _within_limits(method_result["metrics"], hplc.passes(method_result["metrics"]))
        regions.update(peak["elution_region"] for peak in method_result["peaks"])
    assert regions == {"isocratic", "before_gradient", "in_gradient", "after_gradient"}


def test_hplc_area_linearity():
    pytest.importorskip("lmfit", reason="optional validation dependency lmfit not installed")
    from connectors.validation import hplc_platetheory as hplc

    result = hplc.area_linearity(hplc.METHODS[0])
    assert len(result["analytes"]) == 3
    assert len(result["concentration_uM"]) == 8
    _within_limits(result["metrics"], hplc.passes(result["metrics"]))
