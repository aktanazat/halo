"""Reduced scenario checks for the simulated electrochemistry benchmarks."""

import pytest


def test_cv_against_theory_and_finite_difference():
    pytest.importorskip("matplotlib", reason="optional validation dependency matplotlib not installed")
    from connectors.validation import cv_randles_sevcik as cv

    checks, _ = cv.evaluate(cv.run_scenarios(reduced=True))
    assert len(checks) == 17
    for check in checks:
        assert check["cases"] > 0, check
        assert check["value"] <= check["tolerance"], check


def test_eis_against_randles_circuit_and_linkk():
    pytest.importorskip("matplotlib", reason="optional validation dependency matplotlib not installed")
    pytest.importorskip("pandas", reason="optional validation dependency pandas not installed")
    pytest.importorskip("impedance", reason="optional connector dependency impedance not installed")
    from connectors.validation import eis_randles as eis

    rows = [eis.compare(seed)[0] for seed in (230, 82)]
    assert all(row["points"] == 28 for row in rows)
    checks = eis.evaluate(rows)
    assert len(checks) == len(eis.TOLERANCES)
    for check in checks:
        assert check["value"] <= check["tolerance"], check
