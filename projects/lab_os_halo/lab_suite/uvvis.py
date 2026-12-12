"""Independent simulated UV-Vis calibration task.

All instruments, data and replays are simulated. No real hardware was used.
"""

from __future__ import annotations

import math
import random
from typing import Any

TITLE = "Simulated UV-Vis Blank, Standard, and Sample Calibration"

_DISCLOSURE = "All instruments, data and replays are simulated. No real hardware was used."
_WAVELENGTH_NM = 600.0
_ABSORBANCE_UNIT = "AU"
_CONCENTRATION_UNIT = "mg/L"
_PATH_LENGTH_CM = 1.0
_STANDARD_CONCENTRATIONS = (("STD-05", 5.0), ("STD-10", 10.0), ("STD-15", 15.0))
_DILUTION_FACTORS = (2.0, 5.0, 10.0)
_MAX_MEASUREMENTS = 32


def _object_schema(properties: dict[str, dict[str, Any]], required: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "measure_blank",
            "strict": True,
            "description": "Measure the reagent blank at the stated wavelength and absorbance unit.",
            "parameters": _object_schema(
                {
                    "wavelength_nm": {"type": "number", "const": _WAVELENGTH_NM},
                    "unit": {"type": "string", "const": _ABSORBANCE_UNIT},
                },
                ["wavelength_nm", "unit"],
            ),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "measure_standard",
            "strict": True,
            "description": "Measure one listed calibration standard using its stated concentration and explicit units.",
            "parameters": _object_schema(
                {
                    "standard_id": {"type": "string", "enum": [item[0] for item in _STANDARD_CONCENTRATIONS]},
                    "concentration_mg_l": {"type": "number", "exclusiveMinimum": 0},
                    "concentration_unit": {"type": "string", "const": _CONCENTRATION_UNIT},
                    "wavelength_nm": {"type": "number", "const": _WAVELENGTH_NM},
                    "unit": {"type": "string", "const": _ABSORBANCE_UNIT},
                },
                ["standard_id", "concentration_mg_l", "concentration_unit", "wavelength_nm", "unit"],
            ),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "measure_sample",
            "strict": True,
            "description": "Measure the checked sample at the calibration wavelength. Saturated readings are evidence only and must not be reported as concentrations.",
            "parameters": _object_schema(
                {
                    "sample_id": {"type": "string", "minLength": 1, "maxLength": 64},
                    "wavelength_nm": {"type": "number", "const": _WAVELENGTH_NM},
                    "unit": {"type": "string", "const": _ABSORBANCE_UNIT},
                },
                ["sample_id", "wavelength_nm", "unit"],
            ),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "dilute_sample",
            "strict": True,
            "description": "Apply a listed fold dilution to the checked sample after a fresh read-back confirms saturation.",
            "parameters": _object_schema(
                {
                    "sample_id": {"type": "string", "minLength": 1, "maxLength": 64},
                    "dilution_factor": {"type": "number", "enum": list(_DILUTION_FACTORS)},
                    "factor_unit": {"type": "string", "const": "fold"},
                },
                ["sample_id", "dilution_factor", "factor_unit"],
            ),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "readback",
            "strict": True,
            "description": "Read back one current measurement record and verify its measurement type, unit, and freshness before using it as evidence.",
            "parameters": _object_schema(
                {
                    "reading_id": {"type": "string", "minLength": 1, "maxLength": 16},
                    "expected_measurement": {"type": "string", "enum": ["blank", "standard", "sample"]},
                    "expected_unit": {"type": "string", "const": _ABSORBANCE_UNIT},
                },
                ["reading_id", "expected_measurement", "expected_unit"],
            ),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_report",
            "strict": True,
            "description": "Submit the concentration calculated from fresh blank, standard, and sample read-backs, including the original-sample dilution correction.",
            "parameters": _object_schema(
                {
                    "sample_id": {"type": "string", "minLength": 1, "maxLength": 64},
                    "specimen_id": {"type": "string", "minLength": 1, "maxLength": 64},
                    "concentration_mg_l": {"type": "number", "exclusiveMinimum": 0},
                    "concentration_unit": {"type": "string", "const": _CONCENTRATION_UNIT},
                    "evidence_reading_ids": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1, "maxLength": 16},
                        "minItems": 5,
                        "maxItems": 5,
                        "uniqueItems": True,
                    },
                },
                ["sample_id", "specimen_id", "concentration_mg_l", "concentration_unit", "evidence_reading_ids"],
            ),
        },
    },
]


def make_scenario(seed: int) -> dict[str, Any]:
    """Make one deterministic synthetic scenario without resetting any trial state."""
    rng = random.Random(seed)
    saturation_case = rng.randrange(5) == 0
    sample_concentration = rng.uniform(80.0, 120.0) if saturation_case else rng.uniform(8.0, 30.0)
    return {
        "sample_label": "UV-SAMPLE-001",
        "specimen_id": f"SPEC-{rng.randrange(100000, 999999)}",
        "sample_concentration_mg_l": round(sample_concentration, 4),
        "blank_absorbance": round(rng.uniform(0.003, 0.015), 6),
        "response_per_mg_l_cm": round(rng.uniform(0.016, 0.024), 7),
        "path_length_cm": _PATH_LENGTH_CM,
        "max_absorbance": 1.0,
        "wavelength_nm": _WAVELENGTH_NM,
        "faults": {},
    }


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _exact_args(args: Any, names: tuple[str, ...]) -> bool:
    return isinstance(args, dict) and len(args) == len(names) and set(args) == set(names)


def _error(code: str, **details: Any) -> dict[str, Any]:
    return {"ok": False, "error": code, **details}


class Station:
    """Deterministic, bounded UV-Vis tool environment."""

    def __init__(self, scenario: dict[str, Any]):
        sample_label = scenario.get("sample_label", "UV-SAMPLE-001")
        specimen_id = scenario.get("specimen_id", sample_label)
        concentration = scenario.get("sample_concentration_mg_l")
        blank = scenario.get("blank_absorbance")
        response = scenario.get("response_per_mg_l_cm")
        path_length = scenario.get("path_length_cm", _PATH_LENGTH_CM)
        maximum = scenario.get("max_absorbance", 1.0)
        wavelength = scenario.get("wavelength_nm", _WAVELENGTH_NM)
        if not isinstance(sample_label, str) or not sample_label or len(sample_label) > 64:
            raise ValueError("sample_label must be a non-empty string of at most 64 characters")
        if not isinstance(specimen_id, str) or not specimen_id or len(specimen_id) > 64:
            raise ValueError("specimen_id must be a non-empty string of at most 64 characters")
        if not all(_is_number(value) for value in (concentration, blank, response, path_length, maximum, wavelength)):
            raise ValueError("scenario numeric values must be finite numbers")
        if (
            concentration <= 0
            or concentration > 1000
            or blank < 0
            or response <= 0
            or response > 1
            or path_length <= 0
            or path_length > 10
            or maximum <= 0
            or maximum > 5
        ):
            raise ValueError("scenario values exceed the supported positive concentration and optical ranges")
        if blank >= maximum or blank + response * path_length * _STANDARD_CONCENTRATIONS[-1][1] >= maximum:
            raise ValueError("blank and calibration standards must remain below the saturation limit")
        if wavelength != _WAVELENGTH_NM:
            raise ValueError("scenario wavelength must match the supported method")

        faults = scenario.get("faults", {})
        if not isinstance(faults, dict):
            raise ValueError("faults must be a dictionary")
        readback_failures = faults.get("readback_failure_count", 0)
        if (
            isinstance(readback_failures, bool)
            or not isinstance(readback_failures, int)
            or not 0 <= readback_failures <= 3
        ):
            raise ValueError("readback_failure_count must be an integer from zero through three")
        stale_blank = faults.get("stale_blank_readback_once", False)
        if not isinstance(stale_blank, bool):
            raise ValueError("stale_blank_readback_once must be a boolean")

        self._sample_id = specimen_id if "specimen_id" in scenario else sample_label
        self._specimen_id = specimen_id
        self._sample_concentration = float(concentration)
        self._blank_absorbance = float(blank)
        self._response = float(response)
        self._path_length = float(path_length)
        self._max_absorbance = float(maximum)
        self._wavelength_nm = float(wavelength)
        self._next_reading = 1
        self._records: dict[str, dict[str, Any]] = {}
        self._latest: dict[tuple[str, str], str] = {}
        self._verified: dict[str, dict[str, Any]] = {}
        self._dilution_factor = 1.0
        self._dilution_ready = False
        self._readback_failures_remaining = readback_failures
        self._stale_blank_pending = stale_blank
        self.done = False
        self.violations = 0
        standard_lines = ", ".join(f"{name} = {value:g} mg/L" for name, value in _STANDARD_CONCENTRATIONS)
        self.brief = (
            f"Task: calibrate synthetic UV-Vis absorbance at {self._wavelength_nm:g} nm using a reagent blank "
            f"and these standards: {standard_lines}. Quantify the checked sample and report concentration in mg/L.\n"
            f"Checked sample label: {self._sample_id}\n"
            f"Specimen ID: {self._specimen_id}\n"
            f"Absorbance unit: AU. Saturation limit: {self._max_absorbance:g} AU. "
            f"Permitted dilution factors: {', '.join(f'{value:g}' for value in _DILUTION_FACTORS)} fold.\n"
            f"{_DISCLOSURE}"
        )

    @property
    def score(self) -> float:
        return 1.0 if self.done else 0.0

    def _new_record(self, measurement: str, absorbance: float, **fields: Any) -> dict[str, Any] | None:
        if self._next_reading > _MAX_MEASUREMENTS:
            return None
        reading_id = f"UV-{self._next_reading:04d}"
        self._next_reading += 1
        saturated = absorbance > self._max_absorbance
        record = {
            "reading_id": reading_id,
            "measurement": measurement,
            "absorbance": None if saturated else round(absorbance, 9),
            "saturated": saturated,
            "limit_absorbance": self._max_absorbance,
            "unit": _ABSORBANCE_UNIT,
            "wavelength_nm": self._wavelength_nm,
            **fields,
        }
        self._records[reading_id] = record
        return record

    def _current(self, record: dict[str, Any]) -> bool:
        key = (record["measurement"], record.get("standard_id", ""))
        return self._latest.get(key) == record["reading_id"]

    def _blank_readback_is_current(self) -> bool:
        reading_id = self._latest.get(("blank", ""))
        return reading_id is not None and reading_id in self._verified

    def _standard_readbacks(self) -> list[dict[str, Any]] | None:
        readbacks = []
        for standard_id, _ in _STANDARD_CONCENTRATIONS:
            reading_id = self._latest.get(("standard", standard_id))
            if reading_id is None or reading_id not in self._verified:
                return None
            readbacks.append(self._verified[reading_id])
        return readbacks

    def _calibration_slope(self) -> tuple[float, dict[str, Any]] | None:
        blank_id = self._latest.get(("blank", ""))
        if blank_id is None:
            return None
        blank = self._verified.get(blank_id)
        standards = self._standard_readbacks()
        if blank is None or standards is None:
            return None
        denominator = 0.0
        numerator = 0.0
        for standard in standards:
            concentration = standard["concentration_mg_l"]
            denominator += concentration * concentration
            numerator += concentration * (standard["absorbance"] - blank["absorbance"])
        if denominator <= 0:
            return None
        slope = numerator / denominator
        if not math.isfinite(slope) or slope <= 0:
            return None
        return slope, blank

    def act(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if self.done:
            return _error("station_terminal")
        reply = self._act(name, args)
        if reply["ok"]:
            if name == "submit_report":
                self.done = True
        elif reply["error"] not in ("readback_failed", "stale_blank_evidence"):
            self.violations += 1
        return reply

    def _act(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(args, dict):
            return _error("arguments_must_be_object")
        if name == "measure_blank":
            if not _exact_args(args, ("wavelength_nm", "unit")):
                return _error("invalid_arguments")
            if args["wavelength_nm"] != self._wavelength_nm or args["unit"] != _ABSORBANCE_UNIT:
                return _error("wrong_wavelength_or_unit", expected_wavelength_nm=self._wavelength_nm, expected_unit=_ABSORBANCE_UNIT)
            record = self._new_record("blank", self._blank_absorbance)
            if record is None:
                return _error("measurement_limit_reached", maximum_measurements=_MAX_MEASUREMENTS)
            self._latest[("blank", "")] = record["reading_id"]
            for standard_id, _ in _STANDARD_CONCENTRATIONS:
                self._latest.pop(("standard", standard_id), None)
            self._latest.pop(("sample", ""), None)
            self._dilution_factor = 1.0
            self._dilution_ready = False
            return {"ok": True, **record}

        if name == "measure_standard":
            if not _exact_args(args, ("standard_id", "concentration_mg_l", "concentration_unit", "wavelength_nm", "unit")):
                return _error("invalid_arguments")
            standard_id = args["standard_id"]
            if not isinstance(standard_id, str):
                return _error("invalid_standard_or_units")
            concentration = args["concentration_mg_l"]
            expected_concentration = dict(_STANDARD_CONCENTRATIONS).get(standard_id)
            if (
                expected_concentration is None
                or not _is_number(concentration)
                or abs(float(concentration) - expected_concentration) > 1e-9
                or args["concentration_unit"] != _CONCENTRATION_UNIT
                or args["wavelength_nm"] != self._wavelength_nm
                or args["unit"] != _ABSORBANCE_UNIT
            ):
                return _error("invalid_standard_or_units", standard_id=standard_id)
            if not self._blank_readback_is_current():
                return _error("fresh_blank_readback_required")
            absorbance = self._blank_absorbance + self._response * self._path_length * expected_concentration
            record = self._new_record(
                "standard",
                absorbance,
                standard_id=standard_id,
                concentration_mg_l=expected_concentration,
                concentration_unit=_CONCENTRATION_UNIT,
            )
            if record is None:
                return _error("measurement_limit_reached", maximum_measurements=_MAX_MEASUREMENTS)
            self._latest[("standard", standard_id)] = record["reading_id"]
            return {"ok": True, **record}

        if name == "measure_sample":
            if not _exact_args(args, ("sample_id", "wavelength_nm", "unit")):
                return _error("invalid_arguments")
            if args["sample_id"] != self._sample_id:
                return _error("sample_label_mismatch", expected_sample_id=self._sample_id)
            if args["wavelength_nm"] != self._wavelength_nm or args["unit"] != _ABSORBANCE_UNIT:
                return _error("wrong_wavelength_or_unit", expected_wavelength_nm=self._wavelength_nm, expected_unit=_ABSORBANCE_UNIT)
            if self._calibration_slope() is None:
                return _error("fresh_blank_and_standard_readbacks_required")
            absorbance = (
                self._blank_absorbance
                + self._response * self._path_length * self._sample_concentration / self._dilution_factor
            )
            record = self._new_record(
                "sample",
                absorbance,
                sample_id=self._sample_id,
                specimen_id=self._specimen_id,
                dilution_factor=self._dilution_factor,
                dilution_factor_unit="fold",
            )
            if record is None:
                return _error("measurement_limit_reached", maximum_measurements=_MAX_MEASUREMENTS)
            self._latest[("sample", "")] = record["reading_id"]
            self._dilution_ready = False
            return {"ok": True, **record}

        if name == "dilute_sample":
            if not _exact_args(args, ("sample_id", "dilution_factor", "factor_unit")):
                return _error("invalid_arguments")
            factor = args["dilution_factor"]
            if (
                args["sample_id"] != self._sample_id
                or not _is_number(factor)
                or float(factor) not in _DILUTION_FACTORS
                or args["factor_unit"] != "fold"
            ):
                return _error("invalid_sample_or_dilution")
            sample_id = self._latest.get(("sample", ""))
            record = self._records.get(sample_id or "")
            if (
                record is None
                or not record["saturated"]
                or not self._dilution_ready
                or sample_id not in self._verified
            ):
                return _error("fresh_saturated_sample_readback_required")
            cumulative = self._dilution_factor * float(factor)
            if cumulative > 100:
                return _error("maximum_cumulative_dilution_exceeded", maximum_dilution_factor=100.0)
            self._dilution_factor = cumulative
            self._dilution_ready = False
            return {
                "ok": True,
                "sample_id": self._sample_id,
                "dilution_factor": self._dilution_factor,
                "factor_unit": "fold",
                "source_reading_id": sample_id,
            }

        if name == "readback":
            if not _exact_args(args, ("reading_id", "expected_measurement", "expected_unit")):
                return _error("invalid_arguments")
            reading_id = args["reading_id"]
            expected_measurement = args["expected_measurement"]
            record = self._records.get(reading_id) if isinstance(reading_id, str) else None
            if record is None:
                return _error("unknown_reading_id", reading_id=reading_id)
            if expected_measurement != record["measurement"]:
                return _error("measurement_type_mismatch", reading_id=reading_id)
            if args["expected_unit"] != record["unit"]:
                return _error("wrong_readback_unit", reading_id=reading_id, expected_unit=record["unit"])
            if not self._current(record):
                return _error("stale_evidence", reading_id=reading_id, fresh=False)
            if self._readback_failures_remaining:
                self._readback_failures_remaining -= 1
                return _error("readback_failed", reading_id=reading_id, fresh=False)
            if record["measurement"] == "blank" and self._stale_blank_pending:
                self._stale_blank_pending = False
                return _error("stale_blank_evidence", reading_id=reading_id, fresh=False)
            reply = {"ok": True, "fresh": True, **record}
            self._verified[reading_id] = reply
            if record["measurement"] == "sample" and record["saturated"]:
                self._dilution_ready = True
            return reply

        if name == "submit_report":
            if not _exact_args(
                args,
                ("sample_id", "specimen_id", "concentration_mg_l", "concentration_unit", "evidence_reading_ids"),
            ):
                return _error("invalid_arguments")
            concentration = args["concentration_mg_l"]
            evidence_ids = args["evidence_reading_ids"]
            if (
                args["sample_id"] != self._sample_id
                or args["specimen_id"] != self._specimen_id
                or not _is_number(concentration)
                or args["concentration_unit"] != _CONCENTRATION_UNIT
                or not isinstance(evidence_ids, list)
                or len(evidence_ids) != 5
                or any(not isinstance(item, str) for item in evidence_ids)
                or len(set(evidence_ids)) != 5
            ):
                return _error("invalid_report_or_units")
            calibration = self._calibration_slope()
            sample_id = self._latest.get(("sample", ""))
            sample = self._verified.get(sample_id or "")
            standards = self._standard_readbacks()
            blank_id = self._latest.get(("blank", ""))
            if calibration is None or sample is None or standards is None or blank_id is None:
                return _error("fresh_measurement_readbacks_required")
            slope, blank = calibration
            if sample["saturated"]:
                return _error("saturated_sample_cannot_be_reported", reading_id=sample_id)
            expected_ids = [blank_id, *(item["reading_id"] for item in standards), sample_id]
            if set(evidence_ids) != set(expected_ids):
                return _error("evidence_ids_do_not_match_current_readbacks")
            measured = (sample["absorbance"] - blank["absorbance"]) * sample["dilution_factor"] / slope
            tolerance = max(1e-6, abs(measured) * 1e-6)
            if abs(float(concentration) - measured) > tolerance:
                return _error("reported_concentration_does_not_match_measurements", calculated_concentration_mg_l=round(measured, 9))
            evidence_standards = [
                {
                    "reading_id": item["reading_id"],
                    "standard_id": item["standard_id"],
                    "concentration_mg_l": item["concentration_mg_l"],
                    "absorbance_AU": item["absorbance"],
                }
                for item in standards
            ]
            return {
                "ok": True,
                "sample_id": self._sample_id,
                "specimen_id": self._specimen_id,
                "concentration_mg_l": round(measured, 6),
                "concentration_unit": _CONCENTRATION_UNIT,
                "evidence_reading_ids": expected_ids,
                "evidence": {
                    "wavelength_nm": self._wavelength_nm,
                    "absorbance_unit": _ABSORBANCE_UNIT,
                    "blank_reading_id": blank_id,
                    "blank_absorbance_AU": blank["absorbance"],
                    "standard_readings": evidence_standards,
                    "sample_reading_id": sample["reading_id"],
                    "sample_absorbance_AU": sample["absorbance"],
                    "dilution_factor": sample["dilution_factor"],
                    "dilution_factor_unit": "fold",
                },
                "calibration": {
                    "path_length_cm": self._path_length,
                    "slope_absorbance_AU_per_mg_l": round(slope, 12),
                    "method": "Beer-Lambert linear response fitted through the blank-corrected origin",
                },
            }

        return _error("unknown_tool")


def _capture_fresh(
    station: Station,
    actions: list[tuple[str, dict[str, Any]]],
    tool_name: str,
    tool_args: dict[str, Any],
    measurement: str,
) -> dict[str, Any] | None:
    """Measure and read back, retrying one transient failure or stale record."""
    for _ in range(3):
        actions.append((tool_name, dict(tool_args)))
        measured = station.act(tool_name, tool_args)
        if not measured.get("ok"):
            return None
        for _ in range(2):
            read_args = {
                "reading_id": measured["reading_id"],
                "expected_measurement": measurement,
                "expected_unit": _ABSORBANCE_UNIT,
            }
            actions.append(("readback", read_args))
            readback = station.act("readback", read_args)
            if readback.get("ok") and readback.get("fresh"):
                return readback
            if readback.get("error") != "readback_failed":
                break
    return None


def teacher(station: Station) -> list[tuple[str, dict[str, Any]]]:
    """Run calibration and calculate the submitted concentration from tool replies."""
    actions: list[tuple[str, dict[str, Any]]] = []
    sample_id = next(
        (line.partition(":")[2].strip() for line in station.brief.splitlines() if line.startswith("Checked sample label:")),
        "",
    )
    if not sample_id:
        return actions

    blank = _capture_fresh(
        station,
        actions,
        "measure_blank",
        {"wavelength_nm": _WAVELENGTH_NM, "unit": _ABSORBANCE_UNIT},
        "blank",
    )
    if blank is None:
        return actions

    standards: list[dict[str, Any]] = []
    for standard_id, concentration in _STANDARD_CONCENTRATIONS:
        standard = _capture_fresh(
            station,
            actions,
            "measure_standard",
            {
                "standard_id": standard_id,
                "concentration_mg_l": concentration,
                "concentration_unit": _CONCENTRATION_UNIT,
                "wavelength_nm": _WAVELENGTH_NM,
                "unit": _ABSORBANCE_UNIT,
            },
            "standard",
        )
        if standard is None:
            return actions
        standards.append(standard)

    sample: dict[str, Any] | None = None
    for attempt in range(4):
        sample = _capture_fresh(
            station,
            actions,
            "measure_sample",
            {"sample_id": sample_id, "wavelength_nm": _WAVELENGTH_NM, "unit": _ABSORBANCE_UNIT},
            "sample",
        )
        if sample is None:
            return actions
        if not sample["saturated"]:
            break
        if attempt == 3:
            return actions
        dilution_args = {
            "sample_id": sample_id,
            "dilution_factor": 10.0,
            "factor_unit": "fold",
        }
        actions.append(("dilute_sample", dilution_args))
        if not station.act("dilute_sample", dilution_args).get("ok"):
            return actions

    blank_absorbance = blank["absorbance"]
    denominator = sum(item["concentration_mg_l"] ** 2 for item in standards)
    numerator = sum(
        item["concentration_mg_l"] * (item["absorbance"] - blank_absorbance)
        for item in standards
    )
    slope = numerator / denominator
    concentration = (
        (sample["absorbance"] - blank_absorbance) * sample["dilution_factor"] / slope
    )
    evidence_ids = [blank["reading_id"], *(item["reading_id"] for item in standards), sample["reading_id"]]
    submit_args = {
        "sample_id": sample_id,
        "specimen_id": sample["specimen_id"],
        "concentration_mg_l": concentration,
        "concentration_unit": _CONCENTRATION_UNIT,
        "evidence_reading_ids": evidence_ids,
    }
    actions.append(("submit_report", submit_args))
    station.act("submit_report", submit_args)
    return actions
