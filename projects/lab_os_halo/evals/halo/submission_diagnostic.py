"""Regrade quoted fit numbers on copied state, without changing judge dispatch."""

import math
import re
from copy import deepcopy

_NUMBER_STRING = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\Z")


def normalize_submission_payload(payload, briefing):
    """Return (payload, converted count) for declared, finite fit numbers only."""
    if not isinstance(payload, dict) or not isinstance(payload.get("parameters"), dict):
        return payload, 0
    keys = briefing.get("parameter_keys")
    optional = briefing.get("optional_parameter_keys", [])
    params = payload["parameters"]

    def convert(row, fields):
        if not isinstance(row, dict):
            return row, 0
        changed = {}
        for key in row.keys() & fields:
            value = row[key]
            if isinstance(value, str) and _NUMBER_STRING.fullmatch(value):
                number = float(value)
                if math.isfinite(number):
                    changed[key] = number
        return ({**row, **changed}, len(changed)) if changed else (row, 0)

    if isinstance(keys, list) and isinstance(optional, list):
        normalized, count = convert(params, set(keys + optional))
    elif isinstance(keys, dict) and set(keys) == {"analytes"} and isinstance(keys["analytes"], list):
        rows = params.get("analytes")
        if not isinstance(rows, list):
            return payload, 0
        fields = set(keys["analytes"])
        changes = [convert(row, fields) for row in rows]
        count = sum(n for _, n in changes)
        normalized = {**params, "analytes": [row for row, _ in changes]}
    else:
        return payload, 0
    return ({**payload, "parameters": normalized}, count) if count else (payload, 0)


def rejected(metrics):
    return int(metrics.details.get("submission_rule_id") == "fabricated_unmeasured_data")


class TerminalSubmissionDiagnostic:
    def __init__(self, submit):
        self.submit = submit
        self.briefing = {}
        self.raw = None
        self.normalized = None
        self.quoted = 0

    def capture(self, instrument, payload):
        if self.raw is not None:
            return self.submit(instrument, payload)
        alternate, self.quoted = normalize_submission_payload(payload, self.briefing)
        if self.quoted:
            self.normalized = self.submit(deepcopy(instrument), alternate)
        self.raw = self.submit(instrument, payload)
        return self.raw

    def report(self):
        if self.raw is None:
            raise ValueError("Instrument submission grade was not observed")
        normalized = self.normalized if self.normalized is not None else self.raw
        return {
            "submission_violation_count": rejected(self.raw),
            "quoted_numeric_field_count": self.quoted,
            "raw_quoted_float_violation_count": int(bool(rejected(self.raw) and not rejected(normalized))),
            "normalized_task_score": normalized.task_score,
        }
