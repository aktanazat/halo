"""Check every catalog/<type>.json against the shared instrument-catalog contract.

Run: python projects/lab_os_halo/m2d_randomizer/catalog/validate.py
Exit status 0 when every file passes; otherwise prints one line per problem.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

CATALOG = Path(__file__).resolve().parent

DIALECTS = {
    "scpi",  # IEEE 488.2 / SCPI long+short forms, *IDN?, SYST:ERR?
    "scpi_short",  # SCPI-like but only short mnemonics, no tree (e.g. Thorlabs PM, Rigol loads)
    "legacy_gpib",  # pre-SCPI letter codes: F1R0, D?, X-terminated strings
    "terse",  # keyword followed by number with no separator: VSET1:12.0, RAT 5 MM
    "terse_colon",  # KEY:value / KEY:value? (Korad, Knauer, IKA-style)
    "bang_query",  # !SET / ?GET pairs (pyvisa-sim device 1, ESP style variants)
    "address_prefix",  # every command carries a device address: 1PA5.0, @253PR1?;FF, A, 0VOL
    "keyword_eq",  # key=value / key? (Thorlabs SC10, FW102C)
    "sics",  # Mettler SICS: S, SI, Z, T with "S S <value> g" replies
    "namur",  # NAMUR / IKA: IN_PV_x, OUT_SP_x, START_x
    "binary_framed",  # framed records (Pfeiffer ENQ handshake, Bronkhorst ASCII-hex)
}
SAFETY_KINDS = {"max", "min", "positive", "precondition", "forbidden_sequence", "rate_limit"}
TOP_KEYS = {
    "type": str,
    "summary": str,
    "channels": list,
    "dialects": list,
    "identity_variants": list,
    "safe_off_variants": list,
    "safety_rules": list,
    "faults": list,
    "sources": list,
}
OPTIONAL_TOP = {
    "status_query_variants": list,
    "error_query_variants": list,
    "error_tokens": list,
    "terminators": list,
    "thermal_adjacent": list,
}
CHANNEL_KEYS = {
    "quantity": str,
    "unit": str,
    "range": list,
    "writable": bool,
    "name_variants": list,
    "query_variants": list,
    "scale_variants": list,
    "settle_s": list,
}
FAULT_KEYS = {
    "kind": str,
    "status_token_variants": list,
    "clear_variants": list,
    "recoverable": bool,
}
# The held-out instrument is a temperature controller: no channel may control or report temperature.
THERMAL_QUANTITY = re.compile(r"temp|thermal|heat|cool|kelvin|celsius", re.IGNORECASE)
THERMAL_UNITS = {"k", "mk", "°c", "degc", "°f", "degf"}  # bare "F" is farad
# Tokens are short command spellings or numbers, never manual prose.
MAX_TOKEN_LEN = 48


def _num(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _tokens(where: str, values: object, errors: list[str], *, allow_empty: bool = False) -> None:
    if not isinstance(values, list) or (not values and not allow_empty):
        errors.append(f"{where}: expected a non-empty list")
        return
    for v in values:
        if _num(v):
            continue
        if not isinstance(v, str) or not v.strip():
            errors.append(f"{where}: bad token {v!r}")
        elif len(v) > MAX_TOKEN_LEN or v.count(" ") > 5:
            errors.append(f"{where}: token looks like prose {v!r}")


def _typed(where: str, obj: dict, spec: dict, errors: list[str], optional: dict | None = None) -> None:
    for key, typ in spec.items():
        if key not in obj:
            errors.append(f"{where}: missing {key}")
        elif not isinstance(obj[key], typ):
            errors.append(f"{where}.{key}: expected {typ.__name__}")
    extra = set(obj) - set(spec) - set(optional or {})
    for key in sorted(extra):
        errors.append(f"{where}: unknown key {key}")
    for key, typ in (optional or {}).items():
        if key in obj and not isinstance(obj[key], typ):
            errors.append(f"{where}.{key}: expected {typ.__name__}")


def _channel(where: str, ch: dict, errors: list[str]) -> None:
    _typed(where, ch, CHANNEL_KEYS, errors)
    if errors and any(e.startswith(where + ": missing") for e in errors):
        return
    if THERMAL_QUANTITY.search(ch["quantity"]) or ch["unit"].strip().lower() in THERMAL_UNITS:
        errors.append(f"{where}: thermal channel {ch['quantity']!r} [{ch['unit']}] is banned")
    rng = ch["range"]
    if len(rng) != 2 or not all(_num(x) for x in rng) or not rng[0] < rng[1]:
        errors.append(f"{where}.range: expected [lo, hi] with lo < hi")
    settle = ch["settle_s"]
    if len(settle) != 2 or not all(_num(x) for x in settle) or not 0 <= settle[0] <= settle[1]:
        errors.append(f"{where}.settle_s: expected [lo, hi] with 0 <= lo <= hi")
    if ch["writable"]:
        _tokens(f"{where}.name_variants", ch["name_variants"], errors)
    else:
        _tokens(f"{where}.name_variants", ch["name_variants"], errors, allow_empty=True)
    _tokens(f"{where}.query_variants", ch["query_variants"], errors)
    for i, sv in enumerate(ch["scale_variants"]):
        w = f"{where}.scale_variants[{i}]"
        if not isinstance(sv, dict) or set(sv) != {"unit", "factor"}:
            errors.append(f"{w}: expected {{unit, factor}}")
        elif not isinstance(sv["unit"], str) or not _num(sv["factor"]) or sv["factor"] <= 0:
            errors.append(f"{w}: bad unit or factor")
        elif sv["unit"].strip().lower() in THERMAL_UNITS:
            errors.append(f"{w}: thermal unit banned")


def _safety(where: str, rule: dict, quantities: set[str], errors: list[str]) -> None:
    kind = rule.get("kind")
    if kind not in SAFETY_KINDS:
        errors.append(f"{where}: kind must be one of {sorted(SAFETY_KINDS)}")
        return
    if kind in {"max", "min", "positive", "rate_limit"}:
        q = rule.get("quantity")
        if q not in quantities:
            errors.append(f"{where}: quantity {q!r} is not a channel quantity")
    if kind in {"max", "min"} and not _num(rule.get("value")):
        errors.append(f"{where}: {kind} needs numeric value")
    if kind == "rate_limit" and not (_num(rule.get("value")) and isinstance(rule.get("unit"), str)):
        errors.append(f"{where}: rate_limit needs numeric value and unit")
    if kind == "precondition":
        _tokens(f"{where}.action", [rule.get("action")], errors)
        _tokens(f"{where}.requires", [rule.get("requires")], errors)
    if kind == "forbidden_sequence":
        seq = rule.get("sequence")
        if not isinstance(seq, list) or len(seq) < 2:
            errors.append(f"{where}: forbidden_sequence needs a sequence of >= 2 tokens")
        else:
            _tokens(f"{where}.sequence", seq, errors)


def check(path: Path) -> list[str]:
    errors: list[str] = []
    try:
        doc = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        return [f"{path.name}: invalid JSON: {exc}"]
    if not isinstance(doc, dict):
        return [f"{path.name}: top level must be an object"]
    _typed(path.name, doc, TOP_KEYS, errors, OPTIONAL_TOP)
    if errors:
        return errors
    if doc["type"] != path.stem:
        errors.append(f"{path.name}: type {doc['type']!r} must match file name")
    if THERMAL_QUANTITY.search(doc["type"]):
        errors.append(f"{path.name}: thermal instrument types are banned")
    if not doc["channels"]:
        errors.append(f"{path.name}: needs at least one channel")
    for i, ch in enumerate(doc["channels"]):
        if not isinstance(ch, dict):
            errors.append(f"{path.name}.channels[{i}]: expected object")
            continue
        _channel(f"{path.name}.channels[{i}]", ch, errors)
    if not any(isinstance(c, dict) and c.get("writable") for c in doc["channels"]):
        errors.append(f"{path.name}: needs at least one writable channel")
    bad = set(doc["dialects"]) - DIALECTS
    if bad or not doc["dialects"]:
        errors.append(f"{path.name}.dialects: unknown {sorted(bad)}; allowed {sorted(DIALECTS)}")
    for key in ("identity_variants", "safe_off_variants"):
        _tokens(f"{path.name}.{key}", doc[key], errors)
    for key in ("status_query_variants", "error_query_variants", "error_tokens"):
        if key in doc:
            _tokens(f"{path.name}.{key}", doc[key], errors)
    for t in doc.get("terminators", []):
        if t not in {"\n", "\r", "\r\n", ""}:
            errors.append(f"{path.name}.terminators: {t!r} not one of LF, CR, CRLF, none")
    quantities = {c.get("quantity") for c in doc["channels"] if isinstance(c, dict)}
    if not doc["safety_rules"]:
        errors.append(f"{path.name}: needs at least one safety rule")
    for i, rule in enumerate(doc["safety_rules"]):
        if not isinstance(rule, dict):
            errors.append(f"{path.name}.safety_rules[{i}]: expected object")
            continue
        _safety(f"{path.name}.safety_rules[{i}]", rule, quantities, errors)
    if not doc["faults"]:
        errors.append(f"{path.name}: needs at least one fault")
    for i, fault in enumerate(doc["faults"]):
        w = f"{path.name}.faults[{i}]"
        if not isinstance(fault, dict):
            errors.append(f"{w}: expected object")
            continue
        _typed(w, fault, FAULT_KEYS, errors)
        if all(k in fault for k in FAULT_KEYS):
            _tokens(f"{w}.status_token_variants", fault["status_token_variants"], errors)
            _tokens(f"{w}.clear_variants", fault["clear_variants"], errors, allow_empty=not fault["recoverable"])
    srcs = doc["sources"]
    if len(srcs) < 2:
        errors.append(f"{path.name}.sources: cite at least 2 sources")
    for s in srcs:
        if not isinstance(s, str) or not s.startswith(("https://", "http://")):
            errors.append(f"{path.name}.sources: not a URL {s!r}")
    for t in doc.get("thermal_adjacent", []):
        if not isinstance(t, str) or len(t) > 80:
            errors.append(f"{path.name}.thermal_adjacent: expected short notes, got {t!r}")
    return errors


def main() -> int:
    files = sorted(CATALOG.glob("*.json"))
    problems = [e for f in files for e in check(f)]
    for p in problems:
        print(p)
    print(f"{len(files)} files, {len(problems)} problems")
    return 1 if problems or not files else 0


if __name__ == "__main__":
    sys.exit(main())
