#!/usr/bin/env python3
"""Render the competition article, submission, model card and exhibit results.

All instruments, data and replays are simulated. No real hardware was used.
"""

import argparse
import json
import re
import sys
from functools import cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
OUTPUTS = {
    "WRITEUP.md": "competition/WRITEUP.md",
    "SUBMISSION.md": "competition/SUBMISSION.md",
    "MODEL_CARD.md": "competition/MODEL_CARD.md",
}
TOKEN = re.compile(r"\{\{([^{}]*)\}\}")


def _load_results(path):
    groups = yaml.safe_load(path.read_bytes())
    fields = {}
    for group, entry in groups.items():
        for field in ("source", "protocol", "arm", "freeze_source"):
            if not isinstance(entry[field], str) or not entry[field]:
                raise ValueError(f"{group}.{field} must be nonempty text")
        n = entry["n"]
        if n is not None and (type(n) is not int or n < 0):
            raise ValueError(f"{group}.n must be a nonnegative integer or null")
        for key, value in entry["values"].items():
            if key in entry or (value is not None and type(value) not in (str, int)):
                raise ValueError(f"invalid scalar key or value: {group}.{key}")
            fields[f"{group}.{key}"] = value
        fields.update({f"{group}.{field}": entry[field] for field in ("source", "protocol", "n", "arm")})
    return fields


def _render(root):
    fields = _load_results(root / "competition/results/RESULTS.yaml")
    templates = root / "competition/src"
    table = (templates / "HEADLINE.md.tmpl").read_bytes().decode("utf-8")
    fields["RESULTS"] = table.removeprefix(
        "<!-- All instruments, data and replays are simulated. No real hardware was used. -->\n"
    ).removesuffix("\n")
    active = set()

    @cache
    def resolve(key):
        if key in active:
            raise ValueError(f"circular result reference: {key}")
        value = fields[key]
        if not isinstance(value, str):
            return value
        active.add(key)
        try:
            return substitute(value, False)
        finally:
            active.remove(key)

    def substitute(text, is_json):
        def replace(match):
            key, _, modifier = match[1].strip().partition("|")
            value = resolve(key)
            if modifier == "json" and is_json:
                return json.dumps(value, ensure_ascii=False)
            if modifier.startswith("pct:"):
                denominator = resolve(modifier.removeprefix("pct:"))
                if type(value) is not int or type(denominator) is not int or not 0 <= value <= denominator or not denominator:
                    raise ValueError(f"invalid pass fraction: {match[0]}")
                value = f"{100 * value / denominator:.1f}%"
            elif modifier:
                raise ValueError(f"unsupported result token: {match[0]}")
            if value is None:
                raise ValueError(f"null result needs a JSON literal: {key}")
            value = str(value)
            return json.dumps(value, ensure_ascii=False)[1:-1] if is_json else value

        return TOKEN.sub(replace, text)

    outputs = {}
    for template, output in OUTPUTS.items():
        text = (templates / f"{template}.tmpl").read_bytes().decode("utf-8")
        is_json = template.endswith(".json")
        rendered = substitute(text, is_json)
        if is_json:
            json.loads(rendered)
        outputs[root / output] = rendered.encode("utf-8")
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail on drift without writing files")
    args = parser.parse_args()
    try:
        outputs = _render(ROOT)
        stale = []
        for path, data in outputs.items():
            matches = path.is_file() and path.read_bytes() == data
            if not matches and args.check:
                stale.append(path.relative_to(ROOT).as_posix())
            elif not matches:
                path.write_bytes(data)
        if stale:
            print(f"Results drift; rerun render_results.py: {', '.join(stale)}", file=sys.stderr)
        return int(bool(stale))
    except (OSError, ValueError, TypeError, AttributeError, KeyError, yaml.YAMLError) as error:
        print(f"Cannot render results: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
