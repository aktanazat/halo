#!/usr/bin/env python3
"""Check the competition text and exhibit for prohibited claims and missing disclosure."""

import argparse
import re
import sys
from pathlib import Path

DISCLOSURE = "All instruments, data and replays are simulated. No real hardware was used."
EXHIBIT = Path("projects/lab_os_halo/exhibit")
TEXT_SUFFIXES = {".html", ".js", ".md", ".json", ".css"}
PROHIBITED = re.compile(
    r"\u2014|\b(?:first|beats\s+frontier|generaliz\w*|verulam|anduril|apple)\b",
    re.IGNORECASE,
)
# Generated replay chunks quote simulator messages verbatim ("clear the fault first"),
# so only the ordinal-claim word is exempt there; every other rule still applies.
VERBATIM_REPLAYS = EXHIBIT / "overnight-replays"
VERBATIM_EXEMPT = {"first"}


def check(root: Path) -> int:
    competition = root / "competition"
    exhibit = root / EXHIBIT
    disclosure_paths = set(competition.glob("*.md")) | ({exhibit / "index.html"} if exhibit.is_dir() else set())
    paths = disclosure_paths | {competition / "submission.yaml"} | {
        path for path in (exhibit.rglob("*") if exhibit.is_dir() else ())
        if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES
    }

    failed = False
    for path in sorted(paths):
        name = path.relative_to(root).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            print(f"{name}:1: cannot read UTF-8 text: {error}", file=sys.stderr)
            failed = True
            continue
        if path in disclosure_paths and DISCLOSURE not in text:
            print(f"{name}:1: missing exact disclosure: {DISCLOSURE}", file=sys.stderr)
            failed = True

        verbatim = path.is_relative_to(root / VERBATIM_REPLAYS)
        offset = 0
        line = 1
        for match in PROHIBITED.finditer(text):
            token = match.group()
            if verbatim and token.lower() in VERBATIM_EXEMPT:
                continue
            start = match.start()
            line += text.count("\n", offset, start)
            offset = start
            reason = "em dash (U+2014)" if token == "\u2014" else f"prohibited wording {token!r}"
            print(f"{name}:{line}: {reason}", file=sys.stderr)
            failed = True
    return int(failed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    return check(parser.parse_args().root)


if __name__ == "__main__":
    sys.exit(main())
