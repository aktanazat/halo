"""Scan public package files for selected leakage and unsupported-claim indicators.

Usage: python submission/audit.py [--fix-manifest] submission site
The internal viewer subtree is excluded. A clean scan is not a secret scan or
proof that media, claims, or datasets are safe to publish.
"""

import hashlib
import re
import sys
from pathlib import Path

# Build sensitive indicators from fragments so this scanner can scan itself.
INDICATORS = {
    "internal path": [
        "COMPETITION_" + "INTEL.md",
        "media/videos/" + "frontier_gallery/",
        "media/videos/" + "reel_v2/",
        "site/" + "viewer/",
    ],
    "ground-truth field": [
        "ground_" + "truth",
        "true_" + "params",
        "true_" + "parameters",
        "hidden_" + "params",
        "hidden_" + "parameters",
    ],
    "em dash": [chr(0x2014)],
    "forbidden claim": [
        "beats " + "frontier",
        "beat " + "frontier",
        "general" + "izes",
        "general" + "ises",
    ],
}
CLAIMS = [
    re.compile(rb"\bfirst\s+(?:ever\s+)?(?:ai|model|system|benchmark|platform|lab)", re.IGNORECASE),
    re.compile(
        rb"\b(?:validated|tested|deployed|operated)\s+(?:on|with|using)\s+real\s+(?:hardware|instruments|devices)",
        re.IGNORECASE,
    ),
]

# The competition repository requires files under 10 MB. This checks the
# scanned package, not the complete set of files changed in the Halo fork.
MAX_FILE_BYTES = 10_000_000
REQUIRED_FILES = {
    "audit.py",
    "title.txt",
    "short_description.txt",
    "long_description.txt",
    "team.txt",
    "links.txt",
    "MODEL_CARD.md",
    "DATASET_CARD.md",
}


def scan(root: Path) -> int:
    if not root.exists():
        print(f"ERROR {root}: path does not exist")
        return 1
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
    findings = 0
    for path in files:
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        if root.name == "site" and path.relative_to(root).parts[0] == "viewer":
            continue
        try:
            if path.stat().st_size >= MAX_FILE_BYTES:
                print(f"{path}: file is at least 10 MB")
                findings += 1
                continue
            data = path.read_bytes()
        except OSError as exc:
            print(f"ERROR {path}: {exc}")
            findings += 1
            continue
        normalized = data.lower().replace(b"\\\\", b"/")
        if path.name == "check_public.py":
            # This identifier names the checker's source-code exemption list, not data.
            normalized = normalized.replace(("ground_" + "truth_code_exempt").encode(), b"")
        filename = (
            str(path.relative_to(root) if root.is_dir() else path.name).lower().replace("\\\\", "/")
        )
        for category, patterns in INDICATORS.items():
            for pattern in patterns:
                token = pattern.lower().encode("utf-8")
                if token in normalized or pattern.lower() in filename:
                    print(f"{path}: {category}: {pattern}")
                    findings += 1
        for expression in CLAIMS:
            for match in expression.finditer(data):
                print(f"{path}: forbidden claim: {match.group().decode('ascii')}")
                findings += 1
    print(f"{root}: {findings} finding(s)")
    return findings


def check_manifest(fix: bool) -> int:
    root = Path(__file__).resolve().parent
    manifest = root / "MANIFEST.md"
    try:
        data = manifest.read_bytes()
    except OSError:
        print("stale manifest: MANIFEST.md")
        return 1
    pattern = re.compile(rb"(?m)^(\| `([^`\r\n]+)` \| `)([^`\r\n]*)(` \|[ \t]*\r?$)")
    listed = set()
    findings = 0

    def check(match: re.Match[bytes]) -> bytes:
        nonlocal findings
        name = match.group(2).decode("utf-8")
        path = root / name
        if name in listed or not path.resolve().is_relative_to(root) or not path.is_file():
            print(f"stale manifest: {name}")
            findings += 1
            return match.group()
        listed.add(name)
        digest = hashlib.sha256(path.read_bytes()).hexdigest().encode("ascii")
        if digest != match.group(3) and not fix:
            print(f"stale manifest: {name}")
            findings += 1
        return match.group(1) + (digest if fix else match.group(3)) + match.group(4)

    updated = pattern.sub(check, data)
    for path in sorted(root.rglob("*")):
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        if path.is_file() and path != manifest and path.relative_to(root).as_posix() not in listed:
            print(f"unlisted manifest file: {path.relative_to(root).as_posix()}")
            findings += 1
    for name in sorted(REQUIRED_FILES - listed):
        print(f"missing required package file: {name}")
        findings += 1
    if fix and updated != data:
        manifest.write_bytes(updated)
    return findings


def main() -> int:
    fix = "--fix-manifest" in sys.argv[1:]
    roots = [Path(arg) for arg in sys.argv[1:] if arg != "--fix-manifest"]
    if not roots and not fix:
        print(__doc__)
        return 2
    return 1 if check_manifest(fix) + sum(scan(root) for root in roots) else 0


if __name__ == "__main__":
    raise SystemExit(main())
