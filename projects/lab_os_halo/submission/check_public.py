"""Check the tracked, allowlisted working-tree files before making a fresh fork commit."""

import argparse
import ast
import fnmatch
import json
import posixpath
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

MAX_FILE = 10_000_000
MAX_TOTAL = 100_000_000
KEY = "ground" + "_truth"
EXEMPTION_PREFIX = "# sensitive-key-exempt:"
SERIALIZED_KEY = re.compile(r"""["']?""" + KEY + r"""["']?\s*[:=]\s*[\[{]\s*(?:["']|[-+]?\d)""")
RELEASED = re.compile(r"RELEASED [0-9a-fA-F]{40}")
INTERNAL_REFERENCES = (
    "vault" + "/",
    "blob.core." + "windows.net",
    "D:" + "/",
    "C:" + "/Users",
    "halo-" + "private",
    "scratch" + "/",
)
TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".html",
    ".htm",
    ".json",
    ".jsonl",
    ".csv",
    ".yaml",
    ".yml",
    ".txt",
    ".sh",
}
PRIVATE_PARTS = {
    "COMPETITION_" + "INTEL.md",
    "trajectories.jsonl",
}
PRIVATE_PREFIXES = tuple(
    x + "/"
    for x in (
        "media/" + "captures",
        "media/videos/" + "frontier_gallery",
        "media/videos/" + "reel_v2",
        "media/videos/" + "replays",
        "site/" + "viewer",
    )
)
PRIVATE_FILES = {"media/reel/" + "reel-v3.mp4"}


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        self.urls.extend(value for key, value in attrs if key in ("href", "src") and value)


def links(text):
    html = Links()
    html.feed(text)
    yield from html.urls
    # Inline and reference-style Markdown destinations, including images.
    yield from re.findall(r"\]\(\s*<?([^\s)>]+)>?(?:\s+[^)]*)?\)", text)
    yield from re.findall(r"(?m)^\s*\[[^]]+\]:\s*<?([^\s>]+)>?", text)


def has_key(value):
    if isinstance(value, dict):
        return KEY in value or any(has_key(v) for v in value.values())
    if isinstance(value, list):
        return any(has_key(v) for v in value)
    return False


def read_allowlist(root, *, required=False):
    patterns, exemptions = [], {}
    path = root / "submission/PUBLIC_ALLOWLIST.txt"
    if not path.exists() and not required:
        return patterns, exemptions
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith(EXEMPTION_PREFIX):
            name, separator, reason = line[len(EXEMPTION_PREFIX) :].partition("|")
            name, reason = name.strip(), reason.strip()
            parts = name.split("/")
            if (
                not separator
                or not reason
                or not name.endswith(".py")
                or "\\" in name
                or any(part in ("", ".", "..") for part in parts)
                or any(char in name for char in "*?[]")
                or name in exemptions
            ):
                raise ValueError(f"Invalid sensitive-key exemption: {line}")
            exemptions[name] = reason
        elif line and not line.startswith("#"):
            patterns.append(line)
    if required and not patterns:
        raise ValueError("Empty public allowlist")
    return patterns, exemptions


def read_release_paths(root):
    path = root / "submission/SEALED_RELEASE.txt"
    if not path.is_file():
        return set()  # no sealed-release list in this tree
    result = []
    for line in path.read_text(encoding="utf-8").splitlines():
        name = line.strip()
        if not name or name.startswith("#"):
            continue
        if name.startswith("RELEASED"):
            if not RELEASED.fullmatch(name) or result:
                raise ValueError("Invalid or mixed sealed release sentinel")
            result.append(name)
            continue
        if result and RELEASED.fullmatch(result[0]):
            raise ValueError("Invalid or mixed sealed release sentinel")
        if (
            "\\" in name
            or any(part in ("", ".", "..") for part in name.split("/"))
            or any(char in name for char in "*?[]")
            or name in result
        ):
            raise ValueError(f"Invalid sealed release path: {name}")
        result.append(name)
    if not result:
        raise ValueError("Empty sealed release list")
    if RELEASED.fullmatch(result[0]):
        return result[0]
    return set(result)


def path_matches(name, pattern):
    if name == pattern:
        return True
    parts, patterns = name.split("/"), pattern.split("/")
    return len(parts) == len(patterns) and all(
        fnmatch.fnmatchcase(part, pat) for part, pat in zip(parts, patterns, strict=True)
    )


def contains_sensitive_key(path):
    needle = KEY.encode()
    overlap = b""
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            data = overlap + chunk
            if needle in data:
                return True
            overlap = data[-(len(needle) - 1) :]
    return False


def has_serialized_literal(text):
    if SERIALIZED_KEY.search(text):
        return True
    tree = ast.parse(text)

    def key(node):
        return (
            isinstance(node, ast.Constant)
            and node.value == KEY
            or isinstance(node, ast.Name)
            and node.id == KEY
            or isinstance(node, ast.Attribute)
            and node.attr == KEY
            or isinstance(node, ast.Subscript)
            and key(node.slice)
        )

    def data(node):
        return (
            isinstance(node, ast.Constant)
            or isinstance(node, (ast.Dict, ast.List, ast.Tuple, ast.Set))
            and any(isinstance(part, ast.Constant) for part in ast.walk(node))
            or isinstance(node, ast.UnaryOp)
            and isinstance(node.operand, ast.Constant)
        )

    def serialized(value):
        if isinstance(value, str):
            try:
                return serialized(json.loads(value))
            except (ValueError, RecursionError):
                return False
        if isinstance(value, dict):
            return KEY in value or any(serialized(item) for item in value.values())
        if isinstance(value, list):
            return any(serialized(item) for item in value)
        return False

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and serialized(node.value)
        ):
            return True
        if isinstance(node, ast.Dict) and any(
            item is not None and key(item) and data(value)
            for item, value in zip(node.keys, node.values, strict=True)
        ):
            return True
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if (
                node.value is not None
                and data(node.value)
                and any(key(target) for target in targets)
            ):
                return True
    return False


def companion_link(root, target):
    """Check the two companion destinations shipped outside the project inventory."""
    if target.startswith("../../competition/") and len(root.resolve().parents) >= 2:
        expected = root.resolve().parents[1] / target.removeprefix("../../")
    elif target == "../lab_os/edge/README.md":
        expected = root.resolve().parent / "lab_os/edge/README.md"
    else:
        return False
    path = root / target
    return path.is_file() and not path.is_symlink() and path.resolve() == expected


def public_link_target(root, selected, directories, name, dest):
    web = "site/web/"
    if dest.startswith("/"):
        if not name.startswith(web):
            return False
        target = posixpath.normpath(web + dest.lstrip("/"))
        if not target.startswith(web):
            return False
    else:
        target = posixpath.normpath(posixpath.join(posixpath.dirname(name), dest))
    if target in selected or companion_link(root, target):
        return True
    # Vite serves the contents of public/ from its web root in development and in the build.
    if name.startswith(web) and target.startswith(web):
        if web + "public/" + target[len(web) :] in selected:
            return True
    stem = posixpath.basename(name).casefold().removesuffix(".md")
    if name.lower().endswith(".md") and (stem == "readme" or stem.endswith("_readme")):
        directory = root / target
        return target in directories and directory.is_dir() and not directory.is_symlink()
    return False


def check(
    root,
    tracked,
    patterns,
    *,
    max_file=MAX_FILE,
    max_total=MAX_TOTAL,
    source_exemptions=None,
    release_paths=None,
    release=False,
    export=False,
):
    if source_exemptions is None:
        _, source_exemptions = read_allowlist(root)
    tracked = set(tracked)
    released = isinstance(release_paths, str) and RELEASED.fullmatch(release_paths)
    if isinstance(release_paths, str) and not released:
        raise ValueError("Invalid sealed release sentinel")
    release_paths = set() if released else set(release_paths or ())
    if (export or release) and not (released or release_paths):
        raise ValueError("A nonempty sealed release inventory is required for export or release")
    included = sorted(
        p
        for p in tracked
        if (p in release_paths and release)
        or (p not in release_paths and any(path_matches(p, pat) for pat in patterns))
    )
    selected = set(included)
    directories = {parent.as_posix() for name in included for parent in Path(name).parents}
    errors = []
    if patterns == ["*"] and any("/" in p for p in tracked):
        errors.append("single * does not include nested paths; supply an explicit inventory")
    if release:
        errors.extend(f"missing sealed release path: {p}" for p in sorted(release_paths - tracked))
    elif export:
        errors.extend(
            f"sealed release path in pre-release export: {p}"
            for p in sorted(release_paths)
            if (root / p).exists()
        )
    total = 0
    for name in included:
        path = root / name
        if (
            name in PRIVATE_FILES
            or name.startswith(PRIVATE_PREFIXES)
            or any(part in PRIVATE_PARTS for part in name.split("/"))
        ):
            errors.append(f"internal-only path: {name}")
        try:
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                errors.append(f"unsafe path: {name}")
                continue
            size = path.stat().st_size
            total += size
            if size > max_file:
                errors.append(f"file exceeds {max_file} bytes: {name}")
            suffix = path.suffix.lower()
            if suffix == ".py":
                text = path.read_text(encoding="utf-8")
                if (KEY in text and name not in source_exemptions) or has_serialized_literal(text):
                    errors.append(f"sensitive key in {name}")
            elif contains_sensitive_key(path):
                errors.append(f"sensitive key in {name}")
            if suffix in TEXT_SUFFIXES:
                if suffix != ".py":
                    text = path.read_text(encoding="utf-8")
                normalized = re.sub(r"\\+", "/", text).casefold()
                if re.search(r"(?i)(?<![a-z0-9])[a-z]:/", normalized) or any(
                    ref.casefold() in normalized for ref in INTERNAL_REFERENCES
                ):
                    errors.append(f"internal reference in {name}")
            if path.suffix.lower() in (".json", ".jsonl"):
                with path.open(encoding="utf-8") as stream:
                    values = (
                        (json.loads(line) for line in stream if line.strip())
                        if path.suffix.lower() == ".jsonl"
                        else (json.load(stream),)
                    )
                    if any(has_key(value) for value in values):
                        errors.append(f"sensitive key in {name}")
            if path.suffix.lower() in (".md", ".html", ".htm"):
                for url in links(text):
                    parts = urlsplit(url)
                    if (parts.scheme or parts.netloc) and parts.path.lower().endswith(".jsonl"):
                        errors.append(f"external JSONL link: {name} -> {url}")
                    if parts.scheme or parts.netloc or not parts.path:
                        continue
                    dest = unquote(parts.path).replace("\\", "/")
                    if not public_link_target(root, selected, directories, name, dest):
                        errors.append(f"non-allowlisted link: {name} -> {url}")
        except (OSError, UnicodeError, ValueError, SyntaxError) as exc:
            errors.append(f"cannot inspect {name}: {exc}")
    if max_total is not None and total >= max_total:
        errors.append(f"total reaches {max_total} bytes")
    print(f"Included {len(included)} files, {total} bytes")
    for error in errors:
        print(error, file=sys.stderr)
    return bool(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", action="store_true", help="Include all sealed release files")
    parser.add_argument(
        "--export", action="store_true", help="Check an exported tree for sealed files"
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    patterns, exemptions = read_allowlist(root, required=True)
    release_paths = read_release_paths(root)
    tracked = (
        subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode("utf-8").split("\0")
    )
    return int(
        check(
            root,
            filter(None, tracked),
            patterns,
            source_exemptions=exemptions,
            release_paths=release_paths,
            release=args.release,
            export=args.export,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
