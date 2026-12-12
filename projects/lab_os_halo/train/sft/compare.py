"""Run the frozen full base-versus-ScreenCheck-pilot comparison on an isolated host."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

from run_sft import BASE, PILOT_DATA_SHA256, REVISION, digest, read_object

HOLDOUT = Path(__file__).resolve().parents[2] / "research/holdout"
MANIFEST_SHA256 = "0c5af3d863ff4402cc0bd63ea793345bdee822b2241f4d1a32fab1910bdc5d6d"


def endpoint(value):
    url, separator, alias = value.partition(",")
    parsed = urlsplit(url)
    if (
        not separator
        or not alias
        or "," in alias
        or parsed.scheme not in {"https", "http"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise argparse.ArgumentTypeError(
            "Use URL,served-model-alias without URL credentials or query parameters"
        )
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-os-src", type=Path, required=True)
    parser.add_argument("--base", type=endpoint, required=True)
    parser.add_argument("--tuned", type=endpoint, required=True)
    parser.add_argument(
        "--ready",
        type=Path,
        required=True,
        help="Private readback of the selected pilot ready.json",
    )
    parser.add_argument(
        "--serving-attest",
        type=Path,
        required=True,
        help="Local operator record binding both endpoints",
    )
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    manifest = HOLDOUT / "final_holdout.json"
    if digest(manifest) != MANIFEST_SHA256:
        parser.error("Frozen manifest digest mismatch")
    if args.base == args.tuned or args.out.exists():
        parser.error("Use distinct served model references and a new output path")
    ready = read_object(args.ready)
    if (
        ready.get("phase") != "pilot"
        or ready.get("course") != "vision"
        or ready.get("model") != BASE
        or ready.get("revision") != REVISION
        or ready.get("steps") != 18
        or ready.get("data_sha256") != PILOT_DATA_SHA256
        or ready.get("selected_checkpoint") != "checkpoints/checkpoint-18"
        or not ready.get("weight_files")
    ):
        parser.error("Readback is not the predeclared ScreenCheck pilot checkpoint")
    attest = read_object(args.serving_attest)
    expected = {
        "base": args.base,
        "tuned": args.tuned,
        "base_model": BASE,
        "base_revision": REVISION,
        "ready_sha256": digest(args.ready),
        "top_p": 1.0,
        "same_serving_and_decoding": True,
        "both_accept_vision_and_native_tools": True,
        "manual2driver_sandboxed": True,
        "durable_checkpoint_readback_and_reload_verified": True,
    }
    if any(
        type(attest.get(key)) is not type(value) or attest[key] != value
        for key, value in expected.items()
    ):
        parser.error(
            "Serving attestation does not bind the selected artifact and all frozen serving conditions"
        )
    root = args.lab_os_src.resolve()
    env = os.environ | {"PYTHONPATH": os.pathsep.join(map(str, (root, root / "src")))}
    subprocess.run(
        [
            sys.executable,
            str(HOLDOUT / "paired_eval.py"),
            "--manifest",
            str(manifest),
            "--manifest-sha256",
            MANIFEST_SHA256,
            "--base",
            args.base,
            "--tuned",
            args.tuned,
            "--seeds",
            "0",
            "1",
            "2",
            "--endpoint-top-p-pinned",
            "--out",
            str(args.out),
        ],
        env=env,
        check=True,
    )
    report = read_object(args.out / "summary.json")
    provenance = {
        "manifest_sha256": MANIFEST_SHA256,
        "ready_sha256": expected["ready_sha256"],
        "serving_attestation_sha256": digest(args.serving_attest),
        "base_revision": REVISION,
        "run_id": ready["run_id"],
        "selected_checkpoint": ready["selected_checkpoint"],
    }
    (args.out / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    if (
        report.get("partial") is not False
        or report.get("scope") != "full manifest"
        or report.get("seeds") != [0, 1, 2]
    ):
        raise SystemExit("Partial comparison; retain outputs for diagnosis, not a headline")


if __name__ == "__main__":
    main()
