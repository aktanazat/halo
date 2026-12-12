"""Modal B200 adapter. Invoke only after an independently verified budget and approval."""

import os
import re
import subprocess
from pathlib import Path

import modal
from run_sft import PLATFORMS

IMAGE = os.environ["LABOS_SFT_IMAGE"]
if not re.fullmatch(r"public\.ecr\.aws/whitecircle/halo@sha256:[a-f0-9]{64}", IMAGE):
    raise ValueError("An immutable official Halo image digest is required")
MOUNT = PLATFORMS["modal"]["mount"]
APP = modal.App("friday-sft")
VOLUME = modal.Volume.from_name(os.environ["LABOS_SFT_VOLUME"], create_if_missing=False)


def execute(run_id, phase):
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,47}", run_id):
        raise ValueError("Unsafe run ID")
    root = Path(MOUNT) / run_id
    subprocess.run(
        [
            "python",
            str(root / "run_sft.py"),
            str(root),
            "--provider",
            "modal",
            "--phase",
            phase,
            "--image",
            IMAGE,
        ],
        check=True,
    )
    VOLUME.commit()


@APP.function(
    image=modal.Image.from_registry(IMAGE),
    gpu="B200:8",
    volumes={MOUNT: VOLUME},
    timeout=PLATFORMS["modal"]["smoke"],
    startup_timeout=60,
    cpu=(8, 16),
    memory=(131072, 131072),
    max_containers=1,
    scaledown_window=2,
    retries=0,
)
def smoke(run_id):
    execute(run_id, "smoke")


@APP.local_entrypoint()
def train(run_id: str, phase: str):
    if phase != "smoke":
        raise ValueError("Current Modal authorization does not cover this job; this pilot is not admitted")
    smoke.remote(run_id)
