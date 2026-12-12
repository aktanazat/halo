"""Halo Environmental GRPO launcher: registers ``lab_os``, then runs Halo's stock environmental trainer.

Run from the Halo checkout root (``HALO_ROOT`` overrides it) inside the Halo 1.3.0 image. Nothing is installed:
this file puts lab-os ``src/`` on the path for the trainer and, through ``PYTHONPATH``, for every Ray rollout
actor it starts::

    CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 /path/to/lab-os/evals/launch_lab_os_env_grpo.py \
        /path/to/lab-os/evals/halo_configs/gemma4_26b_safe_env_grpo.yaml

Importing this module does nothing; Halo is imported only when the launcher runs.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src"


def main() -> None:
    halo_root = os.environ.get("HALO_ROOT", os.getcwd())
    sys.path[:0] = [str(SOURCE), halo_root]
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(SOURCE), os.environ.get("PYTHONPATH"))))
    from lab_os.halo_env import register_lab_os_environment

    register_lab_os_environment()
    from halo.entrypoints.script import with_distributed_teardown
    from scripts.training.grpo.environmental import main as train

    with_distributed_teardown(train)()


if __name__ == "__main__":
    main()
