"""C1-only canary, finite-loss guard, timed saves and artifact selection."""

import csv
import math
import os
import runpy
import shutil
import sys
import time
from pathlib import Path

import yaml

OUTPUT = Path("runpod-output")
WORK = Path("runpod-work/c1")
LOSS = OUTPUT / "loss.csv"
CANARY_LOSS = WORK / "canary-loss.csv"


def prepare():
    WORK.mkdir(parents=True, exist_ok=False)
    config = yaml.safe_load(Path("runpod-input/c1-effective.yaml").read_text())
    config.update(max_steps=250, eval_strategy="no", logging_steps=1,
                  logging_nan_inf_filter=False)
    Path("runpod-input/c1-full.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    config.update(max_steps=10, save_strategy="no", output_dir=str(WORK / "canary-checkpoints"))
    Path("runpod-input/c1-canary.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


def check_canary():
    if (OUTPUT / "live-loss-failure.txt").exists():
        raise RuntimeError("canary loss logging failed")
    with LOSS.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 10 or [int(row["step"]) for row in rows] != list(range(1, 11)):
        raise RuntimeError("canary did not log exactly ten optimizer steps")
    if any(not math.isfinite(float(row["loss"])) for row in rows):
        raise RuntimeError("canary reported a nonfinite loss")
    LOSS.replace(CANARY_LOSS)
    print(f"C1_CANARY_PASS steps=10 loss_start={rows[0]['loss']} loss_end={rows[-1]['loss']}", flush=True)


def entry(config):
    import torch
    import torch.distributed as dist
    from transformers import TrainerCallback
    import transformers.trainer as hf_trainer
    from halo.trainers.sft import DistributedSFTTrainer

    original = DistributedSFTTrainer.compute_loss

    def finite_loss(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        loss = result[0] if isinstance(result, tuple) else result
        if not torch.isfinite(loss.detach()).all().item():
            raise RuntimeError("nonfinite C1 loss")
        return result

    DistributedSFTTrainer.compute_loss = finite_loss

    class TimedSave(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.last_save = time.monotonic()

        def on_step_end(self, args, state, control, **kwargs):
            # Rank zero decides; all ranks must enter distributed checkpoint saves together.
            due = state.is_world_process_zero and (
                time.monotonic() - self.last_save >= 1200 or state.global_step >= state.max_steps
            )
            flag = torch.tensor(int(due), device=torch.device("cuda", torch.cuda.current_device()),
                                dtype=torch.uint8)
            if dist.is_available() and dist.is_initialized():
                dist.broadcast(flag, src=0)
            if flag.item():
                control.should_save = True
            return control

        def on_save(self, args, state, control, **kwargs):
            self.last_save = time.monotonic()

    if config.endswith("c1-full.yaml"):
        hf_trainer.DEFAULT_CALLBACKS.append(TimedSave)
    sys.argv = [str(Path("train/halo/c1_entry.py")), config]
    runpy.run_path(sys.argv[0], run_name="__main__")


def recover():
    import checkpoint_recovery
    import run_a_recover

    # Include this wrapper's rank processes in the post-timeout fence.
    run_a_recover.fence = lambda: checkpoint_recovery.fence(
        pattern=checkpoint_recovery.PATTERN + r"|[c]1_guard[.]py entry"
    )
    sys.argv.pop(1)
    return run_a_recover.main()


def finish(completed=False):
    from checkpoint_recovery import committed

    # Recovery only releases snapshots after fencing all rank and snapshot writers.
    loss_failed = (OUTPUT / "live-loss-failure.txt").exists()
    if completed and LOSS.exists():
        with LOSS.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if (not rows or int(rows[-1]["step"]) != 250 or
                any(not math.isfinite(float(row["loss"])) for row in rows)):
            loss_failed = True
    elif completed:
        loss_failed = True
    snapshots = committed(OUTPUT / "checkpoint-exports")
    adapter = OUTPUT / "final-adapter"
    if snapshots:
        adapter.mkdir(exist_ok=False)
        source = snapshots[-1][1]
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copyfile(source / name, adapter / name)
        print(f"Selected verified local adapter checkpoint at step {snapshots[-1][0]}", flush=True)
    else:
        print("No verified local adapter checkpoint available", file=sys.stderr, flush=True)

    # The two independent trainer instances both start at step 1. Keep both series,
    # in chronological order, with their original step numbers and one CSV header.
    if CANARY_LOSS.exists():
        canary = CANARY_LOSS.read_bytes()
        if LOSS.exists():
            with LOSS.open("rb") as stream:
                header = stream.readline()
                if canary.splitlines(keepends=True)[0] != header:
                    raise RuntimeError("canary and full loss headers differ")
                full = stream.read()
            LOSS.write_bytes(canary + full)
        else:
            shutil.copyfile(CANARY_LOSS, LOSS)
    for path in OUTPUT.iterdir():
        if path.name in {"loss.csv", "final-adapter"}:
            continue
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
    if not snapshots:
        raise RuntimeError("no final adapter available")
    if completed and (snapshots[-1][0] != 250 or loss_failed):
        raise RuntimeError("completed run lacks the final checkpoint or a complete finite loss log")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "prepare":
        prepare()
    elif mode == "check-canary":
        check_canary()
    elif mode == "entry":
        entry(sys.argv[2])
    elif mode == "recover":
        raise SystemExit(recover())
    elif mode == "finish":
        finish(completed="--completed" in sys.argv[2:])
    else:
        raise SystemExit("unknown C1 guard mode")
