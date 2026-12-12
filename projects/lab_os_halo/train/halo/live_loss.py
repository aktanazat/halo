"""Run the pinned Halo SFT script and keep a live per-step loss CSV beside the run outputs.

launch.sh starts this file under torch.distributed.run in place of ``scripts/training/sft.py``
when ``HALO_LIVE_LOSS=1``. It checks the staged source against the hashes pinned in
``halo_source.py``, registers one ``TrainerCallback`` and then runs the unmodified script as
``__main__``.

``runpod-output/loss.csv`` has the columns ``step,loss,lr,time``. Rank 0 rewrites the whole file
atomically on every training log, so a reader sees only complete rows:

* ``step`` is ``TrainerState.global_step`` when ``Trainer.log`` ran,
* ``loss`` and ``lr`` are the ``loss`` and ``learning_rate`` entries of that log dict, which is
  Halo's reported loss after its own gradient-window scaling (not a raw per-batch loss),
* ``time`` is the UTC wall clock of that log call, ISO 8601 with milliseconds and a ``Z`` suffix.

Evaluation logs carry ``eval_loss``, not ``loss``, and write no row. A failure in the callback is
printed, noted in ``runpod-output/live-loss-failure.txt`` and stops further rows; it never stops
training. The pod holds no Blob credential: ``live_loss_sync.py`` copies this file from the
controller.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import os
import runpy
import sys
from pathlib import Path

import halo_source

FIELDS = ("step", "loss", "lr", "time")
LOSS_PATH = Path("runpod-output/loss.csv")
FAILURE_PATH = Path("runpod-output/live-loss-failure.txt")
SFT_SCRIPT = "scripts/training/sft.py"
SOFT_ERRORS = (OSError, ValueError, TypeError, KeyError, ArithmeticError, ImportError)


def timestamp(moment: dt.datetime | None = None) -> str:
    moment = moment or dt.datetime.now(dt.UTC)
    return moment.astimezone(dt.UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def record_failure(reason: str, path: Path = FAILURE_PATH) -> None:
    message = f"live loss stopped: {reason}"
    print(message, file=sys.stderr, flush=True)
    with contextlib.suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(message + "\n", encoding="utf-8")


class LossLog:
    """Whole-file atomic CSV: the header exists from creation, each append republishes it."""

    def __init__(self, path: Path):
        self.path = path
        self.rows: list[str] = []
        self.last_step = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"{path} already exists; refusing to overwrite a previous log")
        self._publish()

    def append(self, step: int, loss: float, lr: float, when: str) -> None:
        if isinstance(step, bool) or not isinstance(step, int) or step < self.last_step:
            raise ValueError(f"step {step!r} does not follow step {self.last_step}")
        self.rows.append(f"{step},{float(loss)!r},{float(lr)!r},{when}\n")
        self.last_step = step
        self._publish()

    def _publish(self) -> None:
        temp = self.path.with_name(self.path.name + ".tmp")
        with temp.open("w", encoding="utf-8", newline="") as stream:
            stream.write(",".join(FIELDS) + "\n")
            stream.writelines(self.rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, self.path)


def make_callback(log: LossLog):
    from transformers import TrainerCallback

    class LiveLossCallback(TrainerCallback):
        """Taps the dict ``Trainer.log`` passes to every callback after Halo's own mixins."""

        def __init__(self):
            self.stopped = False

        def on_log(self, args, state, control, logs=None, **kwargs):
            if self.stopped or not state.is_world_process_zero or not logs or "loss" not in logs:
                return
            try:
                log.append(state.global_step, logs["loss"], logs["learning_rate"], timestamp())
            except SOFT_ERRORS as error:
                self.stopped = True
                record_failure(f"{type(error).__name__}: {error}")

    return LiveLossCallback


def install(log: LossLog) -> None:
    """Add the callback to the list ``Trainer.__init__`` copies for every trainer it builds."""
    import transformers.trainer as hf_trainer

    callbacks = hf_trainer.DEFAULT_CALLBACKS
    if not isinstance(callbacks, list):
        raise TypeError("transformers.trainer.DEFAULT_CALLBACKS is not a list")
    callbacks.append(make_callback(log))


def main(argv: list[str]) -> None:
    if len(argv) != 2:
        raise SystemExit("usage: live_loss.py CONFIG.yaml")
    source = os.environ.get("HALO_SOURCE_ROOT")
    if not source:
        raise SystemExit("HALO_SOURCE_ROOT is not set")
    root = Path(source)
    halo_source.verify_source(root)
    script = (root / SFT_SCRIPT).resolve(strict=True)
    if int(os.environ.get("RANK", "0")) == 0:
        try:
            install(LossLog(LOSS_PATH))
        except SOFT_ERRORS as error:
            record_failure(f"could not start: {type(error).__name__}: {error}")
    # Match `python sft.py`: the script's own directory, not this one, leads sys.path.
    sys.path[0] = str(script.parent)
    sys.argv = [str(script), argv[1]]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main(sys.argv)
