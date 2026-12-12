"""Keep the historical checkpoint guard and archive format, with local custody.

All instruments, data and replays are simulated. No real hardware was used.
"""
import json
import os
from pathlib import Path
import shutil

from rl_rows import need

ADAPTER_ARCHIVE_BYTES = 974_694_400
SAVE_FREE_BYTES = 2 * ADAPTER_ARCHIVE_BYTES + (1 << 30)


def check_source(root):
    need(root.resolve() == Path(__file__).resolve().parent, 'wrong staged trainer root')


def guard_checkpoint_writes(trainer_cls, checkpoint_root):
    """Refuse before the trainer writes either copy of a local save."""
    save = trainer_cls._save_checkpoint

    def guarded(self, model, trial, *args, **kwargs):
        directory = Path(self._get_output_dir(trial)).resolve()
        if directory != checkpoint_root.resolve():
            raise ValueError('trainer checkpoint output differs from the guarded scratch path')
        directory.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(directory).free
        if free < SAVE_FREE_BYTES:
            raise OSError(f'checkpoint scratch on {directory} has {free} free bytes; requires {SAVE_FREE_BYTES} before save')
        print(f'Checkpoint scratch {directory}: {free} free bytes before save.', flush=True)
        return save(self, model, trial, *args, **kwargs)

    trainer_cls._save_checkpoint = guarded


def output_save(instance, base, trainer, grid, arm, update):
    expected_losses = min(5, grid.STEPS)
    base.require(len(instance.saves) < len(grid.SLOTS) and update == grid.SLOTS[len(instance.saves)] and
                 len(instance.early_loss) == expected_losses, 'wrong checkpoint slot or missing startup loss')
    adapter = base.OUT / 'checkpoints' / f'checkpoint-{update}' / 'adapter_model.safetensors'
    with trainer.safe_open(str(adapter), framework='pt', device='cpu') as saved:
        base.require(instance.layout == {key: (saved.get_slice(key).get_shape(), saved.get_slice(key).get_dtype())
                                         for key in saved.keys()}, 'saved adapter ABI differs from parent')
        if instance.frozen_keys:
            parent_path = Path(os.environ['R1_PARENT_ADAPTER_DIR']) / 'adapter_model.safetensors'
            with trainer.safe_open(str(parent_path), framework='pt', device='cpu') as parent:
                changed = [key for key in instance.frozen_keys
                           if not base.torch.equal(saved.get_tensor(key), parent.get_tensor(key))]
            base.require(not changed, f'frozen LoRA factors changed: {changed[:3]}')
    with (base.OUT / f'step-{update}-exposures.jsonl').open('xb') as stream:
        stream.write((base.OUT / 'exposures.jsonl').read_bytes())
        stream.flush()
        os.fsync(stream.fileno())
    base.archive(update, model_only=True)
    archive = base.OUT / f'step-{update}-adapter.tar'
    complete = json.loads(archive.with_suffix('.tar.complete').read_bytes())
    with archive.open('rb') as stream:
        os.fsync(stream.fileno())
    need(archive.stat().st_size == complete['bytes'] and base.digest(archive) == complete['sha256'],
         'local archive readback differs from the saved checkpoint')
    receipt = dict(arm=arm['tag'], update=update, adapter=complete)
    base.publish(archive.with_suffix('.tar.custody.json'), receipt)
    directory = os.open(base.OUT, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    instance.saves.append(receipt)
    shutil.rmtree(base.OUT / 'checkpoints' / f'checkpoint-{update}')
