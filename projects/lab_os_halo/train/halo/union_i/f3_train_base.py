"""Historical Gemma loss, warm adapter restore and model-only archive helpers.

All instruments, data and replays are simulated. No real hardware was used.
"""
import hashlib
import importlib.util
import json
import math
import os
from functools import wraps
import tarfile
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from safetensors import safe_open
from transformers import TrainerCallback
from halo.trainers.sft import DistributedSFTTrainer

import exposures

HERE = Path(__file__).resolve().parent
SDK_ENTRY = Path('/work/sdk/scripts/training/sft.py')
OUT = Path('/out')


def load_restore():
    spec = importlib.util.spec_from_file_location('r1_restore', HERE / 'kit' / 'restore.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.install()


def require(value, message):
    if not value:
        raise RuntimeError(message)


def checkpointed_head_loss(model, hidden, labels, num_items_in_batch=None, *, chunk_tokens=256):
    """Gemma 4 NLL without a full sequence-by-vocabulary activation."""
    from torch.utils.checkpoint import checkpoint
    from trl.trainer.utils import entropy_from_logits

    config = model.config.get_text_config()
    require(hidden.shape[:2] == labels.shape and 0 < chunk_tokens <= 4096,
            'R1 chunked NLL requires unsliced Gemma 4 hidden states and labels')
    targets = labels[:, 1:]
    # Ignored positions have zero loss, zero gradient and zero metric weight. Select
    # once before projection; the original shift never crosses sequence boundaries.
    supervised = targets.ne(-100)
    h = hidden[:, :-1][supervised]
    y = targets[supervised]

    def chunk(states, targets):
        logits = model.lm_head(states)
        cap = config.final_logit_softcapping
        if cap is not None:
            # Preserve the three operations in the head dtype, *before* CE upcasts.
            logits = torch.tanh(logits / cap) * cap
        with torch.no_grad():
            correct = (logits.argmax(-1) == targets).sum()
            entropy = entropy_from_logits(logits.float()).sum()
        # Unit denominator selects the same pinned CE backend in sum mode.
        ce = model.loss_function(logits, None, config.vocab_size,
                                 shift_labels=targets, num_items_in_batch=1)
        return ce, correct, entropy

    loss = h[:0].sum(dtype=torch.float32)
    correct = y.new_zeros(())
    entropy = loss.detach().new_zeros(())
    for start in range(0, y.numel(), chunk_tokens):
        stop = start + chunk_tokens
        ce, hits, nats = checkpoint(chunk, h[start:stop], y[start:stop], use_reentrant=False,
                                    preserve_rng_state=False)
        loss = loss + ce
        correct += hits
        entropy += nats
    denominator = y.numel() if num_items_in_batch is None else num_items_in_batch
    if torch.is_tensor(denominator):
        denominator = denominator.to(loss.device)
    return loss / denominator, (correct, entropy, y.numel())


def install_chunked_head():
    from halo.trainers import sft
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4CausalLMOutputWithPast, Gemma4ForConditionalGeneration,
    )

    original_forward = Gemma4ForConditionalGeneration.forward
    original_metrics = sft._record_loss_metrics

    @dataclass
    class ChunkedOutput(Gemma4CausalLMOutputWithPast):
        r1_head_metrics: tuple | None = None

    @wraps(original_forward)
    def forward(self, input_ids=None, *, labels=None, logits_to_keep=0, **kwargs):
        if not self.training or labels is None:
            return original_forward(self, input_ids=input_ids, labels=labels,
                                    logits_to_keep=logits_to_keep, **kwargs)
        require(type(logits_to_keep) is int and logits_to_keep == 0 and
                kwargs.pop('return_dict', True) is not False and
                kwargs.get('shift_labels') is None and kwargs.get('ignore_index', -100) == -100,
                'R1 chunked NLL expects the audited full-sequence Gemma 4 training route')
        outputs = self.model(input_ids=input_ids, labels=labels, logits_to_keep=0, return_dict=True, **kwargs)
        loss, metrics = checkpointed_head_loss(self, outputs.last_hidden_state, labels,
                                               kwargs.get('num_items_in_batch'))
        return ChunkedOutput(
            loss=loss, cache=outputs.cache, hidden_states=outputs.hidden_states, attentions=outputs.attentions,
            image_outputs=outputs.image_outputs, shared_kv_states=outputs.shared_kv_states,
            router_logits=outputs.router_logits, r1_head_metrics=metrics,
        )

    @wraps(original_metrics)
    def record(metrics, outputs, inputs, labels, cp_shard, *, training):
        original_metrics(metrics, outputs, inputs, labels, cp_shard, training=training)
        head = outputs.get('r1_head_metrics') if isinstance(outputs, dict) else None
        if head is not None:
            require(cp_shard is None and training, 'R1 chunked NLL metrics require ordinary EP8 training')
            correct, entropy, tokens = head
            metrics.fraction('mean_token_accuracy', correct, tokens)
            metrics.fraction('entropy', entropy, tokens)

    Gemma4ForConditionalGeneration.forward = forward
    sft._record_loss_metrics = record


def require_adapter_abi(model, expert_spec):
    from halo.checkpoint.adapters import read_adapter_config, write_mixed_adapter_config
    from halo.checkpoint.weights_source import weights_read_at
    from halo.models.introspection.unwrapping import find_peft_model, unwrap_framework_wrappers

    peft = find_peft_model(unwrap_framework_wrappers(model))
    require(peft is not None and peft.active_adapters == ['default'] and expert_spec is not None,
            'R1 expected one restored mixed PEFT/EP adapter')
    expected = read_adapter_config(os.environ['R1_PARENT_ADAPTER_DIR'])
    # Compare the same hybrid format the SDK saves, not the seven pre-split YAML targets.
    with TemporaryDirectory() as directory:
        write_mixed_adapter_config(peft.peft_config['default'], expert_spec, directory)
        actual = read_adapter_config(directory)
    actual['revision'] = weights_read_at(peft) or actual['revision']
    for config in (actual, expected):
        config.pop('base_model_name_or_path')  # Host-local cache path; the revision is still checked.
        for field in ('target_modules', 'exclude_modules'):
            if isinstance(config[field], list):
                config[field] = sorted(config[field])
    different = sorted(key for key in actual.keys() | expected.keys()
                       if key not in actual or key not in expected or actual[key] != expected[key])
    require(not different, 'R1 adapter ABI differs from the pinned parent: ' + ', '.join(different))
    return dict(target_modules=actual['target_modules'], modules_to_save=actual['modules_to_save'],
                r=actual['r'], lora_alpha=actual['lora_alpha'], lora_dropout=actual['lora_dropout'],
                ep_expert_lora=actual['ep_expert_lora'])


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()


def publish(path, value):
    temporary = path.with_name(path.name + '.part')
    with temporary.open('x', encoding='ascii', newline='\n') as stream:
        stream.write(json.dumps(value, sort_keys=True, separators=(',', ':')) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.rename(path)


def archive(step, *, model_only):
    checkpoint = Path('/out/checkpoints') / f'checkpoint-{step}'
    filenames = ('trainer_state.json', 'adapter_config.json', 'adapter_model.safetensors')
    paths = [checkpoint / name for name in filenames]
    require(all(path.is_file() and not path.is_symlink() and path.stat().st_size > 0 for path in paths),
            'saved R1 checkpoint is missing an adapter member')
    require(paths[0].stat().st_size <= 2 << 20, 'trainer_state.json exceeds the 2 MiB archive limit')
    state = json.loads(paths[0].read_bytes())
    require(state.get('global_step') == step, 'saved trainer step differs from custody slot')
    if model_only:
        loss = [entry['loss'] for entry in state['log_history'] if entry.get('step') == step and 'loss' in entry]
        require(len(loss) == 1 and type(loss[0]) in (float, int) and math.isfinite(loss[0]),
                'F3c saved trainer loss is missing or nonfinite')
    with safe_open(str(paths[2]), framework='pt', device='cpu') as adapter:
        require(len(adapter.keys()) == 350, 'saved adapter does not contain 350 B100 factors')
    destination = OUT / f'step-{step}-adapter.tar'
    temporary = destination.with_suffix('.tar.part')
    with tarfile.open(temporary, 'x', format=tarfile.USTAR_FORMAT) as tar:
        for name, path in zip(filenames, paths):
            member = tarfile.TarInfo(f'checkpoint-{step}/{name}')
            member.size = path.stat().st_size
            member.mode = 0o644
            with path.open('rb') as stream:
                tar.addfile(member, stream)
    temporary.rename(destination)
    complete = dict(step=step, actual_step=state['global_step'], sha256=digest(destination),
                    bytes=destination.stat().st_size)
    if model_only:
        complete.update(saved_loss=loss[0])
    publish(destination.with_suffix('.tar.complete'), complete)


def preserve_row_identity(plan, source_ids):
    from halo.entrypoints import data_setup

    prepare = data_setup.prepare_vlm_dataset
    column = exposures.ROW_ID

    def keep_in_vision(ds, *args, keep=(), **kwargs):
        train = ds['train']
        require(list(train[column]) == source_ids and
                all(exposures.has_images(images, prompt) == (kind == 'replay_vision') for images, prompt, kind in
                    zip(train['images'], train['prompt'], plan['classes'], strict=True)),
                'SDK changed raw identities, modalities or canonical ordering')
        return prepare(ds, *args, keep=(*keep, column), **kwargs)

    data_setup.prepare_vlm_dataset = keep_in_vision
