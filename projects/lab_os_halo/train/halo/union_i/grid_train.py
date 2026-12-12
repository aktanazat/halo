"""One-GPU native mixed LoRA continuation on the pinned Halo SFT entrypoint."""
import inspect
import math
import os
from pathlib import Path
import runpy
import time

from safetensors import safe_open
from torch.utils.data import DataLoader
from transformers.trainer_utils import unwrap_peft_model

import f3_train_base as base
import grid_plan as grid

INPUT = Path('/inputs')
OUT = Path('/out')
COLUMN = base.exposures.ROW_ID
require = base.require


def lr_factor(sched, i):
    """LR multiple at 0-based update i. None: constant. hold_linear: 1 before update `hold`, then linear to 0 at STEPS."""
    if sched is None:
        return 1.0
    if sched['kind'] == 'cosine':
        return 0.5 * (1 + math.cos(math.pi * i / grid.STEPS))
    return 1.0 if i < sched['hold'] else (grid.STEPS - i) / (grid.STEPS - sched['hold'])


def model_lora(model):
    """(name, param) LoRA factors: dense PEFT A/B and the native expert factors."""
    from halo.distributed.expert_parallel.moe_layer.expert_lora import expert_lora_layers
    from halo.models.introspection.unwrapping import find_peft_model, unwrap_framework_wrappers

    unwrapped = unwrap_framework_wrappers(model)
    dense = [(n, p) for n, p in find_peft_model(unwrapped).named_parameters() if '.lora_A.default.' in n or '.lora_B.default.' in n]
    return dense, [(f'{ln}.{n}', p) for ln, layer in expert_lora_layers(unwrapped) for n, p in layer.expert_lora_named_params()]


def key_group(key):
    return 'attn' if '.self_attn.' in key else 'mlp'


def lora_groups(dense, expert):
    """Dense factors under self_attn are attn, other dense factors under mlp and every native expert factor are mlp."""
    out = {'attn': [], 'mlp': [], 'other': []}
    for n, p in dense:
        out['attn' if '.self_attn.' in n else 'mlp' if '.mlp.' in n else 'other'].append((n, p))
    out['mlp'] += expert
    return out


def freeze_lora(model, train):
    """Set requires_grad on every LoRA factor: trainable iff its group is in train."""
    groups = lora_groups(*model_lora(model))
    for g, items in groups.items():
        for _, p in items:
            p.requires_grad_(g in train)
    return groups


def freeze_census(groups, train):
    """{group: (total, trainable)}; fails on an unclassified factor, an empty trained group, a frozen group with any
    trainable factor, or a trained group that is not fully trainable."""
    count = {g: (len(v), sum(p.requires_grad for _, p in v)) for g, v in groups.items()}
    require(not groups['other'] and all(groups[g] for g in train) and
            all(count[g] == (len(groups[g]), len(groups[g]) if g in train else 0) for g in count),
            f'LoRA freeze census differs from train_groups {train}: {count}')
    return count


def arm_custody(trainer, plan, arm, deadline):
    class ArmCustody(base.TrainerCallback):
        applied = 0
        pending = []
        saves = []
        early_loss = []

        def on_train_begin(self, args, state, control, model=None, optimizer=None, **kwargs):
            require(base.dist.is_initialized() and base.dist.get_world_size() == 1 and
                    base.torch.cuda.device_count() == 1 and
                    grid.GPU_NAME in base.torch.cuda.get_device_name(0), f'not one isolated {grid.LABEL} GPU')
            parallel = trainer.parallelism_config
            expected = dict(max_steps=grid.STEPS, save_steps=25, save_total_limit=1,
                            per_device_train_batch_size=1, gradient_accumulation_steps=grid.WIDTH,
                            learning_rate=float(arm['learning_rate']), warmup_steps=0, save_only_model=True,
                            seed=grid.V126['seed'], data_seed=grid.V126['data_seed'],
                            resume_from_checkpoint=None)
            require(all(getattr(args, k) == v for k, v in expected.items()) and
                    args.lr_scheduler_type == 'constant_with_warmup' and state.global_step == 0 and
                    state.max_steps == grid.STEPS and parallel.ep_size == 1 and parallel.use_grouped_gemm and
                    not parallel.merge_expert_lora_on_save, 'wrong EP1 mixed continuation arguments')
            # Halo's EP path (ep_layers._install_ep_gradient_checkpointing) installs scoped per-layer checkpointing
            # on the model, then sets BOTH args.gradient_checkpointing and args.activation_checkpointing to False
            # (transformers 5.24.1 mirrors the pair) so Trainer.train() does not add a bare second checkpoint.
            # Checkpointing ON is therefore asserted on the model; the args must read the halo-handed-off state.
            scoped = [m for m in model.modules() if getattr(m, '_gradient_checkpointing_func', None) is not None]
            require(len(scoped) > 0 and all(m.gradient_checkpointing for m in scoped) and
                    args.gradient_checkpointing is False and args.activation_checkpointing is False and
                    (args.gradient_checkpointing_kwargs or {}).get('use_reentrant') is True and
                    (args.activation_checkpointing_kwargs or {}).get('use_reentrant') is True,
                    'EP1 scoped activation checkpointing is not installed')
            abi = base.require_adapter_abi(trainer.model, parallel.expert_lora)
            from halo.distributed.expert_parallel.moe_layer.expert_lora import expert_lora_layers
            from halo.models.introspection.unwrapping import find_peft_model, unwrap_framework_wrappers

            unwrapped = unwrap_framework_wrappers(model)
            peft = find_peft_model(unwrapped)
            trainable = {id(p): p for p in model.parameters() if p.requires_grad}
            train = arm.get('train_groups')
            self.extra = {}
            expert = {id(p) for _, layer in expert_lora_layers(unwrapped) for _, p in layer.expert_lora_named_params()}
            dense = {id(p) for n, p in peft.named_parameters() if '.lora_A.default.' in n or '.lora_B.default.' in n}
            live = expert | dense
            if train is not None:
                groups = lora_groups(*model_lora(model))
                self.extra['freeze_census'] = freeze_census(groups, train)
                live = {id(p) for g in train for _, p in groups[g]}
            require(len(expert) == 120 and len(dense) == 230 and not expert & dense and
                    set(trainable) == live and all(p.is_cuda for p in trainable.values()),
                    'not exactly 230 dense and 120 native expert factors trainable on the isolated GPU')
            native = getattr(optimizer, 'optimizer', optimizer)
            owned = {id(p) for group in native.param_groups for p in group['params']}
            require(not native.state and (owned == set(trainable) or train is not None and set(trainable) <= owned <= expert | dense),
                    'fresh optimizer does not own the exact mixed adapter')
            self.lr_log = []
            if arm.get('lr_schedule') is not None:
                native.register_step_pre_hook(self.set_lr)
            self.optimizer_hook = native.register_step_post_hook(self.record_step)
            with safe_open(str(Path(os.environ['R1_PARENT_ADAPTER_DIR']) / 'adapter_model.safetensors'),
                           framework='pt', device='cpu') as parent:
                self.layout = {k: (parent.get_slice(k).get_shape(), parent.get_slice(k).get_dtype()) for k in parent.keys()}
            self.frozen_keys = [k for k in self.layout if train is not None and key_group(k) not in train]
            require(train is None or {g: sum(key_group(k) == g for k in self.layout) for g in ('attn', 'mlp')} ==
                    {g: len(groups[g]) for g in ('attn', 'mlp')}, 'parent adapter keys do not match the LoRA module groups')
            self.stream = (OUT / 'exposures.jsonl').open('xb', buffering=0)
            self.stream.write(grid.wire({'arm': arm, 'plan_sha256': grid.joint.inputs()['plan']['sha256']}))
            base.publish(OUT / 'pre-update.json', dict(arm=arm, abi=abi, restored_tensors=len(self.layout),
                         schedule=arm['projection_sha256'], optimizer='fresh', scheduler='fresh'))
            return control

        def set_lr(self, optimizer, *_):
            if not getattr(trainer, '_materializing_optimizer_state', False):
                for pg in optimizer.param_groups:
                    pg['lr'] = float(arm['learning_rate']) * lr_factor(arm['lr_schedule'], trainer.state.global_step)

        def record_step(self, optimizer, *_):
            if getattr(trainer, '_materializing_optimizer_state', False):
                return
            lr = float(arm['learning_rate']) * lr_factor(arm.get('lr_schedule'), trainer.state.global_step)
            require(len(self.pending) == grid.WIDTH and {pg['lr'] for pg in optimizer.param_groups} == {lr},
                    'optimizer did not receive an exact window at the arm LR')
            if arm.get('lr_schedule') is not None:
                self.lr_log.append([trainer.state.global_step + 1, lr])
                print(f'GRID_LR update={self.lr_log[-1][0]} lr={lr!r}', flush=True)
            self.applied += 1

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and 'loss' in logs:
                require(math.isfinite(logs['loss']), 'nonfinite logged loss')
                if state.global_step <= 5:
                    require(state.global_step == len(self.early_loss) + 1, 'missing startup update loss')
                    self.early_loss.append(logs['loss'])
            return control

        def on_step_end(self, args, state, control, **kwargs):
            trainer._settle_device_verdict()
            u = state.global_step
            require(time.time() < deadline and self.applied == 1 and self.pending == plan['updates'][u - 1] and
                    trainer._run_steps_skipped == 0 and not trainer.accelerator.optimizer_step_was_skipped,
                    'incomplete, skipped or out-of-order optimizer update')
            self.stream.write(grid.wire(dict(update=u, rows=self.pending, optimizer_applied=1)))
            self.applied = 0
            self.pending = []
            control.should_save = u in grid.SLOTS
            return control

        def on_train_end(self, args, state, control, **kwargs):
            require(state.global_step == grid.STEPS and [s['update'] for s in self.saves] == list(grid.SLOTS),
                    'arm did not finish the full schedule and all held saves')
            self.stream.close()
            self.optimizer_hook.remove()
            base.publish(OUT / 'finished.json', dict(arm=arm, updates=grid.STEPS, placements=grid.STEPS * grid.WIDTH,
                         losses=self.early_loss, saves=self.saves,
                         **self.extra, **({'lr_by_update': self.lr_log} if self.lr_log else {})))
            return control

    return ArmCustody()


# Explicit flex_attention kernel_options for SM12x (torch 2.11 torch/_inductor/kernel/flex/flex_attention.py: forward reads
# BLOCK_M/BLOCK_N at L413-414, backward BLOCK_M1/BLOCK_N1/BLOCK_M2/BLOCK_N2 at L930-933, both read num_warps and
# num_stages at L399-400 and L915-916). Head_dim 256 bf16 tiles sized under the 101376 B shared-memory limit.
SM12X_SLIDING_KERNEL_OPTIONS = {
    'BLOCK_M': 64,
    'BLOCK_N': 32,
    'BLOCK_M1': 32,
    'BLOCK_N1': 32,
    'BLOCK_M2': 32,
    'BLOCK_N2': 32,
    'num_warps': 4,
    'num_stages': 1,
}


def pin_flex_default_kernels():
    # sdpa_flex_sliding passes Inductor an SM100-tuned tile (BLOCK_M 128, BLOCK_N 64, num_stages 2, num_warps 8) for its
    # head_dim-256 layers whenever is_blackwell_gpu() holds (capability >= 10). The RTX PRO 6000 is SM120 with 101376 B of
    # shared memory per block. That tile needs 147456 B (forward), and Inductor's own SM120 default
    # backward tile (64, 64, 64, 64, stages 1) needs 114688 B, so each dies with "No valid triton
    # configs". The F3ePot and rftr6 parents ran on a3-highgpu-8g (SM90), where the predicate is False and
    # flex_attention gets kernel_options=None. Keep that on capability below 12. On SM12x hand the same tuned-path call a
    # smaller tile; the dict is read at call time from the module global. Only the reduction order changes; attention,
    # mask, window, dtype and loss are untouched.
    import torch
    from halo.models.attention import sdpa_flex_sliding

    if torch.cuda.get_device_capability(int(os.environ.get('LOCAL_RANK', '0')))[0] >= 12:
        sdpa_flex_sliding._SM100_SLIDING_KERNEL_OPTIONS = dict(SM12X_SLIDING_KERNEL_OPTIONS)
    else:
        sdpa_flex_sliding.is_blackwell_gpu = lambda: False


def main():
    pin_flex_default_kernels()
    document, plan = grid.verify_grid(INPUT / 'grid.json', INPUT / 'exposures.json')
    arm, = (a for a in document['arms'] if a['tag'] == os.environ['GRID_ARM'])
    plan = grid.joint.arm_plan(plan, arm['tag'])
    deadline = int(os.environ['GRID_DEADLINE'])
    cls = base.DistributedSFTTrainer
    base.load_restore()
    base.install_chunked_head()
    chunked_loss = base.checkpointed_head_loss
    expected_items = None
    normalized_loss = None

    def checked_head(model, hidden, labels, num_items_in_batch=None, **kwargs):
        require(expected_items is not None and num_items_in_batch == expected_items,
                'Gemma did not receive the shifted supervised window denominator')
        return chunked_loss(model, hidden, labels, num_items_in_batch, **kwargs)

    base.checkpointed_head_loss = checked_head
    source_ids = plan['source_row_ids']
    base.preserve_row_identity(plan, source_ids)
    train, step, batches, compute = cls.train, cls.training_step, cls.get_batch_samples, cls.compute_loss

    def train_once(self, *args, **kwargs):
        self.grid_custody = arm_custody(self, plan, arm, deadline)
        self.callback_handler.callbacks.insert(0, self.grid_custody)
        # transformers 5.24.1 Trainer.__init__ reads Gemma4ForConditionalGeneration.accepts_loss_kwargs (False) before the
        # forward signature, so the flag is False although install_chunked_head's forward takes **kwargs and consumes
        # num_items_in_batch. Set it only for a **kwargs forward on this single-process run; checked_head
        # (live wrapper, exact denominator) and train_step (no other loss scale) still verify every micro-step.
        forward = unwrap_peft_model(self.accelerator.unwrap_model(self.model)).forward
        require(any(
                    p.kind is inspect.Parameter.VAR_KEYWORD for p in inspect.signature(forward).parameters.values()) and
                self.accelerator.num_processes == 1 and self.args.n_gpu <= 1 and self.get_tp_size() == 1,
                'Gemma forward cannot take the window denominator on a single-process run')
        self.model_accepts_loss_kwargs = True
        require(self.model_accepts_loss_kwargs, 'expected Trainer to pass the window loss denominator')
        if arm.get('train_groups') is not None:  # before restore and the fresh optimizer, which only owns requires_grad factors
            freeze_lora(self.model, arm['train_groups'])
        return train(self, *args, **kwargs)

    def loader(self):
        ds, params = self._loader_params(self.train_dataset, 1, 'training')
        require(list(ds[COLUMN]) == source_ids and self.parallelism_config.data_parallel_size == 1 and
                not self._dataset_presharded and not self.args.remove_unused_columns and
                self.args.dataloader_num_workers == 0, 'SDK dropped, permuted or presharded audited rows')
        render = params['collate_fn']
        positions = {s: i for i, s in enumerate(source_ids)}

        def collate(rows):
            row = positions[rows[0].pop(COLUMN)]
            batch = render(rows)
            labels = batch['labels']
            require(labels.shape == batch['input_ids'].shape and labels.shape[0] == len(rows) == 1 and
                    labels.shape[1] <= grid.V126['max_length'] and
                    ('pixel_values' in batch) == (plan['classes'][row] == 'replay_vision'),
                    'SDK modality, geometry or expanded hard cap differs')
            n = int(labels[:, 1:].ne(-100).sum().item())
            require(n > 0, 'scheduled row has no causal-shifted completion labels')
            batch[COLUMN] = row
            batch['_grid_tokens'] = n
            return batch

        params['collate_fn'] = collate
        params['sampler'] = [i for update in plan['updates'] for i in update]
        return self._prepare_dataloader(DataLoader(ds, **params), num_processes=1, process_index=0)

    def get_batches(self, iterator, *args, **kwargs):
        samples, _ = batches(self, iterator, *args, **kwargs)
        if not samples:  # Epoch-end probe.
            return samples, None
        require(len(samples) == grid.WIDTH, 'partial gradient accumulation window')
        return samples, sum(v.pop('_grid_tokens') for v in samples)

    def train_step(self, model, inputs, num_items_in_batch=None):
        nonlocal expected_items, normalized_loss
        pending = self.grid_custody.pending
        u = self.state.global_step
        require(time.time() < deadline and u < grid.STEPS and len(pending) < grid.WIDTH and
                type(num_items_in_batch) is int and num_items_in_batch > 0 and
                self.current_gradient_accumulation_steps == grid.WIDTH, 'wrong live gradient accumulation window')
        row = inputs.pop(COLUMN)
        require(type(row) is int and row == plan['updates'][u][len(pending)], 'incorrect scheduled row before forward')
        pending.append(row)
        expected_items, normalized_loss = num_items_in_batch, None
        result = step(self, model, inputs, num_items_in_batch)
        require(normalized_loss is not None and base.torch.equal(result.detach(), normalized_loss),
                'Trainer applied an unexpected post-loss gradient-accumulation scale')
        expected_items, normalized_loss = None, None
        return result

    def loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        nonlocal normalized_loss
        scalar, outputs = compute(self, model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch)
        require(outputs.get('r1_head_metrics') is not None and scalar.isfinite().item(),
                'missing finite chunked completion-only loss before backward')
        normalized_loss = scalar.detach()
        return (scalar, outputs) if return_outputs else scalar

    cls.train, cls.get_train_dataloader, cls.get_batch_samples, cls.training_step, cls.compute_loss = (
        train_once, loader, get_batches, train_step, loss)
    runpy.run_path(str(base.SDK_ENTRY), run_name='__main__')


if __name__ == '__main__':
    main()
