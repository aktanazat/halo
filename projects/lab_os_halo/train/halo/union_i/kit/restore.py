"""Restore the pinned B100 adapter before Trainer creates fresh optimizer state."""
import os


def install():
    import torch
    from halo.checkpoint.adapters import read_adapter_file
    from halo.checkpoint.parallel.adapters import gather_adapter_state, restore_adapters
    from halo.distributed.expert_parallel.moe_layer.expert_lora import gather_expert_lora_adapters
    from halo.models.introspection.unwrapping import (
        find_peft_model,
        unwrap_framework_wrappers,
        unwrap_toolkit_wrappers,
    )
    from halo.runtime.consensus import reject_across_ranks
    from halo.runtime.ranks import is_global_main_process
    from halo.trainers.sft import DistributedSFTTrainer
    from transformers import TrainerCallback

    class EarlyLossGate(TrainerCallback):
        def __init__(self):
            self.losses = {}

        def on_log(self, args, state, control, logs=None, **kwargs):
            import math

            if not logs or 'loss' not in logs or state.global_step > 5:
                return control
            step = state.global_step
            value = float(logs['loss'])
            if step not in range(1, 6) or step in self.losses or not math.isfinite(value):
                raise RuntimeError('invalid early R1 training loss')
            self.losses[step] = value
            if step == 5:
                if set(self.losses) != set(range(1, 6)):
                    raise RuntimeError('missing early R1 training loss')
                print('R1_EARLY_LOSS_PASS steps=5', flush=True)
            return control

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step >= 6 and set(self.losses) != set(range(1, 6)):
                raise RuntimeError('R1 early loss gate did not complete')
            return control

    original = DistributedSFTTrainer.train

    def train(self, *args, **kwargs):
        if args or kwargs.get('resume_from_checkpoint'):
            raise RuntimeError('R1 prohibits checkpoint resume and positional train arguments')
        if self.optimizer is not None or self.lr_scheduler is not None:
            raise RuntimeError('R1 requires a fresh optimizer and scheduler')
        checkpoint = os.environ['R1_PARENT_ADAPTER_DIR']
        loaded = restore_adapters(checkpoint, self.model, is_cp_mode=False)
        if not loaded:
            raise RuntimeError('R1 B100 adapter was not restored')
        unwrapped = unwrap_framework_wrappers(self.model)
        peft = find_peft_model(unwrapped)
        if peft is None:
            raise RuntimeError('R1 attention adapter missing')
        main = is_global_main_process()
        attention = gather_adapter_state(peft, retain=main)
        expert = gather_expert_lora_adapters(unwrap_toolkit_wrappers(unwrapped), retain=main)
        problem = None
        if main:
            try:
                expected = read_adapter_file(loaded)
                overlap = set(attention) & set(expert)
                actual = {**attention, **expert}
                if overlap or not attention or not expert or set(actual) != set(expected):
                    raise ValueError('B100 adapter tensor coverage differs')
                if len(actual) != 350:
                    raise ValueError('B100 adapter tensor count differs from 350')
                for name in sorted(expected):
                    if actual[name].dtype != expected[name].dtype:
                        raise ValueError('adapter dtype mismatch: ' + name)
                    actual_tensor = actual[name].detach().cpu().reshape(-1).to(torch.float64)
                    expected_tensor = expected[name].detach().cpu().reshape(-1).to(torch.float64)
                    if (actual_tensor.shape != expected_tensor.shape or
                            not torch.isfinite(actual_tensor).all() or
                            not torch.isfinite(expected_tensor).all()):
                        raise ValueError('adapter shape or finiteness mismatch: ' + name)
                    if not actual_tensor.numel():
                        raise ValueError('empty adapter tensor: ' + name)
                    indices = torch.linspace(
                        0, actual_tensor.numel() - 1,
                        min(33, actual_tensor.numel()), dtype=torch.long,
                    )
                    if (not torch.isclose(actual_tensor.sum(), expected_tensor.sum(), rtol=1e-6, atol=0).item() or
                            not torch.isclose(
                                actual_tensor[indices], expected_tensor[indices],
                                rtol=1e-6, atol=0,
                            ).all().item()):
                        raise ValueError('adapter value mismatch: ' + name)
                print(f'R1_B100_RESTORE_PASS tensors=350 attention={len(attention)} expert={len(expert)} '
                      f'dtypes={sorted({str(tensor.dtype) for tensor in actual.values()})}', flush=True)
            except Exception as exc:
                problem = type(exc).__name__ + ': ' + str(exc)
        reject_across_ranks(problem, 'R1 B100 restore parity', ValueError)
        self.add_callback(EarlyLossGate())
        return original(self, *args, **kwargs)

    DistributedSFTTrainer.train = train
