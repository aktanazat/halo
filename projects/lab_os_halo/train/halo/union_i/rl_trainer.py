"""Adapt the byte-pinned grid trainer to the sealed Union-I schedule.

All instruments, data and replays are simulated. No real hardware was used.
"""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import rl_rows
from trainer_bridge import check_source, guard_checkpoint_writes, output_save

need = rl_rows.need


def verify_file(path, pin):
    need(isinstance(pin, dict) and set(pin) == {'sha256', 'bytes'} and
         isinstance(pin['sha256'], str) and len(pin['sha256']) == 64 and
         all(c in '0123456789abcdef' for c in pin['sha256']) and
         type(pin['bytes']) is int and pin['bytes'] > 0 and not path.is_symlink(),
         'invalid staged input pin')
    digest = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    need(digest.hexdigest() == pin['sha256'] and size == pin['bytes'],
         f'staged input does not match pin: {path}')


def main():
    check_source(Path('/job'))
    import f3_train_base as base
    import grid_plan as grid
    import grid_train as trainer
    guard_checkpoint_writes(base.DistributedSFTTrainer, base.OUT / 'checkpoints')

    device = base.torch.cuda
    need(device.device_count() == 1 and 'A100' in device.get_device_name(0) and
         device.get_device_properties(0).total_memory >= 79000 * 1024 * 1024,
         'RLPush training requires one isolated A100 80 GB')
    grid.GPU_NAME = 'A100'
    tag = os.environ['GRID_ARM']
    contract_path = Path('/inputs/rl-contract.json')
    need(not contract_path.is_symlink(), 'staged contract is a symlink')
    contract = json.loads(contract_path.read_bytes())
    need(contract.get('release') == 'union-i', 'staged contract belongs to a different release')
    expected, plan, mix = contract['expected'], contract['plan'], contract['mix']
    selected = expected['arm']
    need(selected['tag'] == tag, 'staged contract belongs to a different cell')
    plan_path = Path('/inputs/exposures.json')
    raw_path = Path('/inputs/mix.raw.jsonl')
    mix_path = Path('/inputs/mix.jsonl')
    need(contract['source_plan_pin']['sha256'] == expected['source_projection_sha256'],
         'source projection does not match the sealed arm')
    need(contract['source_mix_pin']['sha256'] == os.environ['R1_MIX_SHA256'], 'source mix does not match the launch pin')
    verify_file(plan_path, contract['source_plan_pin'])
    verify_file(raw_path, contract['source_mix_pin'])
    verify_file(mix_path, contract['staged_mix_pin'])
    need(json.loads(plan_path.read_bytes()) == plan, 'staged plan differs from its pinned bytes')
    need(expected['steps'] == mix['steps'] and expected['gradient_accumulation'] == mix['gradient_accumulation'],
         'sealed arm differs from the sealed mix')
    rl_rows.check_mix(mix, 4000, 200)
    rl_rows.check_plan(plan, mix)
    need(rl_rows.schedule_sha(plan) == expected['plan_sha256'], 'sealed schedule differs')
    rl_rows.check_staged_mix(raw_path, mix_path, plan)
    # The legacy loader uses this label only to assert whether the batch has pixels. check_plan refuses
    # replay_vision, so every class here is text; own rows take the label of a text replay row.
    modality = {'self_text': 'replay_text', 'teacher': 'teacher', 'replay_text': 'replay_text'}
    plan = plan | {'classes': [modality[c] for c in plan['classes']]}
    document = {'arms': [selected]}

    def verify(grid_path, path):
        need(Path(grid_path) == Path('/inputs/grid.json') and path == plan_path,
             'unexpected legacy control paths')
        return document, suffix

    def project(given, requested):
        need(given is suffix and requested == tag, 'unexpected legacy arm projection')
        return suffix

    steps, slots, suffix = expected['steps'], expected['save_updates'], plan
    grid.STEPS, grid.WIDTH, grid.SLOTS = steps, expected['gradient_accumulation'], tuple(slots)
    grid.V126 = dict(grid.V126, steps=grid.STEPS, grad_accum=grid.WIDTH, saves=list(grid.SLOTS),
                     seed=expected['seed'], data_seed=expected['data_seed'])
    grid.verify_grid = verify
    grid.joint = SimpleNamespace(arm_plan=project, inputs=lambda: {'plan': {'sha256': expected['plan_sha256']}})
    original = trainer.arm_custody

    def bind_custody(trainer_obj, projection, arm_, deadline):
        instance = original(trainer_obj, projection, arm_, deadline)

        def on_save(args, state, control, **kwargs):
            output_save(instance, base, trainer, grid, arm_, state.global_step)
            return control

        instance.on_save = on_save

        class ExactSaveGate(base.TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                control.should_save = state.global_step in grid.SLOTS
                return control

        trainer_obj.callback_handler.callbacks.append(ExactSaveGate())
        return instance

    trainer.arm_custody = bind_custody
    try:
        trainer.main()
    finally:
        if base.dist.is_initialized():
            base.dist.destroy_process_group()


if __name__ == '__main__':
    main()
