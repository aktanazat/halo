"""Replay the Union-I continuation from approved, hash-pinned local inputs.

All instruments, data and replays are simulated. No real hardware was used.
"""
from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import time

import rl_rows as rows
from rl_trainer import verify_file

HERE = Path(__file__).resolve().parent


def command(recipe, python='python'):
    arm = recipe['expected']
    return [python, '-B', '-m', 'torch.distributed.run', '--nnodes=1', '--nproc_per_node=1',
            '--rdzv_backend=static', '--master_addr=127.0.0.1', '--master_port=29500',
            '/job/rl_trainer.py', '/job/' + recipe['halo_config'], '--expert_parallel_size=1',
            '--use_grouped_gemm=true', f"--gradient_accumulation_steps={arm['gradient_accumulation']}",
            f"--max_steps={arm['steps']}", '--save_steps=25', '--save_total_limit=1',
            '--save_only_model=true', f"--warmup_steps={arm['warmup_steps']}",
            f"--learning_rate={arm['arm']['learning_rate']}"]


def unpack_sdk(archive, destination):
    seen = set()
    with tarfile.open(archive, 'r|') as source:
        for member in source:
            relative = PurePosixPath(member.name)
            if not relative.parts or not (relative.parts[0] == 'halo' or
                                           relative.parts == ('scripts', 'training', 'sft.py')):
                continue
            rows.need(not relative.is_absolute() and '..' not in relative.parts and
                      relative not in seen and (member.isdir() or member.isfile()), 'invalid pinned Halo archive member')
            seen.add(relative)
            path = destination.joinpath(*relative.parts)
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as incoming, path.open('xb') as outgoing:
                    shutil.copyfileobj(incoming, outgoing, 1 << 20)
    rows.need((destination / 'scripts/training/sft.py').is_file() and (destination / 'halo').is_dir(),
              'pinned Halo archive lacks its SFT entry or package')


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def stage(recipe, assets, work):
    pins, arm = recipe['pins'], recipe['expected']
    inputs = work / 'inputs'
    inputs.mkdir()
    for key, leaf in (('mix', 'mix.raw.jsonl'), ('plan', 'exposures.json')):
        path = inputs / leaf
        pin = pins[key]
        src = assets / leaf
        rows.need(src.stat().st_size == int(pin['bytes']), f'{leaf} extent differs from the training input')
        shutil.copyfile(src, path)
        verify_file(path, pin | {'bytes': int(pin['bytes'])})
    plan_path, raw_path = inputs / 'exposures.json', inputs / 'mix.raw.jsonl'
    plan = rows.parse_unique(plan_path.read_bytes())
    rows.need(rows.schedule_sha(plan) == arm['plan_sha256'], 'training schedule digest differs')
    counts = Counter(i for window in plan['updates'] for i in window)
    repeat = recipe['mix']['repeat_factor']
    mix = recipe['mix'] | {'extra_repeats': {str(i): n - repeat for i, n in counts.items() if n > repeat}}
    rows.check_mix(mix, 4000, 200)
    rows.check_plan(plan, mix)
    staged = rows.stage_mix(raw_path, inputs / 'mix.jsonl', plan)
    contract = dict(release='union-i', disclosure=recipe['disclosure'], mix=mix, expected=arm, plan=plan,
                    source_plan_pin=pins['plan'], source_mix_pin=pins['mix'] | {'bytes': int(pins['mix']['bytes'])},
                    staged_mix_pin=staged)
    (inputs / 'rl-contract.json').write_bytes(rows.wire(contract))
    sdk = assets / 'halo-sdk.tar'
    rows.need(file_sha(sdk) == recipe['sdk']['tar_sha256'], 'Halo SDK archive differs')
    unpack_sdk(sdk, work / 'sdk')
    for name, pin in recipe['parent']['files'].items():
        verify_file(assets / 'parent' / name, pin)
    base = recipe['base']
    snapshot = work / 'models' / 'hub' / ('models--' + base['model'].replace('/', '--')) / 'snapshots' / base['revision']
    snapshot.mkdir(parents=True)
    for name, expected in base['files'].items():
        path = assets / 'base' / name
        rows.need(file_sha(path) == expected, f'base model file differs: {name}')
        (snapshot / name).symlink_to(path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, default=Path('/assets'))
    parser.add_argument('--output', type=Path, default=Path('/out'))
    parser.add_argument('--dry-run', action='store_true', help='print the command and pins; do not stage files or use a GPU')
    args = parser.parse_args()
    recipe = json.loads((HERE / 'recipe.json').read_bytes())
    manifest = json.loads((HERE / 'source-pins.json').read_bytes())
    for name, pin in manifest['files'].items():
        rows.need(file_sha(HERE / name) == pin['portable'], f'portable recipe source differs: {name}')
    if args.dry_run:
        print(shlex.join(command(recipe)))
        print(json.dumps(dict(image=recipe['image'], assets=str(args.assets), output=str(args.output),
                              pins=recipe['pins'], parent=recipe['parent'], base=recipe['base'],
                              sdk=recipe['sdk'], selected_update=recipe['selected_update']), indent=2))
        return

    rows.need(sys.platform == 'linux' and args.output.absolute() == Path('/out') and args.output.is_dir() and
              not any(args.output.iterdir()), 'run in the pinned image with an empty writable /out mount')
    assets = args.assets.resolve(strict=True)
    with TemporaryDirectory(prefix='union-i-') as directory, ExitStack() as stack:
        work = Path(directory)
        stage(recipe, assets, work)
        for remote, local in (('/job', HERE), ('/inputs', work / 'inputs'),
                              ('/models', work / 'models'), ('/work/sdk', work / 'sdk')):
            path = Path(remote)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(local, target_is_directory=True)
            stack.callback(path.unlink)
        env = {key: value for key, value in os.environ.items() if not any(
            word in key.upper() for word in ('TOKEN', 'SECRET', 'PASSWORD', 'SAS'))}
        arm, parent = recipe['expected'], recipe['parent']
        env.update(GRID_ARM=arm['arm']['tag'], GRID_DEADLINE=str(int(time.time()) + 4 * 3600),
                   R1_PARENT_ADAPTER_DIR=str(assets / 'parent'),
                   R1_PARENT_URI=parent['model'] + '@' + parent['revision'], R1_PARENT_SHA256=arm['parent_sha256'],
                   R1_MIX_URI=str(assets / 'mix.raw.jsonl'), R1_MIX_SHA256=recipe['pins']['mix']['sha256'],
                   HF_HOME='/models', HF_DATASETS_CACHE='/out/hf-datasets', HF_HUB_OFFLINE='1',
                   TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', WANDB_MODE='disabled',
                   OMP_NUM_THREADS='4', PYTHONPATH='/work/sdk:/job:/job/kit')
        subprocess.run(command(recipe, sys.executable), cwd='/inputs', env=env, check=True)
        finished = json.loads((args.output / 'finished.json').read_bytes())
        rows.need(finished['arm'] == arm['arm'] and finished['updates'] == arm['steps'] and
                  finished['placements'] == arm['steps'] * arm['gradient_accumulation'] and
                  [entry['update'] for entry in finished['saves']] == arm['save_updates'], 'incomplete continuation')
        print(args.output / f"step-{recipe['selected_update']}-adapter.tar")


if __name__ == '__main__':
    main()
