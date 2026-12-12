"""Replay the Union-I continuation from the pinned release and public plan.

All instruments, data and replays are simulated. No real hardware was used.
"""
from argparse import ArgumentParser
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

HERE = Path(__file__).resolve().parent
PLAN_NAME = 'plan.public.json'
DATASET_FILE = 'train-00000-of-00001.parquet'
PROCESSOR_FILES = ('config.json', 'generation_config.json', 'processor_config.json',
                   'chat_template.jinja', 'tokenizer_config.json', 'tokenizer.json')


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
    from rl_rows import need

    seen = set()
    with tarfile.open(archive, 'r|') as source:
        for member in source:
            relative = PurePosixPath(member.name)
            if not relative.parts or not (relative.parts[0] == 'halo' or
                                           relative.parts == ('scripts', 'training', 'sft.py')):
                continue
            need(not relative.is_absolute() and '..' not in relative.parts and
                 relative not in seen and (member.isdir() or member.isfile()), 'invalid pinned Halo archive member')
            seen.add(relative)
            path = destination.joinpath(*relative.parts)
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as incoming, path.open('xb') as outgoing:
                    shutil.copyfileobj(incoming, outgoing, 1 << 20)
    need((destination / 'scripts/training/sft.py').is_file() and (destination / 'halo').is_dir(),
         'pinned Halo archive lacks its SFT entry or package')


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def stage_sdk(recipe, assets, work):
    sdk = assets / 'halo-sdk.tar'
    if file_sha(sdk) != recipe['sdk']['tar_sha256']:
        raise ValueError('Halo SDK archive differs')
    destination = work / 'sdk'
    unpack_sdk(sdk, destination)
    return destination


def verified_base_files(recipe, base_dir, names):
    for name in names:
        path = base_dir / name
        if file_sha(path) != recipe['base']['files'][name]:
            raise ValueError(f'base model file differs: {name}')
        yield name, path


def stage_models(recipe, assets, work):
    from rl_trainer import verify_file

    for name, pin in recipe['parent']['files'].items():
        verify_file(assets / 'parent' / name, pin)
    base = recipe['base']
    snapshot = work / 'models' / 'hub' / ('models--' + base['model'].replace('/', '--')) / 'snapshots' / base['revision']
    snapshot.mkdir(parents=True)
    for name, path in verified_base_files(recipe, assets / 'base', base['files']):
        (snapshot / name).symlink_to(path)


def run_cpu_verifier(recipe, plan, inputs, contract, assets, work, sdk):
    from public_plan import verify_tokens

    # These are set before importing Halo or any model/processor dependencies.
    os.environ.update(HF_HOME=str(work / 'hf'), HF_DATASETS_CACHE=str(work / 'datasets'),
                      HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
                      CUDA_VISIBLE_DEVICES='', HALO_DATASET_NUM_PROC='1', TOKENIZERS_PARALLELISM='false',
                      OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    sys.path.insert(0, str(sdk))
    base = work / 'processor'
    base.mkdir()
    for name, path in verified_base_files(recipe, assets / 'base', PROCESSOR_FILES):
        shutil.copyfile(path, base / name)
    matched = verify_tokens(HERE / recipe['halo_config'], base, inputs / 'mix.jsonl',
                            contract['plan']['source_row_ids'], plan['placements'])
    print(json.dumps(dict(dataset=plan['dataset'], matched_token_hashes=matched,
                          placements=len(plan['placements']))))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, default=Path('/assets'))
    parser.add_argument('--output', type=Path, default=Path('/out'))
    parser.add_argument('--dataset', help='the pinned Hub dataset in repo@revision form')
    parser.add_argument('--dataset-parquet', type=Path, help=f'local Hub shard (default: ASSETS/data/{DATASET_FILE})')
    parser.add_argument('--plan', type=Path, help='a byte-identical copy of the shipped plan')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--dry-run', action='store_true', help='print the command and pins without staging')
    modes.add_argument('--verify-plan', action='store_true', help='render and verify all placements on CPU without weights')
    args = parser.parse_args()
    manifest = json.loads((HERE / 'source-pins.json').read_bytes())
    for name, pin in manifest['files'].items():
        if file_sha(HERE / name) != pin['portable']:
            raise ValueError(f'portable recipe source differs: {name}')
    recipe = json.loads((HERE / 'recipe.json').read_bytes())
    released = recipe['released_mix']
    plan_pin = manifest['files'][PLAN_NAME]['portable']
    plan_bytes = (HERE / PLAN_NAME if args.plan is None else args.plan).read_bytes()
    if args.plan is not None and hashlib.sha256(plan_bytes).hexdigest() != plan_pin:
        raise ValueError('public plan does not match the shipped digest')
    plan = json.loads(plan_bytes)
    dataset = released['dataset'] if args.dataset is None else args.dataset
    if dataset != released['dataset'] or plan['dataset'] != dataset:
        raise ValueError('dataset must match the pinned public plan revision')
    parquet = args.dataset_parquet if args.dataset_parquet is not None else args.assets / 'data' / DATASET_FILE
    if args.dry_run:
        print(shlex.join(command(recipe)))
        print(json.dumps(dict(image=recipe['image'], assets=str(args.assets), output=str(args.output),
                              dataset=dataset, dataset_parquet=str(parquet), released_mix_sha256=released['sha256'],
                              plan_sha256=plan_pin, parent=recipe['parent'], base=recipe['base'], sdk=recipe['sdk'],
                              selected_update=recipe['selected_update']), indent=2))
        return

    from public_plan import stage_release
    from rl_rows import need

    if not args.verify_plan:
        need(sys.platform == 'linux' and args.output.absolute() == Path('/out') and args.output.is_dir() and
             not any(args.output.iterdir()), 'run in the pinned image with an empty writable /out mount')
    env = {key: value for key, value in os.environ.items() if not any(
        word in key.upper() for word in ('TOKEN', 'SECRET', 'PASSWORD', 'SAS'))}
    assets = args.assets.resolve(strict=True)
    with TemporaryDirectory(prefix='union-i-') as directory, ExitStack() as stack:
        work = Path(directory)
        inputs = work / 'inputs'
        inputs.mkdir()
        contract = stage_release(recipe, plan, parquet, inputs)
        sdk = stage_sdk(recipe, assets, work)
        run_cpu_verifier(recipe, plan, inputs, contract, assets, work, sdk)
        if args.verify_plan:
            return
        stage_models(recipe, assets, work)
        for remote, local in (('/job', HERE), ('/inputs', work / 'inputs'),
                              ('/models', work / 'models'), ('/work/sdk', sdk)):
            path = Path(remote)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(local, target_is_directory=True)
            stack.callback(path.unlink)
        arm, parent = contract['expected'], recipe['parent']
        env.update(GRID_ARM=arm['arm']['tag'], GRID_DEADLINE=str(int(time.time()) + 4 * 3600),
                   R1_PARENT_ADAPTER_DIR=str(assets / 'parent'),
                   R1_PARENT_URI=parent['model'] + '@' + parent['revision'], R1_PARENT_SHA256=arm['parent_sha256'],
                   R1_MIX_URI=dataset, R1_MIX_SHA256=contract['source_mix_pin']['sha256'],
                   HF_HOME='/models', HF_DATASETS_CACHE='/out/hf-datasets', HF_HUB_OFFLINE='1',
                   TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', WANDB_MODE='disabled',
                   OMP_NUM_THREADS='4', PYTHONPATH='/work/sdk:/job:/job/kit')
        subprocess.run(command(recipe, sys.executable), cwd='/inputs', env=env, check=True)
        finished = json.loads((args.output / 'finished.json').read_bytes())
        need(finished['arm'] == arm['arm'] and finished['updates'] == arm['steps'] and
             finished['placements'] == arm['steps'] * arm['gradient_accumulation'] and
             [entry['update'] for entry in finished['saves']] == arm['save_updates'], 'incomplete continuation')
        print(args.output / f"step-{recipe['selected_update']}-adapter.tar")


if __name__ == '__main__':
    main()
