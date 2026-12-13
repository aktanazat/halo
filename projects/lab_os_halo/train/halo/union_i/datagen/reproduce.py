"""Run the Union-I simulator chunks or replay the fixed-share selection.

All instruments, data and replays are simulated. No real hardware was used.
"""

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIM_SRC = HERE.parents[4] / 'lab_os' / 'src'
PACK = Path('selI/drop13')


def load(path):
    return json.loads(path.read_bytes())


def check_hash(path, expected):
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != expected:
        raise SystemExit(f'{path}: SHA-256 {actual}, expected {expected}')
    print(f'{actual}  {path}', flush=True)


def invoke(cwd, script, *args, env=None, dry_run=False):
    argv = [sys.executable, '-X', 'utf8', '-B', '-u', str(script), *map(str, args)]
    prefix = [f'{key}={value}' for key, value in (env or {}).items()]
    print(f'cd {shlex.quote(str(cwd))} && {shlex.join([*prefix, *argv])}', flush=True)
    if not dry_run:
        subprocess.run(argv, cwd=cwd, env={**os.environ, **(env or {})}, check=True)


def generate(work, plan, dry_run, chunk):
    chunks = [row for row in plan['chunks'] if chunk is None or row[0] == chunk]
    if not chunks:
        raise SystemExit(f'unknown chunk: {chunk}')
    if not dry_run:
        if os.linesep != '\n':
            raise SystemExit('run generation on Linux to preserve LF output bytes')
        work.mkdir(parents=True, exist_ok=False)
    for name, suite, lo, hi, rows in chunks:
        cwd = work / 'collected' / name / 'src'
        env = dict(PYTHONPATH=str(SIM_SRC), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                   CHUNK_SUITE=suite, CHUNK_LOW=str(lo), CHUNK_HIGH=str(hi),
                   CHUNK_DIFFICULTY='standard', CHUNK_RUN_NAME=name, CHUNK_STAB='120')
        if not dry_run:
            cwd.mkdir(parents=True)
        invoke(cwd, HERE / 'solver-chunk-h.py', env=env, dry_run=dry_run)
        if not dry_run and load(cwd / 'result' / 'seed-band-manifest.json')['counts'] != {suite: rows}:
            raise SystemExit(f'{name}: admitted count differs from the recorded run ({rows})')
    if chunk is not None:
        return
    if not dry_run:
        for script in sorted(HERE.glob('derive-chunk*.py')) + [HERE / 'merge-chunks.py']:
            shutil.copyfile(script, work / script.name)
        (work / PACK.parent).mkdir()
    invoke(work, work / 'merge-chunks.py', PACK, *(row[0] for row in chunks), dry_run=dry_run)
    if not dry_run:
        # The recorded Windows host added a CRLF terminator to this manifest only.
        manifest = work / PACK / 'seed-band-manifest.json'
        manifest.write_bytes(manifest.read_bytes().removesuffix(b'\n') + b'\r\n')
        for name, expected in plan['pool_sha256'].items():
            check_hash(work / PACK / name, expected)


def extract_rows(pool_rows, pool_provenance, out):
    excluded = set(load(out / 'exclude-seeds.json')['seeds'])
    with (pool_rows.open('rb') as rows, pool_provenance.open('rb') as provenance,
          (out / 'rows.src.jsonl').open('xb') as selected_rows,
          (out / 'provenance.jsonl').open('xb') as selected_provenance):
        for row, record in zip(rows, provenance, strict=True):
            if json.loads(record)['seed'] not in excluded:
                selected_rows.write(row)
                selected_provenance.write(record)


def select(work, plan, pool):
    prov_name = 'provenance.jsonl'
    stage = work / PACK
    source = stage if pool is None else pool
    for name in ('rows.src.jsonl', prov_name):
        check_hash(source / name, plan['pool_sha256'][name])
    if pool is not None:
        stage.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(source / prov_name, stage / prov_name)
    packs = load(HERE / 'prior-training-seeds.json')['packs']
    flags = []
    for pack, seeds in packs.items():
        path = work / pack
        path.mkdir()
        with (path / prov_name).open('x', encoding='utf-8', newline='\n') as stream:
            for seed in seeds:
                stream.write(json.dumps({'seed': seed}) + '\n')
        flags.extend(('--forbid-pack', pack))
    invoke(work, HERE / 'select_ratio_i.py', '--salt', 'unionI', '--share', 'potentiostat=207',
           '--share', 'ppms=138', *flags, '--out', 'selected', PACK.as_posix())
    for name, expected in plan['selection_sha256'].items():
        check_hash(work / 'selected' / name, expected)
    out = work / 'selected'
    extract_rows(source / 'rows.src.jsonl', stage / prov_name, out)
    for name, expected in plan['selected_rows_sha256'].items():
        check_hash(out / name, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    gen = commands.add_parser('generate')
    gen.add_argument('work', type=Path, help='new scratch directory')
    gen.add_argument('--dry-run', action='store_true', help='print commands without creating files')
    gen.add_argument('--chunk', help='run one recorded chunk without merging')
    sel = commands.add_parser('select')
    sel.add_argument('work', type=Path, help='generation scratch directory, or a new one with --pool')
    sel.add_argument('--pool', type=Path, help='an existing merged pool with matching provenance')
    args = parser.parse_args()
    plan = load(HERE / 'chunks-v13.json')
    if args.command == 'generate':
        generate(args.work.resolve(), plan, args.dry_run, args.chunk)
    else:
        select(args.work.resolve(), plan, args.pool)


if __name__ == '__main__':
    main()
