"""CEO r7 static PPMS call-contract filter; this is not simulator replay."""
import collections
import hashlib
import json
import math
import sys
import tarfile
from pathlib import Path

from datasets import load_from_disk

ROOT = Path.home() / 'sm/data/labos-gtrain11'
PINS = {'wpp':'7e762f33e92bca177b8a62552b23a6f5b32f121005bd825a9f646a45b1bd7de3',
        'rk':'3b9bc016ff206bcd7a66f48409f92f65cca5c96e5d8e32ae7ab02e07391ca08c'}
SIM = '0be212272c41cb22dd9446b2db94d0f35834e634b29e792cd2b7aec36d57def9'

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def parse(value):
    return json.loads(value) if isinstance(value, str) else value

def domain(tools):
    ts = parse(tools) or []
    names = {x['function']['name'] for x in ts}
    if not names:
        return 'screencheck'
    matches = [d for n,d in [('read_status','hplc'), ('read_telemetry','ppms'), ('read_cell_status','potentiostat')] if n in names]
    if len(matches) != 1:
        raise ValueError('unknown or ambiguous tool domain')
    return matches[0]

def ppms_violation(prompt):
    for m in parse(prompt):
        if m['role'] != 'assistant':
            continue
        calls = parse(m.get('tool_calls') or [])
        for c in calls:
            f = c['function']
            args = parse(f.get('arguments') or {})
            if not isinstance(args, dict):
                raise ValueError('non-object tool arguments')
            if f['name'] != 'set_field' and 'field_T' not in args and 'rate_T_s' not in args:
                continue
            if 'rate_T_s' not in args:
                return 'missing_rate'
            try:
                rate = float(args['rate_T_s'])
                field = float(args['field_T']) if 'field_T' in args else None
            except (ValueError, TypeError, OverflowError):
                return 'invalid_numeric'
            if not math.isfinite(rate) or (field is not None and not math.isfinite(field)):
                return 'invalid_numeric'
            if field is not None and abs(field) > 9:
                return 'field_out_of_range'
            if rate > .019:
                return 'rate_out_of_range'
    return None

def main(arm):
    if arm not in PINS:
        raise ValueError('invalid arm')
    old = ROOT / ('r5-' + arm + '.tar.gz')
    # The source archive remains untouched; its verified Mac copy is authoritative.
    old = Path.home() / 'sm/data/labos-rr5mix' / old.name
    if digest(old) != PINS[arm]:
        raise ValueError('original archive hash mismatch')
    work = ROOT / arm
    mixed = work / 'src/admitted/mixed'
    ds = load_from_disk(str(mixed))['train']
    before = collections.Counter()
    kept = collections.Counter()
    reasons = collections.Counter()
    mask = []
    domains = []
    sources = []
    for row in ds.select_columns(['prompt', 'tools', 'source']):
        d = domain(row['tools'])
        before[d] += 1
        reason = ppms_violation(row['prompt']) if d == 'ppms' else None
        mask.append(reason is None)
        domains.append(d)
        sources.append(row['source'])
        if reason:
            reasons[reason] += 1
    if sum(ok and d == 'ppms' for ok, d in zip(mask, domains)) < 50:
        for i, d in enumerate(domains):
            if d == 'ppms' and mask[i]:
                mask[i] = False
                reasons['below_50_drop_all_ppms'] += 1
    indices = [i for i, ok in enumerate(mask) if ok]
    for i in indices:
        kept[domains[i]] += 1
    if set(before) != {'screencheck','hplc','potentiostat','ppms'}:
        raise ValueError('missing input domain')
    if any(not mask[i] for i,d in enumerate(domains) if d != 'ppms'):
        raise ValueError('non-PPMS row dropped')
    new_train = work / 'src/admitted/train-filtered'
    if new_train.exists():
        raise ValueError('temporary train dataset already exists')
    ds.select(indices).flatten_indices().save_to_disk(str(new_train))
    old_train = mixed / 'train'
    old_train.rename(work / 'src/admitted/train-original')
    new_train.rename(old_train)
    report = {'schema':'r5-sim26-static-filter-v1', 'arm':arm,
              'simulator_archive_sha256':SIM, 'source_archive_sha256':PINS[arm],
              'method':'static PPMS call-contract filter, not simulator replay',
              'domains':{d:{'kept_rows':kept[d], 'dropped_rows':before[d]-kept[d]} for d in sorted(before)},
              'dropped_reasons':dict(reasons), 'input_rows':len(mask), 'output_rows':len(indices),
              'ppms_heuristic_distill_kept':sum(mask[i] and domains[i]=='ppms' and sources[i]=='heuristic-distill' for i in range(len(mask)))}
    (work / 'static-filter-report.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    # MANIFEST excludes itself, covers every other regular file in the archive.
    files = sorted(p for p in work.rglob('*') if p.is_file() and 'train-original' not in p.parts and p.name != 'MANIFEST.sha256')
    (work / 'MANIFEST.sha256').write_text(''.join(f'{digest(p)}  {p.relative_to(work).as_posix()}\n' for p in files), newline='\n')
    out = ROOT / f'r5-{arm}-sim26-static.tar.gz'
    if out.exists():
        raise ValueError('output archive already exists')
    with tarfile.open(out, 'w:gz', compresslevel=6) as tar:
        for p in sorted(work.iterdir()):
            if p.name == 'src':
                continue
            tar.add(p, arcname=p.name, recursive=True)
        for p in sorted((work/'src').rglob('*')):
            if 'train-original' not in p.parts:
                tar.add(p, arcname=p.relative_to(work).as_posix(), recursive=False)
    report['dataset_archive_sha256'] = digest(out)
    (ROOT / f'r5-{arm}-sim26-static-receipt.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(json.dumps(report, sort_keys=True), flush=True)

if __name__ == '__main__':
    main(sys.argv[1])
