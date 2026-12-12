#!/usr/bin/env python3
"""R6 data admission. Partial mode audits PPMS; it is not a launch mix."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path

SIM = '26e6ea50f1180062b6d84446bcf8020f6622d259'
PPMS_PINS = {'v0': '147f19f880434245465f0c969aafb14e3f82e6cc7f1d022063d63b20c150da85',
             'v1': '60af4c7c0472fc5c0a90cb8babd5b427ae343e33bcbb5f0832fd303b9eb73ec3'}
R4_PIN = '692d180d9e33f5d2924d58857ffd9f046aacd88787ba29422b0dc1dae3b95d78'
R4_MANIFEST = '9f30e1a51f49971861b2a1dcae656f4118b0e01527b286bd6e745699c4c90928'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_json(data):
    return json.loads(data, parse_constant=lambda x: (_ for _ in ()).throw(ValueError('nonfinite JSON')))


def audit_ppms(path, version):
    data = path.read_bytes()
    if sha(data) != PPMS_PINS[version]:
        raise ValueError('PPMS archive pin mismatch')
    with tarfile.open(path, 'r:gz') as tar:
        members = tar.getmembers()
        if any(not m.isfile() or '/' in m.name or m.name in ('.', '..') for m in members):
            raise ValueError('unexpected archive member')
        names = [m.name for m in members]
        if len(names) != len(set(names)):
            raise ValueError('duplicate archive member')
        def get(name):
            member = tar.getmember(name)
            if member.size > 256 * 1024 * 1024:
                raise ValueError('oversized member')
            return tar.extractfile(member).read()
        checks = get('MANIFEST.sha256').decode().splitlines()
        entries = {}
        for line in checks:
            digest, name = line.split('  ', 1)
            if name in entries or name not in names or sha(get(name)) != digest:
                raise ValueError('PPMS manifest mismatch')
            entries[name] = digest
        if set(entries) != set(names) - {'MANIFEST.sha256'}:
            raise ValueError('PPMS manifest incomplete')
        manifest = load_json(get('manifest.json'))
        isolation = load_json(get('isolation-receipt.json'))
        if manifest['simulator_commit'] != SIM or manifest['version'] != version:
            raise ValueError('simulator/version mismatch')
        if not isolation['holdout_attestation']['passed'] or any(isolation['holdout_attestation']['counts'].values()):
            raise ValueError('holdout isolation failed')
        gates = manifest['gate_results']
        if any(g['exit'] != 0 for g in gates.values()):
            raise ValueError('source gate failed')
        if sha(get('isolation-receipt.json')) != gates['seed_isolation']['receipt_sha256']:
            raise ValueError('isolation receipt mismatch')
        rows = [load_json(x) for x in get('episodes.jsonl').splitlines()]
        metas = [load_json(x) for x in get('metadata.jsonl').splitlines()]
        seeds = [int(x) for x in get('seeds.txt').splitlines()]
        if sha(get('seeds.txt')) != manifest['seed_list_sha256']:
            raise ValueError('seed list digest mismatch')
        if len(rows) != len(metas) or len(rows) != len(seeds) or len(rows) != manifest['counts']['admitted'] or len(set(seeds)) != len(seeds):
            raise ValueError('row/seed count mismatch')
        targets = 0
        for row, meta, seed in zip(rows, metas, seeds, strict=True):
            if not (6300000 <= seed < 6500000 and meta['seed'] == seed and meta['suite'] == 'ppms' and meta['teacher'] == 'ppmsblitz-budgeted'):
                raise ValueError('unapproved seed or teacher')
            if set(row) != {'prompt', 'tools', 'source', 'images'} or row['source'] != 'heuristic-distill' or row['images'] is not None:
                raise ValueError('invalid RK row')
            tools = load_json(row['tools'])
            names = {x['function']['name'] for x in tools}
            if 'read_telemetry' not in names or any('cstr' in n.lower() for n in names) or names.intersection({'read_status','read_cell_status'}):
                raise ValueError('wrong domain')
            messages = load_json(row['prompt'])
            if any(m.get('role') not in ('system','user','assistant','tool') for m in messages):
                raise ValueError('invalid message role')
            count = sum(m['role'] == 'assistant' for m in messages)
            if count != meta['turns'] or count <= 0:
                raise ValueError('assistant target count mismatch')
            targets += count
        if targets != manifest['counts']['assistant_targets']:
            raise ValueError('assistant target total mismatch')
        return {'schema':'r6.partial-admission.v1', 'launchable':False,
                'reason':'HPLC, DAgger and R4 replay not yet assembled',
                'sources':{'ppmsblitz': {'archive_sha256':sha(data), 'manifest_sha256':sha(get('manifest.json')), 'version':version, 'episodes':len(rows), 'assistant_targets':targets, 'seed_min':min(seeds), 'seed_max':max(seeds)}},
                'r4_signed_archive_sha256':R4_PIN, 'r4_admission_manifest_sha256':R4_MANIFEST,
                'replay_exception':'R6 exception, Main 00:00Z: W-PP admitted SC and potentiostat only; no old-sim HPLC or PPMS.',
                'weights_requested':{'hplc':35,'ppms':30,'potentiostat':15,'screencheck':15},
                'disclosure':['All instruments, data and replays are simulated. No real hardware was used.','CSTR episodes were excluded from the audited training datasets.']}


def build_mix(r4_archive, hplc_archive, ppms_archive, lengths_path, out):
    """Build an unsigned candidate without DAgger; signature is a separate gate."""
    import random
    import shutil

    from datasets import Dataset, DatasetDict, load_from_disk

    hplc_pin = '7a83193b8608173a96af475d7be8b231f41658765598896c674104278a9b82d1'
    lengths_pin = '7bfc9c450526c66498ac750c264c207f6107dd233d9663fd84b49b6c2267bf58'
    def file_sha(p):
        with p.open('rb') as f:
            return hashlib.file_digest(f, 'sha256').hexdigest()
    if file_sha(r4_archive) != R4_PIN or file_sha(hplc_archive) != hplc_pin:
        raise ValueError('source archive pin mismatch')
    if file_sha(lengths_path) != lengths_pin:
        raise ValueError('PPMS length receipt pin mismatch')
    ppms_report = audit_ppms(ppms_archive, 'v1')
    if out.exists():
        raise ValueError('output directory already exists')
    out.mkdir(parents=True)
    scratch = out / 'inputs'
    scratch.mkdir()
    def extract_verified(archive, name, manifest_pin=None):
        dest = scratch / name
        dest.mkdir()
        with tarfile.open(archive, 'r:gz') as t:
            members = t.getmembers()
            if len({m.name for m in members}) != len(members):
                raise ValueError('duplicate archive entry')
            for member in members:
                p = Path(member.name)
                if p.is_absolute() or '..' in p.parts or not (member.isfile() or member.isdir()):
                    raise ValueError('unsafe archive entry')
            t.extractall(dest, filter='data')
        manifest = (dest / 'MANIFEST.sha256').read_bytes()
        if manifest_pin is not None and sha(manifest) != manifest_pin:
            raise ValueError('signed manifest pin mismatch')
        entries = {}
        for line in manifest.decode().splitlines():
            digest, filename = line.split('  ', 1)
            if filename in entries or Path(filename).is_absolute() or '..' in Path(filename).parts:
                raise ValueError('invalid manifest entry')
            entries[filename] = digest
        files = {str(p.relative_to(dest)).replace('\\', '/') for p in dest.rglob('*') if p.is_file()}
        if files != set(entries) | {'MANIFEST.sha256'}:
            raise ValueError('archive/manifest file mismatch')
        for filename, digest in entries.items():
            if file_sha(dest / filename) != digest:
                raise ValueError('archive member digest mismatch: ' + filename)
        return dest
    r4 = extract_verified(r4_archive, 'r4', R4_MANIFEST)
    hplc = extract_verified(hplc_archive, 'hplc')
    hm = load_json((hplc / 'manifest.json').read_bytes())
    if (hm['simulator_commit'] != SIM or hm['training_examples'] != 3500
            or hm['domain_episodes'] != {'hplc':350, 'potentiostat':0}
            or hm['max_training_positions'] > 16384
            or hm['contamination_audit']['teacher_type'] != 'deterministic repository code'
            or hm['gate_passes']['selected_window_c1_continuation'] != 3500):
        raise ValueError('HPLC source gates invalid')
    hmeta = [load_json(x)['meta'] for x in (hplc / 'episodes.jsonl').read_bytes().splitlines()]
    if len(hmeta) != 350 or len({x['seed'] for x in hmeta}) != 350:
        raise ValueError('HPLC episode count or seeds invalid')
    if any(not (7600000 <= x['seed'] < 7800000 and x['suite'] == 'hplc'
                    and x['teacher'] == 'policies.hplc@d5855c49' and x['valid']) for x in hmeta):
        raise ValueError('HPLC identity, seed or teacher invalid')
    lengths = [load_json(x) for x in lengths_path.read_bytes().splitlines()]
    length_by_seed = {x['seed']:x for x in lengths}
    if len(lengths) != 2778 or len(length_by_seed) != 2778:
        raise ValueError('PPMS length receipt count mismatch')
    with tarfile.open(ppms_archive, 'r:gz') as t:
        episodes = [load_json(x) for x in t.extractfile('episodes.jsonl').read().splitlines()]
        metadata = [load_json(x) for x in t.extractfile('metadata.jsonl').read().splitlines()]
    eligible = []
    for index, (row, meta) in enumerate(zip(episodes, metadata, strict=True)):
        rec = length_by_seed[meta['seed']]
        turns = rec['lengths']
        if (rec['exit'] != 0 or rec['semantic_sha256'] != meta['semantic_sha256']
                or rec['targets'] != meta['turns'] or len(turns) != meta['turns']):
            raise ValueError('PPMS exact-context evidence mismatch')
        eligible.extend((index, j) for j, length in enumerate(turns) if 0 < length <= 16384)
    if len(eligible) < 3000:
        raise ValueError('too few PPMS length-eligible targets')
    rng = random.Random(42)
    chosen = sorted(rng.sample(eligible, 3000))
    ppms_rows = []
    grouped = {}
    for i, j in chosen:
        grouped.setdefault(i, set()).add(j)
    for i, turn_numbers in grouped.items():
        row = episodes[i]
        messages = load_json(row['prompt'])
        turn = -1
        for j, message in enumerate(messages):
            if message['role'] == 'assistant':
                turn += 1
                if turn in turn_numbers:
                    ppms_rows.append({'prompt':json.dumps(messages[:j+1], ensure_ascii=False),
                                      'tools':row['tools'], 'source':row['source'], 'images':None})
    hdata = load_from_disk(str(hplc / 'src/admitted/mixed'))['train']
    rdata = load_from_disk(str(r4 / 'src/admitted/mixed'))['train']
    columns = {'prompt','tools','source','images'}
    if set(hdata.column_names) != columns or set(rdata.column_names) != columns or len(hdata) != 3500:
        raise ValueError('dataset schema mismatch')
    def domain(row):
        tools = load_json(row['tools'])
        names = {x['function']['name'] for x in tools}
        if any('cstr' in n.lower() for n in names):
            raise ValueError('CSTR tool in source')
        if not names:
            return 'screencheck'
        if 'read_cell_status' in names:
            return 'potentiostat'
        if 'read_status' in names:
            return 'hplc'
        if 'read_telemetry' in names:
            return 'ppms'
        raise ValueError('unrecognized source domain')
    hrows = list(hdata)
    if any(domain(r) != 'hplc' or r['images'] is not None for r in hrows):
        raise ValueError('HPLC train row outside admitted domain')
    replay = {'screencheck':[], 'potentiostat':[]}
    for idx, row in enumerate(rdata):
        d = domain(row)
        if d in replay:
            replay[d].append(idx)
    selected = {}
    for d in replay:
        if len(replay[d]) < 1500:
            raise ValueError('insufficient W-PP replay rows')
        selected[d] = [rdata[i] for i in sorted(rng.sample(replay[d], 1500))]
    rows = hrows + ppms_rows + selected['potentiostat'] + selected['screencheck']
    if len(rows) != 9500 or len(ppms_rows) != 3000:
        raise ValueError('mixed quota mismatch')
    rng.shuffle(rows)
    payload = out / 'payload'
    admitted = payload / 'src/admitted'
    admitted.mkdir(parents=True)
    DatasetDict({'train':Dataset.from_list(rows)}).save_to_disk(str(admitted / 'mixed'))
    shutil.copytree(r4 / 'src/admitted/png', admitted / 'png')
    report = {'schema':'r6.admission.v1','launchable':False,
              'reason':'candidate only; Main mix signature and DAgger cutoff required',
              'seed':42,'row_count':len(rows),'counts':{'hplc':3500,'ppms':3000,'potentiostat':1500,'screencheck':1500,'dagger':0},
              'weights_requested':{'hplc':35,'ppms':30,'potentiostat':15,'screencheck':15},
              'weight_normalization':'35:30:15:15 normalized over 95 total',
              'sources':{'wpp_replay':{'archive_sha256':R4_PIN,'manifest_sha256':R4_MANIFEST,'available_sc':len(replay['screencheck']),'available_pot':len(replay['potentiostat'])},
                         'hplcblitz':{'archive_sha256':hplc_pin,'manifest_sha256':file_sha(hplc/'manifest.json'),'episodes':350,'rows':3500},
                         'ppmsblitz':ppms_report['sources']['ppmsblitz'],
                         'ppms_16k':{'sha256':lengths_pin,'eligible_targets':len(eligible),'excluded_targets':125565-len(eligible),'max_positions':max(max(x['lengths']) for x in lengths)}},
              'replay_exception':'R6 exception, Main 00:00Z',
              'dagger':'not included in this candidate; check source availability at cutoff',
              'disclosure':['All instruments, data and replays are simulated. No real hardware was used.','CSTR episodes were excluded from the audited training datasets.']}
    (payload / 'admission-manifest.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n',encoding='utf8')
    paths = sorted(p for p in payload.rglob('*') if p.is_file())
    (payload / 'MANIFEST.sha256').write_text(''.join(file_sha(p)+'  '+p.relative_to(payload).as_posix()+'\n' for p in paths),encoding='utf8')
    shutil.rmtree(scratch)
    print(json.dumps(report,sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--partial-ppms', type=Path)
    parser.add_argument('--version', choices=PPMS_PINS)
    parser.add_argument('--r4', type=Path)
    parser.add_argument('--hplc', type=Path)
    parser.add_argument('--ppms', type=Path)
    parser.add_argument('--ppms-lengths', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.partial_ppms and args.version and not any((args.r4,args.hplc,args.ppms,args.ppms_lengths)):
        result = audit_ppms(args.partial_ppms, args.version)
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        print(json.dumps(result, sort_keys=True))
    elif all((args.r4,args.hplc,args.ppms,args.ppms_lengths)) and not (args.partial_ppms or args.version):
        build_mix(args.r4,args.hplc,args.ppms,args.ppms_lengths,args.out)
    else:
        parser.error('supply --partial-ppms and --version, or all full candidate inputs')


if __name__ == '__main__':
    main()
