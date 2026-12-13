"""Merge finished chunk runs into a new chunks-v3 directory (create-only). Rederives every chunk from raw attempts.

All instruments, data and replays are simulated. No real hardware was used.
usage: python merge-chunks.py OUT_DIR RUN_ID...
"""
import hashlib, importlib.util, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTICE = 'All instruments, data and replays are simulated. No real hardware was used.'

def load(name):
    spec = importlib.util.spec_from_file_location(name.replace('-', '_'), HERE / name)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main(out, runs):
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    old, mid, new, newd, newe = load('derive-chunk.py'), load('derive-chunk-b.py'), load('derive-chunk-c.py'), load('derive-chunk-d.py'), load('derive-chunk-e.py')
    newf = load('derive-chunk-f.py')
    newg = load('derive-chunk-g.py')
    newh = load('derive-chunk-h.py')
    rows, prov, bands, report = [], [], {}, {}
    seeds = set()
    for r in runs:
        res = HERE / 'collected' / r / 'src' / 'result'
        pins = json.loads((res / 'run-pins.json').read_text(encoding='utf-8'))
        (suite, (lo, hi)), = pins['train_bands'].items()
        mod = newh if ((suite == 'potentiostat' and (7391100 <= lo < 7392000 or 8457000 <= lo < 8457100)) or (suite == 'ppms' and 8455996 <= lo < 8456400)) else newg if (lo >= 7391100 and lo < 8000000 and (suite == 'ppms' or lo >= 7392512)) else newf if (lo < 8000000 or lo >= 8456000) else newe if (suite == 'potentiostat' and lo >= 8455014) else newd if lo >= (8452976 if suite == 'ppms' else 8453976) else new if lo >= (8452528 if suite == 'ppms' else 8453720) else mid if lo >= (8452400 if suite == 'ppms' else 8453400) else old
        rd = HERE / 'rederived' / r
        if not rd.exists():
            mod.derive(res / 'attempts.jsonl', res / 'run-pins.json', rd)
        for f in ('rows.src.jsonl', 'provenance.jsonl'):
            if sha(rd / f) != sha(res / f):
                raise SystemExit(f'{r}: guest {f} differs from host rederivation')
        for line in (rd / 'provenance.jsonl').read_text(encoding='utf-8').splitlines():
            p = json.loads(line)
            if p['seed'] in seeds or not lo <= p['seed'] < hi:
                raise SystemExit(f'{r}: duplicate or out-of-band seed {p["seed"]}')
            seeds.add(p['seed'])
        rows += (rd / 'rows.src.jsonl').read_text(encoding='utf-8').splitlines()
        prov += (rd / 'provenance.jsonl').read_text(encoding='utf-8').splitlines()
        bands.setdefault(suite, []).append([lo, hi, r, pins['difficulty']])
        n = len((rd / 'rows.src.jsonl').read_text(encoding='utf-8').splitlines())
        report[r] = {'suite': suite, 'band': [lo, hi], 'difficulty': pins['difficulty'], 'rows': n,
                     'attempts_sha256': sha(res / 'attempts.jsonl'), 'run_pins_sha256': sha(res / 'run-pins.json'),
                     'guest_equals_host_rederivation': True}
        (out / f'{r}.attempts.jsonl').write_bytes((res / 'attempts.jsonl').read_bytes())
        (out / f'{r}.run-pins.json').write_bytes((res / 'run-pins.json').read_bytes())
    for name, lines in (('rows.src.jsonl', rows), ('provenance.jsonl', prov)):
        with (out / name).open('x', encoding='utf-8', newline='\n') as f:
            f.write(''.join(l + '\n' for l in lines))
    counts = {s: sum(1 for l in prov if json.loads(l)['suite'] == s) for s in bands}
    manifest = {'notice': NOTICE, 'chunks': report, 'bands': bands, 'counts': counts, 'seed_uniqueness': True,
                'overlap_receipt': 'pending independent audit; do not seal', 'cross_arm_isolation': 'assigned exclusive by manager; independent receipt required'}
    (out / 'seed-band-manifest.json').write_text(json.dumps(manifest, sort_keys=True, separators=(',', ':')) + '\n', encoding='utf-8')
    print(json.dumps(counts))

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
