"""Fixed-share selector for unionI: selectors/select_ratio.py plus --forbid-pack (rows whose seed is a new-row seed of an earlier pack are dropped before the draw).

All instruments, data and replays are simulated. No real hardware was used.
Usage: python selI/select_ratio_i.py --salt TAG --share SUITE=N [--share ...] --forbid-pack PACK_DIR [--forbid-pack ...] --out DIR PACK_DIR
Rule: forbidden-seed rows are dropped; inside a suite the rest are ordered by sha256(salt + ':' + row_sha256) and the first N are kept.
Writes DIR/exclude-seeds.json (all dropped seeds) and DIR/select-ratio-receipt.json. Nothing is overwritten.
"""
import argparse, hashlib, json, pathlib, sys
p = argparse.ArgumentParser()
p.add_argument('--salt', required=True)
p.add_argument('--share', action='append', required=True)
p.add_argument('--forbid-pack', action='append', default=[], type=pathlib.Path)
p.add_argument('--out', required=True, type=pathlib.Path)
p.add_argument('pack', type=pathlib.Path)
a = p.parse_args()
share = {k: int(v) for k, v in (s.split('=') for s in a.share)}
forbid = set()
for d in a.forbid_pack:
    for line in (d / 'provenance.jsonl').read_bytes().splitlines():
        r = json.loads(line)
        if not r.get('replay'):
            forbid.add(int(r['seed']))
by, forbidden = {}, []
for line in (a.pack / 'provenance.jsonl').read_bytes().splitlines():
    r = json.loads(line)
    row = (int(r['seed']), r.get('row_sha256') or r['row_sha256_including_lf'])
    if row[0] in forbid:
        forbidden.append(row)
    else:
        by.setdefault(r['suite'], []).append(row)
if set(by) != set(share) or any(len(by[s]) < n for s, n in share.items()):
    sys.exit('shares do not fit the pool')
keep, drop = [], list(forbidden)
for s in sorted(by):
    order = sorted(by[s], key=lambda r: hashlib.sha256((a.salt + ':' + r[1]).encode()).hexdigest())
    keep += order[:share[s]]
    drop += order[share[s]:]
a.out.mkdir(parents=True, exist_ok=True)
(a.out / 'exclude-seeds.json').open('x').write(json.dumps({'seeds': sorted(r[0] for r in drop)}))
receipt = {'salt': a.salt, 'rows_by_suite_in': {s: len(v) for s, v in sorted(by.items())}, 'share_by_suite': dict(sorted(share.items())),
           'forbidden_seed_rows_dropped_first': len(forbidden), 'forbid_packs': [d.as_posix() for d in a.forbid_pack],
           'kept': len(keep), 'excluded': len(drop), 'pack': a.pack.as_posix(),
           'disclosure': 'All instruments, data and replays are simulated. No real hardware was used.'}
(a.out / 'select-ratio-receipt.json').open('x').write(json.dumps(receipt, indent=1, sort_keys=True))
print(json.dumps(receipt))
