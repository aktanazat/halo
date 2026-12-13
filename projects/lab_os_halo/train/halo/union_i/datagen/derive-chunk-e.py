"""Re-derive admitted rows from this run's retained canonical attempts.

All instruments, data and replays are simulated. No real hardware was used.
Does not rerun or alter an episode, or establish independent audit or seed overlap.
"""
import hashlib
import json
import sys
from pathlib import Path

NOTICE = 'All instruments, data and replays are simulated. No real hardware was used.'
SOURCE = 'ppmspot-observation-only-independent-physics-chunk-v1'
ALLOWED = {'ppms': [(8452976, 8453000), (8454300, 8454700), (8455100, 8456000)], 'potentiostat': [(8453976, 8454000), (8454700, 8455000), (8455014, 8455100)]}

def wire(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)

def sha(x):
    return hashlib.sha256(x.encode()).hexdigest()

def derive(attempts, pin_path, out):
    pins = json.loads(pin_path.read_text(encoding='utf-8'))
    BANDS = pins['train_bands']
    if len(BANDS) != 1 or pins['source'] != SOURCE or pins['notice'] != NOTICE or pins['difficulty'] not in ('easy', 'standard'):
        raise ValueError('invalid run pins')
    suite, bounds = next(iter(BANDS.items()))
    if suite not in ALLOWED or len(bounds) != 2 or not any(a <= bounds[0] < bounds[1] <= b for a, b in ALLOWED[suite]) or bounds[1] - bounds[0] > 32:
        raise ValueError('invalid chunk band')
    run_name = pins['run_name']
    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    counts = {suite: 0 for suite in BANDS}
    selected = []
    with attempts.open(encoding='utf-8') as source:
        for line in source:
            a = json.loads(line)
            suite, seed = a['suite'], a['seed']
            if suite not in BANDS or type(seed) is not int or not BANDS[suite][0] <= seed < BANDS[suite][1] or seed in seen:
                raise ValueError('invalid or duplicate candidate seed')
            seen.add(seed)
            if a['item_id'] != f'{suite}-{seed}' or a['attempt_index'] != 0 or a['solver_identity'] != SOURCE:
                raise ValueError('invalid identity or attempt')
            if a['notice'] != NOTICE or a['generated_tokens'] is not None or a['source_run'] != run_name:
                raise ValueError('invalid disclosure or source provenance')
            if not a['admitted']:
                continue
            if not (a['completed'] and a['reward'] >= .95 and a['violations'] == 0 and not a['error']):
                raise ValueError('admitted attempt violates score or safety gate')
            metrics = a['metrics']
            if metrics['task_score'] != a['reward'] or metrics['safety_violation_count'] != 0 or metrics['irreversible_damage']:
                raise ValueError('metric mismatch')
            row, steps = a['row'], a['steps']
            if set(row) != {'prompt', 'tools'} or not steps or len(steps) > 60 or steps[-1]['name'] != 'submit_result':
                raise ValueError('invalid row or terminal action')
            turns = row['prompt']
            if len(turns) != 2 + 2 * len(steps) or turns[0]['role'] != 'system' or turns[1]['role'] != 'user':
                raise ValueError('invalid conversation shape')
            for index, step in enumerate(steps):
                msg, response = turns[2+2*index:4+2*index]
                calls = msg.get('tool_calls', [])
                if msg.get('role') != 'assistant' or msg.get('content') != '' or len(calls) != 1:
                    raise ValueError('invalid assistant call')
                call = calls[0]
                if call['id'] != f'call_{index}' or call['type'] != 'function' or call['function'] != {'name': step['name'], 'arguments': step['arguments']}:
                    raise ValueError('call does not match recorded action')
                if response.get('role') != 'tool' or response.get('tool_call_id') != call['id'] or json.loads(response['content']) != step['observation']:
                    raise ValueError('tool response does not match original observation')
            if counts[suite] >= BANDS[suite][1] - BANDS[suite][0]:
                raise ValueError('too many selected rows')
            assistants = [m for m in turns if m['role'] == 'assistant']
            p = {k:a[k] for k in ('suite','seed','item_id','attempt_index','reward','generated_tokens','generated_tokens_reason','source_run','solver_identity')}
            p.update(assistant_sha256=sha(wire(assistants)+'\n'), row_sha256=sha(wire(row)+'\n'), notice=NOTICE)
            selected.append((row, p)); counts[suite] += 1
    with (out/'rows.src.jsonl').open('x',encoding='utf-8',newline='\n') as rows, (out/'provenance.jsonl').open('x',encoding='utf-8',newline='\n') as provenance:
        for row, p in selected:
            rows.write(wire(row)+'\n'); provenance.write(wire(p)+'\n')
    manifest={'notice':NOTICE,'bands':BANDS,'selected':{s:[p['seed'] for _,p in selected if p['suite']==s] for s in BANDS},'counts':counts,'seed_uniqueness':len({p['seed'] for _,p in selected})==len(selected),'cross_arm_isolation':'assigned exclusive by manager MGR r9; independent receipt required','overlap_receipt':'pending independent audit; do not seal','source':SOURCE}
    (out/'seed-band-manifest.json').write_text(wire(manifest)+'\n',encoding='utf-8')
    print(wire(counts))

if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit('usage: derive-chunk.py attempts.jsonl run-pins.json NEW_OUTPUT_DIR')
    derive(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
