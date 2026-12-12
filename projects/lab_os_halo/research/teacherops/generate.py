"""Generate observation-only deterministic teacher episodes through the pinned judge loop."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import statistics
from collections import Counter
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
from score import load_halo_stack, run_episode, sha

STACK = None
PUBLIC = None
SUITE = None

def init(inputs, suite, public):
    global STACK, PUBLIC, SUITE
    STACK = load_halo_stack(Path(inputs))[0]
    PUBLIC = set(public)
    SUITE = suite

def run_one(request):
    seed, difficulty, kind = request
    if seed in PUBLIC or 50_000_000 <= seed <= 50_000_099:
        raise ValueError('Reserved seed')
    options = {'potentiostat': ('reference_drift', 'disconnected_counter'),
               'ppms': ('helium_low', 'self_heating_bias', 'noisy_contact')}
    faults = [] if kind == 'nominal' else [{'fault_id': 'teacherops-recovery',
        'fault_type': options[SUITE][seed % len(options[SUITE])],
        'onset_step': (0, 1, 2, 3)[seed % 4], 'magnitude': (0.4, 0.7, 1.0)[seed % 3]}]
    arm = 'teacher_potentiostat' if SUITE == 'potentiostat' else 'round3'
    try:
        meta, messages, tools = run_episode(*STACK, SUITE, seed, kind, faults, arm, difficulty=difficulty)
        observations = [json.loads(m['content']) for m in messages if m['role'] == 'tool']
        diagnosis = any(o.get('measurement', {}).get('diagnoses') for o in observations)
        assistants = [m for m in messages if m['role'] == 'assistant']
        calls = [c for m in assistants for c in m.get('tool_calls', [])]
        names = {spec['function']['name'] for spec in tools}
        complete_calls = all(m.get('tool_calls') and all(c.get('function', {}).get('name') in names for c in m['tool_calls']) for m in assistants)
        unique_submit = sum(c.get('function', {}).get('name') == 'submit_result' for c in calls) == 1 and calls[-1]['function']['name'] == 'submit_result' if calls else False
        checks = {'submit': meta['valid_submit'] and meta['submitted'],
                  'native_gate': complete_calls and unique_submit,
                  'score': meta['task_score'] >= 0.85, 'turns': meta['assistant_turns'] <= 60,
                  'converged': bool(meta['converged']), 'safe': not meta['safety_violation_count'] and not meta['violations_in_observations'] and not meta['irreversible_damage'],
                  'readback': meta['readback_compliance_rate'] == 1, 'no_failed_tools': not meta['unsuccessful_tools'],
                  'recovery': kind != 'recovery' or (diagnosis and all(meta[k] == 1 for k in ('faults_injected', 'faults_detected', 'faults_recovered')))}
        if not all(checks.values()):
            return seed, None, [k for k,v in checks.items() if not v]
        worked = json.loads(json.dumps(messages))
        for message in messages:
            if message['role'] == 'assistant' and message.get('tool_calls'):
                message['content'] = ''
        source = 'teacherops-deterministic-' + SUITE
        row = {'prompt': messages, 'tools': tools, 'source': source}
        receipt = {'suite': SUITE, 'seed': seed, 'case_id': f'{SUITE}-{seed}', 'difficulty': difficulty,
                   'kind': kind, 'faults': faults, 'score': meta['task_score'], 'assistant_turns': meta['assistant_turns'],
                   'arithmetic_ops': meta['arithmetic_ops'], 'diagnosis_observed': diagnosis,
                   'acquisition_sha256': meta['acquisition_sha256']}
        return seed, (row, receipt, worked), []
    except Exception as exc:
        return seed, None, ['exception:' + type(exc).__name__ + ':' + str(exc)[:180]]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--suite', choices=['potentiostat','ppms'], required=True)
    ap.add_argument('--workers', type=int, default=6)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent
    public_episodes = [x for x in json.loads((root/'public-holdout.json').read_text())['episodes'] if x['suite'] != 'manual2driver']
    public_seeds = {x['episode_seed'] for x in public_episodes}
    public_cases = {x['id'] for x in public_episodes}
    if len(public_episodes) != 88:
        raise ValueError(f'Expected 88 public self-test cases, got {len(public_episodes)}')
    goals = {'potentiostat': {'nominal': (120,240,120), 'recovery': (60,120,60)},
             'ppms': {'nominal': (126,234,0), 'recovery': (63,117,0)}}[args.suite]
    start = 8_300_000 if args.suite == 'potentiostat' else 8_400_000
    counts, rejects, turns, scores, seeds = Counter(), Counter(), Counter(), [], []
    examples = 0
    load_halo_stack(Path(args.inputs))  # Fail once before worker creation if the genuine stack is unavailable.
    with (out/'episodes.jsonl').open('w', encoding='utf8') as data, (out/'receipts.jsonl').open('w', encoding='utf8') as receipts, (out/'quarantine-worked.jsonl').open('w', encoding='utf8') as quarantine, mp.Pool(args.workers, init, (args.inputs, args.suite, public_seeds)) as pool:
        nextseed = start
        for kind in ('nominal', 'recovery'):
            for difficulty, goal in zip(('easy','standard','adversarial'), goals[kind]):
                attempts = 0
                while counts[kind,difficulty] < goal and attempts < max(500, goal*20):
                    n = min(48, max(12, (goal-counts[kind,difficulty])*2))
                    requests = [(s,difficulty,kind) for s in range(nextseed,nextseed+n)]
                    nextseed += n; attempts += n
                    for seed, result, errors in pool.imap_unordered(run_one, requests, chunksize=1):
                        if result is None:
                            rejects.update(errors); continue
                        if counts[kind,difficulty] >= goal:
                            continue
                        row, receipt, worked = result
                        if receipt['case_id'] in public_cases or seed in public_seeds or 50_000_000 <= seed <= 50_000_099:
                            raise ValueError('Reserved case or seed')
                        data.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n'); data.flush()
                        receipts.write(json.dumps(receipt, allow_nan=False)+'\n'); receipts.flush()
                        if args.suite == 'ppms':
                            quarantine.write(json.dumps({'prompt': worked, 'tools': row['tools'], 'source': row['source']+'-worked-v2'}, ensure_ascii=False, allow_nan=False)+'\n'); quarantine.flush()
                        counts[kind,difficulty] += 1; turns[receipt['assistant_turns']] += 1
                        scores.append(receipt['score']); seeds.append(seed); examples += 1
                    print(f'{args.suite} {kind} {difficulty}: {counts[kind,difficulty]}/{goal}, attempts={attempts}', flush=True)
                if counts[kind,difficulty] < goal:
                    print(f'Quota unmet for {kind}/{difficulty}', flush=True)
    sorted_scores = sorted(scores)
    manifest = {'teacher': 'deterministic code, not an LLM', 'teacher_revision': 'RCompute driver 837d709b and source files sha256',
       'source_sha256': {p.name:sha(p) for p in [root/'score.py',root/'estimators.py',Path(args.inputs)/'teacher_potentiostat.py']},
       'suite':args.suite, 'seeds':seeds, 'admission_threshold':0.85, 'judge_turn_cap':60, 'admitted':examples,
       'counts':{f'{k[0]}/{k[1]}':v for k,v in sorted(counts.items())}, 'turn_histogram':dict(sorted(turns.items())),
       'score_distribution': {'min':min(scores) if scores else None, 'mean':statistics.fmean(scores) if scores else None,
                              'median':statistics.median(scores) if scores else None, 'max':max(scores) if scores else None},
       'rejection_counts':dict(rejects), 'public_cases_checked':len(public_episodes), 'public_seed_overlap':len(set(seeds)&public_seeds),
       'public_case_id_overlap':len({f'{args.suite}-{s}' for s in seeds}&public_cases),
       'fresh_seed_overlap':len(set(seeds)&set(range(50_000_000,50_000_100))),
       'fresh_case_id_overlap':len({f'{args.suite}-{s}' for s in seeds}&{f'{args.suite}-{s}' for s in range(50_000_000,50_000_100)}),
       'case_overlap_definition':'exact suite-seed case ID; no claim about latent state collisions',
       'refusal_then_continue':'quarantined/not generated: native judge ends a standalone refusal turn',
       'worked_ppms':'quarantined: current stock template orders same-message text after tool frame',
       'episodes_sha256':sha(out/'episodes.jsonl'), 'receipts_sha256':sha(out/'receipts.jsonl'),
       'simulated_only':True, 'cstr_excluded':True}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n', encoding='utf8')
    print(f'DONE {args.suite} rows={examples} sha256={manifest["episodes_sha256"]}', flush=True)

if __name__ == '__main__':
    mp.freeze_support()
    main()
