"""Run the frozen train-only panel through genuine Halo and write diagnostic metrics."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

from estimators import Tape, potentiostat, potentiostat_teacher_acquisition, ppms

REV = '4d7ae4984b7db7de8f8457170b3f1a419ee76d52'
TEMPLATE = 'ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4'
REPLICATES = 16


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, payload):
    path.write_text(json.dumps(payload, allow_nan=False, indent=2, ensure_ascii=False)+'\n', encoding='utf8')


def decomposition(task, suite, parameters, valid, metrics):
    if not valid or metrics['irreversible_damage']:
        if metrics['task_score'] != 0:
            raise RuntimeError('Unexpected nonzero rejected score')
        return {}, {'gate': 1.0}, None
    truth = task.env._truth()  # Post-terminal diagnostics only. The policy gets the briefing and wire observations.
    delta = lambda key: parameters[key]-truth[key]
    ratio = lambda key: math.log(parameters[key]/truth[key])
    if suite == 'potentiostat':
        residual = {key: ratio(key) for key in ('k0_m_s', 'D_m2_s', 'Rs_ohm', 'Cdl_F')}
        residual['alpha'] = delta('alpha')/.2
        if 'E0_V' in parameters:
            residual['E0_V'] = delta('E0_V')/.10
    else:
        grid = [2+i*.5 for i in range(33)]
        def boundary(p, t):
            return p['B_c0_T']*max(0., 1-(t/p['T_c_K'])**p['alpha'])
        b = math.sqrt(statistics.fmean((boundary(parameters,t)-boundary(truth,t))**2 for t in grid))
        residual = {'T_c_K': delta('T_c_K')/2, 'B_c0_T': delta('B_c0_T'),
                    'alpha': delta('alpha')/.5, 'boundary': b/.35}
    squares = {k: v*v for k, v in residual.items()}
    total = sum(squares.values())
    rmse = math.sqrt(total/len(residual))
    if not math.isclose(rmse, metrics['parameter_rmse'], abs_tol=1e-10):
        raise RuntimeError('Residual attribution failed judge cross-check')
    loss = 1-metrics['task_score']
    return residual, {k: v*loss/total if total else 0. for k, v in squares.items()}, truth


def run_episode(upstream, halo, teacher, heuristic, suite, seed, panel, faults, arm, replicate=0, *, difficulty='standard'):
    if not 1_000_000 <= seed < 10_000_000 or halo.split_seed('train', seed) != seed:
        raise ValueError('Not a train seed')
    from score_teachers import TraceRecorder, TURNS
    task = halo.LabTask(suite, seed, difficulty, split='train', faults=faults)
    env = SimpleNamespace(briefing=halo.compact(task.briefing))
    tape = Tape('round3' if arm == 'teacher_acquisition_round3' else arm, replicate)
    if arm == 'heuristic':
        policy = heuristic[suite](env)
    elif arm == 'teacher_potentiostat':
        policy = teacher.policy(env)
    elif arm == 'teacher_acquisition_round3':
        if suite != 'potentiostat':
            raise ValueError('Only Potentiostat has a stock teacher acquisition to swap')
        policy = potentiostat_teacher_acquisition(env, tape, teacher.policy)
    elif suite == 'potentiostat':
        policy = potentiostat(env, tape, Tape('exact'), teacher._service)
    else:
        policy = ppms(env, tape, Tape('exact'))

    class WorkedMock(upstream.MockChatClient):
        def complete(self, messages, tools, seed):
            self.tools = tools
            reply = super().complete(messages, tools, seed)
            if reply.get('tool_calls', [{}])[0].get('function', {}).get('name') == 'submit_result':
                reply['content'] = tape.content()
            return reply

    client = WorkedMock(task, policy)
    recorder = TraceRecorder()
    messages = upstream.run_chat(task, client, recorder, TURNS, 0)
    metrics = task.finish()
    terminals = [(n, a, o) for n, a, o in recorder.calls if n in ('submit_result', 'emergency_stop')]
    submitted = bool(terminals and terminals[-1][0] == 'submit_result')
    payload = terminals[-1][1] if submitted else {}
    error = task.env._metrics.details.get('submission_error')
    parameters = payload.get('parameters', {})
    valid = bool(submitted and parameters and not error)
    residual, loss, truth = decomposition(task, suite, parameters, valid, metrics)
    acquisitions = [(name, arguments, observation) for name, arguments, observation in recorder.calls
                    if name not in ('submit_result', 'emergency_stop')]
    sequence = hashlib.sha256(json.dumps(acquisitions, sort_keys=True).encode()).hexdigest()
    row = dict(metrics, suite=suite, seed=seed, difficulty=difficulty, panel=panel, scheduled_faults=faults,
               arm=arm, replicate=replicate,
               valid_submit=valid, submitted=submitted, submission_error=error,
               parameters=parameters, truth=truth, residual=residual, loss=loss,
               assistant_turns=sum(m['role'] == 'assistant' for m in messages),
               evidence_steps=payload.get('evidence_steps', []), arithmetic_ops=len(tape.steps),
               acquisition_sha256=sequence, violations_in_observations=sum(bool(o.get('safety_violations')) for _,_,o in recorder.calls),
               failure_note=tape.reads[-1] if tape.reads and tape.reads[-1].startswith('Estimator stop') else None,
               unsuccessful_tools=[(n,o.get('error')) for n,_,o in recorder.calls if not o.get('ok')])
    return row, messages, client.tools


def example(path, row, messages, tools):
    from transformers import AutoProcessor
    from evals.halo.hf_client import GemmaClient, adapt_messages
    from functools import partial

    assets = Path.home()/'.cache'/'huggingface'/'hub'/'models--google--gemma-4-26B-A4B-it'/'snapshots'/REV
    template_sha = sha(assets/'chat_template.jinja')
    if template_sha != TEMPLATE:
        raise RuntimeError('Gemma template pin mismatch')
    processor = AutoProcessor.from_pretrained(assets, local_files_only=True, token=False)
    render = partial(processor.apply_chat_template, tools=tools, add_generation_prompt=False)
    count_ids = partial(processor.tokenizer.encode, add_special_tokens=False)
    client = GemmaClient(None, processor, None)
    token_counts = []
    adapted = adapt_messages(messages)
    for i, message in enumerate(adapted):
        if message['role'] != 'assistant':
            continue
        # Reuse the native argument grammar, but splice visible content before
        # the frame. Gemma's stock renderer puts same-message content after it.
        rendered = render(adapted[:i+1], tokenize=False)
        frame = '<|tool_call>'+rendered.rsplit('<|tool_call>', 1)[1].split('<tool_call|>', 1)[0]+'<tool_call|>'
        content = message.get('content', '').strip()
        target = (content+'\n' if content else '')+frame+'<turn|>'
        ids = count_ids(target)
        if content:
            prefix = processor.apply_chat_template(adapted[:i], tools=tools, add_generation_prompt=True,
                                                   tokenize=True, return_dict=True)['input_ids']
            if prefix and isinstance(prefix[0], list):
                prefix = prefix[0]
            decoded = processor.tokenizer.decode(ids, skip_special_tokens=False)
            parsed = client._parse_reply(decoded, prefix, tools, False)
            f = parsed['tool_calls'][0]['function']
            expected = message['tool_calls'][0]['function']
            if f['name'] != expected['name'] or json.loads(f['arguments']) != expected['arguments']:
                raise RuntimeError('Native evaluator did not round-trip the worked submit arguments')
            visible_preserved = (parsed['content'].strip() == content)
            submit_target = target
        if len(ids) > 4096:
            raise RuntimeError('Rendered assistant completion exceeds evaluator cap')
        token_counts.append(len(ids))
    last = next(m for m in reversed(adapted) if m['role'] == 'assistant')
    native_full = render(adapted, tokenize=True, return_dict=True)['input_ids']
    if native_full and isinstance(native_full[0], list):
        native_full = native_full[0]
    # Only round3 examples are eligible; the model input contains no grades or hidden truth.
    write(path, {'label': 'script-generated train-seed arithmetic example, not a scored model completion',
                 'episode_seed': row['seed'], 'suite': row['suite'], 'model_revision': REV,
                 'template_sha256': template_sha, 'assistant_tokens': token_counts,
                 'max_assistant_tokens': max(token_counts), 'submit_turn_tokens': token_counts[-1],
                 'native_full_episode_tokens': len(native_full), 'arithmetic_ops': row['arithmetic_ops'],
                 'target_text': submit_target, 'native_parser_preserved_visible_content': visible_preserved,
                 'visible_submit_message': last, 'prompt': adapted, 'tools': tools})
    return dict(submit_turn=token_counts[-1], max_turn=max(token_counts), native_full_episode=len(native_full),
                assistant_total=sum(token_counts), turns=len(token_counts), seed=row['seed'],
                native_parser_preserved_visible_content=visible_preserved)


def quantile(scores, p):
    return statistics.quantiles(scores, n=100, method='inclusive')[p-1]


def summary_row(rows, baseline, exact, suite, arm, panel):
    scores = sorted(r['task_score'] for r in rows)
    losses = {k for r in rows for k in r['loss']}
    delta = lambda reference: statistics.fmean(r['task_score']-reference[r['suite'],r['seed']] for r in rows)
    return dict(suite=suite, arm=arm, panel=panel, runs=len(rows), cases=len({r['seed'] for r in rows}),
                mean=statistics.fmean(scores), median=statistics.median(scores), sd=statistics.pstdev(scores),
                min=scores[0], p10=quantile(scores,10), p90=quantile(scores,90), max=scores[-1],
                delta_heuristic=delta(baseline), delta_exact=delta(exact), ge85=sum(s>=.85 for s in scores),
                ge90=sum(s>=.90 for s in scores), valid=sum(r['valid_submit'] for r in rows),
                violations=sum(bool(r['safety_violation_count'] or r['violations_in_observations']) for r in rows),
                max_turns=max(r['assistant_turns'] for r in rows), max_ops=max(r['arithmetic_ops'] for r in rows),
                max_budget=max(r['budget_used'] for r in rows),
                loss={k: statistics.fmean(r['loss'].get(k,0) for r in rows) for k in sorted(losses)})


def load_halo_stack(inputs):
    root = Path(__file__).resolve().parent
    sim = inputs/'simulator'
    sys.path[:0] = [str(sim), str(sim/'src'), str(inputs)]
    import evals
    evals.__path__.append(str(root.parent.parent/'evals'))
    from source_pin import LAB_OS_COMMIT, check_vendored_source
    tree_sha = check_vendored_source(sim, LAB_OS_COMMIT)
    from evals import run_baselines as upstream
    from evals.policies import HEURISTICS
    from lab_os import halo_env
    from score_teachers import TURNS
    import teacher_potentiostat
    if not halo_env.HALO_AVAILABLE:
        raise RuntimeError('Genuine Halo could not load; refusing stand-ins')
    return (upstream, halo_env, teacher_potentiostat, HEURISTICS), LAB_OS_COMMIT, tree_sha, TURNS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('inputs', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--no-examples', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    stack, LAB_OS_COMMIT, tree_sha, TURNS = load_halo_stack(args.inputs)
    from score_teachers import SUITES, COUNT, START, panel
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    examples = {}
    rows = []
    arms = {}
    for suite in SUITES:
        arms[suite] = ('heuristic', 'exact', 'round3', 'error02', 'error05')
        if suite == 'potentiostat':
            arms[suite] += ('teacher_potentiostat',)
        for seed, stratum, faults in panel(suite):
            exact_receipt = None
            for arm in arms[suite]:
                for replicate in range(REPLICATES if arm.startswith('error') else 1):
                    row, messages, tools = run_episode(*stack, suite, seed, stratum, faults, arm, replicate)
                    rows.append(row)
                    if arm == 'exact':
                        exact_receipt = row['acquisition_sha256']
                    if arm in ('round3','error02','error05') and row['acquisition_sha256'] != exact_receipt:
                        raise RuntimeError('Arithmetic arm changed instrument acquisitions')
                    if (arm == 'round3' and stratum == 'standard_clean' and row['task_score'] >= .85
                            and suite not in examples):
                        examples[suite] = (row,messages,tools)
    raw = output/'per-seed-metrics.jsonl'
    raw.write_text(''.join(json.dumps(r, ensure_ascii=False, allow_nan=False)+'\n' for r in rows), encoding='utf8')
    exact = {(r['suite'],r['seed']):r['task_score'] for r in rows if r['arm'] == 'exact'}
    baseline = {(r['suite'],r['seed']):r['task_score'] for r in rows if r['arm'] == 'heuristic'}
    summary = []
    for suite in SUITES:
        for arm in arms[suite]:
            for s in ('pooled','standard_auto','standard_clean','standard_challenge'):
                sample = [r for r in rows if r['suite'] == suite and r['arm'] == arm and (s == 'pooled' or r['panel'] == s)]
                summary.append(summary_row(sample, baseline, exact, suite, arm, s))
    receipt = dict(label=f'preliminary, train-seed subset, {COUNT} cases, seed 0', start=START,
                   genuine_halo=True, turn_cap=TURNS, simulator_commit=LAB_OS_COMMIT, simulator_tree_sha256=tree_sha,
                   driver_sha256={p.name:sha(p) for p in (Path(__file__),root/'estimators.py',
                                   args.inputs/'source_pin.py', args.inputs/'score_teachers.py', args.inputs/'teacher_potentiostat.py')},
                   sensitivity_replicates=REPLICATES,
                   sensitivity='Independent balanced-in-expectation ± error at each scalar operation, fixed r=0..15 across paired episodes; raw reads and fixed constants unperturbed; acquisition hashes invariant',
                   summary=summary)
    write(output/'summary.json', receipt)
    if not args.no_examples:
        if examples.keys() != set(SUITES):
            raise RuntimeError(f'Missing viable trace example: {set(SUITES)-examples.keys()}')
        receipt['traces'] = {s:example(output/f'example-{s}.json',*examples[s]) for s in SUITES}
        write(output/'summary.json', receipt)
    for s in summary:
        if s['panel'] == 'pooled':
            print(s['suite'], s['arm'], round(s['mean'],6), s['valid'], s['runs'], s['max_turns'], s['max_ops'])
    files = sorted(p for p in output.iterdir() if p.name != 'MANIFEST.sha256')
    (output/'MANIFEST.sha256').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in files), encoding='ascii')


if __name__ == '__main__':
    main()
