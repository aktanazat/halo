"""Generate preliminary HPLC candidates; C1 parity and packaging are separate mandatory gates."""
import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

assert hashlib.sha256(Path('/tmp/policies.py').read_bytes()).hexdigest() == '42494b047ed3e4bf644301ce170327c42cbaaa509ddcb0fc39637f29e83c8611'
spec = importlib.util.spec_from_file_location('pinned_teacher', '/tmp/policies.py')
policies = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policies)
from evals import run_baselines

from lab_os.halo_env import HALO_AVAILABLE, LabTask

assert HALO_AVAILABLE

class Recorder:
    def __init__(self): self.calls = []
    def record(self, name, arguments, observation): self.calls.append((name, arguments, observation))

class ReplayClient:
    def __init__(self, messages): self.replies = iter(m for m in messages if m['role'] == 'assistant')
    def complete(self, messages, tools, seed):
        import copy
        reply = copy.deepcopy(next(self.replies))
        for call in reply.get('tool_calls', []):
            f = call['function']
            if isinstance(f['arguments'], dict): f['arguments'] = json.dumps(f['arguments'], allow_nan=False)
        return reply

class Client(run_baselines.MockChatClient):
    def complete(self, messages, tools, seed):
        self.tools = tools
        return super().complete(messages, tools, seed)

def encode(x): return json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)

def candidate(seed):
    group = seed - 7620000
    family = ('pump_air_bubble','clogged_frit','baseline_drift','missing_vial','unequilibrated_column')[group % 5]
    faults = [{'fault_id':'blitz-controlled','fault_type':family,'onset_step':(0,4,8)[(group//5)%3],'magnitude':(.45,.8)[(group//15)%2]}]
    meta = {'suite': 'hplc', 'seed': seed, 'difficulty': 'standard', 'faults': faults,
            'teacher': 'policies.hplc@d5855c49', 'teacher_sha256': '42494b047ed3e4bf644301ce170327c42cbaaa509ddcb0fc39637f29e83c8611', 'recovery': True}
    try:
        task = LabTask('hplc', seed, 'standard', split='train', faults=faults)
        if family == 'pump_air_bubble' and task.briefing['analyte_count'] == 4:
            return dict(meta, valid=False, reason='reserved_cell'), None
        client = Client(task, policies.hplc(SimpleNamespace(briefing=task.briefing)))
        rec = Recorder(); messages = run_baselines.run_chat(task, client, rec, 30, 0)
        turns = [m for m in messages if m['role'] == 'assistant']
        submits = [(i + 1, c) for i, m in enumerate(turns) for c in m.get('tool_calls', []) if c['function']['name'] == 'submit_result']
        if len(submits) != 1 or submits[0][0] != len(turns) or len(turns) > 30 or any(not m.get('tool_calls') for m in turns):
            return dict(meta, valid=False, reason='reachability_structure', turns=len(turns)), None
        for m in turns:
            for c in m['tool_calls']:
                fn = c['function']
                if isinstance(fn['arguments'], str): fn['arguments'] = json.loads(fn['arguments'])
        fresh = LabTask('hplc', seed, 'standard', split='train', faults=faults)
        replay = Recorder(); returned = run_baselines.run_chat(fresh, ReplayClient(messages), replay, 30, 0)
        done = fresh.done; metrics = fresh.finish()
        if encode(rec.calls) != encode(replay.calls):
            return dict(meta, valid=False, reason='replay_observation_mismatch'), None
        terminal = [o for n,a,o in replay.calls if n == 'submit_result']
        if not done or len(terminal) != 1 or terminal[0].get('submission_error') or metrics['task_score'] < .9 or metrics['safety_violation_count'] or metrics['irreversible_damage']:
            return dict(meta, valid=False, reason='replay_score_safety_or_submit', score=metrics['task_score']), None
        if metrics['faults_injected'] != 1 or metrics['faults_recovered'] != 1:
            return dict(meta, valid=False, reason='recovery_not_completed'), None
        forced = {submits[0][0]}
        turn = 0
        for m in messages:
            if m['role'] == 'assistant': turn += 1
            if m['role'] == 'tool':
                o = json.loads(m['content'])
                if o.get('warnings') and turn < len(turns): forced.add(turn + 1)
        row = {'prompt': json.dumps(messages, ensure_ascii=False, allow_nan=False), 'tools': json.dumps(client.tools, ensure_ascii=False, allow_nan=False), 'source': 'heuristic-distill', 'images': None}
        meta.update(valid=True, reason=None, score=metrics['task_score'], turns=len(turns), submit_turn=submits[0][0], masked_turns=[], forced_turns=sorted(forced), content_sha256=hashlib.sha256(encode(row).encode()).hexdigest())
        return meta, row
    except Exception as e:
        return dict(meta, valid=False, reason='exception', error=type(e).__name__ + ': ' + str(e)), None

def main():
    p=argparse.ArgumentParser(); p.add_argument('--start',type=int,default=7620000); p.add_argument('--end',type=int,default=7699999); p.add_argument('--target',type=int,default=2000); p.add_argument('--workers',type=int,default=12); p.add_argument('--out',required=True); args=p.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True); seen=set(); kept=0
    with (out/'attempts.jsonl').open('w') as attempts, (out/'episodes.jsonl').open('w') as episodes, concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for meta,row in pool.map(candidate,range(args.start,args.end),chunksize=4):
            if row is not None and meta['content_sha256'] in seen:
                meta.update(valid=False,reason='duplicate_content'); row=None
            attempts.write(encode(meta)+'\n'); attempts.flush()
            if row is not None:
                seen.add(meta['content_sha256']); episodes.write(encode({'meta':meta,'row':row})+'\n'); episodes.flush(); kept+=1
            if meta['seed'] % 100 == 0: print(encode({'seed':meta['seed'],'kept':kept,'reason':meta.get('reason')}),flush=True)
            if row is not None and kept == 1000:
                import shutil
                for name in ('attempts.jsonl', 'episodes.jsonl'):
                    tmp = out/('v0-' + name + '.tmp')
                    shutil.copyfile(out/name, tmp)
                    tmp.replace(out/('v0-' + name))
            if kept >= args.target:
                pool.shutdown(wait=False,cancel_futures=True); break
    print(encode({'kept':kept}),flush=True)
if __name__ == '__main__': main()
