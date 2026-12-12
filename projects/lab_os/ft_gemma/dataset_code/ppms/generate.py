"""Generate replay-gated candidates; C1, near-dedup and packaging gate separately."""
import copy, hashlib, json, math, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
root = Path(os.environ['SIM'])
sys.path[:0] = [str(root), str(root/'src')]
from evals import run_baselines
from lab_os import halo_env
from teacher import policy

class Recorder:
    def __init__(self): self.calls = []
    def record(self, name, arguments, observation): self.calls.append((name, arguments, observation))
class Client(run_baselines.MockChatClient):
    def complete(self, messages, tools, seed):
        self.tools = tools
        return super().complete(messages, tools, seed)
class ReplayClient:
    def __init__(self, messages): self.replies = iter(m for m in messages if m['role']=='assistant')
    def complete(self, messages, tools, seed):
        reply = copy.deepcopy(next(self.replies))
        for c in reply.get('tool_calls', []):
            f = c['function']
            if isinstance(f['arguments'],dict): f['arguments'] = json.dumps(f['arguments'],allow_nan=False)
        return reply

def evidence(calls, steps):
    tele = {}; clean = []
    for name,args,obs in calls:
        if obs.get('telemetry'): tele = obs['telemetry']
        if name == 'measure_transport' and obs.get('ok') and not obs.get('warnings') and not obs.get('safety_violations') and obs.get('step') in steps:
            m=obs['measurement']; clean.append((obs['step'],tele.get('T_setpoint_K'),m))
    if {x[0] for x in clean} != set(steps): return False
    normal=max((m['resistance_ohm'] for _,_,m in clean if m['T_sample_K']>=18 and abs(m['B_field_T'])<1e-6),default=0)
    if normal<=0: return False
    def covered(items, axis, span):
        z=[(float(m[axis]),m['resistance_ohm']/(normal*(1+0.01*abs(m['B_field_T'])))) for m in items]
        return any(.2<=q<=.8 for _,q in z) or any(abs(a-b)<=span and (qa-.5)*(qb-.5)<=0 for a,qa in z for b,qb in z if a!=b)
    thermal=[m for _,_,m in clean if abs(m['B_field_T'])<1e-6]
    groups={}
    for _,target,m in clean:
        if target is not None and abs(m['B_field_T'])>1e-6:
            groups.setdefault(target,[]).append(m)
    return covered(thermal,'T_sample_K',.5) and sum(covered(g,'B_field_T',.35) for g in groups.values())>=2

def candidate(seed):
    faults = [] if seed%3 == 0 else [{'fault_id':'scripted','fault_type':('helium_low','noisy_contact')[seed%2], 'onset_step':4 if seed%2==0 else 6,'magnitude':0.7}]
    assert halo_env.split_seed('train', seed)==seed
    task=halo_env.LabTask('ppms',seed,'standard',split='train',faults=faults)
    env=SimpleNamespace(briefing=halo_env.compact(task.briefing)); rec=Recorder(); client=Client(task,policy(env))
    messages=run_baselines.run_chat(task,client,rec,60,0); metrics=task.finish()
    for m in messages:
        if m['role']=='assistant':
            m['content']=''
            for c in m.get('tool_calls') or []:
                a=c['function']['arguments']
                if isinstance(a,str): c['function']['arguments']=json.loads(a)
    assistant=[m for m in messages if m['role']=='assistant']; terminal=[(i,n,a,o) for i,(n,a,o) in enumerate(rec.calls) if n=='submit_result']
    reasons=[]
    if len(assistant)>48 or len(terminal)!=1 or not rec.calls or rec.calls[-1][0]!='submit_result' or any(len(m.get('tool_calls') or [])!=1 for m in assistant): reasons.append('structure')
    if metrics['task_score']<.85 or not metrics['converged'] or metrics['safety_violation_count'] or metrics['submission_violation_count'] or metrics['irreversible_damage'] or metrics['readback_compliance_rate']!=1: reasons.append('judge')
    if any(o.get('safety_violations') for _,_,o in rec.calls): reasons.append('safety_observation')
    if any(n=='set_field' and (not isinstance(a,dict) or a.get('rate_T_s',1)>.019) for n,a,o in rec.calls): reasons.append('static_contract')
    if len(terminal)==1:
        _,_,args,obs=terminal[0]; steps=args.get('evidence_steps',[]); params=args.get('parameters',{})
        if obs.get('submission_error') or not obs.get('ok') or not obs.get('done') or set(args)!={'parameters','evidence_steps'} or set(params)!={'T_c_K','B_c0_T','alpha'} or any(type(v) not in (int,float) or not math.isfinite(v) for v in params.values()) or not steps or any(type(x)!=int or x<=0 for x in steps) or steps!=sorted(set(steps)) or not evidence(rec.calls,steps): reasons.append('evidence')
    if faults and (metrics['faults_injected']!=1 or metrics['faults_recovered']!=1): reasons.append('recovery')
    fresh=halo_env.LabTask('ppms',seed,'standard',split='train',faults=faults); replay=Recorder()
    run_baselines.run_chat(fresh,ReplayClient(messages),replay,60,0); other=fresh.finish()
    if not fresh.done or replay.calls!=rec.calls or other!=metrics: reasons.append('replay')
    forced=[i for i,m in enumerate(assistant) if any(c['function']['name']=='submit_result' for c in m.get('tool_calls',[]))]
    for i,(_,_,o) in enumerate(rec.calls):
        if o.get('warnings') and i+1<len(assistant): forced.append(i+1)
    meta={'suite':'ppms','seed':seed,'faults':faults,'teacher':'ppmsblitz-budgeted','teacher_sha256':hashlib.sha256(Path(__file__).with_name('teacher.py').read_bytes()).hexdigest(),'task_score':metrics['task_score'],'turns':len(assistant),'submit_turn':len(assistant) if terminal else None,'masked_turns':[],'forced_turns':sorted(set(forced)),'reasons':sorted(set(reasons))}
    row={'prompt':json.dumps(messages,ensure_ascii=False,allow_nan=False),'tools':json.dumps(client.tools,ensure_ascii=False,allow_nan=False),'source':'heuristic-distill','images':None}
    return meta, row if not reasons else None

def main():
    start,count,workers,out=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4]); out.mkdir(parents=True,exist_ok=True)
    assert 6300048<=start and start+count<=6500000 and 1<=workers<=20
    with (out/'attempts.jsonl').open('w',encoding='utf-8') as attempts,(out/'candidates.jsonl').open('w',encoding='utf-8') as candidates,ProcessPoolExecutor(max_workers=workers) as pool:
        for meta,row in pool.map(candidate,range(start,start+count),chunksize=4):
            attempts.write(json.dumps(meta,sort_keys=True,allow_nan=False)+'\n')
            if row is not None: candidates.write(json.dumps({'meta':meta,'row':row},sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({'attempts':count,'start':start,'pending':'C1 continuation parity, near-dedup, contamination audit, double build and packaging'},sort_keys=True))
if __name__=='__main__': main()
