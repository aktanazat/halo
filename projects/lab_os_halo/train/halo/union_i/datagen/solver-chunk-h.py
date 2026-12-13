"""Observation-only deterministic simulated instrument trajectories.

All instruments, data and replays are simulated. No real hardware was used.
The controller consumes only briefing and tool replies. Submission occurs once;
only afterwards is the simulator's score read. No hidden simulator state is read.
"""
import hashlib
import json
import math
import os
import threading
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit
from lab_os import halo_env as h

NOTICE = 'All instruments, data and replays are simulated. No real hardware was used.'
SOURCE = 'ppmspot-observation-only-independent-physics-chunk-v1'
SUITE = os.environ['CHUNK_SUITE']
LOW, HIGH = int(os.environ['CHUNK_LOW']), int(os.environ['CHUNK_HIGH'])
DIFFICULTY = os.environ['CHUNK_DIFFICULTY']
RUN_NAME = os.environ['CHUNK_RUN_NAME']
ALLOWED = {'ppms': [(8455996, 8456400)], 'potentiostat': [(7391100, 7392000), (8457000, 8457100)]}
if SUITE not in ALLOWED or DIFFICULTY not in ('easy', 'standard') or not any(a <= LOW < HIGH <= b for a, b in ALLOWED[SUITE]) or HIGH - LOW > 32:
    raise ValueError('chunk outside assigned disjoint suite band or 32-seed maximum')
BANDS = {SUITE: (LOW, HIGH)}

def wire(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)

def sha(x):
    return hashlib.sha256(x.encode()).hexdigest()

class Session:
    def __init__(self, suite, seed):
        self.task = h.LabTask(suite, seed, DIFFICULTY, split='train', faults=[])
        self.messages = [{'role': 'system', 'content': h.SYSTEM_PROMPT},
                         {'role': 'user', 'content': h.TASK_PROMPTS[suite] + '\n\nInstrument briefing: ' + json.dumps(h.compact(self.task.briefing))}]
        self.tools = [{'type':'function', 'function': {'name': s.name, 'description': s.description, 'parameters': s.parameters}} for s in self.task.tools]
        self.steps = []

    def call(self, name, **args):
        if len(self.steps) >= 60:
            raise RuntimeError('60-call episode budget reached before submission')
        ident = 'call_' + str(len(self.steps))
        self.messages.append({'role':'assistant', 'content':'', 'tool_calls':[{'id':ident, 'type':'function', 'function':{'name':name, 'arguments':args}}]})
        reply = self.task.call(name, args)
        self.messages.append({'role':'tool', 'tool_call_id':ident, 'content':json.dumps(reply)})
        self.steps.append({'name':name, 'arguments':args, 'observation':reply})
        if not reply.get('ok') or reply.get('safety_violations') or reply.get('warnings'):
            raise RuntimeError('unsafe or unsuccessful tool reply: ' + wire(reply))
        return reply

    def submit(self, parameters, evidence):
        reply = self.call('submit_result', parameters=parameters, evidence_steps=evidence)
        if not reply.get('done') or 'submission_error' in reply:
            raise RuntimeError('submission failed: ' + wire(reply))
        return self.task.finish()

# Standard difficulty carries a 1400 action budget (easy is larger); shorter first stabilisation keeps the
# episode inside it. The briefing shows budget_limit; no hidden state is read.
STAB = 180 if DIFFICULTY == 'easy' else int(os.environ.get('CHUNK_STAB', '120'))

def ppms(s):
    s.call('read_telemetry')
    s.call('configure_lockin', excitation_mA=0.3, integration_s=3.0)
    s.call('read_telemetry')
    s.call('set_switch_heater', enabled=True, psu_current_A=0.0)
    s.call('read_telemetry')
    points, evidence = [], []
    for index, temp in enumerate((4.0, 8.0, 12.0)):
        s.call('set_temperature', temperature_K=temp)
        s.call('quench_recovery_or_stabilize', mode='stabilize', seconds=STAB)
        status = s.call('read_telemetry')['telemetry']
        while not status['settled']:
            s.call('quench_recovery_or_stabilize', mode='stabilize', seconds=45)
            status = s.call('read_telemetry')['telemetry']
        levels = np.linspace(0, 5.5, 5)
        if index % 2:
            levels = levels[::-1]
        for field in levels:
            if abs(field - status['B_field']) > 0.00001:
                s.call('set_field', field_T=float(field), rate_T_s=0.019)
                status = s.call('read_telemetry')['telemetry']
            result = s.call('measure_transport')
            m = result['measurement']
            points.append((m['T_sample_K'], abs(m['B_field_T']), m['resistance_ohm']))
            evidence.append(result['step'])
    arr = np.array(points)
    def residual(x):
        tc, b0, exponent, rn, width = x
        pred = rn * (1 + .01 * arr[:, 1]) * expit(((arr[:, 0] / tc)**exponent + arr[:, 1]/b0 - 1)/width)
        return (pred - arr[:, 2])
    fit = least_squares(residual, [12, 4.5, 1.9, 16, .035], bounds=([6,2,.5,3,.005],[18,8,4,40,.1]), max_nfev=500)
    tc,b0,exponent = map(float, fit.x[:3])
    return s.submit({'T_c_K':tc,'B_c0_T':b0,'alpha':exponent}, evidence)

def expand(x):
    if isinstance(x, dict):
        return np.asarray(x['start'] + x['step'] * np.arange(x['count']), dtype=float)
    return np.asarray(x, dtype=float)

def cv_prediction(potential, rate, k, a, diffusion, resistance, capacitance, e0):
    # Semi-infinite planar diffusion via the standard history convolution and
    # implicit Butler-Volmer kinetics. No simulator internals are consulted.
    n = len(potential); half = (n - 1)//2
    dt = abs(potential[half]-potential[0])/(half*rate)
    weights = np.sqrt(np.arange(n+1)+1)-np.sqrt(np.arange(n+1))
    weights *= 2 * math.sqrt(dt/(math.pi*diffusion))
    flux = np.zeros(n); current = np.zeros(n)
    gain = 96485.33212*0.25e-4; beta=96485.33212/(8.314462618*298.15)
    for i, voltage in enumerate(potential):
        history = float(np.dot(flux[:i], weights[i:0:-1])) if i else 0.0
        history = min(1.0,max(0.0,history))
        cap = capacitance*rate*(1 if i<=half else -1)
        y = voltage-e0-resistance*(current[i-1] if i else 0)
        for _ in range(35):
            f=k*math.exp(max(-600,min(600,beta*(1-a)*y)))
            r=k*math.exp(max(-600,min(600,-beta*a*y)))
            j=(f*(1-history)-r*history)/(1+weights[0]*(f+r))
            amperes=gain*j+cap
            error=y+resistance*amperes-(voltage-e0)
            deriv=(beta*(1-a)*f*(1-history-weights[0]*j)+beta*a*r*(history+weights[0]*j))/(1+weights[0]*(f+r))
            step=error/(1+resistance*gain*deriv)
            y -= step
            if abs(step)<1e-10: break
        flux[i]=j; current[i]=amperes
    return current

def pot(s):
    s.call('measure_ocp')
    s.call('read_cell_status')
    eis=s.call('run_eis', f_min_Hz=0.5, f_max_Hz=100000, amplitude_mV=5)
    obs=eis['measurement']; f=expand(obs['frequency_Hz']); z=expand(obs['Z_real_ohm'])+1j*expand(obs['Z_imag_ohm'])
    F=96485.33212; RT=8.314462618*298.15; area=.25e-4
    def residual(x):
        k,d,r,c=np.exp(x); omega=2*math.pi*f
        rct=RT/(F**2*area*k*.5)
        w=RT*(1-1j)*4/(F**2*area*np.sqrt(2*d*omega))
        predicted=r+1/(1j*omega*c+1/(rct+w))
        error=(predicted-z)/np.maximum(np.abs(z),10)
        return np.r_[error.real,error.imag]
    fit=least_squares(residual,np.log([.0002,8e-10,50,1e-5]),bounds=(np.log([1e-7,1e-12,.1,1e-8]),np.log([.1,1e-7,1e5,1e-2])),max_nfev=500)
    k,d,r,c=map(float,np.exp(fit.x))
    scans=[]; evidence=[eis['step']]
    for rate in (.05,.2):
        s.call('set_potential_window', E_min_V=-.3,E_max_V=.45,scan_rate_V_s=rate)
        s.call('read_cell_status')
        result=s.call('run_cv'); m=result['measurement']; evidence.append(result['step'])
        scans.append((expand(m['potential_V']), expand(m['current_A']), rate))
    # OCP is the observed, noisy formal potential. Fit it jointly with alpha to
    # avoid attributing the measured reference uncertainty to transfer symmetry.
    ocp=float(s.steps[0]['observation']['measurement']['ocp_V'])
    def cv_error(x):
        a,e0=x
        return np.concatenate([(cv_prediction(p,v,k,a,d,r,c,e0)-cur)*1e6 for p,cur,v in scans])
    fit2=least_squares(cv_error,[.5,ocp],bounds=([.05,ocp-.01],[.95,ocp+.01]),max_nfev=80)
    return s.submit({'k0_m_s':k,'alpha':float(fit2.x[0]),'D_m2_s':d,'Rs_ohm':r,'Cdl_F':c,'E0_V':float(fit2.x[1])}, evidence)

def main():
    def heartbeat():
        while True:
            print('HEARTBEAT', int(time.time()), NOTICE, flush=True)
            time.sleep(55)
    threading.Thread(target=heartbeat, daemon=True).start()
    out=Path('result'); out.mkdir(exist_ok=False)
    pins={'notice':NOTICE,'source':SOURCE,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'train_bands':BANDS,'difficulty':DIFFICULTY,'faults':[], 'grade_version':1, 'split':'train', 'generated_tokens':None,'generated_tokens_reason':'deterministic algorithm; no model generation','halo_available':h.HALO_AVAILABLE, 'runner':'standalone pinned LabTask: original simulator and grade; no mocked environment or grade', 'max_assistant_calls':60, 'run_name':RUN_NAME}
    (out/'run-pins.json').write_text(wire(pins)+'\n',encoding='utf-8')
    counts={suite: 0 for suite in BANDS}; selected=[]
    rows=(out/'rows.src.jsonl').open('x',encoding='utf-8',newline='\n')
    provout=(out/'provenance.jsonl').open('x',encoding='utf-8',newline='\n')
    def update_manifest():
        manifest={'notice':NOTICE,'bands':BANDS,'selected':{suite:[p['seed'] for _,p in selected if p['suite']==suite] for suite in BANDS},'counts':counts,'seed_uniqueness':len({p['seed'] for _,p in selected})==len(selected),'cross_arm_isolation':'assigned exclusive by manager MGR r9; independent receipt required','overlap_receipt':'pending independent audit; do not seal','source':SOURCE}
        (out/'seed-band-manifest.json').write_text(wire(manifest)+'\n',encoding='utf-8')
    update_manifest()
    with (out/'attempts.jsonl').open('x',encoding='utf-8',newline='\n') as raw:
        for suite,(lo,hi) in BANDS.items():
            count=0
            for seed in range(lo,hi):
                s=None; metric=None; error=None
                try:
                    s=Session(suite,seed)
                    metric=(ppms if suite=='ppms' else pot)(s)
                except Exception as exc:
                    error=type(exc).__name__+': '+str(exc)
                row={'prompt':s.messages,'tools':s.tools} if s else None
                good=bool(metric and metric['task_score']>=.95 and metric['safety_violation_count']==0 and s.task.submitted and s.task.done and not metric['irreversible_damage'] and len(s.steps)<=60)
                attempt={'notice':NOTICE,'suite':suite,'seed':seed,'item_id':f'{suite}-{seed}','attempt_index':0,'reward':metric['task_score'] if metric else None,'completed':bool(metric and s.task.submitted),'violations':metric['safety_violation_count'] if metric else None,'generated_tokens':None,'generated_tokens_reason':pins['generated_tokens_reason'],'source_run':RUN_NAME,'solver_identity':SOURCE,'steps':s.steps if s else [],'row':row,'metrics':metric,'error':error,'admitted':good}
                raw.write(wire(attempt)+'\n'); raw.flush()
                if good:
                    assistants=[m for m in row['prompt'] if m['role']=='assistant']
                    prov={k:attempt[k] for k in ('suite','seed','item_id','attempt_index','reward','generated_tokens','generated_tokens_reason','source_run','solver_identity')}
                    prov.update(assistant_sha256=sha(wire(assistants)+'\n'), row_sha256=sha(wire(row)+'\n'), notice=NOTICE)
                    selected.append((row,prov)); count+=1
                    rows.write(wire(row)+'\n'); rows.flush()
                    provout.write(wire(prov)+'\n'); provout.flush()
                    counts[suite]=count
                    update_manifest()
                print(suite,seed,'accepted',count,'error',error,flush=True)
                if count>=HIGH-LOW: break
            counts[suite]=count
    rows.close(); provout.close()
    update_manifest()
    print('COUNTS',wire(counts),flush=True)

if __name__=='__main__': main()
