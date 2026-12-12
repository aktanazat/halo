"""PPMS semantic SHA and RData near-duplicate connected components."""
import hashlib, json, math, sys
from collections import defaultdict
from pathlib import Path

def q(x, step): return round(float(x)/step)
def norm(key, value):
    if isinstance(value,bool) or value is None: return value
    if isinstance(value,(int,float)):
        if key in ('T_sample_K','T_chamber','T_sample','T_setpoint_K','temperature_K','T_c_K'): return q(value,.25)
        if key in ('B_field','B_field_T','field_T','B_c0_T'): return q(abs(value),.1)
        if key in ('he_level_pct',): return q(value,2)
        if key in ('resistance_ohm',): return q(value,.25)
        if key=='alpha': return q(value,.02)
        return round(float(value),3)
    if isinstance(value,dict): return {k:norm(k,v) for k,v in sorted(value.items()) if k not in ('step','evidence_steps','budget_remaining','fault_id','seed')}
    if isinstance(value,list): return [norm(key,x) for x in value]
    return value

def features(record):
    meta,row=record['meta'],record['row']; messages=json.loads(row['prompt']); brief=json.loads(messages[1]['content'].split('Instrument briefing: ',1)[1]); initial=brief['telemetry']
    faults=[{k:v for k,v in f.items() if k!='fault_id'} for f in meta['faults']]
    events=[]; actions=[]; clean=[]; normal=[]
    for m in messages:
        if m['role']=='assistant':
            fn=m['tool_calls'][0]['function']; args=fn['arguments']; actions.append((fn['name'],args)); events.append(('a',fn['name'],norm('',args)))
        elif m['role']=='tool':
            obs=json.loads(m['content']); measurement=obs.get('measurement')
            if obs.get('ok') and not obs.get('warnings') and not obs.get('safety_violations') and measurement:
                clean.append(measurement)
                if 'resistance_ohm' in measurement and measurement['T_sample_K']>=18 and abs(measurement['B_field_T'])<1e-6: normal.append(measurement['resistance_ohm'])
            t=obs.get('telemetry',{}); physical={k:t[k] for k in ('T_sample','B_field','he_level_pct','switch_state') if k in t}
            if isinstance(measurement,dict):
                measurement_for_near={k:measurement[k] for k in ('T_sample_K','B_field_T','resistance_ohm','diagnoses','recovered') if k in measurement}
            else:
                measurement_for_near=measurement
            events.append(('o',norm('',physical),norm('',measurement_for_near),obs.get('warnings',[]),obs.get('ok')))
    assert normal
    def semantic(value):
        if isinstance(value,dict): return {k:semantic(v) for k,v in value.items() if k not in ('step','evidence_steps','fault_id','seed')}
        if isinstance(value,list): return [semantic(x) for x in value]
        if isinstance(value,tuple): return tuple(semantic(x) for x in value)
        return value
    exact=semantic({'suite':'ppms','scenario':{'difficulty':brief['difficulty'],'safety_bounds':brief['safety_bounds']},'initial':initial,'faults':faults,'actions':actions,'clean_measurements':clean})
    digest=hashlib.sha256(json.dumps(exact,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    group=('ppms',brief['difficulty'],tuple((f['fault_type'],f['onset_step']//2) for f in faults),q(initial['T_sample'],.25),q(abs(initial['B_field']),.1),q(initial['he_level_pct'],2),q(normal[0],1))
    encoded=[json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False) for x in events]
    grams=set(tuple(encoded[i:i+5]) for i in range(len(encoded)-4)) if len(encoded)>=5 else set()
    return digest, group, encoded, grams

def similarity(a,b):
    _,_,ea,ga=a; _,_,eb,gb=b
    if len(ea)<5 or len(eb)<5:
        from difflib import SequenceMatcher
        return SequenceMatcher(a=ea,b=eb,autojunk=False).ratio()
    union=len(ga|gb)
    return len(ga&gb)/union if union else 1

def main():
    files=sys.argv[1:-1]; out=Path(sys.argv[-1]); records=[]
    for path in files:
        with open(path,encoding='utf8') as f:
            records.extend(json.loads(line) for line in f)
    assert len({r['meta']['seed'] for r in records})==len(records)
    feature=[features(r) for r in records]; parent=list(range(len(records)))
    def find(x):
        while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
        return x
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b: parent[b]=a
    exact={}; groups=defaultdict(list)
    for i,f in enumerate(feature):
        digest,group,_,_=f
        if digest in exact: union(i,exact[digest])
        else: exact[digest]=i
        groups[group].append(i)
    comparisons=0; edges=0
    for group in groups.values():
        for j,i in enumerate(group):
            for k in group[:j]:
                comparisons+=1
                if similarity(feature[i],feature[k])>=.9: union(i,k); edges+=1
    components=defaultdict(list)
    for i in range(len(records)): components[find(i)].append(i)
    keep=[]; rejected=[]
    for ids in components.values():
        ids.sort(key=lambda i:(-records[i]['meta']['task_score'],records[i]['meta']['turns'],feature[i][0]))
        keep.append(ids[0]); rejected.extend(ids[1:])
    keep.sort(key=lambda i:records[i]['meta']['seed']); rejected.sort(key=lambda i:records[i]['meta']['seed'])
    out.mkdir(parents=True,exist_ok=True)
    for name,indices in (('kept.jsonl',keep),('dedup-rejected.jsonl',rejected)):
        with (out/name).open('w',encoding='utf8') as f:
            for i in indices:
                record=records[i]; record['meta']['semantic_sha256']=feature[i][0]
                f.write(json.dumps(record,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')
    summary={'input':len(records),'kept':len(keep),'dedup_rejected':len(rejected),'exact_sha_unique':len(exact),'near_edges':edges,'near_comparisons':comparisons,'recovery_kept':sum(bool(records[i]['meta']['faults']) for i in keep)}
    (out/'dedup-summary.json').write_text(json.dumps(summary,sort_keys=True)+'\n')
    print(json.dumps(summary,sort_keys=True))
if __name__=='__main__': main()
