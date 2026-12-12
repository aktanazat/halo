import hashlib
import json
import sys

src,out,n=sys.argv[1],sys.argv[2],int(sys.argv[3])
def enc(x): return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
with open(src,encoding='utf8') as f,open(out,'w',encoding='utf8') as g:
    for i,line in enumerate(f):
        if i>=n: break
        x=json.loads(line); m=json.loads(x['row']['prompt']); acts=[]; observations=[]
        for z in m:
            if z['role']=='assistant': acts.extend(c['function'] for c in z.get('tool_calls',[]))
            if z['role']=='tool':
                v=json.loads(z['content'])
                if v.get('ok') and not v.get('warnings') and not v.get('safety_violations'):
                    observations.append({k:v[k] for k in ('step','telemetry','measurement') if k in v})
        semantic={'suite':x['meta']['suite'],'initial_observable':m[1]['content'],'faults':x['meta']['faults'],'actions':acts,'clean_observations':observations}
        x['meta']['semantic_sha256']=hashlib.sha256(enc(semantic).encode()).hexdigest()
        g.write(enc(x)+'\n')
    else: i+=1
    if i<n: raise SystemExit('insufficient complete rows')
