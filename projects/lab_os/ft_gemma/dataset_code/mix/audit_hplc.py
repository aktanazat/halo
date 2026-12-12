import collections
import json
import pathlib
import re
import tarfile

from datasets import load_from_disk

base=pathlib.Path.home()/'sm/data/gtrain12-partial'
work=pathlib.Path.home()/'sm/data/r6mixbuild'

def audit(rows):
 c=collections.Counter()
 for row in rows:
  msgs=json.loads(row['prompt']); a=msgs[-1]
  if a.get('role')!='assistant': continue
  calls=a.get('tool_calls') or []
  for call in calls:
   f=call['function']
   if f['name']!='set_method': continue
   previous=[x for m in msgs[:-1] if m.get('role')=='assistant' for x in m.get('tool_calls',[]) if x['function']['name']=='set_method']
   if previous: continue
   args=f['arguments']; args=json.loads(args) if isinstance(args,str) else args
   c['targets']+=1
   if 'temperature_C' in args: c['present']+=1
   else: c['missing']+=1
   text=' '.join(str(m.get('content','')) for m in msgs if m.get('role')=='user')
   if re.search(r'(?:temperature.{0,50}32|32\s*(?:°|deg|degrees?)\s*C)',text,re.IGNORECASE|re.DOTALL):
    c['specifies_32']+=1
    if args.get('temperature_C')==32: c['specified_32_correct']+=1
 return dict(c)

def load(name,prefix):
 d=work/name; d.mkdir(exist_ok=True)
 with tarfile.open(base/(name+'.tar.gz')) as t:
  names=[x for x in t.getmembers() if x.name.lstrip('./').startswith(prefix)]
  t.extractall(d,members=names,filter='data')
 return load_from_disk(str(d/prefix))['train']

blitz=load('blitz-v1','src/admitted/mixed'); r6a=load('r6-mix','src/admitted/mixed')
manifest=json.loads((base/'manifests/dagger-final.json').read_text()); rows=[]
for s in manifest['shards']:
 with tarfile.open(base/'shards'/(s['key']+'.tar.gz')) as t:
  rr=[json.loads(x) for x in t.extractfile('rows.jsonl')]; raw=[json.loads(x) for x in t.extractfile('raw.jsonl')]
  rows.extend(r for r,m in zip(rr,raw,strict=True) if m['suite']=='hplc')
def is_hplc(r):
 return any(x['function']['name']=='read_status' for x in json.loads(r['tools']))
report={'blitz-v1':audit(blitz),'dagger-final':audit(rows),'r6a':audit(r for r in r6a if is_hplc(r))}
print(json.dumps(report,sort_keys=True)); (work/'hplc-audit.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
