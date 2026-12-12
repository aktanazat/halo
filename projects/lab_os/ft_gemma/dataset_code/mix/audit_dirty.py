import collections
import json
from pathlib import Path

from datasets import load_from_disk

p=Path.home()/'sm/data/r6mixbuild/r6c-payload/src/admitted/mixed'; d=load_from_disk(str(p))['train']; c=collections.Counter()
for r in d:
 tools={x['function']['name'] for x in json.loads(r['tools'])}; msgs=json.loads(r['prompt'])
 if 'read_status' not in tools:
  if ('read_cell_status' in tools or not tools) and any('temperature_C' in json.dumps(m.get('tool_calls',[])) for m in msgs if m.get('role')=='assistant'):c['replay_slice_temperature_argument']+=1
  continue
 calls=msgs[-1].get('tool_calls',[]) if msgs[-1]['role']=='assistant' else []
 for target in calls:
  if target['function']['name']!='submit_result':continue
  args=target['function']['arguments'];args=json.loads(args) if isinstance(args,str) else args
  injection_ids=set(); warned=set()
  for m in msgs[:-1]:
   if m['role']=='assistant':
    for q in m.get('tool_calls',[]):
     if q['function']['name']=='run_injection': injection_ids.add(q['id'])
   elif m['role']=='tool' and m.get('tool_call_id') in injection_ids:
    try:obs=json.loads(m['content'])
    except (ValueError,TypeError):continue
    if obs.get('warnings') and obs.get('step') is not None:warned.add(obs['step'])
  if warned:
   c['submit_after_warned_injection']+=1
   if warned.isdisjoint(args.get('evidence_steps',[])):c['correctly_excludes_warned']+=1
   else:c['cites_warned']+=1
print(json.dumps(dict(c),sort_keys=True)); (p.parents[2]/'dirty-audit.json').write_text(json.dumps(dict(c),sort_keys=True,indent=2)+'\n')
