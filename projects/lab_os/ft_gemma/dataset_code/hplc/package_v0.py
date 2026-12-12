"""Fail-closed HPLC v0 admission and deterministic R-K-compatible package."""
import gzip
import hashlib
import importlib.util
import json
import random
import tarfile
from pathlib import Path

import torch
from datasets import Dataset, DatasetDict

root=Path.home()/'hplcblitz'; out=root/'v0'; out.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('c1gate',Path.home()/'ppmsblitz/c1gate.py'); gate=importlib.util.module_from_spec(spec); spec.loader.exec_module(gate); gate.init()
def enc(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def target(row,msgs,i):
 example={**row,'prompt':json.dumps(msgs[:i+1],ensure_ascii=False,allow_nan=False)}
 b=gate.collator([gate.prepare({**example,'images':[]})]); n=int(b['attention_mask'][0].sum())
 return example,n,b

def fit(row,messages,i):
 example,n,b=target(row,messages,i)
 if n<=16384:return example,n,b
 first=next(j for j,m in enumerate(messages) if m['role']=='assistant'); base=messages[:first]
 starts=[j+1 for j in range(first,i) if messages[j]['role']=='assistant']
 for start in starts:
  try: ex,n,b=target(row,base+messages[start:i+1],len(base)+i-start)
  except (ValueError,IndexError,KeyError): continue
  if n<=16384:return ex,n,b
 raise ValueError('target cannot fit 16384 positions')

def check_fit(example,b):
 messages=json.loads(example['prompt']); m=messages[-1]; assert m['role']=='assistant'
 tools=json.loads(example['tools']); ids=b['input_ids'][0]; labels=b['labels'][0]
 prefix=gate.processor.apply_chat_template(gate.adapt_messages(messages[:-1]),tools=tools,tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=True,return_tensors='pt')['input_ids'][0]; n=len(prefix)
 assert torch.equal(ids[:n],prefix) and torch.all(labels[:n]==-100) and torch.equal(labels[n:],ids[n:])
 target=ids[n:]; assert len(target)>0 and target[-1].item()==gate.stop and not set(target[:-1].tolist()).intersection(gate.STOPS)
 parsed=gate.parser._parse_reply(gate.processor.tokenizer.decode(target,skip_special_tokens=False),prefix,tools,single_tool=False)['tool_calls']
 def args(c):
  x=c['function']['arguments']; return c['function']['name'],enc(json.loads(x) if isinstance(x,str) else x)
 assert [args(c) for c in parsed]==[args(c) for c in m['tool_calls']]

def structural(x):
 meta=x['meta']; row=x['row']; m=json.loads(row['prompt']); assert meta['suite']=='hplc' and meta['faults']==[] and meta['score']>=.9 and meta['valid']; assert set(row)=={'prompt','tools','images','source'} and row['source']=='heuristic-distill' and row['images'] is None
 assert len(m)>=4 and m[0]['role']=='system' and m[1]['role']=='user'
 assert '"task_score"' not in row['prompt'] and '"faults_injected"' not in row['prompt'] and '"faults_recovered"' not in row['prompt'] and '"seed"' not in row['prompt']
 turn=0; expected=None; clean={}; terminal=None; submits=0; seenids=set()
 for z in m[2:]:
  if z['role']=='assistant':
   assert expected is None; turn+=1; calls=z.get('tool_calls'); assert len(calls)==1
   c=calls[0]; assert c['type']=='function' and c['id'] not in seenids and isinstance(c['function']['arguments'],dict)
   seenids.add(c['id']); expected=c
  elif z['role']=='tool':
   assert expected and z['tool_call_id']==expected['id']; obs=json.loads(z['content']); assert not obs.get('safety_violations')
   name=expected['function']['name']; a=expected['function']['arguments']
   if name=='run_injection' and obs.get('ok') and not obs.get('warnings') and not obs.get('done'): clean[obs['step']]=obs
   if name=='submit_result':
    submits+=1
    ev=a['evidence_steps']; assert isinstance(ev,list) and len(ev)>=2 and all(type(s)==int and s>0 for s in ev) and ev==sorted(set(ev)) and all(s in clean for s in ev)
    assert obs.get('ok') and obs.get('done') and not obs.get('submission_error'); terminal=turn
   expected=None
  else: raise ValueError('unexpected conversation role')
 assert expected is None and submits==1 and terminal==turn==meta['submit_turn']==meta['turns'] and turn<=30
 assert all(type(t)==int and 1<=t<=turn for t in meta['forced_turns']) and turn in meta['forced_turns'] and not meta['masked_turns']
 return m

inputs=[json.loads(s) for s in (root/'c1-v0-input.jsonl').open()]; results=[json.loads(s) for s in (root/'c1-v0-results.jsonl').open()]; assert len(inputs)==len(results)==350
rows=[]; episodes=[]; rejection=[]; sem=set(); seeds=set(); maxlen=0
for x,result in zip(inputs,results,strict=True):
 meta=x['meta']; reason=None
 try:
  assert result['seed']==meta['seed'] and result['semantic_sha256']==meta['semantic_sha256'] and result['exit']==0 and result['targets']==meta['turns']
  assert meta['seed'] not in seeds and meta['semantic_sha256'] not in sem and 7600000<=meta['seed']<7700000
  messages=structural(x); turns=[i for i,m in enumerate(messages) if m['role']=='assistant']; required={turns[i-1] for i in meta['forced_turns']}
  k=max(10,len(required)); available=[i for i in turns if i not in required]; rng=random.Random(int.from_bytes(hashlib.sha256(f"{meta['seed']}:r4-rk-v1".encode()).digest(),'big')); chosen=sorted(required|set(rng.sample(available,min(len(available),k-len(required)))))
  converted=[]
  for i in chosen:
   example,n,b=fit(x['row'],messages,i); check_fit(example,b); converted.append(example); maxlen=max(maxlen,n)
  assert any(any(c['function']['name']=='submit_result' for c in json.loads(r['prompt'])[-1]['tool_calls']) for r in converted)
  rows.extend(converted); episodes.append(x); sem.add(meta['semantic_sha256']); seeds.add(meta['seed'])
 except Exception as exc: reason=f'{type(exc).__name__}: {exc}'
 if reason: rejection.append({'seed':meta['seed'],'reason':reason})
 if (len(episodes)+len(rejection))%25==0:print(enc({'processed':len(episodes)+len(rejection),'admitted':len(episodes),'rejected':len(rejection)}),flush=True)
assert len(episodes)>=300,(len(episodes),rejection[:10])
seeds_bytes=''.join(f"{x['meta']['seed']}\n" for x in episodes).encode(); (out/'seeds.txt').write_bytes(seeds_bytes)
manifest={'schema':'hplcblitz-v0-v1','simulator_commit':'26e6ea50f1180062b6d84446bcf8020f6622d259','simulator_archive_sha256':'0be212272c41cb22dd9446b2db94d0f35834e634b29e792cd2b7aec36d57def9','seed_list_sha256':hashlib.sha256(seeds_bytes).hexdigest(),'domain_episodes':{'hplc':len(episodes),'potentiostat':0},'training_examples':len(rows),'gate_passes':{'judge_replay_score_safety':len(episodes),'clean_evidence':len(episodes),'full_c1_continuation':len(episodes),'selected_window_c1_continuation':len(rows),'canonical_dedup':len(episodes),'identity_namespace':len(episodes)},'gate_rejections':rejection,'max_training_positions':maxlen,'teacher_sha256':'42494b047ed3e4bf644301ce170327c42cbaaa509ddcb0fc39637f29e83c8611','source_provenance':'deterministic repository teacher only','c1_model_revision':'4d7ae4984b7db7de8f8457170b3f1a419ee76d52'}
for build in ('a','b'):
 stage=out/build; stage.mkdir(); dest=stage/'src/admitted/mixed'; dest.parent.mkdir(parents=True)
 DatasetDict({'train':Dataset.from_list(rows)}).save_to_disk(str(dest))
 (stage/'episodes.jsonl').write_text(''.join(enc(x)+'\n' for x in episodes),encoding='utf8'); (stage/'manifest.json').write_text(enc(manifest)+'\n',encoding='utf8'); (stage/'seeds.txt').write_bytes(seeds_bytes)
 files=sorted(p for p in stage.rglob('*') if p.is_file()); (stage/'MANIFEST.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(stage).as_posix()}\n' for p in files),encoding='utf8')
 archive=out/f'blitz-v0-{build}.tar.gz'
 with archive.open('wb') as raw, gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0,compresslevel=6) as gz,tarfile.open(fileobj=gz,mode='w') as tar:
  for p in sorted(stage.rglob('*')):
   info=tar.gettarinfo(str(p),arcname=p.relative_to(stage).as_posix()); info.uid=info.gid=0; info.uname=info.gname=''; info.mtime=0
   if p.is_file():
    with p.open('rb') as f:tar.addfile(info,f)
   else:tar.addfile(info)
assert (out/'blitz-v0-a.tar.gz').read_bytes()==(out/'blitz-v0-b.tar.gz').read_bytes()
print(enc({'admitted':len(episodes),'rows':len(rows),'rejected':len(rejection),'archive_sha256':sha(out/'blitz-v0-a.tar.gz'),'archive_bytes':(out/'blitz-v0-a.tar.gz').stat().st_size}),flush=True)
