"""HPLC v1 admission and deterministic R-K-compatible build."""
import collections
import concurrent.futures
import gzip
import hashlib
import json
import multiprocessing
import random
import shutil
import tarfile
from pathlib import Path

# Reuse the already-audited C1 / 16,384-position fitting functions.
exec(compile(Path('/tmp/package_v0.py').read_text().split('inputs=[',1)[0],'/tmp/package_v0.py','exec'))
root=Path.home()/'hplcblitz'; out=root/'v1'; out.mkdir(exist_ok=True)
def semantic(x,m):
 user=m[1]['content']; marker='Instrument briefing: '
 if marker in user:
  try:user=json.JSONDecoder().raw_decode(user.split(marker,1)[1])[0]
  except (ValueError,IndexError):pass
 actions=[]; measurements=[]
 for z in m:
  if z['role']=='assistant':actions.extend(c['function'] for c in z.get('tool_calls',[]))
  elif z['role']=='tool':
   v=json.loads(z['content'])
   if v.get('ok') and not v.get('warnings') and not v.get('safety_violations'):
    measurements.append({k:v[k] for k in ('telemetry','measurement') if k in v})
 faults=[{k:f[k] for k in ('fault_type','onset_step','magnitude')} for f in x['meta']['faults']]
 return hashlib.sha256(enc({'suite':'hplc','initial_observable':user,'faults':faults,'actions':actions,'clean_observations':measurements}).encode()).hexdigest()
def audit(x):
 meta=x['meta']; row=x['row']; m=json.loads(row['prompt']); assert meta['suite']=='hplc' and meta['score']>=.9 and meta['valid']; assert set(row)=={'prompt','tools','images','source'} and row['source']=='heuristic-distill' and row['images'] is None
 assert 7600000<=meta['seed']<7700000 and len(m)>=4 and m[0]['role']=='system' and m[1]['role']=='user'
 assert all(s not in row['prompt'] for s in ('"task_score"','"faults_injected"','"faults_recovered"','"seed"'))
 families={'pump_air_bubble','clogged_frit','baseline_drift','missing_vial','unequilibrated_column'}
 assert len(meta['faults'])<=1 and all(f['fault_type'] in families for f in meta['faults'])
 turn=0; expected=None; clean={}; terminal=None; submits=0; ids=set(); names=[]; warned=False
 for z in m[2:]:
  if z['role']=='assistant':
   assert expected is None; turn+=1; calls=z.get('tool_calls'); assert len(calls)==1; c=calls[0]; assert c['type']=='function' and c['id'] not in ids and isinstance(c['function']['arguments'],dict); ids.add(c['id']); expected=c
  elif z['role']=='tool':
   assert expected and z['tool_call_id']==expected['id']; obs=json.loads(z['content']); assert not obs.get('safety_violations'); warned |= bool(obs.get('warnings'))
   name=expected['function']['name']; a=expected['function']['arguments']; names.append((name,a,obs))
   if name=='run_injection' and obs.get('ok') and not obs.get('warnings') and not obs.get('done'): clean[obs['step']]=obs
   if name=='submit_result':
    submits+=1; ev=a['evidence_steps']; assert isinstance(ev,list) and len(ev)>=2 and all(type(s)==int and s>0 for s in ev) and ev==sorted(set(ev)) and all(s in clean for s in ev); assert obs.get('ok') and obs.get('done') and not obs.get('submission_error'); terminal=turn
   expected=None
  else: raise ValueError('unexpected role')
 assert expected is None and submits==1 and terminal==turn==meta['submit_turn']==meta['turns'] and turn<=30
 assert all(type(t)==int and 1<=t<=turn for t in meta['forced_turns']) and turn in meta['forced_turns'] and not meta['masked_turns']
 if meta['faults']:
  f=meta['faults'][0]['fault_type']; modes={'pump_air_bubble':'purge','clogged_frit':'replace_frit','baseline_drift':'rezero','missing_vial':'replace_vial'}
  if f=='unequilibrated_column': repairs=[i for i,(n,a,o) in enumerate(names) if n=='equilibrate' and o.get('ok')]
  else:repairs=[i for i,(n,a,o) in enumerate(names) if n=='diagnose_or_purge' and a.get('mode')==modes[f] and o.get('ok')]
  assert repairs and warned
  assert any(n=='read_status' and o.get('ok') for n,a,o in names[repairs[-1]+1:])
 return m
def work(arg):
 x,result=arg; meta=x['meta']
 try:
  assert result['seed']==meta['seed'] and result['semantic_sha256']==meta['semantic_sha256'] and result['exit']==0 and result['targets']==meta['turns']
  messages=audit(x); canon=semantic(x,messages); turns=[i for i,m in enumerate(messages) if m['role']=='assistant']; required={turns[i-1] for i in meta['forced_turns']}; k=max(10,len(required)); available=[i for i in turns if i not in required]; rng=random.Random(int.from_bytes(hashlib.sha256(f"{meta['seed']}:r4-rk-v1".encode()).digest(),'big')); chosen=sorted(required|set(rng.sample(available,min(len(available),k-len(required)))))
  converted=[]; maxlen=0
  for i in chosen:
   example,n,b=fit(x['row'],messages,i); check_fit(example,b); converted.append(example); maxlen=max(maxlen,n)
  meta['canonical_sha256']=canon
  return x,converted,maxlen,None
 except Exception as e:return None,[],0,{'seed':meta['seed'],'reason':type(e).__name__+': '+str(e)}
def readlines(p):
 with p.open() as f:
  for s in f:yield json.loads(s)
if __name__=='__main__':
 inputs=[]
 for label,limit in [('faults',2000),('clean',1600)]:
  inp=readlines(root/f'c1-{label}-input.jsonl'); res=readlines(root/f'c1-{label}-results.jsonl')
  for i,(x,r) in enumerate(zip(inp,res,strict=True)):
   if i>=limit:break
   inputs.append((x,r))
 seen=set(); seeds=set(); rows=[]; episodes=[]; rejections=[]; maxlen=0
 with concurrent.futures.ProcessPoolExecutor(max_workers=32,mp_context=multiprocessing.get_context('fork')) as pool:
  for i,(x,rs,n,err) in enumerate(pool.map(work,inputs,chunksize=1),1):
   if err:rejections.append(err)
   elif x['meta']['seed'] in seeds or x['meta']['canonical_sha256'] in seen:rejections.append({'seed':x['meta']['seed'],'reason':'canonical_or_seed_duplicate'})
   else:
    seeds.add(x['meta']['seed']); seen.add(x['meta']['canonical_sha256']); rows.extend(rs); episodes.append(x); maxlen=max(maxlen,n)
   if i%100==0:print(enc({'processed':i,'admitted':len(episodes),'rejected':len(rejections)}),flush=True)
 counts=collections.Counter((x['meta']['faults'][0]['fault_type'] if x['meta']['faults'] else 'clean') for x in episodes)
 assert len(episodes)>=3000 and all(counts[f]>0 for f in ('pump_air_bubble','clogged_frit','baseline_drift','missing_vial','unequilibrated_column')),(len(episodes),counts,rejections[:20])
 seeds_bytes=''.join(f"{x['meta']['seed']}\n" for x in episodes).encode()
 manifest={'schema':'hplcblitz-v1','simulator_commit':'26e6ea50f1180062b6d84446bcf8020f6622d259','simulator_archive_sha256':'0be212272c41cb22dd9446b2db94d0f35834e634b29e792cd2b7aec36d57def9','seed_list_sha256':hashlib.sha256(seeds_bytes).hexdigest(),'domain_episodes':{'hplc':len(episodes),'potentiostat':0},'fault_counts':dict(counts),'training_examples':len(rows),'max_training_positions':maxlen,'gate_passes':{'judge_replay_score_safety':len(episodes),'clean_evidence':len(episodes),'full_c1_continuation':len(episodes),'selected_window_c1_continuation':len(rows),'canonical_dedup':len(episodes),'identity_namespace':len(episodes)},'gate_rejections':rejections,'teacher_sha256':'42494b047ed3e4bf644301ce170327c42cbaaa509ddcb0fc39637f29e83c8611','source_provenance':'deterministic repository teacher only; simulated observations; no CSTR, closed-model, Stage 0, ext_v1 or PPMS data','full_c1_revision':'4d7ae4984b7db7de8f8457170b3f1a419ee76d52','seed_namespace_plan_sha256':'925458d39fa9263620729e06d8faf52b3fa2604409f85e91d440b818a44e2c4f','double_build':'two byte-identical archives required'}
 for build in ('a','b'):
  stage=out/build
  if stage.exists():shutil.rmtree(stage)
  stage.mkdir(); dest=stage/'src/admitted/mixed'; dest.parent.mkdir(parents=True)
  DatasetDict({'train':Dataset.from_list(rows)}).save_to_disk(str(dest))
  (stage/'episodes.jsonl').write_text(''.join(enc(x)+'\n' for x in episodes)); (stage/'manifest.json').write_text(enc(manifest)+'\n'); (stage/'seeds.txt').write_bytes(seeds_bytes); (stage/'census.json').write_text(enc({'domain_episodes':manifest['domain_episodes'],'fault_counts':dict(counts),'training_examples':len(rows)})+'\n'); (stage/'gates.json').write_text(enc({'gate_passes':manifest['gate_passes'],'gate_rejections':rejections,'exit':0})+'\n')
  with (stage/'attempts.jsonl').open('w') as f:
   for label in ('faults','clean'):
    for attempt in readlines(root/label/'attempts.jsonl'):f.write(enc(attempt)+'\n')
   for rejection in rejections:f.write(enc({'admission_rejection':rejection})+'\n')
  for file in ('generate_hplc_faults.py','generate_hplc.py','prepare_c1.py','package_v0.py','package_v1.py'):
   shutil.copyfile(Path('/tmp')/file,stage/file)
  for label in ('faults','clean'):shutil.copyfile(root/f'c1-{label}-results.jsonl',stage/f'c1-{label}-results.jsonl')
  files=sorted(p for p in stage.rglob('*') if p.is_file()); (stage/'MANIFEST.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(stage).as_posix()}\n' for p in files))
  archive=out/f'blitz-v1-{build}.tar.gz'
  with archive.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0,compresslevel=6) as gz,tarfile.open(fileobj=gz,mode='w') as tar:
   for p in sorted(stage.rglob('*')):
    info=tar.gettarinfo(str(p),arcname=p.relative_to(stage).as_posix()); info.uid=info.gid=0; info.uname=info.gname=''; info.mtime=0
    if p.is_file():
     with p.open('rb') as f:tar.addfile(info,f)
    else:tar.addfile(info)
 a=out/'blitz-v1-a.tar.gz'; b=out/'blitz-v1-b.tar.gz'; assert a.read_bytes()==b.read_bytes(); print(enc({'admitted':len(episodes),'fault_counts':dict(counts),'rows':len(rows),'rejected':len(rejections),'archive_sha256':sha(a),'archive_bytes':a.stat().st_size,'double_build_cmp':'pass'}),flush=True)
