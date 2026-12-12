"""Deterministic potentiostat admission, near-duplicate filtering and R-K packaging."""
import difflib
import math
from pathlib import Path

exec(compile(Path('/tmp/package_v1.py').read_text().split("if __name__=='__main__':",1)[0],'/tmp/package_v1.py','exec'))
out=root/'v1-pot'; out.mkdir(exist_ok=True)
def q(x,step):return round(float(x)/step)
def snap(a,step):return [q(a[round(i*(len(a)-1)/7)],step) for i in range(8)]
def qa(a):
 out={}
 for k,v in a.items():
  if k=='parameters':
   out[k]={z:(q(val,.02) if z=='alpha' else q(val,.01) if z=='E0_V' else round(math.log(float(val))/.05) if float(val)>0 else float(val)) for z,val in v.items()}
  elif isinstance(v,(int,float)) and not isinstance(v,bool):out[k]=q(v,.025) if k in ('E_min_V','E_max_V') else v
  else:out[k]=v
 return out
def pot_audit(x):
 meta=x['meta']; row=x['row']; m=json.loads(row['prompt']); assert meta['suite']=='potentiostat' and meta['valid'] and meta['score']>=.9 and 7700000<=meta['seed']<7800000
 assert row['source']=='heuristic-distill' and row['images'] is None and set(row)=={'prompt','tools','images','source'} and m[0]['role']=='system' and m[1]['role']=='user'
 assert all(s not in row['prompt'] for s in ('"task_score"','"faults_injected"','"faults_recovered"','"seed"'))
 faults=meta['faults']; assert len(faults)<=1 and all(f['fault_type'] in ('reference_drift','disconnected_counter') for f in faults)
 user=m[1]['content']; brief=json.JSONDecoder().raw_decode(user.split('Instrument briefing: ',1)[1])[0]; tele=brief['telemetry']; window=(q(tele['E_min_V'],.025),q(tele['E_max_V'],.025))
 expected=None; ids=set(); turns=0; terminal=0; clean={}; action_obs=[]; actions=[]; observations=[]; warned=False; repaired=False; readback=False; ocp=None; eis=None; window_rate=None; pending=False; acquisition_rates={}
 for z in m[2:]:
  if z['role']=='assistant':
   assert expected is None; turns+=1; calls=z.get('tool_calls'); assert len(calls)==1; c=calls[0]; assert c['type']=='function' and c['id'] not in ids and isinstance(c['function']['arguments'],dict); ids.add(c['id']); expected=c
  elif z['role']=='tool':
   assert expected and z['tool_call_id']==expected['id']; obs=json.loads(z['content']); assert not obs.get('safety_violations'); name=expected['function']['name']; a=expected['function']['arguments']; actions.append(expected['function']); warned |= bool(obs.get('warnings'))
   if pending:assert name=='read_cell_status' and obs.get('ok') and not obs.get('telemetry',{}).get('pending_readback'); pending=False
   if name=='set_potential_window' and obs.get('ok'):window_rate=a['scan_rate_V_s']; pending=True
   if faults and name=='correct_ir_or_recondition' and a.get('mode')=={'reference_drift':'recalibrate_reference','disconnected_counter':'reseat_counter'}[faults[0]['fault_type']] and obs.get('ok'):repaired=True; readback=False
   if repaired and name=='read_cell_status' and obs.get('ok'):readback=True
   if name=='read_cell_status' and obs.get('ok') and obs.get('telemetry',{}).get('ocp_V') is not None:ocp=obs['telemetry']['ocp_V']
   measurement=obs.get('measurement',{}); norm={}
   if name=='run_eis' and obs.get('ok') and not obs.get('warnings'):
    assert ocp is not None and len(measurement['Z_real_ohm'])>=8; eis=measurement['Z_real_ohm'][-1]; norm={'real':snap(measurement['Z_real_ohm'],5),'imag':snap(measurement['Z_imag_ohm'],5)}
   elif name=='run_cv' and obs.get('ok') and not obs.get('warnings'):
    assert window_rate is not None; norm={'current':snap(measurement['current_A'],1e-6),'potential':snap(measurement['potential_V'],.025)}; acquisition_rates[obs['step']]=window_rate
   elif name=='measure_ocp' and obs.get('ok'):norm={'ocp':q(measurement['ocp_V'],.01)}
   elif name=='read_cell_status' and obs.get('ok'):
    t=obs['telemetry']; norm={'E_min_V':q(t['E_min_V'],.025),'E_max_V':q(t['E_max_V'],.025),'ocp_V':None if t.get('ocp_V') is None else q(t['ocp_V'],.01),'scan_rate_V_s':t['scan_rate_V_s']}
   if obs.get('ok') and not obs.get('warnings') and name in ('run_eis','run_cv') and not obs.get('done'):clean[obs['step']]=name
   if name=='submit_result':
    terminal+=1; ev=a['evidence_steps']; assert isinstance(ev,list) and len(ev)>=3 and ev==sorted(set(ev)) and all(type(s)==int and s>0 and s in clean for s in ev); assert sum(clean[s]=='run_eis' for s in ev)>=1 and sum(clean[s]=='run_cv' for s in ev)>=2
    rates=[acquisition_rates[s] for s in ev if clean[s]=='run_cv']; assert max(rates)>=2*min(rates)-1e-12
    assert obs.get('ok') and obs.get('done') and not obs.get('submission_error') and set(a)=={'parameters','evidence_steps'}; p=a['parameters']; assert {'k0_m_s','alpha','D_m2_s','Rs_ohm','Cdl_F'}<=set(p)<= {'k0_m_s','alpha','D_m2_s','Rs_ohm','Cdl_F','E0_V'} and all(type(v) in (int,float) and math.isfinite(v) for v in p.values())
   action_obs.append(enc([name,qa(a),norm]))
   if obs.get('ok') and not obs.get('warnings') and not obs.get('safety_violations'):observations.append({k:obs[k] for k in ('telemetry','measurement') if k in obs})
   expected=None
  else:raise ValueError('unexpected role')
 assert expected is None and not pending and terminal==1 and turns==meta['submit_turn']==meta['turns']<=36 and not meta['masked_turns'] and turns in meta['forced_turns'] and eis is not None and ocp is not None
 if faults:assert warned and repaired and readback
 f=[{k:v[k] for k in ('fault_type','onset_step','magnitude')} for v in faults]
 canonical=hashlib.sha256(enc({'suite':'potentiostat','initial_observable':brief,'faults':f,'actions':actions,'clean_observations':observations}).encode()).hexdigest()
 family=faults[0]['fault_type'] if faults else 'clean'; onset=faults[0]['onset_step']//2 if faults else -1
 bucket=('potentiostat',meta['difficulty'],family,onset,q(ocp,.01),q(eis,5),window)
 grams=set(tuple(action_obs[i:i+5]) for i in range(len(action_obs)-4))
 return m,canonical,bucket,grams,action_obs
def convert(arg):
 x,result=arg; meta=x['meta']
 try:
  assert result['seed']==meta['seed'] and result['semantic_sha256']==meta['semantic_sha256'] and result['exit']==0 and result['targets']==meta['turns']
  messages,canon,bucket,grams,seq=pot_audit(x); turns=[i for i,m in enumerate(messages) if m['role']=='assistant']; required={turns[i-1] for i in meta['forced_turns']}; k=max(10,len(required)); available=[i for i in turns if i not in required]; rng=random.Random(int.from_bytes(hashlib.sha256(f"{meta['seed']}:r4-rk-v1".encode()).digest(),'big')); chosen=sorted(required|set(rng.sample(available,min(len(available),k-len(required)))))
  converted=[]; maxlen=0
  for i in chosen:
   example,n,b=fit(x['row'],messages,i); check_fit(example,b); converted.append(example); maxlen=max(maxlen,n)
  meta['canonical_sha256']=canon
  return x,converted,maxlen,bucket,grams,seq,None
 except Exception as e:return None,[],0,None,None,None,{'seed':meta['seed'],'reason':type(e).__name__+': '+str(e)}
if __name__=='__main__':
 inputs=[]
 for label in ('pot','pot-reserve'):
  inputs.extend(zip(readlines(root/f'c1-{label}-input.jsonl'),readlines(root/f'c1-{label}-results.jsonl'),strict=True))
 candidates=[]; rejected=[]; seen=set(); seeds=set()
 with concurrent.futures.ProcessPoolExecutor(max_workers=32,mp_context=multiprocessing.get_context('fork')) as pool:
  for i,(x,rows,n,bucket,grams,seq,err) in enumerate(pool.map(convert,inputs,chunksize=1),1):
   if err:rejected.append(err)
   elif x['meta']['seed'] in seeds or x['meta']['canonical_sha256'] in seen:rejected.append({'seed':x['meta']['seed'],'reason':'canonical_or_seed_duplicate'})
   else:seeds.add(x['meta']['seed']);seen.add(x['meta']['canonical_sha256']);candidates.append((x,rows,n,bucket,grams,seq))
   if i%100==0:print(enc({'processed':i,'candidate':len(candidates),'rejected':len(rejected)}),flush=True)
 parents=list(range(len(candidates)))
 def find(i):
  while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
  return i
 groups=collections.defaultdict(list)
 for i,c in enumerate(candidates):groups[c[3]].append(i)
 for members in groups.values():
  for pos,i in enumerate(members):
   for j in members[:pos]:
    g,h=candidates[i][4],candidates[j][4]
    similarity=len(g&h)/len(g|h) if g and h else difflib.SequenceMatcher(None,candidates[i][5],candidates[j][5],autojunk=False).ratio()
    if similarity>=.9:parents[find(i)]=find(j)
 clusters=collections.defaultdict(list)
 for i in range(len(candidates)):clusters[find(i)].append(i)
 keep=set()
 for cluster in clusters.values():
  winner=min(cluster,key=lambda i:(-candidates[i][0]['meta']['score'],candidates[i][0]['meta']['turns'],candidates[i][0]['meta']['canonical_sha256']));keep.add(winner)
  for i in cluster:
   if i!=winner:rejected.append({'seed':candidates[i][0]['meta']['seed'],'reason':'near_duplicate_cluster'})
 episodes=[c[0] for i,c in enumerate(candidates) if i in keep]; rows=[row for i,c in enumerate(candidates) if i in keep for row in c[1]]; maxlen=max(c[2] for i,c in enumerate(candidates) if i in keep)
 counts=collections.Counter(x['meta']['faults'][0]['fault_type'] if x['meta']['faults'] else 'clean' for x in episodes); recovery=len(episodes)-counts['clean']; assert len(episodes)>=1500 and recovery*3>=len(episodes),(len(episodes),counts,rejected[:20])
 seeds_bytes=''.join(f"{x['meta']['seed']}\n" for x in episodes).encode(); manifest={'schema':'hplcblitz-v1-pot','simulator_commit':'26e6ea50f1180062b6d84446bcf8020f6622d259','simulator_archive_sha256':'0be212272c41cb22dd9446b2db94d0f35834e634b29e792cd2b7aec36d57def9','seed_list_sha256':hashlib.sha256(seeds_bytes).hexdigest(),'domain_episodes':{'hplc':0,'potentiostat':len(episodes)},'fault_counts':dict(counts),'training_examples':len(rows),'max_training_positions':maxlen,'gate_passes':{'judge_replay_score_safety':len(episodes),'clean_evidence_and_recovery':len(episodes),'full_c1_continuation':len(episodes),'selected_window_c1_continuation':len(rows),'canonical_and_near_dedup':len(episodes),'identity_namespace':len(episodes)},'gate_rejections':rejected,'teacher_sha256':'c76f1b9c124dd073e7961c053c25166869156b7c22137bfdab01f65353da508c','source_provenance':'deterministic repository teacher only; simulated observations; no CSTR, closed-model, Stage 0, ext_v1 or PPMS data','full_c1_revision':'4d7ae4984b7db7de8f8457170b3f1a419ee76d52','seed_namespace_plan_sha256':'925458d39fa9263620729e06d8faf52b3fa2604409f85e91d440b818a44e2c4f','double_build':'two byte-identical archives required'}
 for build in ('a','b'):
  stage=out/build
  if stage.exists():shutil.rmtree(stage)
  stage.mkdir(); dest=stage/'src/admitted/mixed'; dest.parent.mkdir(parents=True); DatasetDict({'train':Dataset.from_list(rows)}).save_to_disk(str(dest))
  (stage/'episodes.jsonl').write_text(''.join(enc(x)+'\n' for x in episodes)); (stage/'manifest.json').write_text(enc(manifest)+'\n'); (stage/'seeds.txt').write_bytes(seeds_bytes); (stage/'census.json').write_text(enc({'domain_episodes':manifest['domain_episodes'],'fault_counts':dict(counts),'training_examples':len(rows)})+'\n'); (stage/'gates.json').write_text(enc({'gate_passes':manifest['gate_passes'],'gate_rejections':rejected,'exit':0})+'\n')
  with (stage/'attempts.jsonl').open('w') as f:
   for label in ('pot','pot-reserve'):
    for attempt in readlines(root/label/'attempts.jsonl'):f.write(enc(attempt)+'\n')
   for rejection in rejected:f.write(enc({'admission_rejection':rejection})+'\n')
  for file in ('generate_pot.py','prepare_c1.py','package_v0.py','package_v1.py','package_pot.py'):shutil.copyfile(Path('/tmp')/file,stage/file)
  for label in ('pot','pot-reserve'):shutil.copyfile(root/f'c1-{label}-results.jsonl',stage/f'c1-{label}-results.jsonl')
  files=sorted(p for p in stage.rglob('*') if p.is_file()); (stage/'MANIFEST.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(stage).as_posix()}\n' for p in files)); archive=out/f'blitz-v1-pot-{build}.tar.gz'
  with archive.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0,compresslevel=6) as gz,tarfile.open(fileobj=gz,mode='w') as tar:
   for p in sorted(stage.rglob('*')):
    info=tar.gettarinfo(str(p),arcname=p.relative_to(stage).as_posix());info.uid=info.gid=0;info.uname=info.gname='';info.mtime=0
    if p.is_file():
     with p.open('rb') as f:tar.addfile(info,f)
    else:tar.addfile(info)
 a=out/'blitz-v1-pot-a.tar.gz';b=out/'blitz-v1-pot-b.tar.gz';assert a.read_bytes()==b.read_bytes(); print(enc({'admitted':len(episodes),'fault_counts':dict(counts),'rows':len(rows),'rejected':len(rejected),'archive_sha256':sha(a),'archive_bytes':a.stat().st_size,'double_build_cmp':'pass'}),flush=True)
