import collections
import hashlib
import json
import random
import tarfile
from pathlib import Path

from build_r6c import extract_pinned_mixed
from datasets import Dataset, DatasetDict, load_from_disk
from mix import audit_ppms, load_json

B=Path.home()/'sm/data/gtrain12-partial'; W=Path.home()/'sm/data/r6mixbuild'; O=W/'r6b-payload'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
pins={'r6-mix.tar.gz':'9792eccd6066445be4ff68b075362a619820a745f5054ddd2bd38940591ef783','blitz-v1.tar.gz':'f1e5fec498ae3522ffef5efb06f3aa25d29285bf018d090b07d3805e07d6f271','blitz-v1-pot.tar.gz':'f111e81af5d04db78e62381073d6d4e5f088288bd1c9acc4bc1ca07de555ca81','ppmsblitz-v1.tar.gz':'60af4c7c0472fc5c0a90cb8babd5b427ae343e33bcbb5f0832fd303b9eb73ec3','manifests/manifest-r6-hplc-1198.json':'b9916b64f05a9eda8261266d235d4f7267abdfefe528c4b99403860fc0d823e4'}
# Place the approved R6c payload archive at this path without repacking it.
# Its readback pin binds the dataset bytes; the JSON pin below binds the receipt.
R6C_ARCHIVE=W/'r6c-mix.tar.gz'
R6C_SHA256='50caaccb8439634b08973c8b3c810e003e7f5596d4ffebf231bc7d1438b03a61'
for n,digest in pins.items():
 if n not in {'r6-mix.tar.gz','blitz-v1.tar.gz'}:assert sha(B/n)==digest
assert sha(W/'r6c-manifest.json')=='feb2c1fc4ae6a261b9509f61620772b9e49df22269a791ae93cb66363e4e5c27'
audit_ppms(B/'ppmsblitz-v1.tar.gz','v1')
manifest=json.loads((B/'manifests/manifest-r6-hplc-1198.json').read_text()); h=[]; seeds=[]; shards=[]
for s in manifest['shards']:
 p=B/'shards'/(s['key']+'.tar.gz');assert sha(p)==s['sha256']
 with tarfile.open(p) as t:
  b=t.extractfile('rows.jsonl').read(); raw=t.extractfile('raw.jsonl').read();assert hashlib.sha256(b).hexdigest()==s['rows_sha256']
  rr=[load_json(x) for x in b.splitlines()]; mm=[load_json(x) for x in raw.splitlines()];assert len(rr)==len(mm)==s['row_count']
  for r,m in zip(rr,mm,strict=True):
   assert m['suite']=='hplc' and 0<=m['episode_seed']<12000000
   h.append(r);seeds.append(m['episode_seed'])
 shards.append({'uri':s['uri'],'generation':s['generation'],'sha256':s['sha256']})
assert len(h)==1754
buckets=collections.defaultdict(list)
with extract_pinned_mixed(B/'blitz-v1.tar.gz',pins['blitz-v1.tar.gz']) as mixed:
 with tarfile.open(B/'blitz-v1.tar.gz') as t:e=[load_json(x) for x in t.extractfile('episodes.jsonl')]
 d=load_from_disk(str(mixed))['train']; assert len(d)==10*len(e)
 for i,episode in enumerate(e):
  m=episode['meta']; assert 0<=m['seed']<12000000
  fault=m['faults'][0]['fault_type'] if m['faults'] else 'clean'; user=json.loads(episode['row']['prompt'])[1]
  for j in range(10):
   r=d[i*10+j];assert json.loads(r['prompt'])[1]==user;buckets[fault].append((r,m['seed']))
 del d
rng=random.Random(42)
for x in buckets.values():rng.shuffle(x)
seen=set();selected=[]
while len(selected)<1746:
 before=len(selected)
 for key in sorted(buckets):
  while buckets[key]:
   r,seed=buckets[key].pop(); digest=hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest()
   if digest not in seen:seen.add(digest);selected.append((r,seed,key));break
  if len(selected)==1746:break
 assert len(selected)>before
h.extend(r for r,s,f in selected)
def dom(r):
 names={x['function']['name'] for x in load_json(r['tools'])};assert not any('cstr' in x.lower() for x in names)
 return 'potentiostat' if 'read_cell_status' in names else 'hplc' if 'read_status' in names else 'ppms' if 'read_telemetry' in names else 'screencheck' if not names else 'unknown'
with extract_pinned_mixed(B/'r6-mix.tar.gz',pins['r6-mix.tar.gz']) as mixed:
 pp=[r for r in load_from_disk(str(mixed))['train'] if dom(r)=='ppms']
pot=[]; sc=[]
with extract_pinned_mixed(R6C_ARCHIVE,R6C_SHA256) as mixed:
 for r in load_from_disk(str(mixed))['train']:
  domain=dom(r)
  if domain=='potentiostat':pot.append(r)
  if domain=='screencheck':sc.append(r)
assert (len(pp),len(pot),len(sc))==(3000,1500,1500)
rows=h+pp+pot+sc; assert collections.Counter(map(dom,rows))=={'hplc':3500,'ppms':3000,'potentiostat':1500,'screencheck':1500};rng.shuffle(rows)
assert not O.exists();(O/'src/admitted').mkdir(parents=True);DatasetDict({'train':Dataset.from_list(rows)}).save_to_disk(str(O/'src/admitted/mixed'))
with tarfile.open(B/'r6-mix.tar.gz') as t:t.extractall(O,members=[x for x in t.getmembers() if x.name.lstrip('./').startswith('src/admitted/png/')],filter='data')
r6c_manifest=json.loads((W/'r6c-manifest.json').read_text()); sr=lambda s:{'min':min(s),'max':max(s),'unique':len(set(s))}
report={'schema':'r6.admission.v1','status':'UNSIGNED; C1 context gate pending; not authorized for training until passed','row_count':9500,'counts':{'hplc':3500,'ppms':3000,'potentiostat':1500,'screencheck':1500},'sources':{'r6a_sha256':pins['r6-mix.tar.gz'],'r6c_manifest_sha256':sha(W/'r6c-manifest.json'),'hplc_dagger_manifest_sha256':pins['manifests/manifest-r6-hplc-1198.json'],'hplc_dagger_shards':shards,'hplc_blitz_sha256':pins['blitz-v1.tar.gz'],'pot_blitz_sha256':pins['blitz-v1-pot.tar.gz'],'ppms_blitz_sha256':pins['ppmsblitz-v1.tar.gz']},'seed_ranges':{'hplc_dagger':sr(seeds),'hplc_blitz':sr([s for r,s,f in selected]),'pot_blitz':r6c_manifest['seed_ranges']['pot_blitz'],'wpp_replay':'R6a signed replay; per-row seeds not present','ppms_blitz':{'min':6300144,'max':6313137,'scope':'source range'}},'hplc_fault_counts':dict(collections.Counter(f for r,s,f in selected)),'context_gate':'PENDING; exact C1 required before training','max_tokens':None,'disclosure':['All instruments, data and replays are simulated. No real hardware was used.','CSTR episodes were excluded from the audited training datasets.']}
(O/'admission-manifest.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n'); paths=sorted(p for p in O.rglob('*') if p.is_file());(O/'MANIFEST.sha256').write_text(''.join(sha(p)+'  '+p.relative_to(O).as_posix()+'\n' for p in paths));(W/'r6b-manifest.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n');print(json.dumps({'counts':report['counts'],'hplc_fault_counts':report['hplc_fault_counts']}))
