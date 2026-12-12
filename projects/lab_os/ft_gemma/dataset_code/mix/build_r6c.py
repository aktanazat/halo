import collections
import hashlib
import json
import random
import tarfile
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from mix import audit_ppms, load_json

B=Path.home()/'sm/data/gtrain12-partial'; W=Path.home()/'sm/data/r6mixbuild'; O=W/'r6c-payload'
PINS={'r6-mix.tar.gz':'9792eccd6066445be4ff68b075362a619820a745f5054ddd2bd38940591ef783','blitz-v1.tar.gz':'f1e5fec498ae3522ffef5efb06f3aa25d29285bf018d090b07d3805e07d6f271','blitz-v1-pot.tar.gz':'f111e81af5d04db78e62381073d6d4e5f088288bd1c9acc4bc1ca07de555ca81','ppmsblitz-v1.tar.gz':'60af4c7c0472fc5c0a90cb8babd5b427ae343e33bcbb5f0832fd303b9eb73ec3','r4-wpp.tar.gz':'692d180d9e33f5d2924d58857ffd9f046aacd88787ba29422b0dc1dae3b95d78','manifests/dagger-final.json':'2bff33f506feba8e13af55491638201bd24293e696ac602b1ac3340cdc8b435f','manifests/manifest-r6-hplc-1198.json':'b9916b64f05a9eda8261266d235d4f7267abdfefe528c4b99403860fc0d823e4'}
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


@contextmanager
def extract_pinned_mixed(archive, digest):
    """Expose only dataset files freshly extracted from the verified archive."""
    with archive.open('rb') as source:
        if hashlib.file_digest(source, 'sha256').hexdigest() != digest:
            raise ValueError(f'{archive}: bad source digest')
        source.seek(0)
        with TemporaryDirectory(prefix='r6-mixed-') as tmp:
            with tarfile.open(fileobj=source, mode='r:gz') as tar:
                members = [m for m in tar.getmembers()
                           if m.name.removeprefix('./').startswith('src/admitted/mixed/')]
                tar.extractall(tmp, members=members, filter='data')
            mixed = Path(tmp) / 'src/admitted/mixed'
            if not mixed.is_dir():
                raise ValueError(f'{archive}: missing mixed dataset')
            yield mixed

def episodes(name):
 with tarfile.open(B/(name+'.tar.gz')) as t:return [load_json(x) for x in t.extractfile('episodes.jsonl')]
def group(name):
 from datasets import load_from_disk

 archive=B/(name+'.tar.gz')
 with extract_pinned_mixed(archive,PINS[archive.name]) as mixed:
  return group_rows(name,load_from_disk(str(mixed))['train'],episodes(name))


def group_rows(name,d,e):
 assert len(d)==len(e)*10,(name,len(d),len(e)); groups=[]
 for i,x in enumerate(e):
  seed=x['meta']['seed']; assert 0<=seed<12000000
  rows=[d[i*10+j] for j in range(10)]
  # Builder emits ten contiguous targets for each admitted episode.
  original=json.loads(x['row']['prompt']); user=original[1]
  assert all(json.loads(r['prompt'])[1]==user for r in rows),(name,seed)
  groups.append((x['meta'],rows))
 return groups

def read_dagger(man,path,domain):
 out=[]; seeds=[]; summaries=[]
 for s in man['shards']:
  p=path/(s['key']+'.tar.gz'); assert sha(p)==s['sha256'],str(p)
  with tarfile.open(p) as t:
   rb=t.extractfile('rows.jsonl').read(); raw=t.extractfile('raw.jsonl').read()
   assert hashlib.sha256(rb).hexdigest()==s['rows_sha256']
   rr=[load_json(x) for x in rb.splitlines()]; meta=[load_json(x) for x in raw.splitlines()]; assert len(rr)==len(meta)==s['row_count']
   for r,m in zip(rr,meta,strict=True):
    assert 0<=m['episode_seed']<12000000 and m['suite'] in ('hplc','ppms')
    if m['suite']==domain: out.append((r,m));seeds.append(m['episode_seed'])
  summaries.append({'sha256':s['sha256'],'uri':s['uri'],'generation':s['generation']})
 return out,seeds,summaries

def main():
 from datasets import Dataset, DatasetDict, load_from_disk

 for f,pin in PINS.items():
  if f not in {'blitz-v1.tar.gz','blitz-v1-pot.tar.gz','r6-mix.tar.gz'}:
   assert sha(B/f)==pin,(f,'bad source digest')
 strong=W/'manifest-ppms-strong.json'; assert sha(strong)=='321f2f646156bbc789e7972712e276afc4b9588f53c8b661fd14816e7fc8f8fe'
 audit_ppms(B/'ppmsblitz-v1.tar.gz','v1')
 final=json.loads((B/'manifests/dagger-final.json').read_text()); hdag,hs,hsh=read_dagger(final,B/'shards','hplc'); assert len(hdag)==2805
 sm=json.loads(strong.read_text()); pdag,ps,psh=read_dagger(sm,W,'ppms'); assert len(pdag)==3624
 # Deterministic correction-only round-robin over episodes.
 by=collections.defaultdict(list)
 for row,meta in pdag:
  if not meta['match']:by[meta['episode_seed']].append((row,meta))
 rng=random.Random(42); keys=sorted(by); rng.shuffle(keys)
 for x in by.values():rng.shuffle(x)
 chosen=[]
 while len(chosen)<1500:
  prior=len(chosen)
  for k in keys:
   if by[k]:chosen.append(by[k].pop());
   if len(chosen)==1500:break
  assert len(chosen)>prior
 hgroups=group('blitz-v1'); buckets=collections.defaultdict(list)
 for meta,rows in hgroups:
  fault=meta['faults'][0]['fault_type'] if meta['faults'] else 'clean'
  for r in rows:buckets[fault].append((r,meta['seed']))
 for items in buckets.values():rng.shuffle(items)
 hsel=[]; seen=set()
 while len(hsel)<695:
  before=len(hsel)
  for key in sorted(buckets):
   while buckets[key]:
    r,seed=buckets[key].pop(); digest=hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest()
    if digest not in seen:
     seen.add(digest); hsel.append((r,seed,key)); break
   if len(hsel)==695:break
  assert len(hsel)>before
 assert len({hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest() for r,_,_ in hsel})==695
 potgroups=group('blitz-v1-pot'); rec=[x for x in potgroups if x[0]['recovery']]; non=[x for x in potgroups if not x[0]['recovery']]; assert len(rec)>=375
 rng.shuffle(rec);rng.shuffle(non); selected=rec[:375]+(rec[375:]+non)[:375]; assert len(selected)==750
 pot=[(rng.choice(rows),m['seed']) for m,rows in selected]
 # Generate PPMS target rows exactly as mix.py does; reserve seed-42 R6b sample.
 with tarfile.open(B/'ppmsblitz-v1.tar.gz') as t:
  pe=[load_json(x) for x in t.extractfile('episodes.jsonl')]; pm=[load_json(x) for x in t.extractfile('metadata.jsonl')]
 lengths=[load_json(x) for x in (B/'ppmsblitz-v1-lengths.jsonl').read_bytes().splitlines()]; assert sha(B/'ppmsblitz-v1-lengths.jsonl')=='7bfc9c450526c66498ac750c264c207f6107dd233d9663fd84b49b6c2267bf58'
 lens={x['seed']:x for x in lengths}; eligible=[]
 for i,(r,m) in enumerate(zip(pe,pm,strict=True)):
  recp=lens[m['seed']]; assert recp['exit']==0 and recp['semantic_sha256']==m['semantic_sha256']; assert m['seed']<12000000
  eligible.extend((i,j) for j,n in enumerate(recp['lengths']) if 0<n<=16384)
 bsel=set(random.Random(42).sample(eligible,3000)); avail=[x for x in eligible if x not in bsel]; pc=set(rng.sample(avail,1500)); pp=[]
 for i,j in sorted(pc):
  row=pe[i]; messages=load_json(row['prompt']); ai=[k for k,m in enumerate(messages) if m['role']=='assistant'][j]
  pp.append(({'prompt':json.dumps(messages[:ai+1],ensure_ascii=False),'tools':row['tools'],'source':row['source'],'images':None},pm[i]['seed']))
 pots=[]; sc=[]
 def dom(r):
  names={t['function']['name'] for t in load_json(r['tools'])}; assert not any('cstr' in n.lower() for n in names)
  return 'pot' if 'read_cell_status' in names else 'hplc' if 'read_status' in names else 'ppms' if 'read_telemetry' in names else 'sc' if not names else 'unknown'
 with extract_pinned_mixed(B/'r6-mix.tar.gz',PINS['r6-mix.tar.gz']) as mixed:
  for r in load_from_disk(str(mixed))['train']:
   d=dom(r)
   if d=='pot':pots.append(r)
   if d=='sc':sc.append(r)
 assert len(pots)==len(sc)==1500
 rng.shuffle(pots); pots=pots[:750]
 hrows=[r for r,m in hdag]+[r for r,s,f in hsel]; prows=[r for r,m in chosen]+[r for r,s in pp]; potrows=[r for r,s in pot]+pots
 rows=hrows+prows+potrows+sc
 assert len(rows)==9500 and collections.Counter(map(dom,rows))=={'hplc':3500,'ppms':3000,'pot':1500,'sc':1500}
 assert all(set(r)=={'prompt','tools','source','images'} for r in rows)
 rng.shuffle(rows)
 assert not O.exists(); (O/'src/admitted').mkdir(parents=True)
 DatasetDict({'train':Dataset.from_list(rows)}).save_to_disk(str(O/'src/admitted/mixed'))
 with tarfile.open(B/'r6-mix.tar.gz') as t:
  members=[x for x in t.getmembers() if x.name.lstrip('./').startswith('src/admitted/png/')]; t.extractall(O,members=members,filter='data')
 def sr(s):return {'min':min(s),'max':max(s),'unique':len(set(s))}
 report={'schema':'r6.admission.v1','status':'UNSIGNED; C1 context gate pending on GTrain12; not authorized for training until passed','row_count':9500,'counts':{'hplc':3500,'ppms':3000,'potentiostat':1500,'screencheck':1500},'sources':{'r6a_replay_sha256':PINS['r6-mix.tar.gz'],'wpp_archive_sha256':PINS['r4-wpp.tar.gz'],'hplc_blitz_sha256':PINS['blitz-v1.tar.gz'],'pot_blitz_sha256':PINS['blitz-v1-pot.tar.gz'],'ppms_blitz_sha256':PINS['ppmsblitz-v1.tar.gz'],'hplc_dagger_manifest_sha256':PINS['manifests/dagger-final.json'],'ppms_strong_manifest_sha256':sha(strong),'dagger_hplc_shards':hsh,'dagger_ppms_shards':psh,'ppms_length_receipt_sha256':sha(B/'ppmsblitz-v1-lengths.jsonl')},'seed_ranges':{'hplc_dagger':sr(hs),'ppms_strong':sr([m['episode_seed'] for m,r in chosen]),'ppms_blitz':sr([s for r,s in pp]),'pot_blitz':sr([s for r,s in pot]),'wpp_replay':'R6a signed replay; per-row seeds not present in row format'},'hplc_fault_counts':dict(collections.Counter(f for r,s,f in hsel)),'pot_recoveries':sum(m['recovery'] for m,r in selected),'ppms_strong_corrections':1500,'ppms_blitz_overlap_r6b':0,'context_gate':'PENDING; must run exact C1 on training host before training','max_tokens':None,'disclosure':['All instruments, data and replays are simulated. No real hardware was used.','CSTR episodes were excluded from the audited training datasets.']}
 (O/'admission-manifest.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
 paths=sorted(p for p in O.rglob('*') if p.is_file()); (O/'MANIFEST.sha256').write_text(''.join(sha(p)+'  '+p.relative_to(O).as_posix()+'\n' for p in paths))
 (W/'r6c-manifest.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
 print(json.dumps({'state':'built','counts':report['counts'],'seed_ranges':report['seed_ranges'],'pot_recoveries':report['pot_recoveries']},sort_keys=True),flush=True)


if __name__ == '__main__':
 main()
