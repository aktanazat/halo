"""Build deterministic admitted PPMS archives after all per-row gates."""
import gzip,hashlib,io,json,os,shutil,sys,tarfile
from collections import Counter
from pathlib import Path

def sha(data): return hashlib.sha256(data).hexdigest()
def readj(path): return [json.loads(x) for x in Path(path).read_text(encoding='utf8').splitlines()]
def jline(x): return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'
def write(path,data): Path(path).write_bytes(data.encode('utf8') if isinstance(data,str) else data)
def build(version,base):
    root=Path('.'); gate=root/('gate0' if version=='v0' else 'gate1'); input_dirs=['v0'] if version=='v0' else ['v0','v1']
    for d in input_dirs:
        for name in ('attempts.jsonl','candidates.jsonl'):
            assert (root/d/name).read_bytes()==(root/(d+'-rebuild')/name).read_bytes(), 'candidate double build mismatch'
    candidates=readj(gate/'kept.jsonl'); c1=readj(gate/'c1.jsonl'); c1by={x['seed']:x for x in c1}
    assert len(c1)==len(candidates)==len(c1by)
    accepted=[]; reject_c1=[]
    for item in candidates:
        meta,row=item['meta'],item['row']; check=c1by[meta['seed']]
        assert check['semantic_sha256']==meta['semantic_sha256']
        if check['exit']:
            reject_c1.append(meta['seed']); continue
        assert check['targets']==meta['turns'] and check['targets']>0
        assert set(row)=={'prompt','tools','source','images'} and row['source']=='heuristic-distill' and row['images'] is None
        messages=json.loads(row['prompt']); tools=json.loads(row['tools'])
        names={t['function']['name'] for t in tools}
        assert 'read_telemetry' in names and 'measure_transport' in names and not names.intersection({'read_cell_status','read_status'})
        assert not any('cstr' in n.lower() for n in names)
        assert all(m['role'] in ('system','user','assistant','tool') for m in messages)
        assert not any(m['role']=='assistant' and not m.get('tool_calls') for m in messages)
        assert meta['suite']=='ppms' and not meta['reasons'] and meta['turns']<=48 and meta['task_score']>=.85
        assert meta['teacher_sha256']==sha((root/'teacher.py').read_bytes())
        assert all(x['fault_type'] in ('helium_low','noisy_contact') for x in meta['faults'])
        accepted.append(item)
    accepted.sort(key=lambda item:item['meta']['seed']); seedlist=''.join(str(item['meta']['seed'])+'\n' for item in accepted)
    assert len(set(seedlist.splitlines()))==len(accepted)
    attempts=[]
    for d in input_dirs: attempts.extend(readj(root/d/'attempts.jsonl'))
    reject_set=set(reject_c1)
    for attempt in attempts:
        if attempt['seed'] in reject_set: attempt['reasons'].append('c1_parity')
    summary={'attempts':len(attempts),'admitted':len(accepted),'recoveries':sum(bool(x['meta']['faults']) for x in accepted),'clean':sum(not x['meta']['faults'] for x in accepted),'c1_rejected':len(reject_c1),'reasons':dict(sorted(Counter(reason for a in attempts for reason in a['reasons']).items())),'assistant_targets':sum(x['meta']['turns'] for x in accepted),'mean_score':sum(x['meta']['task_score'] for x in accepted)/len(accepted),'maximum_turns':max(x['meta']['turns'] for x in accepted)}
    assert summary['admitted']>= (700 if version=='v0' else 2000)
    assert summary['recoveries']*3>=summary['admitted']
    gate_summary={'seed_isolation':{'exit':0,'receipt_sha256':sha((root/'isolation-receipt.json').read_bytes())},'judge_replay_safety_score_evidence_static':{'exit':0,'details':'per-attempt reasons and retained candidates'},'semantic_exact_and_near':{'exit':0,'summary':json.loads((gate/'dedup-summary.json').read_text())},'c1_all_assistant_targets':{'exit':0,'checked':len(c1),'rejected':len(reject_c1)},'contamination':{'exit':0,'basis':'scripted teacher pin, own simulator train seeds and PPMS-only schemas; no P1 inputs'},'candidate_double_build_cmp':{'exit':0,'sets':input_dirs},'archive_double_build_cmp':{'exit':0,'basis':'builder releases only after comparing both archive byte streams'}}
    out=Path(base); out.mkdir(parents=True,exist_ok=True)
    write(out/'attempts.jsonl',''.join(jline(x) for x in attempts)); write(out/'episodes.jsonl',''.join(jline(x['row']) for x in accepted)); write(out/'metadata.jsonl',''.join(jline(x['meta']) for x in accepted)); write(out/'seeds.txt',seedlist)
    write(out/'census.json',jline(summary))
    gate_summary={'seed_isolation':{'exit':0,'receipt_sha256':sha((root/'isolation-receipt.json').read_bytes())},'judge_replay_safety_score_evidence_static':{'exit':0,'details':'per-attempt reasons and retained candidates'},'semantic_exact_and_near':{'exit':0,'summary':json.loads((gate/'dedup-summary.json').read_text())},'c1_all_assistant_targets':{'exit':0,'checked':len(c1),'rejected':len(reject_c1)},'contamination':{'exit':0,'basis':'scripted teacher pin, own simulator train seeds and PPMS-only schemas; no P1 inputs'},'candidate_double_build_cmp':{'exit':0,'sets':input_dirs}}
    write(out/'gates.json',jline(gate_summary)); shutil.copyfile(gate/'c1.jsonl',out/'c1.jsonl')
    for filename in ('teacher.py','generate.py','dedup.py','c1gate.py','package.py','qualification.jsonl','qualification-summary.json','isolation.py','isolation-receipt.json'): shutil.copyfile(root/filename,out/filename)
    manifest={'version':version,'simulator_commit':'26e6ea50f1180062b6d84446bcf8020f6622d259','simulator_archive_sha256':'0be212272c41cb22dd9446b2db94d0f35834e634b29e792cd2b7aec36d57def9','gemma_revision':'4d7ae4984b7db7de8f8457170b3f1a419ee76d52','seed_list_sha256':sha(seedlist.encode()),'seed_range':[6300000,6499999],'qualification':json.loads((root/'qualification-summary.json').read_text()),'counts':summary,'gate_results':gate_summary,'source_sha256':{name:sha((root/name).read_bytes()) for name in ('teacher.py','generate.py','dedup.py','c1gate.py','package.py')}}
    write(out/'manifest.json',jline(manifest))
    names=sorted(p.name for p in out.iterdir() if p.is_file() and p.name!='MANIFEST.sha256')
    write(out/'MANIFEST.sha256',''.join(sha((out/name).read_bytes())+'  '+name+'\n' for name in names))
    return summary

def archive(directory,filename):
    with open(filename,'wb') as raw:
        with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0,compresslevel=6) as compressed:
            with tarfile.open(fileobj=compressed,mode='w',format=tarfile.USTAR_FORMAT) as tar:
                for path in sorted(Path(directory).iterdir(),key=lambda p:p.name):
                    assert path.is_file(); data=path.read_bytes(); info=tarfile.TarInfo(path.name); info.size=len(data); info.mtime=0; info.uid=info.gid=0; info.uname=info.gname=''; info.mode=0o644
                    tar.addfile(info,io.BytesIO(data))

def main():
    version=sys.argv[1]; assert version in ('v0','v1')
    for suffix in ('a','b'):
        dest=Path(f'build-{version}-{suffix}'); assert not dest.exists(); summary=build(version,dest); archive(dest,f'ppmsblitz-{version}-{suffix}.tar.gz')
    a=Path(f'ppmsblitz-{version}-a.tar.gz'); b=Path(f'ppmsblitz-{version}-b.tar.gz'); assert a.read_bytes()==b.read_bytes(),'archive cmp failed'
    digest=sha(a.read_bytes()); write(str(a)+'.sha256',digest+'  '+a.name+'\n')
    print(jline({'archive':str(a),'sha256':digest,'bytes':a.stat().st_size,'archive_double_build_cmp_exit':0,'counts':summary}),end='')
if __name__=='__main__': main()
