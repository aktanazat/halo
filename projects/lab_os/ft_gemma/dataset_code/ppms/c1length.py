"""Check every generated assistant target against the pinned evaluator and C1 collator."""
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT=Path(os.environ['RENDER']); ASSETS=Path(os.environ['ASSETS']); sys.path.insert(0,str(ROOT))
PIN={'train/halo/c1_entry.py':'e737840858c7beba8f802072f88399c41e188fbd113444cfeed102af5bc490aa','evals/halo/hf_client.py':'571f171893ea0dc405a551cc608a0f9fdf1b4183a409f4e8201bd6311c4ac904'}
assert hashlib.sha256((ASSETS/'chat_template.jinja').read_bytes()).hexdigest()=='ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4'
for name,digest in PIN.items(): assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,(name,'code pin mismatch')
STOPS=(1,106,50)
def init():
    global torch, processor, collator, prepare, parser, adapt_messages, stop
    import torch as torch_module
    torch=torch_module
    from evals.halo.hf_client import GemmaClient
    from evals.halo.hf_client import adapt_messages as adapt
    from halo.data.collators.vlm import VLMDataCollator
    from train.halo.c1_entry import install_vlm_mask
    from transformers import AutoConfig, AutoProcessor, GenerationConfig
    install_vlm_mask()
    from halo.data.pipeline.vlm_rows import build_vlm_row_processor
    prepare=build_vlm_row_processor('prompt',tools_field='tools',images_field='images')
    processor=AutoProcessor.from_pretrained(ASSETS,local_files_only=True,token=False)
    config=AutoConfig.from_pretrained(ASSETS,local_files_only=True,token=False)
    collator=VLMDataCollator(processor,processor.tokenizer,36864,train_on_completions_only=True,response_prompt_template='<|turn>model\n',model_config=config,generation_config=GenerationConfig(eos_token_id=list(STOPS)))
    parser=GemmaClient(None,processor,torch); adapt_messages=adapt
    stop=processor.tokenizer.convert_tokens_to_ids('<|tool_response>'); assert stop in STOPS

def check(line):
    item=json.loads(line); row=item['row']; messages=json.loads(row['prompt']); tools=json.loads(row['tools']); count=0; lengths=[]
    try:
        for i,m in enumerate(messages):
            if m['role']!='assistant': continue
            r=prepare({'prompt':json.dumps(messages[:i+1],ensure_ascii=False,allow_nan=False),'tools':json.dumps(tools,ensure_ascii=False,allow_nan=False),'images':[]})
            batch=collator([r]); ids=batch['input_ids'][0]; labs=batch['labels'][0]; mask=batch['attention_mask'][0]
            positions=mask.nonzero(as_tuple=True)[0]; assert len(positions)==len(ids)
            lengths.append(len(positions))
            prefix=processor.apply_chat_template(adapt_messages(messages[:i]),tools=tools,tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=True,return_tensors='pt')['input_ids'][0]; n=len(prefix)
            assert torch.equal(ids[:n],prefix) and torch.all(labs[:n]==-100) and torch.equal(labs[n:],ids[n:])
            target=ids[n:]; assert len(target)>0 and target[-1].item()==stop and not set(target[:-1].tolist()).intersection(STOPS)
            text=processor.tokenizer.decode(target,skip_special_tokens=False)
            parsed=parser._parse_reply(text,prefix,tools,single_tool=False)['tool_calls']; expected=m['tool_calls']
            assert [p['function']['name'] for p in parsed]==[p['function']['name'] for p in expected]
            def args(x):
                x=x['function']['arguments']; return json.dumps(json.loads(x) if isinstance(x,str) else x,sort_keys=True,allow_nan=False)
            assert [args(p) for p in parsed]==[args(p) for p in expected]
            count+=1
        assert count==item['meta']['turns']
        return {'seed':item['meta']['seed'],'semantic_sha256':item['meta']['semantic_sha256'],'targets':count,'lengths':lengths,'exit':0}
    except Exception as exc:
        return {'seed':item['meta']['seed'],'semantic_sha256':item['meta']['semantic_sha256'],'targets':count,'lengths':lengths,'exit':1,'error':repr(exc)}

def main():
    src,out,workers=sys.argv[1],sys.argv[2],int(sys.argv[3]); assert 1<=workers<=16
    with open(src,encoding='utf8') as f,open(out,'w',encoding='utf8') as result,ProcessPoolExecutor(max_workers=workers,initializer=init) as pool:
        for x in pool.map(check,f,chunksize=1): result.write(json.dumps(x,sort_keys=True)+'\n'); result.flush()
    rows=[json.loads(line) for line in open(out,encoding='utf8')]; lengths=[n for r in rows for n in r['lengths']]; print(json.dumps({'episodes':len(rows),'targets':len(lengths),'max':max(lengths,default=0),'targets_over_16384':sum(n>16384 for n in lengths),'episodes_over_16384':sum(any(n>16384 for n in r['lengths']) for r in rows),'failures':sum(r['exit']!=0 for r in rows)})); assert all(r['exit']==0 for r in rows)
if __name__=='__main__': main()
