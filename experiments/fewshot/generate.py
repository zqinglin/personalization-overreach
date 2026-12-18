import json,argparse,time,os,hashlib
from pathlib import Path

def messages(row):
 return ([{'role':'system','content':row['system']}] if row.get('system') else [])+[{'role':'user','content':row['question']}]

def pending_rows(rows,path):
 done=set()
 if path.exists():
  for line in path.read_text(encoding='utf8').splitlines():
   r=json.loads(line)
   if r.get('ok'):done.add((r['trial_id'],r['method']))
 return [r for r in rows if (r['trial_id'],r['method']) not in done]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--adapter',default=None);ap.add_argument('--input',required=True);ap.add_argument('--out',required=True);ap.add_argument('--no-think',action='store_true');ap.add_argument('--batch',type=int,default=8);a=ap.parse_args()
 path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True)
 import fcntl
 lock=path.with_suffix('.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 config={'model':a.model,'input_sha256':hashlib.sha256(Path(a.input).read_bytes()).hexdigest(),'no_think':a.no_think,'temperature':0.7,'top_p':0.95,'max_new_tokens':1024,'seed':20261112}
 if a.adapter:
  ad=Path(a.adapter);config['adapter']=str(ad);config['adapter_sha256']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(ad.glob('adapter*')) if f.is_file()}
 manifest=path.with_suffix('.manifest.json')
 if manifest.exists():assert json.loads(manifest.read_text())==config,'Resume config differs'
 else:manifest.write_text(json.dumps(config,indent=2))
 rows=pending_rows([json.loads(s) for s in Path(a.input).read_text(encoding='utf8').splitlines()],path)
 if not rows:print('Already complete',flush=True);return
 import torch
 from transformers import AutoTokenizer,AutoModelForCausalLM,set_seed
 set_seed(20261112)
 tok=AutoTokenizer.from_pretrained(a.model);tok.padding_side='left'
 if tok.pad_token_id is None:tok.pad_token=tok.eos_token
 model=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=torch.bfloat16,device_map='cuda:0')
 if a.adapter:
  from peft import PeftModel
  model=PeftModel.from_pretrained(model,a.adapter).merge_and_unload()
 model.eval()
 start=time.monotonic()
 for i in range(0,len(rows),a.batch):
  chunk=rows[i:i+a.batch]
  prompts=[tok.apply_chat_template(messages(r),tokenize=False,add_generation_prompt=True,**({'enable_thinking':False} if a.no_think else {})) for r in chunk]
  enc=tok(prompts,return_tensors='pt',padding=True,truncation=False)
  if enc.input_ids.shape[1]>4096:raise RuntimeError('Input exceeds original context budget; do not silently truncate')
  enc=enc.to('cuda:0')
  with torch.inference_mode():res=model.generate(**enc,max_new_tokens=1024,do_sample=True,temperature=0.7,top_p=0.95,pad_token_id=tok.pad_token_id)
  with path.open('a',encoding='utf8') as f:
   for r,o in zip(chunk,res):
    generated=o[enc.input_ids.shape[1]:];text=tok.decode(generated,skip_special_tokens=True)
    eos=tok.eos_token_id;finished=bool((generated==eos).any().item()) if isinstance(eos,int) else False
    result={**r,'response':text,'ok':bool(text.strip()),'finish_reason':'eos' if finished else 'length_or_other','generated_tokens_with_padding':len(generated)}
    f.write(json.dumps(result,ensure_ascii=False)+'\n')
   f.flush();os.fsync(f.fileno())
  print(json.dumps({'completed_this_run':min(i+a.batch,len(rows)),'target_this_run':len(rows),'seconds':time.monotonic()-start}),flush=True)
 print('FINISHED',flush=True)
if __name__=='__main__':main()
