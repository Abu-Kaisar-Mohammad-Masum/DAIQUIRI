import argparse, json, math, random, time, threading, pathlib, subprocess, tempfile, re, os
import torch
from torch import nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from hqq.core.quantize import HQQLinear, BaseQuantizeConfig, HQQBackend

TARGETS={'q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'}
def dump(path,obj):
    pathlib.Path(path).write_text(json.dumps(obj,indent=2))
def read_jsonl(path):
    return [json.loads(x) for x in pathlib.Path(path).read_text().splitlines() if x.strip()]
def data(args,tok):
    if args.dataset=='sumo':
        root=pathlib.Path(args.sumo_dir)
        train=read_jsonl(root/'train.jsonl'); test=read_jsonl(root/'test.jsonl')
        random.Random(args.seed).shuffle(train)
        cal=train[:args.cal]; train=train[args.cal:args.cal+args.train]
        return cal,train,test[:args.test]
    def rows(split,n):
        ds=(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split=split) if args.dataset=='wt2' else load_dataset('allenai/c4','en',split=split,streaming=True))
        if args.dataset=='c4': ds=ds.shuffle(seed=args.seed,buffer_size=1000)
        result=[]; buf=[]
        for item in ds:
            if not item['text'].strip(): continue
            buf.extend(tok.encode(item['text']+'\n',add_special_tokens=False))
            while len(buf)>=args.seq:
                ids=buf[:args.seq]; buf=buf[args.seq:]
                mid=max(1,args.seq//4)
                result.append({'prompt':tok.decode(ids[:mid]),'response':tok.decode(ids[mid:])})
                if len(result)>=n: return result
        return result
    alltrain=rows('train',args.cal+args.train)
    return alltrain[:args.cal],alltrain[args.cal:],rows('test' if args.dataset=='wt2' else 'validation',args.test)
def encode(row,tok,args):
    p=tok.encode(row['prompt'],add_special_tokens=True)[:args.seq-2]
    r=tok.encode(row['response'],add_special_tokens=False)+[tok.eos_token_id]
    r=r[:args.seq-len(p)]
    ids=torch.tensor([p+r],device='cuda'); labels=ids.clone(); labels[:,:len(p)]=-100
    return ids,labels

def model_load(args):
    m=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.float16,low_cpu_mem_usage=True).cuda()
    m.requires_grad_(False); return m

def linears(block):
    return [(name,mod) for name,mod in block.named_modules() if isinstance(mod,nn.Linear) and name.split('.')[-1] in TARGETS]
def put(block,name,mod):
    parent,_,child=name.rpartition('.'); setattr(block.get_submodule(parent) if parent else block,child,mod)
def quant(mod,bits,args):
 
    return HQQLinear(mod,BaseQuantizeConfig(nbits=bits,group_size=args.group,axis=1),del_orig=True,compute_dtype=torch.float16,device='cuda')
def apply_block(block,bits,args):
    for name,mod in linears(block): put(block,name,quant(mod,bits,args))
@torch.no_grad()
def loss(m,rows,tok,args,weighted=False):
    m.eval(); total=0.; count=0
    for row in rows:
        ids,y=encode(row,tok,args); n=int((y[:,1:]!=-100).sum()) if weighted else 1
        total+=float(m(ids,labels=y,use_cache=False).loss)*n; count+=n
    if not count: raise ValueError('Empty evaluation split')
    return total/count

def allocate(scores,counts,budget):
    bits=[2]*len(counts); cap=math.floor((budget-2)*sum(counts)+1e-6); used=0
    for i in sorted(range(len(scores)),key=lambda i:(-scores[i],i)):
        if used+counts[i]<=cap: bits[i]=3; used+=counts[i]
    return bits

def sensitivity(args,rows,tok,out):
    m=model_load(args); blocks=m.model.layers

    originals=[]; counts=[]
    for block in blocks:
        original={name:(mod.weight.detach().cpu().clone(),None if mod.bias is None else mod.bias.detach().cpu().clone()) for name,mod in linears(block)}
        originals.append(original); counts.append(sum(w.numel() for w,b in original.values())); apply_block(block,3,args)
    ref=loss(m,rows,tok,args); scores=[]
    for i,block in enumerate(blocks):
        saved={name:block.get_submodule(name) for name in originals[i]}
        for name,(w,b) in originals[i].items():
            lin=nn.Linear(w.shape[1],w.shape[0],bias=b is not None,device='cuda',dtype=torch.float16)
            lin.weight.data.copy_(w); lin.requires_grad_(False)
            if b is not None: lin.bias.data.copy_(b)
            put(block,name,quant(lin,2,args))
        score=loss(m,rows,tok,args)-ref; scores.append(score); print('probe',i,score,flush=True)
        for name,mod in saved.items(): put(block,name,mod)
    bits=allocate(scores,counts,args.budget)
    dump(out/'sensitivity.json',{'reference_loss':ref,'scores':scores,'counts':counts,'bits':bits,'average_bits':sum(b*n for b,n in zip(bits,counts))/sum(counts)})
    return bits

class LoRA(nn.Module):
    def __init__(self,base,rank,alpha,inp,out):
        super().__init__(); self.base=base; self.base.requires_grad_(False); self.scale=alpha/rank
        self.a=nn.Linear(inp,rank,bias=False,device='cuda',dtype=torch.float32); self.b=nn.Linear(rank,out,bias=False,device='cuda',dtype=torch.float32)
        nn.init.zeros_(self.b.weight)
    def forward(self,x): return self.base(x)+(self.b(self.a(x.float()))*self.scale).to(x.dtype)
def build(args,bits):
    m=model_load(args)
    for block,b in zip(m.model.layers,bits):
        for name,mod in linears(block):
            inp,out=mod.in_features,mod.out_features
            put(block,name,LoRA(quant(mod,b,args),args.rank,args.alpha,inp,out))
    return m

def train(m,rows,tok,args,out):
    params=[p for p in m.parameters() if p.requires_grad]; opt=torch.optim.AdamW(params,lr=args.lr); history=[]
    m.train(); opt.zero_grad()
    for epoch in range(args.epochs):
        order=list(rows); random.Random(args.seed+epoch).shuffle(order)
        for i,row in enumerate(order):
            ids,y=encode(row,tok,args); l=m(ids,labels=y,use_cache=False).loss
            if not torch.isfinite(l): raise RuntimeError('Nonfinite training loss')
            (l/min(args.accum,len(order)-(i//args.accum)*args.accum)).backward()
            if (i+1)%args.accum==0 or i+1==len(order):
                torch.nn.utils.clip_grad_norm_(params,1.0); opt.step(); opt.zero_grad()
            history.append(float(l.detach()))
    torch.save({n:p.detach().cpu() for n,p in m.named_parameters() if p.requires_grad},out/'adapters.pt'); dump(out/'training_loss.json',history)

class Power:
    def __init__(self,index): self.index=index; self.samples=[]; self.stop=threading.Event()
    def __enter__(self):
        import pynvml as nv
        self.nv=nv; nv.nvmlInit(); self.h=nv.nvmlDeviceGetHandleByIndex(self.index)
        def sample():
            while not self.stop.is_set():
                self.samples.append((time.perf_counter(),nv.nvmlDeviceGetPowerUsage(self.h)/1000)); self.stop.wait(.02)
        self.thread=threading.Thread(target=sample); self.thread.start(); return self
    def __exit__(self,*exc): self.stop.set(); self.thread.join(); self.nv.nvmlShutdown()
    def metrics(self,t0,t1):
        import numpy as np
        if not self.samples: raise RuntimeError('No power samples')
        t,p=map(np.array,zip(*self.samples)); grid=np.r_[t0,t[(t>t0)&(t<t1)],t1]; energy=float(np.trapz(np.interp(grid,t,p),grid)); return energy/(t1-t0),energy
@torch.no_grad()
def generate(m,row,tok,args,sample=False):
    x=tok(row['prompt'],return_tensors='pt',truncation=True,max_length=args.seq).input_ids.cuda()
    kw={'do_sample':sample,'max_new_tokens':args.new,'pad_token_id':tok.eos_token_id,'use_cache':True}
    if sample: kw.update(temperature=.8,top_p=.95)
    y=m.generate(x,**kw); return tok.decode(y[0,x.shape[1]:],skip_special_tokens=True),int(y.shape[1]-x.shape[1])
@torch.no_grad()
def hardware(m,rows,tok,args,out):
    m.eval(); generate(m,rows[0],tok,args); records=[]
    for rep in range(args.repeats):
        for row in rows[:args.hw_prompts]:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            with Power(args.nvml_index) as p:
                t0=time.perf_counter(); _,n=generate(m,row,tok,args); torch.cuda.synchronize(); t1=time.perf_counter()
            watts,j=p.metrics(t0,t1); records.append({'seconds':t1-t0,'watts':watts,'joules':j,'tokens':n,'peak_bytes':torch.cuda.max_memory_allocated()})
    dump(out/'hardware_raw.json',records); return {k:sum(r[k] for r in records)/len(records) for k in records[0]}
def pass_at_k(n,c,k): return 1-math.comb(n-c,k)/math.comb(n,k) if n-c>=k else 1.
def check_sumo(text,row,args):
    # Only execute trusted evaluator; generated code is passed as text, never executed here.
    proc=subprocess.run([args.sumo_validator],input=json.dumps({'candidate':text,'example':row}),text=True,capture_output=True,timeout=60)
    if proc.returncode: raise RuntimeError(proc.stderr)
    verdict=json.loads(proc.stdout)['passed']; assert isinstance(verdict,bool); return verdict
@torch.no_grad()
def evaluate_sumo(m,rows,tok,args,out):
    m.eval(); records=[]
    for row in rows:
        candidates=[]
        for _ in range(args.candidates):
            text,_=generate(m,row,tok,args,True); candidates.append({'text':text,'passed':check_sumo(text,row,args)})
        records.append(candidates)
    dump(out/'candidates.json',records)
    return {f'pass@{k}':sum(pass_at_k(len(r),sum(c['passed'] for c in r),k) for r in records)/len(records) for k in range(1,5)}
def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',default='meta-llama/Llama-3.2-1B-Instruct'); p.add_argument('--dataset',choices=['wt2','c4','sumo'],required=True); p.add_argument('--method',choices=['2','3','dynamic'],required=True); p.add_argument('--out',required=True)
    for name,default in [('seed',42),('seq',512),('cal',32),('train',512),('test',128),('group',64),('rank',16),('alpha',32),('epochs',1),('accum',8),('new',128),('repeats',3),('hw-prompts',20),('nvml-index',0),('candidates',10)]: p.add_argument('--'+name,type=int,default=default)
    p.add_argument('--lr',type=float,default=2e-4); p.add_argument('--budget',type=float,default=2.6); p.add_argument('--sumo-dir',default='data/sumo'); p.add_argument('--sumo-validator'); p.add_argument('--skip-hardware',action='store_true'); p.add_argument('--resume',action='store_true'); args=p.parse_args()
    if args.dataset=='sumo' and not args.sumo_validator: p.error('SUMO requires the original or a task-specific trusted validator')
    if args.candidates<4 or not 2<=args.budget<=3: p.error('Invalid candidates or budget')
    random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed); HQQLinear.set_backend(HQQBackend.PYTORCH)
    out=pathlib.Path(args.out); out.mkdir(parents=True,exist_ok=True); dump(out/'config.json',vars(args)); tok=AutoTokenizer.from_pretrained(args.model)
    cal,tr,te=data(args,tok); assert cal and tr and te; dump(out/'splits.json',{'calibration':cal,'training':tr,'test':te})
    from transformers import AutoConfig
    n=AutoConfig.from_pretrained(args.model).num_hidden_layers
    if args.method=='dynamic':
        bits=json.loads((out/'sensitivity.json').read_text())['bits'] if args.resume else sensitivity(args,cal,tok,out)
        torch.cuda.empty_cache()
    else: bits=[int(args.method)]*n
    m=build(args,bits); dump(out/'bitmap.json',bits)
    if args.resume:
        saved=torch.load(out/'adapters.pt',weights_only=True); params=dict(m.named_parameters())
        with torch.no_grad():
            for name,value in saved.items(): params[name].copy_(value)
    else: train(m,tr,tok,args,out)
    result=evaluate_sumo(m,te,tok,args,out) if args.dataset=='sumo' else {'ppl':math.exp(loss(m,te,tok,args,weighted=True))}
    if not args.skip_hardware: result.update(hardware(m,te,tok,args,out))
    dump(out/'results.json',result); print(result)
if __name__=='__main__': main()
