"""Train the second V3 validation seed."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import json,random,math,hashlib,shutil,argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from data import load_data,load_name_vectors,pad_symptoms,write_submission

from dual_v3 import DualTower

ROOT=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');a=parser.parse_args()
    out=ROOT/'three_versions_result';out.mkdir(exist_ok=True)
    
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    features,labels,test,herbs,symptoms=load_data(ROOT/'data');ids=sorted(labels);allids=ids+sorted(test)
    xn=np.zeros((len(allids),len(symptoms)),dtype=np.float32);yn=np.zeros((len(ids),len(herbs)),dtype=np.float32)
    for i,u in enumerate(allids):xn[i,features[u]]=1
    for i,u in enumerate(ids):yn[i,sorted(labels[u])]=1
    x=torch.tensor(xn,device=device);y=torch.tensor(yn,device=device)
    lookup={u:i for i,u in enumerate(ids)}
    split={s:np.array([lookup[u] for u in json.loads((ROOT/'optimized_result'/f'{s}_ids.json').read_text())]) for s in ['train','validation','holdout']}
    tr,va,ho=[split[s] for s in ['train','validation','holdout']]
    full=np.arange(len(ids));query=np.arange(len(ids),len(allids))
    def log(r):
        print(json.dumps(r),flush=True)
        with (out/'experiments.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(r)+'\n')
    def seed(s):random.seed(s);np.random.seed(s);torch.manual_seed(s)
    def normalize(p):return p/p.sum(1,keepdim=True).clamp_min(1e-10)
    def per_score(p,idx):
        top=p.argsort(dim=1,descending=True,stable=True)[:,:5]
        return (2*y[idx].gather(1,top).sum(1)/(5+y[idx].sum(1)))
    def metric(p,idx):return per_score(p,idx).mean().item()
    @torch.inference_mode()
    def pred(m,xx):
        m.eval();return torch.cat([m(b).sigmoid() for b in xx.split(512)])
    def fit(kind,idx,epochs,s,path,validation=None,dual=False):
        seed(s)
        m=DualTower(sn,hn,64,True).to(device)
        if path.exists():
            ck=torch.load(path,map_location='cpu',weights_only=True);m.load_state_dict(ck['state_dict']);m.eval();return m,ck['epochs']
        inp=px if dual else x
        if not dual:
            with torch.no_grad():m.linear.bias.copy_(torch.logit(y[idx].mean(0).clamp(.0001,.9999)))
        else:
            with torch.no_grad():m.bias.copy_(torch.logit(y[idx].mean(0).clamp(.0001,.9999)))
        lr=.0007 if kind=='cross' or dual else .001
        opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01 if dual else .03)
        rng=np.random.default_rng(s);best=-1;epbest=epochs;state=None
        for ep in range(1,epochs+1):
            m.train();total=0
            for b in np.array_split(rng.permutation(idx),math.ceil(len(idx)/256)):
                logits=m(inp[b]);target=y[b]
                if dual:
                    loss=F.binary_cross_entropy_with_logits(logits,target)+.01*(-(target*F.log_softmax(logits,1)).sum(1)/(5+target.sum(1))).mean()
                else:
                    w=1/(5+target.sum(1));loss=(F.binary_cross_entropy_with_logits(logits,target,reduction='none').mean(1)*w/w.mean()).mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                if dual:torch.nn.utils.clip_grad_norm_(m.parameters(),5)
                opt.step();total+=loss.item()*len(b)
            if validation is not None:
                value=metric(pred(m,inp[validation]),validation)
                if value>best:best=value;epbest=ep;state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
            if ep==1 or ep%30==0:log(dict(model=kind,phase='validation' if validation is not None else 'full',seed=s,epoch=ep,best_validation=best,loss=total/len(idx)))
        if state is not None:m.load_state_dict(state)
        torch.save(dict(state_dict={k:v.detach().cpu() for k,v in m.state_dict().items()},epochs=epbest,kind=kind,seed=s),path);m.eval();return m,epbest
    # Reproduce a two-seed validation ensemble for the previous two-seed submission.
    sn=load_name_vectors(ROOT/'features/symptom_bge.npz',symptoms,'symptom_ids','symptom_names');hn=load_name_vectors(ROOT/'features/herb_bge.npz',herbs,'item_ids','herb_names')
    px=pad_symptoms(features,allids,device)
    ck=torch.load(ROOT/'dual_v3_result/validation_attention64_rank.pt',map_location='cpu',weights_only=True)
    base=DualTower(sn,hn,64,True).to(device);base.load_state_dict(ck['state_dict']);basev=pred(base,px[va])/2;baseh=pred(base,px[ho])/2;del base
    base,_=fit('dual',tr,81,2027,out/'baseline_validation_2027.pt',dual=True)
    basev=basev+pred(base,px[va])/2;baseh=baseh+pred(base,px[ho])/2;del base
    baseline_scores=per_score(baseh,ho).cpu().numpy()
    log(dict(event='baseline',validation=metric(basev,va),holdout=metric(baseh,ho)))
if __name__=="__main__":main()
