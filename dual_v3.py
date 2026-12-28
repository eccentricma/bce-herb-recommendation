"""Two-tower training and inference with train-only model selection."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,json,random,hashlib,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from data import load_data,load_name_vectors,pad_symptoms,write_submission
from model import HerbRecommender

ROOT=Path(__file__).resolve().parent
class DualTower(nn.Module):
    def __init__(self,sn,hn,dim=64,attention=False):
        super().__init__();self.dim=dim;self.attention=attention
        self.register_buffer('sn',F.pad(sn,(0,0,1,0)));self.register_buffer('hn',hn)
        self.sid=nn.Embedding(len(sn)+1,dim,padding_idx=0);self.hid=nn.Embedding(len(hn),dim)
        self.sname=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,dim),nn.ReLU())
        self.hname=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,dim),nn.ReLU())
        self.symptom_tower=nn.Sequential(nn.Linear(2*dim,2*dim),nn.ReLU(),nn.Dropout(.2),nn.Linear(2*dim,dim))
        self.herb_tower=nn.Sequential(nn.Linear(2*dim,2*dim),nn.ReLU(),nn.Dropout(.1),nn.Linear(2*dim,dim))
        self.user_output=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,dim))
        self.herb_norm=nn.LayerNorm(dim)
        self.gate=nn.Linear(dim,1)
        self.bias=nn.Parameter(torch.zeros(len(hn)))
    def forward(self,s):
        mask=s.ne(0)
        tokens=self.symptom_tower(torch.cat([self.sid(s),self.sname(self.sn[s])],-1))
        if self.attention:
            a=self.gate(tokens).squeeze(-1).masked_fill(~mask,-1e9).softmax(1)
        else:a=mask/mask.sum(1,keepdim=True).clamp_min(1)
        u=self.user_output((tokens*a.unsqueeze(-1)).sum(1))
        h=self.herb_norm(self.herb_tower(torch.cat([self.hid.weight,self.hname(self.hn)],-1)))
        return u@h.T/math.sqrt(self.dim)+self.bias

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'dual_v3_result');p.add_argument('--predict',action='store_true');p.add_argument('--resume-final',action='store_true');a=p.parse_args()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    features,labels,test,herbs,symptoms=load_data(ROOT/'data');ids=sorted(labels);allids=ids+sorted(test)
    sn=load_name_vectors(ROOT/'features/symptom_bge.npz',symptoms,'symptom_ids','symptom_names');hn=load_name_vectors(ROOT/'features/herb_bge.npz',herbs,'item_ids','herb_names')
    x=pad_symptoms(features,allids,device)
    yn=np.zeros((len(ids),len(herbs)),dtype=np.float32)
    for i,u in enumerate(ids):yn[i,sorted(labels[u])]=1
    y=torch.tensor(yn,device=device)
    def build(c):return (HerbRecommender(sn,hn) if c['name']=='original' else DualTower(sn,hn,c['dim'],c['attention'])).to(device)
    @torch.inference_mode()
    def predict(m,idx):
        m.eval();return torch.cat([m(x[b]).sigmoid() for b in np.array_split(idx,max(1,math.ceil(len(idx)/512)))])
    def metric(pred,idx):
        top=pred.argsort(dim=1,descending=True,stable=True)[:,:5]
        return (2*y[idx].gather(1,top).sum(1)/(5+y[idx].sum(1))).mean().item()
    out=a.output
    if a.predict:
        cfg=json.loads((out/'metrics.json').read_text());query=np.arange(len(ids),len(allids));pred=0
        for s in [2026,2027]:
            ck=torch.load(out/f'dual_{s}.pt',map_location='cpu',weights_only=True);m=build(ck['config']);m.load_state_dict(ck['state_dict']);pred=pred+predict(m,query)/2
        write_submission(out/'submission_regenerated.csv',dict(zip(sorted(test),pred.argsort(dim=1,descending=True,stable=True)[:,:5].cpu().tolist())));return
    out.mkdir(exist_ok=a.resume_final)
    def log(v):
        print(json.dumps(v),flush=True)
        with (out/'experiments.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(v)+'\n')
    lookup={u:i for i,u in enumerate(ids)}
    splits={s:np.array([lookup[u] for u in json.loads((ROOT/'optimized_result'/f'{s}_ids.json').read_text())]) for s in ['train','validation','holdout']}
    tr,va,ho=[splits[s] for s in ['train','validation','holdout']]
    def fit(c,idx,epochs,seed,validation=None):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        m=build(c);original=c['name']=='original'
        if not original:
            with torch.no_grad():m.bias.copy_(torch.logit(y[idx].mean(0).clamp(.0001,.9999)))
        opt=torch.optim.Adam(m.parameters(),lr=.001) if original else torch.optim.AdamW(m.parameters(),lr=c['lr'],weight_decay=.01)
        rng=np.random.default_rng(seed);best=-1;state=None;best_ep=epochs
        for ep in range(1,epochs+1):
            m.train();total=0
            for b in np.array_split(rng.permutation(idx),math.ceil(len(idx)/256)):
                logits=m(x[b]);loss=F.binary_cross_entropy_with_logits(logits,y[b])
                if c.get('ranking',False):
                    rank=(-(y[b]*F.log_softmax(logits,1)).sum(1)/(5+y[b].sum(1))).mean()
                    loss=loss+rank*.01
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();total+=loss.item()*len(b)
            if validation is not None and (not original or ep==epochs):
                v=metric(predict(m,validation),validation)
                if v>best:best=v;best_ep=ep;state={k:t.detach().cpu().clone() for k,t in m.state_dict().items()}
            if ep==1 or ep%20==0:log(dict(model=c['name'],seed=seed,epoch=ep,loss=total/len(idx),best_validation=best))
        if state is not None:m.load_state_dict(state)
        return m,best_ep
    if not a.resume_final:
        configs=[dict(name='original',epochs=50),dict(name='mean64',dim=64,attention=False,lr=.0007,epochs=100),dict(name='attention128',dim=128,attention=True,lr=.0005,epochs=100),dict(name='attention64_rank',dim=64,attention=True,ranking=True,lr=.0007,epochs=100)]
        results=[]
        for c in configs:
            m,ep=fit(c,tr,c['epochs'],2026,va);vp=predict(m,va)
            torch.save(dict(config=c,epochs=ep,state_dict={k:t.cpu() for k,t in m.state_dict().items()}),out/f"validation_{c['name']}.pt")
            results.append(dict(config=c,epochs=ep,validation_f1=metric(vp,va)))
            log(dict(event='candidate',**results[-1]));del m
        winner=max(results,key=lambda r:r['validation_f1']);c=winner['config']
        ck=torch.load(out/f"validation_{c['name']}.pt",map_location='cpu',weights_only=True);m=build(c);m.load_state_dict(ck['state_dict'])
        hold=metric(predict(m,ho),ho);del m
        orig=torch.load(out/'validation_original.pt',map_location='cpu',weights_only=True);m=build(orig['config']);m.load_state_dict(orig['state_dict']);orig_hold=metric(predict(m,ho),ho);del m
        report=dict(selected=winner,candidates=results,holdout_f1=hold,baseline_holdout_f1=orig_hold,device=device,note='Validation selects architecture and epoch. Previously reported holdout is diagnostic, not a fresh blind test. Platform score not yet available.')
        (out/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8');log(dict(event='selection',**report))
    else:report=json.loads((out/'metrics.json').read_text())
    c=report['selected']['config'];full=np.arange(len(ids));query=np.arange(len(ids),len(allids));pred=0
    for seed in [2026,2027]:
        path=out/f'dual_{seed}.pt'
        if path.exists():
            ck=torch.load(path,map_location='cpu',weights_only=True);m=build(c);m.load_state_dict(ck['state_dict'])
        else:
            m,ep=fit(c,full,report['selected']['epochs'],seed)
            torch.save(dict(config=c,epochs=ep,state_dict={k:t.cpu() for k,t in m.state_dict().items()}),path)
        pred=pred+predict(m,query)/2;del m
    write_submission(out/'submission.csv',dict(zip(sorted(test),pred.argsort(dim=1,descending=True,stable=True)[:,:5].cpu().tolist())))
    hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (ROOT/'data').glob('*.csv')}
    (out/'data_hashes.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8');log(dict(event='complete',rows=len(test)))
if __name__=='__main__':main()
