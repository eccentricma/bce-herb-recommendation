"""BCE tower training."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, csv, hashlib, json, math, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from data import load_data, load_name_vectors, pad_symptoms, write_submission
from dual_v3 import DualTower

ROOT = Path(__file__).resolve().parent
CONFIGS = [
    dict(name='01_BCE精细双塔', dim=64, pool='attention', loss='bce', lr=.0007, epochs=80, dropout=.3, graph=False),
    dict(name='02_Listwise双塔', dim=96, pool='attention', loss='listwise', lr=.0007, epochs=80, dropout=.25, graph=False),
    dict(name='03_BPR难负样本双塔', dim=64, pool='attention', loss='bpr', lr=.0007, epochs=80, dropout=.25, graph=False),
    dict(name='04_自注意力双塔', dim=96, pool='self_attention', loss='hybrid', lr=.0006, epochs=80, dropout=.25, graph=False),
    dict(name='05_多关系图双塔', dim=64, pool='attention', loss='hybrid', lr=.0007, epochs=80, dropout=.25, graph=True),
]

def normalize_graph(a):
    a=a.clone();a.fill_diagonal_(0);a=a/a.sum(1,keepdim=True).clamp_min(1e-8)
    return a

class RefinedTower(nn.Module):
    def __init__(self, sn, hn, cfg, graphs=None):
        super().__init__();d=cfg['dim'];self.cfg=cfg;self.d=d
        self.register_buffer('sn',F.pad(sn,(0,0,1,0)));self.register_buffer('hn',hn)
        self.sid=nn.Embedding(len(sn)+1,d,padding_idx=0);self.hid=nn.Embedding(len(hn),d)
        self.sproj=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,d),nn.ReLU())
        self.hproj=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,d),nn.ReLU())
        self.stower=nn.Sequential(nn.Linear(2*d,2*d),nn.GELU(),nn.Dropout(cfg['dropout']),nn.Linear(2*d,d))
        self.htower=nn.Sequential(nn.Linear(2*d,2*d),nn.GELU(),nn.Dropout(.15),nn.Linear(2*d,d))
        self.gate=nn.Sequential(nn.Linear(d,d//2),nn.Tanh(),nn.Linear(d//2,1))
        self.user_out=nn.Sequential(nn.Linear(2*d+1,2*d),nn.GELU(),nn.Dropout(cfg['dropout']),nn.Linear(2*d,d),nn.LayerNorm(d))
        self.herb_norm=nn.LayerNorm(d);self.bias=nn.Parameter(torch.zeros(len(hn)))
        self.log_scale=nn.Parameter(torch.tensor(math.log(12.)))
        if cfg['pool']=='self_attention':
            self.attn=nn.MultiheadAttention(d,4,dropout=.1,batch_first=True);self.attn_norm=nn.LayerNorm(d)
        if cfg['graph']:
            sg,hg,sh=graphs
            self.register_buffer('sg',sg);self.register_buffer('hg',hg);self.register_buffer('sh',sh)
            self.register_buffer('hs',sh.T/sh.T.sum(1,keepdim=True).clamp_min(1e-8))
            self.graph_s=nn.Linear(2*d,d,bias=False);self.graph_h=nn.Linear(2*d,d,bias=False)
    def forward(self,s):
        mask=s.ne(0);sid=self.sid.weight;hid=self.hid.weight
        if self.cfg['graph']:
            si=sid[1:];hi=hid
            si=si+.3*self.graph_s(torch.cat([self.sg@si,self.sh@hi],-1))
            hi=hi+.3*self.graph_h(torch.cat([self.hg@hi,self.hs@sid[1:]],-1))
            sid=F.pad(si,(0,0,1,0));hid=hi
        tokens=self.stower(torch.cat([sid[s],self.sproj(self.sn[s])],-1))
        if self.cfg['pool']=='self_attention':
            a,_=self.attn(tokens,tokens,tokens,key_padding_mask=~mask,need_weights=False);tokens=self.attn_norm(tokens+a)
        count=mask.sum(1,keepdim=True).float().clamp_min(1)
        mean=(tokens*mask.unsqueeze(-1)).sum(1)/count
        weights=self.gate(tokens).squeeze(-1).masked_fill(~mask,-1e9).softmax(1)
        pooled=(tokens*weights.unsqueeze(-1)).sum(1)
        u=self.user_out(torch.cat([mean,pooled,count.log1p()],1))
        h=self.herb_norm(self.htower(torch.cat([hid,self.hproj(self.hn)],1)))
        return self.log_scale.exp().clamp(1,30)*(F.normalize(u,dim=1)@F.normalize(h,dim=1).T)+self.bias

def make_graph(x,y):
    # Each graph edge is computed exclusively from fitting records.
    sg=normalize_graph(x.T@x);hg=normalize_graph(y.T@y);sh=x.T@y
    sh=sh/sh.sum(1,keepdim=True).clamp_min(1e-8)
    return sg,hg,sh

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');parser.add_argument('--predict',action='store_true');args=parser.parse_args()
    root=ROOT/'dual_refined_results';root.mkdir(exist_ok=True)
    
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    features,labels,test,herbs,symptoms=load_data(ROOT/'data');ids=sorted(labels);allids=ids+sorted(test)
    sn=load_name_vectors(ROOT/'features/symptom_bge.npz',symptoms,'symptom_ids','symptom_names')
    hn=load_name_vectors(ROOT/'features/herb_bge.npz',herbs,'item_ids','herb_names')
    x=pad_symptoms(features,allids,device)
    # Keep batch sequence length small while allowing all valid symptoms.
    xn=np.zeros((len(allids),len(symptoms)),np.float32);yn=np.zeros((len(ids),len(herbs)),np.float32)
    for i,u in enumerate(allids):xn[i,features[u]]=1
    for i,u in enumerate(ids):yn[i,sorted(labels[u])]=1
    hot=torch.tensor(xn,device=device);y=torch.tensor(yn,device=device)
    lookup={u:i for i,u in enumerate(ids)}
    tr,va,ho=[np.array([lookup[u] for u in json.loads((ROOT/'optimized_result'/f'{s}_ids.json').read_text())]) for s in ['train','validation','holdout']]
    full=np.arange(len(ids));query=np.arange(len(ids),len(allids))
    # Unlabeled target features estimate the change in symptom frequency and number.
    # Clipping prevents a rare symptom from dominating selection or training.
    def importance(ref,targets):
        rf=hot[ref].mean(0);tf=hot[query].mean(0)
        ratio=((tf+.005)/(rf+.005)).log().clamp(-.7,.7)
        z=hot[targets];token=(z@ratio/z.sum(1).clamp_min(1)).exp()
        c=hot.sum(1).long().clamp_max(4)
        pr=torch.bincount(c[ref],minlength=5).float()/len(ref);pt=torch.bincount(c[query],minlength=5).float()/len(query)
        return (token*((pt[c[targets]]+.01)/(pr[c[targets]]+.01))).clamp(.5,2)
    def log(info):
        print(json.dumps(info,ensure_ascii=False),flush=True)
        with (root/'experiments.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(info,ensure_ascii=False)+'\n')
    @torch.inference_mode()
    def predict(model,idx):
        model.eval();parts=[]
        for b in np.array_split(idx,max(1,math.ceil(len(idx)/512))):
            s=x[b];length=int(s.ne(0).sum(1).max());parts.append(model(s[:,:length]).sigmoid())
        return torch.cat(parts)
    def scores(p,idx):return 2*y[idx].gather(1,p.argsort(dim=1,descending=True,stable=True)[:,:5]).sum(1)/(5+y[idx].sum(1))
    def metrics(p,idx):
        s=scores(p,idx);w=importance(tr,idx);return dict(f1=s.mean().item(),target_weighted_f1=(s*w).sum().item()/w.sum().item(),single_symptom_f1=s[hot[idx].sum(1)==1].mean().item(),multiple_symptom_f1=s[hot[idx].sum(1)>1].mean().item())
    def build(c,idx):return RefinedTower(sn,hn,c,make_graph(hot[idx],y[idx]) if c['graph'] else None).to(device)
    def fit(c,idx,epochs,seed,checkpoint,validation=None):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        m=build(c,idx)
        if checkpoint.exists():
            ck=torch.load(checkpoint,map_location='cpu',weights_only=True);m.load_state_dict(ck['state_dict']);return m,ck['epochs']
        with torch.no_grad():m.bias.copy_(torch.logit(y[idx].mean(0).clamp(.0001,.9999)))
        optimizer=torch.optim.AdamW(m.parameters(),lr=c['lr'],weight_decay=.025)
        rng=np.random.default_rng(seed);best=-1;best_epoch=epochs;state=None;sample_weights=importance(idx,np.arange(len(ids)))
        for epoch in range(1,epochs+1):
            m.train();total=0
            for b in np.array_split(rng.permutation(idx),math.ceil(len(idx)/256)):
                s=x[b];length=int(s.ne(0).sum(1).max());target=y[b];logits=m(s[:,:length])
                rec_weight=sample_weights[b]*(1/(5+target.sum(1))).pow(.5);rec_weight=rec_weight/rec_weight.mean()
                bce=F.binary_cross_entropy_with_logits(logits,target,reduction='none').mean(1)
                listwise=-(target*F.log_softmax(logits,1)).sum(1)/(5+target.sum(1))
                if c['loss']=='bpr':
                    neg=logits.masked_fill(target.bool(),-1e9).topk(20,dim=1).values
                    pos=logits.masked_fill(~target.bool(),0).sum(1)/target.sum(1).clamp_min(1)
                    rank=F.softplus(neg-pos[:,None]).mean(1)
                    loss=(rec_weight*(bce+.015*rank)).mean()
                else:
                    rank_weight={'bce':0.,'listwise':.04,'hybrid':.012}[c['loss']]
                    loss=(rec_weight*(bce+rank_weight*listwise)).mean()
                optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);optimizer.step();total+=loss.item()*len(b)
            if validation is not None:
                mm=metrics(predict(m,validation),validation);v=mm['target_weighted_f1']
                if v>best:best=v;best_epoch=epoch;state={k:t.detach().cpu().clone() for k,t in m.state_dict().items()}
            if epoch==1 or epoch%20==0:log(dict(model=c['name'],seed=seed,epoch=epoch,phase='validation' if validation is not None else 'full',loss=total/len(idx),best_weighted_validation=best))
        if state is not None:m.load_state_dict(state)
        torch.save(dict(config=c,epochs=best_epoch,state_dict={k:t.detach().cpu() for k,t in m.state_dict().items()}),checkpoint)
        return m,best_epoch
    config=CONFIGS[0]
    model,epoch=fit(config,tr,80,2026,root/'validation_0.pt',va)
    log(dict(epoch=epoch,validation=metrics(predict(model,va),va)))
    for seed in (2026,2027):
        fit(config,full,epoch,seed,root/f'full_0_{seed}.pt')
if __name__=='__main__':main()
