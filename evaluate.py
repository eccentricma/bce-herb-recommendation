"""Evaluate and reproduce the BCE dual-tower ensemble."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import csv,json,math,hashlib,shutil
from pathlib import Path
import numpy as np
import torch
from data import load_data,load_name_vectors,pad_symptoms,write_submission
from dual_refined import RefinedTower,make_graph,CONFIGS
from dual_v3 import DualTower

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'dual_refined_results'

FINAL=ROOT/'result'
FINAL.mkdir(exist_ok=True)
torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
device='cuda' if torch.cuda.is_available() else 'cpu'
features,labels,test,herbs,symptoms=load_data(ROOT/'data');ids=sorted(labels);allids=ids+sorted(test)
sn=load_name_vectors(ROOT/'features/symptom_bge.npz',symptoms,'symptom_ids','symptom_names');hn=load_name_vectors(ROOT/'features/herb_bge.npz',herbs,'item_ids','herb_names')
x=pad_symptoms(features,allids,device);xn=np.zeros((len(allids),len(symptoms)),np.float32);yn=np.zeros((len(ids),len(herbs)),np.float32)
for i,u in enumerate(allids):xn[i,features[u]]=1
for i,u in enumerate(ids):yn[i,sorted(labels[u])]=1
hot=torch.tensor(xn,device=device);y=torch.tensor(yn,device=device);lookup={u:i for i,u in enumerate(ids)}
tr,va,ho=[np.array([lookup[u] for u in json.loads((ROOT/'optimized_result'/f'{s}_ids.json').read_text())]) for s in ['train','validation','holdout']]
full=np.arange(len(ids));query=np.arange(len(ids),len(allids))
@torch.inference_mode()
def predict(m,idx):
    m.eval();parts=[]
    for b in np.array_split(idx,max(1,math.ceil(len(idx)/512))):
        s=x[b];length=int(s.ne(0).sum(1).max());parts.append(m(s[:,:length]).sigmoid())
    return torch.cat(parts)
def norm(p):return p/p.sum(1,keepdim=True).clamp_min(1e-10)
def weights(idx):
    ratio=((hot[query].mean(0)+.005)/(hot[tr].mean(0)+.005)).log().clamp(-.7,.7);z=hot[idx];token=(z@ratio/z.sum(1).clamp_min(1)).exp();c=hot.sum(1).long().clamp_max(4)
    pr=torch.bincount(c[tr],minlength=5).float()/len(tr);pt=torch.bincount(c[query],minlength=5).float()/len(query)
    return (token*((pt[c[idx]]+.01)/(pr[c[idx]]+.01))).clamp(.5,2)
def metric(p,idx):
    hits=y[idx].gather(1,p.argsort(dim=1,descending=True,stable=True)[:,:5]).sum(1);s=2*hits/(5+y[idx].sum(1));w=weights(idx)
    return {'f1':s.mean().item(),'weighted_f1':(s*w).sum().item()/w.sum().item()}
def previous(paths,idx):
    p=0
    for path in paths:
        m=DualTower(sn,hn,64,True).to(device);ck=torch.load(path,map_location='cpu',weights_only=True);m.load_state_dict(ck['state_dict']);p=p+predict(m,idx)/len(paths)
    return norm(p)
base_paths=[ROOT/'dual_v3_result/validation_attention64_rank.pt',ROOT/'three_versions_result/baseline_validation_2027.pt']
bv=previous(base_paths,va);bh=previous(base_paths,ho);bt=previous([ROOT/'dual_v3_result/dual_2026.pt',ROOT/'dual_v3_result/dual_2027.pt'],query)
base={'validation':metric(bv,va),'holdout':metric(bh,ho)};print('baseline',base,flush=True)
def bce(path,idx):
    model=RefinedTower(sn,hn,CONFIGS[0]).to(device)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict'])
    return predict(model,idx)

v=norm(bce(OUT/'validation_0.pt',va))
h=norm(bce(OUT/'validation_0.pt',ho))
t=norm(sum(bce(OUT/f'full_0_{s}.pt',query) for s in (2026,2027))/2)
w=max((.1,.2,.35,.5,.65,.8,1.),key=lambda a:metric((1-a)*bv+a*v,va)['weighted_f1'])
print('BCE weight',w)
for name,p,q in [('V3',bv,bh),('BCE',v,h),('Fusion',(1-w)*bv+w*v,(1-w)*bh+w*h)]:
    print(name,metric(p,va),metric(q,ho))
    top=q.argsort(dim=1,descending=True,stable=True)[:,:5]
    hits=y[ho].gather(1,top).sum(1)
    score=2*hits/(5+y[ho].sum(1))
    print('hit_counts',torch.bincount(hits.long(),minlength=6).tolist(),'hits',int(hits.sum()))
    print('groups',[(int(a.sum()),float(score[a].mean())) for a in [hot[ho].sum(1)==1,hot[ho].sum(1)>1]])
    if name=='V3':base_scores=score
    if name=='Fusion':
        diff=score-base_scores
        print('paired',[(int(a.sum()),float(diff[a].sum())) for a in [diff>0,diff<0,diff==0]])
        print('P',float(hits.mean()/5),'R',float((hits/y[ho].sum(1)).mean()))
final=((1-w)*bt+w*t).argsort(dim=1,descending=True,stable=True)[:,:5].cpu().tolist()
write_submission(FINAL/'submission.csv',dict(zip(sorted(test),final)))
print('rows',len(final),'SHA256',hashlib.sha256((FINAL/'submission.csv').read_bytes()).hexdigest())
