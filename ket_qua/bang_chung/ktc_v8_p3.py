"""Khoang tin cay 95% cua he cuoi v8 + P3 trong mien (bootstrap ghep cap theo vong bi, phan tang theo vong x bo, B = 2000, seed 2026).
Chay tu goc repo: python ket_qua/bang_chung/ktc_v8_p3.py"""
import pandas as pd,numpy as np
d=pd.read_csv('ket_qua/trong_mien/p3_p2_ban_ghi_test.csv.gz'); d.snr=d.snr.astype(str)
d=d[d.snr.isin(['clean','10','5','0'])]
f=pd.read_csv('src/pipeline/files_folds.csv',low_memory=False)
import sys
cols=[c for c in f.columns if any(k in c.lower()  for k in('file','bearing','group','fold','dataset'))]
f['key']=f.dataset.str.lower()+'/'+f.file.astype(str).str.replace(r'\.\w+$','',regex=True)
gc=[c for c in('bearing_uid','group','bearing_group','bearing') if c in f.columns][0]
mp=dict(zip(f.key,f.dataset+':'+f[gc].astype(str)))
d['b']=d.file.map(mp); print('unmapped',d.b.isna().sum(),d[d.b.isna()].file.unique()[:4],'n bearings',d.b.nunique())
for k in('cnn','p3','gop'): d['o_'+k]=(d[k]==d.label_id)*1.
gs=sorted(d.group.unique()); snrs=['clean','10','5','0']
# per stratum arrays: bearings x group x snr x 3 correct, counts
S={}
for (r,ds),x in d.groupby(['round','dataset']):
    bs=sorted(x.b.unique()); A=np.zeros((len(bs),3,4,3));N=np.zeros((len(bs),3,4))
    for (b,g,s),y in x.groupby(['b','group','snr']):
        i=bs.index(b),gs.index(g),snrs.index(s); A[i]=y[['o_cnn','o_p3','o_gop']].sum();N[i]=len(y)
    S[r,ds]=(A,N)
def stat(rng=None):
    R={}
    for (r,ds),(A,N) in S.items():
        w=np.ones(len(A)) if rng is None else np.bincount(rng.integers(0,len(A),len(A)),minlength=len(A))
        R.setdefault(r,[]).append(np.einsum('b,bgsk->gsk',w,A)/np.einsum('b,bgs->gs',w,N)[...,None])
    return np.mean([np.mean(v,0) for v in R.values()],0).mean(1)  # g,k
p=stat(); rng=np.random.default_rng(2026); B=np.array([stat(rng) for _ in range(2000)])
def show(n,e,b): print(f'{n:28s}{e:.4f} [{np.percentile(b,2.5):.4f},{np.percentile(b,97.5):.4f}] P<=0 {(b<=0).mean():.3f} P<.75 {(b<.75).mean():.3f}')
for i,g in list(enumerate(gs))+[(None,'TB')]:
    q=p.mean(0) if i is None else p[i]; b=B.mean(1) if i is None else B[:,i]
    for k,n in enumerate(('cnn','p3','gop')): show(g[:12]+' '+n,q[k],b[:,k])
    show(g[:12]+' gop-cnn',q[2]-q[0],b[:,2]-b[:,0]); show(g[:12]+' gop-p3',q[2]-q[1],b[:,2]-b[:,1])
