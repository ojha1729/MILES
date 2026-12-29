import os, numpy as np, pandas as pd
D="/home/oabhi/Miscc/BMC Biology Review/MILES_data/named_metab_fitting/rf_rerun/"
CT=['Naive CD4+ T','CD8 T cells','CD16 Mono','Trans B cells','NK','Mature B','CD14 Mono','Mono Progeni','Pre B','HSPC','Pro B','Plasma B','cDC','MEGA','pDC','MSC','Macrophage']
# consolidate the three new nulls (new files only)
for m in ["bulk","prop","conf"]:
    a=np.stack([np.load(f"{D}null_{m}/lab{j:03d}.npy") for j in range(100)])
    assert a.shape==(100,100)
    np.savez_compressed(f"{D}null_{m}_accuracies.npz",acc=a,labeling_seeds=np.arange(100))
    print(m,a.shape,"NaN",int(np.isnan(a).sum()))
def bh(p):
    n=len(p); o=np.argsort(p); q=p[o]*n/np.arange(1,n+1)
    q=np.minimum.accumulate(q[::-1])[::-1]; out=np.empty(n); out[o]=np.minimum(q,1); return out
def emp(real,nullmeans):
    nm=np.sort(nullmeans); return (1+(len(nm)-np.searchsorted(nm,real,side="left")))/(len(nm)+1)
rows=[]
nul=np.load(D+"null_accuracies.npz")["acc"]; assert nul.shape==(17,100,100)
real=pd.read_csv(D+"summary_real_newreal.csv")
def add(name,df,nm):
    df=df.reset_index(drop=True); assert len(df)==1000
    p=np.array([emp(v,nm) for v in df["mean"]]) if False else emp(df["mean"].values,nm)
    rows.append(pd.DataFrame({"model":name,"metabolite_id":df.metabolite_id,"real_mean":df["mean"],"empirical_p":p,"bh_q":bh(p)}))
for i,c in enumerate(CT):
    add(c,real[real.cell_type==c],np.nanmean(nul[i],axis=1))
for m in ["bulk","prop","conf"]:
    add(m,pd.read_csv(f"{D}summary_{m}_newreal.csv"),np.nanmean(np.load(f"{D}null_{m}_accuracies.npz")["acc"],axis=1))
T=pd.concat(rows,ignore_index=True); T.to_csv(D+"predictable_pvalues.csv",index=False); print(len(T))
S=T.groupby("model",sort=False).agg(n_p05=("empirical_p",lambda x:int((x<0.05).sum())),n_q05=("bh_q",lambda x:int((x<0.05).sum()))).reset_index()
ct=T[T.model.isin(CT)]; cf=T[T.model=="conf"].set_index("metabolite_id")
anyp=ct.groupby("metabolite_id").empirical_p.min()<0.05
anyq=ct.groupby("metabolite_id").bh_q.min()<0.05
cp=cf.empirical_p<0.05; cq=cf.bh_q<0.05
ex=[("ANY_CELLTYPE_p<0.05 (metabolites)",int(anyp.sum()),int(anyp.sum())),
    ("  of which conf p<0.05",int((anyp&cp.reindex(anyp.index)).sum()),None),
    ("  of which conf BH q<0.05",int((anyp&cq.reindex(anyp.index)).sum()),None),
    ("ANY_CELLTYPE_BHq<0.05 (metabolites)",int(anyq.sum()),None),
    ("  of which conf p<0.05",int((anyq&cp.reindex(anyq.index)).sum()),None),
    ("  of which conf BH q<0.05",int((anyq&cq.reindex(anyq.index)).sum()),None)]
S2=pd.concat([S,pd.DataFrame([{"model":a,"n_p05":b,"n_q05":None} for a,b,_ in ex])],ignore_index=True)
S2.to_csv(D+"predictable_summary.csv",index=False); print(S2.to_string())
