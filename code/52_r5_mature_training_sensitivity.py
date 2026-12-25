#!/usr/bin/env python3
"""52_r5_mature_training_sensitivity.py — require full L=3 training-label maturity at each test cutoff."""
import json,os,sys
import numpy as np,pandas as pd
from scipy.stats import rankdata
from sklearn.tree import DecisionTreeClassifier
from imblearn.ensemble import RUSBoostClassifier
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from r5_common import BASE,DATA,NET4,build_panel,auc,boot_delta
m,F=build_panel();ex=pd.read_parquet(f"{DATA}/network_panel_exact_p.parquet");X4=["degree_exact","pagerank_exact","fraud_neighbor_cnt_exact","fraud_neighbor_ratio_exact"]
m=m.merge(ex[["gvkey","cik","year","P"]+X4+["known_overlap_at_P"]],on=["gvkey","cik","year","P"],validate="one_to_one")
for a,b in zip(NET4,X4):m[a]=m[b]
m=m.sort_values(["year","cik","gvkey"],kind="mergesort").reset_index(drop=True);risk=m.known_overlap_at_P.eq(0)
def fit(X,y,Z,seed):
 for k in range(11):
  try:
   q=seed if k==0 else seed+10007*k;mod=RUSBoostClassifier(estimator=DecisionTreeClassifier(min_samples_leaf=5),n_estimators=300,learning_rate=.1,random_state=q).fit(X,y);return mod.predict_proba(Z)[:,1]
  except ValueError as e:
   if "worse than random" not in str(e) or k==10:raise
frames=[];flow={}
for seed in range(10):
 rows=[]
 for t in range(2012,2021):
  te=m[(m.year==t)&risk];C=te.P.min();tr=m[(m.year>=2004)&(m.year<t)&risk&(m.P+pd.DateOffset(years=3)<=C)]
  yt=(tr.rev.notna()&(tr.rev<=tr.P+pd.DateOffset(years=3))).astype(int).to_numpy();ye=(te.rev.notna()&(te.rev<=te.P+pd.DateOffset(years=3))).astype(int).to_numpy()
  if seed==0:flow[str(t)]={"cutoff":str(C.date()),"train_rows":len(tr),"train_pos":int(yt.sum()),"test_rows":len(te),"test_pos":int(ye.sum())}
  assert yt.sum()>=20
  sf=fit(tr[F],yt,te[F],seed);sn=fit(tr[F+NET4],yt,te[F+NET4],seed);rows.append(pd.DataFrame({"cik":te.cik.values,"year":t,"y":ye,"FIN_rk":rankdata(sf)/len(sf),"NET_rk":rankdata(sn)/len(sn)}))
 frames.append(pd.concat(rows,ignore_index=True))
E=frames[0][["cik","year","y"]].copy();E["FIN_rk"]=np.mean([z.FIN_rk for z in frames],axis=0);E["NET_rk"]=np.mean([z.NET_rk for z in frames],axis=0);b=boot_delta(E,"NET","FIN")
R={"rule":"training rows require P+3y <= test cutoff","flow":flow,"test_n":len(E),"test_pos":int(E.y.sum()),"auc":{"FIN":auc(E,"FIN"),"FIN+NET4":auc(E,"NET")},"net4_vs_fin":b,"per_seed_delta":[auc(z.rename(columns={"NET_rk":"NET_rk"}),"NET")-auc(z,"FIN") for z in frames]}
assert -0.03<=b["delta"]<=0.03
json.dump(R,open(f"{BASE}/results/r5_mature_training_sensitivity.json","w"),indent=1,allow_nan=False);print(json.dumps(R,indent=1))
