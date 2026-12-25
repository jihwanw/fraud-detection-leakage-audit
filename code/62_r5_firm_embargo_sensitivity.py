#!/usr/bin/env python3
"""Prespecified firm-embargo sensitivity for the exact-P, at-risk annual design.

For each test year, drop test rows whose numeric CIK has any positive training firm-year under the
same cutoff-known, L=3 label rule. Training samples and fitted models are otherwise unchanged.
"""
import json,os,sys
import numpy as np,pandas as pd
from joblib import Parallel,delayed
from scipy.stats import rankdata
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from r5_common import BASE,DATA,NET4,build_panel,pos,last_admissible,rus,auc,boot_delta,ensemble

m,F=build_panel(); ex=pd.read_parquet(f"{DATA}/network_panel_exact_p.parquet")
X4=["degree_exact","pagerank_exact","fraud_neighbor_cnt_exact","fraud_neighbor_ratio_exact"]
m=m.merge(ex[["gvkey","cik","year","P"]+X4+["known_overlap_at_P"]],on=["gvkey","cik","year","P"],validate="one_to_one")
for a,b in zip(NET4,X4):m[a]=m[b]
m=m.sort_values(["year","cik","gvkey"],kind="mergesort").reset_index(drop=True)
risk=m.known_overlap_at_P.eq(0)
SETS={"FIN":F,"FIN+NET4":F+NET4}

def fit_score(X,y,Z,seed):
    for k in range(11):
        try:
            s=seed if k==0 else seed+10007*k
            return rus(s).fit(X,y).predict_proba(Z)[:,1],k
        except ValueError as e:
            if "worse than random" not in str(e) or k==10:raise

def one_seed(seed):
    rows=[]; flow={}; refits=0
    for t in range(2012,last_admissible(m,3)+1):
        tr=m[(m.year>=2004)&(m.year<t)&risk]
        te=m[(m.year==t)&risk]
        C=m.loc[m.year==t,"P"].min()
        ytr=pos(tr,bound=C,L=3); yte=pos(te,L=3)
        embargo=set(tr.loc[ytr==1,"cik"].astype(int))
        keep=~te.cik.astype(int).isin(embargo)
        te2=te[keep]; yte2=yte[keep.to_numpy()]
        if seed==0:
            flow[str(t)]={"cutoff":str(C.date()),"training_positive_rows":int(ytr.sum()),"training_positive_firms":len(embargo),"test_rows_before":len(te),"test_pos_before":int(yte.sum()),"test_rows_removed":int((~keep).sum()),"test_pos_removed":int(yte[~keep.to_numpy()].sum()),"test_rows_after":len(te2),"test_pos_after":int(yte2.sum())}
        d=pd.DataFrame({"cik":te2.cik.values,"year":t,"y":yte2})
        for name,cols in SETS.items():
            sc,k=fit_score(tr[cols],ytr,te2[cols],seed);refits+=k
            d[name+"_rk"]=rankdata(sc)/len(sc)
        rows.append(d)
    return pd.concat(rows,ignore_index=True),flow,refits

runs=Parallel(n_jobs=10)(delayed(one_seed)(s) for s in range(10))
frames=[x[0] for x in runs]; E=ensemble(frames,list(SETS)); b=boot_delta(E,"FIN+NET4","FIN")
flow=runs[0][1]
R={"rule":"for test year t, remove test rows whose CIK has any positive training row under cutoff C_t and L=3; training set unchanged",
   "flow":flow,"test_n":len(E),"test_pos":int(E.y.sum()),"rows_removed":sum(v["test_rows_removed"] for v in flow.values()),"positives_removed":sum(v["test_pos_removed"] for v in flow.values()),
   "auc":{"FIN":auc(E,"FIN"),"FIN+NET4":auc(E,"FIN+NET4")},"net4_vs_fin":b,"refits":sum(x[2] for x in runs),
   "per_seed_delta":[auc(z,"FIN+NET4")-auc(z,"FIN") for z in frames]}
assert R["test_n"]+R["rows_removed"]==41181 and R["test_pos"]+R["positives_removed"]==104 and -0.03<=b["delta"]<=0.03
json.dump(R,open(f"{BASE}/results/r5_firm_embargo_sensitivity.json","w"),indent=1,allow_nan=False)
print(json.dumps(R,indent=1))
