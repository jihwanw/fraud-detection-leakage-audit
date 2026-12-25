#!/usr/bin/env python3
"""45_r5_final_independent_recomputation.py — independent route for the final exact-P, at-risk headline.

Does not import r5_common. Rebuilds the financial panel, date-aligned labels and annual fits; joins the frozen
exact-P network output; imposes canonical order and at-risk eligibility; computes AUC by Mann-Whitney ranks.
Compares with results/r5_exact_date_evaluation.json (at_risk_exact). Output: results/r5_final_crosscheck.json.
"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.tree import DecisionTreeClassifier
from imblearn.ensemble import RUSBoostClassifier

BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));D=f"{BASE}/data";R=f"{BASE}/results"
RAW=["act","ap","at","ceq","che","cogs","csho","dlc","dltis","dltt","dp","ib","invt","ivao","ivst","lct","lt","ni","ppegt","pstk","re","rect","sale","sstk","txp","txt","xint","prcc_f"]
NET=["degree_exact","pagerank_exact","fraud_neighbor_cnt_exact","fraud_neighbor_ratio_exact"]
f=pd.read_parquet(f"{D}/funda_bao.parquet");f["cik"]=pd.to_numeric(f.cik,errors="coerce");f=f.dropna(subset=["cik"]).sort_values(["gvkey","fyear"]).drop_duplicates(["gvkey","fyear"],keep="last")
f[RAW]=f[RAW].astype(float).fillna(0)
for c in RAW:
 if c not in ("at","prcc_f","csho"):f[c]=f[c]/f["at"]
f["log_at"]=np.log1p(f["at"]);FEAT=[c for c in RAW if c!="at"]+["log_at"];f["year"]=f.fyear.astype(int);f["D"]=pd.to_datetime(f.datadate);f["P"]=f.D+pd.Timedelta(days=90)
ex=pd.read_parquet(f"{D}/network_panel_exact_p.parquet")
m=f[["gvkey","cik","year","D","P"]+FEAT].merge(ex[["gvkey","cik","year","P"]+NET+["known_overlap_at_P"]],on=["gvkey","cik","year","P"],validate="one_to_one")
m=m.replace([np.inf,-np.inf],0).sort_values(["year","cik","gvkey"],kind="mergesort").reset_index(drop=True);assert len(m)==95311
res=pd.read_parquet(f"{D}/restatements.parquet");res["cik"]=pd.to_numeric(res.company_fkey,errors="coerce");res=res[(res.res_fraud==1)&res.cik.notna()].copy();res["b"]=pd.to_datetime(res.res_begin_date);res["e"]=pd.to_datetime(res.res_end_date);res["fd"]=pd.to_datetime(res.file_date)
# Vectorised route for earliest qualifying post-P filing.
x=m.reset_index(names="row")[["row","cik","D","P"]].merge(res[["cik","b","e","fd"]],on="cik");x=x[(x.b<=x.D)&(x.e>x.D-pd.DateOffset(years=1))&(x.fd>x.P)];rev=x.groupby("row").fd.min();m["rev"]=m.index.to_series().map(rev)

def label(z,bound=None):
 q=z.rev.notna()&(z.rev<=z.P+pd.DateOffset(years=3))
 if bound is not None:q&=z.rev<=bound
 return q.astype(int).values

def model(seed):return RUSBoostClassifier(estimator=DecisionTreeClassifier(min_samples_leaf=5),n_estimators=300,learning_rate=.1,random_state=seed)
def fit(X,y,Z,seed):
 for k in range(11):
  try:return model(seed if k==0 else seed+10007*k).fit(X,y).predict_proba(Z)[:,1]
  except ValueError as e:
   if "worse than random" not in str(e) or k==10:raise
rows=[]
for seed in range(10):
 out=[]
 for t in range(2012,2021):
  tr=m[(m.year>=2004)&(m.year<t)&(m.known_overlap_at_P==0)];te=m[(m.year==t)&(m.known_overlap_at_P==0)];C=te.P.min();yt=label(tr,C);ye=label(te)
  sf=fit(tr[FEAT],yt,te[FEAT],seed);sn=fit(tr[FEAT+NET],yt,te[FEAT+NET],seed)
  out.append(pd.DataFrame({"cik":te.cik.values,"year":t,"y":ye,"FIN":rankdata(sf)/len(sf),"NET":rankdata(sn)/len(sn)}))
 rows.append(pd.concat(out,ignore_index=True))
base=rows[0][["cik","year","y"]].copy();base["FIN"]=np.mean([x.FIN for x in rows],axis=0);base["NET"]=np.mean([x.NET for x in rows],axis=0)
def auc(y,s):
 y=np.asarray(y);r=rankdata(np.asarray(s),method="average");n=y.sum();return float((r[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n)))
af,an=auc(base.y,base.FIN),auc(base.y,base.NET);delta=an-af
auth=json.load(open(f"{R}/r5_exact_date_evaluation.json"))["at_risk_exact"]
O={"panel_rows":len(m),"test_rows":len(base),"test_pos":int(base.y.sum()),"fin_auc_routeB":af,"net_auc_routeB":an,"delta_routeB":delta,
   "fin_auc_routeA":auth["auc"]["FIN"],"net_auc_routeA":auth["auc"]["FIN+NET4"],"delta_routeA":auth["net4_vs_fin"]["delta"],
   "abs_diff_delta":abs(delta-auth["net4_vs_fin"]["delta"])}
O["status"]="PASS" if O["abs_diff_delta"]<1e-9 and abs(af-O["fin_auc_routeA"])<1e-9 and abs(an-O["net_auc_routeA"])<1e-9 else "FAIL"
assert O["status"]=="PASS",O
json.dump(O,open(f"{R}/r5_final_crosscheck.json","w"),indent=1);print(json.dumps(O,indent=1))
