#!/usr/bin/env python3
"""51_r5_actual_filing_financial.py — strict point-in-time financial sensitivity using actual original 10-K filing dates and only validated first-reported items."""
import json,os,sys
import numpy as np,pandas as pd
from joblib import Parallel,delayed
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from r5_common import BASE,DATA,NET4,NET7,annual,auc,boot_delta,build_panel,ensemble
m,_=build_panel();ex=pd.read_parquet(f"{DATA}/network_panel_exact_p.parquet");X4=["degree_exact","pagerank_exact","fraud_neighbor_cnt_exact","fraud_neighbor_ratio_exact"]
m=m.merge(ex[["gvkey","cik","year","P"]+X4+["known_overlap_at_P"]],on=["gvkey","cik","year","P"],validate="one_to_one")
for a,b in zip(NET4,X4):m[a]=m[b]
fr=pd.read_parquet(f"{DATA}/fin_first_reported.parquet");meta=json.load(open(f"{BASE}/results/r5_first_reported.json"));acc=meta["accepted_items"]
cols=["gvkey","fyear","sec_filed_date","sec_period"]+[c+"_fr" for c in acc];m=m.merge(fr[cols],left_on=["gvkey","year"],right_on=["gvkey","fyear"],how="left",validate="one_to_one")
m=m.sort_values(["year","cik","gvkey"],kind="mergesort").reset_index(drop=True)
# Strict availability and eligibility.
matched=m.sec_filed_date.notna()&m.at_fr.notna()&(m.at_fr>0);ontime=matched&(m.sec_filed_date<=m.P);risk=m.known_overlap_at_P.eq(0);mask=ontime&risk
# First-reported feature vector only: accepted items excluding raw at, then log_at last.
F=[]
for c in acc:
 if c=="at":continue
 name="pt_"+c;v=m[c+"_fr"].astype(float).fillna(0.0)
 if c!="csho":v=v/m.at_fr
 m[name]=v.replace([np.inf,-np.inf],0.0);F.append(name)
m["pt_log_at"]=np.log1p(m.at_fr);F.append("pt_log_at")
assert len(F)==15 and m.loc[mask,F].notna().all().all()
frames=Parallel(n_jobs=10)(delayed(annual)(m,{"FIN15":F,"FIN15+NET4":F+NET4},s,3,mask,None,True) for s in range(10));E=ensemble(frames,["FIN15","FIN15+NET4"]);b=boot_delta(E,"FIN15+NET4","FIN15")
# Classify availability among the at-risk panel. Positive means final L=3 label in its own test/training definition only for descriptive test years.
primary=m.year.between(2012,2020)&risk;test_label=pd.Series(False,index=m.index)
for t in range(2012,2021):
 te=m.year.eq(t)&risk;test_label.loc[te]=m.loc[te,"rev"].notna()&(m.loc[te,"rev"]<=m.loc[te,"P"]+pd.DateOffset(years=3))
R={"accepted_items":acc,"n_financial_features":len(F),"panel_rows":len(m),"at_risk_rows":int(risk.sum()),"matched_positive_assets":int(matched.sum()),"filed_by_P":int(ontime.sum()),"late_filed":int((matched&(m.sec_filed_date>m.P)).sum()),"missing_or_nonpositive_assets":int((~matched).sum()),
   "primary_at_risk_rows":int(primary.sum()),"primary_filed_by_P_rows":int((primary&ontime).sum()),"primary_late_rows":int((primary&matched&(m.sec_filed_date>m.P)).sum()),"primary_missing_rows":int((primary&~matched).sum()),"primary_late_positives":int((primary&matched&(m.sec_filed_date>m.P)&test_label).sum()),"primary_missing_positives":int((primary&~matched&test_label).sum()),
   "test_n":len(E),"test_pos":int(E.y.sum()),"auc":{"FIN15":auc(E,"FIN15"),"FIN15+NET4":auc(E,"FIN15+NET4")},"net4_vs_fin15":b,
   "per_seed_delta":[auc(x,"FIN15+NET4")-auc(x,"FIN15") for x in frames]}
assert -0.03<=b["delta"]<=0.03
json.dump(R,open(f"{BASE}/results/r5_actual_filing_financial.json","w"),indent=1,allow_nan=False);print(json.dumps(R,indent=1))
