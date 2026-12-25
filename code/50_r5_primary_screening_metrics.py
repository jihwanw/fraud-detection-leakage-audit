#!/usr/bin/env python3
"""50_r5_primary_screening_metrics.py — descriptive PR-AUC and top-one-percent screening metrics for final primary design."""
import json,os,sys
import numpy as np,pandas as pd
from joblib import Parallel,delayed
from sklearn.metrics import average_precision_score, roc_auc_score
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from r5_common import BASE,DATA,NET4,NET7,annual,ensemble,build_panel
m,F=build_panel();ex=pd.read_parquet(f"{DATA}/network_panel_exact_p.parquet");X4=["degree_exact","pagerank_exact","fraud_neighbor_cnt_exact","fraud_neighbor_ratio_exact"];X7=X4+["fraud_2hop_ratio_exact","fraud_dir_cnt_exact","fraud_dir_share_exact"]
m=m.merge(ex[["gvkey","cik","year","P"]+X7+["known_overlap_at_P"]],on=["gvkey","cik","year","P"],validate="one_to_one")
for a,b in zip(NET7,X7):m[a]=m[b]
m=m.sort_values(["year","cik","gvkey"],kind="mergesort").reset_index(drop=True);risk=m.known_overlap_at_P.eq(0);SETS={"FIN":F,"FIN+NET4":F+NET4,"FIN+NET7":F+NET7}
frames=Parallel(n_jobs=10)(delayed(annual)(m,SETS,s,3,risk,None,True) for s in range(10));E=ensemble(frames,list(SETS));y=E.y.to_numpy();prev=float(y.mean())
# Annual capacity flags.
for name in SETS:
 E[name+"_flag"]=False
 for yr,idx in E.groupby("year").indices.items():
  k=max(1,int(round(.01*len(idx))));take=E.loc[idx].nlargest(k,name+"_rk").index;E.loc[take,name+"_flag"]=True

def metric(name,idx=None):
 d=E if idx is None else E.iloc[idx];yy=d.y.to_numpy();flag=d[name+"_flag"].to_numpy();hits=int((yy*flag).sum());nf=int(flag.sum());pos=int(yy.sum());prec=hits/nf if nf else float('nan');rec=hits/pos if pos else float('nan')
 return {"pr_auc":float(average_precision_score(yy,d[name+"_rk"])),"flagged":nf,"hits":hits,"precision_top1":prec,"recall_top1":rec,"lift_top1":prec/(pos/len(d))}
M={name:metric(name) for name in SETS}
hit_sets={name:set(E.index[(E.y.eq(1)) & E[name+"_flag"]]) for name in SETS}
hit_overlap={}
for name in ("FIN+NET4","FIN+NET7"):
 hit_overlap[name]={"common_with_FIN":len(hit_sets[name]&hit_sets["FIN"]),"new_vs_FIN":len(hit_sets[name]-hit_sets["FIN"]),"lost_vs_FIN":len(hit_sets["FIN"]-hit_sets[name])}
rng=np.random.RandomState(42);cl={c:np.asarray(i,dtype=int) for c,i in E.groupby("cik").indices.items()};ids=np.asarray(list(cl));boot={name:{k:[] for k in ("pr_auc","precision_top1","recall_top1")} for name in ("FIN+NET4","FIN+NET7")}
for _ in range(2000):
 idx=np.concatenate([cl[c] for c in rng.choice(ids,size=len(ids),replace=True)])
 if E.iloc[idx].y.sum()<5:continue
 base=metric("FIN",idx)
 for name in boot:
  z=metric(name,idx)
  for k in boot[name]:boot[name][k].append(z[k]-base[k])
for name in boot:
 for k,a in boot[name].items():
  x=np.asarray(a);boot[name][k]={"delta":M[name][k]-M["FIN"][k],"mean":float(x.mean()),"se":float(x.std(ddof=1)),"lo":float(np.percentile(x,2.5)),"hi":float(np.percentile(x,97.5)),"p_gt_zero":float((x>0).mean()),"n":len(x)}
per_year={}
for yr,g in E.groupby("year"):
    z={"n":len(g),"positives":int(g.y.sum())}
    for name in SETS:z[name]=float(roc_auc_score(g.y,g[name+"_rk"]))
    z["delta_NET4"]=z["FIN+NET4"]-z["FIN"];z["delta_NET7"]=z["FIN+NET7"]-z["FIN"];per_year[str(int(yr))]=z
mean_year={name:float(np.mean([v[name] for v in per_year.values()])) for name in SETS}
pos_weight={name:float(np.average([v[name] for v in per_year.values()],weights=[v["positives"] for v in per_year.values()])) for name in SETS}
R={"test_n":len(E),"test_pos":int(y.sum()),"prevalence":prev,"capacity_rule":"round(1% of each test year)","metrics":M,"top1_hit_overlap":hit_overlap,"per_year_auc":per_year,"equal_year_mean_auc":mean_year,"positive_count_weighted_auc":pos_weight,"paired_firm_bootstrap":boot}
assert R["test_n"]==41181 and R["test_pos"]==104 and all(v["pr_auc"]<.02 and v["precision_top1"]<.03 for v in M.values())
json.dump(R,open(f"{BASE}/results/r5_primary_screening_metrics.json","w"),indent=1,allow_nan=False);print(json.dumps(R,indent=1))
