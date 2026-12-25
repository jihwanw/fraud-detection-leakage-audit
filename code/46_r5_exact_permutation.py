#!/usr/bin/env python3
"""46_r5_exact_permutation.py — 100-permutation null for final exact-P, at-risk NET4 increment.

NET4 is shuffled jointly among firms within each exact (year, P) snapshot, preserving every snapshot's feature
distribution. For each permutation, FIN is held at its fitted ten-seed ensemble and FIN+permuted-NET4 is refitted
for seeds 0-9. Output: results/r5_exact_permutation.json.
"""
import json, os, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from r5_common import BASE, DATA, NET4, annual, auc, build_panel, ensemble

m,FEAT=build_panel();ex=pd.read_parquet(f"{DATA}/network_panel_exact_p.parquet")
m=m.merge(ex[["gvkey","cik","year","P","degree_exact","pagerank_exact","fraud_neighbor_cnt_exact","fraud_neighbor_ratio_exact","known_overlap_at_P"]],on=["gvkey","cik","year","P"],validate="one_to_one")
for a,b in zip(NET4,["degree_exact","pagerank_exact","fraud_neighbor_cnt_exact","fraud_neighbor_ratio_exact"]):m[a]=m[b]
m=m.sort_values(["year","cik","gvkey"],kind="mergesort").reset_index(drop=True);risk=m.known_overlap_at_P.eq(0)
finframes=Parallel(n_jobs=10)(delayed(annual)(m,{"FIN":FEAT},s,3,risk,None,True) for s in range(10));EF=ensemble(finframes,["FIN"])
# Observed exact NET4 ensemble.
obsframes=Parallel(n_jobs=10)(delayed(annual)(m,{"NET":FEAT+NET4},s,3,risk,None,True) for s in range(10));EO=ensemble(obsframes,["NET"]);EO["FIN_rk"]=EF.FIN_rk.values;observed=auc(EO,"NET")-auc(EO,"FIN")
seeds=np.random.RandomState(20261224).randint(0,2**31-1,size=100)
groups=list(m.groupby(["year","P"],sort=False).indices.values())

def one(ps):
 r=np.random.RandomState(int(ps));mp=m.copy();A=mp[NET4].to_numpy().copy()
 for idx in groups:A[idx]=A[r.permutation(idx)]
 mp[NET4]=A
 fr=[annual(mp,{"NET":FEAT+NET4},s,3,risk,None,True) for s in range(10)];EN=ensemble(fr,["NET"]);EN["FIN_rk"]=EF.FIN_rk.values
 return auc(EN,"NET")-auc(EN,"FIN"),int(sum(x.NET_refit.groupby(x.year).first().sum() for x in fr))
out=Parallel(n_jobs=10,verbose=10)(delayed(one)(s) for s in seeds);null=np.array([x[0] for x in out])
R={"n_perm":100,"observed":observed,"null_mean":float(null.mean()),"null_sd":float(null.std(ddof=1)),"null_p95":float(np.percentile(null,95)),
   "p_one_sided":float((1+(null>=observed).sum())/101),"refits":int(sum(x[1] for x in out)),"fits_total":9000,"null":null.tolist(),
   "shuffle_cells":"exact (year, prediction date P)"}
json.dump(R,open(f"{BASE}/results/r5_exact_permutation.json","w"),indent=1,allow_nan=False);print(json.dumps({k:v for k,v in R.items() if k!="null"},indent=1))
