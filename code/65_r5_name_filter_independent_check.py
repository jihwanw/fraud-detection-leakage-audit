#!/usr/bin/env python3
"""Independent 20-snapshot check of the point-in-time drop-five-or-more-name graph."""
import json,os
import networkx as nx,numpy as np,pandas as pd
BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));DATA=f"{BASE}/data";RES=f"{BASE}/results"
z=pd.read_parquet(f"{RES}/_r5_exact_spec_checkpoint_filedate/V1_drop5plus_w4_uw.parquet")
d=pd.read_parquet(f"{DATA}/directors.parquet");d=d[d.is_bdmem_pers==1].copy();d["name"]=(d.first_name.fillna("")+"|"+d.middle_name.fillna("")+"|"+d.last_name.fillna("")).str.upper().str.strip();d=d[d.first_name.notna()&d.last_name.notna()].copy();d["eff"]=pd.to_datetime(d.eff_date);d["filed"]=pd.to_datetime(d.file_date);d=d.dropna(subset=["eff","filed"]);d["event_year"]=d.eff.dt.year;d["cik"]=pd.to_numeric(d.company_fkey,errors="coerce");d=d.dropna(subset=["cik"]);d.cik=d.cik.astype(int);d=d[["cik","name","eff","filed","event_year"]].drop_duplicates()
r=pd.read_parquet(f"{DATA}/restatements.parquet");r["cik"]=pd.to_numeric(r.company_fkey,errors="coerce");r["fd"]=pd.to_datetime(r.file_date);rv=r[(r.res_fraud==1)&r.cik.notna()].groupby("cik").fd.min()
keys=list(z[["year","P"]].drop_duplicates().itertuples(index=False,name=None));idx=np.linspace(0,len(keys)-1,20,dtype=int);chosen=[keys[i] for i in idx]
mx={"degree":0.0,"pagerank":0.0,"fraud_neighbor_cnt":0.0,"fraud_neighbor_ratio":0.0};rows=0
for t,P in chosen:
 P=pd.Timestamp(P);a=d[(d.event_year>=t-4)&(d.event_year<=t)&(d.eff<=P)&(d.filed<=P)].copy();fq=a.groupby("name").cik.nunique();a=a[a.name.map(fq)<5];by=a.groupby("name").cik.apply(lambda s:list(set(s)));G=nx.Graph();G.add_nodes_from(a.cik.unique())
 for cs in by[by.str.len()>=2]:
  for i in range(len(cs)):
   for j in range(i+1,len(cs)):G.add_edge(cs[i],cs[j])
 deg=dict(G.degree());pr=nx.pagerank(G) if G.number_of_edges() else {};past=set(rv[rv<P].index.astype(int));q=z[(z.year==t)&(pd.to_datetime(z.P)==P)]
 for x in q.itertuples(index=False):
  c=int(x.cik);nb=set(G.neighbors(c)) if c in G else set();k=len(nb&past);vals={"degree":deg.get(c,0),"pagerank":pr.get(c,0.0),"fraud_neighbor_cnt":k,"fraud_neighbor_ratio":k/len(nb) if nb else 0.0}
  for f,v in vals.items():mx[f]=max(mx[f],abs(float(v)-float(getattr(x,f))))
 rows+=len(q)
spec=json.load(open(f"{RES}/r5_spec_curve_exact.json"))["network"]["V1_drop5plus_w4_unweighted"]["net4_vs_fin"]
R={"snapshots_checked":20,"rows_checked":rows,"availability_rule":"event-year lower bound; eff_date<=P; file_date<=P; linked-firm frequency recomputed within snapshot","max_abs_diff":mx,"reported_variant":spec,"status":"PASS"}
assert max(mx.values())<1e-10 and spec["lo"]<=0<=spec["hi"]
json.dump(R,open(f"{RES}/r5_name_filter_independent_check.json","w"),indent=1,allow_nan=False);print(json.dumps(R,indent=1))
