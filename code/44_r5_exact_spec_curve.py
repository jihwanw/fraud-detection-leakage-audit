#!/usr/bin/env python3
"""44_r5_exact_spec_curve.py — final specification curve on the exact-P, at-risk design.

Common primary sample excludes firm years with an overlapping fraud-flagged period already filed by P.
Network variants rebuild each graph at exact P (eff_date <= P; filing date < P), preserving the calendar-year
lower bound t-w. Missingness and learner variants use exact-P NET4. Additional rows cover L=1/2/4,
first-reported items, one-digit SIC, the full (not at-risk) exact sample, and the canonical-order annual graph.
Output: results/r5_spec_curve_exact.json.
"""
import json, os, sys
import numpy as np, pandas as pd, networkx as nx
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_common import BASE, DATA, NET4, RAW, annual, auc, boot_delta, build_panel, ensemble

SEEDS=list(range(10)); NJ=10; OUT=f"{BASE}/results/r5_spec_curve_exact.json"; CK=f"{BASE}/results/_r5_exact_spec_checkpoint_filedate"
os.makedirs(CK,exist_ok=True)
EX4=["degree_exact","pagerank_exact","fraud_neighbor_cnt_exact","fraud_neighbor_ratio_exact"]


def attach(m):
 ex=pd.read_parquet(f"{DATA}/network_panel_exact_p.parquet")
 j=m.merge(ex[["gvkey","cik","year","P"]+EX4+["known_overlap_at_P"]],on=["gvkey","cik","year","P"],how="left",validate="one_to_one")
 for a,b in zip(NET4,EX4): j[a]=j[b]
 return j.sort_values(["year","cik","gvkey"],kind="mergesort").reset_index(drop=True)


def ens_run(m,sets,mask=None,L=3,maker=None,seeds=SEEDS,tf=None):
 fr=Parallel(n_jobs=NJ)(delayed(annual)(m,sets,s,L,mask,tf,True,maker) for s in seeds)
 E=ensemble(fr,list(sets)); return E,fr

m,FEAT=build_panel();m=attach(m);risk=m.known_overlap_at_P.eq(0)
R={"design":"exact prediction-date network; exclude already revealed overlapping fraud periods","common_rows":int(risk.sum()),"network":{},"missing":{},"learner":{},"additional":{}}
# Primary FIN ranks once.
fin_frames=Parallel(n_jobs=NJ)(delayed(annual)(m,{"FIN":FEAT},s,3,risk,None,True) for s in SEEDS); EF=ensemble(fin_frames,["FIN"])

# Exact-date graph variants.
d0=pd.read_parquet(f"{DATA}/directors.parquet");d0=d0[d0.is_bdmem_pers==1].copy()
d0["name"]=(d0.first_name.fillna("")+"|"+d0.middle_name.fillna("")+"|"+d0.last_name.fillna("")).str.upper().str.strip()
d0=d0[d0.first_name.notna()&d0.last_name.notna()].copy();d0["eff"]=pd.to_datetime(d0.eff_date);d0["filed"]=pd.to_datetime(d0.file_date);d0=d0.dropna(subset=["eff","filed"]);d0["event_year"]=d0.eff.dt.year
d0["cik"]=pd.to_numeric(d0.company_fkey,errors="coerce");d0=d0.dropna(subset=["eff","cik"]);d0["cik"]=d0.cik.astype(int)
d0=d0[["cik","name","eff","filed","event_year","middle_name"]].drop_duplicates();freq=d0.groupby("name").cik.nunique()
DIRS={"V0":d0,"V1_drop5plus":d0,"V2_middlereq":d0[d0.middle_name.notna()&(d0.middle_name.str.strip()!="")]}
res=pd.read_parquet(f"{DATA}/restatements.parquet");res["cik"]=pd.to_numeric(res.company_fkey,errors="coerce");res["fd"]=pd.to_datetime(res.file_date)
rv=res[(res.res_fraud==1)&res.cik.notna()].groupby("cik").fd.min()
target={(int(t),pd.Timestamp(P)):g[["gvkey","cik","year","P"]] for (t,P),g in m.groupby(["year","P"],sort=False)}


def build_variant(dkey,w,weighted):
 path=f"{CK}/{dkey}_w{w}_{'wt' if weighted else 'uw'}.parquet"
 if os.path.exists(path): return pd.read_parquet(path)
 d=DIRS[dkey]
 def snap(t,P):
  a=d[(d.event_year>=t-w)&(d.event_year<=t)&(d.eff<=P)&(d.filed<=P)]
  if dkey=="V1_drop5plus":
   # Point-in-time homonym diagnostic: count linked firms only among events available in this snapshot.
   fq=a.groupby("name").cik.nunique();a=a[a.name.map(fq)<5]
  by=a.groupby("name").cik.apply(lambda s:list(set(s)))
  G=nx.Graph();G.add_nodes_from(a.cik.unique())
  for cs in by[by.str.len()>=2]:
   for i in range(len(cs)):
    for j in range(i+1,len(cs)):
     if weighted and G.has_edge(cs[i],cs[j]):G[cs[i]][cs[j]]["weight"]+=1
     else:G.add_edge(cs[i],cs[j],weight=1)
  deg=dict(G.degree(weight="weight" if weighted else None));pr=nx.pagerank(G,weight="weight" if weighted else None) if G.number_of_edges() else {};past=set(rv[rv<P].index.astype(int));rows=[]
  for r in target[(t,P)].itertuples(index=False):
   c=int(r.cik);nb=set(G.neighbors(c)) if c in G else set();k=len(nb&past)
   rows.append((r.gvkey,c,t,P,deg.get(c,0),pr.get(c,0.0),k,k/len(nb) if nb else 0.0,int(c in G)))
  return rows
 rows=[]
 for t,P in target: rows.extend(snap(t,P))
 z=pd.DataFrame(rows,columns=["gvkey","cik","year","P"]+NET4+["node"]);z.to_parquet(path,index=False);return z

specs=[("V0",w,wt) for w in (3,4,5) for wt in (False,True)]+[("V1_drop5plus",4,False),("V2_middlereq",4,False)]
for dk,w,wt in specs:
 tag=f"{dk}_w{w}_{'weighted' if wt else 'unweighted'}";z=build_variant(dk,w,wt);j=m[["gvkey","cik","year","P"]].merge(z,on=["gvkey","cik","year","P"],validate="one_to_one")
 cols=[]
 for c in NET4:
  cc=f"{c}__{tag}";m[cc]=j[c].values;cols.append(cc)
 fr=Parallel(n_jobs=NJ)(delayed(annual)(m,{"NET":FEAT+cols},s,3,risk,None,True) for s in SEEDS);EN=ensemble(fr,["NET"]);EN["FIN_rk"]=EF.FIN_rk.values
 R["network"][tag]={"node_coverage":float(z.node.mean()),"auc_fin":auc(EF,"FIN"),"auc_net":auc(EN,"NET"),"net4_vs_fin":boot_delta(EN,"NET","FIN")};print(tag,R["network"][tag]["net4_vs_fin"]["delta"],flush=True)

# Missing-data variants.
f=pd.read_parquet(f"{DATA}/funda_bao.parquet");f["cik"]=pd.to_numeric(f.cik,errors="coerce");f=f.dropna(subset=["cik"]).sort_values(["gvkey","fyear"]).drop_duplicates(["gvkey","fyear"],keep="last");miss=f[RAW].isna();f[RAW]=f[RAW].astype(float)
for c in RAW:
 if c not in ("at","prcc_f","csho"):f[c]=f[c]/f["at"]
f["log_at"]=np.log1p(f["at"]);f["year"]=f.fyear.astype(int);f=f.replace([np.inf,-np.inf],np.nan)
for c in RAW:f["miss_"+c]=miss[c].astype(int).values
nf=m[["gvkey","year"]].merge(f[["gvkey","year"]+FEAT+["miss_"+c for c in RAW]],on=["gvkey","year"],validate="one_to_one");N=["nan_"+c for c in FEAT];MI=["miss_"+c for c in RAW]
for c,nn in zip(FEAT,N):m[nn]=nf[c].values
for c in MI:m[c]=nf[c].fillna(1).astype(int).values

def medtf(tr,te,t,y):
 med=tr[N].median();tr=tr.copy();te=te.copy();tr[N]=tr[N].fillna(med).fillna(0);te[N]=te[N].fillna(med).fillna(0);return tr,te
cc=risk&m[N].notna().all(axis=1)
for tag,sets,mask,tf in [("train_median",{"FIN":N,"NET":N+NET4},risk,medtf),("train_median_plus_indicators",{"FIN":N+MI,"NET":N+MI+NET4},risk,medtf),("complete_cases",{"FIN":N,"NET":N+NET4},cc,None)]:
 E,_=ens_run(m,sets,mask,3,None,SEEDS,tf);R["missing"][tag]={"rows":int(mask.sum()),"test_pos":int(E.y.sum()),"auc_fin":auc(E,"FIN"),"auc_net":auc(E,"NET"),"net4_vs_fin":boot_delta(E,"NET","FIN")}

# Learners.
for tag,maker,seeds in [("hgb_balanced",lambda s:HistGradientBoostingClassifier(random_state=s,class_weight="balanced"),SEEDS),("logit_class_weighted",lambda s:make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,class_weight="balanced")),[0])]:
 E,_=ens_run(m,{"FIN":FEAT,"NET":FEAT+NET4},risk,3,maker,seeds);R["learner"][tag]={"n_seeds":len(seeds),"auc_fin":auc(E,"FIN"),"auc_net":auc(E,"NET"),"net4_vs_fin":boot_delta(E,"NET","FIN")}

# Detection lags on exact at-risk panel.
for L in (1,2,4):
 E,_=ens_run(m,{"FIN":FEAT,"NET":FEAT+NET4},risk,L);R["additional"][f"lag_{L}"]={"test_years":[int(E.year.min()),int(E.year.max())],"test_n":int(len(E)),"test_pos":int(E.y.sum()),"auc_fin":auc(E,"FIN"),"auc_net":auc(E,"NET"),"net4_vs_fin":boot_delta(E,"NET","FIN")}
# Full exact sample and canonical annual graph.
Efull,_=ens_run(m,{"FIN":FEAT,"NET":FEAT+NET4},None,3);R["additional"]["full_exact"]={"test_n":int(len(Efull)),"test_pos":int(Efull.y.sum()),"auc_fin":auc(Efull,"FIN"),"auc_net":auc(Efull,"NET"),"net4_vs_fin":boot_delta(Efull,"NET","FIN")}
ma=m.copy();ann=pd.read_parquet(f"{DATA}/network_panel_ext.parquet");ann["cik"]=pd.to_numeric(ann.company_fkey,errors="coerce");ma=ma.drop(columns=NET4).merge(ann[["cik","year"]+NET4],on=["cik","year"],how="left",validate="many_to_one").sort_values(["year","cik","gvkey"],kind="mergesort").reset_index(drop=True)
Eann,_=ens_run(ma,{"FIN":FEAT,"NET":FEAT+NET4},risk,3);R["additional"]["annual_graph"]={"test_n":int(len(Eann)),"test_pos":int(Eann.y.sum()),"auc_fin":auc(Eann,"FIN"),"auc_net":auc(Eann,"NET"),"net4_vs_fin":boot_delta(Eann,"NET","FIN")}
# First reported, exact, at risk.
frd=pd.read_parquet(f"{DATA}/fin_first_reported.parquet");acc=json.load(open(f"{BASE}/results/r5_first_reported.json"))["accepted_items"];ov=frd[["gvkey","fyear"]+[c+"_fr" for c in acc]].copy();ov.loc[ov.at_fr<=0,"at_fr"]=np.nan
mfr,Ffr=build_panel(fin_override=ov);mfr=attach(mfr);riskfr=mfr.known_overlap_at_P.eq(0);Efr,_=ens_run(mfr,{"FIN":Ffr,"NET":Ffr+NET4},riskfr,3);R["additional"]["first_reported"]={"test_n":int(len(Efr)),"test_pos":int(Efr.y.sum()),"auc_fin":auc(Efr,"FIN"),"auc_net":auc(Efr,"NET"),"net4_vs_fin":boot_delta(Efr,"NET","FIN")}
# One-digit SIC baseline, exact and at risk.
sic=pd.read_parquet(f"{DATA}/sic.parquet");sic["sic1"]=(pd.to_numeric(sic.sic,errors="coerce")//1000).fillna(-1).astype(int);mi=m.merge(sic[["gvkey","sic1"]],on="gvkey",how="left",validate="many_to_one");mi.sic1=mi.sic1.fillna(-1).astype(int);ds=[]
for k in sorted(mi.sic1.unique()):c=f"sic1_{k}";mi[c]=(mi.sic1==k).astype(int);ds.append(c)
Ei,_=ens_run(mi,{"FIN+SIC1":FEAT+ds,"FIN+SIC1+NET4":FEAT+ds+NET4},risk,3);R["additional"]["industry"]={"test_n":int(len(Ei)),"test_pos":int(Ei.y.sum()),"auc_base":auc(Ei,"FIN+SIC1"),"auc_net":auc(Ei,"FIN+SIC1+NET4"),"net4_vs_base":boot_delta(Ei,"FIN+SIC1+NET4","FIN+SIC1")}

allrows=[]
for g in ("network","missing","learner"):
 for k,v in R[g].items():allrows.append((g,k,v["net4_vs_fin"]))
for k,v in R["additional"].items():allrows.append(("additional",k,v.get("net4_vs_fin",v.get("net4_vs_base"))))
R["summary"]={"n_specs":len(allrows),"min_delta":min(x[2]["delta"] for x in allrows),"max_delta":max(x[2]["delta"] for x in allrows),"n_positive":sum(x[2]["delta"]>0 for x in allrows),"n_ci_positive":sum(x[2]["lo"]>0 for x in allrows),"n_ci_negative":sum(x[2]["hi"]<0 for x in allrows)}
assert -0.03<=R["additional"]["full_exact"]["net4_vs_fin"]["delta"]<=0.03
json.dump(R,open(OUT,"w"),indent=1,allow_nan=False);print(json.dumps(R["summary"],indent=1))
