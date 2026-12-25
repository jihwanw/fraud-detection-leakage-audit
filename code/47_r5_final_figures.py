#!/usr/bin/env python3
"""47_r5_final_figures.py — final exact-P, at-risk figures and figure-data JSON."""
import json,os,sys
import numpy as np,pandas as pd,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from r5_common import BASE,DATA,build_panel,last_admissible
plt.rcParams.update({"font.family":"serif","font.serif":["STIXGeneral"],"mathtext.fontset":"stix","font.size":10,"figure.dpi":200,"savefig.bbox":"tight"})
FIG=f"{BASE}/paper/5th_revision/manuscript/figures";RES=f"{BASE}/results";os.makedirs(FIG,exist_ok=True);FD={}
# Censoring among at-risk firm years.
m,_=build_panel();ex=pd.read_parquet(f"{DATA}/network_panel_exact_p.parquet");m=m.merge(ex[["gvkey","cik","year","P","known_overlap_at_P"]],on=["gvkey","cik","year","P"],validate="one_to_one");eligible=m.known_overlap_at_P.eq(0);pos=m[eligible&m.rev.notna()].copy();pos["lag_years"]=(pos.rev-pos.P).dt.days/365.25
years=list(range(2004,2025));series={"all":[int(((m.year==y)&eligible&m.rev.notna()).sum()) for y in years]};last={}
for L in (1,2,3):
 ok=eligible&m.rev.notna()&(m.rev<=m.P+pd.DateOffset(years=L));series[f"L{L}"]=[int(((m.year==y)&ok).sum()) for y in years];last[L]=int(last_admissible(m,L))
early_pos=pos[pos.year<=2014]
FD["censoring"]={"eligible_positives":int(len(pos)),"eligible_positives_2004_2014":int(len(early_pos)),"eligible_early_share_lag_gt":{str(L):float((early_pos.lag_years>L).mean()) for L in (1,2)},"eligible_rows_by_year":{str(y):int(((m.year==y)&eligible).sum()) for y in years},"lag_quantiles":{str(q):float(pos.lag_years.quantile(q)) for q in (.25,.5,.75,.9)},"share_lag_le":{str(L):float((pos.lag_years<=L).mean()) for L in (1,2,3,4)},"positives_by_year":{k:{str(y):v for y,v in zip(years,a)} for k,a in series.items()},"last_admissible":{str(k):v for k,v in last.items()}}
fig,ax=plt.subplots(1,2,figsize=(9.2,3.4));bins=np.arange(0,np.ceil(pos.lag_years.max())+.5,.5);ax[0].hist(pos.lag_years,bins=bins,color="0.55",edgecolor="black",linewidth=.5)
for L in (1,2,3):ax[0].axvline(L,color="black",ls=":",lw=.8);ax[0].text(L+.05,ax[0].get_ylim()[1]*(.92-.08*(L-1)),f"{100*FD['censoring']['share_lag_le'][str(L)]:.0f}% ≤ {L} y",fontsize=8)
ax[0].set(xlabel="Years from prediction date to first revelation",ylabel="Positive firm years",title="(a) Revelation lag")
styles={"all":("black","-","o"),"L1":("0.6","--","s"),"L2":("0.4","-.","^"),"L3":("0.2",":","D")}
for k,a in series.items():c,ls,mk=styles[k];ax[1].plot(years,a,color=c,ls=ls,marker=mk,ms=3.5,lw=1,label="all observed" if k=="all" else f"lag ≤ {k[1]} y")
for L in (1,2,3):xa=last[L]+.5;ax[1].axvline(xa,color=".5",lw=.6);ax[1].text(xa-.15,ax[1].get_ylim()[1]*(.62+.1*L),f"last year, L = {L}",rotation=90,fontsize=6.5,ha="right",va="top",color=".3")
ax[1].set_xticks(range(2004,2025,4));ax[1].set(xlabel="Fiscal year",ylabel="Positive firm years",title="(b) Positives per year under a common lag");ax[1].legend(fontsize=8,frameon=False);plt.tight_layout();plt.savefig(f"{FIG}/fig_r5_censoring.pdf");plt.close()
# Leakage figure.
L=json.load(open(f"{RES}/r5_leakage_mechanisms.json"));C=L["C_neighbour_timing_and_own_flag"]
A=[("Temporal\nreference",L["L0_honest"]["roc"],".85"),("Training labels\nfrom complete database",L["L1_train_labels_complete_db"]["roc"],".6"),("Industry rate,\ntraining years",L["B0_sic2_rate_train_only"]["roc"],".6"),("Industry rate,\ncomplete database",L["B1_sic2_rate_complete_db_all_years"]["roc"],".3"),("Neighbour exposure,\nno timing rule",C["neighbour_all"]["roc"],".6"),("Own-firm\ncomplete-database flag",C["own_flag_with_leak_free_neighbours"]["roc"],".15")]
B=[("Firm-grouped\n5-fold CV",L["L3g_firm_grouped_5fold_cv"]["roc_mean"],".85"),("Random firm-year\n5-fold CV",L["L3_random_firm_year_5fold_cv"]["roc_mean"],".3"),("SMOTE before\nrandom 5-fold CV",L["L4_smote_before_random_5fold_cv"]["roc_mean"],".15")]
FD["ladder"]={"panel_a":{x.replace("\n"," "):v for x,v,_ in A},"panel_a_pos":L["L0_honest"]["pos"],"panel_b":{x.replace("\n"," "):v for x,v,_ in B},"panel_b_pos":L["L3_random_firm_year_5fold_cv"]["pos"]}
fig,ax=plt.subplots(1,2,figsize=(10,3.6),gridspec_kw={"width_ratios":[6,3]})
for k,(pan,title) in enumerate(((A,f"(a) Temporal split, test 2018–2020 ({L['L0_honest']['pos']} positives)"),(B,f"(b) Pooled 2004–2023 ({L['L3_random_firm_year_5fold_cv']['pos']} original positives)"))):
 ax[k].axhline(pan[0][1],color="black",ls=":",lw=.8);ax[k].bar(range(len(pan)),[v for _,v,_ in pan],color=[c for _,_,c in pan],edgecolor="black",linewidth=.5)
 for i,(_,v,_) in enumerate(pan):ax[k].text(i,v+.012,"> 0.999" if v>.9995 else f"{v:.3f}",ha="center",fontsize=8,bbox=dict(facecolor="white",edgecolor="none",pad=.6))
 ax[k].set_xticks(range(len(pan)));ax[k].set_xticklabels([x for x,_,_ in pan],fontsize=7.5);ax[k].set_ylim(.5,1.07);ax[k].set_title(title,fontsize=9.5)
ax[0].set_ylabel("ROC-AUC");plt.tight_layout();plt.savefig(f"{FIG}/fig_r5_ladder.pdf");plt.close()
# Final specification curve.
S=json.load(open(f"{RES}/r5_spec_curve_exact.json"));labels={"V0_w3_unweighted":"Event look-back $w=3$","V0_w3_weighted":"Event look-back $w=3$, weighted","V0_w4_unweighted":"Primary (exact-P, at risk)","V0_w4_weighted":"Event look-back $w=4$, weighted","V0_w5_unweighted":"Event look-back $w=5$","V0_w5_weighted":"Event look-back $w=5$, weighted","V1_drop5plus_w4_unweighted":"Drop names at 5+ firms","V2_middlereq_w4_unweighted":"Require middle name","train_median":"Train-median imputation","train_median_plus_indicators":"Median + missing indicators","complete_cases":"Complete cases","hgb_balanced":"Gradient boosting","logit_class_weighted":"Logistic regression","lag_1":"Maximum detection lag 1 y","lag_2":"Maximum detection lag 2 y","lag_4":"Maximum detection lag 4 y","full_exact":"Retain already-revealed periods","annual_graph":"Descriptive annual graph","first_reported":"Hybrid first-reported replacement","industry":"NET4 over FIN + one-digit SIC"}
cat={"V0_w4_unweighted":"Primary specification","full_exact":"Information-rule violation","annual_graph":"Information-rule violation","lag_1":"Horizon/sample change","lag_2":"Horizon/sample change","lag_4":"Horizon/sample change","complete_cases":"Horizon/sample change"}
rows=[]
for g in ("network","missing","learner"):
 for k,v in S[g].items():rows.append({"label":labels[k],"category":cat.get(k,"Measurement/model alternative"),**v["net4_vs_fin"]})
for k,v in S["additional"].items():rows.append({"label":labels[k],"category":cat.get(k,"Measurement/model alternative"),**v.get("net4_vs_fin",v.get("net4_vs_base"))})
FD["spec_curve"]=rows;order=sorted(range(len(rows)),key=lambda i:rows[i]["delta"]);fig,ax=plt.subplots(figsize=(6.5,.28*len(rows)+1.15))
style={"Primary specification":("D","black"),"Measurement/model alternative":("o","black"),"Horizon/sample change":("s","0.35"),"Information-rule violation":("x","black")}
for yy,i in enumerate(order):
 z=rows[i];mk,col=style[z["category"]];mk="D" if z["label"].startswith("Primary") else mk
 ax.errorbar(100*z["delta"],yy,xerr=[[100*(z["delta"]-z["lo"])],[100*(z["hi"]-z["delta"])]],fmt=mk,color=col,ms=4,elinewidth=.8,capsize=2)
from matplotlib.lines import Line2D
handles=[Line2D([0],[0],marker="D",color="black",ls="",label="Primary specification"),Line2D([0],[0],marker="o",color="black",ls="",label="Measurement/model alternative"),Line2D([0],[0],marker="s",color="0.35",ls="",label="Horizon/sample change"),Line2D([0],[0],marker="x",color="black",ls="",label="Information-rule violation")]
ax.axvline(0,color=".4",lw=.8);ax.set_yticks(range(len(rows)));ax.set_yticklabels([rows[i]["label"] for i in order],fontsize=8);ax.set_xlabel("Network increment, ROC-AUC points (nominal 95% interval)");ax.legend(handles=handles,fontsize=7,frameon=False,loc="lower right");plt.tight_layout();plt.savefig(f"{FIG}/fig_r5_speccurve.pdf");plt.close()
json.dump(FD,open(f"{RES}/r5_figure_data.json","w"),indent=1,allow_nan=False);print(json.dumps({"censoring_pos":len(pos),"specifications":len(rows)},indent=1))
