#!/usr/bin/env python3
"""26_r5_leakage_mechanisms.py — R5 (Reviewer 3, item 0c): test, in ONE implementation, the
evaluation-design mechanisms the manuscript attributes to prior work.

Same panel, features, learner (RUSBoost, seed 42) and label construction as 25_r5_prospective_design.py.
Honest reference L0: fixed split, train 2004-2017 with labels known at the cutoff and common lag L=3,
test 2018..last year admissible under L=3, FIN+NET4.
Cumulative label/split ladder:
  L1 training labels from the complete database (no cutoff, no lag); test as L0
  L2 complete-database labels in train and test, test 2018-2023
  L3g firm-grouped 5-fold CV over 2004-2023 with L2 labels
  L3 random firm-year 5-fold CV over 2004-2023 with L2 labels
  L4 SMOTE on the pooled data before the random 5-fold CV
Branches from L0:
  B0/B1 SIC2 fraud-rate feature from training rows only (B0) vs from the complete database (B1)
  B2 balanced (1:1 undersampled) test set: threshold metrics and ROC vs intact test set
  C  neighbour-exposure timing (f < t+h, h=1,2,3, no restriction) and the own-firm complete-database flag,
     recomputed on the main panel; two-route check that the rebuilt leak-free ratio equals the panel feature.
Output: results/r5_leakage_mechanisms.json
"""
import json
import os
import numpy as np
import pandas as pd
import networkx as nx
from joblib import Parallel, delayed
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from imblearn.ensemble import RUSBoostClassifier
from imblearn.over_sampling import SMOTE

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "results", "r5_leakage_mechanisms.json")
EXTRACT_BOUND = pd.Timestamp("2024-12-31")
P_DAYS, L = 90, 3
RAW = ["act", "ap", "at", "ceq", "che", "cogs", "csho", "dlc", "dltis", "dltt",
       "dp", "ib", "invt", "ivao", "ivst", "lct", "lt", "ni", "ppegt", "pstk",
       "re", "rect", "sale", "sstk", "txp", "txt", "xint", "prcc_f"]
NET4 = ["degree", "pagerank", "fraud_neighbor_cnt", "fraud_neighbor_ratio"]

# ---------- panel (as 25) ----------
res = pd.read_parquet(f"{DATA}/restatements.parquet")
res["cik"] = pd.to_numeric(res.company_fkey, errors="coerce")
res = res.dropna(subset=["cik", "res_begin_date", "res_end_date"])
res["fdate"] = pd.to_datetime(res.file_date)
res["bdate"] = pd.to_datetime(res.res_begin_date)
res["edate"] = pd.to_datetime(res.res_end_date)
fr = res[res.res_fraud == 1]
sp = {}
for r in fr.itertuples():
    sp.setdefault(r.cik, []).append((r.bdate, r.edate, r.fdate))

f = pd.read_parquet(f"{DATA}/funda_bao.parquet")
f["cik"] = pd.to_numeric(f.cik, errors="coerce")
f = f.dropna(subset=["cik"]).sort_values(["gvkey", "fyear"]).drop_duplicates(["gvkey", "fyear"], keep="last")
f[RAW] = f[RAW].astype("float64").fillna(0.0)
for c in RAW:
    if c not in ("at", "prcc_f", "csho"):
        f[c] = f[c] / f["at"]
f["log_at"] = np.log1p(f["at"])
FEAT = [c for c in RAW if c != "at"] + ["log_at"]
f["year"] = f.fyear.astype(int)
f["datadate"] = pd.to_datetime(f.datadate)
net = pd.read_parquet(f"{DATA}/network_panel_ext.parquet")
net["cik"] = pd.to_numeric(net.company_fkey, errors="coerce")
net = net.dropna(subset=["cik"])
m = f[["gvkey", "cik", "year", "datadate"] + FEAT].merge(net[["cik", "year", "company_fkey"] + NET4],
                                                          on=["cik", "year"], how="inner")
m = m.replace([np.inf, -np.inf], 0.0)
m = m.sort_values(["year", "cik", "gvkey"], kind="mergesort").reset_index(drop=True)  # canonical estimator order
assert len(m) == 95311


def first_reveal(c, D, P):
    best = pd.NaT
    start = D - pd.DateOffset(years=1)
    for bd, ed, fd in sp.get(c, ()):
        if bd <= D and ed > start and fd > P and (pd.isna(best) or fd < best):
            best = fd
    return best


m["P"] = m.datadate + pd.Timedelta(days=P_DAYS)
m["rev"] = [first_reveal(c, D, P) for c, D, P in zip(m.cik, m.datadate, m.P)]
# Primary leakage mechanisms use the exact prediction-date network information set.
ex = pd.read_parquet(f"{DATA}/network_panel_exact_p.parquet")
m = m.merge(ex[["gvkey", "cik", "year", "P", "degree_exact", "pagerank_exact",
                "fraud_neighbor_cnt_exact", "fraud_neighbor_ratio_exact"]],
            on=["gvkey", "cik", "year", "P"], how="left", validate="one_to_one")
for old, new in zip(NET4, ["degree_exact", "pagerank_exact", "fraud_neighbor_cnt_exact", "fraud_neighbor_ratio_exact"]):
    m[old] = m[new]
m = m.sort_values(["year", "cik", "gvkey"], kind="mergesort").reset_index(drop=True)
assert m[NET4].notna().all().all()
m["y_full"] = m.rev.notna().astype(int)


def y_bounded(df, bound=None, lag=L):
    ok = df.rev.notna()
    if bound is not None:
        ok &= df.rev <= bound
    if lag is not None:
        ok &= df.rev <= df.P + pd.DateOffset(years=lag)
    return ok.astype(int).values


last3 = max(y for y in range(2012, 2025) if m.loc[m.year == y, "P"].max() + pd.DateOffset(years=L) <= EXTRACT_BOUND)
tr = m[(m.year >= 2004) & (m.year <= 2017)]
te = m[(m.year >= 2018) & (m.year <= last3)]
C18 = m[m.year == 2018].P.min()


def rus():
    return RUSBoostClassifier(estimator=DecisionTreeClassifier(min_samples_leaf=5),
                              n_estimators=300, learning_rate=0.1, random_state=42)


def score(Xtr, ytr, Xte):
    mdl = rus().fit(Xtr, ytr)
    return mdl.predict_proba(Xte)[:, 1]


def metr(y, s):
    return {"roc": float(roc_auc_score(y, s)), "pr": float(average_precision_score(y, s)),
            "n": int(len(y)), "pos": int(np.sum(y))}


COLS = FEAT + NET4
def ckpt(tag):
    print(tag, flush=True)
    with open(OUT + ".partial", "w") as fh_:
        json.dump(R, fh_, indent=1, allow_nan=False)


R = {"reference": "L0 honest: train 2004-2017 labels known at cutoff + lag 3; test 2018-%d lag 3" % last3}
ytr0, yte0 = y_bounded(tr, bound=C18), y_bounded(te)
s0 = score(tr[COLS], ytr0, te[COLS])
R["L0_honest"] = metr(yte0, s0)
R["L0_honest"]["FIN_only"] = metr(yte0, score(tr[FEAT], ytr0, te[FEAT]))
ckpt("L0 done")
R["L1_train_labels_complete_db"] = metr(yte0, score(tr[COLS], tr.y_full.values, te[COLS]))
te23 = m[(m.year >= 2018) & (m.year <= 2023)]
R["L2_complete_db_labels_train_test_2018_2023"] = metr(te23.y_full.values,
                                                      score(tr[COLS], tr.y_full.values, te23[COLS]))
pool = m[(m.year >= 2004) & (m.year <= 2023)].reset_index(drop=True)
Xp, yp = pool[COLS].values, pool.y_full.values


def _fold(X, y, a, b):
    s = score(X[a], y[a], X[b])
    return roc_auc_score(y[b], s), average_precision_score(y[b], s)


def cv(splitter, X, y, groups=None):
    res_ = Parallel(n_jobs=5)(delayed(_fold)(X, y, a, b) for a, b in splitter.split(X, y, groups))
    aucs, prs = [r_[0] for r_ in res_], [r_[1] for r_ in res_]
    return {"roc_mean": float(np.mean(aucs)), "roc_folds": [float(x) for x in aucs],
            "pr_mean": float(np.mean(prs)), "n": int(len(y)), "pos": int(y.sum())}


ckpt("L2 done")
R["L3g_firm_grouped_5fold_cv"] = cv(GroupKFold(n_splits=5), Xp, yp, pool.cik.values)
ckpt("L3g done")
R["L3_random_firm_year_5fold_cv"] = cv(StratifiedKFold(5, shuffle=True, random_state=42), Xp, yp)
ckpt("L3 done")
Xs, ys = SMOTE(random_state=42).fit_resample(Xp, yp)
R["L4_smote_before_random_5fold_cv"] = cv(StratifiedKFold(5, shuffle=True, random_state=42), Xs, ys)
R["L4_smote_before_random_5fold_cv"]["synthetic_positives"] = int(ys.sum() - yp.sum())
print({k: v.get("roc", v.get("roc_mean")) for k, v in R.items() if isinstance(v, dict)}, flush=True)

ckpt("L4 done")
# ---------- B0/B1 SIC2 target encoding ----------
sic = pd.read_parquet(f"{DATA}/sic.parquet")
sic["sic2"] = pd.to_numeric(sic.sic, errors="coerce") // 100
m2 = m.merge(sic[["gvkey", "sic2"]], on="gvkey", how="left")
assert len(m2) == len(m)
m2["sic2"] = m2.sic2.fillna(-1)
trb, teb = m2.loc[tr.index], m2.loc[te.index]
rate_tr = pd.Series(ytr0, index=trb.index).groupby(trb.sic2).mean()
rate_all = m2.groupby("sic2").y_full.mean()
for tag, rate in (("B0_sic2_rate_train_only", rate_tr), ("B1_sic2_rate_complete_db_all_years", rate_all)):
    gm = float(rate.mean())
    a = trb.sic2.map(rate).fillna(gm).values[:, None]
    b = teb.sic2.map(rate).fillna(gm).values[:, None]
    R[tag] = metr(yte0, score(np.hstack([trb[COLS].values, a]), ytr0, np.hstack([teb[COLS].values, b])))

# ---------- B2 balanced test set ----------
rng = np.random.RandomState(42)
pred = (s0 >= 0.5).astype(int)
intact = {"roc": float(roc_auc_score(yte0, s0)), "accuracy": float(accuracy_score(yte0, pred)),
          "precision": float(precision_score(yte0, pred, zero_division=0)),
          "recall": float(recall_score(yte0, pred)), "f1": float(f1_score(yte0, pred))}
P_idx, N_idx = np.where(yte0 == 1)[0], np.where(yte0 == 0)[0]
bal = {k: [] for k in intact}
for _ in range(200):
    idx = np.concatenate([P_idx, rng.choice(N_idx, size=len(P_idx), replace=False)])
    yy, ss, pp = yte0[idx], s0[idx], pred[idx]
    bal["roc"].append(roc_auc_score(yy, ss)); bal["accuracy"].append(accuracy_score(yy, pp))
    bal["precision"].append(precision_score(yy, pp, zero_division=0)); bal["recall"].append(recall_score(yy, pp))
    bal["f1"].append(f1_score(yy, pp))
R["B2_balanced_test_set"] = {"threshold": 0.5, "intact": intact,
                             "balanced_mean_200": {k: float(np.mean(v)) for k, v in bal.items()},
                             "share_flagged_intact": float(pred.mean())}

ckpt("B done")
# ---------- C neighbour timing and own-firm flag on exact-P graph ----------
d = pd.read_parquet(f"{DATA}/directors.parquet")
d = d[d.is_bdmem_pers == 1].copy()
d["name"] = (d.first_name.fillna("") + "|" + d.middle_name.fillna("") + "|" + d.last_name.fillna("")).str.upper().str.strip()
d = d[d.first_name.notna() & d.last_name.notna()].copy()
d["eff"] = pd.to_datetime(d.eff_date); d["filed"] = pd.to_datetime(d.file_date); d = d.dropna(subset=["eff", "filed"]); d["event_year"] = d.eff.dt.year
d["cik"] = pd.to_numeric(d.company_fkey, errors="coerce")
d = d.dropna(subset=["eff", "cik"]); d["cik"] = d.cik.astype(int)
d = d[["cik", "name", "eff", "filed", "event_year"]].drop_duplicates()
res_all = pd.read_parquet(f"{DATA}/restatements.parquet")
res_all["cik"] = pd.to_numeric(res_all.company_fkey, errors="coerce")
res_all["fd"] = pd.to_datetime(res_all.file_date)
rv = res_all[(res_all.res_fraud == 1) & res_all.cik.notna()].groupby("cik").fd.min()
fraud_all = set(rv.index.astype(int))
target = {(int(t), pd.Timestamp(P)): g[["gvkey", "cik", "year", "P"]].copy()
          for (t, P), g in m.groupby(["year", "P"], sort=False)}


def ladder_snapshot(t, P):
    active = d[(d.event_year >= t - 4) & (d.event_year <= t) & (d.eff <= P) & (d.filed <= P)]
    by = active.groupby("name").cik.apply(lambda s: list(set(s)))
    G = nx.Graph(); G.add_nodes_from(active.cik.unique())
    for comps in by[by.str.len() >= 2]:
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                G.add_edge(comps[i], comps[j])
    deg = dict(G.degree()); pr = nx.pagerank(G) if G.number_of_edges() else {}
    sets = {h: set(rv[rv < P + pd.DateOffset(years=h)].index.astype(int)) for h in (0, 1, 2, 3)}
    rows = []
    for r_ in target[(t, P)].itertuples(index=False):
        c = int(r_.cik); nb = set(G.neighbors(c)) if c in G else set()
        row = {"gvkey": r_.gvkey, "cik": c, "year": t, "P": P,
               "degree_lad": deg.get(c, 0), "pagerank_lad": pr.get(c, 0.0), "self_flag": int(c in fraud_all)}
        for h, S_ in sets.items():
            k_ = len(nb & S_); row[f"cnt_h{h}"] = k_; row[f"ratio_h{h}"] = k_ / len(nb) if nb else 0.0
        k_ = len(nb & fraud_all); row["cnt_all"] = k_; row["ratio_all"] = k_ / len(nb) if nb else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


lad = pd.concat(Parallel(n_jobs=8)(delayed(ladder_snapshot)(int(t), pd.Timestamp(P)) for t, P in target), ignore_index=True)
mc = m.merge(lad, on=["gvkey", "cik", "year", "P"], how="left", validate="one_to_one")
mc = mc.sort_values(["year", "cik", "gvkey"], kind="mergesort").reset_index(drop=True)
assert len(mc) == len(m) and mc.ratio_h0.notna().all()
two_route = {"max_abs_diff_ratio": float((mc.ratio_h0 - mc.fraud_neighbor_ratio).abs().max()),
             "max_abs_diff_cnt": float((mc.cnt_h0 - mc.fraud_neighbor_cnt).abs().max()),
             "max_abs_diff_degree": float((mc.degree_lad - mc.degree).abs().max()),
             "max_abs_diff_pagerank": float((mc.pagerank_lad - mc.pagerank).abs().max())}
R["C_two_route_check_leak_free_exposure"] = two_route
assert max(two_route.values()) < 1e-9, two_route
trc = mc[(mc.year >= 2004) & (mc.year <= 2017)]
tec = mc[(mc.year >= 2018) & (mc.year <= last3)]
lad_out = {}
for tag in ("h1", "h2", "h3", "all"):
    cols = FEAT + ["degree", "pagerank", f"cnt_{tag}", f"ratio_{tag}"]
    lad_out[f"neighbour_{tag}"] = metr(yte0, score(trc[cols], ytr0, tec[cols]))
lad_out["own_flag_with_leak_free_neighbours"] = metr(yte0, score(trc[COLS + ["self_flag"]], ytr0, tec[COLS + ["self_flag"]]))
cols = FEAT + ["degree", "pagerank", "cnt_all", "ratio_all", "self_flag"]
lad_out["own_flag_with_unrestricted_neighbours"] = metr(yte0, score(trc[cols], ytr0, tec[cols]))
R["C_neighbour_timing_and_own_flag"] = lad_out

with open(OUT, "w") as fh:
    json.dump(R, fh, indent=2, allow_nan=False)
print(json.dumps(R, indent=1))
