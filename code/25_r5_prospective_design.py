#!/usr/bin/env python3
"""25_r5_prospective_design.py — R5 corrected (prospective) evaluation design.

Pre-registration: paper/5th_revision/PREREG_R5_corrected_design.md (written before this run).
Local files only (no WRDS). Output: results/r5_prospective.json.

Panel and features are built exactly as in 09_final_eval.py; only labels, split and evaluation change.
Waterfall (seed 42): W0 R4 fixed split (known-answer check) -> W1 date-aligned label ->
W2 + training labels known at cutoff -> W3 + common max detection lag L=3 ->
W4 annual expanding re-estimation (primary). Then seeds, bootstrap and sensitivities.
"""
import json
import os
import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from imblearn.ensemble import RUSBoostClassifier

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "results", "r5_prospective.json")
EXTRACT_BOUND = pd.Timestamp("2024-12-31")      # restatement query: file_date <= 2024-12-31 (01_collect.py l.52)
P_DAYS = 90                                     # prediction date P = datadate + 90 days (prereg)
FIRST_TEST, TRAIN_START = 2012, 2004
N_BOOT = 2000

RAW = ["act", "ap", "at", "ceq", "che", "cogs", "csho", "dlc", "dltis", "dltt",
       "dp", "ib", "invt", "ivao", "ivst", "lct", "lt", "ni", "ppegt", "pstk",
       "re", "rect", "sale", "sstk", "txp", "txt", "xint", "prcc_f"]
NET4 = ["degree", "pagerank", "fraud_neighbor_cnt", "fraud_neighbor_ratio"]
NET7 = NET4 + ["fraud_2hop_ratio", "fraud_dir_cnt", "fraud_dir_share"]

# ---------------- data (identical to 09_final_eval.py) ----------------
res = pd.read_parquet(f"{DATA}/restatements.parquet")
res["cik"] = pd.to_numeric(res.company_fkey, errors="coerce")
res = res.dropna(subset=["cik", "res_begin_date", "res_end_date"])
res["file_year"] = pd.to_datetime(res.file_date).dt.year
res["beg"] = pd.to_datetime(res.res_begin_date).dt.year
res["end"] = pd.to_datetime(res.res_end_date).dt.year
res["fdate"] = pd.to_datetime(res.file_date)
res["bdate"] = pd.to_datetime(res.res_begin_date)
res["edate"] = pd.to_datetime(res.res_end_date)
fr = res[res.res_fraud == 1]
assert fr.fdate.max() <= EXTRACT_BOUND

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
m = f[["gvkey", "cik", "year", "datadate"] + FEAT].merge(net[["cik", "year"] + NET7], on=["cik", "year"], how="inner")
m = m.replace([np.inf, -np.inf], 0.0)
m = m.sort_values(["year", "cik", "gvkey"], kind="mergesort").reset_index(drop=True)  # canonical estimator order
assert len(m) == 95311, len(m)

# R4 year-based label (09_final_eval.py l.64)
sp = {}
for r in fr.itertuples():
    sp.setdefault(r.cik, []).append((r.beg, r.end, r.file_year, r.bdate, r.edate, r.fdate))
m["label_r4"] = [1 if any(b <= y <= e and fy > y for b, e, fy, *_ in sp.get(c, ())) else 0
                 for c, y in zip(m.cik, m.year)]
assert int(m.label_r4.sum()) == 298

# date-aligned label: earliest qualifying filing date after P for a restated period overlapping (D-1y, D]


def first_reveal(c, D, P):
    best = pd.NaT
    start = D - pd.DateOffset(years=1)
    for *_, bd, ed, fd in sp.get(c, ()):
        if bd <= D and ed > start and fd > P:
            if pd.isna(best) or fd < best:
                best = fd
    return best


m["P"] = m.datadate + pd.Timedelta(days=P_DAYS)
m["rev"] = [first_reveal(c, D, P) for c, D, P in zip(m.cik, m.datadate, m.P)]
m["rev_P0"] = [first_reveal(c, D, D) for c, D in zip(m.cik, m.datadate)]   # sensitivity P = D


def pos(df, bound_col=None, bound=None, L=None, rev="rev", Pcol="P"):
    """positive if first qualifying filing exists, <= optional scalar bound, <= P + L years."""
    r = df[rev]
    ok = r.notna()
    if bound is not None:
        ok &= r <= bound
    if L is not None:
        ok &= r <= df[Pcol] + pd.DateOffset(years=L)
    return ok.astype(int).values


m["P0"] = m.datadate


def rus(seed):
    return RUSBoostClassifier(estimator=DecisionTreeClassifier(min_samples_leaf=5),
                              n_estimators=300, learning_rate=0.1, random_state=seed)


def fit_score(Xtr, ytr, Xte, seed):
    for k in range(11):
        try:
            mdl = rus(seed if k == 0 else seed + 10007 * k)
            mdl.fit(Xtr, ytr)
            return mdl.predict_proba(Xte)[:, 1]
        except ValueError as err:
            if "worse than random" not in str(err) or k == 10:
                raise


SETS = {"FIN": FEAT, "FIN+NET4": FEAT + NET4, "FIN+NET7": FEAT + NET7}


def fixed_split(ytr, yte, tr, te, sets=("FIN", "FIN+NET4"), seed=42):
    out = {"train_pos": int(ytr.sum()), "test_pos": int(yte.sum()), "test_n": int(len(yte))}
    for s in sets:
        sc = fit_score(tr[SETS[s]], ytr, te[SETS[s]], seed)
        out[s] = {"roc": float(roc_auc_score(yte, sc)), "pr": float(average_precision_score(yte, sc))}
    out["d_net4"] = out["FIN+NET4"]["roc"] - out["FIN"]["roc"]
    return out


R = {"_prereg": "paper/5th_revision/PREREG_R5_corrected_design.md", "P_days": P_DAYS,
     "extraction_bound": str(EXTRACT_BOUND.date())}
R["labels"] = {"r4_year_based_pos": int(m.label_r4.sum()),
               "date_aligned_pos_unbounded": int(m.rev.notna().sum()),
               "date_aligned_pos_P_equals_D": int(m.rev_P0.notna().sum()),
               "agree_r4_vs_date": float((m.label_r4 == m.rev.notna().astype(int)).mean()),
               "r4_pos_not_date_pos": int(((m.label_r4 == 1) & m.rev.isna()).sum()),
               "date_pos_not_r4_pos": int(((m.label_r4 == 0) & m.rev.notna()).sum())}
print(json.dumps(R["labels"]), flush=True)

# ---------------- waterfall ----------------
trm = (m.year >= 2004) & (m.year <= 2017)
tem = (m.year >= 2018) & (m.year <= 2023)
tr, te = m[trm], m[tem]
W = {}
old = json.load(open(os.path.join(BASE, "results", "paper_numbers.json")))["fixed_split"]
diag = json.load(open(os.path.join(BASE, "results", "r5_diagnostics.json")))["fixed_split"]
W["W0_r4_fixed_split"] = {"train_pos": diag["train_positives"], "test_pos": diag["test_positives"],
                            "test_n": int(tem.sum()),
                            "FIN": old["FIN"], "FIN+NET4": old["FIN_NET4"],
                            "d_net4": old["FIN_NET4"]["roc"] - old["FIN"]["roc"]}
assert W["W0_r4_fixed_split"]["FIN"]["roc"] == 0.6451 and W["W0_r4_fixed_split"]["FIN+NET4"]["roc"] == 0.6506
W["W0b_canonical_order"] = fixed_split(tr.label_r4.values, te.label_r4.values, tr, te)
print("W0 submitted known-answer loaded; W0b canonical order computed", flush=True)
W["W1_date_label"] = fixed_split(pos(tr), pos(te), tr, te)
C18 = te[te.year == 2018].P.min()
W["W2_train_labels_known_at_cutoff"] = fixed_split(pos(tr, bound=C18), pos(te), tr, te)
W["W2_train_labels_known_at_cutoff"]["cutoff"] = str(C18.date())


def last_admissible(L, Pcol="P"):
    ys = [y for y in range(FIRST_TEST, 2025)
          if (m.loc[m.year == y, Pcol].max() + pd.DateOffset(years=L)) <= EXTRACT_BOUND]
    return max(ys)


L3_last = last_admissible(3)
te3 = m[(m.year >= 2018) & (m.year <= L3_last)]
W["W3_common_lag_L3"] = fixed_split(pos(tr, bound=C18, L=3), pos(te3, L=3), tr, te3)
W["W3_common_lag_L3"]["test_years"] = [2018, int(L3_last)]
for k, v in W.items():
    print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "FIN+NET4"}, flush=True)
R["waterfall"] = W

# ---------------- annual expanding re-estimation ----------------


def annual_scores(L, sets, seed, rev="rev", Pcol="P", last=None):
    last = last if last is not None else last_admissible(L, Pcol)
    rows = []
    for t in range(FIRST_TEST, last + 1):
        tr_ = m[(m.year >= TRAIN_START) & (m.year <= t - 1)]
        te_ = m[m.year == t]
        C = te_[Pcol].min()
        ytr = pos(tr_, bound=C, L=L, rev=rev, Pcol=Pcol)
        yte = pos(te_, L=L, rev=rev, Pcol=Pcol)
        d = pd.DataFrame({"cik": te_.cik.values, "year": t, "y": yte})
        d["train_pos"] = int(ytr.sum())
        known_pos_firms = set(tr_.cik.values[ytr == 1])
        d["embargo"] = d.cik.isin(known_pos_firms).values
        for s in sets:
            sc = fit_score(tr_[SETS[s]], ytr, te_[SETS[s]], seed)
            d[s] = sc
            d[s + "_rk"] = rankdata(sc) / len(sc)
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def summarize(d, sets, mask=None):
    if mask is not None:
        d = d[mask]
    y = d.y.values
    out = {"test_years": [int(d.year.min()), int(d.year.max())], "test_n": int(len(d)),
           "test_pos": int(y.sum()), "pos_by_year": {int(k): int(v) for k, v in d.groupby("year").y.sum().items()}}
    for s in sets:
        per = [roc_auc_score(g.y, g[s]) for _, g in d.groupby("year") if 0 < g.y.sum() < len(g)]
        top = []
        for _, g in d.groupby("year"):
            k = max(1, int(round(0.01 * len(g))))
            top.append(g.nlargest(k, s + "_rk").y.sum())
        nflag = sum(max(1, int(round(0.01 * len(g)))) for _, g in d.groupby("year"))
        out[s] = {"roc_pooled_rank": float(roc_auc_score(y, d[s + "_rk"])),
                  "pr_pooled_rank": float(average_precision_score(y, d[s + "_rk"])),
                  "roc_mean_per_year": float(np.mean(per)), "n_years_scored": len(per),
                  "top1pct_hits": int(sum(top)), "top1pct_flagged": int(nflag)}
    for s in sets:
        if s != "FIN":
            out["d_" + s] = out[s]["roc_pooled_rank"] - out["FIN"]["roc_pooled_rank"]
    return out


def boot(d, cand, seed=42):
    rng = np.random.RandomState(seed)
    d = d.reset_index(drop=True)
    y = d.y.values
    a, b = d[cand + "_rk"].values, d["FIN_rk"].values
    cl = {c: np.asarray(i, dtype=int) for c, i in d.groupby("cik").indices.items()}
    ids = np.asarray(list(cl))
    out = []
    for _ in range(N_BOOT):
        idx = np.concatenate([cl[c] for c in rng.choice(ids, size=len(ids), replace=True)])
        if y[idx].sum() < 5:
            continue
        out.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
    out = np.array(out)
    return {"mean": float(out.mean()), "se": float(out.std(ddof=1)),
            "lo": float(np.percentile(out, 2.5)), "hi": float(np.percentile(out, 97.5)),
            "p_gt_zero": float((out > 0).mean()), "n_valid": int(len(out))}


ALL = ["FIN", "FIN+NET4", "FIN+NET7"]
print("primary L=3 seed 42 ...", flush=True)
d42 = annual_scores(3, ALL, 42)
prim = summarize(d42, ALL)
prim["boot_net4"] = boot(d42, "FIN+NET4")
prim["boot_net7"] = boot(d42, "FIN+NET7")
prim["train_pos_by_test_year"] = {int(k): int(v) for k, v in d42.groupby("year").train_pos.first().items()}
R["W4_primary_L3_seed42"] = prim
print("W4", {k: prim[k] for k in ("test_pos", "d_FIN+NET4", "d_FIN+NET7")}, prim["FIN"]["roc_pooled_rank"],
      prim["boot_net4"], flush=True)

# expected-range checks (prereg): flag, do not stop
flags = []
if not 0.60 <= prim["FIN"]["roc_pooled_rank"] <= 0.75:
    flags.append("FIN pooled ROC outside 0.60-0.75")
if prim["d_FIN+NET4"] > 0.05:
    flags.append("NET4 increment > 0.05 (bug-first)")
if not 50 <= prim["test_pos"]:
    flags.append("pooled test positives < 50")
R["prereg_range_flags"] = flags

# embargo (no refit)
R["W4_L3_embargo_known_positive_firms"] = summarize(d42, ALL, mask=~d42.embargo)
R["W4_L3_embargo_known_positive_firms"]["boot_net4"] = boot(d42[~d42.embargo], "FIN+NET4")
R["W4_L3_embargo_known_positive_firms"]["dropped_test_rows"] = int(d42.embargo.sum())
R["W4_L3_embargo_known_positive_firms"]["dropped_test_pos"] = int(d42[d42.embargo].y.sum())

# seeds 0..9
print("seeds ...", flush=True)
seed_runs = Parallel(n_jobs=10)(delayed(annual_scores)(3, ["FIN", "FIN+NET4"], s) for s in range(10))
ds = [summarize(dd, ["FIN", "FIN+NET4"])["d_FIN+NET4"] for dd in seed_runs]
fins = [summarize(dd, ["FIN"])["FIN"]["roc_pooled_rank"] for dd in seed_runs]
R["W4_L3_seeds0_9"] = {"d_net4": ds, "d_net4_mean": float(np.mean(ds)), "d_net4_sd": float(np.std(ds, ddof=1)),
                       "fin_roc_mean": float(np.mean(fins)), "n_seeds": 10,
                       "n_positive": int(sum(x > 0 for x in ds))}

# sensitivities (seed 42)
print("sensitivities ...", flush=True)
sens = {}
for L in (1, 2, 4):
    dL = annual_scores(L, ["FIN", "FIN+NET4"], 42)
    sens[f"L{L}"] = summarize(dL, ["FIN", "FIN+NET4"])
    sens[f"L{L}"]["boot_net4"] = boot(dL, "FIN+NET4")
dP = annual_scores(3, ["FIN", "FIN+NET4"], 42, rev="rev_P0", Pcol="P0")
sens["L3_P_equals_D"] = summarize(dP, ["FIN", "FIN+NET4"])
sens["L3_P_equals_D"]["boot_net4"] = boot(dP, "FIN+NET4")
sub = d42[d42.year >= 2018]
sens["L3_test_2018_on_only"] = summarize(sub, ["FIN", "FIN+NET4"])
sens["L3_test_2018_on_only"]["boot_net4"] = boot(sub, "FIN+NET4")
R["W4_sensitivities"] = sens

# reviewer's literal check on the R4 fixed split: drop test firms whose spells straddle 2017/2018
strad = set()
for c, y, lab in zip(te.cik, te.year, te.label_r4):
    if lab and any(b <= y <= e and fy > y and b <= 2017 for b, e, fy, *_ in sp.get(c, ())):
        strad.add(c)
te_p = te[~te.cik.isin(strad)]
R["r4_fixed_split_purge_straddling_test_firms"] = fixed_split(tr.label_r4.values, te_p.label_r4.values, tr, te_p,
                                                              sets=("FIN", "FIN+NET4", "FIN+NET7"))
R["r4_fixed_split_purge_straddling_test_firms"]["purged_firms"] = len(strad)
R["r4_fixed_split_purge_straddling_test_firms"]["d_net7"] = (
    R["r4_fixed_split_purge_straddling_test_firms"]["FIN+NET7"]["roc"]
    - R["r4_fixed_split_purge_straddling_test_firms"]["FIN"]["roc"])

with open(OUT, "w") as fh:
    json.dump(R, fh, indent=2, allow_nan=False)
print("wrote", OUT)
