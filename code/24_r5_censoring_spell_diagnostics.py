#!/usr/bin/env python3
"""24_r5_censoring_spell_diagnostics.py — descriptive diagnostics for the R5 decision (Reviewer 3).

Reads only local files (no WRDS connection). Rebuilds the analysis panel and labels with
exactly the code of 09_final_eval.py (lines 28-67) and reports:
  (1) right-censoring: distribution of filing lag f - e (spell end) and f - t (prediction year)
      for fraud-flagged spells/positive firm years; the extraction boundary implied by the
      collection query (file_date <= 2024-12-31); positives per year under common max lags L;
  (2) same-spell contamination: test positives (2018-2023) whose spell also covers a training
      year (2004-2017) in the panel, and test firms with any training positive;
  (3) training-label availability: training positives whose qualifying filing year is after the
      2017 training cutoff (label unknown at the cutoff).
Output: results/r5_diagnostics.json. Nothing here is a model estimate.
"""
import json
import os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "results", "r5_diagnostics.json")

RAW = ["act", "ap", "at", "ceq", "che", "cogs", "csho", "dlc", "dltis", "dltt",
       "dp", "ib", "invt", "ivao", "ivst", "lct", "lt", "ni", "ppegt", "pstk",
       "re", "rect", "sale", "sstk", "txp", "txt", "xint", "prcc_f"]
NET7 = ["degree", "pagerank", "fraud_neighbor_cnt", "fraud_neighbor_ratio",
        "fraud_2hop_ratio", "fraud_dir_cnt", "fraud_dir_share"]

res = pd.read_parquet(f"{DATA}/restatements.parquet")
raw_file_dates = pd.to_datetime(res.file_date)
res["cik"] = pd.to_numeric(res.company_fkey, errors="coerce")
res = res.dropna(subset=["cik", "res_begin_date", "res_end_date"])
res["file_year"] = pd.to_datetime(res.file_date).dt.year
res["beg"] = pd.to_datetime(res.res_begin_date).dt.year
res["end"] = pd.to_datetime(res.res_end_date).dt.year
fr = res[res.res_fraud == 1].copy()

sp = {}
for r in fr.itertuples():
    sp.setdefault(r.cik, []).append((r.beg, r.end, r.file_year))

# panel: identical to 09_final_eval.py
f = pd.read_parquet(f"{DATA}/funda_bao.parquet")
f["cik"] = pd.to_numeric(f.cik, errors="coerce")
f = f.dropna(subset=["cik"]).sort_values(["gvkey", "fyear"]).drop_duplicates(["gvkey", "fyear"], keep="last")
f["year"] = f.fyear.astype(int)
net = pd.read_parquet(f"{DATA}/network_panel_ext.parquet")
net["cik"] = pd.to_numeric(net.company_fkey, errors="coerce")
net = net.dropna(subset=["cik"])
m = f[["cik", "year"]].merge(net[["cik", "year"] + NET7], on=["cik", "year"], how="inner")


def qualifying(c, y):
    return [(b, e, fy) for b, e, fy in sp.get(c, ()) if b <= y <= e and fy > y]


q = [qualifying(c, y) for c, y in zip(m.cik, m.year)]
m["label"] = [1 if s else 0 for s in q]
m["min_f"] = [min(fy for _, _, fy in s) if s else np.nan for s in q]
m["lag_ft"] = m.min_f - m.year
assert len(m) == 95311, len(m)
assert int(m.label.sum()) == 298, int(m.label.sum())

out = {"_note": "descriptive; panel and label rebuilt with 09_final_eval.py code; asserted N=95311, positives=298",
       "extraction": {
           "query_file_date_upper_bound": "2024-12-31",
           "max_file_date_in_data": str(raw_file_dates.max().date()),
           "fraud_flagged_filings": int(len(fr))}}

lag_fe = (fr.file_year - fr.end)
lag_fb = (fr.file_year - fr.beg)
pos = m[m.label == 1]


def dist(s):
    s = pd.Series(s).dropna().astype(int)
    return {"n": int(len(s)), "mean": float(s.mean()), "median": float(s.median()),
            "p75": float(s.quantile(.75)), "p90": float(s.quantile(.90)), "max": int(s.max()),
            "counts": {int(k): int(v) for k, v in s.value_counts().sort_index().items()}}


out["lag_f_minus_e_filings"] = dist(lag_fe)
out["lag_f_minus_b_filings"] = dist(lag_fb)
out["lag_f_minus_t_positive_firm_years"] = dist(pos.lag_ft)
out["positives_by_year"] = {int(y): int(v) for y, v in m.groupby("year").label.sum().items()}
out["panel_rows_by_year"] = {int(y): int(v) for y, v in m.groupby("year").size().items()}
# share of 2004-2014 positives (lags observable up to >= 10 years) whose lag exceeds L
early = pos[pos.year <= 2014]
out["early_positives_2004_2014_share_lag_gt_L"] = {
    int(L): float((early.lag_ft > L).mean()) for L in range(1, 11)}
out["positives_by_year_under_common_max_lag"] = {
    int(L): {int(y): int(v) for y, v in m.assign(lL=(m.label == 1) & (m.lag_ft <= L))
             .groupby("year").lL.sum().items()} for L in (1, 2, 3, 4, 5)}

# fixed split contamination
tr = m[(m.year >= 2004) & (m.year <= 2017)]
te = m[(m.year >= 2018) & (m.year <= 2023)]
tep = te[te.label == 1]
straddle = 0
for c, y in zip(tep.cik, tep.year):
    if any(b <= 2017 and e >= 2018 for b, e, fy in qualifying(c, y)):
        straddle += 1
tr_pos_firms = set(tr[tr.label == 1].cik)
out["fixed_split"] = {
    "train_positives": int(tr.label.sum()), "test_positives": int(tep.shape[0]),
    "test_positive_firm_years_on_spell_covering_2017_or_earlier": int(straddle),
    "test_positive_firm_years_at_firms_with_train_positive": int(tep.cik.isin(tr_pos_firms).sum()),
    "test_positive_firms": int(tep.cik.nunique()),
    "test_firms_with_train_positive": int(te[te.cik.isin(tr_pos_firms)].cik.nunique()),
    "train_positives_filed_after_2017": int(((tr.label == 1) & (tr.min_f > 2017)).sum()),
    "train_positives_filed_after_2018": int(((tr.label == 1) & (tr.min_f > 2018)).sum())}

# rolling windows (09_final_eval.py: train 2004..a-1, test a..b)
roll = {}
for a, b in [(2012, 2014), (2015, 2017), (2018, 2020), (2021, 2023)]:
    tw = m[(m.year >= a) & (m.year <= b)]
    twp = tw[tw.label == 1]
    trw = m[(m.year >= 2004) & (m.year < a)]
    roll[f"{a}-{b}"] = {
        "test_positives": int(len(twp)),
        "max_observable_lag_last_test_year": int(2024 - b),
        "test_positives_lag_le_1": int((twp.lag_ft <= 1).sum()),
        "test_positives_lag_le_2": int((twp.lag_ft <= 2).sum()),
        "test_positives_at_firms_with_train_positive": int(twp.cik.isin(set(trw[trw.label == 1].cik)).sum()),
        "train_positives_filed_on_or_after_test_start": int(((trw.label == 1) & (trw.min_f >= a)).sum())}
out["rolling"] = roll

with open(OUT, "w") as fh:
    json.dump(out, fh, indent=2, allow_nan=False)
print(json.dumps(out, indent=2))
