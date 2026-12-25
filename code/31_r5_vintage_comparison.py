#!/usr/bin/env python3
"""31_r5_vintage_comparison.py — compare the comp.funda STD values used in the paper (extracted 2026-09-02)
with the Compustat Snapshot sample tables snapsamp.wrds_csa_unrestated and wrds_csa_restated (pulled 2026-12-23).

WRDS metadata gives no table-level definition of 'unrestated'/'restated' (results/r5_snapsamp_metadata.json),
so the script only measures agreement: per firm-year and item, does our funda value equal each snapshot table's
value (relative tolerance 1e-6 or absolute 1e-3)? Reported separately for date-aligned fraud positives,
other firm years with any restatement, and firm years without a restatement. Local files only.
Output: results/r5_vintage_comparison.json
"""
import json
import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_common import BASE, DATA, build_panel

ITEMS = ["act", "ap", "at", "ceq", "che", "cogs", "csho", "dlc", "dltis", "dltt", "dp", "ib", "invt", "ivao",
         "ivst", "lct", "lt", "ni", "ppegt", "pstk", "re", "rect", "sale", "sstk", "txp", "txt", "xint"]
snap = pd.read_parquet(f"{DATA}/snapsamp_csa.parquet")
snap["gvkey"] = snap.gvkey.astype(str).str.zfill(6)
raw = pd.read_parquet(f"{DATA}/funda_bao.parquet")
raw["gvkey"] = raw.gvkey.astype(str).str.zfill(6)
raw = raw.sort_values(["gvkey", "fyear"]).drop_duplicates(["gvkey", "fyear"], keep="last")   # as 09/25
m, _ = build_panel()
m["gvkey"] = m.gvkey.astype(str).str.zfill(6)
keys = m[["gvkey", "year", "rev"]].rename(columns={"year": "fyear"})

# restatement exposure of each firm-year (any feed-39 restatement whose period overlaps the fiscal year)
res = pd.read_parquet(f"{DATA}/restatements.parquet")
res["cik"] = pd.to_numeric(res.company_fkey, errors="coerce")
res = res.dropna(subset=["cik", "res_begin_date", "res_end_date"])
anyres = {}
for r in res.itertuples():
    anyres.setdefault(r.cik, []).append((pd.Timestamp(r.res_begin_date), pd.Timestamp(r.res_end_date)))
mm = m[["gvkey", "year", "cik", "datadate"]].copy()
mm["any_restated_period"] = [any(b <= D and e > D - pd.DateOffset(years=1) for b, e in anyres.get(c, ()))
                             for c, D in zip(mm.cik, mm.datadate)]
keys = keys.merge(mm.rename(columns={"year": "fyear"})[["gvkey", "fyear", "any_restated_period"]], on=["gvkey", "fyear"])

base = raw[["gvkey", "fyear"] + ITEMS].merge(keys, on=["gvkey", "fyear"], how="inner")
R = {"funda_extraction": "comp.funda INDL/STD/D/C, 2026-09-02", "snapshot_pull": "snapsamp, 2026-12-23",
     "snapshot_fyear_coverage": [int(snap.fyear.min()), int(snap.fyear.max())]}


def close(a, b):
    both_nan = a.isna() & b.isna()
    diff = (a - b).abs() <= np.maximum(1e-3, 1e-6 * np.maximum(a.abs(), b.abs()))
    return both_nan | diff.fillna(False)


for t in ("wrds_csa_unrestated", "wrds_csa_restated"):
    s = snap[snap.source_table == t].drop_duplicates(["gvkey", "fyear"])
    j = base.merge(s[["gvkey", "fyear"] + ITEMS], on=["gvkey", "fyear"], suffixes=("", "_s"))
    eq = pd.DataFrame({c: close(j[c].astype(float), j[c + "_s"].astype(float)) for c in ITEMS})
    j["all_items_equal"] = eq.all(axis=1)
    j["n_items_differ"] = (~eq).sum(axis=1)
    grp = np.where(j.rev.notna(), "fraud_positive", np.where(j.any_restated_period, "other_restated_period", "no_restatement"))
    out = {"matched_firm_years": int(len(j))}
    for g in ("fraud_positive", "other_restated_period", "no_restatement"):
        sub = j[grp == g]
        out[g] = {"n": int(len(sub)),
                  "share_all_27_items_equal": float(sub.all_items_equal.mean()) if len(sub) else None,
                  "mean_items_differing": float(sub.n_items_differ.mean()) if len(sub) else None}
    out["share_equal_by_item_all"] = {c: float(eq[c].mean()) for c in ITEMS}
    R[t] = out
with open(os.path.join(BASE, "results", "r5_vintage_comparison.json"), "w") as fh:
    json.dump(R, fh, indent=1, allow_nan=False)
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "share_equal_by_item_all"})
                  for k, v in R.items()}, indent=1))
