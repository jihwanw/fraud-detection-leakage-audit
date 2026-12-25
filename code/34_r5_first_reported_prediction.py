#!/usr/bin/env python3
"""34_r5_first_reported_prediction.py — primary seed-ensemble design (as 27 B) with the comp.funda items that passed
the SEC mapping validation (results/r5_first_reported.json, accepted_items) replaced by as-first-reported SEC values
where available (original 10-K, fiscal years 2009+). Labels, network features, learner, seeds, split unchanged.
Output: results/r5_first_reported_prediction.json
"""
import json
import os
import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_common import BASE, DATA, NET4, annual, auc, boot_delta, build_panel, ensemble

SEEDS = list(range(10))
fr = pd.read_parquet(f"{DATA}/fin_first_reported.parquet")
acc = json.load(open(os.path.join(BASE, "results", "r5_first_reported.json")))["accepted_items"]
ov = fr[["gvkey", "fyear"] + [c + "_fr" for c in acc]].copy()
n_at_nonpos = int((ov["at_fr"] <= 0).sum()) if "at_fr" in ov else 0
if "at_fr" in ov:   # total assets must be positive to scale the other items; a non-positive SEC value is treated as unavailable
    ov.loc[ov["at_fr"] <= 0, "at_fr"] = float("nan")
m0, FEAT = build_panel()
m1, _ = build_panel(fin_override=ov)
assert (m0.rev.notna().values == m1.rev.notna().values).all()
assert (m0[NET4].values == m1[NET4].values).all()
changed = (np.abs(m0[FEAT].values - m1[FEAT].values) > 1e-12).any(axis=1)
fr_cols = [c + "_fr" for c in acc]
avail = ov.rename(columns={"fyear": "year"})[["gvkey", "year"] + fr_cols]
joined = m0[["gvkey", "year"]].merge(avail, on=["gvkey", "year"], how="left", validate="one_to_one")
raw0 = pd.read_parquet(f"{DATA}/funda_bao.parquet")
raw0 = raw0.sort_values(["gvkey", "fyear"]).drop_duplicates(["gvkey", "fyear"], keep="last").rename(columns={"fyear": "year"})
raw0 = m0[["gvkey", "year"]].merge(raw0[["gvkey", "year"] + acc], on=["gvkey", "year"], how="left", validate="one_to_one")
comp = np.column_stack([(joined[c + "_fr"].notna() & raw0[c].notna()).to_numpy() for c in acc]).any(axis=1)
nan_rows = int(m1[FEAT].isna().any(axis=1).sum())
assert nan_rows == 0, nan_rows
R = {"scope": {"panel": "pre-eligibility full panel", "network": "descriptive annual event-linkage graph", "prediction_metrics_status": "superseded by exact-P at-risk results in r5_spec_curve_exact.json", "feature_change_counts": "graph-independent counts on the common 95,311-row financial panel"},
     "sec_total_assets_nonpositive_set_unavailable": n_at_nonpos, "accepted_items": acc, "panel_rows_with_any_feature_changed": int(changed.sum()),
     "positives_with_any_feature_changed": int((changed & m0.rev.notna().values).sum()),
     "comparison_change_cross_tab": {
         "comparable_rows": int(comp.sum()),
         "comparable_positives": int((comp & m0.rev.notna().values).sum()),
         "changed_and_comparable_rows": int((changed & comp).sum()),
         "changed_and_comparable_positives": int((changed & comp & m0.rev.notna().values).sum()),
         "changed_outside_comparable_rows": int((changed & ~comp).sum()),
         "changed_outside_comparable_positives": int((changed & ~comp & m0.rev.notna().values).sum()),
     }}
SETS = {"FIN": FEAT, "FIN+NET4": FEAT + NET4}
f0 = Parallel(n_jobs=10)(delayed(annual)(m0, SETS, s, 3, None, None, True) for s in SEEDS)
f1 = Parallel(n_jobs=10)(delayed(annual)(m1, SETS, s, 3, None, None, True) for s in SEEDS)
E0, E1 = ensemble(f0, list(SETS)), ensemble(f1, list(SETS))
assert (E0.y.values == E1.y.values).all()
R["funda"] = {"auc": {k: auc(E0, k) for k in SETS}, "net4_vs_fin": boot_delta(E0, "FIN+NET4", "FIN")}
R["first_reported"] = {"auc": {k: auc(E1, k) for k in SETS}, "net4_vs_fin": boot_delta(E1, "FIN+NET4", "FIN")}
X = E0[["cik", "year", "y"]].copy()
X["A_rk"], X["B_rk"] = E1["FIN_rk"].values, E0["FIN_rk"].values
R["fin_first_reported_minus_fin_funda"] = boot_delta(X, "A", "B")
X["A_rk"], X["B_rk"] = E1["FIN+NET4_rk"].values, E0["FIN+NET4_rk"].values
R["finnet4_first_reported_minus_finnet4_funda"] = boot_delta(X, "A", "B")
prev = json.load(open(os.path.join(BASE, "results", "r5_ensemble.json")))["B_ensemble"]["net4_vs_fin"]["delta"] \
    if os.path.exists(os.path.join(BASE, "results", "r5_ensemble.json")) else None
R["two_route_check_vs_27B"] = {"27B": prev, "here_funda": R["funda"]["net4_vs_fin"]["delta"]}
with open(os.path.join(BASE, "results", "r5_first_reported_prediction.json"), "w") as fh:
    json.dump(R, fh, indent=1, allow_nan=False)
print(json.dumps(R, indent=1))
