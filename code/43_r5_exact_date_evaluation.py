#!/usr/bin/env python3
"""43_r5_exact_date_evaluation.py — evaluate the date-aligned design with exact-P NET4/NET7.

Primary: exact-P network features from 42, canonical panel order, ten-seed ensemble, L=3.
Checks: annual network on the same canonical order; exclusion of already revealed overlapping fraud periods;
validated first-reported financial items; one-digit SIC baseline.
Output: results/r5_exact_date_evaluation.json.
"""
import json
import os
import sys
import pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_common import BASE, DATA, NET4, NET7, annual, auc, boot_delta, build_panel, ensemble

SEEDS = list(range(10)); NJ = 10
EXACT4 = ["degree_exact", "pagerank_exact", "fraud_neighbor_cnt_exact", "fraud_neighbor_ratio_exact"]
EXACT7 = EXACT4 + ["fraud_2hop_ratio_exact", "fraud_dir_cnt_exact", "fraud_dir_share_exact"]


def attach_exact(m):
    ex = pd.read_parquet(f"{DATA}/network_panel_exact_p.parquet")
    j = m.merge(ex[["gvkey", "cik", "year", "P"] + EXACT7 + ["known_overlap_at_P"]],
                on=["gvkey", "cik", "year", "P"], how="left", validate="one_to_one")
    assert len(j) == len(m) and j[EXACT7].notna().all().all()
    for old, new in zip(NET7, EXACT7):
        j[old + "_annual"] = j[old]
        j[old] = j[new]
    return j.sort_values(["year", "cik", "gvkey"], kind="mergesort").reset_index(drop=True)


def run(m, FEAT, mask=None, extra_sets=None):
    sets = {"FIN": FEAT, "FIN+NET4": FEAT + NET4, "FIN+NET7": FEAT + NET7}
    if extra_sets: sets.update(extra_sets)
    fr = Parallel(n_jobs=NJ)(delayed(annual)(m, sets, s, 3, mask, None, True) for s in SEEDS)
    E = ensemble(fr, list(sets))
    out = {"test_n": int(len(E)), "test_pos": int(E.y.sum()), "auc": {k: auc(E, k) for k in sets},
           "net4_vs_fin": boot_delta(E, "FIN+NET4", "FIN"), "net7_vs_fin": boot_delta(E, "FIN+NET7", "FIN"),
           "per_seed_net4": [auc(x, "FIN+NET4") - auc(x, "FIN") for x in fr],
           "refits": int(sum(x[[c for c in x if c.endswith("_refit")]].groupby(x.year).first().to_numpy().sum() for x in fr))}
    if extra_sets:
        for name in extra_sets:
            if name.endswith("+NET4"):
                base = name.replace("+NET4", "")
                out[name + "_vs_" + base] = boot_delta(E, name, base)
    return out


m0, FEAT = build_panel(); m = attach_exact(m0)
R = {"primary_exact": run(m, FEAT)}
# Annual feature comparison under the newly canonical order.
ma = m.copy()
for c in NET7: ma[c] = ma[c + "_annual"]
R["annual_network_canonical_order"] = run(ma, FEAT)
# At risk for a first hidden revelation: no overlapping fraud filing already known at P.
mask = m.known_overlap_at_P.eq(0)
R["at_risk_exact"] = run(m, FEAT, mask)
R["at_risk_exact"]["excluded_panel_rows"] = int((~mask).sum())
R["at_risk_exact"]["excluded_primary_test_rows"] = int((~mask & m.year.between(2012, 2020)).sum())
# Validated first-reported items with exact network.
frdata = pd.read_parquet(f"{DATA}/fin_first_reported.parquet")
acc = json.load(open(os.path.join(BASE, "results", "r5_first_reported.json")))["accepted_items"]
ov = frdata[["gvkey", "fyear"] + [c + "_fr" for c in acc]].copy()
if "at_fr" in ov: ov.loc[ov.at_fr <= 0, "at_fr"] = float("nan")
mfr, FEATfr = build_panel(fin_override=ov); mfr = attach_exact(mfr)
R["first_reported_exact"] = run(mfr, FEATfr)
# One-digit SIC baseline on exact network.
sic = pd.read_parquet(f"{DATA}/sic.parquet")
sic["sic1"] = (pd.to_numeric(sic.sic, errors="coerce") // 1000).fillna(-1).astype(int)
m = m.merge(sic[["gvkey", "sic1"]], on="gvkey", how="left", validate="many_to_one")
m["sic1"] = m.sic1.fillna(-1).astype(int)
dummies=[]
for k in sorted(m.sic1.unique()):
    c=f"sic1_{k}"; m[c]=(m.sic1==k).astype(int); dummies.append(c)
R["industry_exact"] = run(m, FEAT, None, {"FIN+SIC1": FEAT+dummies, "FIN+SIC1+NET4": FEAT+dummies+NET4})
# Pre-registered expected-range controls.
assert -0.03 <= R["primary_exact"]["net4_vs_fin"]["delta"] <= 0.03
pre = json.load(open(os.path.join(BASE, "results", "r5_ensemble.json")))["B_ensemble"]["net4_vs_fin"]["delta"]
R["pre_correction_delta"] = pre
R["change_from_pre_correction"] = R["primary_exact"]["net4_vs_fin"]["delta"] - pre
with open(os.path.join(BASE, "results", "r5_exact_date_evaluation.json"), "w") as fh:
    json.dump(R, fh, indent=1, allow_nan=False)
print(json.dumps(R, indent=1))
