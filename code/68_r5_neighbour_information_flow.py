#!/usr/bin/env python3
"""Quantify the information admitted by each neighbour-revelation window.

This is a reporting diagnostic for the frozen mechanism panel in
results/r5_leakage_mechanisms.json. It uses the same exact-P graph and first-fraud-
filing rule as code/26_r5_leakage_mechanisms.py, but fits no model. The h=0
features must reproduce data/network_panel_exact_p.parquet exactly.
"""
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
OUT = BASE / "results" / "r5_neighbour_information_flow.json"

# Interface contract: code/26_r5_leakage_mechanisms.py uses board-member change
# events with effective date and feed file date no later than P, and the first
# fraud-flagged filing per CIK for h=0,1,2,3 or the completed database.
d = pd.read_parquet(DATA / "directors.parquet")
d = d[d.is_bdmem_pers == 1].copy()
d["name"] = (d.first_name.fillna("") + "|" + d.middle_name.fillna("") + "|" + d.last_name.fillna("")).str.upper().str.strip()
d = d[d.first_name.notna() & d.last_name.notna()].copy()
d["eff"] = pd.to_datetime(d.eff_date)
d["filed"] = pd.to_datetime(d.file_date)
d = d.dropna(subset=["eff", "filed"])
d["event_year"] = d.eff.dt.year
d["cik"] = pd.to_numeric(d.company_fkey, errors="coerce")
d = d.dropna(subset=["cik"])
d["cik"] = d.cik.astype(int)
d = d[["cik", "name", "eff", "filed", "event_year"]].drop_duplicates()

res = pd.read_parquet(DATA / "restatements.parquet")
res["cik"] = pd.to_numeric(res.company_fkey, errors="coerce")
res["fd"] = pd.to_datetime(res.file_date)
rv = res[(res.res_fraud == 1) & res.cik.notna()].groupby("cik").fd.min()
rv.index = rv.index.astype(int)
fraud_all = set(rv.index)

panel = pd.read_parquet(DATA / "r5_canonical_panel.parquet")
panel["P"] = pd.to_datetime(panel.P)
test = panel[panel.year.between(2018, 2020)][["gvkey", "cik", "year", "P", "fraud_neighbor_cnt", "fraud_neighbor_ratio"]].copy()
test["cik"] = test.cik.astype(int)
target = {(int(t), pd.Timestamp(P)): g.copy() for (t, P), g in test.groupby(["year", "P"], sort=False)}


def snapshot(t, P):
    active = d[(d.event_year >= t - 4) & (d.event_year <= t) & (d.eff <= P) & (d.filed <= P)]
    by = active.groupby("name").cik.apply(lambda s: sorted(set(s)))
    G = nx.Graph()
    G.add_nodes_from(active.cik.unique())
    for firms in by[by.str.len() >= 2]:
        for i in range(len(firms)):
            for j in range(i + 1, len(firms)):
                G.add_edge(firms[i], firms[j])
    sets = {str(h): set(rv[rv < P + pd.DateOffset(years=h)].index) for h in (0, 1, 2, 3)}
    sets["all"] = fraud_all
    rows = []
    for r in target[(t, P)].itertuples(index=False):
        nb = set(G.neighbors(int(r.cik))) if int(r.cik) in G else set()
        z = {"gvkey": r.gvkey, "cik": int(r.cik), "year": int(t), "P": P}
        for h, S in sets.items():
            k = len(nb & S)
            z[f"cnt_{h}"] = k
            z[f"ratio_{h}"] = k / len(nb) if nb else 0.0
        rows.append(z)
    nodes = set(G.nodes)
    base = sets["0"]
    summary = {}
    for h in ("0", "1", "2", "3", "all"):
        S = sets[h]
        summary[h] = {
            "fraud_firms_in_exposure_set": len(S),
            "fraud_firms_in_graph": len(S & nodes),
            "additional_first_filing_firms_vs_h0": len(S - base),
            "additional_first_filing_firms_in_graph_vs_h0": len((S - base) & nodes),
        }
    return pd.DataFrame(rows), {"year": int(t), "prediction_date": str(P.date()), "windows": summary}


parts = Parallel(n_jobs=8)(delayed(snapshot)(t, P) for t, P in target)
rows = pd.concat([x[0] for x in parts], ignore_index=True)
snaps = [x[1] for x in parts]
rows = rows.sort_values(["year", "cik", "gvkey"], kind="mergesort").reset_index(drop=True)
ref = test.sort_values(["year", "cik", "gvkey"], kind="mergesort").reset_index(drop=True)
assert len(rows) == len(ref) == 14374
assert np.max(np.abs(rows.cnt_0.to_numpy() - ref.fraud_neighbor_cnt.to_numpy())) == 0
assert np.max(np.abs(rows.ratio_0.to_numpy() - ref.fraud_neighbor_ratio.to_numpy())) == 0

out = {
    "scope": {
        "sample": "pre-eligibility temporal mechanism panel, test fiscal years 2018-2020",
        "rows": len(rows),
        "snapshots": len(snaps),
        "graph_rule": "event year in [t-4,t], effective date <= P, feed file date <= P",
        "exposure_rule": "first fraud-flagged filing date < P+h calendar years; h=all uses completed-database membership",
        "first_filing_count_note": "Each admitted firm contributes one first qualifying fraud filing; added-firm and added-first-filing counts are therefore identical by construction.",
    },
    "known_answer_h0": {
        "max_abs_diff_count": float(np.max(np.abs(rows.cnt_0.to_numpy() - ref.fraud_neighbor_cnt.to_numpy()))),
        "max_abs_diff_ratio": float(np.max(np.abs(rows.ratio_0.to_numpy() - ref.fraud_neighbor_ratio.to_numpy()))),
        "status": "PASS",
    },
    "windows": {},
    "snapshot_details": snaps,
}
for h in ("1", "2", "3", "all"):
    add_global = [s["windows"][h]["additional_first_filing_firms_vs_h0"] for s in snaps]
    add_graph = [s["windows"][h]["additional_first_filing_firms_in_graph_vs_h0"] for s in snaps]
    changed_count = rows[f"cnt_{h}"].ne(rows.cnt_0)
    changed_ratio = rows[f"ratio_{h}"].ne(rows.ratio_0)
    out["windows"][h] = {
        "additional_first_filing_firms_per_snapshot": {
            "mean": float(np.mean(add_global)), "min": int(min(add_global)), "max": int(max(add_global)),
        },
        "additional_first_filing_firms_present_in_graph_per_snapshot": {
            "mean": float(np.mean(add_graph)), "min": int(min(add_graph)), "max": int(max(add_graph)),
        },
        "test_rows_count_changed_vs_h0": int(changed_count.sum()),
        "test_rows_ratio_changed_vs_h0": int(changed_ratio.sum()),
        "test_rows_either_exposure_changed_vs_h0": int((changed_count | changed_ratio).sum()),
    }

# Nested exposure sets imply nondecreasing changed-row counts. AUC itself need not be monotone.
changed = [out["windows"][h]["test_rows_either_exposure_changed_vs_h0"] for h in ("1", "2", "3", "all")]
assert changed == sorted(changed), changed
with OUT.open("w") as f:
    json.dump(out, f, indent=1, allow_nan=False)
print(json.dumps({"known_answer": out["known_answer_h0"], "windows": out["windows"]}, indent=1))
print(f"wrote {OUT}")
