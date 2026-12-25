#!/usr/bin/env python3
"""42_r5_exact_date_network.py — rebuild NET4/NET7 at each firm-year prediction date P.

For each distinct (calendar year t=fyear, prediction date P=datadate+90d):
- active board events have event year in [t-4,t], exact eff_date <= P, and feed file_date <= P (conservative public-availability rule);
- fraud exposure uses exact first fraud filing date < P;
- fraud-associated persons have an origin link no later than that origin's first fraud filing and that filing < P.
A firm not present in the snapshot receives zero network features on the fixed 95,311-row panel.
Also marks firm years with any overlapping fraud-flagged restatement filed on/before P (`known_overlap_at_P`).
Control: every event used in every snapshot satisfies both date bounds; December-row differences from the annual graph are reported, not assumed zero.
Outputs: data/network_panel_exact_p.parquet; results/r5_exact_network_build.json.
"""
import json
import os
import sys
import numpy as np
import pandas as pd
import networkx as nx
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_common import BASE, DATA, build_panel

OUTP = os.path.join(DATA, "network_panel_exact_p.parquet")
OUTJ = os.path.join(BASE, "results", "r5_exact_network_build.json")
m, _ = build_panel()

# Exact director events, same name rule and event-year lower bound as the annual graph.
d = pd.read_parquet(f"{DATA}/directors.parquet")
d = d[d.is_bdmem_pers == 1].copy()
d["name"] = (d.first_name.fillna("") + "|" + d.middle_name.fillna("") + "|" + d.last_name.fillna("")).str.upper().str.strip()
d = d[d.first_name.notna() & d.last_name.notna()].copy()
d["eff"] = pd.to_datetime(d.eff_date)
d["filed"] = pd.to_datetime(d.file_date)
d = d.dropna(subset=["eff", "filed"])
d["event_year"] = d.eff.dt.year.astype(int)
d["cik"] = pd.to_numeric(d.company_fkey, errors="coerce")
d = d.dropna(subset=["cik"])
d["cik"] = d.cik.astype(int)
d["avail"] = d[["eff", "filed"]].max(axis=1)
d = d[["cik", "name", "eff", "filed", "avail", "event_year"]].drop_duplicates()

res = pd.read_parquet(f"{DATA}/restatements.parquet")
res["cik"] = pd.to_numeric(res.company_fkey, errors="coerce")
res["fd"] = pd.to_datetime(res.file_date)
res["bd"] = pd.to_datetime(res.res_begin_date)
res["ed"] = pd.to_datetime(res.res_end_date)
fraud = res[(res.res_fraud == 1) & res.cik.notna() & res.fd.notna()].copy()
first_reveal = fraud.groupby("cik").fd.min()

# Earliest observed link of each person to each fraud firm, for the NET7 director feature.
first_link = d.groupby(["name", "cik"], as_index=False).avail.min()
first_link = first_link.merge(first_reveal.rename("reveal"), left_on="cik", right_index=True, how="inner")
first_link = first_link[first_link.avail <= first_link.reveal]

keys = m[["year", "P"]].drop_duplicates().sort_values(["year", "P"])
target = {(int(t), pd.Timestamp(P)): g[["gvkey", "cik", "year", "P"]].copy()
          for (t, P), g in m.groupby(["year", "P"], sort=False)}


def snapshot(t, P):
    active = d[(d.event_year >= t - 4) & (d.event_year <= t) & (d.eff <= P) & (d.filed <= P)]
    assert (active.eff <= P).all() and (active.filed <= P).all()
    by = active.groupby("name").cik.apply(lambda s: list(set(s)))
    by = by[by.str.len() >= 2]
    G = nx.Graph()
    G.add_nodes_from(active.cik.unique())
    for comps in by:
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                G.add_edge(comps[i], comps[j])
    deg = dict(G.degree())
    pr = nx.pagerank(G) if G.number_of_edges() else {}
    past = set(first_reveal[first_reveal < P].index)
    assoc = set(first_link.loc[first_link.reveal < P, "name"])
    boards = active.groupby("cik").name.apply(set)
    rows = []
    for r in target[(t, P)].itertuples(index=False):
        node = int(r.cik)
        if node in G:
            nb = set(G.neighbors(node))
            two = set()
            for n in nb:
                two.update(G.neighbors(n))
            two.discard(node); two.difference_update(nb)
            board = boards.get(node, set())
            k = len(nb & past); kd = len(board & assoc)
            vals = (deg.get(node, 0), pr.get(node, 0.0), k, k / len(nb) if nb else 0.0,
                    len(two & past) / len(two) if two else 0.0, kd, kd / len(board) if board else 0.0, 1)
        else:
            vals = (0, 0.0, 0, 0.0, 0.0, 0, 0.0, 0)
        rows.append((r.gvkey, int(r.cik), t, P, *vals))
    frame = pd.DataFrame(rows, columns=["gvkey", "cik", "year", "P", "degree_exact", "pagerank_exact",
                                        "fraud_neighbor_cnt_exact", "fraud_neighbor_ratio_exact", "fraud_2hop_ratio_exact",
                                        "fraud_dir_cnt_exact", "fraud_dir_share_exact", "node_exact"])
    control = {"year": int(t), "prediction_date": str(P.date()), "events_used": int(len(active)),
               "effective_date_violations": int((active.eff > P).sum()),
               "file_date_violations": int((active.filed > P).sum())}
    return frame, control

parts = Parallel(n_jobs=8, verbose=10)(delayed(snapshot)(int(r.year), pd.Timestamp(r.P)) for r in keys.itertuples(index=False))
frames = [x[0] for x in parts]
snapshot_controls = [x[1] for x in parts]
out = pd.concat(frames, ignore_index=True).sort_values(["year", "cik", "gvkey"], kind="mergesort").reset_index(drop=True)
assert len(out) == len(m)
assert (out[["gvkey", "cik", "year"]].values == m[["gvkey", "cik", "year"]].values).all()

# Already revealed overlapping fraud period at P (not at risk for a first hidden revelation of that period).
by_cik = {}
for r in fraud.dropna(subset=["bd", "ed"]).itertuples():
    by_cik.setdefault(int(r.cik), []).append((r.bd, r.ed, r.fd))
out["known_overlap_at_P"] = [int(any(b <= D and e > D - pd.DateOffset(years=1) and fd <= P
                                           for b, e, fd in by_cik.get(int(c), ())))
                              for c, D, P in zip(m.cik, m.datadate, m.P)]
out.to_parquet(OUTP, index=False)

annual = pd.read_parquet(f"{DATA}/network_panel_ext.parquet")
annual["cik"] = pd.to_numeric(annual.company_fkey, errors="coerce")
chk = m[["gvkey", "cik", "year", "datadate"]].merge(annual[["cik", "year", "degree", "pagerank"]], on=["cik", "year"], how="left")
chk = chk.merge(out[["gvkey", "year", "degree_exact", "pagerank_exact", "known_overlap_at_P"]], on=["gvkey", "year"])
dec = chk.datadate.dt.month == 12
max_pr_dec = float((chk.loc[dec, "pagerank"] - chk.loc[dec, "pagerank_exact"]).abs().max())
max_deg_dec = float((chk.loc[dec, "degree"] - chk.loc[dec, "degree_exact"]).abs().max())
# The conservative public-availability rule also requires file_date <= P, so annual-graph identity is not expected.
primary_test = out.year.between(2012, 2020)
R = {"panel_rows": int(len(out)), "snapshots": int(len(keys)), "exact_nodes": int(out.node_exact.sum()),
     "availability_rule": "eff_date <= P and file_date <= P",
     "snapshot_availability_control": {"snapshots_checked": len(snapshot_controls),
                                       "effective_date_violations": sum(x["effective_date_violations"] for x in snapshot_controls),
                                       "file_date_violations": sum(x["file_date_violations"] for x in snapshot_controls),
                                       "status": "PASS" if all(x["effective_date_violations"] == 0 and x["file_date_violations"] == 0 for x in snapshot_controls) else "FAIL"},
     "snapshot_availability_details": snapshot_controls,
     "rows_structural_feature_changed": int(((chk.degree != chk.degree_exact) | ((chk.pagerank - chk.pagerank_exact).abs() > 1e-12)).sum()),
     "december_rows": int(dec.sum()), "december_max_degree_diff": max_deg_dec, "december_max_pagerank_diff": max_pr_dec,
     "known_overlap_rows_all": int(out.known_overlap_at_P.sum()),
     "known_overlap_rows_primary_test": int(out.loc[primary_test.values, "known_overlap_at_P"].sum())}
assert R["snapshot_availability_control"]["status"] == "PASS"
json.dump(R, open(OUTJ, "w"), indent=1, allow_nan=False)
print(json.dumps(R, indent=1))
