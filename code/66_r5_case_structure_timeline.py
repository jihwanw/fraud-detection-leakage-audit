#!/usr/bin/env python3
"""Count distinct primary positive cases and create one anonymised dated timeline.

Inputs and field meanings are already frozen in the R5 interface cards. The script
uses the exact canonical panel and the same at-risk, prediction-date and three-year
label rule as the primary estimator. It writes no firm, person or filing identifier.
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

B = Path(__file__).resolve().parent.parent
PANEL = B / "data/r5_canonical_panel.parquet"
REST = B / "data/restatements.parquet"
DIRECTORS = B / "data/directors.parquet"
FUNDA = B / "data/funda_bao.parquet"
OUT = B / "results/r5_case_structure_timeline.json"

p = pd.read_parquet(PANEL)
for c in ("datadate", "P", "rev"):
    p[c] = pd.to_datetime(p[c], errors="coerce")
p["cik"] = pd.to_numeric(p["cik"], errors="coerce").astype("Int64")
p["year"] = pd.to_numeric(p["year"], errors="coerce").astype(int)
primary = p[
    p["eligible_at_P"].eq(1)
    & p["year"].between(2012, 2020)
    & p["rev"].notna()
    & (p["rev"] <= p["P"] + pd.DateOffset(years=3))
].copy()
assert len(primary) == 104
assert (primary["rev"] > primary["P"]).all()

r = pd.read_parquet(REST)
r["cik"] = pd.to_numeric(r["company_fkey"], errors="coerce").astype("Int64")
for c in ("file_date", "res_begin_date", "res_end_date"):
    r[c] = pd.to_datetime(r[c], errors="coerce")
r = r[
    r["res_fraud"].eq(1)
    & r["cik"].notna()
    & r[["file_date", "res_begin_date", "res_end_date"]].notna().all(axis=1)
].copy()

matched_first_records: set[tuple[int, str, str, str]] = set()
for row in primary.itertuples(index=False):
    start = row.datadate - pd.DateOffset(years=1)
    z = r[
        r["cik"].eq(row.cik)
        & (r["res_begin_date"] <= row.datadate)
        & (r["res_end_date"] > start)
        & (r["file_date"] > row.P)
        & (r["file_date"] <= row.P + pd.DateOffset(years=3))
    ]
    assert len(z) > 0
    first = z["file_date"].min()
    assert first == row.rev
    for x in z[z["file_date"].eq(first)].itertuples(index=False):
        matched_first_records.add((
            int(x.cik),
            x.file_date.date().isoformat(),
            x.res_begin_date.date().isoformat(),
            x.res_end_date.date().isoformat(),
        ))

# Find a deterministic positive row that illustrates both available and excluded
# board-event records under the exact effective-date and feed-file-date rule.
d = pd.read_parquet(DIRECTORS)
d["cik"] = pd.to_numeric(d["company_fkey"], errors="coerce").astype("Int64")
d["eff"] = pd.to_datetime(d["eff_date"], errors="coerce")
d["filed"] = pd.to_datetime(d["file_date"], errors="coerce")
d = d[d["is_bdmem_pers"].eq(1) & d["cik"].notna() & d["eff"].notna() & d["filed"].notna()].copy()
d["event_year"] = d["eff"].dt.year

def event_counts(row):
    z = d[
        d["cik"].eq(row.cik)
        & d["event_year"].between(row.year - 4, row.year)
        & (d["eff"] <= row.P)
    ]
    available = int((z["filed"] <= row.P).sum())
    excluded_late_file = int((z["filed"] > row.P).sum())
    return available, excluded_late_file

chosen = None
for row in primary.sort_values(["year", "cik", "gvkey"], kind="mergesort").itertuples(index=False):
    a, x = event_counts(row)
    if a > 0 and x > 0:
        chosen = (row, a, x)
        break
if chosen is None:
    for row in primary.sort_values(["year", "cik", "gvkey"], kind="mergesort").itertuples(index=False):
        a, x = event_counts(row)
        if a > 0:
            chosen = (row, a, x)
            break
assert chosen is not None
row, available, excluded_late_file = chosen
cutoff = p[p["eligible_at_P"].eq(1) & p["year"].eq(row.year)]["P"].min()
assert pd.notna(cutoff) and cutoff <= row.P < row.rev <= row.P + pd.DateOffset(years=3)

# A separate anonymised board-event record illustrates why the feed file date is
# capped in addition to the effective date.
board_example = None
for q in p.sort_values(["year", "cik", "gvkey"], kind="mergesort").itertuples(index=False):
    z = d[
        d["cik"].eq(q.cik)
        & d["event_year"].between(q.year - 4, q.year)
        & (d["eff"] <= q.P)
        & (d["filed"] > q.P)
    ].sort_values(["eff", "filed"], kind="mergesort")
    if len(z):
        e = z.iloc[0]
        board_example = {
            "fiscal_year": int(q.year),
            "prediction_date": q.P.date().isoformat(),
            "effective_date": e["eff"].date().isoformat(),
            "feed_file_date": e["filed"].date().isoformat(),
            "days_file_after_prediction": int((e["filed"] - q.P).days),
            "identifier_policy": "firm and person identifiers omitted",
        }
        break
assert board_example is not None and board_example["days_file_after_prediction"] > 0

f = pd.read_parquet(FUNDA)
f["cik_numeric"] = pd.to_numeric(f["cik"], errors="coerce")
f = f.dropna(subset=["cik_numeric"]).sort_values(["gvkey", "fyear"], kind="mergesort").drop_duplicates(["gvkey", "fyear"], keep="last")
assets = pd.to_numeric(f["at"], errors="coerce")
asset_check = {
    "post_cik_dedup_rows": int(len(f)),
    "missing_total_assets": int(assets.isna().sum()),
    "zero_total_assets": int(assets.eq(0).sum()),
    "negative_total_assets": int(assets.lt(0).sum()),
}
assert asset_check["missing_total_assets"] == asset_check["zero_total_assets"] == asset_check["negative_total_assets"] == 0

out = {
    "definition": "primary exact-P at-risk positives, fiscal years 2012-2020, common maximum detection lag 3 years",
    "positive_firm_years": int(len(primary)),
    "distinct_positive_firms": int(primary["cik"].nunique()),
    "distinct_first_revelations": int(primary[["cik", "rev"]].drop_duplicates().shape[0]),
    "distinct_first_revelation_records": int(len(matched_first_records)),
    "financial_denominator_check": asset_check,
    "anonymised_board_event": board_example,
    "anonymised_timeline": {
        "fiscal_year": int(row.year),
        "fiscal_year_end": row.datadate.date().isoformat(),
        "prediction_date": row.P.date().isoformat(),
        "test_year_training_cutoff": cutoff.date().isoformat(),
        "first_qualifying_filing": row.rev.date().isoformat(),
        "days_prediction_to_filing": int((row.rev - row.P).days),
        "available_board_events_for_focal_firm": available,
        "events_excluded_only_by_feed_file_date": excluded_late_file,
        "identifier_policy": "firm and person identifiers omitted",
    },
}
OUT.write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
