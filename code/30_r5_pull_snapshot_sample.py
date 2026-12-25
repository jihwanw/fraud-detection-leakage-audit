#!/usr/bin/env python3
"""30_r5_pull_snapshot_sample.py — single-Duo pull of the readable Compustat Snapshot sample (snapsamp).

Pulls (a) WRDS column/table descriptions for snapsamp.wrds_csa_unrestated / _restated / _pit so the meaning of
'unrestated', 'restated', 'pit', fdate, pdate, pitdate1/2 is taken from vendor metadata; (b) the 27 Bao items
available in the sample (prcc_f is absent from the sample tables) plus keys from wrds_csa_unrestated and
wrds_csa_restated, INDL/STD/D/C rows. Output: data/snapsamp_csa.parquet, results/r5_snapsamp_metadata.json
"""
import io
import json
import os
import sys
import pandas as pd
sys.path.insert(0, os.path.expanduser("~/PhD/code"))  # policy-mandated single-attempt WRDS connector, outside the paper root by design
from wrds_connect_once import connect

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ITEMS = ["act", "ap", "at", "ceq", "che", "cogs", "csho", "dlc", "dltis", "dltt", "dp", "ib", "invt", "ivao",
         "ivst", "lct", "lt", "ni", "ppegt", "pstk", "re", "rect", "sale", "sstk", "txp", "txt", "xint"]
KEYS = ["gvkey", "indfmt", "datafmt", "consol", "popsrc", "curcd", "fyear", "datadate", "fdate", "pdate"]
meta, frames = {}, []
db = connect()
try:
    for t in ("wrds_csa_unrestated", "wrds_csa_restated", "wrds_csa_pit"):
        d = db.raw_sql(f"""select a.attname as col, d.description from pg_class c
                           join pg_namespace n on n.oid = c.relnamespace
                           left join pg_description d on d.objoid = c.oid
                           left join pg_attribute a on a.attrelid = c.oid and a.attnum = d.objsubid
                           where n.nspname = 'snapsamp' and c.relname = '{t}' and d.description is not null""")
        meta[t] = d.to_dict("records")
    cols = ", ".join(KEYS + ITEMS)
    # small per-year queries (the single 2003-2024 COPY timed out at 18:49 KST); on any failure stop, keep what we have
    for t in ("wrds_csa_unrestated", "wrds_csa_restated"):
        for fy in range(2003, 2025):
            sql = (f"select {cols} from snapsamp.{t} where fyear = {fy} and indfmt='INDL' and datafmt='STD' "
                   f"and popsrc='D' and consol='C'")
            try:
                df = db.raw_sql(sql, dtype={"gvkey": str})
            except Exception as e:  # no retry: record and stop pulling
                meta["pull_error"] = f"{t} fyear {fy}: " + str(e).splitlines()[0][:200]
                break
            df["source_table"] = t
            frames.append(df)
            print(t, fy, len(df), flush=True)
        if "pull_error" in meta:
            break
finally:
    db.close()
out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
out.to_parquet(os.path.join(BASE, "data", "snapsamp_csa.parquet"))
meta["rows"] = out.groupby("source_table").size().to_dict()
with open(os.path.join(BASE, "results", "r5_snapsamp_metadata.json"), "w") as fh:
    json.dump(meta, fh, indent=1, default=str)
print(json.dumps({k: (v if k == "rows" else [r for r in v if r["col"] in (None, "fdate", "pdate", "pitdate1", "pitdate2", "datafmt")])
                  for k, v in meta.items()}, indent=1, default=str))
