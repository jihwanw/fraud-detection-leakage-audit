#!/usr/bin/env python3
"""29_r5_wrds_vintage_probe2.py — second single-Duo WRDS probe (author present, 2026-12-23).

(1) read access to every table in schemas comp_pit, comp_pit_old, comp_urq, comp_urq_old;
(2) columns, row counts and distinct gvkeys of the readable snapsamp/compsamp_snapshot annual tables,
    and the gvkey list so overlap with the analysis panel is computed locally.
Read-only. Output: results/r5_wrds_vintage_probe2.json
"""
import json
import os
import sys
sys.path.insert(0, os.path.expanduser("~/PhD/code"))  # policy-mandated single-attempt WRDS connector, outside the paper root by design
from wrds_connect_once import connect

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "r5_wrds_vintage_probe2.json")
R = {"access": {}, "sample_tables": {}}
db = connect()
try:
    tabs = db.raw_sql("""select n.nspname as s, c.relname as t from pg_class c
                         join pg_namespace n on n.oid = c.relnamespace
                         where n.nspname in ('comp_pit','comp_pit_old','comp_urq','comp_urq_old')
                           and c.relkind in ('r','v','m','f') order by 1,2""")
    for r in tabs.itertuples():
        try:
            db.raw_sql(f'select 1 from "{r.s}"."{r.t}" limit 1')
            R["access"][f"{r.s}.{r.t}"] = "readable"
        except Exception as e:
            R["access"][f"{r.s}.{r.t}"] = str(e).splitlines()[0][:140]
    for s in ("snapsamp", "compsamp_snapshot"):
        for t in ("wrds_csa_unrestated", "wrds_csa_pit", "wrds_csa_restated"):
            cols = db.raw_sql(f"""select column_name from information_schema.columns
                                  where table_schema='{s}' and table_name='{t}' order by ordinal_position""")
            info = {"columns": cols.column_name.tolist()}
            info["rows"] = int(db.raw_sql(f"select count(*) as n from {s}.{t}").n[0])
            if "gvkey" in info["columns"]:
                g = db.raw_sql(f"select distinct gvkey from {s}.{t}")
                info["n_gvkey"] = int(len(g))
                info["gvkeys"] = sorted(g.gvkey.astype(str).tolist())
            R["sample_tables"][f"{s}.{t}"] = info
finally:
    db.close()
with open(OUT, "w") as fh:
    json.dump(R, fh, indent=1, default=str)
print(json.dumps({"access": R["access"],
                  "sample": {k: {kk: (vv if kk != "gvkeys" else len(vv)) for kk, vv in v.items() if kk != "columns"}
                             for k, v in R["sample_tables"].items()}}, indent=1))
