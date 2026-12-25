#!/usr/bin/env python3
"""28_r5_wrds_vintage_probe.py — R5 Reviewer 3 item 3 (data vintage). ONE WRDS connection (single Duo push).

Read-only probe: (1) which WRDS schemas/tables look like Compustat point-in-time products ('snap' in the name)
and whether this account can read them; (2) the WRDS column descriptions of comp.funda datafmt/indfmt and of any
snapshot table, so the vintage statement is written from vendor metadata rather than memory.
No data pull. Output: results/r5_wrds_vintage_probe.json
"""
import json
import os
import sys
sys.path.insert(0, os.path.expanduser("~/PhD/code"))  # policy-mandated single-attempt WRDS connector, outside the paper root by design
from wrds_connect_once import connect

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "r5_wrds_vintage_probe.json")
R = {}
db = connect()
try:
    sch = db.raw_sql("select nspname from pg_namespace where nspname ilike '%%snap%%' or nspname ilike '%%comp%%' order by 1")
    R["schemas"] = sch.nspname.tolist()
    tabs = db.raw_sql("""select n.nspname as s, c.relname as t, c.relkind as k
                         from pg_class c join pg_namespace n on n.oid = c.relnamespace
                         where (n.nspname ilike '%%snap%%' or c.relname ilike '%%snap%%')
                           and c.relkind in ('r','v','m','f') order by 1, 2""")
    R["snapshot_like_tables"] = tabs.to_dict("records")
    access = {}
    for r in tabs.itertuples():
        try:
            db.raw_sql(f'select 1 from "{r.s}"."{r.t}" limit 1')
            access[f"{r.s}.{r.t}"] = "readable"
        except Exception as e:  # permission errors are data, not retries
            access[f"{r.s}.{r.t}"] = type(e).__name__ + ": " + str(e).splitlines()[0][:160]
            db.connection.rollback() if hasattr(db.connection, "rollback") else None
    R["access"] = access
    desc = db.raw_sql("""select c.relname as t, a.attname as col, d.description
                         from pg_description d
                         join pg_class c on c.oid = d.objoid
                         join pg_namespace n on n.oid = c.relnamespace
                         left join pg_attribute a on a.attrelid = c.oid and a.attnum = d.objsubid
                         where n.nspname = 'comp' and c.relname = 'funda'
                           and a.attname in ('datafmt','indfmt','popsrc','consol','acctstd','upd','final','rp')""")
    R["comp_funda_column_descriptions"] = desc.to_dict("records")
    vals = db.raw_sql("select datafmt, count(*) as n from comp.funda where fyear between 2004 and 2024 group by 1 order by 2 desc")
    R["comp_funda_datafmt_counts_2004_2024"] = vals.to_dict("records")
finally:
    db.close()
with open(OUT, "w") as fh:
    json.dump(R, fh, indent=2, default=str)
print(json.dumps(R, indent=1, default=str))
