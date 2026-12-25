#!/usr/bin/env python3
"""40_r5_alternative_labels.py — broad and AAER-associated outcomes under the R5 primary design (seed ensemble).

broad: restatements with res_fraud = 1 or res_sec_investigation = 1 (as R4 label_broad).
AAER-associated: accounting restatements (res_accounting = 1) of registrants matched to a public SEC AAER respondent
by the R4 name rule (code/15_final_referee.py l.174-199). The SEC company-ticker file is fetched once and saved with
its date to data/sec_company_tickers_<date>.json so the match is reproducible (R4 fetched it live and did not save it).
Output: results/r5_alternative_labels.json
"""
import datetime
import json
import os
import re
import sys
import urllib.request
import pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_common import BASE, DATA, NET4, annual, auc, boot_delta, build_panel, ensemble

today = datetime.date.today().isoformat()
tp = os.path.join(DATA, f"sec_company_tickers_{today}.json")
if not os.path.exists(tp):
    req = urllib.request.Request("https://www.sec.gov/files/company_tickers.json",
                                 headers={"User-Agent": "Jihwan Woo research jihwan.woo@gmail.com"})
    open(tp, "wb").write(urllib.request.urlopen(req, timeout=60).read())
tick = json.load(open(tp))
comp = pd.DataFrame(tick).T
comp["norm"] = (comp.title.str.upper().str.replace(r"[^A-Z0-9 ]", "", regex=True)
                .str.replace(r"\b(INC|CORP|CO|LTD|LLC|PLC|THE|COMPANY|CORPORATION|"
                             r"INCORPORATED|HOLDINGS?|GROUP)\b", "", regex=True).str.strip())
comp = comp[comp.norm.str.len() >= 5]
name2cik = dict(zip(comp.norm, comp.cik_str.astype(int)))


def norm(s):
    s = re.sub(r"\(.*?\)", "", s.upper())
    s = re.sub(r"[^A-Z0-9 ]", "", s)
    s = re.sub(r"\b(INC|CORP|CO|LTD|LLC|PLC|THE|COMPANY|CORPORATION|INCORPORATED|HOLDINGS?|GROUP)\b", "", s)
    return s.strip()


aaer = pd.read_parquet(f"{DATA}/aaer_public.parquet")
aaer_ciks, hits = set(), set()
for r in aaer.itertuples():
    nn = norm(r.respondent)
    for cand, cik in name2cik.items():
        if cand and cand in nn:
            aaer_ciks.add(cik)
            hits.add(r.aaer)
LABELS = {"broad": lambda res: res[(res.res_fraud == 1) | (res.res_sec_investigation == 1)],
          "aaer_associated": lambda res: res[(res.res_accounting == 1) & res.cik.isin(aaer_ciks)]}
R = {"ticker_file": os.path.basename(tp), "aaer_releases": int(len(aaer)), "aaer_matched_releases": len(hits),
     "aaer_matched_firms": len(aaer_ciks), "r4_reported_matched_firms": 235, "r4_reported_matched_releases": 433}
res_for_overlap = pd.read_parquet(f"{DATA}/restatements.parquet")
res_for_overlap["cik"] = pd.to_numeric(res_for_overlap.company_fkey, errors="coerce")
matched = set(aaer_ciks)
fraud_firms = set(res_for_overlap.loc[res_for_overlap.res_fraud == 1, "cik"].dropna().astype(int))
accounting_firms = set(res_for_overlap.loc[res_for_overlap.res_accounting == 1, "cik"].dropna().astype(int))
R["aaer_matched_firms_with_fraud_flag"] = len(matched & fraud_firms)
R["aaer_matched_firms_with_accounting_restatement"] = len(matched & accounting_firms)
R["aaer_share_with_fraud_flag"] = len(matched & fraud_firms) / len(matched)
R["aaer_share_with_accounting_restatement"] = len(matched & accounting_firms) / len(matched)
for lab, sel in LABELS.items():
    m, FEAT = build_panel(res_select=sel)
    ex = pd.read_parquet(f"{DATA}/network_panel_exact_p.parquet")
    m = m.merge(ex[["gvkey", "cik", "year", "P", "degree_exact", "pagerank_exact",
                    "fraud_neighbor_cnt_exact", "fraud_neighbor_ratio_exact"]],
                on=["gvkey", "cik", "year", "P"], how="left", validate="one_to_one")
    for old, new in zip(NET4, ["degree_exact", "pagerank_exact", "fraud_neighbor_cnt_exact", "fraud_neighbor_ratio_exact"]):
        m[old] = m[new]
    m = m.sort_values(["year", "cik", "gvkey"], kind="mergesort").reset_index(drop=True)
    # Outcome-specific at-risk eligibility: no selected event overlapping the fiscal year was filed by P.
    rr = pd.read_parquet(f"{DATA}/restatements.parquet")
    rr["cik"] = pd.to_numeric(rr.company_fkey, errors="coerce")
    rr = sel(rr.dropna(subset=["cik", "res_begin_date", "res_end_date"]).copy())
    rr["b"] = pd.to_datetime(rr.res_begin_date); rr["e"] = pd.to_datetime(rr.res_end_date); rr["fd"] = pd.to_datetime(rr.file_date)
    by = {}
    for z in rr.itertuples(): by.setdefault(int(z.cik), []).append((z.b, z.e, z.fd))
    eligible = pd.Series([not any(b <= D and e > D - pd.DateOffset(years=1) and fd <= P for b, e, fd in by.get(int(c), ()))
                          for c, D, P in zip(m.cik, m.datadate, m.P)], index=m.index)
    fr = Parallel(n_jobs=10)(delayed(annual)(m, {"FIN": FEAT, "FIN+NET4": FEAT + NET4}, s, 3, eligible, None, True) for s in range(10))
    E = ensemble(fr, ["FIN", "FIN+NET4"])
    R[lab] = {"positives_all_years": int(m.rev.notna().sum()), "eligible_panel_rows": int(eligible.sum()),
              "excluded_known_rows": int((~eligible).sum()), "test_pos": int(E.y.sum()),
              "auc": {k: auc(E, k) for k in ("FIN", "FIN+NET4")}, "net4_vs_fin": boot_delta(E, "FIN+NET4", "FIN")}
    print(lab, R[lab]["test_pos"], R[lab]["auc"], round(R[lab]["net4_vs_fin"]["delta"], 4), flush=True)
json.dump(R, open(os.path.join(BASE, "results", "r5_alternative_labels.json"), "w"), indent=1, allow_nan=False)
print(json.dumps({k: v for k, v in R.items() if not isinstance(v, dict)}, indent=1))
