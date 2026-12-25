#!/usr/bin/env python3
"""33_r5_first_reported_comparison.py — as-first-reported financial items from the SEC Financial Statement Data
Sets (extracted on EC2 by 32_r5_sec_fsds_extract_ec2.py, copied to data/sec_fsds/) compared with comp.funda.

Rules (pre-specified 2026-12-23, before the comparison was run; see PREREG_R5_corrected_design.md addendum):
- Original filing for (cik, period): the earliest-filed submission with form 10-K or 10-KT (amendments excluded).
- Value: NUM row of that submission with ddate == period; qtrs 0 for balance-sheet items, 4 for flow items;
  if one tag has several distinct values in the submission the tag is treated as missing.
- Item value: first available tag in the item's priority list (MAP); USD and shares divided by 1e6 to match
  comp.funda units (USD millions, millions of shares; verified in data 2026-11-11, see WRDS memory note).
- Match to comp.funda on cik and fiscal-year-end month (period is rounded to month end per SEC documentation).
- Mapping validity: an item is ACCEPTED if, in matched firm years without any feed-39 restated period overlapping
  the fiscal year, |SEC - funda| <= max(0.5, 1% of |funda|) in at least 80% of firm years with both values.
Output: results/r5_first_reported.json, data/fin_first_reported.parquet (gvkey, fyear, items, source flags)
"""
import glob
import json
import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_common import BASE, DATA, build_panel

MAP = {  # item: (qtrs, [tags in priority order])
    "act": (0, ["AssetsCurrent"]),
    "ap": (0, ["AccountsPayableCurrent", "AccountsPayableTradeCurrent", "AccountsPayableAndAccruedLiabilitiesCurrent"]),
    "at": (0, ["Assets"]),
    "ceq": (0, ["StockholdersEquity"]),
    "che": (0, ["CashCashEquivalentsAndShortTermInvestments", "CashAndCashEquivalentsAtCarryingValue", "Cash",
                "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"]),
    "cogs": (4, ["CostOfGoodsAndServicesSold", "CostOfRevenue", "CostOfGoodsSold", "CostOfServices"]),
    "csho": (0, ["CommonStockSharesOutstanding"]),
    "dlc": (0, ["DebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent", "LongTermDebtCurrent", "ShortTermBorrowings"]),
    "dltis": (4, ["ProceedsFromIssuanceOfLongTermDebt", "ProceedsFromIssuanceOfDebt"]),
    "dltt": (0, ["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations"]),
    "dp": (4, ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization", "DepreciationAmortizationAndAccretionNet"]),
    "ib": (4, ["IncomeLossFromContinuingOperations", "NetIncomeLoss"]),
    "invt": (0, ["InventoryNet"]),
    "ivao": (0, ["LongTermInvestments", "OtherLongTermInvestments"]),
    "ivst": (0, ["ShortTermInvestments", "AvailableForSaleSecuritiesCurrent", "MarketableSecuritiesCurrent"]),
    "lct": (0, ["LiabilitiesCurrent"]),
    "lt": (0, ["Liabilities"]),
    "ni": (4, ["NetIncomeLoss", "ProfitLoss"]),
    "ppegt": (0, ["PropertyPlantAndEquipmentGross"]),
    "pstk": (0, ["PreferredStockValue"]),
    "re": (0, ["RetainedEarningsAccumulatedDeficit"]),
    "rect": (0, ["AccountsReceivableNetCurrent", "ReceivablesNetCurrent"]),
    "sale": (4, ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet", "SalesRevenueGoodsNet"]),
    "sstk": (4, ["ProceedsFromIssuanceOfCommonStock"]),
    "txp": (0, ["TaxesPayableCurrent", "AccruedIncomeTaxesCurrent"]),
    "txt": (4, ["IncomeTaxExpenseBenefit"]),
    "xint": (4, ["InterestExpense", "InterestExpenseDebt"]),
}
ACCEPT_SHARE = 0.80
SRC = os.path.join(DATA, "sec_fsds")

sub = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{SRC}/*_sub.parquet"))], ignore_index=True)
num = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{SRC}/*_num.parquet"))], ignore_index=True)
sub = sub.drop_duplicates("adsh")
orig = sub[sub.form.isin(["10-K", "10-KT"])].copy()
orig["cik"] = orig.cik.astype(int)
orig = orig.sort_values(["cik", "period", "filed", "accepted"]).drop_duplicates(["cik", "period"], keep="first")
amd = sub[sub.form.isin(["10-K/A", "10-KT/A"])].copy()
amd["cik"] = amd.cik.astype(int)
n_amend = amd.groupby(["cik", "period"]).size()
num = num[num.adsh.isin(set(orig.adsh))].copy()
num = num.merge(orig[["adsh", "period"]], on="adsh")
num = num[num.ddate == num.period]
num["value"] = pd.to_numeric(num.value, errors="coerce")
nun = num.groupby(["adsh", "tag", "qtrs"]).value.nunique()
amb = nun[nun > 1].index
num = num.set_index(["adsh", "tag", "qtrs"]).drop(index=amb, errors="ignore").reset_index()
val = num.groupby(["adsh", "tag", "qtrs"]).value.first()

rows = []
for r in orig.itertuples():
    rows.append((r.adsh, r.cik, r.period, r.filed))
fr = pd.DataFrame(rows, columns=["adsh", "cik", "period", "filed"])
for item, (q, tags) in MAP.items():
    out = pd.Series(np.nan, index=fr.index)
    tagused = pd.Series(None, index=fr.index, dtype=object)
    for tag in tags:
        s = val.xs((tag, str(q)), level=("tag", "qtrs"), drop_level=True) if (tag, str(q)) in val.index.droplevel(0) else None
        if s is None:
            continue
        v = fr.adsh.map(s)
        fill = out.isna() & v.notna()
        out[fill] = v[fill]
        tagused[fill] = tag
    fr["sec_" + item] = out / 1e6
    fr["tag_" + item] = tagused
fr["ym"] = fr.period.str[:6]

# comp.funda (raw, before scaling) and panel keys
raw = pd.read_parquet(f"{DATA}/funda_bao.parquet")
raw["cik"] = pd.to_numeric(raw.cik, errors="coerce")
raw = raw.dropna(subset=["cik"]).sort_values(["gvkey", "fyear"]).drop_duplicates(["gvkey", "fyear"], keep="last")
raw["cik"] = raw.cik.astype(int)
raw["ym"] = pd.to_datetime(raw.datadate).dt.strftime("%Y%m")
m, _ = build_panel()
m["any_res"] = False
res = pd.read_parquet(f"{DATA}/restatements.parquet")
res["cik"] = pd.to_numeric(res.company_fkey, errors="coerce")
res = res.dropna(subset=["cik", "res_begin_date", "res_end_date"])
anyres = {}
for r in res.itertuples():
    anyres.setdefault(int(r.cik), []).append((pd.Timestamp(r.res_begin_date), pd.Timestamp(r.res_end_date)))
m["any_res"] = [any(b <= D and e > D - pd.DateOffset(years=1) for b, e in anyres.get(int(c), ()))
                for c, D in zip(m.cik, m.datadate)]
keys = m[["gvkey", "year", "rev", "any_res"]].rename(columns={"year": "fyear"})
j = raw.merge(keys, on=["gvkey", "fyear"], how="inner").merge(fr.drop(columns=["adsh"]), on=["cik", "ym"], how="left")
assert len(j) == 95311, len(j)
j["sec_matched"] = j.period.notna()
j["group"] = np.where(j.rev.notna(), "fraud_positive", np.where(j.any_res, "other_restated_period", "no_restatement"))

R = {"sub_10k_original": int(len(orig)), "panel_rows": int(len(j)),
     "panel_rows_fyear_ge_2009": int((j.fyear >= 2009).sum()),
     "panel_rows_matched_to_sec": int(j.sec_matched.sum()), "ambiguous_tag_values_dropped": int(len(amb)),
     "matched_by_group": j[j.sec_matched].group.value_counts().to_dict(), "items": {}}


def agree(a, b):
    return (a - b).abs() <= np.maximum(0.5, 0.01 * b.abs())


accepted = []
for item in MAP:
    both = j.sec_matched & j["sec_" + item].notna() & j[item].notna()
    ok = agree(j["sec_" + item], j[item].astype(float))
    d = {"both_available": int(both.sum())}
    for g in ("no_restatement", "other_restated_period", "fraud_positive"):
        sel = both & (j.group == g)
        d[g] = {"n": int(sel.sum()), "agree_share": float(ok[sel].mean()) if sel.sum() else None}
    d["accepted"] = bool(d["no_restatement"]["n"] >= 500 and d["no_restatement"]["agree_share"] >= ACCEPT_SHARE)
    d["tag_counts"] = j.loc[both, "tag_" + item].value_counts().to_dict()
    if d["accepted"]:
        accepted.append(item)
    R["items"][item] = d
R["accepted_items"] = accepted
# firm-year level: any accepted item differs
diff_any = pd.Series(False, index=j.index)
cmp_any = pd.Series(False, index=j.index)
for item in accepted:
    both = j.sec_matched & j["sec_" + item].notna() & j[item].notna()
    diff_any |= both & ~agree(j["sec_" + item], j[item].astype(float))
    cmp_any |= both
R["firm_year_share_any_accepted_item_differs"] = {
    g: {"n": int((cmp_any & (j.group == g)).sum()),
        "share": float(diff_any[cmp_any & (j.group == g)].mean())} for g in ("no_restatement", "other_restated_period", "fraud_positive")}
comparable_rows = int(cmp_any.sum())
comparable_pos = int((cmp_any & (j.group == "fraud_positive")).sum())
R["comparison_flow"] = {
    "matched_original_filing_rows": int(j.sec_matched.sum()),
    "matched_original_filing_positives": int((j.sec_matched & (j.group == "fraud_positive")).sum()),
    "at_least_one_accepted_item_comparable_rows": comparable_rows,
    "at_least_one_accepted_item_comparable_positives": comparable_pos,
    "matched_but_no_accepted_item_comparable_rows": int(j.sec_matched.sum()) - comparable_rows,
    "matched_but_no_accepted_item_comparable_positives": int((j.sec_matched & (j.group == "fraud_positive")).sum()) - comparable_pos
}
R["amended_10k_exists_share_by_group"] = {
    g: float(j[j.sec_matched & (j.group == g)].apply(lambda r: (r.cik, r.period) in n_amend.index, axis=1).mean())
    for g in ("no_restatement", "other_restated_period", "fraud_positive")}

out = j[["gvkey", "fyear"]].copy()
out["sec_filed_date"] = pd.to_datetime(j["filed"], errors="coerce")
out["sec_period"] = j["period"]
for item in accepted:
    use = j.sec_matched & j["sec_" + item].notna()
    out[item + "_fr"] = np.where(use, j["sec_" + item], np.nan)
out["sec_matched"] = j.sec_matched.values
out.to_parquet(f"{DATA}/fin_first_reported.parquet")
with open(os.path.join(BASE, "results", "r5_first_reported.json"), "w") as fh:
    json.dump(R, fh, indent=1, allow_nan=False, default=int)
print(json.dumps({k: v for k, v in R.items() if k != "items"}, indent=1, default=int))
for k, v in R["items"].items():
    print(k, v["accepted"], v["both_available"], {g: (v[g]["n"], None if v[g]["agree_share"] is None else round(v[g]["agree_share"], 3))
                                                  for g in ("no_restatement", "other_restated_period", "fraud_positive")})
