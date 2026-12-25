#!/usr/bin/env python3
"""32_r5_sec_fsds_extract_ec2.py — runs on EC2 (ec2-jei). Public data only.

Downloads the SEC Financial Statement Data Sets (DERA; https://www.sec.gov/data-research/sec-markets-data/
financial-statement-data-sets; documentation financial-statement-data-sets.pdf read 2026-12-23) quarter by quarter,
reads sub.txt and num.txt directly from each zip, and keeps:
  SUB: form in {10-K, 10-K/A, 10-KT, 10-KT/A}; fields adsh, cik, form, period, fy, fp, filed, accepted, prevrpt, fye
  NUM: rows of kept submissions with a candidate us-gaap tag (TAGS below), standard taxonomy (version starts 'us-gaap'),
       coreg NULL (consolidated entity, per documentation), segments NULL (no axis/member), qtrs in {0, 4},
       uom in {USD, shares}
Per the documentation, values are 'as filed' and not scaled. The tag list is a set of candidate mappings to the
Compustat items; whether each mapping is valid is decided later on the Mac by agreement with comp.funda in firm
years without any restatement (33_r5_first_reported_comparison.py), not assumed here.
Output: ~/sec_fsds/out/<yyyyqN>_sub.parquet and _num.parquet; log ~/sec_fsds/extract.log
"""
import io
import os
import sys
import time
import zipfile
import urllib.request
import pandas as pd

UA = "Jihwan Woo jihwan.woo@gmail.com"
BASE_URL = "https://www.sec.gov/files/dera/data/financial-statement-data-sets/{q}.zip"
OUT = os.path.expanduser("~/sec_fsds/out")
os.makedirs(OUT, exist_ok=True)
FORMS = {"10-K", "10-K/A", "10-KT", "10-KT/A"}
TAGS = {
    "AssetsCurrent", "AccountsPayableCurrent", "AccountsPayableTradeCurrent", "AccountsPayableAndAccruedLiabilitiesCurrent",
    "Assets", "StockholdersEquity", "CashCashEquivalentsAndShortTermInvestments", "CashAndCashEquivalentsAtCarryingValue",
    "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", "Cash",
    "CostOfGoodsAndServicesSold", "CostOfRevenue", "CostOfGoodsSold", "CostOfServices",
    "CommonStockSharesOutstanding", "DebtCurrent", "LongTermDebtCurrent", "ShortTermBorrowings",
    "LongTermDebtAndCapitalLeaseObligationsCurrent", "ProceedsFromIssuanceOfLongTermDebt", "ProceedsFromIssuanceOfDebt",
    "LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations",
    "DepreciationDepletionAndAmortization", "DepreciationAndAmortization", "DepreciationAmortizationAndAccretionNet",
    "IncomeLossFromContinuingOperations", "NetIncomeLoss", "ProfitLoss", "InventoryNet",
    "LongTermInvestments", "OtherLongTermInvestments", "ShortTermInvestments", "AvailableForSaleSecuritiesCurrent",
    "MarketableSecuritiesCurrent", "LiabilitiesCurrent", "Liabilities", "PropertyPlantAndEquipmentGross",
    "PreferredStockValue", "RetainedEarningsAccumulatedDeficit", "AccountsReceivableNetCurrent", "ReceivablesNetCurrent",
    "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet", "SalesRevenueGoodsNet",
    "ProceedsFromIssuanceOfCommonStock", "TaxesPayableCurrent", "AccruedIncomeTaxesCurrent", "IncomeTaxExpenseBenefit",
    "InterestExpense", "InterestExpenseDebt",
}
quarters = [f"{y}q{q}" for y in range(2009, 2027) for q in (1, 2, 3, 4)]
quarters = [q for q in quarters if q <= "2026q3"]
log = open(os.path.expanduser("~/sec_fsds/extract.log"), "a")


def say(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, file=log, flush=True)


for q in quarters:
    if os.path.exists(f"{OUT}/{q}_num.parquet"):
        continue
    try:
        req = urllib.request.Request(BASE_URL.format(q=q), headers={"User-Agent": UA})
        raw = urllib.request.urlopen(req, timeout=300).read()
    except Exception as e:
        say(q, "DOWNLOAD FAIL", repr(e)[:200])
        continue
    z = zipfile.ZipFile(io.BytesIO(raw))
    sub = pd.read_csv(z.open("sub.txt"), sep="\t", dtype=str, quoting=3, encoding="utf-8", encoding_errors="replace")
    n_sub_all = len(sub)
    sub = sub[sub.form.isin(FORMS)][["adsh", "cik", "form", "period", "fy", "fp", "filed", "accepted", "prevrpt", "fye"]]
    keep = set(sub.adsh)
    # num.txt is read line by line: some quarters contain lines whose field count differs from the header
    # (2022q4 line 16618: 33 fields vs 10). Such lines are counted and excluded, never silently dropped.
    parts, n_num_all, n_bad, buf = [], 0, 0, []
    with z.open("num.txt") as fh:
        header = fh.readline().decode("utf-8", "replace").rstrip("\r\n").split("\t")
        H = len(header)
        ix = {c: i for i, c in enumerate(header)}
        for raw_line in fh:
            n_num_all += 1
            f_ = raw_line.decode("utf-8", "replace").rstrip("\r\n").split("\t")
            if len(f_) != H:
                n_bad += 1
                continue
            if f_[ix["adsh"]] not in keep or f_[ix["tag"]] not in TAGS:
                continue
            if not f_[ix["version"]].startswith("us-gaap") or f_[ix["coreg"]] != "" or f_[ix["qtrs"]] not in ("0", "4") \
                    or f_[ix["uom"]] not in ("USD", "shares"):
                continue
            if "segments" in ix and f_[ix["segments"]] != "":
                continue
            buf.append([f_[ix[c]] for c in ("adsh", "tag", "version", "ddate", "qtrs", "uom", "value")])
    parts.append(pd.DataFrame(buf, columns=["adsh", "tag", "version", "ddate", "qtrs", "uom", "value"]))
    seg_flag = "segments_col" if "segments" in ix else "no_segments_col"
    num = pd.concat(parts, ignore_index=True)
    sub.to_parquet(f"{OUT}/{q}_sub.parquet")
    num.to_parquet(f"{OUT}/{q}_num.parquet")
    say(q, f"bytes {len(raw)} sub_all {n_sub_all} sub_10k {len(sub)} num_all {n_num_all} num_bad_fieldcount {n_bad} num_kept {len(num)}", seg_flag)
    del raw, z
    time.sleep(1.0)   # SEC fair-access: well under 10 requests per second
say("DONE")
