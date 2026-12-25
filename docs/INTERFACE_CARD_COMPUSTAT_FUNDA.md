# Interface card — Compustat comp.funda (financial predictors)

| Item | Value | Source |
|---|---|---|
| Table / filter | comp.funda, indfmt='INDL', datafmt='STD', popsrc='D', consol='C', datadate 1999-01-01..2024-12-31 | `code/01_collect.py` l.76–84; Bao items `code/05_collect_bao_items.py` |
| Extraction date | 2026-09-02 (current vintage at that date) | `data/collection_log.txt` |
| Vintage semantics | Values agree with first-reported SEC values in 69% of matched firm years without a restated period (any of 15 validated items) and 56% of firm years with a fraud-flagged positive; agreement with the Compustat Snapshot sample table `wrds_csa_restated` 95% vs `wrds_csa_unrestated` 56% | `results/r5_first_reported.json`, `results/r5_vintage_comparison.json` (measured, 2026-12-23) |
| Snapshot table definitions | WRDS metadata gives column descriptions only (fdate "Final Update Date", pdate "Preliminary Update Date"); no table-level definition of 'restated'/'unrestated' was read; the manuscript therefore relies on the SEC comparison | `results/r5_snapsamp_metadata.json` |
| Units | USD millions; csho millions of shares | verified in data 2026-11-11 |
| Missing values | NaN = item not reported in Compustat; primary specification sets missing items to zero (Bao et al. convention); train-median, median + indicators and complete cases reported | `code/r5_common.py` l.43; `results/r5_spec_curve.json` |
| Duplicates | (gvkey, fyear) has no duplicate rows in `funda_bao.parquet` (checked 2026-12-23); the drop_duplicates call is a no-op | computed 2026-12-23 |
| fyear | Compustat fiscal year; differs from the calendar year of datadate in 10.3% of rows; R5 labels use datadate | computed 2026-12-23 |
