# Interface card — SEC Financial Statement Data Sets (as-first-reported check, R5)

| Item | Value | Source |
|---|---|---|
| Provider / URL | SEC DERA, https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets | page read 2026-12-23 |
| Files | quarterly zip `<yyyy>q<n>.zip`, 2009q1–2026q3 (71 files), each with `sub.txt`, `num.txt` (tab-delimited) | download URLs from the page HTML (`/files/dera/data/financial-statement-data-sets/<q>.zip`) |
| Value semantics | "presented without change from the 'as filed' financial reports"; `value` "not scaled, it is as found in the Interactive Data file" | page text; documentation PDF `financial-statement-data-sets.pdf` Figure 4 (read 2026-12-23) |
| Scope change | December 2024 reprocessing: only primary-statement numeric data; NUM gains `segments` | page text |
| Keys used | SUB: adsh, cik, form, period (balance-sheet date rounded to month end), filed, accepted, prevrpt; NUM: adsh, tag, version, ddate (rounded to month end), qtrs (0 = point in time), uom, segments, coreg (NULL = consolidated entity), value | documentation PDF Figures 3–4 |
| Filters | form in {10-K, 10-KT} for originals (10-K/A, 10-KT/A only flagged); standard us-gaap tags; coreg NULL; segments NULL; qtrs 0/4; uom USD/shares | `code/32_r5_sec_fsds_extract_ec2.py` |
| Malformed lines | num.txt lines whose field count differs from the header are counted and excluded (0–57 per quarter) | `data/sec_fsds/extract.log` |
| Mapping to Compustat | candidate tags per item are hypotheses, validated by agreement ≥ 80% in firm years without a restated period | `code/33_r5_first_reported_comparison.py`, `results/r5_first_reported.json` |
| Units | USD and shares divided by 1e6 to match comp.funda (USD millions, millions of shares) | comp.funda units verified in data 2026-11-11 (WRDS memory note) |
