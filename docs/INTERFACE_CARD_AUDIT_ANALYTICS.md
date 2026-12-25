# Interface card — Audit Analytics feed 39 (restatements) and feed 17 (director and officer changes)

| Item | Value | Source |
|---|---|---|
| Tables | audit.feed39_financial_restatements; audit.feed17_director_and_officer_changes (WRDS) | `code/01_collect.py` l.47–68 |
| Extraction | feed 39: file_date 2000-01-01..2024-12-31 (query bound; latest filing in data 2024-12-31); feed 17: full table, 2026-09-02 | `code/01_collect.py`; `results/r5_diagnostics.json` extraction |
| res_fraud | provider category "financial fraud": restatement caused by intentional manipulation of financial data or misappropriation of assets | Audit Analytics (2013) provider description, cited in the manuscript |
| file_date, res_begin_date, res_end_date | filing date of the restatement; beginning and end of the restated period | WRDS column descriptions to be transcribed here (pg_description read scheduled for the next author-present WRDS session) |
| Person keys (feed 17) | do_off_pers_key is row-unique (571,754 keys for 571,754 rows); persons matched by normalised full name | `data/collection_log.txt` |
| Missing values | restatements without CIK or period dates are dropped (342 of 343 fraud-flagged filings retained) | `results/r5_diagnostics.json` |
