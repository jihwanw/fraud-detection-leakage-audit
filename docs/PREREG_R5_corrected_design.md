# Pre-registration memo — R5 corrected (prospective) design

Written 2026-12-23, before any model in this memo was run. Author approval of the recommended plan: 2026-12-23 ("권고 대로 진행해주세요").
Script: `code/25_r5_prospective_design.py` → `results/r5_prospective.json`.

## Why each design element exists (one per Reviewer 3 item)

| Element | Answers | Rule |
|---|---|---|
| Date-aligned label | own finding (fiscal vs calendar year, 10.3% of rows) | Firm year with fiscal-year end D (Compustat `datadate`) covers the fiscal period (D − 1 year, D]. Positive if a `res_fraud`=1 restatement's restated period [`res_begin_date`, `res_end_date`] overlaps that period and its `file_date` is later than the prediction date P = D + 90 days. P is a design choice (the longest Form 10-K filing deadline, 90 days for non-accelerated filers, SEC Form 10-K General Instruction A.(2) [to be confirmed on the form before the text cites it]); sensitivity P = D. |
| Training labels known at the cutoff | own finding (41 of 253 training positives filed after 2017); R3.2 | When predicting test fiscal year t, a training row is positive only if its qualifying restatement was filed on or before C_t = the earliest prediction date P among test-year-t rows (computed from data). |
| Common maximum detection lag L | R3.1 | In training and test, a positive also requires `file_date` ≤ P + L years. Test year t is admitted only if max P over year-t rows + L ≤ 2024-12-31 (extraction bound of the restatement query). Primary L = 3; sensitivities L = 1, 2, 4. |
| Annual expanding re-estimation | R3.0a (power), R3.0b (one implementation) | For each test fiscal year t from 2012 to the last admissible year, train on fiscal years 2004..t−1 and score year t. Pooled evaluation on within-year percentile ranks of scores (primary); mean of per-year ROC-AUC (secondary). |
| Firm embargo | R3.2 | Sensitivity: drop test rows of firms that have a training positive known at C_t. (Same-spell positive leakage is removed by the label-availability rule, because a spell still unrevealed at C_t has its training years coded 0; the embargo removes firm-signature leakage from earlier, revealed spells.) |
| Reviewer's literal check | R3.2 | Original fixed split with the test firms whose spells straddle 2017/2018 removed (10 test positive firm years). |

Unchanged from R4: 28 Bao items, zero-fill (Bao convention; imputation variants are a later step), NET4/NET7 features (`network_panel_ext.parquet`, neighbour filings in calendar years before t, which precede every P), RUSBoost spec, seed 42 primary, ten seeds for the primary cell, paired firm-cluster bootstrap 2,000 resamples.

## Waterfall (one change at a time, seed 42, FIN and FIN+NET4)
W0 R4 fixed split (must reproduce FIN 0.6451, FIN+NET4 0.6506 — known-answer check) → W1 date-aligned label → W2 + training labels known at cutoff → W3 + common lag L = 3 (test years admissible under L) → W4 annual expanding re-estimation 2012..last admissible year (primary).

## Expected ranges (bug-first if outside)
- FIN pooled ROC-AUC: 0.60–0.75. Above 0.80 is treated as a bug until two code paths agree.
- NET4 increment: −0.03 to +0.03. An increment above +0.05 is treated as a bug first.
- Pooled test positives under L = 3: roughly 80–130 (from year counts in `r5_diagnostics.json` scaled by the 78% share with f − t ≤ 3). Fewer than 50 means the label rule is wrong.
- W0 must equal the R4 values to four decimals; otherwise stop.

## Addendum (2026-12-23, before the SEC comparison was run): as-first-reported financial items
Author instruction 2026-12-23: compare with SEC public data on EC2.
- Source: SEC DERA Financial Statement Data Sets 2009q1–2026q3 (as filed, unscaled, per SEC documentation); extraction on ec2-jei (`code/32_r5_sec_fsds_extract_ec2.py`).
- Original filing = earliest-filed 10-K/10-KT for (CIK, period); value with ddate = period (qtrs 0 balance sheet, 4 flow).
- Candidate us-gaap tags per Compustat item are hypotheses. An item is accepted only if SEC and comp.funda agree within max(0.5, 1%) in at least 80% of matched firm years without any restated period (n ≥ 500). Rejected items keep comp.funda values and are reported as such.
- Expected: agreement in no-restatement firm years well above agreement in restated firm years if comp.funda carries restated values; if the two are similar, the vintage difference is not specific to misstated years.
- Prediction check (next script): primary seed-ensemble design with accepted items replaced by first-reported values where available (fiscal years 2009+); expected change in the NET4 increment within ±0.01.
- prcc_f (market price) and items without an accepted mapping stay as comp.funda.

## Addendum (2026-12-24 16:24 KST, before clean-review corrections were run)

Independent clean-context recomputation found three design defects: the model seed does not determine a unique fit without a canonical row order; the calendar-year graph can include board events after the prediction date for non-December fiscal years; and rows with an overlapping fraud period already revealed by the prediction date remain ordinary negatives.

Corrections and expected ranges:
1. Canonical panel order is `(year, numeric CIK, gvkey)` before every annual fit and every fold. Every script must inherit this order. The ten-seed NET4 increment is expected to move by no more than 0.01 from the pre-correction +0.0026; a larger change is bug-first.
2. Exact-information network features are rebuilt for every distinct `(calendar year t, prediction date P)`. The activity set uses board events with event year in `[t-4,t]` and exact `eff_date <= P`; fraud exposure uses exact fraud filing date `< P`. This preserves the original calendar-window lower bound while removing post-P events. NET4 and NET7 are rebuilt. Expected primary NET4 increment: -0.03 to +0.03. For December fiscal-year-end rows, exact-date degree and PageRank must equal the annual graph values (all year-t events predate P); exposure may differ because exact filing dates replace the conservative `file_year < t` rule.
3. At-risk check: exclude a firm year if any fraud-flagged restated period overlapping that fiscal year was filed on or before P. Report the number removed and the ten-seed increment. Expected fewer than 100 test rows removed and change in increment within 0.01.
4. Cross-validation is fully specified: random rows use `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the canonical order; firm-grouped folds use `GroupKFold(n_splits=5)` on the canonical order. Report fold AUCs.
5. Headline quantities are independently recomputed after these corrections. Any mismatch above 1e-9 blocks the manuscript.
6. Final independent-contribution null: jointly permute NET4 within each exact `(year, P)` snapshot, refit the ten-seed ensemble 100 times, and compare the at-risk exact-P increment. Expected one-sided p > .05; a smaller value is reported rather than treated as a bug if the independent headline calculation still passes.

## Addendum (2026-12-24 20:33 KST, before director-file-date correction)

The final clean-context review found feed-17 rows with `eff_date <= P` but `file_date > P`. Available local WRDS metadata names the fields only as EFFECTIVE DATE and FILE DATE and does not establish that an effective change was public before the file date. The conservative final information rule therefore requires both `eff_date <= P` and `file_date <= P` for every board event. This correction is applied to all exact-P primary and network-variant graphs. Expected change in the ten-seed NET4 increment: within ±0.01; a larger change is bug-first. December-fiscal-year degree/PageRank identity against the old annual graph is no longer expected because some year-t events can be filed after the following prediction date; the new identity control is that every used event satisfies both date bounds.

The final model feature order is explicit: the 27 raw items other than total assets remain in the listed Bao-item order, `log1p(total assets)` is appended last, and network features are appended in NET4/NET7 order. Firm-grouped CV groups numeric CIK (not GVKEY). These details are part of the frozen estimator specification.

## Addendum (2026-12-24 22:54 KST, before primary screening-metric run)

Technical mock review requested operational rare-event metrics promised by Methods. For the frozen exact-P, at-risk ten-seed scores, report pooled PR-AUC, prevalence, and annual top-one-percent precision, recall and lift for FIN, FIN+NET4 and FIN+NET7. The top-one-percent rule selects `round(0.01 × n_t)` highest average within-year ranks in each test year. Paired firm-cluster bootstrap intervals are descriptive and keep the original annual flag indicators fixed within resampled firms. Expected: PR-AUC below .02; top-one-percent precision below .03; no network-minus-FIN interval excluding zero. Results are descriptive, not newly promoted hypothesis tests.

## Addendum (2026-12-24 23:11 KST, before actual-filing-date financial sensitivity)

Mock econometrics review noted that a 90-day statutory deadline does not prove that the statement was filed by P. Add a strict point-in-time financial sensitivity on rows linked to the earliest original Form 10-K whose actual SEC filing date is no later than P. Use only the 15 validated first-reported statement items; require positive first-reported total assets, zero-fill other missing accepted items, scale accepted items by first-reported assets, and append log first-reported assets. No current-vintage unmapped item enters this baseline. Keep exact-P network, at-risk eligibility, common L=3, canonical row order and ten-seed estimator. Report late/missing filing counts and positive composition. Expected NET4 increment -0.03 to +0.03; fewer than 30 test positives is an imprecision warning, not a bug.

## Addendum (2026-12-24 23:28 KST, before fully mature training-label sensitivity)

Training labels use the same maximum lag L but recent training rows have shorter realised follow-up because revelation must also precede the test-year cutoff. Add a sensitivity that trains only on eligible rows satisfying `P + L <= C_t`, so every retained training row has full L-year maturity at the cutoff; test-year construction is unchanged. Report training rows/positives by test year and the ten-seed pooled increment. Expected increment -0.03 to +0.03; fewer than 20 positives in any annual training set is a stop and diagnostic.
