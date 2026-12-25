# Rolling board-event linkage features yield small and specification-sensitive changes in date-aligned corporate fraud prediction

## Replication and evaluation-audit pipeline

This repository contains the code and aggregate evidence for Jihwan Woo's Scientific Reports manuscript. The R5 design predicts provider-flagged financial-statement misstatement from a dated information set. Audit Analytics feed 17 records board-member change events rather than complete tenure spells, so the study calls its graph a rolling board-event linkage proxy and does not interpret an edge as verified simultaneous board service.

Version DOI: `10.5281/zenodo.25626462`

Concept DOI: https://doi.org/10.5281/zenodo.22271883

## Primary design

1. A firm year's prediction date is its Compustat fiscal-year end plus 90 days.
2. A positive requires an Audit Analytics feed-39 fraud-flagged period to overlap the fiscal year and to be filed after the prediction date.
3. A firm year leaves the risk set if fraud affecting that period was already filed by the prediction date.
4. Training positives must have been revealed by the test-year cutoff. Training and test labels share a three-year maximum detection lag.
5. Board events enter an exact prediction-date graph only when both their effective date and feed file date are no later than the prediction date. Fraud exposure uses filing dates strictly before that date.
6. Every fit uses stable `(fiscal year, numeric CIK, GVKEY)` row order and the frozen financial-feature order.
7. The primary score averages within-year percentile ranks over RUSBoost random states 0 through 9. Test rows retain their observed prevalence.
8. Paired firm-bootstrap intervals condition on the observed training samples, fitted ensembles and constructed graphs.

The primary pooled test contains 41,181 firm years and 104 positives. FIN has ROC-AUC 0.667; FIN plus NET4 has 0.669. The 0.2-point increment has a conditional 95 percent interval from −0.8 to +1.2 ROC-AUC points. In `r5_exact_date_evaluation.json`, `at_risk_exact` is this final headline branch; `primary_exact` is the pre-eligibility exact-graph diagnostic with 105 positives. Aggregate result files, not this README, are the numerical source of truth.

## Reproduction map

| Step | Code | Main aggregate output |
|---|---|---|
| Original data collection | `01_collect.py`, `05_collect_bao_items.py` | licensed local inputs |
| Date-aligned panel and labels | `r5_common.py`, `24_r5_censoring_spell_diagnostics.py`, `25_r5_prospective_design.py` | `r5_diagnostics.json`, `r5_prospective.json` |
| Leakage experiments | `26_r5_leakage_mechanisms.py` | `r5_leakage_mechanisms.json` |
| Compustat-vintage probes | `28_r5_wrds_vintage_probe.py` through `31_r5_vintage_comparison.py` | vintage metadata and aggregate comparison |
| SEC as-filed extraction and mapping | `32_r5_sec_fsds_extract_ec2.py` through `34_r5_first_reported_prediction.py` | `r5_first_reported.json`, `r5_first_reported_prediction.json` |
| Exact prediction-date graph | `42_r5_exact_date_network.py` | `r5_exact_network_build.json` |
| Primary estimator | `43_r5_exact_date_evaluation.py` | `r5_exact_date_evaluation.json` |
| Diagnostic curve | `44_r5_exact_spec_curve.py` | `r5_spec_curve_exact.json` |
| Independent headline calculation | `45_r5_final_independent_recomputation.py` | `r5_final_crosscheck.json` |
| Within-snapshot assignment placebo | `46_r5_exact_permutation.py` | `r5_exact_permutation.json` |
| Figures and manuscript values | `47_r5_final_figures.py`, `38_r5_make_numbers_tables.py`, `41_r5_make_definitions.py` | `r5_figure_data.json`, generated macros and tables |
| Rare-event metrics | `50_r5_primary_screening_metrics.py` | `r5_primary_screening_metrics.json` |
| Strict original-filing check | `51_r5_actual_filing_financial.py` | `r5_actual_filing_financial.json` |
| Fully mature training rows | `52_r5_mature_training_sensitivity.py` | `r5_mature_training_sensitivity.json` |
| Prespecified firm embargo | `62_r5_firm_embargo_sensitivity.py` | `r5_firm_embargo_sensitivity.json` |
| Independent point-in-time name-filter check | `65_r5_name_filter_independent_check.py` | `r5_name_filter_independent_check.json` |
| Lineage and claim gates | `39_r5_pipeline_manifest.py`, `49_r5_claim_assertions.py` | manifest and audit artifacts |

`reviews/EMPIRICAL_PIPELINE_MANIFEST.json` records input, panel, code and result hashes. `results/PROVENANCE_MANIFEST.json` records the frozen lineage. The independent route in `45_r5_final_independent_recomputation.py` matches the headline estimate within the declared numerical tolerance.

## Data access and redistribution

Audit Analytics restatements and director/officer records and Compustat fundamentals are licensed through WRDS and are not redistributed. Derived row-level panels retaining licensed identifiers are also excluded. Researchers with the required subscriptions can reconstruct those inputs with the collection scripts. WRDS connections on the author's system use a single-attempt Duo-guarded connector; unattended or retrying authentication is not supported.

Public or redistributable inputs and outputs include:

- the SEC Accounting and Auditing Enforcement Release index used in the alternative-label check;
- aggregate BoardEx trial diagnostics without licensed rows;
- aggregate R5 result JSONs, sample-flow records, validation manifests and figure data;
- code for extracting the SEC Financial Statement Data Sets; the large quarterly source files are obtained from the SEC rather than copied into this repository.

No credential, licensed row-level record, director name, firm-level derived panel or private manuscript correspondence is included.

## Environment

Create a Python environment and install the pinned requirements. The frozen package versions are also recorded in `results/r5_config.json`.

```bash
python -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

Acquisition scripts require the user's own licensed access and a guarded connector. The analysis scripts expect the input names documented in `reviews/EMPIRICAL_PIPELINE_MANIFEST.json`. Run the R5 steps in the order shown in the reproduction map. Do not initiate a new WRDS connection merely to audit the released aggregate results; the lineage audit is offline.

## Citation

Woo, Jihwan. (2026). *fraud-detection-leakage-audit: date-aligned corporate fraud prediction and evaluation audit* (`v2.0.0`). Zenodo. `10.5281/zenodo.25626462`.

Concept DOI for all versions: https://doi.org/10.5281/zenodo.22271883.

## License

MIT for code. Licensed source data remain subject to their providers' terms.
