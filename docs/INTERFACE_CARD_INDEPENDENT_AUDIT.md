# Interface card for the independent audit

## Data files

All facts below were obtained from the supplied Parquet schemas and direct probes in `work/audit.py`.

- `funda_bao.parquet`: 202,096 rows. `gvkey`, `cik`, and 28 financial fields are the inputs used by the task. `datadate` is a nanosecond timestamp and `fyear` is an integer. The audit converts CIK with `pandas.to_numeric(errors="coerce")`, stable-sorts before deduplication, zero-fills the 28 fields, scales the specified fields by the unmodified total-assets value, and replaces total assets with `log1p(total assets)`. All 95,311 joined rows have strictly positive, nonmissing total assets.
- `network_panel_exact_p.parquet`: 95,311 rows. The exact key is `(gvkey, cik, year, P)`. The four audited network fields have integer/float types. Direct key and date checks are in the result JSON.
- `restatements.parquet`: date fields are timestamps; `res_fraud` is numeric. The audit treats only exact numeric value 1 as fraud and excludes records lacking any required date.
- `directors.parquet`: `eff_date` is a timestamp; `file_date` is a string parsed with `pandas.to_datetime(errors="coerce")`; CIK is parsed numerically. Name identity that exactly reproduces sampled degrees is lowercase, whitespace-stripped `(first, middle, last)` without punctuation removal.

## Model

- Runtime and package versions are written to `work/audit_results.json`.
- The estimator is instantiated exactly as specified in `TASK.md`; no `algorithm` argument is supplied. The installed imbalanced-learn default parameter is recorded in the result JSON.
- Inputs are float64 arrays in canonical stable order `(fyear, numeric CIK, gvkey)`.
- The fit retry catches only the documented worse-than-random `ValueError` and applies `seed + 10007*k`, for at most ten retries.
- Scores are the positive-class column of `predict_proba`. Each test year receives independently implemented average percentile ranks before seed averaging.

## Metric controls

- Pooled AUC uses a separate Mann-Whitney implementation with stable sorting and explicit average tie ranks, not sklearn's ROC-AUC implementation.
- Count and key checks are reconstructed from source rows and not copied from result JSON.
- The specification-curve check recomputes each delta from the two reported AUCs and all summary counts from the 20 cells.

## Expected ranges read before fitting

The supplied preregistration states FIN AUC 0.60 to 0.75, NET4 increment minus 0.03 to plus 0.03, and 80 to 130 pooled positives. The independent results fall within these bug-screening ranges. Exact author agreement is assessed separately at tolerance 1e-9.

## Unverified semantics

The bundle contains no data dictionary for the director `file_date` field or Compustat vintage metadata. The report therefore states the director filing-date finding conditionally where it concerns public availability, while treating the observed dates and their effect on reconstructed degree as verified. The preregistration itself identifies the Compustat-vintage issue as a sensitivity limitation.
