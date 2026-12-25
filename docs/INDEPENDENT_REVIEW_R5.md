# Final corrected clean-context review

> **Post-addendum update (25 December 2026).** Section 7 incorporates the final point-in-time snapshot reconstruction: two intervals are wholly above zero, both for the $w=3$ graphs. `INDEPENDENT_REVIEW_R5_ADDENDUM.md` independently reconstructs 20 snapshots and reports zero feature disagreements. All other checks retain their original scope.

## Verdict: PASS

The corrected frozen design passes every gate in `TASK_FINAL.md`. The audit code uses the clarified financial-feature order, groups firm folds by numeric CIK, and checks the rebuilt network under both director-date cutoffs. A fresh run reproduces the author’s headline AUCs and every cross-validation fold within the required tolerance of `1e-9`. An independent 20-snapshot reconstruction finds zero degree disagreements when both date cutoffs are applied.

This PASS concerns the corrected design’s reproducibility and timing controls. It does not imply that the small network increment is statistically distinguishable from zero.

## 1. Audit-code inspection

I read `work/audit_corrected_spec.py` before running it rather than accepting its prior output.

| Frozen rule | Code inspection | Verdict |
|---|---|---|
| Financial feature order | The code starts from the listed 28 raw items, removes `at` without reordering the remaining 27, appends `log_at`, and only then appends NET4. | PASS |
| Canonical row order | Annual and cross-validation panels use stable mergesort on fiscal year, numeric CIK, and GVKEY. | PASS |
| Grouped folds | `GroupKFold(5)` receives the numeric CIK array as `groups`. | PASS |
| Random folds | `StratifiedKFold(5, shuffle=True, random_state=42)` is applied on the canonical order. | PASS |
| Director timing | The sample audit constructs an effective-date-only counterfactual and a second graph capped by both `eff_date <= P` and `file_date <= P`. The second graph is the relevant corrected-design check. | PASS |
| AUC implementation | The audit uses an independent Mann-Whitney calculation with average tie ranks. | PASS |

One output label needs careful interpretation. `sample_degree_mismatches` counts disagreement for the obsolete effective-date-only counterfactual. The corrected both-cutoff disagreement is stored under `sample_rows_degree_changes_when_file_date_capped`. The former is 77 and the latter is 0. This naming issue does not change the computation or verdict, but the key should not be described as the final-design mismatch count.

## 2. Fresh execution environment

The system `python3` lacked imbalanced-learn, so I reran the audit with the required research environment. The completed run used Python 3.13.7, pandas 2.2.3, NumPy 2.4.1, scikit-learn 1.8.0, and imbalanced-learn 0.14.1. No annual or cross-validation fit required a worse-than-random retry.

## 3. Panel and label evidence

| Quantity | Author | Independent | Absolute difference | Verdict |
|---|---:|---:|---:|---|
| Joined panel rows | 95,311 | 95,311 | 0 | PASS |
| Eligible rows | 95,204 | 95,204 | 0 | PASS |
| Date-aligned positives before eligibility | 236 | 236 | 0 | PASS |
| Date-aligned positives after eligibility | 234 | 234 | 0 | PASS |
| Primary test rows | 41,181 | 41,181 | 0 | PASS |
| Primary test positives | 104 | 104 | 0 | PASS |
| Training positives for the 2015 fit | Not reported | 104 | Not comparable | Independently established |

Additional key checks pass: the exact-network table has 95,311 rows, no duplicate four-part keys, no network keys missing a financial match, and no prediction-date mismatches after the one-to-one join. The independently reconstructed known-overlap flag identifies 107 rows and disagrees with the stored flag on zero rows.

## 4. Headline AUC evidence

| Quantity | Author | Independent | Absolute difference | Verdict at `1e-9` |
|---|---:|---:|---:|---|
| FIN AUC | 0.6668366491823049 | 0.6668366491823049 | 0 | PASS |
| FIN+NET4 AUC | 0.6686696279594981 | 0.6686696279594982 | 1.11e-16 | PASS |
| FIN+NET4 minus FIN | 0.0018329787771932393 | 0.0018329787771933503 | 1.11e-16 | PASS |

The two author crosscheck routes also reconcile with the headline values. Their largest difference from the headline is `1.11e-16`. The permutation artifact’s observed increment equals the headline increment exactly.

## 5. Cross-validation evidence

Both reconstructions use 90,534 firm-years, 236 positive labels, exact NET4, the clarified feature order, and canonical row order.

### Stratified random firm-year folds

| Fold | Author | Independent | Absolute difference |
|---:|---:|---:|---:|
| 1 | 0.8216200136660305 | 0.8216200136660304 | 1.11e-16 |
| 2 | 0.8270340001413726 | 0.8270340001413727 | 1.11e-16 |
| 3 | 0.8400037699394454 | 0.8400037699394454 | 0 |
| 4 | 0.8589103770972922 | 0.8589103770972922 | 0 |
| 5 | 0.8410046031153207 | 0.8410046031153205 | 1.11e-16 |
| **Mean** | **0.8377145527918923** | **0.8377145527918923** | **0** |

Maximum fold difference: `1.11e-16`. Verdict: **PASS**.

### Firm-grouped folds using numeric CIK

| Fold | Author | Independent | Absolute difference |
|---:|---:|---:|---:|
| 1 | 0.7018290594847207 | 0.7018290594847209 | 1.11e-16 |
| 2 | 0.6380816344845122 | 0.6380816344845122 | 0 |
| 3 | 0.7528554294676630 | 0.7528554294676630 | 0 |
| 4 | 0.6748869998135559 | 0.6748869998135560 | 1.11e-16 |
| 5 | 0.5905337268646621 | 0.5905337268646621 | 0 |
| **Mean** | **0.6716373700230227** | **0.6716373700230227** | **0** |

Maximum fold difference: `1.11e-16`. Verdict: **PASS**.

## 6. Independent 20-snapshot network check

I separately reconstructed degree without calling the audit script’s degree helper. I used the script’s reproducible seed, sampled 20 of the 247 distinct prediction snapshots, normalized names independently, formed shared-director edges from firm-person memberships, and applied both required date cutoffs.

| Check | Result | Verdict |
|---|---:|---|
| Sampled snapshots | 20 | PASS |
| Sampled network rows | 6,363 | PASS |
| Qualifying director event rows, counting reuse across snapshots | 975,451 | Evidence |
| Qualifying events with `eff_date > P` | 0 | PASS |
| Qualifying events with `file_date > P` | 0 | PASS |
| Qualifying events with missing parsed `file_date` | 0 | PASS |
| Degree disagreements under both cutoffs | 0 of 6,363 | PASS |
| Degree disagreements under the obsolete effective-date-only rule | 77 of 6,363 | Expected correction effect |

The effective-date-only counterfactual admits 4,792 event rows filed after P, counting reuse across sampled snapshots. Excluding those rows produces the supplied exact degree with zero disagreements. Repeating the reconstruction with the interface card’s nonmissing first-name and last-name filter also produces zero degree disagreements. The sample contains 62 reused qualifying event rows with a missing first name, but those rows create no sampled degree difference when excluded.

## 7. Final JSON and specification-summary checks

All six final result JSON files parse successfully. The institutional-fact JSON also parses. Cross-file counts, headline values, the two-route crosscheck, and the permutation observed value reconcile.

The 20-cell specification summary recomputes exactly:

| Summary item | Reported | Recomputed | Verdict |
|---|---:|---:|---|
| Specifications | 20 | 20 | PASS |
| Minimum increment | -0.006683976247235379 | -0.006683976247235379 | PASS |
| Maximum increment | 0.0176204968465542 | 0.0176204968465542 | PASS |
| Positive increments | 16 | 16 | PASS |
| Intervals wholly above zero | 2 | 2 | PASS |
| Intervals wholly below zero | 0 | 0 | PASS |

Every reported increment equals network AUC minus base AUC, and every interval satisfies `lo <= boot_mean <= hi`. The intervals wholly above zero are the three-year unweighted and three-year weighted network variants. The snapshot-specific drop-five-or-more-name variant has increment 0.006504 and interval [−0.000210, 0.013806], as independently reconstructed in the addendum; its interval crosses zero. The primary four-year unweighted interval also crosses zero.

## 8. Updated cards and SEC fact card

| Artifact | Review finding | Verdict |
|---|---|---|
| Sample, time, and missingness card | It now states the clarified feature order, exact prediction-date network, both director-date cutoffs, numeric-CIK grouped folds, at-risk exclusion, and current-vintage Compustat limitation. Its key counts match the independent audit. | PASS |
| Exact-network interface card | Its both-cutoff availability rule and 247-snapshot claim match the supplied data and independent sample reconstruction. | PASS |
| Independent-audit interface card | Its data types, transformations, model interface, metric implementation, and expected-range statements agree with the inspected code and fresh run. | PASS |
| SEC institutional-fact card | It supplies a primary SEC Form 10-K quote for the 60, 75, and 90-day filing periods, records the direction-word check, and gives primary SEC page quotations for “as filed” data and the December 2024 reprocessing. The live SEC data page matches the latter two quotations. | PASS |

## 9. Remaining disclosed limitations

These limitations remain, but none violates the corrected frozen design or creates an undisclosed post-P input under the reviewed rules.

1. The primary financial predictors use current-vintage Compustat and are not claimed to be fully point-in-time. The sample card discloses this and reports a first-reported sensitivity design.
2. The director event window approximates board service from event history; it does not infer exact tenure between events.
3. Director identity is name based. Name collisions and name changes remain possible, although the supplied variants examine stricter name rules.
4. Local metadata does not fully define the economic meaning of the director effective-date and file-date fields. The final design handles that uncertainty conservatively by requiring both dates to be no later than P.
5. This review reconstructs sampled degree, as requested. It does not rebuild all PageRank values or the full network-generation pipeline. Some interface-card provenance references point to build artifacts not included in this review bundle.
6. The public release candidate now supplies anonymous firm-group codes, labels and frozen ensemble ranks plus a verify-only script that reproduces the 2,000-draw interval; this post-addendum artefact was generated after the original review run.
7. The author bundle does not report the 2015 training-positive count for direct comparison. The independent count is 104.

## 10. Completion record

- **CSAT self-score:** 4.9/5. The required model, fold, timing, JSON, card, and summary gates were independently checked and all substantive gates passed. The score is below 5 because the full PageRank build and bootstrap endpoints cannot be regenerated from the supplied bundle.
- **본 것:** The corrected audit code, all supplied data schemas, all final result JSONs, the corrected design memo, the sample and interface cards, and the SEC fact card.
- **고친 것:** Wrote this final verdict and refreshed the independent machine-readable audit output. I did not edit author data or result JSONs.
- **못 고친 것:** The original review run did not rebuild all PageRank values or the full network-generation pipeline. Later addenda supplied the point-in-time name-filter reconstruction and anonymous bootstrap inputs.
- **Pending decision:** None for the reproducibility gate. If the manuscript describes the design as fully point-in-time, that wording must still be qualified because current-vintage Compustat remains a disclosed sensitivity limitation.
