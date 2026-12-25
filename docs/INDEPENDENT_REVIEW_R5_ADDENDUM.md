# Independent R5 addendum: point-in-time name-filter rebuild

Date: 2026-12-25 KST

The post-fix review found that the original drop-five-or-more-name diagnostic constructed its exclusion list from the complete event feed. The variant was rebuilt so that, at each exact `(fiscal-year label, prediction date)` snapshot, linked-firm counts use only events satisfying the event-year lower bound, `eff_date <= P` and feed-17 `file_date <= P`. A name is excluded only in a snapshot where its available-event linked-firm count is at least five.

An independent implementation (`code/65_r5_name_filter_independent_check.py`) rebuilt 20 evenly spaced snapshots without importing the specification-curve builder. Across 8,745 panel rows, maximum absolute differences from the stored variant were:

- degree: 0;
- PageRank: 0;
- previously revealed fraud-neighbour count: 0;
- previously revealed fraud-neighbour share: 0.

The rebuilt variant's NET4 increment is 0.006504, with conditional interval [−0.000210, 0.013806]. The lower endpoint now crosses zero. The 20-diagnostic display consequently contains two, not three, nominal intervals wholly above zero; they are the weighted and unweighted `w=3` graphs. The independent addendum JSON is `results/r5_name_filter_independent_check.json`; status is PASS.

This addendum changes no primary estimate. The empirical pipeline manifest and audit were regenerated after the code and result hashes changed.
