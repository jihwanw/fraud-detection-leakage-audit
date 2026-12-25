# Interface card — exact prediction-date board network

| Item | Verified value | Evidence |
|---|---|---|
| Source events | Audit Analytics feed 17 rows with `is_bdmem_pers=1`, nonmissing first and last names, exact `eff_date` and feed `file_date` | `data/directors.parquet`; extraction query in `code/01_collect.py` |
| Person identity | Upper-case normalised first, middle and last name; feed key is row-unique and not a person identifier | observed 571,754 keys for 571,754 feed rows; trial BoardEx check |
| Snapshot key | `(fyear t, P=datadate+90 days)`; 247 distinct snapshots | `results/r5_exact_network_build.json` |
| Active events | event year in `[t−4,t]`, exact `eff_date <= P`, and feed `file_date <= P`; both dates are required conservatively because local metadata does not fully define public availability | `code/42_r5_exact_date_network.py`; independently reviewed |
| Edge | Undirected firm pair sharing one normalised name among active events | source code and annual-graph known answer |
| Fraud exposure | Neighbour's first fraud-flagged filing date `< P`, exact date | `code/42_r5_exact_date_network.py` |
| NET4 | degree, PageRank, fraud-neighbour count, fraud-neighbour share | final canonical panel |
| NET7 | NET4 plus distance-two fraud share, fraud-associated director count/share | final canonical panel |
| Missing node | Firm retained in common panel and treated as isolated; network features zero | specification design |
| Availability control | Every event used in a snapshot satisfies both `eff_date <= P` and `file_date <= P`; the clean-context review identified and the final rebuild removed events filed after P | final network rebuild and review closure |
| Changed rows | The final result records how many rows differ from the annual graph; the change combines public-availability cutoffs with exact filing dates | `results/r5_exact_network_build.json` |
| Remaining boundary | Event window approximates service; it does not infer tenure between events | disclosed limitation |
