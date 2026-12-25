#!/usr/bin/env python3
"""41_r5_make_definitions.py — generate the R5 short and full key-concept tables from one row list.

No results are typed in the tables: counts and estimates use semantic macros from numbers.tex.
Outputs:
  paper/5th_revision/manuscript/tables/tab_defs.tex
  paper/5th_revision/manuscript/tables/tab_defs_supp.tex
"""
from pathlib import Path
import re

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "paper" / "5th_revision" / "manuscript" / "tables"

# concept, short definition, full definition, source, where applied
R = [
("Fraud (conceptual)",
 "Intentional financial-statement misstatement through fraudulent reporting or misappropriation; the standards set the conceptual scope, not case-level intent or liability.",
 "PCAOB AS 2401 (paras. 5--6) defines fraud for audit purposes as an intentional act that causes a material financial-statement misstatement and identifies fraudulent reporting and misappropriation. ISA 240 (paras. 2--3, 11(a)) gives the broader deception-based definition. This study does not make an independent legal or case-specific finding of intent or materiality.",
 r"PCAOB AS~2401\citep{pcaob2401}; ISA~240\citep{isa240}", "Sect.~3.3"),
("Fraud-flagged restatement",
 r"Audit Analytics feed-39 record with \texttt{res\_fraud}=1; other restatement flags do not qualify a record on their own.",
 r"An Audit Analytics feed-39 record whose \texttt{res\_fraud} field equals one. The provider describes the category as intentional manipulation of financial data or misappropriation of assets. \texttt{res\_accounting}, \texttt{res\_sec\_investigation}, \texttt{res\_clerical\_errors} and \texttt{res\_adverse} are kept separate.",
 r"Audit Analytics\citep{auditanalytics2013}; feed 39 via WRDS\citep{auditanalytics_feed39}", "Sects.~3.1, 3.3"),
("Prediction date $P$", r"Fiscal year end $D$ plus 90 days, a common design benchmark based on the longest Form 10-K filing period; actual filing is checked separately.",
 r"For a Compustat firm year ending on \texttt{datadate} $D$, $P=D+90$ days. The SEC Form 10-K instruction allows 60 days for large accelerated filers, 75 for accelerated filers and 90 for other registrants. The study uses the longest period as a common design benchmark; it does not assume that every firm actually filed by $P$, and the strict original-filing sensitivity enforces actual filing availability.",
 r"SEC Form 10-K, Instruction A(2)\citep{sec10k}; This study", "Sects.~3.3, 4.1"),
("Positive firm year", r"Among at-risk rows, a fraud-flagged period overlaps $(D-1\text{ year},D]$ and its first qualifying filing occurs after $P$; \EligiblePosDate{} positives in the eligible panel.",
 r"Firm $c$ in fiscal year $t$ is positive if it is at risk at $P$ and a \texttt{res\_fraud}=1 restatement has begin date $b\le D$, end date $e>D-1$ year, and filing date $\phi>P$. The revelation date $f_{c,t}$ is the earliest qualifying $\phi$. The date rule finds \PosDate{} positives before the at-risk restriction and \EligiblePosDate{} after it.",
 r"Dechow et al.\citep{dechow2011predicting}; This study", r"Sect.~3.3; Eqs.~\ref{eq:reveal}--\ref{eq:labels}"),
("At-risk firm year", r"No fraud-flagged period overlapping the fiscal year was filed on or before $P$.",
 r"A firm year leaves the risk set when any fraud-flagged restated period overlapping $(D-1\text{ year},D]$ has filing date $\phi\le P$. This excludes \KnownOverlapAll{} panel rows, including \KnownOverlapTest{} in the primary test years.",
 "This study", "Sects.~4.1, 5.1"),
("Negative firm year", r"No qualifying restatement is recorded; not verified absence of misconduct.",
 r"A zero means that the observed data contain no fraud-flagged restatement satisfying the overlap, timing and detection-lag rule. Undetected or unclassified misconduct can create false negatives, and provider classifications can misclassify recorded positives; neither error rate is estimated.", "This study", "Sects.~3.3, 7"),
("Revelation date $f$", r"Earliest filing date after $P$ for a fraud-flagged restatement that overlaps the fiscal year.",
 r"The study uses the restatement filing date as the public-revelation proxy. It does not use media, enforcement or other revelation channels. If no qualifying filing exists, $f=\infty$.", r"Audit Analytics feed 39 via WRDS\citep{auditanalytics_feed39}; This study", r"Sects.~3.3, 4.1; Eq.~\ref{eq:reveal}"),
("Training cutoff $C_t$", r"Earliest prediction date among the test firm years of fiscal year $t$.",
 r"When test year $t$ is predicted, a training label may be positive only if its revelation date is on or before $C_t=\min_c P_{c,t}$. This prevents training on restatements not known at that test-year cutoff.", "This study", r"Sect.~4.1; Eq.~\ref{eq:labels}"),
("Detection lag $L$", r"Maximum time from $P$ to revelation; $L=3$ years primary, 1, 2 and 4 years in checks.",
 r"Training and test positives must satisfy $f\le P+L$. A test fiscal year is admitted only if every $P+L$ falls on or before \ExtractBound{}, the last filing date in the restatement extract. The common lag gives all admitted years the same observable follow-up.", "This study", r"Sects.~4.1, 5.1, 5.3; Table~\ref{tab:robust}; Fig.~\ref{fig:censoring}"),
("Date-aligned estimate", r"Uses exact-date networks, at-risk rows, cutoff-known labels, one detection lag and annual expanding tests; financial vintage is checked separately.",
 r"Study-specific shorthand for an estimate whose board events and fraud exposure predate $P$, whose test rows are still at risk, whose training labels were revealed by $C_t$, and whose training and test labels share one maximum detection lag. The term does not assert point-in-time availability of every primary Compustat value; the first-reported check evaluates that remaining limit.", r"Leakage concept: Kaufman et al.\citep{kaufman2012}; Kapoor and Narayanan\citep{kapoor2023leakage}; protocol: This study", "Sects.~4.1, 5"),
("Observed prevalence", r"Positive firm years divided by firm years for the stated outcome, lag and sample.",
 r"The base rate is not an estimate of latent fraud prevalence. It changes with the provider flag, prediction date, detection lag and sample.", "This study", r"Sects.~3.3, 5.1; Table~\ref{tab:desc}"),
("Broad outcome", r"Fraud-flagged or SEC-investigation restatement under the same date and lag rules.",
 r"The event qualifies if \texttt{res\_fraud}=1 or \texttt{res\_sec\_investigation}=1. The date-aligned design contains \BroadAllPos{} positive firm years, including \BroadTestPos{} in the pooled tests. It is reported separately from the primary outcome.", "This study", r"Sects.~3.3, 3.4, 5.5"),
("AAER-associated outcome", r"Accounting-restatement period at a firm name-matched to a public SEC AAER, under the same timing rules.",
 r"An accounting-restatement period qualifies if its registrant is among the \AAERMatchedFirms{} firms matched to the SEC public AAER index. This is a firm-associated proxy, not an event-level match between an AAER and a restated period; it contains \AAERAllPos{} positives, \AAERTestPos{} in the pooled tests.", r"SEC AAER index; Dechow et al.\citep{dechow2011predicting}; This study", "Sects.~3.4, 5.5"),
("CIK", "SEC Central Index Key used to connect registrants across data sources.",
 "The numeric SEC Central Index Key links Audit Analytics registrants, Compustat records and SEC company and enforcement records. Rows without a numeric CIK do not enter the merged panel.", "SEC EDGAR; This study", "Sects.~3.4, 3.6"),
("GVKEY", "Compustat's stable firm identifier, used with fiscal year as the financial-panel key.",
 "GVKEY is the Compustat firm identifier. The canonical panel key is GVKEY and fiscal year; numeric CIK supplies the cross-source registrant link and the grouping identifier used in firm-cluster procedures.", "Compustat via WRDS; This study", "Sects.~3.1, 4.3, 6"),
("Previously revealed firms $F_P$", r"Firms whose first fraud-flagged restatement was filed before prediction date $P$.",
 r"$F_P=\{c:r(c)<P\}$, where $r(c)$ is the exact filing date of firm $c$'s first fraud-flagged restatement. Only membership in $F_P$ enters the exposure features at $P$.", "This study", r"Sect.~4.2; Table~\ref{tab:desc}"),
(r"Complete-database membership $F_\infty$", r"All firms ever fraud-flagged in the extract; unavailable at past prediction dates.",
 r"$F_\infty$ contains every firm with a fraud-flagged restatement anywhere in the completed database. The indicator $\mathbf{1}[c\in F_\infty]$ deliberately supplies future outcome membership in the leakage experiment.", "This study", r"Sect.~6; Table~\ref{tab:leak}; Fig.~\ref{fig:dose}"),
("Rolling board-event linkage graph $G_{t,P}$", r"Registrants joined by a normalised name whose change-event year is in $[t-w,t]$ and whose effective and feed file dates are no later than $P$; the primary look-back parameter is $w=4$, spanning five inclusive calendar-year labels; edges do not establish simultaneous tenure.",
 r"Nodes are Audit Analytics registrants. An edge joins two nodes if a normalised board-member name has recorded changes at both firms in the inclusive calendar-label window $t-w,\ldots,t$ and both event dates are observable by $P$. Feed 17 is an event feed, not a tenure panel, so the edge is a rolling linkage proxy rather than proof of simultaneous board service. The primary look-back parameter is $w=4$; checks use $w=3$ and $w=5$. Weighted edges count shared names. The panel requires \ExactSnapshots{} distinct snapshots.", "This study", r"Sects.~3.2, 4.2; Table~\ref{tab:desc}; Fig.~\ref{fig:network}"),
("Degree and PageRank", r"Current graph position; weighted variants use shared-person counts as edge weights for these two measures.",
 r"Degree is the count of neighbours (or the sum of shared-person edge weights); PageRank is computed on each exact prediction-date graph with the same weighted or unweighted adjacency. Both are calculated by NetworkX. The fraud-neighbour count and ratio remain based on unique neighbours in every variant. Other graph statistics in the panel table describe annual snapshots but are not model inputs.", r"NetworkX\citep{hagberg2008networkx}; This study", r"Sects.~3.2, 4.2; Table~\ref{tab:desc}"),
("NET4", r"Degree, PageRank, number of unique neighbours in $F_P$, and their share among all unique neighbours.",
 r"The four board-network inputs are $[\deg_{t,P}(c),\mathrm{PR}_{t,P}(c),|N_{t,P}(c)\cap F_P|,|N_{t,P}(c)\cap F_P|/|N_{t,P}(c)|]$. Exposure is zero for an isolated firm. In weighted variants, shared-person counts weight degree and PageRank only; the exposure count and ratio use the unique-neighbour set $N_{t,P}(c)$.", "This study", r"Sect.~4.2; Tables~\ref{tab:main}, \ref{tab:robust}"),
("NET7", r"NET4 plus two-hop exposure and the count and share of fraud-associated board members.",
 r"Two-hop exposure is the share of exact-P distance-two nodes in $F_P$. A board member is fraud-associated when their earlier link to a fraud firm precedes that firm's revelation and the revelation precedes $P$.", "This study", r"Sects.~4.2, 5.2; Table~\ref{tab:main}"),
("Financial baseline (FIN)", r"Twenty-eight raw Compustat items, scaled as in the benchmark literature.",
 r"All items except total assets, fiscal-year closing price and shares outstanding are divided by total assets; total assets is replaced by $\log(1+\mathrm{assets})$. Missing items are zero in the primary specification. First-reported and missing-data checks alter this input only.", r"Cecchini et al.\citep{cecchini2010}; Bao et al.\citep{bao2020detecting}", "Sects.~3.1, 4.3, 5.4"),
("Hybrid first-reported replacement", r"Validated values from the earliest original Form 10-K replace available Compustat items; unmapped and unavailable inputs remain current-vintage.",
 r"The SEC Financial Statement Data Sets present as-filed statement data. Fifteen item mappings meet the agreement rule. The hybrid sensitivity replaces those values where available but retains current-vintage values for unmapped items, price and unmatched years; it is not a fully point-in-time vector.", r"SEC Financial Statement Data Sets\citep{secfsds}; This study", r"Sect.~5.4; Table~\ref{tab:vintage}; Supplementary Table~S2"),
("Strict point-in-time financial subset", r"Original Form 10-K filed by $P$, positive first-reported assets and only the 15 validated items; missing accepted items use the benchmark zero convention.",
 r"This restricted sensitivity excludes late and unmatched filings, uses no unmapped current-vintage financial item and evaluates FIN15 against FIN15 plus NET4. An accepted item absent from the original filing is set to zero under the same missing-item convention used by the benchmark. It contains \PointTimeRows{} primary test rows and \PointTimePos{} positives.", r"SEC Financial Statement Data Sets\citep{secfsds}; This study", r"Sect.~5.4; Table~\ref{tab:robust}"),
("RUSBoost learner", r"Decision tree (minimum leaf five), 300 estimators, learning rate 0.1 and random undersampling.",
 r"RUSBoost handles class imbalance by undersampling within boosting. Hyperparameters are fixed before evaluation; random states 0--9 form the primary ensemble. If imbalanced-learn stops because the first weak learner is no better than random, the deterministic retry state is $s+10007k$; no test outcome enters the rule.", r"Seiffert et al.\citep{seiffert2010}; imbalanced-learn\citep{lemaitre2017imbalanced}; This study", "Sect.~4.3"),
("Ten-seed ensemble", r"Mean of within-year score ranks over RUSBoost random states 0--9.",
 r"For each feature set and test year, predicted scores are converted to percentile ranks. The primary score is the mean rank across ten fitted models. This removes dependence on a single undersampling sequence before ROC-AUC is computed.", "This study", r"Sect.~4.3; Eq.~\ref{eq:delta}; Table~\ref{tab:main}"),
(r"Network increment $\Delta$", r"ROC-AUC of the network-augmented model minus its matched baseline on the same rows.",
 r"The sample, test labels, learner, seeds and preprocessing are held fixed within each comparison. FIN is the baseline unless the row explicitly states FIN plus industry. Positive values favour the network-augmented model.", "This study", r"Sects.~4.3, 5; Tables~\ref{tab:main}, \ref{tab:robust}; Fig.~\ref{fig:spec}"),
("Annual expanding evaluation", r"Train on fiscal years 2004 to $t-1$ and test year $t$, repeated over admissible years.",
 r"The primary test years are \TestYearsFrom{}--\TestYearsTo{} under $L=3$. Each training set uses labels revealed by its cutoff $C_t$. Scores are ranked within test year before pooling; the pooled AUC compares relative ranks across years and is not the mean annual AUC. Supplementary Table S4 reports annual, equal-year and positive-count weighted summaries.", r"Temporal evaluation: Dechow et al.\citep{dechow2011predicting}, Bao et al.\citep{bao2020detecting}; implementation: This study", "Sects.~4.1, 4.3"),
("Firm embargo", r"For each test year, remove a test row if its CIK has any cutoff-known positive training firm year; training rows and fitted models are unchanged.",
 r"At test year $t$, positive training labels are computed under cutoff $C_t$ and $L=3$. The sensitivity forms the set of CIKs with at least one such positive training row and removes those firms from the year-$t$ test set before within-year ranks and pooled metrics are computed. In the realised primary tests it removes only negative rows, so it probes the influence of those negatives but does not test generalisation to positive repeat-firm cases.", "This study", r"Sects.~4.1, 5.3; Table~\ref{tab:robust}"),
("Rare-event metrics", r"ROC-AUC primary; PR-AUC and precision among the top one percent describe screening.",
 r"Metrics are computed on the original test prevalence. Accuracy, precision and F1 from a balanced test set appear only in the deliberate evaluation-design experiment.", r"Saito and Rehmsmeier\citep{saito2015}; This study", r"Sects.~4.1, 5.2; Table~\ref{tab:main}"),
("Paired firm bootstrap", r"Resample test firms, keeping all their test years and both models' scores together.",
 r"Two thousand firm-cluster resamples give conditional intervals for differences in metrics while fitted models, training samples and constructed graphs are fixed. They do not cover common-year, network-construction or alternative-training-sample uncertainty. Training randomness is handled by the ten-seed ensemble.", "This study", r"Sect.~4.3; Tables~\ref{tab:main}, \ref{tab:robust}"),
("Minimum detectable increment", r"$2.8016$ times the bootstrap standard error for 80 percent power at a two-sided 5 percent test.",
 r"A normal-approximation summary of the smallest ROC-AUC increment detectable at 80 percent power, conditional on the fitted ensemble and bootstrap standard error. The primary NET4 value is \MDEFourPts{} points.", "This study", "Sect.~5.2"),
("Within-snapshot assignment placebo", r"Shuffle NET4 jointly among firms within each exact $(t,P)$ snapshot, refit the ensemble and recompute $\Delta$.",
 r"Each of \PermN{} permutations preserves the four features jointly and their exact-snapshot distribution while breaking assignment to firms. The full ten-seed ensemble is refitted for every permutation.", "This study", "Sects.~4.3, 5.2"),
("Diagnostic specification curve", r"Twenty displayed specifications classified as measurement/model alternatives, horizon/sample changes or information-rule violations.",
 r"The display covers exact-date graph window and weighting, person matching, missingness, learner, detection lag, at-risk eligibility, annual versus exact graph timing, industry baseline and hybrid first-reported items. Intervals are unadjusted pointwise diagnostics, not simultaneous inference across the curve.", r"Simonsohn et al.\citep{simonsohn2020specification}; This study", r"Sects.~4.3, 5.6; Fig.~\ref{fig:spec}; Supplementary Table~S1"),
("One-digit Standard Industrial Classification (SIC) baseline", r"FIN plus one-digit Standard Industrial Classification indicators; NET4 is then added on the same rows.",
 r"The coarse indicators absorb broad industry differences without estimating sparse industry-year fraud rates. The two-digit training-only fraud-rate feature is reported as an additional diagnostic, not as the primary industry baseline.", "This study", r"Sect.~5.5; Table~\ref{tab:robust}"),
("Person matching", r"Persons identified by normalised first, middle and last name because feed-17 keys are row-unique.",
 r"The primary graph requires first and last name. Checks drop names linked to five or more firms or require a non-empty middle name. These rules alter both matching error and graph coverage; their differences do not identify an attenuation correction.", "This study", r"Sects.~3.5, 5.6; Fig.~\ref{fig:spec}"),
("Missing-data specifications", r"Zero fill primary; train median, median plus indicators and complete cases as checks.",
 r"The primary convention sets missing raw items to zero following the benchmark implementation. Alternative medians are estimated on training data only; indicators mark the original missingness; complete cases use rows observed in all financial items.", r"Bao et al.\citep{bao2020detecting}; This study", r"Sects.~4.3, 5.6; Fig.~\ref{fig:spec}"),
("Leakage", r"Training or feature construction uses information unavailable at the stated prediction or test boundary.",
 r"The deliberate experiments consider complete-database training labels, complete-database industry rates, neighbour and own-firm future outcome information, random firm-year folds and oversampling before folds. The term does not imply that every such choice has the same empirical effect.", r"Kaufman et al.\citep{kaufman2012}; Kapoor and Narayanan\citep{kapoor2023leakage}", "Sect.~6"),
("Firm-grouped cross-validation", r"All years of one firm assigned to one fold; comparison for random firm-year folds.",
 r"Five folds are defined by scikit-learn GroupKFold on canonical panel order, so no firm contributes training and test rows in one fold. Random firm-year CV uses StratifiedKFold with five folds, shuffling and split seed 42, and can place other years of the same firm in training.", "This study", r"Sect.~6; Table~\ref{tab:leak}; Fig.~\ref{fig:dose}"),
("SMOTE before folds", r"Synthetic positives generated on the pooled panel before random cross-validation (deliberately invalid).",
 r"SMOTE interpolates the minority class before folds are drawn, so synthetic rows derived from test cases can enter training. The experiment illustrates contamination; it is not used in the date-aligned estimates.", r"Chawla et al.\citep{chawla2002}; This study", r"Sect.~6; Table~\ref{tab:leak}; Fig.~\ref{fig:dose}"),
("Balanced test set", r"Every positive plus an equal random sample of negatives, repeated 200 times.",
 r"The fitted temporal model is unchanged. The experiment shows how test prevalence changes precision, F1 and accuracy even when ROC-AUC remains a ranking measure. It is not part of the primary evaluation.", "This study", r"Sect.~6; Table~\ref{tab:leak}"),
]


REFNAME = {
    "eq:reveal": "main article Eq. (1)", "eq:labels": "main article Eq. (2)", "eq:delta": "main article ensemble equation",
    "tab:desc": "main article panel table", "tab:main": "main article primary-estimate table",
    "tab:robust": "main article robustness table", "tab:vintage": "main article data-vintage table",
    "tab:leak": "main article evaluation-design table", "fig:censoring": "main article censoring figure",
    "fig:network": "main article network figure", "fig:spec": "main article specification figure",
    "fig:dose": "main article evaluation-design figure"
}


def plain_supp(text):
    text = re.sub(r"\\citep\{[^}]+\}", "", text)
    # Remove reader-facing prefixes before replacing refs; doing this after replacement stripped
    # the inserted "Eq." and left a trailing "s" from "Tables".
    text = re.sub(r"(?:Tables?|Figs?\.|Eqs?\.)~?", "", text)
    for key, name in REFNAME.items():
        text = text.replace(r"\ref{" + key + "}", name)
    return text


def row(i, x, full=False):
    concept, short, long, source, where = x
    definition = long if full else short
    if full:
        source, where = plain_supp(source), plain_supp(where)
    return f"{i} & {concept} & {definition} & {source} & {where} \\\\"

main_rows = "\n".join(row(i, x) for i, x in enumerate(R, 1))
full_rows = "\n".join(row(i, x, True) for i, x in enumerate(R, 1))

main = r"""% AUTO-GENERATED by code/41_r5_make_definitions.py — do not edit
\newgeometry{margin=0.50in}
\begin{landscape}
\begin{table}[p]
\centering
\fontsize{6.3}{6.5}\selectfont
\setlength{\tabcolsep}{2.5pt}
\caption{Key concepts: short definition, source and application. Supplementary Table~S3 gives the full operational definitions in the same numbered order. ``This study'' marks an author-developed rule or implementation choice.}
\label{tab:defs}
\begin{tabular}{>{\raggedleft\arraybackslash}p{0.4cm}>{\raggedright\arraybackslash}p{2.8cm}>{\raggedright\arraybackslash}p{13.8cm}>{\raggedright\arraybackslash}p{4.0cm}>{\raggedright\arraybackslash}p{4.1cm}}
\toprule No. & Concept & Definition in this study (short form) & Source & Where applied \\
\midrule
""" + main_rows + r"""
\bottomrule
\end{tabular}
\end{table}
\end{landscape}
\restoregeometry
"""

supp = r"""% AUTO-GENERATED by code/41_r5_make_definitions.py — do not edit
\begingroup
\small
\setlength{\LTleft}{0pt}\setlength{\LTright}{0pt}\setlength{\tabcolsep}{3pt}
\begin{longtable}{>{\raggedleft\arraybackslash}p{0.55cm}>{\raggedright\arraybackslash}p{2.2cm}>{\raggedright\arraybackslash}p{6.9cm}>{\raggedright\arraybackslash}p{2.35cm}>{\raggedright\arraybackslash}p{2.75cm}}
\caption{Key concepts: full operational definitions, sources and applications. Row numbers and order match the short concept table in the main article.}\label{tab:defs_supp}\\
\toprule No. & Concept & Full operational definition & Source & Where applied \\
\midrule\endfirsthead
\multicolumn{5}{l}{\tablename\ \thetable\ (continued)}\\
\toprule No. & Concept & Full operational definition & Source & Where applied \\
\midrule\endhead
\midrule\multicolumn{5}{r}{Continued on next page}\\\endfoot
\bottomrule\endlastfoot
""" + full_rows + r"""
\end{longtable}
\endgroup
"""

(OUT / "tab_defs.tex").write_text(main)
(OUT / "tab_defs_supp.tex").write_text(supp)
print(f"wrote {len(R)} shared definition rows")
