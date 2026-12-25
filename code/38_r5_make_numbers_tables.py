#!/usr/bin/env python3
"""38_r5_make_numbers_tables.py — the only path from R5 results JSON to the manuscript.

Reads results/r5_*.json (and paper_numbers.json for unchanged R4 descriptives) and writes
  paper/5th_revision/manuscript/numbers.tex           semantic macros for every number in the prose
  paper/5th_revision/manuscript/tables/tab_*.tex      R5 tables (main text and Supplementary Information)
Sentence-level claims (counts, signs, 'all'/'none', orderings) are asserted on the same JSON before the macro
that states them is written; if an assertion fails, the claim must be narrowed in the text, not the number changed.
Rounding: decimal ROUND_HALF_UP.
"""
import json
import os
import re
from decimal import Decimal, ROUND_HALF_UP

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "results")
MS = os.path.join(BASE, "paper", "5th_revision", "manuscript")
TAB = os.path.join(MS, "tables")
os.makedirs(TAB, exist_ok=True)
J = {k: json.load(open(os.path.join(RES, f"{k}.json"))) for k in (
    "r5_diagnostics", "r5_prospective", "r5_ensemble", "r5_leakage_mechanisms", "r5_spec_curve", "r5_first_reported",
    "r5_first_reported_prediction", "r5_vintage_comparison", "r5_independent_recomputation", "r5_figure_data",
    "r5_wrds_vintage_probe2", "paper_numbers", "r5_alternative_labels", "r5_exact_network_build",
    "r5_exact_date_evaluation", "r5_spec_curve_exact", "r5_exact_permutation", "r5_final_crosscheck", "r5_primary_screening_metrics", "r5_actual_filing_financial", "r5_mature_training_sensitivity", "r5_firm_embargo_sensitivity", "r5_case_structure_timeline", "r5_neighbour_information_flow", "r5_bootstrap_reproduction")}


def r(x, nd):
    q = Decimal(1).scaleb(-nd)
    return str(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


def sg(x, nd):  # signed, LaTeX minus
    s = r(x, nd)
    return ("$-$" + s[1:]) if s.startswith("-") else ("$+$" + s)


def pp(x, nd=1):  # AUC difference in ROC-AUC points (x100), signed
    return sg(100 * x, nd)


def pct(x, nd=0):
    return r(100 * x, nd)


def n(x):
    return f"{int(x):,}".replace(",", "{,}")


def date_long(x):
    from datetime import date
    z = date.fromisoformat(x)
    return f"{z.day} {z.strftime('%B')} {z.year}"


def ci(b, nd=3):
    return f"[{sg(b['lo'], nd)}, {sg(b['hi'], nd)}]"


def cipp(b, nd=1):
    return f"[{pp(b['lo'], nd)}, {pp(b['hi'], nd)}]"


MAC = {}


def mac(name, val):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    assert name not in MAC, name
    MAC[name] = val


D, P, E, LK, S = J["r5_diagnostics"], J["r5_prospective"], J["r5_ensemble"], J["r5_leakage_mechanisms"], J["r5_spec_curve"]
FR, FRP, VC, IR, FD = J["r5_first_reported"], J["r5_first_reported_prediction"], J["r5_vintage_comparison"], J["r5_independent_recomputation"], J["r5_figure_data"]
XN, XE, SX = J["r5_exact_network_build"], J["r5_exact_date_evaluation"], J["r5_spec_curve_exact"]
XP, FC, OM, PT, MT, EMB, CS = J["r5_exact_permutation"], J["r5_final_crosscheck"], J["r5_primary_screening_metrics"], J["r5_actual_filing_financial"], J["r5_mature_training_sensitivity"], J["r5_firm_embargo_sensitivity"], J["r5_case_structure_timeline"]
NI, BR = J["r5_neighbour_information_flow"], J["r5_bootstrap_reproduction"]
FLOW = json.load(open(os.path.join(RES, "SAMPLE_FLOW.json")))
assert NI["known_answer_h0"]["status"] == "PASS" and BR["status"] == "PASS"

# ---------------- labels and censoring ----------------
mac("PanelRows", n(XN["panel_rows"]))
mac("EligibleRows", n(SX["common_rows"]))
mac("ExactSnapshots", str(XN["snapshots"]))
mac("SnapshotEffViol", str(XN["snapshot_availability_control"]["effective_date_violations"]))
mac("SnapshotFileViol", str(XN["snapshot_availability_control"]["file_date_violations"]))
assert XN["snapshot_availability_control"]["status"] == "PASS" and XN["snapshot_availability_control"]["snapshots_checked"] == XN["snapshots"]
mac("ExactChangedRows", n(XN["rows_structural_feature_changed"]))
mac("KnownOverlapAll", str(XN["known_overlap_rows_all"]))
mac("KnownOverlapTest", str(XN["known_overlap_rows_primary_test"]))
mac("PosRFour", n(P["labels"]["r4_year_based_pos"]))
mac("PosDate", n(P["labels"]["date_aligned_pos_unbounded"]))
mac("PosRFourNotDate", n(P["labels"]["r4_pos_not_date_pos"]))
mac("PosDateNotRFour", n(P["labels"]["date_pos_not_r4_pos"]))
mac("PosDateAtFYE", n(P["labels"]["date_aligned_pos_P_equals_D"]))
mac("NetDiffLabels", str(P["labels"]["r4_year_based_pos"] - P["labels"]["date_aligned_pos_unbounded"]))
mac("NinetyDayDiff", str(P["labels"]["date_aligned_pos_P_equals_D"] - P["labels"]["date_aligned_pos_unbounded"]))
assert P["labels"]["date_aligned_pos_P_equals_D"] - P["labels"]["date_aligned_pos_unbounded"] > 0.5 * (P["labels"]["r4_year_based_pos"] - P["labels"]["date_aligned_pos_unbounded"])
mac("FraudFilings", n(J["paper_numbers"]["restatements"]["res_fraud"]))
mac("FraudUsableFilings", n(D["extraction"]["fraud_flagged_filings"]))
mac("ExtractBound", "31 December 2024")
cz = FD["censoring"]
mac("EligiblePosDate", n(cz["eligible_positives"]))
mac("LagMedian", r(cz["lag_quantiles"]["0.5"], 1))
mac("LagNinety", r(cz["lag_quantiles"]["0.9"], 1))
for L, w in ((1, "One"), (2, "Two"), (3, "Three")):
    mac(f"ShareLagLe{w}", pct(cz["share_lag_le"][str(L)]))
    mac(f"LastYearL{w}", str(cz["last_admissible"][str(L)]))
early = FD["censoring"]["eligible_early_share_lag_gt"]
mac("EarlyEligiblePos", str(FD["censoring"]["eligible_positives_2004_2014"]))
mac("EarlyLagGtOne", pct(early["1"]))
mac("EarlyLagGtTwo", pct(early["2"]))
fs = D["fixed_split"]
mac("RFourTestPos", str(fs["test_positives"]))
mac("RFourTrainPos", str(fs["train_positives"]))
mac("StraddleTestPos", str(fs["test_positive_firm_years_on_spell_covering_2017_or_earlier"]))
assert fs["test_positive_firm_years_on_spell_covering_2017_or_earlier"] == fs["test_positive_firm_years_at_firms_with_train_positive"]
mac("StraddleShare", pct(fs["test_positive_firm_years_on_spell_covering_2017_or_earlier"] / fs["test_positives"]))
mac("TrainPosAfterCutoff", str(fs["train_positives_filed_after_2017"]))
pyr = D["positives_by_year"]
mac("RFourPosEarlyMin", str(min(pyr[str(y)] for y in range(2004, 2018))))
mac("RFourPosEarlyMax", str(max(pyr[str(y)] for y in range(2004, 2018))))
mac("RFourPosLateMin", str(min(pyr[str(y)] for y in range(2018, 2024))))
mac("RFourPosLateMax", str(max(pyr[str(y)] for y in range(2018, 2024))))
pur = P["r4_fixed_split_purge_straddling_test_firms"]
mac("PurgeFirms", str(pur["purged_firms"]))
mac("PurgeTestPos", str(pur["test_pos"]))
mac("PurgeFin", r(pur["FIN"]["roc"], 3))
mac("PurgeNetSeven", r(pur["FIN+NET7"]["roc"], 3))
mac("PurgeDeltaNet", sg(pur["d_net4"], 3))
mac("PurgeDeltaNetPts", pp(pur["d_net4"], 2))
mac("PurgeDeltaNetSevenPts", pp(pur["d_net7"], 2))
mac("RFourFin", r(J["paper_numbers"]["fixed_split"]["FIN"]["roc"], 3))
mac("RFourFinFour", r(J["paper_numbers"]["fixed_split"]["FIN"]["roc"], 4))
mac("RFourNetFour", r(J["paper_numbers"]["fixed_split"]["FIN_NET4"]["roc"], 4))
mac("RFourDelta", sg(J["paper_numbers"]["fixed_split"]["FIN_NET4"]["roc"] - J["paper_numbers"]["fixed_split"]["FIN"]["roc"], 4))
mac("RFourDeltaPts", pp(J["paper_numbers"]["fixed_split"]["FIN_NET4"]["roc"] - J["paper_numbers"]["fixed_split"]["FIN"]["roc"], 2))
mac("DateLabelDeltaPts", pp(P["waterfall"]["W1_date_label"]["d_net4"], 1))
mac("CutoffLabelDeltaPts", pp(P["waterfall"]["W2_train_labels_known_at_cutoff"]["d_net4"], 1))
mac("CutoffLabelTestPos", str(P["waterfall"]["W2_train_labels_known_at_cutoff"]["test_pos"]))
assert round(P["waterfall"]["W0_r4_fixed_split"]["FIN"]["roc"], 4) == J["paper_numbers"]["fixed_split"]["FIN"]["roc"]
mac("CutoffEighteen", "28 September 2018")
assert P["waterfall"]["W2_train_labels_known_at_cutoff"]["cutoff"] == "2018-09-28"

# ---------------- final exact-P, at-risk primary ensemble ----------------
B = XE["at_risk_exact"]
prim = P["W4_primary_L3_seed42"]
mac("TestYearsFrom", str(prim["test_years"][0]))
mac("TestYearsTo", str(prim["test_years"][1]))
mac("PrimTestPos", str(B["test_pos"]))
mac("PrimTestRows", n(B["test_n"]))
assert B["test_pos"] == FC["test_pos"] and B["test_n"] == FC["test_rows"]
assert CS["positive_firm_years"] == B["test_pos"]
mac("PrimaryPositiveFirms", str(CS["distinct_positive_firms"]))
mac("PrimaryFirstRevelations", str(CS["distinct_first_revelations"]))
_tl = CS["anonymised_timeline"]
mac("TimelineFiscalYear", str(_tl["fiscal_year"]))
mac("TimelineFiscalEnd", date_long(_tl["fiscal_year_end"]))
mac("TimelinePrediction", date_long(_tl["prediction_date"]))
mac("TimelineCutoff", date_long(_tl["test_year_training_cutoff"]))
mac("TimelineFiling", date_long(_tl["first_qualifying_filing"]))
mac("TimelineLagDays", str(_tl["days_prediction_to_filing"]))
mac("TimelineBoardEvents", str(_tl["available_board_events_for_focal_firm"]))
_be = CS["anonymised_board_event"]
mac("BoardExamplePrediction", date_long(_be["prediction_date"]))
mac("BoardExampleEffective", date_long(_be["effective_date"]))
mac("BoardExampleFiled", date_long(_be["feed_file_date"]))
mac("BoardExampleFileLagDays", str(_be["days_file_after_prediction"]))
_ac = CS["financial_denominator_check"]
mac("FundaSourceRows", n(FLOW["funda_bao_rows"]))
mac("AssetCheckRows", n(_ac["post_cik_dedup_rows"]))
mac("AssetMissing", str(_ac["missing_total_assets"]))
mac("AssetZero", str(_ac["zero_total_assets"]))
mac("AssetNegative", str(_ac["negative_total_assets"]))
mac("PrimTrainPosMin", str(min(v["training_positive_rows"] for v in EMB["flow"].values())))
mac("PrimTrainPosMax", str(max(v["training_positive_rows"] for v in EMB["flow"].values())))
mac("EnsFin", r(B["auc"]["FIN"], 3))
mac("EnsNetFour", r(B["auc"]["FIN+NET4"], 3))
mac("EnsNetSeven", r(B["auc"]["FIN+NET7"], 3))
b4, b7 = BR["recomputed"]["FIN+NET4"], BR["recomputed"]["FIN+NET7"]
assert abs(b4["delta"] - B["net4_vs_fin"]["delta"]) < 1e-12 and abs(b7["delta"] - B["net7_vs_fin"]["delta"]) < 1e-12
mac("EnsDeltaFour", sg(b4["delta"], 3)); mac("EnsDeltaFourPts", pp(b4["delta"])); mac("EnsCIFour", ci(b4)); mac("EnsCIFourPts", cipp(b4)); mac("EnsPFour", r(b4["p_gt_zero"], 2))
mac("EnsDeltaSeven", sg(b7["delta"], 3)); mac("EnsCISeven", ci(b7)); mac("EnsDeltaSevenPts", pp(b7["delta"])); mac("EnsCISevenPts", cipp(b7))
mac("MDEFourPts", r(100 * 2.8016 * b4["se"], 1)); mac("MDESevenPts", r(100 * 2.8016 * b7["se"], 1))
mac("BootstrapMinPos", str(BR["bootstrap"]["minimum_positives"])); mac("BootstrapValid", n(BR["recomputed"]["FIN+NET4"]["n_valid"])); mac("BootstrapRequested", n(BR["bootstrap"]["replicates"]))
assert BR["recomputed"]["FIN+NET4"]["n_valid"] == BR["recomputed"]["FIN+NET7"]["n_valid"] == BR["bootstrap"]["replicates"]
assert b4["lo"] < 0 < b4["hi"] and b7["lo"] < 0 < b7["hi"]
seedvals = B["per_seed_net4"]
mac("SeedsMeanDeltaPts", pp(sum(seedvals) / len(seedvals), 2)); mac("SeedsSDPts", r(100 * __import__("statistics").stdev(seedvals), 2)); mac("SeedsPositive", str(sum(x > 0 for x in seedvals))); mac("SeedsN", str(len(seedvals)))
# Retain calendar-year seed-42 macros only for the change waterfall.
mac("SeedFortyTwoDelta", sg(prim["d_FIN+NET4"], 3)); mac("SeedFortyTwoCI", ci(prim["boot_net4"]))
mac("FullExactDeltaPts", pp(XE["primary_exact"]["net4_vs_fin"]["delta"])); mac("FullExactCIPts", cipp(XE["primary_exact"]["net4_vs_fin"]))
mac("EligibilityFinChangePts", pp(B["auc"]["FIN"] - XE["primary_exact"]["auc"]["FIN"], 2))
mac("EligibilityNetChangePts", pp(B["auc"]["FIN+NET4"] - XE["primary_exact"]["auc"]["FIN+NET4"], 2))
mac("EligibilityDeltaChangePts", pp(b4["delta"] - XE["primary_exact"]["net4_vs_fin"]["delta"], 2))
mac("AnnualGraphDeltaPts", pp(SX["additional"]["annual_graph"]["net4_vs_fin"]["delta"])); mac("AnnualGraphCIPts", cipp(SX["additional"]["annual_graph"]["net4_vs_fin"]))
mac("ExcludedKnownRows", str(B["excluded_panel_rows"])); mac("ExcludedKnownTestRows", str(B["excluded_primary_test_rows"])); mac("ExcludedKnownTestPos", str(XE["primary_exact"]["test_pos"] - B["test_pos"]))
mac("PrimaryRefits", str(B["refits"]))
assert FC["status"] == "PASS" and FC["abs_diff_delta"] < 1e-12
# Descriptive rare-event screening metrics on the frozen primary scores.
mac("PrimaryPrevalencePct", r(100 * OM["prevalence"], 2))
for key, word in (("FIN", "Fin"), ("FIN+NET4", "NetFour"), ("FIN+NET7", "NetSeven")):
    z = OM["metrics"][key]
    mac(f"{word}PRAUC", r(z["pr_auc"], 4))
    mac(f"{word}TopHits", str(z["hits"]))
    mac(f"{word}TopFlagged", str(z["flagged"]))
    mac(f"{word}TopPrecisionPct", r(100 * z["precision_top1"], 2))
    mac(f"{word}TopRecallPct", r(100 * z["recall_top1"], 2))
    mac(f"{word}TopLift", r(z["lift_top1"], 1))
for key, word in (("FIN+NET4", "NetFour"), ("FIN+NET7", "NetSeven")):
    for metric, suffix in (("pr_auc", "PRAUCDelta"), ("precision_top1", "TopPrecisionDeltaPct"), ("recall_top1", "TopRecallDeltaPct")):
        z = OM["paired_firm_bootstrap"][key][metric]
        scale = 100 if metric != "pr_auc" else 1
        mac(f"{word}{suffix}", sg(scale * z["delta"], 4 if metric == "pr_auc" else 2))
        mac(f"{word}{suffix}CI", f"[{sg(scale*z['lo'], 4 if metric == 'pr_auc' else 2)}, {sg(scale*z['hi'], 4 if metric == 'pr_auc' else 2)}]")
        assert z["lo"] <= 0 <= z["hi"]
assert OM["metrics"]["FIN"]["flagged"] == OM["metrics"]["FIN+NET4"]["flagged"] == OM["metrics"]["FIN+NET7"]["flagged"]
for key, word in (("FIN+NET4", "NetFour"), ("FIN+NET7", "NetSeven")):
    z = OM["top1_hit_overlap"][key]
    mac(f"{word}CommonHits", str(z["common_with_FIN"]))
    mac(f"{word}NewHits", str(z["new_vs_FIN"]))
    mac(f"{word}LostHits", str(z["lost_vs_FIN"]))
mac("EqualYearFin", r(OM["equal_year_mean_auc"]["FIN"], 3))
mac("EqualYearNetFour", r(OM["equal_year_mean_auc"]["FIN+NET4"], 3))
mac("EqualYearDeltaPts", pp(OM["equal_year_mean_auc"]["FIN+NET4"] - OM["equal_year_mean_auc"]["FIN"]))
mac("PosWeightedFin", r(OM["positive_count_weighted_auc"]["FIN"], 3))
mac("PosWeightedNetFour", r(OM["positive_count_weighted_auc"]["FIN+NET4"], 3))
mac("PosWeightedDeltaPts", pp(OM["positive_count_weighted_auc"]["FIN+NET4"] - OM["positive_count_weighted_auc"]["FIN"]))
yd = [v["delta_NET4"] for v in OM["per_year_auc"].values()]
mac("YearDeltaMinPts", pp(min(yd))); mac("YearDeltaMaxPts", pp(max(yd))); mac("YearDeltaPositive", str(sum(x > 0 for x in yd))); mac("YearCount", str(len(yd)))

# ---------------- final permutation null ----------------
C = XP
_perm_exceed = sum(x >= C["observed"] for x in C["null"])
assert _perm_exceed == 41 and abs(C["p_one_sided"] - (_perm_exceed + 1) / (C["n_perm"] + 1)) < 1e-12
mac("PermN", str(C["n_perm"])); mac("PermNullMean", sg(C["null_mean"], 3)); mac("PermNullNinetyFive", sg(C["null_p95"], 3)); mac("PermNullMeanPts", pp(C["null_mean"], 2)); mac("PermNullNinetyFivePts", pp(C["null_p95"], 2)); mac("PermExceed", str(_perm_exceed)); mac("PermExceedShare", r(_perm_exceed / C["n_perm"], 2)); mac("PermP", r(C["p_one_sided"], 3)); mac("PermRefits", str(C["refits"])); mac("PermFits", n(C["fits_total"]))
assert abs(C["observed"] - b4["delta"]) < 1e-12

# ---------------- final exact-P, at-risk robustness ----------------
F = SX["additional"]
for k, w in (("lag_1", "One"), ("lag_2", "Two"), ("lag_4", "Four")):
    mac(f"Lag{w}Pos", str(F[k]["test_pos"])); mac(f"Lag{w}DeltaPts", pp(F[k]["net4_vs_fin"]["delta"])); mac(f"Lag{w}CIPts", cipp(F[k]["net4_vs_fin"]))
    assert F[k]["net4_vs_fin"]["lo"] < 0 < F[k]["net4_vs_fin"]["hi"]
DI = F["industry"]
mac("SicOneAuc", r(DI["auc_base"], 3)); mac("SicOneNetAuc", r(DI["auc_net"], 3)); mac("NetOverSicDeltaPts", pp(DI["net4_vs_base"]["delta"])); mac("NetOverSicCIPts", cipp(DI["net4_vs_base"]))
assert DI["net4_vs_base"]["lo"] < 0 < DI["net4_vs_base"]["hi"]

# ---------------- final specification curve ----------------
LABELS = {
 "V0_w3_unweighted":"Event look-back $w=3$", "V0_w3_weighted":"Event look-back $w=3$, weighted", "V0_w4_unweighted":"Primary (exact-P, at risk)", "V0_w4_weighted":"Event look-back $w=4$, weighted",
 "V0_w5_unweighted":"Event look-back $w=5$", "V0_w5_weighted":"Event look-back $w=5$, weighted", "V1_drop5plus_w4_unweighted":"Drop names at 5+ firms", "V2_middlereq_w4_unweighted":"Require middle name",
 "train_median":"Train-median imputation", "train_median_plus_indicators":"Median + missing indicators", "complete_cases":"Complete cases",
 "hgb_balanced":"Gradient boosting", "logit_class_weighted":"Logistic regression", "lag_1":"Maximum detection lag 1 year", "lag_2":"Maximum detection lag 2 years", "lag_4":"Maximum detection lag 4 years",
 "full_exact":"Retain already-revealed periods", "annual_graph":"Descriptive annual graph", "first_reported":"Hybrid first-reported replacement", "industry":"NET4 over FIN $+$ one-digit SIC"}
CATEGORIES = {"V0_w4_unweighted":"Primary specification", "full_exact":"Information-rule violation", "annual_graph":"Information-rule violation", "lag_1":"Horizon/sample change", "lag_2":"Horizon/sample change", "lag_4":"Horizon/sample change", "complete_cases":"Horizon/sample change"}
sc = []
for group in ("network", "missing", "learner"):
    for key, val in SX[group].items(): sc.append({"label": LABELS[key], "category": CATEGORIES.get(key, "Measurement/model alternative"), **val["net4_vs_fin"]})
for key, val in SX["additional"].items(): sc.append({"label": LABELS[key], "category": CATEGORIES.get(key, "Measurement/model alternative"), **val.get("net4_vs_fin", val.get("net4_vs_base"))})
mac("SpecN", str(len(sc))); mac("SpecMinPts", pp(min(x["delta"] for x in sc))); mac("SpecMaxPts", pp(max(x["delta"] for x in sc))); mac("SpecPositive", str(sum(x["delta"] > 0 for x in sc))); mac("SpecExclZeroPos", str(sum(x["lo"] > 0 for x in sc)))
assert len(sc) == SX["summary"]["n_specs"] and sum(x["hi"] < 0 for x in sc) == 0
mac("SpecNetN", str(len(SX["network"]))); mac("SpecMinLabel", min(sc, key=lambda x: x["delta"])["label"].lower()); mac("SpecMaxLabel", max(sc, key=lambda x: x["delta"])["label"].lower())
mac("CompleteRows", n(SX["missing"]["complete_cases"]["rows"])); mac("CompletePos", str(SX["missing"]["complete_cases"]["test_pos"])); mac("MedianFin", r(SX["missing"]["train_median"]["auc_fin"], 3)); mac("MiddleCoverage", pct(SX["network"]["V2_middlereq_w4_unweighted"]["node_coverage"]))
mac("SpecMedianDeltaPts", pp(SX["missing"]["train_median"]["net4_vs_fin"]["delta"]))
mac("SpecLogitDeltaPts", pp(SX["learner"]["logit_class_weighted"]["net4_vs_fin"]["delta"]))
mac("SpecDropFiveDeltaPts", pp(SX["network"]["V1_drop5plus_w4_unweighted"]["net4_vs_fin"]["delta"], 2))
mac("SpecDropFiveCIPts", cipp(SX["network"]["V1_drop5plus_w4_unweighted"]["net4_vs_fin"], 2))
mac("SpecMiddleDeltaPts", pp(SX["network"]["V2_middlereq_w4_unweighted"]["net4_vs_fin"]["delta"], 2))
mac("SpecMiddleCIPts", cipp(SX["network"]["V2_middlereq_w4_unweighted"]["net4_vs_fin"], 2))

# ---------------- leakage mechanisms ----------------
mac("LadHonest", r(LK["L0_honest"]["roc"], 3))
mac("LadHonestPos", str(LK["L0_honest"]["pos"]))
mac("LadHonestN", n(LK["L0_honest"]["n"]))
mac("LadHonestFin", r(LK["L0_honest"]["FIN_only"]["roc"], 3))
mac("LadHonestIncrementPts", pp(LK["L0_honest"]["roc"] - LK["L0_honest"]["FIN_only"]["roc"]))
mac("LadTrainFull", r(LK["L1_train_labels_complete_db"]["roc"], 3))
mac("LadTrainFullDeltaPts", pp(LK["L1_train_labels_complete_db"]["roc"] - LK["L0_honest"]["roc"], 1))
mac("LadFullTest", r(LK["L2_complete_db_labels_train_test_2018_2023"]["roc"], 3))
mac("LadGroupCV", r(LK["L3g_firm_grouped_5fold_cv"]["roc_mean"], 3))
mac("LadRandomCV", r(LK["L3_random_firm_year_5fold_cv"]["roc_mean"], 3))
mac("LadRandomVsGroupPts", pp(LK["L3_random_firm_year_5fold_cv"]["roc_mean"] - LK["L3g_firm_grouped_5fold_cv"]["roc_mean"], 1))
mac("LadSmote", r(LK["L4_smote_before_random_5fold_cv"]["roc_mean"], 4))
mac("LadSmoteSynth", n(LK["L4_smote_before_random_5fold_cv"]["synthetic_positives"]))
mac("LadPoolPos", str(LK["L3_random_firm_year_5fold_cv"]["pos"]))
mac("LadPoolN", n(LK["L3_random_firm_year_5fold_cv"]["n"]))
mac("LadSmoteAugPos", n(LK["L3_random_firm_year_5fold_cv"]["pos"] + LK["L4_smote_before_random_5fold_cv"]["synthetic_positives"]))
mac("LadSmoteAugN", n(LK["L4_smote_before_random_5fold_cv"]["n"]))
mac("LadSicTrain", r(LK["B0_sic2_rate_train_only"]["roc"], 3))
mac("LadSicFull", r(LK["B1_sic2_rate_complete_db_all_years"]["roc"], 3))
mac("LadSicFullDeltaPts", pp(LK["B1_sic2_rate_complete_db_all_years"]["roc"] - LK["B0_sic2_rate_train_only"]["roc"], 1))
mac("LadSicTrainVsHonestPts", pp(LK["B0_sic2_rate_train_only"]["roc"] - LK["L0_honest"]["roc"], 1))
mac("LadSicFullVsHonestPts", pp(LK["B1_sic2_rate_complete_db_all_years"]["roc"] - LK["L0_honest"]["roc"], 1))
CL = LK["C_neighbour_timing_and_own_flag"]
mac("LadNbOne", r(CL["neighbour_h1"]["roc"], 3))
mac("LadNbTwo", r(CL["neighbour_h2"]["roc"], 3))
mac("LadNbThree", r(CL["neighbour_h3"]["roc"], 3))
mac("LadNbAll", r(CL["neighbour_all"]["roc"], 3))
for h, word in (("1", "One"), ("2", "Two"), ("3", "Three"), ("all", "All")):
    z = NI["windows"][h]
    g = z["additional_first_filing_firms_present_in_graph_per_snapshot"]
    mac(f"Nb{word}AddedMean", r(g["mean"], 1))
    mac(f"Nb{word}AddedRange", f"{g['min']}--{g['max']}")
    mac(f"Nb{word}RowsChanged", str(z["test_rows_either_exposure_changed_vs_h0"]))
mac("LadOwn", r(CL["own_flag_with_leak_free_neighbours"]["roc"], 3))
mac("LadOwnDeltaPts", pp(CL["own_flag_with_leak_free_neighbours"]["roc"] - LK["L0_honest"]["roc"], 1))
mac("LadNeighbourBestDeltaPts", pp(max(CL[f"neighbour_{h}"]["roc"] for h in ("h1", "h2", "h3", "all")) - LK["L0_honest"]["roc"], 1))
mac("LadNeighbourWorstDeltaPts", pp(min(CL[f"neighbour_{h}"]["roc"] for h in ("h1", "h2", "h3", "all")) - LK["L0_honest"]["roc"], 1))
mac("LadNeighbourMaxAbsPts", r(100 * max(abs(CL[f"neighbour_{h}"]["roc"] - LK["L0_honest"]["roc"]) for h in ("h1", "h2", "h3", "all")), 1))
mac("LadOwnAll", r(CL["own_flag_with_unrestricted_neighbours"]["roc"], 3))
nbseq = [LK["L0_honest"]["roc"], CL["neighbour_h1"]["roc"], CL["neighbour_h2"]["roc"], CL["neighbour_h3"]["roc"], CL["neighbour_all"]["roc"]]
assert not all(a <= b for a, b in zip(nbseq, nbseq[1:])) and not all(a >= b for a, b in zip(nbseq, nbseq[1:]))
assert LK["L3_random_firm_year_5fold_cv"]["roc_mean"] > LK["L3g_firm_grouped_5fold_cv"]["roc_mean"]
b2 = LK["B2_balanced_test_set"]
mac("BalRocIntact", r(b2["intact"]["roc"], 3))
mac("BalRocBal", r(b2["balanced_mean_200"]["roc"], 3))
mac("BalPrecIntact", r(b2["intact"]["precision"], 3))
mac("BalPrecBal", r(b2["balanced_mean_200"]["precision"], 2))
mac("BalFIntact", r(b2["intact"]["f1"], 3))
mac("BalFBal", r(b2["balanced_mean_200"]["f1"], 2))
mac("BalAccIntact", r(b2["intact"]["accuracy"], 2))
mac("BalAccBal", r(b2["balanced_mean_200"]["accuracy"], 2))
assert LK["C_two_route_check_leak_free_exposure"]["max_abs_diff_ratio"] == 0

# ---------------- alternative outcomes ----------------
ALT = J["r5_alternative_labels"]
for key, word in (("broad", "Broad"), ("aaer_associated", "AAER")):
    av = ALT[key]
    mac(f"{word}AllPos", str(av["positives_all_years"]))
    mac(f"{word}TestPos", str(av["test_pos"]))
    mac(f"{word}Fin", r(av["auc"]["FIN"], 3))
    mac(f"{word}Net", r(av["auc"]["FIN+NET4"], 3))
    mac(f"{word}DeltaPts", pp(av["net4_vs_fin"]["delta"]))
    mac(f"{word}CIPts", cipp(av["net4_vs_fin"]))
    assert av["net4_vs_fin"]["lo"] < 0 < av["net4_vs_fin"]["hi"]
mac("AAERMatchedReleases", str(ALT["aaer_matched_releases"]))
mac("AAERMatchedFirms", str(ALT["aaer_matched_firms"]))
mac("AAERFraudFirms", str(ALT["aaer_matched_firms_with_fraud_flag"]))
mac("AAERAccountingFirms", str(ALT["aaer_matched_firms_with_accounting_restatement"]))
mac("AAERFraudShare", pct(ALT["aaer_share_with_fraud_flag"]))
mac("AAERAccountingShare", pct(ALT["aaer_share_with_accounting_restatement"]))

# ---------------- data vintage ----------------
mac("FundaExtract", "2 September 2026")
mac("SecQuarters", "71")
mac("SecMatchedRows", n(FR["panel_rows_matched_to_sec"]))
mac("SecMatchedPos", str(FR["matched_by_group"]["fraud_positive"]))
dg = FR["firm_year_share_any_accepted_item_differs"]
sec_comparable = sum(v["n"] for v in dg.values())
sec_comparable_pos = dg["fraud_positive"]["n"]
mac("SecComparableRows", n(sec_comparable))
mac("SecComparablePos", str(sec_comparable_pos))
mac("SecNoComparableRows", n(FR["panel_rows_matched_to_sec"] - sec_comparable))
mac("SecNoComparablePos", str(FR["matched_by_group"]["fraud_positive"] - sec_comparable_pos))
assert sec_comparable <= FR["panel_rows_matched_to_sec"] and sec_comparable_pos <= FR["matched_by_group"]["fraud_positive"]
mac("SecAccepted", str(len(FR["accepted_items"])))
mac("SecItems", str(len(FR["items"])))
dg = FR["firm_year_share_any_accepted_item_differs"]
mac("SecDiffNone", pct(dg["no_restatement"]["share"]))
mac("SecDiffOther", pct(dg["other_restated_period"]["share"]))
mac("SecDiffFraud", pct(dg["fraud_positive"]["share"]))
assert dg["no_restatement"]["share"] < dg["other_restated_period"]["share"] < dg["fraud_positive"]["share"]
it = FR["items"]
for item, w in (("ni", "Ni"), ("ceq", "Ceq"), ("ib", "Ib"), ("act", "Act"), ("at", "At")):
    mac(f"Agree{w}None", pct(it[item]["no_restatement"]["agree_share"], 1))
    mac(f"Agree{w}Fraud", pct(it[item]["fraud_positive"]["agree_share"], 1))
mac("SecChangedRows", n(FRP["panel_rows_with_any_feature_changed"]))
mac("SecChangedPos", str(FRP["positives_with_any_feature_changed"]))
_xc = FRP["comparison_change_cross_tab"]
assert _xc["comparable_rows"] == sec_comparable and _xc["comparable_positives"] == sec_comparable_pos
assert _xc["changed_and_comparable_rows"] + _xc["changed_outside_comparable_rows"] == FRP["panel_rows_with_any_feature_changed"]
mac("SecChangedComparableRows", n(_xc["changed_and_comparable_rows"]))
mac("SecChangedComparablePos", str(_xc["changed_and_comparable_positives"]))
mac("SecChangedOutsideComparableRows", str(_xc["changed_outside_comparable_rows"]))
mac("SecChangedOutsideComparablePos", str(_xc["changed_outside_comparable_positives"]))
frx = SX["additional"]["first_reported"]
mac("FrFin", r(frx["auc_fin"], 3))
mac("FrNet", r(frx["auc_net"], 3))
mac("FrFinGainPts", pp(frx["auc_fin"] - B["auc"]["FIN"]))
mac("FrDeltaPts", pp(frx["net4_vs_fin"]["delta"]))
mac("FrCIPts", cipp(frx["net4_vs_fin"]))
assert frx["net4_vs_fin"]["lo"] < 0 < frx["net4_vs_fin"]["hi"]
mac("PointTimeRows", n(PT["test_n"]))
mac("PointTimePos", str(PT["test_pos"]))
mac("PointTimeLateRows", n(PT["primary_late_rows"]))
mac("PointTimeMissingRows", n(PT["primary_missing_rows"]))
mac("PointTimeLatePos", str(PT["primary_late_positives"]))
mac("PointTimeMissingPos", str(PT["primary_missing_positives"]))
mac("PointTimeFin", r(PT["auc"]["FIN15"], 3))
mac("PointTimeNet", r(PT["auc"]["FIN15+NET4"], 3))
mac("PointTimeDeltaPts", pp(PT["net4_vs_fin15"]["delta"]))
mac("PointTimeCIPts", cipp(PT["net4_vs_fin15"]))
assert PT["n_financial_features"] == 15 and PT["net4_vs_fin15"]["lo"] < 0 < PT["net4_vs_fin15"]["hi"]
mac("MatureFin", r(MT["auc"]["FIN"], 3)); mac("MatureNet", r(MT["auc"]["FIN+NET4"], 3)); mac("MatureDeltaPts", pp(MT["net4_vs_fin"]["delta"])); mac("MatureCIPts", cipp(MT["net4_vs_fin"]))
mac("MatureTrainRowsMin", n(min(v["train_rows"] for v in MT["flow"].values()))); mac("MatureTrainRowsMax", n(max(v["train_rows"] for v in MT["flow"].values())))
mac("MatureTrainPosMin", str(min(v["train_pos"] for v in MT["flow"].values()))); mac("MatureTrainPosMax", str(max(v["train_pos"] for v in MT["flow"].values())))
assert MT["net4_vs_fin"]["lo"] < 0 < MT["net4_vs_fin"]["hi"]
mac("EmbargoRowsRemoved", n(EMB["rows_removed"])); mac("EmbargoPosRemoved", str(EMB["positives_removed"])); mac("EmbargoRows", n(EMB["test_n"])); mac("EmbargoPos", str(EMB["test_pos"]))
mac("EmbargoFin", r(EMB["auc"]["FIN"], 3)); mac("EmbargoNet", r(EMB["auc"]["FIN+NET4"], 3)); mac("EmbargoDeltaPts", pp(EMB["net4_vs_fin"]["delta"])); mac("EmbargoCIPts", cipp(EMB["net4_vs_fin"]))
assert EMB["test_n"] + EMB["rows_removed"] == B["test_n"] and EMB["test_pos"] + EMB["positives_removed"] == B["test_pos"] and EMB["net4_vs_fin"]["lo"] < 0 < EMB["net4_vs_fin"]["hi"]
un, rs = VC["wrds_csa_unrestated"], VC["wrds_csa_restated"]
mac("SnapFirms", n(J["r5_wrds_vintage_probe2"]["sample_tables"]["snapsamp.wrds_csa_unrestated"]["n_gvkey"]))
mac("SnapMatched", n(un["matched_firm_years"]))
mac("SnapPos", str(un["fraud_positive"]["n"]))
mac("SnapUnrestNone", pct(un["no_restatement"]["share_all_27_items_equal"]))
mac("SnapUnrestFraud", pct(un["fraud_positive"]["share_all_27_items_equal"]))
mac("SnapRestNone", pct(rs["no_restatement"]["share_all_27_items_equal"]))
mac("SnapRestFraud", pct(rs["fraud_positive"]["share_all_27_items_equal"]))
mac("IndepRows", n(FC["panel_rows"]))
assert FC["status"] == "PASS" and FC["abs_diff_delta"] < 1e-12
BD = J["paper_numbers"]["boardex_trial_diag"]
NM = J["paper_numbers"]["name_matching"]
mac("BoardExRows", n(BD["rows"]))
mac("BoardExPersons", n(BD["persons"]))
mac("BoardExCompanies", n(BD["companies"]))
mac("BoardExFalseSplit", r(BD["false_split_pct"], 2))
mac("BoardExFalseMergeFirstLast", r(BD["false_merge_pct_firstlast"], 2))
mac("BoardExFalseMergeFull", r(BD["false_merge_pct_fullname"], 2))
mac("NamesFivePlus", n(NM["names_5plus_firms"]))
mac("NamesTotal", n(NM["names"]))
mac("NamesFivePlusPct", r(NM["names_5plus_firms_pct"], 2))

with open(os.path.join(MS, "numbers.tex"), "w") as fh:
    fh.write("% AUTO-GENERATED by code/38_r5_make_numbers_tables.py from results/r5_*.json — do not edit\n")
    for k, v in MAC.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


# ================= tables =================
def wt(name, body):
    with open(os.path.join(TAB, name), "w") as fh:
        fh.write("% AUTO-GENERATED by code/38_r5_make_numbers_tables.py — do not edit\n" + body)


W = P["waterfall"]
rows = [("Calendar-year fixed split", W["W0_r4_fixed_split"]),
        ("Old split after seven-firm purge (earlier implementation diagnostic)", pur),
        ("$+$ canonical row order", W["W0b_canonical_order"]),
        ("$+$ date-aligned label (prediction date $P$)", W["W1_date_label"]),
        ("$+$ training labels known at the cutoff", W["W2_train_labels_known_at_cutoff"]),
        ("$+$ common detection lag $L=3$ (test 2018--2020)", W["W3_common_lag_L3"])]
body = ""
for lab, v in rows:
    body += f"{lab} & {v['train_pos']} & {n(v['test_n'])} & {v['test_pos']} & {r(v['FIN']['roc'], 4)} & {r(v['FIN+NET4']['roc'], 4)} & {sg(v['d_net4'], 4)} \\\\\n"
body += (f"$+$ annual re-estimation, test {prim['test_years'][0]}--{prim['test_years'][1]}, seed 42 & "
         f"{min(prim['train_pos_by_test_year'].values())}--{max(prim['train_pos_by_test_year'].values())} & {n(prim['test_n'])} & {prim['test_pos']} & "
         f"{r(prim['FIN']['roc_pooled_rank'], 4)} & {r(prim['FIN+NET4']['roc_pooled_rank'], 4)} & {sg(prim['d_FIN+NET4'], 4)} \\\\\n")
for lab, val in (("$+$ ten-seed ensemble", XE["annual_network_canonical_order"]),
                 ("$+$ exact prediction-date graph", XE["primary_exact"]),
                 ("$+$ at-risk eligibility (primary)", XE["at_risk_exact"])):
    body += (f"{lab} & --- & {n(val['test_n'])} & {val['test_pos']} & {r(val['auc']['FIN'], 4)} & {r(val['auc']['FIN+NET4'], 4)} & {sg(val['net4_vs_fin']['delta'], 4)} \\\\\n")
purge_note = (f"The row-2 branch has {n(pur['test_n'])} test rows and {pur['test_pos']} positives; "
              f"FIN is {r(pur['FIN']['roc'], 4)}, FIN$+$NET4 is {r(pur['FIN+NET4']['roc'], 4)}, "
              f"and FIN$+$NET7 is {r(pur['FIN+NET7']['roc'], 4)} ({sg(pur['d_net7'], 4)} relative to FIN).")
wt("tab_waterfall.tex", r"""\begin{table}[H]
\centering
\caption{Sequential reconstruction from a calendar-year fixed split to the primary date-aligned design.}
\scriptsize
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
Design & Train pos. & Test rows & Test pos. & FIN & FIN$+$NET4 & $\Delta$ \\
\midrule
""" + body + r"""\bottomrule
\end{tabular}}
\\[4pt]
\begin{minipage}{\textwidth}\footnotesize \emph{Note:} ROC-AUC of RUSBoost, fraud label. Rows 1--6 use seed 42 on a fixed split. Row 2 is a branch from row 1: it removes seven old-split firms and is reported as a earlier-implementation diagnostic, not as a step in the reconstruction. """ + purge_note + r""" Rows 3--10 resume the sequential reconstruction. Rows 7--10 pool within-year ranks over annual test years; the last three average seeds 0--9. This is not a constant-sample ablation; test support changes where the displayed years or row and positive counts change. Rows 1--8 use the descriptive calendar-year graph; row 9 introduces exact prediction-date graphs, and row 10 adds at-risk eligibility. The 68--173 training-positive range in row 7 is measured before at-risk eligibility; the primary annual fits in row 10 contain 67--172 cutoff-known training positives. Exact-date graphs exclude director events after each prediction date. At-risk eligibility removes a firm year when fraud affecting that period was already revealed by the prediction date.\end{minipage}
\label{tab:waterfall}
\end{table}
""")

body_a = (f"FIN (28 items) & {r(B['auc']['FIN'], 3)} & --- & --- & --- \\\\\n"
          f"FIN$+$NET4 & {r(B['auc']['FIN+NET4'], 3)} & {sg(b4['delta'], 3)} & {ci(b4)} & {r(b4['p_gt_zero'], 2)} \\\\\n"
          f"FIN$+$NET7 & {r(B['auc']['FIN+NET7'], 3)} & {sg(b7['delta'], 3)} & {ci(b7)} & {r(b7['p_gt_zero'], 2)} \\\\\n")
body_b = (f"FIN (28 items) & {r(OM['metrics']['FIN']['pr_auc'],4)} & {OM['metrics']['FIN']['hits']}/{OM['metrics']['FIN']['flagged']} & {r(100*OM['metrics']['FIN']['precision_top1'],2)} & {r(100*OM['metrics']['FIN']['recall_top1'],2)} & {r(OM['metrics']['FIN']['lift_top1'],1)} \\\\\n"
          f"FIN$+$NET4 & {r(OM['metrics']['FIN+NET4']['pr_auc'],4)} & {OM['metrics']['FIN+NET4']['hits']}/{OM['metrics']['FIN+NET4']['flagged']} & {r(100*OM['metrics']['FIN+NET4']['precision_top1'],2)} & {r(100*OM['metrics']['FIN+NET4']['recall_top1'],2)} & {r(OM['metrics']['FIN+NET4']['lift_top1'],1)} \\\\\n"
          f"FIN$+$NET7 & {r(OM['metrics']['FIN+NET7']['pr_auc'],4)} & {OM['metrics']['FIN+NET7']['hits']}/{OM['metrics']['FIN+NET7']['flagged']} & {r(100*OM['metrics']['FIN+NET7']['precision_top1'],2)} & {r(100*OM['metrics']['FIN+NET7']['recall_top1'],2)} & {r(OM['metrics']['FIN+NET7']['lift_top1'],1)} \\\\\n")
wt("tab_main.tex", r"""\begin{table}[H]
\centering
\caption{Primary estimate: exact prediction-date, at-risk, ten-seed ensemble.}
\small
\textbf{Panel A: rank discrimination}\\[2pt]
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
Feature set & ROC-AUC & $\Delta$ vs FIN & Conditional 95\% interval & Bootstrap share $\Delta^*>0$ \\
\midrule
""" + body_a + r"""\bottomrule
\end{tabular}}
\\[7pt]
\textbf{Panel B: descriptive rare-event screening}\\[2pt]
\begin{tabular}{lccccc}
\toprule
Feature set & PR-AUC & Hits / flagged & Precision (\%) & Recall (\%) & Lift \\
\midrule
""" + body_b + r"""\bottomrule
\end{tabular}
\\[4pt]
\begin{minipage}{\textwidth}\footnotesize \emph{Note:} Test fiscal years """ + f"{prim['test_years'][0]}--{prim['test_years'][1]}" + r""" (""" + f"{n(B['test_n'])}" + r""" eligible firm years, """ + str(B['test_pos']) + r""" positives; prevalence """ + r(100*OM['prevalence'],2) + r""" percent). ROC-AUC and $\Delta$ use the 0--1 scale; one ROC-AUC point in the prose equals 0.01. Scores are within-year ranks averaged over seeds 0--9. Panel A intervals use 2{,}000 paired firm-bootstrap resamples and condition on the observed training samples, fitted ten-state ensembles and constructed graphs; they do not represent full repeated-sample uncertainty from graph construction, common-year shocks or training-sample changes. The last column is the share of bootstrap increments above zero, not a posterior probability. Panel B selects the top one percent in each original test year (""" + str(OM['metrics']['FIN']['flagged']) + r""" flagged firm years); those original annual flags are held fixed when firms are resampled for the precision and recall intervals. Lift is precision divided by prevalence. PR-AUC and top-one-percent metrics are descriptive screening summaries; the study estimates neither calibrated fraud probabilities nor the costs and benefits needed for a deployment threshold.\end{minipage}
\label{tab:main}
\end{table}
""")

year_body = "".join(f"{yr} & {v['n']:,} & {v['positives']} & {v['FIN']:.3f} & {v['FIN+NET4']:.3f} & {v['delta_NET4']:+.3f} \\\\\n" for yr, v in OM["per_year_auc"].items()).replace(",", "{,}")
wt("tab_year_auc.tex", r"""\begin{table}[H]
\centering
\caption{Annual ROC-AUC in the primary exact-date, at-risk design.}
\small
\begin{tabular}{lccccc}
\toprule
Fiscal year & Firm years & Positives & FIN & FIN$+$NET4 & $\Delta$ \\
\midrule
""" + year_body + r"""\midrule
Equal-year mean & & & """ + r(OM["equal_year_mean_auc"]["FIN"],3) + " & " + r(OM["equal_year_mean_auc"]["FIN+NET4"],3) + " & " + sg(OM["equal_year_mean_auc"]["FIN+NET4"]-OM["equal_year_mean_auc"]["FIN"],3) + r""" \\
Positive-count weighted mean & & & """ + r(OM["positive_count_weighted_auc"]["FIN"],3) + " & " + r(OM["positive_count_weighted_auc"]["FIN+NET4"],3) + " & " + sg(OM["positive_count_weighted_auc"]["FIN+NET4"]-OM["positive_count_weighted_auc"]["FIN"],3) + r""" \\
\bottomrule
\end{tabular}
\\[4pt]
\begin{minipage}{\textwidth}\footnotesize \emph{Note:} Each AUC is computed within one fiscal-year test set from the ten-seed average rank. The equal-year mean gives each year equal weight; the positive-count weighted mean weights by the number of positives. The pooled-rank AUC in the main table is a different estimand because it also compares percentile ranks across test years.\end{minipage}
\label{tab:yearauc}
\end{table}
""")

rob = [("Primary: exact graph, at risk, lag 3", f"{prim['test_years'][0]}--{prim['test_years'][1]}", B["test_n"], B["test_pos"], B["auc"]["FIN"], b4)]
for k, lab in (("lag_1", "Detection lag 1 year"), ("lag_2", "Detection lag 2 years"), ("lag_4", "Detection lag 4 years")):
    v=F[k]; rob.append((lab, f"{v['test_years'][0]}--{v['test_years'][1]}", v["test_n"], v["test_pos"], v["auc_fin"], v["net4_vs_fin"]))
for key,lab in (("full_exact","Retain already-revealed periods"),("annual_graph","Descriptive annual graph"),("first_reported","Hybrid first-reported replacement")):
    v=F[key];rob.append((lab,f"{prim['test_years'][0]}--{prim['test_years'][1]}",v["test_n"],v["test_pos"],v["auc_fin"],v["net4_vs_fin"]))
rob.append(("Strict original-filing FIN15 subset", f"{prim['test_years'][0]}--{prim['test_years'][1]}", PT["test_n"], PT["test_pos"], PT["auc"]["FIN15"], PT["net4_vs_fin15"]))
rob.append(("Fully mature training rows at each cutoff", f"{prim['test_years'][0]}--{prim['test_years'][1]}", MT["test_n"], MT["test_pos"], MT["auc"]["FIN"], MT["net4_vs_fin"]))
rob.append(("Firm embargo: exclude test firms with a prior positive", f"{prim['test_years'][0]}--{prim['test_years'][1]}", EMB["test_n"], EMB["test_pos"], EMB["auc"]["FIN"], EMB["net4_vs_fin"]))
v=F["industry"];rob.append(("NET4 over FIN $+$ one-digit SIC",f"{prim['test_years'][0]}--{prim['test_years'][1]}",v["test_n"],v["test_pos"],v["auc_base"],v["net4_vs_base"]))
body = "".join(f"{a} & {yrs} & {n(nrows)} & {p_} & {r(fin, 3)} & {sg(bb['delta'], 3)} & {ci(bb)} \\\\\n" for a, yrs, nrows, p_, fin, bb in rob)
wt("tab_robust.tex", r"""\begin{table}[H]
\centering
\caption{Censoring, eligibility, network timing, industry and data-vintage checks.}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
Specification & Test years & Test rows & Test pos. & Baseline ROC & $\Delta$ (NET4) & 95\% interval \\
\midrule
""" + body + r"""\bottomrule
\end{tabular}}
\\[4pt]
\begin{minipage}{\textwidth}\footnotesize \emph{Note:} Each row reports one diagnostic modification of the primary design. $\Delta$ and its interval use the 0--1 ROC-AUC scale; one point in the prose equals 0.01. Detection lags, retention of already-revealed periods, the strict original-filing subset and the firm embargo change test support; the strict subset also changes the predictor set, and mature training changes the training sample. Baseline is FIN except FIN15 in the strict original-filing row and FIN plus one-digit SIC in the industry row. The last admissible year falls as the detection lag lengthens because every test year must have the same observable follow-up.\end{minipage}
\label{tab:robust}
\end{table}
""")

def nb_info(h):
    z = NI["windows"][h]
    g = z["additional_first_filing_firms_present_in_graph_per_snapshot"]
    return f"{r(g['mean'], 1)} [{g['min']}--{g['max']}]", str(z["test_rows_either_exposure_changed_vs_h0"])

lad = [("Temporal FIN baseline (seed 42)", "a", LK["L0_honest"]["pos"], LK["L0_honest"]["FIN_only"]["roc"], "---", "---"),
       ("Temporal FIN$+$NET4 reference (seed 42)", "a", LK["L0_honest"]["pos"], LK["L0_honest"]["roc"], "0.0 [0--0]", "0"),
       ("Training labels from the complete database", "a", LK["L0_honest"]["pos"], LK["L1_train_labels_complete_db"]["roc"], "---", "---"),
       ("Industry fraud rate from training years", "a", LK["L0_honest"]["pos"], LK["B0_sic2_rate_train_only"]["roc"], "---", "---"),
       ("Industry fraud rate from the complete database", "a", LK["L0_honest"]["pos"], LK["B1_sic2_rate_complete_db_all_years"]["roc"], "---", "---"),
       ("Neighbour exposure, filings before the 1-year anniversary of $P$", "a", LK["L0_honest"]["pos"], CL["neighbour_h1"]["roc"], *nb_info("1")),
       ("Neighbour exposure, filings before the 2-year anniversary of $P$", "a", LK["L0_honest"]["pos"], CL["neighbour_h2"]["roc"], *nb_info("2")),
       ("Neighbour exposure, filings before the 3-year anniversary of $P$", "a", LK["L0_honest"]["pos"], CL["neighbour_h3"]["roc"], *nb_info("3")),
       ("Neighbour exposure, no timing rule", "a", LK["L0_honest"]["pos"], CL["neighbour_all"]["roc"], *nb_info("all")),
       ("Own-firm complete-database flag", "a", LK["L0_honest"]["pos"], CL["own_flag_with_leak_free_neighbours"]["roc"], "---", "---"),
       ("Firm-grouped 5-fold CV", "b", LK["L3g_firm_grouped_5fold_cv"]["pos"], LK["L3g_firm_grouped_5fold_cv"]["roc_mean"], "---", "---"),
       ("Random firm-year 5-fold CV", "b", LK["L3_random_firm_year_5fold_cv"]["pos"], LK["L3_random_firm_year_5fold_cv"]["roc_mean"], "---", "---"),
       ("SMOTE on the pooled data, then random 5-fold CV", "b", LK["L3_random_firm_year_5fold_cv"]["pos"], LK["L4_smote_before_random_5fold_cv"]["roc_mean"], "---", "---")]
body = "".join(f"{a} & ({s}) & {p_} & {r(v, 4 if v > 0.999 else 3)} & {added} & {changed} \\\\\n" for a, s, p_, v, added, changed in lad)
# Balanced-test threshold metrics are displayed in a separate panel below, not mixed into the ROC-AUC column.
wt("tab_leak.tex", r"""\begin{table}[H]
\centering
\caption{Evaluation-design mechanisms tested in one implementation.}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccc}
\toprule
Evaluation choice & Sample & Original positives & ROC-AUC & Added fraud firms in graph/snapshot, mean [range] & Test rows with changed exposure \\
\midrule
""" + body + r"""\bottomrule
\end{tabular}}
\\[5pt]
\textbf{Panel B: balanced-test threshold metrics}\\[2pt]
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcc}
\toprule
Metric & Intact temporal test set & Balanced 1:1 test set (mean of 200 draws) \\
\midrule
ROC-AUC & """ + r(b2['intact']['roc'],3) + " & " + r(b2['balanced_mean_200']['roc'],3) + r""" \\
Precision at threshold 0.5 & """ + r(b2['intact']['precision'],3) + " & " + r(b2['balanced_mean_200']['precision'],2) + r""" \\
F1 at threshold 0.5 & """ + r(b2['intact']['f1'],3) + " & " + r(b2['balanced_mean_200']['f1'],2) + r""" \\
\bottomrule
\end{tabular}}
\\[4pt]
\begin{minipage}{\textwidth}\footnotesize \emph{Note:} FIN$+$NET4, RUSBoost, seed 42. Sample (a) is a pre-eligibility mechanism panel: training fiscal years 2004--2017, test 2018--""" + str(J['r5_figure_data']['censoring']['last_admissible']['3']) + r""", cutoff-known labels, $L=3$, and exact prediction-date graphs; the FIN-only and FIN$+$NET4 temporal rows define the feature-set comparison; every other row in (a) differs from the FIN$+$NET4 temporal reference in one stated information choice. Table~\ref{tab:waterfall} row 6 instead uses the descriptive calendar-year graph, which explains its different FIN$+$NET4 AUC despite the same FIN AUC and positive count. Sample (b) contains """ + n(LK['L3g_firm_grouped_5fold_cv']['n']) + r""" firm years from 2004--2023 with complete-database labels and """ + str(LK['L3g_firm_grouped_5fold_cv']['pos']) + r""" original positives; its rows are compared with each other. In the neighbour rows, the added-firm column counts first-fraud-filing firms present in each exact graph beyond the $h=0$ reference; one first filing introduces each firm. The displayed mean and range are across exact test snapshots, and the last column counts the test rows whose neighbour count or ratio changes. The $h=0$ reconstruction matches the frozen exact-P exposure features exactly. CV rows report the mean over folds; Supplementary Table~S5 reports all five fold AUCs for each procedure. SMOTE adds """ + n(LK['L4_smote_before_random_5fold_cv']['synthetic_positives']) + r""" synthetic positives before folds, yielding """ + n(LK['L3g_firm_grouped_5fold_cv']['pos'] + LK['L4_smote_before_random_5fold_cv']['synthetic_positives']) + r""" positives in the augmented evaluation population and """ + n(LK['L4_smote_before_random_5fold_cv']['n']) + r""" total rows.\end{minipage}
\label{tab:leak}
\end{table}
""")

cv_group = LK["L3g_firm_grouped_5fold_cv"]["roc_folds"]
cv_random = LK["L3_random_firm_year_5fold_cv"]["roc_folds"]
cv_smote = LK["L4_smote_before_random_5fold_cv"]["roc_folds"]
assert len(cv_group) == len(cv_random) == len(cv_smote) == 5
cv_body = "".join(
    f"{i + 1} & {r(cv_group[i], 3)} & {r(cv_random[i], 3)} & {r(cv_smote[i], 4)} \\\\\n"
    for i in range(5)
)
cv_body += (f"Mean & {r(sum(cv_group)/5, 3)} & {r(sum(cv_random)/5, 3)} & {r(sum(cv_smote)/5, 4)} \\\\\n")
wt("tab_cv_folds.tex", r"""\begin{table}[H]
\centering
\caption{Fold-level ROC-AUC for the cross-validation diagnostics.}
\small
\begin{tabular}{lccc}
\toprule
Fold & Firm-grouped CV & Random firm-year CV & Pre-fold SMOTE with random CV \\
\midrule
""" + cv_body + r"""\bottomrule
\end{tabular}
\\[4pt]
\begin{minipage}{\textwidth}\footnotesize \emph{Note:} FIN$+$NET4, RUSBoost, seed 42, on sample (b) of main-article Table 8. The folds follow the frozen grouping and random-split rules; the SMOTE column is deliberately invalid because oversampling precedes fold assignment. The fold labels identify positions within each procedure and do not imply matched test observations across the grouped and random partitions.\end{minipage}
\label{tab:cvfolds}
\end{table}
""")

# vintage summary table (main) and SEC item table (SI)
grp = [("No restated period", "no_restatement"), ("Other restated period", "other_restated_period"), ("Fraud-flagged positive", "fraud_positive")]
body = "".join(f"{lab} & {n(dg[g]['n'])} & {pct(dg[g]['share'])}\\% & {pct(it['ni'][g]['agree_share'], 1)}\\% & {pct(it['ceq'][g]['agree_share'], 1)}\\% \\\\\n" for lab, g in grp)
wt("tab_vintage.tex", r"""\begin{table}[H]
\centering
\caption{Compustat values used in the paper against first-reported SEC values.}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
Firm years & Compared & Any validated item differs & Net income agrees & Common equity agrees \\
\midrule
""" + body + r"""\bottomrule
\end{tabular}}
\\[4pt]
\begin{minipage}{\textwidth}\footnotesize \emph{Note:} ``Compared'' is the number of firm years with at least one validated SEC--Compustat item comparison. Agreement percentages use the rows where that particular item is present in both sources. The net-income/common-equity denominators are: no restated period, """ + n(it['ni']['no_restatement']['n']) + "/" + n(it['ceq']['no_restatement']['n']) + r"""; other restated period, """ + n(it['ni']['other_restated_period']['n']) + "/" + n(it['ceq']['other_restated_period']['n']) + r"""; fraud-flagged positive, """ + n(it['ni']['fraud_positive']['n']) + "/" + n(it['ceq']['fraud_positive']['n']) + r""". First-reported values are from the earliest original Form 10-K in the SEC Financial Statement Data Sets. Agreement means that the absolute difference is no greater than the larger of 0.5 and 1 percent of the absolute Compustat value, in the common reported units (USD millions for monetary items; millions of shares for \texttt{csho}). ``Validated'' items are the """ + str(len(FR["accepted_items"])) + r""" of """ + str(len(FR["items"])) + r""" Compustat items whose SEC mapping agrees in at least 80 percent of at least 500 firm years without a restated period (Supplementary Table~S2).\end{minipage}
\label{tab:vintage}
\end{table}
""")
TAGNAME = {k: k for k in it}
body = ""
for item, v in it.items():
    tags = ", ".join(f"\\texttt{{{t}}}" for t in list(v["tag_counts"])[:2]).replace("_", "\\_")
    nr, fr_ = v["no_restatement"], v["fraud_positive"]
    body += (f"\\texttt{{{item}}} & {tags} & {n(nr['n'])} & {pct(nr['agree_share'], 1) if nr['agree_share'] is not None else '---'} & "
             f"{fr_['n']} & {pct(fr_['agree_share'], 1) if fr_['agree_share'] is not None else '---'} & {'yes' if v['accepted'] else 'no'} \\\\\n")
wt("tab_sec_items.tex", r"""\begin{table}[H]
\centering
\caption{Mapping of Compustat items to first-reported SEC values.}
\scriptsize
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccc}
\toprule
Item & Most frequent tags & $n$ (no restated period) & Agree (\%) & $n$ (fraud positive) & Agree (\%) & Validated \\
\midrule
""" + body + r"""\bottomrule
\end{tabular}}
\\[4pt]
\begin{minipage}{\textwidth}\footnotesize \emph{Note:} Tags are US-GAAP element names in priority order of use. Price (\texttt{prcc\_f}) is not in the SEC statements and keeps its Compustat value.\end{minipage}
\label{tab:secitems}
\end{table}
""")

body = "".join(f"{x['label']} & {x['category']} & {sg(x['delta'], 4)} & [{sg(x['lo'], 4)}, {sg(x['hi'], 4)}] \\\\\n" for x in sorted(sc, key=lambda z: z["delta"]))
wt("tab_spec_full.tex", r"""\begin{table}[H]
\centering
\caption{Network increment across the specifications shown in the main article.}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcc}
\toprule
Specification & Evidentiary category & $\Delta$ (NET4) & Nominal 95\% interval \\
\midrule
""" + body + r"""\bottomrule
\end{tabular}}
\label{tab:specfull}
\end{table}
""")

# tab_desc: replace the R4 year-based base-rate row with the date-aligned label
yrs = {int(k): v for k, v in FD["censoring"]["positives_by_year"]["all"].items()}
e_pos, l_pos = sum(v for y, v in yrs.items() if y <= 2013), sum(v for y, v in yrs.items() if y >= 2014)
l3yrs = {int(k): v for k, v in FD["censoring"]["positives_by_year"]["L3"].items()}
e_l3, l_l3 = sum(v for y, v in l3yrs.items() if y <= 2013), sum(v for y, v in l3yrs.items() if y >= 2014)
assert (e_l3, l_l3) == (110, 86)
assert e_pos + l_pos == FD["censoring"]["eligible_positives"]
elig_rows = {int(k): v for k, v in FD["censoring"]["eligible_rows_by_year"].items()}
e_elig, l_elig = sum(v for y, v in elig_rows.items() if y <= 2013), sum(v for y, v in elig_rows.items() if y >= 2014)
src = open(os.path.join(MS, "tables", "tab_desc.tex")).read()
m_ = re.search(r"Firm years in panel & ([\d{},]+) & ([\d{},]+)", src)
en_, ln_ = int(m_.group(1).replace("{,}", "")), int(m_.group(2).replace("{,}", ""))
assert en_ + ln_ == XN["panel_rows"] and e_elig + l_elig == SX["common_rows"]
new_row = (f"Fraud-label base rate (date-aligned, at-risk rows) & {r(100 * e_pos / e_elig, 2)}\\% ({e_pos}/{n(e_elig)}) & {r(100 * l_pos / l_elig, 2)}\\% ({l_pos}/{n(l_elig)}) \\\\")
src2 = re.sub(r"Fraud-label base rate.*?\\\\", lambda _: new_row, src, count=1)
assert src2 != src or new_row in src
src2 = src2.replace("\\caption{Panel and network description.}", "\\caption{Panel and event-linkage description.}")
panel_note = (f"Panel A reports the firm-year panel by period. The fraud-label base-rate denominators are the at-risk rows after excluding periods already revealed by the prediction date; {en_ - e_elig} rows in 2004--2013 and {ln_ - l_elig} rows in 2014--2024 are excluded from the full period totals. These two excluded-row counts refer to the descriptive period split, not to the {B['excluded_primary_test_rows']} primary test rows excluded in 2012--2020. The displayed {e_pos} and {l_pos} positives are all date-aligned positives observed by the extraction date, without the common maximum detection lag; applying $L=3$ gives {e_l3} and {l_l3}, and the primary result further restricts the test years to 2012--2020; event-linkage statistics")
src2 = re.sub(r"Panel A reports the firm-year panel by period\..*?event-linkage statistics", panel_note, src2, count=1)
src2 = src2.replace("network statistics are annual snapshot averages.", "event-linkage statistics are descriptive effective-year snapshot averages from the complete extracted feed; they do not impose the exact prediction-date file-date rule used by the primary model.")
src2 = src2.replace("Panel B reports the topology of the rolling board-event linkage graph at selected snapshots", "Panel B reports the topology of this descriptive effective-year graph at selected snapshots")
src2 = src2.replace("density is scaled by $10^4$, and Giant \\% is the share of nodes in the largest connected component.", "edges and degree are unweighted; density is scaled by $10^4$; clustering is the average local clustering coefficient with isolates assigned zero; Giant \\% is the share of nodes in the largest connected component; and Components includes isolates.")
src2 = src2.replace("Interlock edges (avg.\\ snapshot)", "Event-linkage edges (avg.\\ snapshot)")
src2 = src2.replace("topology of the interlock graph", "topology of the rolling board-event linkage graph")
lines = src2.splitlines()
lines[0] = "% AUTO-GENERATED by code/21_make_tables.py; base-rate and terminology updates by code/38_r5_make_numbers_tables.py from results JSON"
src2 = "\n".join(lines) + "\n"
open(os.path.join(TAB, "tab_desc.tex"), "w").write(src2)
print(f"wrote numbers.tex ({len(MAC)} macros) and 8 tables")
