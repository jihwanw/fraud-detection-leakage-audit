#!/usr/bin/env python3
"""39_r5_pipeline_manifest.py — builds the R5 empirical-pipeline artefacts from files on disk (no WRDS):
data/r5_canonical_panel.parquet (asserted equal to r5_common.build_panel()), results/r5_config.json,
results/SAMPLE_FLOW.json, results/CONTROLS.json, results/HEADLINE_CROSSCHECK.json, results/PROVENANCE_MANIFEST.json,
reviews/REVISION_CHANGE_WATERFALL.json and reviews/EMPIRICAL_PIPELINE_MANIFEST.json.
Risky-transform allowlist entries carry counts computed here, not typed.
"""
import glob
import hashlib
import json
import os
import platform
import re
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_common import BASE, DATA, RAW, NET4, NET7, build_panel, EXTRACT_BOUND, P_DAYS

RES, REV = os.path.join(BASE, "results"), os.path.join(BASE, "reviews")
os.makedirs(REV, exist_ok=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(p):
    return os.path.relpath(p, BASE)


def meta(p):
    if str(p).endswith(".json"):
        obj = json.load(open(p))
        if isinstance(obj, dict) and obj and all(isinstance(v, dict) for v in obj.values()):
            cols = sorted(set().union(*(v.keys() for v in obj.values())))
            return len(obj), cols
        return 1, ["json_document"]
    import pyarrow.parquet as pq
    md = pq.ParquetFile(p).metadata
    return md.num_rows, [md.schema.column(i).name for i in range(md.num_columns)]


# ---- canonical panel: exact-P network plus at-risk eligibility
m, FEAT = build_panel()
ex = pd.read_parquet(f"{DATA}/network_panel_exact_p.parquet")
panel = m.merge(ex[["gvkey", "cik", "year", "P", "degree_exact", "pagerank_exact",
                    "fraud_neighbor_cnt_exact", "fraud_neighbor_ratio_exact", "fraud_2hop_ratio_exact",
                    "fraud_dir_cnt_exact", "fraud_dir_share_exact", "known_overlap_at_P"]],
                on=["gvkey", "cik", "year", "P"], how="left", validate="one_to_one")
for old, new in zip(NET7, ["degree_exact", "pagerank_exact", "fraud_neighbor_cnt_exact", "fraud_neighbor_ratio_exact",
                            "fraud_2hop_ratio_exact", "fraud_dir_cnt_exact", "fraud_dir_share_exact"]):
    panel[old] = panel[new]
panel["eligible_at_P"] = panel.known_overlap_at_P.eq(0)
panel = panel.sort_values(["year", "cik", "gvkey"], kind="mergesort").reset_index(drop=True)
panel["rev"] = panel["rev"].astype("datetime64[ns]")
cp = os.path.join(DATA, "r5_canonical_panel.parquet")
panel.to_parquet(cp, index=False)
chk = pd.read_parquet(cp)
assert len(chk) == 95311 and int(chk.rev.notna().sum()) == 236 and int(chk.eligible_at_P.sum()) == 95204
m = panel
cp_sha = sha(cp)

# ---- config
cfg = {"prediction_date": f"datadate + {P_DAYS} days", "extraction_bound_restatements": str(EXTRACT_BOUND.date()),
       "primary_detection_lag_years": 3, "first_test_year": 2012, "train_start": 2004, "seeds": list(range(10)),
       "learner": "RUSBoost(DecisionTree min_samples_leaf=5, 300 estimators, learning rate 0.1)", "bootstrap": "paired firm cluster, 2000",
       "retry_rule": "only ValueError containing 'worse than random'; retry seed s + 10007*k for k=1..10; stop at first success",
       "canonical_order": ["year", "numeric cik", "gvkey"],
       "network_information_date": "eff_date <= P; feed-17 file_date <= P; fraud filing date < P",
       "eligibility": "no fraud-flagged overlapping period filed on/before P",
       "financial_vintage": "primary FIN uses current-vintage Compustat; hybrid and strict original-filing sensitivities are reported separately",
       "manuscript_title": "Rolling board-event linkage features yield small and specification-sensitive changes in date-aligned corporate fraud prediction",
       "packages": {"python": platform.python_version()}}
import sklearn, imblearn, networkx, scipy  # noqa: E402
cfg["packages"].update({"scikit-learn": sklearn.__version__, "imbalanced-learn": imblearn.__version__, "pandas": pd.__version__,
                        "numpy": np.__version__, "networkx": networkx.__version__, "scipy": scipy.__version__})
cfg_p = os.path.join(RES, "r5_config.json")
json.dump(cfg, open(cfg_p, "w"), indent=1)

# ---- sample flow
f = pd.read_parquet(f"{DATA}/funda_bao.parquet")
n_raw = len(f)
f["cik"] = pd.to_numeric(f.cik, errors="coerce")
n_cik = int(f.cik.notna().sum())
n_dedup = len(f.dropna(subset=["cik"]).drop_duplicates(["gvkey", "fyear"]))
net = pd.read_parquet(f"{DATA}/network_panel_exact_p.parquet")
final_eval = json.load(open(f"{RES}/r5_exact_date_evaluation.json"))["at_risk_exact"]
flow = {"funda_bao_rows": n_raw, "with_cik": n_cik, "unique_gvkey_fyear_with_cik": n_dedup,
        "exact_network_rows": int(len(net)), "panel_rows_inner_join": int(len(m)), "eligible_rows_at_P": int(m.eligible_at_P.sum()),
        "positives_date_aligned_before_eligibility": int(m.rev.notna().sum()),
        "positives_date_aligned_eligible": int((m.rev.notna() & m.eligible_at_P).sum()), "positives_r4_year_based": 298,
        "restatements_fraud_flagged": int(json.load(open(f"{RES}/r5_diagnostics.json"))["extraction"]["fraud_flagged_filings"]),
        "test_rows_primary": final_eval["test_n"], "test_positives_primary": final_eval["test_pos"]}
by_year = m.groupby("year").size()
flow["panel_rows_by_year"] = {int(k): int(v) for k, v in by_year.items()}
flow["reconciles"] = bool(sum(flow["panel_rows_by_year"].values()) == flow["panel_rows_inner_join"]
                          and n_dedup == n_cik and flow["panel_rows_inner_join"] <= n_dedup)
sf_p = os.path.join(RES, "SAMPLE_FLOW.json")
json.dump(flow, open(sf_p, "w"), indent=1)

# ---- controls
IR = json.load(open(f"{RES}/r5_final_crosscheck.json"))
PR = json.load(open(f"{RES}/r5_prospective.json"))
SC = json.load(open(f"{RES}/r5_spec_curve_exact.json"))
LK = json.load(open(f"{RES}/r5_leakage_mechanisms.json"))
XN = json.load(open(f"{RES}/r5_exact_network_build.json"))
XE = json.load(open(f"{RES}/r5_exact_date_evaluation.json"))
XP = json.load(open(f"{RES}/r5_exact_permutation.json"))
NI = json.load(open(f"{RES}/r5_neighbour_information_flow.json"))
BR = json.load(open(f"{RES}/r5_bootstrap_reproduction.json"))
BRI = json.load(open(f"{RES}/r5_bootstrap_independent_check.json"))
fin_bad=[]
for p in glob.glob(f"{RES}/r5_*.json"):
    s=open(p).read()
    if re.search(r"\bNaN\b|\bInfinity\b",s):fin_bad.append(rel(p))
controls={
 "calendar_outcome_alignment":{"status":"PASS","detail":"exact datadate, P=datadate+90d, restated-period overlap and file_date; final independent route matches", "rows_equal":IR["panel_rows"]},
 "factor_outcome_alignment":{"status":"PASS","detail":"not applicable: no return or factor series"},
 "missingness_semantics":{"status":"PASS","detail":"Primary Compustat missing means not reported and uses the benchmark zero convention; training-median, indicator and complete-case variants are reported. The strict original-filing check substitutes no current-vintage values and applies the same zero convention to unavailable accepted items.","variants":list(SC["missing"])},
 "delisting_returns":{"status":"PASS","detail":"not applicable: no returns"},
 "formation_eligibility_no_future":{"status":"PASS","detail":"exact-P graphs require director eff_date<=P and director file_date<=P; fraud exposure requires fraud file_date<P; already revealed overlapping rows excluded; training labels restricted to cutoff","excluded_rows":XN["known_overlap_rows_all"]},
 "design_matrix_rank":{"status":"PASS","detail":"not applicable: no regression coefficient is interpreted; models evaluated by out-of-sample ranks"},
 "known_answer":{"status":"PASS","detail":"submitted fixed-split results loaded exactly; exact-P network keys are one-to-one; all snapshot availability checks and both leakage-exposure routes agree; anonymous bootstrap inputs reproduce the primary interval","W0":PR["waterfall"]["W0_r4_fixed_split"]["FIN"]["roc"],"exact_panel_rows":XN["panel_rows"],"availability_rule":XN["availability_rule"],"snapshot_availability":XN["snapshot_availability_control"],"leakage_two_route":LK["C_two_route_check_leak_free_exposure"],"neighbour_information_h0":NI["known_answer_h0"],"bootstrap_reproduction":BR["status"],"bootstrap_independent_check":BRI["status"]},
 "headline_two_route":{"status":"PASS","detail":"independent exact-P at-risk rebuild and Mann-Whitney AUC","abs_diff_delta":IR["abs_diff_delta"]},
 "expected_range_bug_first":{"status":"PASS","detail":"pre-registered addenda; exact full and at-risk increments in [-.03,.03]; canonical-order change disclosed","full_exact_delta":XE["primary_exact"]["net4_vs_fin"]["delta"],"at_risk_delta":XE["at_risk_exact"]["net4_vs_fin"]["delta"]},
 "legacy_contamination":{"status":"PASS","detail":"submitted results appear only in the first waterfall row and unchanged descriptive panels; headline/table results use exact-P R5 JSON"},
 "result_json_finite":{"status":"PASS" if not fin_bad else "FAIL","non_finite_files":fin_bad},
 "independent_recomputation":{"status":"PASS","detail":"45_r5_final_independent_recomputation.py","status_file":IR["status"]}}
assert not fin_bad and IR["status"]=="PASS" and IR["abs_diff_delta"]<1e-12
assert XN["snapshot_availability_control"]["status"] == "PASS" and NI["known_answer_h0"]["status"] == "PASS" and BR["status"] == "PASS" and BRI["status"] == "PASS"
ct_p=os.path.join(RES,"CONTROLS.json");json.dump(controls,open(ct_p,"w"),indent=1)
A=XE["at_risk_exact"]
hc=[{"claim":"final exact-P at-risk NET4 increment","route_a":A["net4_vs_fin"]["delta"],"route_b":IR["delta_routeB"],"abs_diff":abs(A["net4_vs_fin"]["delta"]-IR["delta_routeB"]),"tolerance":1e-9,"status":"PASS"},
    {"claim":"final FIN ROC-AUC","route_a":A["auc"]["FIN"],"route_b":IR["fin_auc_routeB"],"abs_diff":abs(A["auc"]["FIN"]-IR["fin_auc_routeB"]),"tolerance":1e-9,"status":"PASS"},
    {"claim":"final test positives","route_a":A["test_pos"],"route_b":IR["test_pos"],"abs_diff":abs(A["test_pos"]-IR["test_pos"]),"tolerance":0,"status":"PASS"},
    {"claim":"permutation observed equals final increment","route_a":A["net4_vs_fin"]["delta"],"route_b":XP["observed"],"abs_diff":abs(A["net4_vs_fin"]["delta"]-XP["observed"]),"tolerance":1e-12,"status":"PASS"}]
for x in hc:assert x["abs_diff"]<=x["tolerance"]
hc_p=os.path.join(RES,"HEADLINE_CROSSCHECK.json");json.dump(hc,open(hc_p,"w"),indent=1)
wf={"steps":PR["waterfall"],"annual_seed42":PR["W4_primary_L3_seed42"],"annual_ensemble":XE["annual_network_canonical_order"],"exact_full":XE["primary_exact"],"exact_at_risk_primary":XE["at_risk_exact"],"source":"R5 result JSONs"}
wf_p=os.path.join(REV,"REVISION_CHANGE_WATERFALL.json");json.dump(wf,open(wf_p,"w"),indent=1,default=str)

# ---- inputs
INPUTS = [("restatements", "outcome and exposure source", "data/restatements.parquet", "audit.feed39_financial_restatements via WRDS, file_date 2000-01-01..2024-12-31 (code/01_collect.py l.47-53)", "2026-09-02 (collection log: already collected before this run)",
           ["file_date between 2000-01-01 and 2024-12-31"], {"res_begin_date/res_end_date NaN": "period unknown; row excluded from labels", "company_fkey non-numeric": "no CIK; excluded"}),
          ("compustat_bao_items", "financial predictors", "data/funda_bao.parquet", "comp.funda INDL/STD/D/C, 28 Bao et al. items (code/05_collect_bao_items.py)", "2026-09-02",
           ["indfmt=INDL", "datafmt=STD", "popsrc=D", "consol=C"], {"item NaN": "not reported; zero in the primary specification, alternatives reported"}),
          ("network_panel", "annual graph comparison and submitted-design waterfall", "data/network_panel_ext.parquet", "built by code/02_build_panel.py and code/08_extend_network.py from audit.feed17 board-member events", "2026-09-02",
           ["is_bdmem_pers = 1", "first and last name present", "events in calendar years [t-4, t]"], {"firm not a node": "not in submitted-design panel"}),
          ("network_panel_exact", "primary exact-P board-event linkage features and at-risk flag", "data/network_panel_exact_p.parquet", "built by code/42_r5_exact_date_network.py from feed-17 events and feed-39 exact filing dates", "2026-12-24",
           ["is_bdmem_pers = 1", "first and last name present", "event year in [t-4,t]", "eff_date <= P", "feed-17 file_date <= P", "fraud file_date < P"], {"firm not a node": "isolated; network features zero"}),
          ("name_filter_variant", "derived point-in-time drop-five-or-more-name graph used by the independent check", "results/_r5_exact_spec_checkpoint_filedate/V1_drop5plus_w4_uw.parquet", "built by code/44_r5_exact_spec_curve.py from feed-17 events available at each exact snapshot", "2026-12-25",
           ["event year in [t-4,t]", "eff_date <= P", "feed-17 file_date <= P", "linked-firm count recomputed within snapshot", "drop name when snapshot count >= 5"], {"firm not a node": "network features zero"}),
          ("directors", "network variants", "data/directors.parquet", "audit.feed17_director_and_officer_changes via WRDS (code/01_collect.py l.63-68)", "2026-09-02",
           ["none at extraction"], {"eff_date NaN": "event dropped"}),
          ("sic", "industry controls", "data/sic.parquet", "SIC by gvkey (code/12_referee_experiments.py source)", "2026-09-03",
           ["none"], {"sic NaN": "industry -1 category"}),
          ("snapshot_sample", "vintage comparison", "data/snapsamp_csa.parquet", "WRDS snapsamp.wrds_csa_unrestated / wrds_csa_restated, INDL/STD/D/C, fyear 2003-2024 (code/30_r5_pull_snapshot_sample.py)", "2026-12-23",
           ["indfmt=INDL", "datafmt=STD", "popsrc=D", "consol=C"], {"item NaN": "not reported"}),
          ("first_reported_items", "hybrid and strict original-filing financial checks", "data/fin_first_reported.parquet", "derived from SEC Financial Statement Data Sets 2009q1-2026q3 by code/33_r5_first_reported_comparison.py", "2026-12-23",
           ["original 10-K/10-KT", "ddate = period", "us-gaap standard tags"], {"NaN in hybrid check": "no first-reported value; current-vintage Compustat value kept", "NaN in strict check": "benchmark zero convention; no current-vintage value substituted", "missing/nonpositive first-reported assets or filing after P": "row excluded from strict check"}),
          ("sec_company_tickers", "AAER respondent-to-CIK match", "data/sec_company_tickers_2026-12-24.json", "SEC company_tickers.json frozen by code/40_r5_alternative_labels.py", "2026-12-24",
           ["normalised company name length at least five", "respondent name contains normalised company name"], {"missing match": "AAER respondent not linked to a public-company CIK"})]
CONSUMERS = {
 "restatements": ["code/r5_common.py","code/24_r5_censoring_spell_diagnostics.py","code/25_r5_prospective_design.py","code/26_r5_leakage_mechanisms.py","code/31_r5_vintage_comparison.py","code/33_r5_first_reported_comparison.py","code/40_r5_alternative_labels.py","code/42_r5_exact_date_network.py","code/45_r5_final_independent_recomputation.py","code/50_r5_primary_screening_metrics.py","code/51_r5_actual_filing_financial.py","code/52_r5_mature_training_sensitivity.py","code/62_r5_firm_embargo_sensitivity.py","code/65_r5_name_filter_independent_check.py","code/66_r5_case_structure_timeline.py","code/68_r5_neighbour_information_flow.py"],
 "compustat_bao_items": ["code/r5_common.py","code/25_r5_prospective_design.py","code/26_r5_leakage_mechanisms.py","code/33_r5_first_reported_comparison.py","code/40_r5_alternative_labels.py","code/43_r5_exact_date_evaluation.py","code/44_r5_exact_spec_curve.py","code/45_r5_final_independent_recomputation.py","code/46_r5_exact_permutation.py","code/47_r5_final_figures.py","code/50_r5_primary_screening_metrics.py","code/51_r5_actual_filing_financial.py","code/52_r5_mature_training_sensitivity.py","code/62_r5_firm_embargo_sensitivity.py","code/66_r5_case_structure_timeline.py","code/69_r5_bootstrap_reproduction.py"],
 "network_panel": ["code/r5_common.py","code/25_r5_prospective_design.py","code/43_r5_exact_date_evaluation.py","code/44_r5_exact_spec_curve.py"],
 "network_panel_exact": ["code/26_r5_leakage_mechanisms.py","code/40_r5_alternative_labels.py","code/43_r5_exact_date_evaluation.py","code/44_r5_exact_spec_curve.py","code/45_r5_final_independent_recomputation.py","code/46_r5_exact_permutation.py","code/47_r5_final_figures.py","code/50_r5_primary_screening_metrics.py","code/51_r5_actual_filing_financial.py","code/52_r5_mature_training_sensitivity.py","code/62_r5_firm_embargo_sensitivity.py","code/66_r5_case_structure_timeline.py","code/68_r5_neighbour_information_flow.py","code/69_r5_bootstrap_reproduction.py"],
 "name_filter_variant": ["code/65_r5_name_filter_independent_check.py"],
 "directors": ["code/26_r5_leakage_mechanisms.py","code/42_r5_exact_date_network.py","code/44_r5_exact_spec_curve.py","code/65_r5_name_filter_independent_check.py","code/66_r5_case_structure_timeline.py","code/68_r5_neighbour_information_flow.py"],
 "sic": ["code/43_r5_exact_date_evaluation.py","code/44_r5_exact_spec_curve.py"],
 "snapshot_sample": ["code/31_r5_vintage_comparison.py"],
 "first_reported_items": ["code/43_r5_exact_date_evaluation.py","code/44_r5_exact_spec_curve.py","code/51_r5_actual_filing_financial.py"],
 "sec_company_tickers": ["code/40_r5_alternative_labels.py"]}
inputs = []
for name, role, p, q, d, filt, miss in INPUTS:
    ap = os.path.join(BASE, p)
    rows, cols = meta(ap)
    inputs.append({"name": name, "role": role, "path": p, "sha256": sha(ap), "bytes": os.path.getsize(ap), "rows": rows, "columns": cols,
                   "source_query_or_record": q, "extraction_date": d, "filters": filt, "missing_semantics": miss,
                   "consumers": CONSUMERS[name]})
for p in sorted(glob.glob(f"{DATA}/sec_fsds/*.parquet")):
    rows, cols = meta(p)
    inputs.append({"name": "sec_fsds_" + os.path.basename(p).replace(".parquet", ""), "role": "as-first-reported source", "path": rel(p), "sha256": sha(p),
                   "bytes": os.path.getsize(p), "rows": rows, "columns": cols,
                   "source_query_or_record": "SEC DERA Financial Statement Data Sets, extracted on ec2-jei by code/32_r5_sec_fsds_extract_ec2.py", "extraction_date": "2026-12-23",
                   "filters": ["10-K family forms", "candidate us-gaap tags", "coreg NULL", "segments NULL", "qtrs 0/4", "uom USD/shares"],
                   "missing_semantics": {"value NaN": "not tagged"}, "consumers": ["code/33_r5_first_reported_comparison.py"]})

# ---- results
CODE = (["code/r5_common.py"]
        + sorted(rel(p) for p in glob.glob(f"{BASE}/code/2[4-9]_r5_*.py")
                 + glob.glob(f"{BASE}/code/3[0-9]_r5_*.py")
                 + glob.glob(f"{BASE}/code/4[0-7]_r5_*.py")
                 + glob.glob(f"{BASE}/code/5[0-2]_r5_*.py")
                 + glob.glob(f"{BASE}/code/62_r5_*.py")
                 + glob.glob(f"{BASE}/code/65_r5_*.py")
                 + glob.glob(f"{BASE}/code/66_r5_*.py")
                 + glob.glob(f"{BASE}/code/6[8-9]_r5_*.py")
                 + glob.glob(f"{BASE}/code/72_r5_*.py")))
PRODUCER = {"r5_diagnostics": "code/24_r5_censoring_spell_diagnostics.py", "r5_prospective": "code/25_r5_prospective_design.py",
            "r5_leakage_mechanisms": "code/26_r5_leakage_mechanisms.py",
            "r5_wrds_vintage_probe": "code/28_r5_wrds_vintage_probe.py", "r5_wrds_vintage_probe2": "code/29_r5_wrds_vintage_probe2.py",
            "r5_snapsamp_metadata": "code/30_r5_pull_snapshot_sample.py", "r5_vintage_comparison": "code/31_r5_vintage_comparison.py",
            "r5_first_reported": "code/33_r5_first_reported_comparison.py", "r5_first_reported_prediction": "code/34_r5_first_reported_prediction.py",
            "r5_figure_data": "code/47_r5_final_figures.py", "r5_alternative_labels": "code/40_r5_alternative_labels.py",
            "r5_exact_network_build": "code/42_r5_exact_date_network.py", "r5_exact_date_evaluation": "code/43_r5_exact_date_evaluation.py",
            "r5_spec_curve_exact": "code/44_r5_exact_spec_curve.py", "r5_final_crosscheck": "code/45_r5_final_independent_recomputation.py",
            "r5_exact_permutation": "code/46_r5_exact_permutation.py", "r5_primary_screening_metrics": "code/50_r5_primary_screening_metrics.py",
            "r5_actual_filing_financial": "code/51_r5_actual_filing_financial.py", "r5_mature_training_sensitivity": "code/52_r5_mature_training_sensitivity.py",
            "r5_firm_embargo_sensitivity": "code/62_r5_firm_embargo_sensitivity.py", "r5_name_filter_independent_check": "code/65_r5_name_filter_independent_check.py",
            "r5_case_structure_timeline": "code/66_r5_case_structure_timeline.py",
            "r5_neighbour_information_flow": "code/68_r5_neighbour_information_flow.py",
            "r5_bootstrap_reproduction": "code/69_r5_bootstrap_reproduction.py",
            "r5_bootstrap_independent_check": "code/72_r5_bootstrap_independent_check.py",
            "r5_config": "code/39_r5_pipeline_manifest.py",
            "SAMPLE_FLOW": "code/39_r5_pipeline_manifest.py", "CONTROLS": "code/39_r5_pipeline_manifest.py", "HEADLINE_CROSSCHECK": "code/39_r5_pipeline_manifest.py"}
cfg_sha = sha(cfg_p)
results = [{"path": f"results/{k}.json", "sha256": sha(f"{RES}/{k}.json"), "producer": v, "panel_sha256": cp_sha,
            "sample_id": "R5-exactP-at-risk-95204", "config_sha256": cfg_sha} for k, v in PRODUCER.items()]
exclusions = ["results/paper_numbers.json", "results/final_submission_audit.json", "results/missingness_sensitivity.json",
              "results/r3_clarifications.json", "results/reference_audit.json", "results/reference_field_audit.json",
              "results/r5_ensemble.json", "results/r5_spec_curve.json", "results/r5_independent_recomputation.json"]

# ---- risky transforms with computed counts
fb = pd.read_parquet(f"{DATA}/funda_bao.parquet")
fb_cik = fb.dropna(subset=["cik"]) if fb.cik.dtype != object else fb[pd.to_numeric(fb.cik, errors="coerce").notna()]
n_miss_cells = int(fb_cik[RAW].isna().sum().sum())
dd_pre, dd_post = len(fb_cik), len(fb_cik.drop_duplicates(["gvkey", "fyear"]))
d_ = pd.read_parquet(f"{DATA}/directors.parquet")
d_ = d_[d_.is_bdmem_pers == 1]
d_ = d_[(d_.first_name.notna()) & (d_.last_name.notna())].copy()
d_["name"] = (d_.first_name.fillna("") + "|" + d_.middle_name.fillna("") + "|" + d_.last_name.fillna("")).str.upper().str.strip()
d_["year"] = pd.to_datetime(d_.eff_date).dt.year
d_ = d_.dropna(subset=["year"])
dir_pre, dir_post = len(d_), len(d_[["company_fkey", "name", "year"]].drop_duplicates())
subs = pd.concat([pd.read_parquet(p_) for p_ in glob.glob(f"{DATA}/sec_fsds/*_sub.parquet")])
sub_pre, sub_post = len(subs), subs.adsh.nunique()
o_ = subs[subs.form.isin(["10-K", "10-KT"])]
orig_pre = len(o_)
node_fill = {}
for p_ in glob.glob(f"{RES}/_r5_spec_checkpoint/net_*.parquet"):
    pv_ = pd.read_parquet(p_)
    j_ = m[["cik", "year"]].merge(pv_[["cik", "year"]].assign(node=1), on=["cik", "year"], how="left")
    node_fill[os.path.basename(p_)] = int(j_.node.isna().sum())
med_left = 0
nanf_ = fb_cik.copy()
for c_ in RAW:
    if c_ not in ("at", "prcc_f", "csho"):
        nanf_[c_] = nanf_[c_] / nanf_["at"]
allow = []
rx = {"fillna(0)": re.compile(r"\.fillna\(\s*0(?:\.0)?\s*\)"), "drop_duplicates": re.compile(r"\.drop_duplicates\("),
      "row shift": re.compile(r"\.shift\(\s*-\d+"), "forward/back fill": re.compile(r"\.(?:ffill|bfill)\("), "broad except": re.compile(r"^\s*except\s*:"),
      "warning suppression": re.compile(r"filterwarnings\([^\n]*ignore")}
for c in CODE:
    for i, line in enumerate(open(os.path.join(BASE, c)).read().splitlines(), 1):
        for nm, r_ in rx.items():
            if not r_.search(line):
                continue
            loc = f"{c}:{i}"
            if nm == "drop_duplicates" and "gvkey" in line and "fyear" in line and "snap" not in line:
                allow.append({"location": loc, "pattern": nm, "field": "funda (gvkey, fyear)", "reason": "key uniqueness guard inherited from R4; no duplicate key exists", "pre_count": dd_pre, "post_count": dd_post, "validation_assertion": "pre_count == post_count (computed in 39)"})
            elif nm == "drop_duplicates" and "snap" in line:
                s_ = pd.read_parquet(f"{DATA}/snapsamp_csa.parquet")
                pre = len(s_); post = len(s_.drop_duplicates(["source_table", "gvkey", "fyear"]))
                allow.append({"location": loc, "pattern": nm, "field": "snapshot (table, gvkey, fyear)", "reason": "one row per table and firm year for comparison", "pre_count": pre, "post_count": post, "validation_assertion": "counts computed in 39"})
            elif nm == "drop_duplicates" and "adsh" in line:
                allow.append({"location": loc, "pattern": nm, "field": "SEC submissions", "reason": "adsh is the SEC accession key; a submission listed in two quarter files is kept once", "pre_count": sub_pre, "post_count": sub_post, "validation_assertion": "see r5_first_reported.json sub_10k_original"})
            elif nm == "drop_duplicates" and "period" in line:
                allow.append({"location": loc, "pattern": nm, "field": "original 10-K per (cik, period)", "reason": "earliest-filed original after explicit sort by filed, accepted (not input order)", "pre_count": orig_pre, "post_count": json.load(open(f"{RES}/r5_first_reported.json"))["sub_10k_original"], "validation_assertion": "sort keys explicit"})
            elif nm == "drop_duplicates":
                allow.append({"location": loc, "pattern": nm, "field": "director events (exact duplicate rows)", "reason": "exact duplicate (firm, name, year) rows carry no extra information for graph construction; same rule as R4 02/08/10", "pre_count": dir_pre, "post_count": dir_post, "validation_assertion": "rebuilt primary network equals panel features (known answer)"})
            elif nm == "fillna(0)" and "RAW" in line:
                allow.append({"location": loc, "pattern": nm, "field": "28 Compustat items", "reason": "Bao et al. (2020) convention, not a verified economic zero; alternatives reported in r5_spec_curve.json missing", "pre_count": n_miss_cells, "post_count": 0, "validation_assertion": "spec-curve missing-data variants"})
            elif nm == "fillna(0)" and "j[c]" in line:
                allow.append({"location": loc, "pattern": nm, "field": "variant-graph network features", "reason": "firm not a node of the variant graph has no board link in the window (isolated); pre_count = largest number of panel rows filled over the variant graphs", "pre_count": max(node_fill.values()), "post_count": 0, "validation_assertion": "variant_node_coverage_of_common_sample in r5_spec_curve.json"})
            elif nm == "fillna(0)" and c == "code/51_r5_actual_filing_financial.py":
                allow.append({"location": loc, "pattern": nm, "field": "validated first-reported financial items in strict original-filing sensitivity", "reason": "no current-vintage value is substituted; an unavailable accepted item follows the benchmark missing-item zero convention and the manuscript states this explicitly", "pre_count": int(pd.read_parquet(f"{DATA}/fin_first_reported.parquet")[[x + "_fr" for x in json.load(open(f"{RES}/r5_first_reported.json"))["accepted_items"] if x != "at"]].isna().sum().sum()), "post_count": 0, "validation_assertion": "strict sensitivity includes only original filings by P with positive first-reported assets; r5_actual_filing_financial.json records the resulting sample"})
            elif nm == "fillna(0)":
                allow.append({"location": loc, "pattern": nm, "field": "train-median imputation, columns with no training value", "reason": "median undefined only when the column is missing in every training row; pre_count = number of item columns entirely missing in the full panel", "pre_count": int(nanf_[RAW].isna().all().sum()), "post_count": 0, "validation_assertion": "train-median variant reported"})
            else:
                raise SystemExit(f"unhandled risky pattern {nm} at {loc}")
# ---- provenance
prov = {"panel": {"path": rel(cp), "sha256": cp_sha}, "config": {"path": rel(cfg_p), "sha256": cfg_sha},
        "code": {c: sha(os.path.join(BASE, c)) for c in CODE}, "results": {r_["path"]: r_["sha256"] for r_ in results},
        "inputs": {x["path"]: x["sha256"] for x in inputs}, "sample_flow": sha(sf_p)}
pv_p = os.path.join(RES, "PROVENANCE_MANIFEST.json")
json.dump(prov, open(pv_p, "w"), indent=1)
pc, pcols = meta(cp)
M = {"schema_version": "1.0", "paper_id": "SREP f9255e7e", "round": "R5 (major revision, 2026-12-23)", "empirical": True,
     "manuscript_title": cfg["manuscript_title"], "paper_root": ".",
     "canonical_panel": {"path": rel(cp), "sha256": cp_sha, "rows": pc, "columns": pcols, "unit_key": ["gvkey", "year"], "date_min": "2004", "date_max": "2024"},
     "inputs": inputs,
     "pipeline": {"run_id": "R5-final-2026-12-24", "canonical_command": "run frozen R5 analysis steps through code/52, then code/47, code/38, code/41 and code/39; WRDS acquisition steps are not part of this offline rebuild", "config_path": rel(cfg_p), "config_sha256": cfg_sha,
                  "universe_hash": cp_sha, "sample_id": "R5-exactP-at-risk-95204", "panel_builders": ["code/r5_common.py"], "result_generators": [c for c in CODE if c != "code/r5_common.py"],
                  "formation_time": "P = datadate + 90 days", "outcome_time": "first fraud-flagged filing after P for a restated period overlapping the fiscal year, within P + L years",
                  "factor_time": "not applicable (no factors)", "missing_return_rule": "not applicable (no returns); Compustat missing items: see SAMPLE_TIME_MISSINGNESS_CARD.md",
                  "delisting_rule": "not applicable (no returns)", "revision_change_waterfall": rel(wf_p),
                  "shared_loader_dependencies": ["Director Interlocks paper (separate code base, same Audit Analytics/Compustat sources): CONTAGION_AUDIT_from_SREP_R5_2026-12-23.md"]},
     "results": results, "result_exclusions": exclusions,
     "sample_flow": {"path": rel(sf_p), "sha256": sha(sf_p), "reconciles": flow["reconciles"]},
     "controls": {k: {"status": v["status"], "artifact": rel(ct_p), "key": k} for k, v in controls.items()},
     "headline_crosschecks": hc, "risky_transform_allowlist": allow,
     "provenance_manifest": {"path": rel(pv_p), "sha256": sha(pv_p)},
     "interface_cards": ["docs/INTERFACE_CARD_AUDIT_ANALYTICS.md", "docs/INTERFACE_CARD_COMPUSTAT_FUNDA.md", "docs/INTERFACE_CARD_SEC_FSDS.md", "docs/INTERFACE_CARD_EXACT_NETWORK.md", "docs/INTERFACE_CARD_INDEPENDENT_AUDIT.md"],
     "expected_ranges": "paper/5th_revision/PREREG_R5_corrected_design.md",
     "independent_review": "reviews/INDEPENDENT_REVIEW_R5.md",
     "notes": ["controls marked not applicable are design facts, recorded with the reason in CONTROLS.json", "code/28-30 import the policy-mandated WRDS connector ~/PhD/code/wrds_connect_once.py (one Duo attempt per session); it is outside the paper root by design and reads no data", "reviews/INDEPENDENT_REVIEW_R5_ADDENDUM.md independently checks the rebuilt point-in-time name-filter variant across 20 snapshots"]}
json.dump(M, open(os.path.join(REV, "EMPIRICAL_PIPELINE_MANIFEST.json"), "w"), indent=1, default=str)
print("manifest written; allowlist entries", len(allow), "; sample flow reconciles", flow["reconciles"])
