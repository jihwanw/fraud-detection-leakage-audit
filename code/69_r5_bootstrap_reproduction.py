#!/usr/bin/env python3
"""Create and verify privacy-hardened inputs for the primary paired bootstrap.

The released artifact contains randomly permuted firm-group IDs, labels and frozen
ten-seed ensemble ranks. Rows are randomly reordered, and neither CIK, GVKEY,
company name, the CIK-to-group mapping nor the original row order is released.
Running with --verify-only reproduces the reported 2,000-resample intervals
without licensed inputs.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
OUT = BASE / "results" / "r5_bootstrap_reproduction.json"
AUTH = BASE / "results" / "r5_exact_date_evaluation.json"
sys.path.insert(0, str(BASE / "code"))
from r5_common import NET4, NET7, annual, auc, build_panel, ensemble  # noqa: E402

SEEDS = list(range(10))
ANON_SEED = 20261225
BOOT_SEED = 20261225
EXACT7 = ["degree_exact", "pagerank_exact", "fraud_neighbor_cnt_exact", "fraud_neighbor_ratio_exact",
          "fraud_2hop_ratio_exact", "fraud_dir_cnt_exact", "fraud_dir_share_exact"]


def one_bootstrap(rows, candidate, replicates, random_state, minimum_positives):
    rng = np.random.RandomState(random_state)
    clusters = {g: np.asarray(i, dtype=int) for g, i in rows.groupby("group").indices.items()}
    ids = np.asarray(list(clusters))
    y = rows.y.to_numpy()
    fin = rows.FIN_rk.to_numpy()
    cand = rows[candidate].to_numpy()
    draws = []
    for _ in range(replicates):
        idx = np.concatenate([clusters[g] for g in rng.choice(ids, size=len(ids), replace=True)])
        if y[idx].sum() < minimum_positives:
            continue
        draws.append(roc_auc_score(y[idx], cand[idx]) - roc_auc_score(y[idx], fin[idx]))
    draws = np.asarray(draws)
    return {
        "delta": float(roc_auc_score(y, cand) - roc_auc_score(y, fin)),
        "boot_mean": float(draws.mean()),
        "se": float(draws.std(ddof=1)),
        "lo": float(np.percentile(draws, 2.5)),
        "hi": float(np.percentile(draws, 97.5)),
        "p_gt_zero": float((draws > 0).mean()),
        "n_valid": int(len(draws)),
    }


def recompute(obj):
    rows = pd.DataFrame({
        "group": obj["columns"]["anonymous_firm_group"],
        "y": obj["columns"]["y"],
        "FIN_rk": obj["columns"]["FIN_rk"],
        "FIN_NET4_rk": obj["columns"]["FIN_NET4_rk"],
        "FIN_NET7_rk": obj["columns"]["FIN_NET7_rk"],
    })
    b = obj["bootstrap"]
    return {
        "FIN+NET4": one_bootstrap(rows, "FIN_NET4_rk", b["replicates"], b["random_state"], b["minimum_positives"]),
        "FIN+NET7": one_bootstrap(rows, "FIN_NET7_rk", b["replicates"], b["random_state"], b["minimum_positives"]),
    }


def compare(a, b, tol=1e-12):
    for model in ("FIN+NET4", "FIN+NET7"):
        for k in ("delta", "boot_mean", "se", "lo", "hi", "p_gt_zero"):
            assert abs(a[model][k] - b[model][k]) <= tol, (model, k, a[model][k], b[model][k])
        assert a[model]["n_valid"] == b[model]["n_valid"]


def build():
    m, feat = build_panel()
    ex = pd.read_parquet(DATA / "network_panel_exact_p.parquet")
    j = m.merge(ex[["gvkey", "cik", "year", "P"] + EXACT7 + ["known_overlap_at_P"]],
                on=["gvkey", "cik", "year", "P"], how="left", validate="one_to_one")
    assert len(j) == len(m) and j[EXACT7].notna().all().all()
    for old, new in zip(NET7, EXACT7):
        j[old] = j[new]
    j = j.sort_values(["year", "cik", "gvkey"], kind="mergesort").reset_index(drop=True)
    mask = j.known_overlap_at_P.eq(0)
    sets = {"FIN": feat, "FIN+NET4": feat + NET4, "FIN+NET7": feat + NET7}
    frames = Parallel(n_jobs=10)(delayed(annual)(j, sets, seed, 3, mask, None, True) for seed in SEEDS)
    ens = ensemble(frames, list(sets)).reset_index(drop=True)
    assert len(ens) == 41181 and int(ens.y.sum()) == 104

    # Break CIK rank and row-order linkage before release. The mapping and original
    # order are intentionally discarded after constructing the public columns.
    rng = np.random.RandomState(ANON_SEED)
    ciks = np.asarray(sorted(ens.cik.unique()))
    random_ids = rng.permutation(np.arange(1, len(ciks) + 1))
    firm_map = dict(zip(ciks, random_ids))
    order = rng.permutation(len(ens))
    public = ens.iloc[order].reset_index(drop=True)

    obj = {
        "scope": {
            "purpose": "reproduce primary paired firm-cluster intervals from frozen predictions",
            "rows": int(len(public)),
            "positives": int(public.y.sum()),
            "anonymous_firm_groups": int(public.cik.nunique()),
            "excluded_identifiers": ["CIK", "GVKEY", "company name", "CIK-to-group mapping", "original row order"],
            "score_definition": "mean within-year percentile rank across RUSBoost random states 0-9",
            "privacy_rule": "randomly permute group IDs and row order with the recorded anonymisation seed; discard the mapping",
            "anonymisation_seed": ANON_SEED,
        },
        "bootstrap": {
            "replicates": 2000,
            "random_state": BOOT_SEED,
            "cluster": "randomly assigned anonymous firm group",
            "minimum_positives": 5,
            "interval": "2.5th and 97.5th percentiles of candidate minus FIN ROC-AUC",
        },
        "columns": {
            "anonymous_firm_group": [int(firm_map[int(x)]) for x in public.cik],
            "y": [int(x) for x in public.y],
            "FIN_rk": [float(x) for x in public.FIN_rk],
            "FIN_NET4_rk": [float(x) for x in public["FIN+NET4_rk"]],
            "FIN_NET7_rk": [float(x) for x in public["FIN+NET7_rk"]],
        },
    }
    obj["recomputed"] = recompute(obj)
    auth = json.load(AUTH.open())["at_risk_exact"]
    obj["point_estimate_known_answer"] = {
        "FIN": float(auc(ens, "FIN")),
        "FIN+NET4": float(auc(ens, "FIN+NET4")),
        "FIN+NET7": float(auc(ens, "FIN+NET7")),
        "legacy_NET4_delta": auth["net4_vs_fin"]["delta"],
        "legacy_NET7_delta": auth["net7_vs_fin"]["delta"],
    }
    assert abs(obj["recomputed"]["FIN+NET4"]["delta"] - auth["net4_vs_fin"]["delta"]) < 1e-12
    assert abs(obj["recomputed"]["FIN+NET7"]["delta"] - auth["net7_vs_fin"]["delta"]) < 1e-12
    for model, old in (("FIN+NET4", auth["net4_vs_fin"]), ("FIN+NET7", auth["net7_vs_fin"])):
        assert abs(obj["recomputed"][model]["lo"] - old["lo"]) < 0.003
        assert abs(obj["recomputed"][model]["hi"] - old["hi"]) < 0.003
    obj["status"] = "PASS"
    with OUT.open("w") as f:
        json.dump(obj, f, separators=(",", ":"), allow_nan=False)
    return obj


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    if args.verify_only:
        obj = json.load(OUT.open())
        got = recompute(obj)
        compare(got, obj["recomputed"])
        print(json.dumps({"status": "PASS", "recomputed": got}, indent=1))
    else:
        obj = build()
        print(json.dumps({"status": obj["status"], "scope": obj["scope"], "recomputed": obj["recomputed"]}, indent=1))
        print(f"wrote {OUT}")
