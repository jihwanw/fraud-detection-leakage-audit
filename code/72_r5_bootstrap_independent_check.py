#!/usr/bin/env python3
"""Independent bootstrap check using only the public anonymous JSON.

This script does not import the producer or use scikit-learn metrics. ROC-AUC is
computed from Mann-Whitney ranks, and firm-cluster draws are rebuilt directly
from the released arrays and bootstrap contract.
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

BASE = Path(__file__).resolve().parent.parent
INP = BASE / "results" / "r5_bootstrap_reproduction.json"
OUT = BASE / "results" / "r5_bootstrap_independent_check.json"

z = json.load(INP.open())
g = np.asarray(z["columns"]["anonymous_firm_group"], dtype=np.int64)
y = np.asarray(z["columns"]["y"], dtype=np.int8)
fin = np.asarray(z["columns"]["FIN_rk"], dtype=float)
scores = {
    "FIN+NET4": np.asarray(z["columns"]["FIN_NET4_rk"], dtype=float),
    "FIN+NET7": np.asarray(z["columns"]["FIN_NET7_rk"], dtype=float),
}


def auc_mw(yy, ss):
    yy = np.asarray(yy)
    rr = rankdata(np.asarray(ss), method="average")
    n1 = int(yy.sum()); n0 = len(yy) - n1
    assert n1 > 0 and n0 > 0
    return float((rr[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


ids = np.unique(g)
clusters = [np.flatnonzero(g == x) for x in ids]
b = z["bootstrap"]
out = {}
for name, cand in scores.items():
    rng = np.random.RandomState(int(b["random_state"]))
    draws = []
    for _ in range(int(b["replicates"])):
        chosen = rng.randint(0, len(clusters), size=len(clusters))
        idx = np.concatenate([clusters[i] for i in chosen])
        if int(y[idx].sum()) < int(b["minimum_positives"]):
            continue
        draws.append(auc_mw(y[idx], cand[idx]) - auc_mw(y[idx], fin[idx]))
    draws = np.asarray(draws)
    out[name] = {
        "delta": auc_mw(y, cand) - auc_mw(y, fin),
        "boot_mean": float(draws.mean()),
        "se": float(draws.std(ddof=1)),
        "lo": float(np.percentile(draws, 2.5)),
        "hi": float(np.percentile(draws, 97.5)),
        "p_gt_zero": float((draws > 0).mean()),
        "n_valid": int(len(draws)),
    }
    for key in out[name]:
        target = z["recomputed"][name][key]
        if key == "n_valid":
            assert out[name][key] == target
        else:
            assert abs(out[name][key] - target) < 1e-12, (name, key, out[name][key], target)

result = {
    "status": "PASS",
    "method": "independent Mann-Whitney AUC and cluster bootstrap; no import from producer",
    "input_rows": int(len(y)),
    "input_groups": int(len(ids)),
    "results": out,
}
json.dump(result, OUT.open("w"), indent=1, allow_nan=False)
print(json.dumps(result, indent=1))
