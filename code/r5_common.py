"""r5_common.py — shared panel, labels and annual expanding re-estimation for R5 scripts 27+.

Identical construction to 25_r5_prospective_design.py (which reproduced the R4 known answer);
27+ assert the 25 primary seed-42 increment before using these functions.
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from imblearn.ensemble import RUSBoostClassifier

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
EXTRACT_BOUND = pd.Timestamp("2024-12-31")
P_DAYS, FIRST_TEST, TRAIN_START = 90, 2012, 2004
RAW = ["act", "ap", "at", "ceq", "che", "cogs", "csho", "dlc", "dltis", "dltt",
       "dp", "ib", "invt", "ivao", "ivst", "lct", "lt", "ni", "ppegt", "pstk",
       "re", "rect", "sale", "sstk", "txp", "txt", "xint", "prcc_f"]
NET4 = ["degree", "pagerank", "fraud_neighbor_cnt", "fraud_neighbor_ratio"]
NET7 = NET4 + ["fraud_2hop_ratio", "fraud_dir_cnt", "fraud_dir_share"]


def build_panel(fin_override=None, res_select=None):
    """fin_override: optional DataFrame [gvkey, fyear, <item>_fr ...]; non-missing values replace raw comp.funda
    items before scaling (used for the as-first-reported check)."""
    res = pd.read_parquet(f"{DATA}/restatements.parquet")
    res["cik"] = pd.to_numeric(res.company_fkey, errors="coerce")
    res = res.dropna(subset=["cik", "res_begin_date", "res_end_date"])
    fr = res[res.res_fraud == 1] if res_select is None else res_select(res)
    sp = {}
    for r in fr.itertuples():
        sp.setdefault(r.cik, []).append((pd.Timestamp(r.res_begin_date), pd.Timestamp(r.res_end_date),
                                         pd.Timestamp(r.file_date)))
    f = pd.read_parquet(f"{DATA}/funda_bao.parquet")
    f["cik"] = pd.to_numeric(f.cik, errors="coerce")
    f = f.dropna(subset=["cik"]).sort_values(["gvkey", "fyear"]).drop_duplicates(["gvkey", "fyear"], keep="last")
    if fin_override is not None:
        f = f.merge(fin_override, on=["gvkey", "fyear"], how="left")
        for c in [c_[:-3] for c_ in fin_override.columns if c_.endswith("_fr")]:
            f[c] = np.where(f[c + "_fr"].notna(), f[c + "_fr"], f[c])
    f[RAW] = f[RAW].astype("float64").fillna(0.0)
    for c in RAW:
        if c not in ("at", "prcc_f", "csho"):
            f[c] = f[c] / f["at"]
    f["log_at"] = np.log1p(f["at"])
    feat = [c for c in RAW if c != "at"] + ["log_at"]
    f["year"] = f.fyear.astype(int)
    f["datadate"] = pd.to_datetime(f.datadate)
    net = pd.read_parquet(f"{DATA}/network_panel_ext.parquet")
    net["cik"] = pd.to_numeric(net.company_fkey, errors="coerce")
    net = net.dropna(subset=["cik"])
    m = f[["gvkey", "cik", "year", "datadate"] + feat].merge(net[["cik", "year"] + NET7], on=["cik", "year"], how="inner")
    m = m.replace([np.inf, -np.inf], 0.0)
    # Canonical order is part of the estimator: RUSBoost undersamples row positions.
    # Independent recomputation showed that a fixed seed without a fixed order is not a unique fit.
    m = m.sort_values(["year", "cik", "gvkey"], kind="mergesort").reset_index(drop=True)
    assert len(m) == 95311

    def first_reveal(c, D, P):
        best = pd.NaT
        start = D - pd.DateOffset(years=1)
        for bd, ed, fd in sp.get(c, ()):
            if bd <= D and ed > start and fd > P and (pd.isna(best) or fd < best):
                best = fd
        return best

    m["P"] = m.datadate + pd.Timedelta(days=P_DAYS)
    m["rev"] = [first_reveal(c, D, P) for c, D, P in zip(m.cik, m.datadate, m.P)]
    if res_select is None:
        assert int(m.rev.notna().sum()) == 236
    return m, feat


def pos(df, bound=None, L=3):
    r = df["rev"]
    ok = r.notna()
    if bound is not None:
        ok &= r <= bound
    if L is not None:
        ok &= r <= df["P"] + pd.DateOffset(years=L)
    return ok.astype(int).values


def last_admissible(m, L=3):
    return max(y for y in range(FIRST_TEST, 2025)
               if m.loc[m.year == y, "P"].max() + pd.DateOffset(years=L) <= EXTRACT_BOUND)


def rus(seed):
    return RUSBoostClassifier(estimator=DecisionTreeClassifier(min_samples_leaf=5),
                              n_estimators=300, learning_rate=0.1, random_state=seed)


def annual(m, cols_by_name, seed, L=3, row_mask=None, transform=None, reseed_on_fail=False, make_model=None):
    """Annual expanding re-estimation. cols_by_name: {name: column list}.
    row_mask: boolean Series restricting the panel (train and test). transform(tr, te, t) -> (tr, te) optional.
    Returns test frame with y and within-year percentile ranks '<name>_rk'."""
    mm = m if row_mask is None else m[row_mask]
    last = last_admissible(m, L)
    out = []
    for t in range(FIRST_TEST, last + 1):
        tr = mm[(mm.year >= TRAIN_START) & (mm.year <= t - 1)]
        te = mm[mm.year == t]
        C = m.loc[m.year == t, "P"].min()
        ytr, yte = pos(tr, bound=C, L=L), pos(te, L=L)
        if transform is not None:
            tr, te = transform(tr, te, t, ytr)
        d = pd.DataFrame({"cik": te.cik.values, "year": t, "y": yte})
        for name, cols in cols_by_name.items():
            refit = 0
            if make_model is not None:   # alternative learner (specification curve); deterministic refits are not needed
                s = make_model(seed).fit(tr[cols], ytr).predict_proba(te[cols])[:, 1]
                d[name + "_rk"] = rankdata(s) / len(s)
                d[name + "_refit"] = 0
                continue
            try:
                s = rus(seed).fit(tr[cols], ytr).predict_proba(te[cols])[:, 1]
            except ValueError as err:
                # sklearn AdaBoost raises only when the FIRST boosting tree is no better than chance
                if not reseed_on_fail or "worse than random" not in str(err):
                    raise
                for k in range(1, 11):   # up to ten alternative seeds; the count is recorded
                    try:
                        s = rus(seed + 10007 * k).fit(tr[cols], ytr).predict_proba(te[cols])[:, 1]
                        refit = k
                        break
                    except ValueError:
                        continue
                else:
                    raise
            d[name + "_rk"] = rankdata(s) / len(s)
            d[name + "_refit"] = refit
        out.append(d)
    return pd.concat(out, ignore_index=True)


def auc(d, name):
    return float(roc_auc_score(d.y, d[name + "_rk"]))


def boot_delta(d, a, b, n=2000, seed=42):
    rng = np.random.RandomState(seed)
    d = d.reset_index(drop=True)
    y, sa, sb = d.y.values, d[a + "_rk"].values, d[b + "_rk"].values
    cl = {c: np.asarray(i, dtype=int) for c, i in d.groupby("cik").indices.items()}
    ids = np.asarray(list(cl))
    out = []
    for _ in range(n):
        idx = np.concatenate([cl[c] for c in rng.choice(ids, size=len(ids), replace=True)])
        if y[idx].sum() < 5:
            continue
        out.append(roc_auc_score(y[idx], sa[idx]) - roc_auc_score(y[idx], sb[idx]))
    out = np.array(out)
    return {"delta": float(roc_auc_score(y, sa) - roc_auc_score(y, sb)), "boot_mean": float(out.mean()),
            "se": float(out.std(ddof=1)), "lo": float(np.percentile(out, 2.5)), "hi": float(np.percentile(out, 97.5)),
            "p_gt_zero": float((out > 0).mean()), "n_valid": int(len(out))}


def ensemble(frames, names):
    """average within-year ranks over seeds (same rows in the same order)."""
    base = frames[0][["cik", "year", "y"]].copy()
    for fr in frames[1:]:
        assert (fr.y.values == base.y.values).all() and (fr.cik.values == base.cik.values).all()
    for n in names:
        base[n + "_rk"] = np.mean([fr[n + "_rk"].values for fr in frames], axis=0)
    return base
