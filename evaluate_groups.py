"""Where does the default model fail, and which cutoff fits the cost of mistakes?

Same data, features, split and model as credit_card_default_project.py (seed 42), then:
  1. Cost-based cutoff: chosen on VALIDATION to minimize  cost_ratio x missed defaulters + false alarms,
     compared with the max-F1 cutoff. cost_ratio is an assumption (default 5: a missed defaulter costs
     5x a false alarm) - change it with --cost-ratio.
  2. Performance by group on the locked TEST set: ROC-AUC with a bootstrap 95% CI, default rate,
     share of defaulters caught, and false-alarm rate, by sex, education, marital status, age band
     and credit-limit band. A group is flagged when its whole AUC interval sits below the overall AUC.

Run:
    pip install pandas scikit-learn xgboost kagglehub
    python evaluate_groups.py              # uses UCI_Credit_Card.csv here, or downloads it from Kaggle
    python evaluate_groups.py --cost-ratio 3
    python evaluate_groups.py --synthetic  # offline smoke test, numbers are meaningless
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

SEED = 42
GROUPS = {
    "SEX": {1: "Male", 2: "Female"},
    "EDUCATION": {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"},
    "MARRIAGE": {1: "Married", 2: "Single", 3: "Other"},
}


def load(path: str = "UCI_Credit_Card.csv") -> pd.DataFrame:
    if not os.path.exists(path):
        import kagglehub
        root = kagglehub.dataset_download("uciml/default-of-credit-card-clients-dataset")
        path = glob.glob(os.path.join(root, "**", "UCI_Credit_Card.csv"), recursive=True)[0]
    return pd.read_csv(path)


def synthetic(n: int = 6000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"ID": np.arange(1, n + 1), "LIMIT_BAL": rng.integers(1, 50, n) * 10000,
                       "SEX": rng.integers(1, 3, n), "EDUCATION": rng.integers(0, 7, n),
                       "MARRIAGE": rng.integers(0, 4, n), "AGE": rng.integers(21, 75, n)})
    for i in [0, 2, 3, 4, 5, 6]:
        df[f"PAY_{i}"] = rng.integers(-2, 4, n)
    for i in range(1, 7):
        df[f"BILL_AMT{i}"] = rng.integers(0, 200000, n)
        df[f"PAY_AMT{i}"] = rng.integers(0, 20000, n)
    risk = 0.15 + 0.12 * (df["PAY_0"] > 0) + 0.05 * (df["AGE"] < 30)
    df["default.payment.next.month"] = (rng.random(n) < risk).astype(int)
    return df


def prepare(df: pd.DataFrame):
    """Identical cleaning and features to credit_card_default_project.py."""
    df = df.rename(columns={"default.payment.next.month": "default", "PAY_0": "PAY_1"}).drop(columns=["ID"])
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    bill = [f"BILL_AMT{i}" for i in range(1, 7)]
    paid = [f"PAY_AMT{i}" for i in range(1, 7)]
    status = [f"PAY_{i}" for i in range(1, 7)]
    lim = df["LIMIT_BAL"].replace(0, np.nan)
    df["utilization_latest"] = df["BILL_AMT1"] / lim
    df["utilization_avg_6m"] = df[bill].mean(axis=1) / lim
    df["pay_ratio_avg_6m"] = (df[paid].sum(axis=1) / df[bill].clip(lower=1).sum(axis=1)).clip(upper=5)
    df["months_delinquent"] = (df[status] > 0).sum(axis=1)
    df["max_delinquency"] = df[status].max(axis=1)
    df["bill_trend"] = df["BILL_AMT1"] - df["BILL_AMT6"]
    df = df.fillna(0)
    return df.drop(columns=["default"]), df["default"]


def fit(X_tr, y_tr, X_va, y_va):
    from xgboost import XGBClassifier
    m = XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=4, subsample=0.8,
                      colsample_bytree=0.8, eval_metric="aucpr", early_stopping_rounds=100, random_state=SEED)
    m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    return m


GRID = np.arange(0.05, 0.95, 0.01)


def f1_cutoff(y, p) -> float:
    return float(GRID[np.argmax([f1_score(y, p >= t) for t in GRID])])


def cost_cutoff(y, p, ratio: float) -> float:
    y = np.asarray(y)
    costs = [ratio * ((p < t) & (y == 1)).sum() + ((p >= t) & (y == 0)).sum() for t in GRID]
    return float(GRID[int(np.argmin(costs))])


def outcome(y, p, t: float, ratio: float) -> dict:
    y = np.asarray(y)
    tp = int(((p >= t) & (y == 1)).sum()); fn = int(((p < t) & (y == 1)).sum())
    fp = int(((p >= t) & (y == 0)).sum()); tn = int(((p < t) & (y == 0)).sum())
    return {"cutoff": round(t, 2), "defaulters_caught": tp, "defaulters_total": tp + fn,
            "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1), "false_alarms": fp,
            "false_alarm_rate": fp / max(fp + tn, 1), "cost": ratio * fn + fp}


def auc_ci(y, p, n_boot: int = 1000, seed: int = SEED):
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            vals.append(roc_auc_score(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def group_table(X_te, y_te, p_te, t: float, overall_auc: float) -> pd.DataFrame:
    seg = pd.DataFrame(index=X_te.index)
    for col, names in GROUPS.items():
        seg[col.title()] = X_te[col].map(names).fillna("Other")
    seg["Age"] = pd.cut(X_te["AGE"], [0, 29, 39, 49, 200], labels=["21-29", "30-39", "40-49", "50+"]).astype(str)
    seg["Credit limit"] = pd.qcut(X_te["LIMIT_BAL"], 4, labels=["Lowest 25%", "Q2", "Q3", "Highest 25%"],
                                  duplicates="drop").astype(str)
    y, p = np.asarray(y_te), np.asarray(p_te)
    rows = []
    for dim in seg.columns:
        for g, idx in seg.groupby(dim).groups.items():
            m = seg.index.get_indexer(idx)
            yy, pp = y[m], p[m]
            if len(yy) < 50 or yy.min() == yy.max():
                continue
            auc = roc_auc_score(yy, pp)
            lo, hi = auc_ci(yy, pp)
            pos = (yy == 1).sum(); neg = (yy == 0).sum()
            rows.append({"dimension": dim, "group": g, "customers": len(yy), "default_rate": yy.mean(),
                         "auc": auc, "auc_ci_low": lo, "auc_ci_high": hi,
                         "recall": ((pp >= t) & (yy == 1)).sum() / pos,
                         "false_alarm_rate": ((pp >= t) & (yy == 0)).sum() / neg,
                         "flag_below_overall": hi < overall_auc})
    return pd.DataFrame(rows)


def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost-ratio", type=float, default=5.0)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    X, y = prepare(synthetic() if a.synthetic else load())
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)
    m = fit(X_tr, y_tr, X_va, y_va)
    p_va, p_te = m.predict_proba(X_va)[:, 1], m.predict_proba(X_te)[:, 1]
    overall = roc_auc_score(y_te, p_te)

    t_f1, t_cost = f1_cutoff(y_va, p_va), cost_cutoff(y_va, p_va, a.cost_ratio)
    f1_res, cost_res = outcome(y_te, p_te, t_f1, a.cost_ratio), outcome(y_te, p_te, t_cost, a.cost_ratio)
    groups = group_table(X_te, y_te, p_te, t_cost, overall)

    os.makedirs("outputs", exist_ok=True)
    groups.to_csv("outputs/performance_by_group.csv", index=False)
    json.dump({"cost_ratio": a.cost_ratio, "overall_test_auc": overall, "max_f1_cutoff": f1_res,
               "cost_cutoff": cost_res}, open("outputs/cost_cutoff.json", "w"), indent=2)

    print("\n===== GROUP & COST RESULTS (paste this block back) =====")
    print(f"Test customers: {len(y_te):,} | defaulters: {int(y_te.sum()):,} | overall ROC-AUC {overall:.3f}")
    print(f"Assumed cost: a missed defaulter = {a.cost_ratio:g} false alarms (cutoffs chosen on validation)")
    for name, r in (("Max-F1 cutoff", f1_res), ("Cost-based cutoff", cost_res)):
        print(f"{name:18s} {r['cutoff']:.2f} | caught {r['defaulters_caught']}/{r['defaulters_total']} "
              f"({r['recall']:.1%}) | precision {r['precision']:.1%} | false alarms {r['false_alarms']:,} "
              f"({r['false_alarm_rate']:.1%}) | cost {r['cost']:,.0f}")
    saved = f1_res["cost"] - cost_res["cost"]
    print(f"Cost-based cutoff lowers total cost by {saved:,.0f} units ({saved / f1_res['cost']:.1%}) on the test set")
    print("\nPerformance by group at the cost-based cutoff (AUC 95% CI from 1,000 bootstraps):")
    pd.set_option("display.width", 200)
    show = groups.copy()
    for c in ["default_rate", "recall", "false_alarm_rate"]:
        show[c] = (show[c] * 100).round(1).astype(str) + "%"
    show["auc"] = show.apply(lambda r: f"{r.auc:.3f} ({r.auc_ci_low:.3f}-{r.auc_ci_high:.3f})", axis=1)
    print(show[["dimension", "group", "customers", "default_rate", "auc", "recall", "false_alarm_rate",
                "flag_below_overall"]].to_string(index=False))
    flagged = groups[groups.flag_below_overall]
    print(f"\nGroups with AUC clearly below overall: {len(flagged)}"
          + ("" if flagged.empty else " -> " + ", ".join(f"{r.dimension}={r.group}" for r in flagged.itertuples())))
    return {"groups": groups, "f1": f1_res, "cost": cost_res}


if __name__ == "__main__":
    main()
