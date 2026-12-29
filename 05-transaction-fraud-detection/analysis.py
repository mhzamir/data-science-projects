"""Transaction Fraud Detection: ULB credit-card fraud data via OpenML.

Data (real, no login): OpenML 'creditcard' v1 - 284,807 European card
transactions (Sept 2013), 492 frauds (0.17%). Features V1-V28 are PCA
components (anonymised), plus Amount. Supervised (logistic regression,
random forest) vs unsupervised anomaly detection (Isolation Forest).
Accuracy is meaningless at this imbalance; precision/recall/PR-AUC rule.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_score,
                             recall_score, f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
OUT = HERE / "outputs"; OUT.mkdir(exist_ok=True)


def evaluate(name, yte, scores, threshold=.5):
    pred = (scores >= threshold).astype(int)
    return {"model": name,
            "roc_auc": round(float(roc_auc_score(yte, scores)), 4),
            "pr_auc": round(float(average_precision_score(yte, scores)), 4),
            "precision_at_threshold": round(float(precision_score(yte, pred, zero_division=0)), 3),
            "recall_at_threshold": round(float(recall_score(yte, pred)), 3),
            "f1_at_threshold": round(float(f1_score(yte, pred)), 3),
            "confusion_matrix_tn_fp_fn_tp": confusion_matrix(yte, pred).ravel().tolist()}


def main():
    X, y = fetch_openml("creditcard", version=1, as_frame=True,
                        return_X_y=True, parser="auto")
    y = y.astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, stratify=y, random_state=42)
    results, curves = [], {}

    lr = Pipeline([("sc", StandardScaler()),
                   ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])
    lr.fit(Xtr, ytr); s = lr.predict_proba(Xte)[:, 1]
    results.append(evaluate("logistic_regression_balanced", yte, s)); curves["logistic"] = s

    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                class_weight="balanced_subsample",
                                n_jobs=-1, random_state=42)
    rf.fit(Xtr, ytr); s = rf.predict_proba(Xte)[:, 1]
    results.append(evaluate("random_forest_balanced", yte, s)); curves["random_forest"] = s

    # Unsupervised: train Isolation Forest on legitimate transactions only (sample for speed)
    legit = Xtr[ytr == 0].sample(50000, random_state=42)
    iso = Pipeline([("sc", StandardScaler()),
                    ("clf", IsolationForest(n_estimators=200, contamination=.002,
                                            n_jobs=-1, random_state=42))])
    iso.fit(legit)
    s_iso = -iso.decision_function(Xte)  # higher = more anomalous
    # threshold: top 0.2% most anomalous in test, mirroring alert budget
    thr = np.quantile(s_iso, .998)
    results.append(evaluate("isolation_forest_unsupervised", yte, s_iso, threshold=thr))
    curves["isolation_forest"] = s_iso

    amount = pd.DataFrame({"amount": X["Amount"], "fraud": y}).groupby("fraud")["amount"].describe()
    metrics = {
        "rows": int(len(y)), "frauds": int(y.sum()),
        "fraud_rate_pct": round(float(100 * y.mean()), 3),
        "features": X.columns.tolist(),
        "median_amount_legit": round(float(amount.loc[0, "50%"]), 2),
        "median_amount_fraud": round(float(amount.loc[1, "50%"]), 2),
        "mean_amount_legit": round(float(amount.loc[0, "mean"]), 2),
        "mean_amount_fraud": round(float(amount.loc[1, "mean"]), 2),
        "test_rows": int(len(yte)), "test_frauds": int(yte.sum()),
        "models": results,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(results).to_csv(OUT / "model_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, s in curves.items():
        prec, rec, _ = precision_recall_curve(yte, s)
        ax.plot(rec, prec, label=name)
    ax.set(title="Precision-recall curves (test set)", xlabel="Recall", ylabel="Precision")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / "precision_recall.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    data = [np.log1p(X.loc[y == 0, "Amount"]), np.log1p(X.loc[y == 1, "Amount"])]
    ax.boxplot(data, tick_labels=["Legitimate", "Fraud"])
    ax.set(title="Transaction amount by class (log scale)", ylabel="log(1 + Amount)")
    fig.tight_layout(); fig.savefig(OUT / "amount_by_class.png", dpi=150); plt.close(fig)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
