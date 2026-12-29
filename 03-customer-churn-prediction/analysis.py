"""Customer Churn Prediction (IBM Telco sample data, GitHub raw CSV).

Question: which customers churn, and can a model flag them early enough
to intervene? Logistic regression (interpretable) vs random forest.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).parent
OUT = HERE / "outputs"; OUT.mkdir(exist_ok=True)
URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"


def main():
    df = pd.read_csv(URL)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    y = (df["Churn"] == "Yes").astype(int)
    X = df.drop(columns=["customerID", "Churn"])
    num = X.select_dtypes(include=[np.number]).columns.tolist()
    cat = [c for c in X.columns if c not in num]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, stratify=y, random_state=42)
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    models = {
        "logistic_regression": Pipeline([("pre", pre),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
        "random_forest": Pipeline([("pre", pre),
            ("clf", RandomForestClassifier(n_estimators=400, min_samples_leaf=3,
                                           class_weight="balanced_subsample",
                                           n_jobs=-1, random_state=42))]),
    }
    results, probs = {}, {}
    for name, model in models.items():
        model.fit(Xtr, ytr)
        p = model.predict_proba(Xte)[:, 1]; probs[name] = p
        pred = (p >= .5).astype(int)
        results[name] = {
            "roc_auc": round(float(roc_auc_score(yte, p)), 3),
            "pr_auc": round(float(average_precision_score(yte, p)), 3),
            "f1_at_0.5": round(float(f1_score(yte, pred)), 3),
            "confusion_matrix_tn_fp_fn_tp": confusion_matrix(yte, pred).ravel().tolist(),
        }
    by_contract = df.groupby("Contract")["Churn"].apply(lambda s: (s == "Yes").mean() * 100)
    by_internet = df.groupby("InternetService")["Churn"].apply(lambda s: (s == "Yes").mean() * 100)
    tenure_churn = df.groupby("Churn")["tenure"].median()
    # Logistic coefficients for interpretation
    lr = models["logistic_regression"]
    names = lr.named_steps["pre"].get_feature_names_out()
    coefs = pd.Series(lr.named_steps["clf"].coef_[0], index=names).sort_values()
    metrics = {
        "rows": int(len(df)), "churn_rate_pct": round(float(100 * y.mean()), 1),
        "churn_rate_by_contract_pct": {k: round(float(v), 1) for k, v in by_contract.items()},
        "churn_rate_by_internet_pct": {k: round(float(v), 1) for k, v in by_internet.items()},
        "median_tenure_months": {k: float(v) for k, v in tenure_churn.items()},
        "test_rows": int(len(yte)), "models": results,
        "logistic_top_churn_drivers": {k: round(float(v), 2) for k, v in coefs.tail(6).items()},
        "logistic_top_retention_drivers": {k: round(float(v), 2) for k, v in coefs.head(6).items()},
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    by_contract.rename("churn_rate_pct").to_csv(OUT / "churn_by_contract.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    by_contract.plot.bar(ax=axes[0]); axes[0].set(title="Churn rate by contract", ylabel="% churned")
    plt.setp(axes[0].get_xticklabels(), rotation=20, ha="right")
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(yte, p); axes[1].plot(fpr, tpr, label=name)
    axes[1].plot([0, 1], [0, 1], "k--"); axes[1].set(title="ROC curve (test set)",
        xlabel="False positive rate", ylabel="True positive rate"); axes[1].legend()
    fig.tight_layout(); fig.savefig(OUT / "churn_contract_and_roc.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    df.boxplot(column="tenure", by="Churn", ax=ax)
    ax.set(title="Tenure by churn outcome", ylabel="Tenure (months)"); fig.suptitle("")
    fig.tight_layout(); fig.savefig(OUT / "tenure_by_churn.png", dpi=150); plt.close(fig)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
