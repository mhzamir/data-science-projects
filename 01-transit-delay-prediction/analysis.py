"""Transit Delay Prediction: NYC MTA subway delays + NYC weather.

Data (real, no login/API key):
- MTA Subway Trains Delayed: Beginning 2020 (data.ny.gov, Socrata 9zbp-wz3y)
- Open-Meteo Archive API daily weather for NYC, aggregated to monthly.
Question: can calendar, line, cause category and weather predict monthly
delayed-train counts, and which causes dominate?
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

HERE = Path(__file__).parent
OUT = HERE / "outputs"; OUT.mkdir(exist_ok=True)
MTA_URL = "https://data.ny.gov/resource/9zbp-wz3y.csv?$limit=50000"
WEATHER_URL = ("https://archive-api.open-meteo.com/v1/archive?latitude=40.7128"
               "&longitude=-74.0060&start_date=2020-01-01&end_date=2026-11-30"
               "&daily=temperature_2m_mean,precipitation_sum,snowfall_sum,"
               "wind_speed_10m_max&timezone=America%2FNew_York")


def main():
    df = pd.read_csv(MTA_URL, parse_dates=["month"])
    df["month"] = df["month"].dt.to_period("M").dt.to_timestamp()
    w = requests.get(WEATHER_URL, timeout=60).json()["daily"]
    weather = pd.DataFrame(w)
    weather["month"] = pd.to_datetime(weather["time"]).dt.to_period("M").dt.to_timestamp()
    weather_m = weather.groupby("month").agg(
        temp_mean=("temperature_2m_mean", "mean"),
        precip_total=("precipitation_sum", "sum"),
        snowfall_total=("snowfall_sum", "sum"),
        wind_max_mean=("wind_speed_10m_max", "mean")).reset_index()
    df = df.merge(weather_m, on="month", how="left")

    monthly = df.groupby("month")["delays"].sum()
    by_cat = df.groupby("reporting_category")["delays"].sum().sort_values(ascending=False)
    by_line = df.groupby("line")["delays"].sum().sort_values(ascending=False)
    corr = monthly.to_frame().join(weather_m.set_index("month")).corr()["delays"].drop("delays")

    df["year"] = df["month"].dt.year
    df["month_num"] = df["month"].dt.month
    df["time_index"] = (df["month"].dt.year - 2020) * 12 + df["month"].dt.month
    features = ["time_index", "month_num", "temp_mean", "precip_total",
                "snowfall_total", "wind_max_mean"]
    X = pd.get_dummies(df[features + ["division", "line", "day_type", "reporting_category"]],
                       columns=["division", "line", "day_type", "reporting_category"], dtype=float)
    y = df["delays"]
    train = df["month"] <= "2024-12-01"
    test = ~train
    baseline_mae = mean_absolute_error(y[test], np.repeat(y[train].mean(), test.sum()))
    model = RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                  n_jobs=-1, random_state=42)
    model.fit(X[train], y[train])
    pred = np.clip(model.predict(X[test]), 0, None)
    metrics = {
        "rows": int(len(df)), "months": int(df["month"].nunique()),
        "period": [str(df["month"].min().date()), str(df["month"].max().date())],
        "total_delays": int(df["delays"].sum()),
        "top_category": by_cat.index[0], "top_category_delays": int(by_cat.iloc[0]),
        "top_category_share_pct": round(100 * by_cat.iloc[0] / by_cat.sum(), 1),
        "top_line": str(by_line.index[0]), "top_line_delays": int(by_line.iloc[0]),
        "weather_correlations_monthly_total": {k: round(float(v), 3) for k, v in corr.items()},
        "test_period": "2025-01 onward", "test_rows": int(test.sum()),
        "baseline_mae": round(float(baseline_mae), 2),
        "random_forest_mae": round(float(mean_absolute_error(y[test], pred)), 2),
        "random_forest_rmse": round(float(np.sqrt(mean_squared_error(y[test], pred))), 2),
        "random_forest_r2": round(float(r2_score(y[test], pred)), 3),
    }
    imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    metrics["top_features"] = {k: round(float(v), 3) for k, v in imp.head(8).items()}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    by_cat.rename("delays").to_csv(OUT / "delays_by_category.csv")
    by_line.rename("delays").to_csv(OUT / "delays_by_line.csv")

    fig, ax = plt.subplots(figsize=(10, 4))
    monthly.plot(ax=ax); ax.set(title="NYC MTA delayed trains per month (all lines/causes)",
                                 ylabel="Delayed trains"); fig.tight_layout()
    fig.savefig(OUT / "monthly_delays.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    by_cat.plot.bar(ax=ax); ax.set(title="Delayed trains by reporting category, 2020-2026",
                                   ylabel="Delayed trains"); plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout(); fig.savefig(OUT / "delays_by_category.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y[test], pred, s=8, alpha=.5)
    lim = max(y[test].max(), pred.max()); ax.plot([0, lim], [0, lim], "r--")
    ax.set(title="Random forest: predicted vs actual (2025+ test)",
           xlabel="Actual delays (row)", ylabel="Predicted delays")
    fig.tight_layout(); fig.savefig(OUT / "predicted_vs_actual.png", dpi=150); plt.close(fig)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
