"""Time Series Trend Prediction: Chicago CTA ridership.

Data (real, no login/API key): CTA Ridership Daily Boarding Totals,
Chicago Data Portal (Socrata 6iiy-9s97), aggregated to monthly total rides.
Question: how well can trend + seasonality + lags forecast the next
12 months, against a seasonal-naive baseline?
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

HERE = Path(__file__).parent
OUT = HERE / "outputs"; OUT.mkdir(exist_ok=True)
URL = "https://data.cityofchicago.org/resource/6iiy-9s97.csv?$limit=50000&$order=service_date"


def score(name, actual, pred):
    return {"model": name,
            "mae_rides": round(float(mean_absolute_error(actual, pred))),
            "rmse_rides": round(float(np.sqrt(mean_squared_error(actual, pred)))),
            "mape_pct": round(float(100 * np.mean(np.abs((actual - pred) / actual))), 2)}


def main():
    daily = pd.read_csv(URL, parse_dates=["service_date"])
    monthly = (daily.set_index("service_date")["total_rides"]
               .resample("MS").sum().rename("total_rides").to_frame())
    # keep complete months only (drop partial first/last if daily coverage is short)
    counts = daily.set_index("service_date")["total_rides"].resample("MS").count()
    monthly = monthly[counts >= 28]
    monthly["month_num"] = monthly.index.month
    monthly["time_index"] = np.arange(len(monthly))
    for lag in [1, 2, 3, 12]:
        monthly[f"lag_{lag}"] = monthly["total_rides"].shift(lag)
    monthly["roll3"] = monthly["total_rides"].shift(1).rolling(3).mean()

    test = monthly.tail(12)
    train = monthly.iloc[:-12]
    results = []
    # Seasonal naive: same month last year
    results.append(score("seasonal_naive", test["total_rides"], test["lag_12"]))
    # Linear trend + month dummies (train on 2015+ to avoid regime mixing? use all, report both not needed)
    Xtr = pd.get_dummies(train[["time_index", "month_num"]], columns=["month_num"], dtype=float)
    Xte = pd.get_dummies(test[["time_index", "month_num"]], columns=["month_num"], dtype=float).reindex(columns=Xtr.columns, fill_value=0)
    lr = LinearRegression().fit(Xtr, train["total_rides"])
    results.append(score("linear_trend_seasonality", test["total_rides"], lr.predict(Xte)))
    # Random forest on lags (recursive-free: uses true lags, incl. lag_12 known a year ahead;
    # lag_1..3 in test use actuals, so this is a 1-step-ahead style estimate - stated in README)
    feats = ["time_index", "month_num", "lag_1", "lag_2", "lag_3", "lag_12", "roll3"]
    tr = train.dropna()
    rf = RandomForestRegressor(n_estimators=400, min_samples_leaf=2, n_jobs=-1, random_state=42)
    rf.fit(tr[feats], tr["total_rides"])
    results.append(score("random_forest_lags", test["total_rides"], rf.predict(test[feats])))

    recent = monthly.loc["2015":]
    covid = monthly.loc["2020-03":"2020-12", "total_rides"].mean()
    precovid = monthly.loc["2019", "total_rides"].mean()
    latest = monthly.tail(12)["total_rides"].mean()
    seasonal = monthly.groupby("month_num")["total_rides"].mean()
    metrics = {
        "daily_rows": int(len(daily)),
        "monthly_period": [str(monthly.index.min().date()), str(monthly.index.max().date())],
        "complete_months": int(len(monthly)),
        "mean_monthly_rides_2019": round(float(precovid)),
        "mean_monthly_rides_mar_dec_2020": round(float(covid)),
        "covid_drop_pct_vs_2019": round(float(100 * (covid / precovid - 1)), 1),
        "mean_monthly_rides_last_12m": round(float(latest)),
        "recovery_vs_2019_pct": round(float(100 * latest / precovid), 1),
        "peak_calendar_month": int(seasonal.idxmax()), "trough_calendar_month": int(seasonal.idxmin()),
        "test_period": [str(test.index.min().date()), str(test.index.max().date())],
        "models": results,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    monthly[["total_rides"]].to_csv(OUT / "monthly_rides.csv")
    pd.DataFrame(results).to_csv(OUT / "model_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    monthly["total_rides"].plot(ax=ax, lw=1)
    ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2021-06-01"), color="red", alpha=.12, label="COVID shock")
    ax.set(title="Chicago CTA total rides per month", ylabel="Rides"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "monthly_rides.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    plot = monthly.loc["2022":].copy()
    plot["total_rides"].plot(ax=ax, label="Actual", marker="o", ms=3)
    pd.Series(test["lag_12"].values, index=test.index).plot(ax=ax, label="Seasonal naive", ls="--")
    pd.Series(rf.predict(test[feats]), index=test.index).plot(ax=ax, label="Random forest (lags)", ls="--")
    ax.set(title="Last 12 months: actual vs forecasts", ylabel="Rides"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "forecast_holdout.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    seasonal.plot.bar(ax=ax); ax.set(title="Average rides by calendar month (all years)",
                                     xlabel="Month", ylabel="Rides")
    fig.tight_layout(); fig.savefig(OUT / "seasonality.png", dpi=150); plt.close(fig)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
