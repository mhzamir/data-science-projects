# 2. Time Series Trend Prediction — Chicago CTA Ridership

## Question
Chicago's transit ridership collapsed in 2020 and has been recovering since.
How predictable is monthly CTA ridership, and does a machine-learning model
beat the humble "same month last year" forecast?

## Dataset (real, no login)
**CTA Ridership — Daily Boarding Totals**, Chicago Data Portal
(Socrata dataset `6iiy-9s97`):
https://data.cityofchicago.org/Transportation/CTA-Ridership-Daily-Boarding-Totals/6iiy-9s97
Daily bus + rail boardings, aggregated here to monthly total rides.
Public open data; cite CTA / City of Chicago when reusing.

Downloaded live by `analysis.py`: **9,435 daily rows → 310 complete months,
Jan 2001 – Oct 2026**.

## Methods
1. Decomposition by eye: long-run trend, calendar-month seasonality,
   COVID shock and recovery.
2. Forecasting bake-off on a **12-month holdout (Nov 2025 – Oct 2026)**:
   - **Seasonal naive** — predict this month = same month last year.
   - **Linear trend + month dummies** — classic trend/seasonality regression.
   - **Random forest on lags** (1, 2, 3, 12 months + 3-month rolling mean).
     Note: its short lags use actual recent months, so read it as a
     one-step-ahead-style estimate, not a pure 12-month-ahead forecast.
3. Scored with MAE, RMSE, and MAPE (mean absolute percentage error).

## Results
- **COVID shock:** mean monthly rides fell from **38.0M in 2019** to
  **12.6M in Mar–Dec 2020 (−67%)**.
- **Recovery is incomplete:** the last 12 months averaged **28.9M rides/month,
  76.2% of the 2019 level** — a quarter of ridership has not come back
  six years on (remote work is the obvious suspect; this dataset alone
  cannot prove cause).
- **Seasonality:** October is the peak calendar month on average,
  December the trough.
- **Forecasting (12-month holdout):**

  | Model | MAE (rides) | MAPE |
  |---|---|---|
  | **Seasonal naive** | **1,022,196** | **3.57%** |
  | Random forest (lags) | 1,239,654 | 4.52% |
  | Linear trend + seasonality | 2,711,721 | 9.02% |

  The seasonal-naive baseline **won**. The linear model, fit across a
  quarter-century including the COVID regime break, extrapolates a trend
  that no longer exists.

![Monthly rides](outputs/monthly_rides.png)
![Forecast holdout](outputs/forecast_holdout.png)
![Seasonality](outputs/seasonality.png)

## Discussion
This is the most useful negative result in the portfolio: for a strongly
seasonal, slowly recovering series, last year's same month is a hard
baseline, and fancy models must earn their complexity. The random forest
was close but not better; the linear trend model failed because the series
has a structural break (2020) and a new, lower level — trend estimated over
2001–2025 describes a world that ended. A production forecaster would
train on post-2022 data only, add holiday/weather/fare/service-level
features, and forecast daily (where day-of-week structure helps) rather
than monthly.

## Limitations
- Monthly aggregation hides day-of-week and holiday effects.
- No exogenous variables (service hours, fares, employment, weather,
  events) — ridership is forecast from its own history only.
- The random-forest number is not a true 12-month-ahead forecast
  (short lags use actuals); a recursive forecast would score worse.
- Recovery interpretation is descriptive, not causal.

## Takeaways
1. Always benchmark against seasonal naive before believing a model.
2. Structural breaks kill long-window trend models; window choice is a
   modelling decision, not a detail.
3. CTA ridership in late 2026 sits at ~76% of 2019 — planning on a full
   return to pre-COVID levels would over-forecast by roughly a quarter.

## Run
```bash
pip install -r ../requirements.txt
python analysis.py   # downloads data, writes outputs/metrics.json + charts
```
