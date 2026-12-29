# 1. Transit Delay Prediction — NYC Subway Delays & Weather

## Question
What actually delays New York City subway trains — weather, infrastructure,
crews, or something else — and can monthly delayed-train counts be predicted
from calendar, line, cause category, and weather?

## Dataset (real, no login)
The reel that inspired this project pointed to a Kaggle dataset
("Public Transport Delays with Weather & Events") that is simulated and
requires a Kaggle login. Instead, this project uses **real operational data**:

- **MTA Subway Trains Delayed: Beginning 2020** — New York State open data
  (data.ny.gov, Socrata dataset `9zbp-wz3y`):
  https://data.ny.gov/Transportation/MTA-Subway-Trains-Delayed-Beginning-2020/9zbp-wz3y
  Monthly counts of delayed trains by division, line, day type
  (1 = weekday, 2 = weekend), and reporting (cause) category.
  Public open data; cite MTA / data.ny.gov when reusing.
- **NYC daily weather** — Open-Meteo Archive API (free, no key),
  https://open-meteo.com — temperature, precipitation, snowfall, wind,
  aggregated to monthly and joined on month.

Downloaded live by `analysis.py`: **19,794 rows, 83 months
(Jan 2020 – Nov 2026), 2,965,441 delayed trains** in total.

## Methods
1. Exploratory analysis: monthly totals, delays by cause category and line,
   correlation between monthly weather and monthly total delays.
2. Prediction: random forest regressor on calendar features (time index,
   month), weather features, and one-hot division/line/day-type/category.
   **Time-based split** — train on 2020–2024, test on Jan 2025 onward
   (5,482 rows) — so the model is judged on the future, not shuffled past.
   Compared against a mean baseline.

## Results
- **Infrastructure & Equipment is the dominant cause: 866,052 delays,
  29.2% of all delayed trains** — ahead of every other category
  (see `outputs/delays_by_category.csv`).
- The **N line** accumulated the most delays of any line (244,965).
- Weather is a weak explanation at monthly scale: correlations with monthly
  total delays were precipitation **+0.13**, temperature **+0.05**,
  snowfall **−0.04**, mean daily max wind **−0.28**. Rainy months delay
  slightly more trains; snow, surprisingly, does not show up in monthly
  totals (snow days are few, and service cuts may reduce exposure).
- Prediction on 2025+ test data: **random forest MAE 63.7 delays/row,
  RMSE 101.2, R² = 0.748**, vs mean-baseline MAE 138.4 — the model more
  than halves the naive error. Most important features: time trend,
  cause category (External Factors, Infrastructure & Equipment), and
  day type. Weather features contributed little.

![Monthly delays](outputs/monthly_delays.png)
![Delays by category](outputs/delays_by_category.png)
![Predicted vs actual](outputs/predicted_vs_actual.png)

## Discussion
The story is operational, not meteorological. Nearly a third of delays are
infrastructure and equipment — signals, track, trains — which is a capital
investment and maintenance problem, not a forecasting problem. Weather
matters on individual storm days, but monthly aggregation washes that out;
a per-trip or per-day dataset would be needed to price weather risk properly.
The model's R² of 0.75 mostly reflects stable structure (which lines and
categories are chronically delay-prone, weekday vs weekend, and trend),
which is exactly what a planner needs for staffing and maintenance windows,
but it will not warn you about tomorrow's signal failure.

## Limitations
- Monthly aggregation: no per-trip, per-station, or time-of-day detail;
  delay *duration* and passenger impact are not in this dataset.
- Weather is one NYC point location, monthly-averaged.
- Cause categories are as reported by MTA; classification practice may
  change over time.
- No events data (the original Kaggle idea included city events); major
  events are absorbed into categories such as Police & Medical / External.

## Takeaways
1. Fix infrastructure first: it is 29% of the problem and the most
   predictable part.
2. Don't blame the weather at monthly scale — the data doesn't support it.
3. A simple random forest on public open data already forecasts monthly
   delay volume well enough for planning (MAE ~64 per line/category cell).

## Run
```bash
pip install -r ../requirements.txt
python analysis.py   # downloads data, writes outputs/metrics.json + charts
```
