# Data Science Projects

Six end-to-end data science projects by **Hassan Zamir** — real public
datasets (no logins, no API keys, no fabricated data), runnable Python
analysis, charts, and written discussion of results, limitations, and
takeaways in each project folder.

| # | Project | Dataset (real source) | Headline result | Skills shown |
|---|---|---|---|---|
| 1 | [Transit Delay Prediction](01-transit-delay-prediction/) | NYC MTA subway delays (data.ny.gov) + Open-Meteo weather, 2020–2026 | Infrastructure & Equipment = 29.2% of 2.97M delays; random forest R² = 0.748 on 2025+ data | Open-data APIs, joining weather data, time-based validation, regression |
| 2 | [Time Series Trend Prediction](02-time-series-trend-prediction/) | Chicago CTA daily ridership (Chicago Data Portal), 2001–2026 | COVID −67%; recovery to 76% of 2019; seasonal-naive (MAPE 3.6%) beat ML models | Time series, seasonality, structural breaks, honest baselines |
| 3 | [Customer Churn Prediction](03-customer-churn-prediction/) | IBM Telco churn sample (GitHub), 7,043 customers | Month-to-month churn 42.7% vs two-year 2.8%; logistic regression ROC-AUC 0.846 | Classification pipelines, interpretability, class weighting |
| 4 | [Music Pattern Analysis](04-music-pattern-analysis/) | Spotify Tracks Dataset (Kaggle via Hugging Face mirror), 89,741 unique tracks | Audio features explain ~25% of popularity (R² = 0.246); 5 sound clusters | EDA at scale, clustering, regression, dedup/data quality |
| 5 | [Transaction Fraud Detection](05-transaction-fraud-detection/) | ULB credit-card fraud via OpenML, 284,807 transactions, 0.17% fraud | Random forest PR-AUC 0.843, 94.8% precision; anomaly detection as complement | Extreme imbalance, PR-AUC, supervised vs unsupervised |
| 6 | [Premier League Prediction](06-premier-league-prediction/) | football-data.co.uk Premier League results + odds, 2020/21–2026/27, 2,450 matches | Logistic log loss 1.026 vs bookmaker odds 1.015 on 2025/26; draws never argmax | Leakage-free sequential features, Elo, market benchmark, calibration metrics |

## How to run
```bash
pip install -r requirements.txt
cd 01-transit-delay-prediction   # or any project folder
python analysis.py
```
Each `analysis.py` downloads its dataset live from the public source,
runs the full analysis, and writes `outputs/metrics.json`, CSV tables,
and PNG charts. Numbers quoted in each README come from that run's
`metrics.json`.

## Dataset sources & substitutions (honest notes)
- **Transit:** the inspiring reel's Kaggle dataset is simulated and
  login-gated, so Project 1 uses real NYC MTA delay counts joined with
  real Open-Meteo weather instead.
- **Time series:** Chicago CTA ridership (home-city open data) instead of
  a generic forecasting tutorial dataset.
- **Churn:** IBM's public Telco sample data.
- **Music:** the Kaggle Spotify Tracks Dataset, downloaded from its
  public Hugging Face mirror to avoid the Kaggle login; same file.
- **Fraud:** ULB credit-card fraud via OpenML (the Kaggle original's
  public source), no login needed.
- **Premier League:** football-data.co.uk season CSVs; inspired by
  Mariana Antaya's Premier League prediction project, original code.

All datasets are public; cite the original sources (linked in each
project README) when reusing. Code in this repo is for learning and
portfolio purposes.
