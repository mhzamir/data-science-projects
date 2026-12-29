# Data Science Projects

This is a set of six data projects by **Hassan Zamir**. All of them use real public data. None of the data was made up. You do not need a login or a key to get the data.

Each project has code you can run. Each one also has charts. And each one has a short write-up. The write-up says what we found. It also says what the project cannot prove. It ends with the main lessons.

| # | Project | Data used | Main result | Skills shown |
|---|---|---|---|---|
| 1 | [Transit Delay Prediction](01-transit-delay-prediction/) | New York subway delays (data.ny.gov) and Open-Meteo weather, 2020 to 2026 | Broken equipment and track problems caused 29.2% of 2.97M delays. The model scored R² = 0.748 on 2025 and later data | Open data, joining weather data, testing on future data, predicting numbers |
| 2 | [Time Series Trend Prediction](02-time-series-trend-prediction/) | Chicago CTA daily rides (Chicago Data Portal), 2001 to 2026 | COVID cut rides by 67%. Rides are back to 76% of the 2019 level. A simple forecast (MAPE 3.6%) beat the fancy models | Trends over time, seasons, big sudden changes, honest simple guesses to beat |
| 3 | [Customer Churn Prediction](03-customer-churn-prediction/) | IBM Telco sample data (GitHub), 7,043 customers | Month to month customers leave at 42.7%. Two year customers leave at 2.8%. The simple model scored ROC-AUC 0.846 | Sorting customers into groups, explaining why, handling uneven groups |
| 4 | [Music Pattern Analysis](04-music-pattern-analysis/) | Spotify Tracks Dataset (Kaggle, through a Hugging Face copy), 89,741 songs | The sound of a song explains about 25% of how popular it gets (R² = 0.246). We found 5 groups of songs that sound alike | Exploring big data, grouping songs, predicting numbers, cleaning duplicate data |
| 5 | [Transaction Fraud Detection](05-transaction-fraud-detection/) | ULB credit card fraud data through OpenML, 284,807 payments, 0.17% fraud | The model scored PR-AUC 0.843 and 94.8% precision. A second method helps catch new kinds of fraud | Very rare events, the right scores to use, learning with and without labels |
| 6 | [Premier League Prediction](06-premier-league-prediction/) | football-data.co.uk match results and odds, 2020/21 to 2026/27, 2,450 matches | Our model scored log loss 1.026. Bookmakers scored 1.015 on 2025/26. The model never picks a draw as most likely | No cheating with future facts, team strength scores, comparing with bookmakers, honest scores |

## How to run a project

```bash
pip install -r requirements.txt
cd 01-transit-delay-prediction   # or any project folder
python analysis.py
```

Each `analysis.py` file downloads its data from the public source. Then it runs the full work. Then it writes `outputs/metrics.json`, CSV tables, and PNG charts. The numbers in each README come from that run's `metrics.json` file.

## Where the data came from, and what we swapped

We want to be honest about this part.

- **Transit:** The reel that gave us this idea pointed to a Kaggle data set. That data was fake, and it needed a login. So Project 1 uses real New York subway delay counts instead. It joins them with real Open-Meteo weather data.
- **Time series:** We used Chicago CTA rides. That is open data from Hassan's home city. We used it instead of a plain teaching data set.
- **Churn:** This is IBM's public Telco sample data.
- **Music:** This is the Kaggle Spotify Tracks Dataset. We downloaded it from a public Hugging Face copy. That way we did not need a Kaggle login. It is the same file.
- **Fraud:** This is the ULB credit card fraud data, through OpenML. OpenML is the public source of the Kaggle original. No login is needed.
- **Premier League:** These are season CSV files from football-data.co.uk. Mariana Antaya's Premier League prediction project gave us the idea. The code here is our own.

All of the data is public. If you reuse it, please credit the people who made it. The links are in each project README. The code here is for learning. It is also there to show what Hassan can do.
