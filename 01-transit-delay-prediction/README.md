# 1. Transit Delay Prediction: New York Subway Delays and Weather

Broken equipment and track problems cause most subway delays in New York. Weather matters much less than people think.

## The question

What really delays New York City subway trains? Is it weather? Is it broken equipment? Is it crews? Or is it something else?

We also asked a second question. Can we predict how many trains will be delayed each month? To do that, we used the calendar, the line, the cause, and the weather.

## The data

The reel that gave us this idea pointed to a Kaggle data set. It was called "Public Transport Delays with Weather & Events". But that data was fake. It also needed a Kaggle login.

So we used real data instead. You do not need a login for it.

- **MTA Subway Trains Delayed: Beginning 2020.** This is New York State open data. It is on data.ny.gov, Socrata dataset `9zbp-wz3y`: https://data.ny.gov/Transportation/MTA-Subway-Trains-Delayed-Beginning-2020/9zbp-wz3y. It gives monthly counts of delayed trains. The counts are split by division, line, day type, and cause. Day type 1 means weekday. Day type 2 means weekend. This is public open data. If you reuse it, please credit MTA and data.ny.gov.
- **New York City daily weather.** This comes from the Open-Meteo Archive API. It is free, and you do not need a key: https://open-meteo.com. It has temperature, rain, snow, and wind. We added the daily weather up into monthly numbers. Then we joined it to the delay data by month.

The `analysis.py` file downloads the data live. It got **19,794 rows**. That covers **83 months, from Jan 2020 to Nov 2026**. In total, there were **2,965,441 delayed trains**.

## What we did

First, we looked around the data. We checked monthly totals. We checked delays by cause and by line. We also checked if bad weather months had more delays.

Then we built a model to predict delays. We used a random forest. That is a model that learns from many simple decision trees. We gave it the calendar, the weather, the division, the line, the day type, and the cause.

We tested the model in a fair way. We trained it on 2020 to 2024. Then we tested it on Jan 2025 and later. That test set had 5,482 rows. So the model was judged on the future. It was not judged on a shuffled mix of the past. We also compared it with a simple guess. That guess was just the average.

## What we found

**Broken equipment and track problems are the biggest cause.** They caused **866,052 delays**. That is **29.2% of all delayed trains**. No other cause comes close. You can see this in `outputs/delays_by_category.csv`.

The **N line** had the most delays of any line. It had 244,965 delays.

Weather is a weak reason at the monthly level. We measured how weather and total monthly delays move together. Rain was **+0.13**. Temperature was **+0.05**. Snow was **-0.04**. Mean daily max wind was **-0.28**. Rainy months do delay a few more trains. Snow does not show up in the monthly totals. That is a surprise. But snow days are few. And service cuts on snow days may mean fewer trains can be delayed.

The model did well on the 2025 and later test data. Its average error was **MAE 63.7 delays per row**. Its RMSE was 101.2. Its R² was **0.748**. The simple average guess had an MAE of 138.4. So the model cut the error by more than half.

The most useful facts for the model were the time trend, the cause, and the day type. The top causes were External Factors and Infrastructure & Equipment. Weather facts helped very little.

![Monthly delays](outputs/monthly_delays.png)
![Delays by category](outputs/delays_by_category.png)
![Predicted vs actual](outputs/predicted_vs_actual.png)

## What this means

This is mostly a story about running a subway. It is not mostly a story about weather.

Nearly a third of delays come from equipment and track problems. That means signals, tracks, and trains. Fixing that takes money and steady repair work. Better forecasts will not fix it.

Weather does matter on single storm days. But monthly totals hide that. To price weather risk well, we would need data for each trip or each day.

The model scored R² of 0.75. That mostly comes from steady patterns. Some lines and causes are late again and again. Weekdays and weekends are different. There is also a trend over time. That is just what a planner needs. It helps with staffing and repair windows. But it will not warn you about tomorrow's signal failure.

## What this project cannot prove

The data is monthly. It has no detail for each trip, each station, or each time of day. It also does not say how long each delay lasted. And it does not say how many riders were hurt by it.

The weather comes from one place in New York City. We also averaged it by month.

The causes are the ones MTA reported. How MTA sorts causes may change over time.

We have no data on city events. The first Kaggle idea had events. Here, big events are probably hidden inside causes like Police & Medical and External.

## Main lessons

1. Fix the equipment and tracks first. That is 29% of the problem. It is also the easiest part to predict.
2. Do not blame the weather at the monthly level. The data does not support that.
3. A simple model on public open data can already predict monthly delay counts well enough for planning. Its average error was about 64 delays for each line and cause group.

## How to run it

```bash
pip install -r ../requirements.txt
python analysis.py   # downloads data, writes outputs/metrics.json + charts
```
