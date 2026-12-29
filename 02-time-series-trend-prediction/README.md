# 2. Time Series Trend Prediction: Chicago CTA Rides

A very simple guess beat the fancy models here. The simple guess was this: this month will look like the same month last year.

## The question

Chicago transit rides fell hard in 2020. They have been coming back since then.

So we asked two things. How well can we predict monthly CTA rides? And can a machine learning model beat the humble "same month last year" guess?

## The data

We used **CTA Ridership: Daily Boarding Totals**. It is on the Chicago Data Portal, Socrata dataset `6iiy-9s97`: https://data.cityofchicago.org/Transportation/CTA-Ridership-Daily-Boarding-Totals/6iiy-9s97.

It gives daily bus and rail boardings. We added those up into monthly total rides. This is public open data. You do not need a login. If you reuse it, please credit CTA and the City of Chicago.

The `analysis.py` file downloads the data live. It got **9,435 daily rows**. That became **310 full months, from Jan 2001 to Oct 2026**.

## What we did

First, we looked at the shape of the data. We checked the long term trend. We checked which months of the year are busy. We checked the COVID shock and the recovery.

Then we held a forecasting contest. We held back the last 12 months, from Nov 2025 to Oct 2026. Each model had to predict those months. We tried three models.

- **Seasonal naive.** This predicts this month will equal the same month last year.
- **Linear trend plus month dummies.** This is a classic model. It uses a straight trend line and a mark for each month of the year.
- **Random forest on past months.** It used rides from 1, 2, 3, and 12 months ago. It also used the average of the last 3 months. One warning: its short past months use real recent numbers. So read it as a one step ahead guess. It is not a pure 12 months ahead forecast.

We scored them with MAE, RMSE, and MAPE. MAPE means mean absolute percentage error. In plain words, it is the average error as a percent.

## What we found

**COVID was a huge shock.** Average monthly rides fell from **38.0M in 2019** to **12.6M in Mar to Dec 2020**. That is a fall of **67%**.

**The recovery is not done.** The last 12 months averaged **28.9M rides per month**. That is **76.2% of the 2019 level**. So a quarter of riders have not come back, six years on. Working from home is the obvious suspect. But this data alone cannot prove the cause. We want to say that plainly.

**Seasons matter.** October is the busiest month on average. December is the quietest.

Here are the forecast results on the held back 12 months.

| Model | MAE (rides) | MAPE |
|---|---|---|
| **Seasonal naive** | **1,022,196** | **3.57%** |
| Random forest (past months) | 1,239,654 | 4.52% |
| Linear trend plus seasons | 2,711,721 | 9.02% |

The simple guess **won**. The linear model did badly. It was trained on about 25 years of data. That includes the COVID break. So it extends a trend that no longer exists.

![Monthly rides](outputs/monthly_rides.png)
![Forecast holdout](outputs/forecast_holdout.png)
![Seasonality](outputs/seasonality.png)

## What this means

This is the most useful "no" result in the set. Rides follow the seasons strongly. And they are recovering slowly. In that case, the same month last year is a hard guess to beat. Fancy models have to earn their extra work.

The random forest was close. But it was not better. The linear trend model failed for a clear reason. The series broke in 2020. Then it settled at a new, lower level. A trend learned from 2001 to 2025 describes a world that ended.

A real forecasting system would do a few things differently. It would train on data from after 2022 only. It would add holidays, weather, fares, and service levels. And it would forecast by day, not by month. Daily data has a strong day of week pattern. That helps.

## What this project cannot prove

Monthly totals hide day of week effects. They also hide holiday effects.

We used no outside facts. We did not use service hours, fares, jobs, weather, or events. We forecast rides from their own past only.

The random forest number is not a true 12 months ahead forecast. Its short past months use real numbers. A forecast that feeds on its own guesses would score worse.

What we say about the recovery is a description. It is not proof of cause.

## Main lessons

1. Always test against the simple "same month last year" guess first. Do that before you believe a model.
2. Big breaks kill trend models that use long history. Choosing which years to train on is a real modelling choice. It is not a small detail.
3. CTA rides in late 2026 sit at about 76% of 2019. If you plan for a full return to pre-COVID levels, you will guess about a quarter too high.

## How to run it

```bash
pip install -r ../requirements.txt
python analysis.py   # downloads data, writes outputs/metrics.json + charts
```
