# Premier League Prediction (Home / Draw / Away)

A simple model can get close to the bookmakers. It cannot beat them. And it never picks a draw as the most likely result.

This project was inspired by Mariana Antaya's Premier League prediction project ([mar-antaya/2025_pl_predictions](https://github.com/mar-antaya/2025_pl_predictions)). It was also inspired by the AI Product House course. That course stresses prediction time and leakage. Leakage means cheating by using facts you could not know yet. This is our own work. No code was copied.

## The question

Can a simple model predict Premier League results? It may only use facts you can know **before kickoff**. And how close does it get to the bookmakers?

We predict each match as a home win, a draw, or an away win. We also give honest chances for each result. We test the model on a season it never trained on.

## The data

- Source: [football-data.co.uk](https://football-data.co.uk/englandm.php) Premier League CSV files. There is one `E0.csv` file per season. The `analysis.py` file downloads them live. This is free public data. If you reuse it, please credit football-data.co.uk.
- The run behind these numbers downloaded **2,450 matches**. That is 2020/21 through 2025/26 in full, with 380 matches each. It also has 170 matches from the current 2026/27 season.
- We then asked for at least 3 past matches per team. That way, recent form means something. That left 2,389 matches.

## The no cheating rule

This is the important part.

Prediction time is before kickoff. We go through matches in date order, one pass only. Each match's facts come only from matches already played. We update team state, like Elo, form, and rest, **after** we record the facts. The current match's score, shots, and cards are never used as facts.

Bookmaker odds are set before the match. So we use them only as a mark to beat. We never use them as a model fact.

Here are the facts we used. Elo difference, from a step by step Elo score with K=20 and a +60 home edge. Last 5 form points difference. Rolling goals scored and let in, as differences. Attack against defence match-up. Rest days difference. And home and away form.

Elo is a team strength score. Beat a strong team and your score goes up a lot. Lose to a weak team and it goes down a lot.

## What we did

We split by time. We trained on 2020/21 to 2024/25. That was 1,847 matches. We tested on the latest full season, 2025/26. That was 377 matches. We did not train or test on the part season, 2026/27.

We used two simple marks to beat. The first was always pick the home team. The second was the bookmaker chances. We took the market average odds and removed the bookmaker margin.

We tried three models. Logistic regression. Random forest with 500 trees. And a logistic model that uses Elo only. That last one asks a simple question. How far does one number get you?

We scored them with accuracy, log loss, and Brier score. Log loss and Brier score judge the quality of the chances. Lower is better for both. We worked out log loss by hand. That is because scikit-learn's `log_loss` assumes labels in letter order. That quietly mixes up the home, draw, and away chance columns.

## What we found

In the 2025/26 test season, results were 42.2% home, 27.6% draw, and 30.4% away.

| Model | Accuracy | Log loss | Brier |
|---|---|---|---|
| Always home | 0.422 | 2.672 | 1.122 |
| **Bookmaker odds (implied)** | **0.496** | **1.015** | **0.610** |
| Logistic regression | 0.480 | 1.026 | 0.617 |
| Random forest | 0.496 | 1.052 | 0.628 |
| Elo only (logistic) | 0.485 | 1.028 | 0.620 |

![Model comparison](outputs/model_comparison.png)
![Confusion matrix](outputs/confusion_matrix.png)
![Outcome rates by season](outputs/outcome_rates_by_season.png)

Here is how often logistic regression caught each result. Home was 0.72. **Draw was 0.00.** Away was 0.58.

It never picks a draw as the most likely result. Draws are common, at 27.6%. But a draw is rarely the single most likely result. So plain accuracy hides them. The chances still carry some draw information. That is why log loss and Brier score are the honest scores here.

Here is the current Elo after the latest downloaded match. You can see it in `outputs/current_elo.csv`. Arsenal had 1761.5. Man City had 1723.7. Liverpool had 1647.1. Aston Villa had 1631.7. Brighton had 1614.9.

## What this means

The bookmakers win, but not by much. Logistic regression scored log loss 1.026. The odds mark was 1.015. So we are within about 1% of the bookmakers. And we used only form and Elo. The market edge is real, but small. The market prices in team news, injuries, and line-ups. This model never sees those.

Random forest matched the bookmakers on accuracy, at 0.496. But its chances were worse. Its log loss was 1.052. Being right a bit more often is not the same as knowing how sure you are.

Elo alone scored 1.028. That nearly matched the full logistic model at 1.026. So most of the signal is simple. How good are these teams, once you allow for home advantage? Recent form adds little on top.

Accuracy near 50% is not failure. It is close to the practical ceiling for home, draw, away prediction. Even the market is right only about half the time.

## What this project cannot prove

We have no line-ups, injuries, suspensions, xG, or manager changes.

Elo and form carry across seasons. We do not adjust for squad changes. Promoted teams start from a neutral score.

We tested on one season only, with 377 matches. Gaps of about 0.01 in log loss are within noise. Testing season by season, over several seasons, would tighten the comparison. We want to say that plainly. Small gaps here may not be real.

The odds mark uses market average closing style odds from the CSV. Even beating it on log loss would not mean a betting plan makes money. Margins and limits would still apply. This project is not betting advice.

This data has no list of upcoming fixtures. So there is no next match prediction. The file `outputs/current_elo.csv` and this method are the starting point if you want to add one.

## Main lessons

1. Set the prediction time first. Leakage is the easiest way to fake a great football model.
2. Always compare with the market. It is the strongest honest mark to beat in sports prediction.
3. Judge chances with log loss and Brier score, not accuracy alone. That matters most when one result, like a draw, is never the top pick.
4. Simple, well set models beat flexible ones on chance quality here. Logistic regression on Elo and form beat the random forest.

## How to run it

```bash
pip install -r ../requirements.txt
python analysis.py
```

This downloads the season CSV files live. It rebuilds the facts. It retrains the models. Then it writes `outputs/metrics.json`, `model_comparison.csv`, `test_predictions.csv` with match by match chances, `current_elo.csv`, and PNG charts.

The numbers above come from that run's `outputs/metrics.json`. As the 2026/27 season goes on, the downloaded data will move forward. In time, the test season will move forward too.
