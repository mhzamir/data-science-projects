# Premier League Prediction (Home / Draw / Away)

Can a simple model, using only information available **before kickoff**,
predict Premier League results — and how close does it get to the
bookmakers?

Inspired by Mariana Antaya's Premier League prediction project
([mar-antaya/2025_pl_predictions](https://github.com/mar-antaya/2025_pl_predictions))
and the AI Product House course's emphasis on prediction time and
leakage. This is an original implementation; no code was copied.

## Question
Predict each match as Home win / Draw / Away win, with calibrated
probabilities, evaluated honestly on a season the model never trained on.

## Data
- Source: [football-data.co.uk](https://football-data.co.uk/englandm.php)
  Premier League CSVs (`E0.csv` per season), downloaded live by
  `analysis.py`. Free public data; cite football-data.co.uk when reusing.
- Downloaded in the run behind these numbers: **2,450 matches** —
  2020/21 through 2025/26 complete (380 each) plus 170 matches of the
  current 2026/27 season.
- After requiring at least 3 prior matches per team (so rolling features
  are meaningful): 2,389 matches.

## Leakage rule (the important part)
Prediction time is before kickoff. Features are computed in one
sequential pass over matches in date order: each match's features come
only from matches already played, and team state (Elo, form, rest) is
updated **after** the features are recorded. The current match's score,
shots, cards, etc. are never features. Bookmaker odds are pre-match, so
they are used only as a benchmark — never as a model feature.

Features: Elo difference (sequential Elo, K=20, +60 home edge),
last-5 form points difference, rolling goals for/against differences,
attack-vs-defence matchup, rest-days difference, home/away form.

## Methods
- **Time-based split:** train on 2020/21–2024/25 (1,847 matches),
  test on the latest complete season, 2025/26 (377 matches).
  The partial 2026/27 season is not trained on or tested on here.
- **Baselines:** always-home; bookmaker implied probabilities
  (market-average odds, overround removed).
- **Models:** logistic regression, random forest (500 trees),
  and an Elo-only logistic regression (how far does one number get you?).
- **Metrics:** accuracy, log loss and Brier score (probability quality,
  lower is better). Log loss is computed manually — scikit-learn's
  `log_loss` assumes lexicographic label order, which silently
  mismatches H/D/A probability columns.

## Results (2025/26 test season)
Test outcomes: 42.2% home, 27.6% draw, 30.4% away.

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

Logistic regression recall by class: home 0.72, **draw 0.00**, away 0.58.
It never predicts a draw as the most likely outcome — draws are common
(27.6%) but rarely the single most probable result, so argmax accuracy
hides them. The probabilities still carry draw information, which is
why log loss/Brier are the honest metrics here.

Current Elo after the latest downloaded match (`outputs/current_elo.csv`):
Arsenal 1761.5, Man City 1723.7, Liverpool 1647.1, Aston Villa 1631.7,
Brighton 1614.9.

## Discussion
- The bookmakers win, but not by much: logistic regression's log loss
  (1.026) is within ~1% of the odds benchmark (1.015) using only form
  and Elo. The market's edge is real but small — it prices in team news,
  injuries and lineups this model never sees.
- Random forest matches the bookmakers on accuracy (0.496) but its
  probabilities are worse (log loss 1.052): being right slightly more
  often is not the same as knowing how sure you are.
- Elo alone (1.028) nearly matches the full logistic model (1.026).
  Most of the signal is "how good are these teams, adjusted for home
  advantage"; rolling form adds little on top.
- Accuracy near 50% is not failure — it is close to the practical
  ceiling for 1X2 football prediction, where even the market is right
  only about half the time.

## Limitations
- No lineups, injuries, suspensions, xG, or manager changes.
- Elo/form carry across seasons with no squad-turnover adjustment;
  promoted teams start from neutral priors.
- One test season (377 matches) — differences of ~0.01 log loss are
  within noise; walk-forward evaluation over several seasons would
  tighten the comparison.
- Odds benchmark uses market-average closing-style odds from the CSV;
  beating it in log loss would still not imply a profitable betting
  strategy after margins and limits. This project is not betting advice.
- No upcoming-fixtures feed in this dataset, so there is no
  next-match prediction output; `outputs/current_elo.csv` plus the
  trained approach are the starting point for adding one.

## Takeaways
1. Define prediction time first; leakage is the easiest way to fake a
   great football model.
2. Always benchmark against the market — it is the strongest honest
   baseline in sports prediction.
3. Judge probabilities with log loss/Brier, not accuracy alone,
   especially when one class (draws) is never the argmax.
4. Simple, well-calibrated models (logistic on Elo + form) beat
   flexible ones (random forest) on probability quality here.

## How to run
```bash
pip install -r ../requirements.txt
python analysis.py
```
Downloads the season CSVs live, rebuilds features, retrains, and writes
`outputs/metrics.json`, `model_comparison.csv`, `test_predictions.csv`
(match-by-match probabilities), `current_elo.csv`, and PNG charts.
Numbers above come from that run's `outputs/metrics.json`; as the
2026/27 season progresses the downloaded data — and eventually the
test season — will move forward.
