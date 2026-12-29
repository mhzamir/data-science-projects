# 5. Transaction Fraud Detection: Credit Card Fraud

Fraud is rare, so the score you pick matters a lot. With the right score, a model can catch most fraud and raise very few false alarms.

## The question

Fraud is 0.17% of payments. Can models that learn from labels catch it, without drowning analysts in false alarms? And how far can a model get with no labels at all, just by looking for odd payments?

## The data

We used the **ULB Credit Card Fraud** data set through OpenML (`creditcard`, v1). It has 284,807 European card payments from September 2013. Of those, **492 are fraud**. That is **0.173%**.

The features `V1` to `V28` are PCA components. In plain words, the real facts were mixed together to hide them. That was done to keep people private. There is also an `Amount` feature.

You can find it here: https://www.openml.org/d/1597. It was first released by the Machine Learning Group at Université Libre de Bruxelles. The `analysis.py` file downloads it through scikit-learn's `fetch_openml`. You do not need a key or a login.

The middle payment was €22.00 for honest payments. It was €9.25 for fraud. The mean was €88.29 for honest payments and €122.21 for fraud. So fraud is not just big buys. Many fraud payments are small test charges. A few are very large.

## What we did

We split the data 75/25. We kept the fraud rate the same in both parts. The test set had 71,202 payments and 123 frauds.

Plain accuracy means nothing here. A model that says "never fraud" scores 99.83%. So we judged models on **PR-AUC, precision, recall, and F1**. In plain words, precision asks this: when the model flags fraud, how often is it right? Recall asks this: of all the real fraud, how much did it catch?

We tried three models.

1. **Logistic regression**, with extra weight on fraud. This is the simple model that learns from labels.
2. **Random forest**, also with extra weight on fraud. This also learns from labels.
3. **Isolation Forest**, with no labels at all. It looks for odd payments. We trained it only on honest payments. We set the alert line at the top 0.2% most odd test payments. That copies a fixed alert budget for analysts.

## What we found

Here are the test set scores.

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic regression | 0.973 | 0.704 | 0.061 | 0.886 | 0.114 |
| **Random forest** | 0.968 | **0.843** | **0.948** | 0.748 | **0.836** |
| Isolation Forest (no labels) | 0.948 | 0.125 | 0.224 | 0.260 | 0.241 |

At the 0.5 cut-off, the random forest caught **92 of 123 frauds**. It raised only **5 false alarms** in 71,202 payments.

Logistic regression caught more fraud. It caught 109 of 123. That is 88.6% recall. But it raised **1,687 false alarms**. Its precision was only 6.1%. Its ranking is good, with PR-AUC 0.70. Its default cut-off is not good. The fix is to tune the cut-off. You do not need a new model.

Isolation Forest had zero labels. It still ranked fraud far above chance. Its ROC-AUC was 0.948. But at a 0.2% alert budget, it caught only 32 of 123 frauds. That is 26% recall and 22.4% precision. So it works as a safety net for new fraud patterns. It does not replace models that learn from labels.

![Precision-recall](outputs/precision_recall.png)
![Amount by class](outputs/amount_by_class.png)

## What this means

This project is a lesson in picking the right score. That matters most when one group is very rare.

ROC-AUC makes every model look great. All of them scored above 0.94. That is because honest payments are endless. PR-AUC separates them honestly. It was 0.84 against 0.70 against 0.12.

The real question is the alert budget. How many false alarms can analysts check for each fraud caught? The random forest raised 5 false alarms for 92 catches. You could ship that. Logistic regression raised 1,687 false alarms for 109 catches. That is a staffing plan.

In real use, you would do more. You would set the cut-off by cost. Compare the loss from fraud with the cost of a review. You would watch for drift, because fraudsters adapt. And you would mix the two methods. Use the label model for known fraud. Use odd payment checks for new attack patterns. The two methods fail in different places.

## What this project cannot prove

This is two days of European data from 2013. Fraud patterns, amounts, and channels have moved on. Do not ship these numbers as they are.

The features are hidden by PCA. So we have no merchant, device, place, or speed features. And we cannot explain what drives a flag.

We split the data at random, not by time. The time stamps were dropped in this OpenML version. So the scores are a bit hopeful. A true future data test would score lower.

We used no cost table. So the cut-off choice here is just an example.

## Main lessons

1. When fraud is 0.17% of payments, use PR-AUC and precision and recall. Accuracy and ROC-AUC will mislead you.
2. The random forest caught 74.8% of fraud, with 94.8% precision.
3. Looking for odd payments with no labels helps as a backup. It is not a substitute.

## How to run it

```bash
pip install -r ../requirements.txt
python analysis.py   # downloads data, writes outputs/metrics.json + charts
```
