# 5. Transaction Fraud Detection — Credit Card Fraud & Anomaly Detection

## Question
Fraud is 0.17% of transactions. Can supervised models catch it without
drowning analysts in false alarms — and how far does unsupervised anomaly
detection get with no labels at all?

## Dataset (real, no login)
**ULB Credit Card Fraud** dataset via OpenML (`creditcard`, v1):
284,807 European card transactions from September 2013, of which
**492 are fraud (0.173%)**. Features `V1`–`V28` are PCA components
(anonymised for confidentiality) plus `Amount`.
https://www.openml.org/d/1597 — originally released by the Machine
Learning Group, Université Libre de Bruxelles. Downloaded by
`analysis.py` through scikit-learn's `fetch_openml` (no key needed).

Median transaction: €22.00 legitimate vs €9.25 fraud; mean €88.29 vs
€122.21 — fraud is not simply "big purchases"; many are small test charges
with a long tail.

## Methods
Stratified 75/25 split (test = 71,202 transactions, 123 frauds).
Accuracy is meaningless here (predicting "never fraud" scores 99.83%), so
models are judged on **PR-AUC, precision, recall, and F1**:
1. **Logistic regression**, class-weighted (supervised baseline).
2. **Random forest**, class-weighted (supervised).
3. **Isolation Forest** (unsupervised anomaly detection), trained only on
   legitimate transactions; alert threshold set to the top 0.2% most
   anomalous test transactions, mimicking a fixed analyst alert budget.

## Results (test set)
| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic regression | 0.973 | 0.704 | 0.061 | 0.886 | 0.114 |
| **Random forest** | 0.968 | **0.843** | **0.948** | 0.748 | **0.836** |
| Isolation Forest (unsupervised) | 0.948 | 0.125 | 0.224 | 0.260 | 0.241 |

- Random forest at 0.5 threshold: catches **92 of 123 frauds** with only
  **5 false alarms** in 71,202 transactions.
- Logistic regression catches more fraud (109/123, 88.6% recall) but
  raises **1,687 false alarms** — precision 6.1%. Its ranking is good
  (PR-AUC 0.70); its default threshold is not. Threshold tuning, not a
  new model, is the fix.
- Isolation Forest, with zero labels, still ranks fraud far above chance
  (ROC-AUC 0.948) but at a 0.2% alert budget catches only 32/123 frauds
  (26% recall, 22.4% precision) — useful as a safety net for *new* fraud
  patterns, not a replacement for supervised models.

![Precision-recall](outputs/precision_recall.png)
![Amount by class](outputs/amount_by_class.png)

## Discussion
This project is a lesson in metric choice under extreme imbalance.
ROC-AUC flatters every model (all > 0.94) because true negatives are
endless; PR-AUC separates them honestly (0.84 vs 0.70 vs 0.12). The
operational question is the alert budget: how many false alarms can
analysts review per caught fraud? Random forest's 5 false alarms per
92 catches is deployable; logistic regression's 1,687 per 109 is a
staffing plan. In production you would also tune the threshold to a
cost ratio (fraud loss vs review cost), monitor drift as fraudsters
adapt, and combine supervised scoring with anomaly detection for novel
attack patterns — the two approaches fail in different places.

## Limitations
- Two days of 2013 European data; fraud patterns, amounts, and channels
  have moved on. Do not deploy these numbers.
- PCA-anonymised features: no merchant, device, geography, or velocity
  features, and no interpretable drivers.
- Random split, not time split (timestamps were dropped in this OpenML
  version), so scores are optimistic vs a true future-data test.
- No cost matrix: threshold choice here is illustrative.

## Takeaways
1. At 0.17% prevalence, PR-AUC and precision/recall are the metrics;
   accuracy and ROC-AUC mislead.
2. Supervised random forest: 74.8% of fraud caught, 94.8% precision.
3. Unsupervised anomaly detection works as a complement, not a substitute.

## Run
```bash
pip install -r ../requirements.txt
python analysis.py   # downloads data, writes outputs/metrics.json + charts
```
