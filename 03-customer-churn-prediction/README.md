# 3. Customer Churn Prediction — Telecom Customers

## Question
Which telecom customers are about to leave, why, and can a model flag them
early enough for a retention offer to matter?

## Dataset (real, no login)
**IBM Telco Customer Churn** sample data (7,043 customers, 21 fields:
demographics, services, contract, billing, tenure, churn label), from IBM's
public GitHub repository:
https://github.com/IBM/telco-customer-churn-on-icp4d
This is IBM's widely used sample dataset; treat findings as illustrative
of churn mechanics, not as a specific carrier's current numbers.

## Methods
1. Exploratory analysis: churn rate by contract type, internet service,
   and tenure.
2. Two models on a stratified 75/25 split (test = 1,761 customers),
   with median imputation, scaling, and one-hot encoding in a pipeline:
   - **Logistic regression** (class-weighted) — interpretable coefficients.
   - **Random forest** (class-weighted) — captures interactions.
3. Scored with ROC-AUC, PR-AUC, and F1 at a 0.5 threshold — accuracy alone
   would reward predicting "nobody churns" (73.5% "accurate", useless).

## Results
- Overall churn rate: **26.5%**.
- **Contract is destiny:** month-to-month customers churn at **42.7%**,
  one-year at **11.3%**, two-year at **2.8%**.
- Fiber-optic customers churn at **41.9%** vs DSL 19.0% and no-internet
  7.4% — the premium product has the unhappiest (or most price-sensitive,
  most competitor-targeted) customers.
- Median tenure: **10 months** for churners vs **38 months** for stayers.
  Churn is an early-life problem.
- Models (test set): logistic regression **ROC-AUC 0.846, PR-AUC 0.636,
  F1 0.627**; random forest **ROC-AUC 0.841, PR-AUC 0.640, F1 0.613**.
  Essentially tied — the interpretable model wins on transparency.
  At 0.5 threshold, logistic regression catches 371 of 467 churners
  (79% recall) at the cost of 345 false alarms.
- Strongest logistic drivers of churn: fiber-optic service, month-to-month
  contract, streaming add-ons, electronic-check payment. Strongest
  retention signals: tenure and two-year contract. (TotalCharges'
  coefficient is entangled with tenure/monthly charges — collinearity —
  so don't read it alone.)

![Churn by contract and ROC](outputs/churn_contract_and_roc.png)
![Tenure by churn](outputs/tenure_by_churn.png)

## Discussion
The business reading matters more than the algorithm choice. Churn
concentrates where switching is free (month-to-month), early in the
relationship (first year), and in the flagship fiber product — a pattern
consistent with promotional pricing expiring and competitors poaching
high-value households. A retention programme aimed at month-to-month
fiber customers in months 6–12, before they shop around, targets the
segment where 4 in 10 leave. The model's job is ranking risk so offers
go to the right households; with ~79% recall at 0.5, threshold choice
should follow offer cost vs customer lifetime value, not F1 alone.

## Limitations
- Sample dataset of unknown vintage; no timestamps, so no true
  "predict next month" validation, no price-change or competitor data.
- Churn label is a snapshot, not a hazard over time; survival analysis
  would use tenure better.
- No causal claim: fiber may attract switch-prone customers rather than
  cause dissatisfaction.

## Takeaways
1. Contract structure beats demographics: 42.7% vs 2.8% churn is the story.
2. Logistic regression matched the random forest — prefer the model you
   can explain to the retention team.
3. Intervene early: median churner leaves at month 10.

## Run
```bash
pip install -r ../requirements.txt
python analysis.py   # downloads data, writes outputs/metrics.json + charts
```
