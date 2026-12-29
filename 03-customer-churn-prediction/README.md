# 3. Customer Churn Prediction: Telecom Customers

The contract type tells you most of the story. Customers who can leave any month often do. Customers locked in for two years almost never do.

## The question

Which telecom customers are about to leave? Why are they leaving? And can a model flag them early enough for a save offer to matter?

## The data

We used the **IBM Telco Customer Churn** sample data. It has 7,043 customers and 21 fields. The fields cover who the customer is, their services, their contract, their billing, how long they have stayed, and whether they left. It comes from IBM's public GitHub page: https://github.com/IBM/telco-customer-churn-on-icp4d.

You do not need a login. This is a sample data set that many people use. So treat the findings as a lesson in how churn works. Do not treat them as one real carrier's numbers today.

## What we did

First, we looked around the data. We checked how many customers leave by contract type. We checked by internet service. We checked by how long they had stayed.

Then we built two models. We split the data 75/25. The test set had 1,761 customers. We filled in missing values with the middle value. We scaled the numbers. And we turned categories into yes or no columns. All of that sat inside one pipeline, so the steps stay in the right order.

- **Logistic regression.** We gave extra weight to the smaller group, the leavers. This model is easy to explain, because each fact gets a clear weight.
- **Random forest.** We also gave extra weight to the leavers. This model can catch facts that work together in tricky ways.

We scored them with ROC-AUC, PR-AUC, and F1 at a 0.5 cut-off. Plain accuracy would be a bad score here. A model that says "nobody leaves" would be 73.5% "accurate". And it would be useless.

## What we found

In total, **26.5%** of customers left.

**Contract is destiny.** Month to month customers left at **42.7%**. One year customers left at **11.3%**. Two year customers left at **2.8%**.

Fiber-optic customers left at **41.9%**. DSL customers left at 19.0%. Customers with no internet left at 7.4%. So the best product has the least happy customers. Or maybe they care more about price. Or rivals chase them harder. We cannot tell which from this data alone.

The middle stay time was **10 months** for leavers. It was **38 months** for stayers. So leaving is mostly an early problem.

Here are the model scores on the test set. Logistic regression scored **ROC-AUC 0.846, PR-AUC 0.636, and F1 0.627**. Random forest scored **ROC-AUC 0.841, PR-AUC 0.640, and F1 0.613**. They are basically tied. So the easy to explain model wins, because you can explain it.

At the 0.5 cut-off, logistic regression caught 371 of 467 leavers. That is 79% recall. The cost was 345 false alarms.

The strongest signs of leaving were fiber-optic service, a month to month contract, streaming add-ons, and paying by electronic check. The strongest signs of staying were a long stay time and a two year contract. One warning: the TotalCharges weight is tangled up with stay time and monthly charges. So do not read it on its own.

![Churn by contract and ROC](outputs/churn_contract_and_roc.png)
![Tenure by churn](outputs/tenure_by_churn.png)

## What this means

The business lesson matters more than the choice of model.

Leaving piles up in three places. It piles up where switching is free, which means month to month contracts. It piles up early, in the first year. And it piles up in the flagship fiber product. That pattern fits a simple story. A cheap starter price ends. Then rivals try to steal high value homes. That is a likely story, not a proven one.

So aim save offers at one group. Aim at month to month fiber customers in months 6 to 12. Reach them before they shop around. That is the group where 4 in 10 leave.

The model's job is to rank risk. Then offers go to the right homes. It catches about 79% of leavers at the 0.5 cut-off. But you should pick the cut-off by cost. Compare the cost of the offer with the value of keeping the customer. Do not pick it by F1 alone.

## What this project cannot prove

This is sample data, and we do not know how old it is. It has no dates. So we cannot truly test "predict next month". We also have no price change data and no rival data.

The leave label is a snapshot. It is not a risk that changes over time. A survival model would use stay time better.

We cannot claim cause here. Fiber may attract people who like to switch. It may not make people unhappy.

## Main lessons

1. Contract structure beats who the customer is. The gap from 42.7% to 2.8% is the story.
2. Logistic regression matched the random forest. Pick the model you can explain to the team that saves customers.
3. Act early. The middle leaver leaves at month 10.

## How to run it

```bash
pip install -r ../requirements.txt
python analysis.py   # downloads data, writes outputs/metrics.json + charts
```
