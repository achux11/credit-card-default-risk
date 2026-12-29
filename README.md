# Credit Card Default Risk Model

Predicts which credit card customers will default next month, then scores every customer into risk bands for reporting (Power BI-ready output).

**Data:** UCI "Default of Credit Card Clients" — 30,000 cardholders, 22.1% default rate ([Kaggle](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset)). Save as `UCI_Credit_Card.csv`.

## Approach
- Behavioral features: credit utilization (latest and 6-month average), payment ratio, months delinquent, max delinquency, bill trend
- Stratified 70 / 15 / 15 train / validation / test split
- XGBoost with early stopping on validation (AUCPR)
- Decision threshold chosen on **validation only** (max F1); test set evaluated once

## Results (locked test set, 4,500 customers)
| Metric | Value |
|---|---|
| ROC-AUC | **0.783** |
| AUCPR | 0.558 |
| F1 | 0.538 |
| Threshold (validation-chosen) | 0.28 |
| Confusion matrix [[TN FP],[FN TP]] | [[2985 519],[438 558]] |

## Calibration
Ranking customers well (ROC-AUC) is not the same as predicting the right default *rate*. The script also checks whether predicted probabilities match observed default rates on the test set:
- **Brier score** vs. a base-rate model (always predict the training default rate)
- **Expected calibration error** over 10 quantile bins
- Mean predicted vs. observed default rate, and a calibration curve (`outputs/calibration_curve.png`)

## Which cutoff, and where does the model fail? (`evaluate_groups.py`)

Same data, features, split and model (seed 42), evaluated once on the locked test set (4,500 customers, 996 defaulters, ROC-AUC 0.783).

**1. Cutoff set by the cost of mistakes, not F1.** Max-F1 treats a missed defaulter and a false alarm as equally bad. A lender usually loses far more on a missed defaulter, so the cutoff is chosen on **validation** to minimize *5 x missed defaulters + false alarms*. The 5:1 ratio is an assumption; change it with `--cost-ratio`.

| Cutoff (chosen on validation) | Defaulters caught | Precision | False alarms | Total cost (5:1) |
|---|---|---|---|---|
| Max-F1, 0.27 | 566 / 996 (56.8%) | 50.9% | 545 (15.6%) | 2,695 |
| **Cost-based, 0.15** | **792 / 996 (79.5%)** | 35.5% | 1,442 (41.2%) | **2,462 (-8.6%)** |

The cost-based cutoff catches 226 more defaulters for 897 more false alarms, which is worth it only if a missed defaulter really costs about 5x a false alarm. That is a business decision, so the ratio is a parameter.

**2. Performance by group** (test set, cost-based cutoff, ROC-AUC with a 1,000-sample bootstrap 95% CI). A group is flagged when its whole interval sits below the overall 0.783.

| Group | Customers | Default rate | ROC-AUC (95% CI) | Defaulters caught | False-alarm rate |
|---|---|---|---|---|---|
| **Credit limit, lowest 25%** | 1,267 | 29.5% | **0.746 (0.714-0.777)** | 91.2% | **74.2%** |
| **Sex: male** | 1,766 | 25.4% | **0.754 (0.728-0.781)** | 77.0% | 44.0% |
| Sex: female | 2,734 | 20.0% | 0.803 (0.782-0.822) | 81.6% | 39.4% |
| Credit limit, highest 25% | 1,106 | 17.0% | 0.770 (0.732-0.809) | 61.7% | 23.2% |
| Age 21-29 / 30-39 / 40-49 / 50+ | 1,414 / 1,700 / 975 / 411 | 22-29% | 0.795 / 0.781 / 0.772 / 0.769 | 77-83% | 38-46% |
| Education: graduate / university / high school | 1,580 / 2,086 / 766 | 20-26% | 0.779 / 0.793 / 0.744 | 74-83% | 37-50% |

Full table: `outputs/performance_by_group.csv`.

**What this means:**
- **The model is weakest for the lowest credit limits.** Its AUC is lower there, and at one cutoff 3 in 4 good customers in that group get flagged. A separate cutoff or extra features for thin-credit customers would be the next thing to test.
- **Accuracy is lower for men than women** (0.754 vs. 0.803). Sex is used as a model input here. In a real lending model it would need to be removed and the model re-checked for disparate impact, since fair-lending rules restrict its use.
- **Age groups and most education groups stay within noise of the overall AUC.**
- **The data has no dates,** so performance over time can't be tested. In production the same table would be tracked by month.

*Note: on a newer XGBoost version the max-F1 cutoff comes out at 0.27 (566 caught) instead of 0.28 (558 caught) in the results table above; ROC-AUC is 0.783 either way.*

**Interpretable alternative on the same data:** [credit-risk-scorecard](https://github.com/achux11/credit-risk-scorecard) (logistic regression with WoE/IV, 3 variables flagged for leakage review).

## Run
```bash
pip install pandas scikit-learn xgboost matplotlib kagglehub
python credit_card_default_project.py
python evaluate_groups.py          # cost-based cutoff + performance by group
```
Outputs `outputs/metrics.txt` (including calibration), ROC, confusion-matrix and calibration plots, and `scored_customers.csv` (risk band per customer).
