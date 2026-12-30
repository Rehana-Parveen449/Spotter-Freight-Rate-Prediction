# Spotter Freight Rate Prediction

## Objective
Predicting   the posted freight rate for truckloads and estimate daily rates for a fixed shipment throughout December 2025.

## Approach:
- Inspected and cleaned 48,000 historical records.
- Treated invalid negative weights as missing and used median imputation.
- Used a chronological split: January–August for training and September–October for testing.
- Selected pickup, delivery, distance, equipment, weight and date as features available across both prediction tasks.
- Extracted day of the week and one-hot encoded categorical features.
- Compared Linear Regression, Random Forest and HistGradientBoosting against a median baseline.

## Historical holdout results:

| Model                  | MAE ($) | RMSE ($)|
|
| Median baseline        | 1148.92 | —      |
| Linear Regression      | 141.81  | 637.47 |
| Random Forest | 162.08 | 691.00  |
| HistGradientBoosting   | 132.76  | 635.87 |

HistGradientBoosting was selected for the shared-feature model. The final model was refitted on all historical data before generating predictions.

## How to run:
Install the dependencies from the repository root:

```bash
pip install -r requirements.txt
```

Place the original assessment datasets in `data/` and the supplied `score.py` in the repository root. Keep a backup of the original December input because the script writes predictions to that file.

```bash
python freight_rate_prediction.py
python score.py --predictions validation_predictions.csv --december-predictions data/december-chart-inputs.csv
```

## Outputs
- [Validation predictions](../validation_predictions.csv): 12,000 load IDs and predicted rates.
- [December predictions](../data/december-chart-inputs.csv): 31 daily predictions.
- [December forecast chart](../scorer_results/candidate_december.png)

Both prediction files passed the provided scorer's validation checks. 

## Limitations
Rare, unusually high freight rates resulted in large prediction errors. The December forecast captures weekly patterns, but does not model specific holiday effects or changing market conditions.