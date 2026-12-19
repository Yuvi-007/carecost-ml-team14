# Model card: CareCost

## Models

| | Claim amount | Hospitalisation risk |
|---|---|---|
| Output | Yearly claim in Rs thousand | Probability of hospitalisation in the year |
| Model | Lasso on the log claim, corrected back to rupees | Logistic regression (C = 0.01) |
| File | `models/claim_model.joblib` | `models/hospitalised_model.joblib` |

Each file holds the full pipeline, including imputation, encoding and scaling. `python train.py` rebuilds both.

## Intended use

- Give actuaries a starting point for pricing.
- Help wellness teams decide whom to call first.

Do not use these models to refuse cover, to make a medical decision, or to set a final price without an actuary.

## Data

The hackathon's `train.csv`: 4,000 members, 15 input columns and two targets. 12.0% were hospitalised. BMI is missing for 175 members, and seven values under 12 are treated as missing. We do not know how the members were sampled or which year they cover.

## Metrics

Five-fold cross-validation, mean ± standard deviation:

| Claim amount | |
|---|---|
| R² | 0.690 ± 0.088 |
| RMSE | Rs 49.1 ± 9.1 thousand |
| MAE | Rs 21.8 ± 1.3 thousand |

| Hospitalisation | |
|---|---|
| ROC-AUC | 0.746 ± 0.029 |
| Recall at the 11% cut-off | 0.716 |
| Precision at the 11% cut-off | 0.227 |
| Members flagged | 38% |

The three cut-off figures pool the out-of-fold predictions. The cut-off was chosen on the same predictions, so expect slightly lower results on new members.

## Fairness

Out-of-fold results at the 11% cut-off:

| Group | Actual claim | Predicted claim | Hospitalised | Flagged | Recall |
|---|---|---|---|---|---|
| Women | 78.8 | 77.7 | 11.2% | 36.0% | 0.70 |
| Men | 77.3 | 78.4 | 12.7% | 39.6% | 0.73 |
| Age 18-35 | 41.4 | 41.5 | 7.3% | 15.5% | 0.37 |
| Age 36-50 | 75.8 | 74.3 | 10.2% | 35.2% | 0.67 |
| Age 51-65 | 127.7 | 129.2 | 19.8% | 69.5% | 0.90 |

Claims are in Rs thousand. Average predictions are close to actual claims for both sexes and all three age groups. Recall is not even: the model misses most admissions among members aged 18-35. Recall across regions runs from 0.61 (West) to 0.80 (East).

Sex, age and region are inputs. Before real use, CareCost should check which of them the law allows in pricing.

## Limits

- Rare, very large claims are often underestimated: of the 12 above Rs 7.2 lakh, 9 were predicted too low out of fold, and the median prediction was 70% of the actual claim. Keep a reserve for them.
- R² moves a lot between folds because a few large claims dominate it.
- The data covers ages 18 to 65. Predictions outside that range are guesses.
- The effects are correlations. The non-smoker comparison in the app does not show what happens when someone quits.
- Predictions will age as treatment costs rise. Retrain at least yearly and check calibration by group.

## Premium formula

Premium = predicted claim × (1 + 15% running costs + 10% margin). Both percentages are our assumptions.
