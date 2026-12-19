# CareCost: claim amount and hospitalisation risk

Team 14, C-DAC PGCP-BDA ML Case Study Hackathon (PS2).

CareCost is a health insurer that prices policies by hand. These models predict each member's yearly claim and the chance that they will be hospitalised, so actuaries can price fairly and wellness teams can call the people most at risk.

## Results

<!-- final:start -->
- Claim model: **Lasso (log)**, CV R² 0.690
- Hospitalisation model: **Logistic regression**, CV ROC-AUC 0.746
- Leaderboard formula on CV results: **59.2** (baseline 50.0, target 57.8)
- Threshold 0.110: recall 0.716, precision 0.227, 38% of members flagged
<!-- final:end -->

Cross-validated scores use the same five folds for every model. `results/submission.csv` holds the predictions for the 1,500 test members.

## Run it

```
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux or Mac: source .venv/bin/activate
pip install -r requirements.txt
python train.py                   # rebuilds every number, figure, model and table below
streamlit run app/app.py          # prediction app
pytest                            # leakage, fold and submission checks
```

`train.py` takes about 10 minutes on a 16-thread laptop. The seeds are fixed. We used Python 3.12.

| Step | Notebook |
|---|---|
| 1. EDA and data quality | [01_eda.ipynb](notebooks/01_eda.ipynb) |
| 2. Features and pipeline | [02_features_pipeline.ipynb](notebooks/02_features_pipeline.ipynb) |
| 3. Regression family | [03_regression_family.ipynb](notebooks/03_regression_family.ipynb) |
| 4. Tree, bagging, random forest | [04_trees_bagging_rf.ipynb](notebooks/04_trees_bagging_rf.ipynb) |
| 5. AdaBoost and XGBoost | [05_boosting.ipynb](notebooks/05_boosting.ipynb) |
| 6. Neural network | [06_ann.ipynb](notebooks/06_ann.ipynb) |
| 7. Evaluation and selection | [07_evaluation.ipynb](notebooks/07_evaluation.ipynb) |
| Final | [MODEL_CARD.md](MODEL_CARD.md), [app/app.py](app/app.py), [slides](pitch/CareCost_pitch.pdf) |

## Step 1: EDA and data quality

The training file has 4,000 members and no duplicate rows. BMI is the only column with gaps: 175 in train and 66 in test. Seven members have a BMI under 12, which is not plausible for a living adult, so the pipeline treats those values as missing. The large claims are real costs and stay in.

1. **Claims are very skewed.** The mean is Rs 78.0 thousand, the median is 55.3 and the largest is 1,775.9. Skew falls from 6.2 to 0.6 after taking logs, so we model the log of the claim.
2. **Smoking and obesity multiply each other.** Obese smokers average Rs 321.4 thousand. Smokers who are not obese average 87.3, obese non-smokers 85.0, and members who are neither average 61.5. The model needs a smoker × obese feature.
3. **One percent of members make 8.8% of the claims.** CareCost should hold a reserve for rare large claims, because no model here can name all of them in advance.
4. **Hospitalisation is rare, at 12.0%.** Saying "no" for everyone would be 88% accurate and find nobody. We judge by ROC-AUC, recall and precision.
5. **Chronic conditions raise both targets.** Mean claims go from Rs 59.3 thousand with none to 170.7 with two or more. These members are a sensible first group for wellness calls.
6. **Members who exercise are hospitalised less.** The rate is 18.3% for those who never exercise and 7.4% for those who exercise six or seven days a week. This is a correlation: healthier people may simply exercise more.
7. **Age matters and income does not.** Age has a 0.65 correlation with the log claim. Income has -0.01 with the claim.

![Target skew](results/figures/target_skew.png)
![Smoking and BMI](results/figures/smoker_bmi.png)

## Step 2: Features and leak-free pipeline

Every model is one sklearn `Pipeline`: `FeatureBuilder`, then a `ColumnTransformer` (median imputation, scaling, one-hot encoding), then the model. See [src/features.py](src/features.py).

New features: BMI bands, age bands, an obese flag, smoker × obese, a missing-BMI flag and log income. With the same Ridge model on the log claim, they lift R² from 0.498 to 0.690. For logistic regression, AUC goes from 0.733 to 0.746 (notebook 02).

How we keep leakage out:

- `FeatureBuilder` works one row at a time and learns nothing from the data.
- The imputer, scaler and encoder are fitted again on the training rows of each fold.
- `id` and both targets are removed before the pipeline. Neither target is used to predict the other, because `test.csv` has neither.
- Tuning uses different folds (seed 43) from the reported scores (seed 42). Both sets come from the same 4,000 rows, so the scores may still be slightly optimistic.
- Early stopping uses 20% of the training rows, never the fold being scored.

`tests/test_pipeline.py` checks these points.

## Step 3: Regression family

We trained linear, polynomial, Ridge, Lasso and Elastic Net models on the raw claim and on its log. The log target won every time. Plain linear regression goes from R² 0.553 on raw claims to 0.690 on the log. Health costs multiply: smoking adds a percentage to the claim, so its cost in rupees is larger for an older or sicker member.

Log predictions are turned back into rupees and multiplied by one correction factor learnt on the training rows. Without it, the average prediction would be too low.

From the Elastic Net coefficients ([results/coefficients.csv](results/coefficients.csv)), age is the strongest driver. Gold policies, chronic conditions and smoker × obese come next. More exercise days and higher deductibles go with lower claims.

Logistic regression on `hospitalised` reaches ROC-AUC 0.746, the best of any model.

## Step 4: Decision tree, bagging and random forest

We tuned depth and leaf size for the decision tree, and leaf size and feature share for the other two, for both targets. The best claim tree has depth 6 and the best hospitalisation tree has depth 4. A single tree is the weakest model for both targets. Averaging many trees helps, but they still approximate a smooth age effect with steps.

Out-of-bag scores, from the rows each tree did not see. Bagging was tuned to the log target and the forest to the raw one, so their claim R² values are on different scales and cannot be compared:

<!-- oob:start -->
| Model | Claim OOB R² (target used) | Hospitalised OOB ROC-AUC |
|---|---|---|
| Bagging | 0.718 (log) | 0.729 |
| Random forest | 0.604 (raw) | 0.728 |
<!-- oob:end -->

![Claim tree](results/figures/tree_claim.png)
![Hospitalisation tree](results/figures/tree_hospitalised.png)
![Random forest importance: claim](results/figures/rf_importance_claim.png)
![Random forest importance: hospitalised](results/figures/rf_importance_hospitalised.png)

## Step 5: AdaBoost and XGBoost

Random search with five-fold CV chose the settings for both targets, saved in [results/best_params.json](results/best_params.json). XGBoost picked shallow trees: depth 2 for claims and depth 1 for hospitalisation. That fits what the linear models show, since most effects simply add up on the log scale. XGBoost is the best tree model for both targets, at R² 0.669 and ROC-AUC 0.737.

Early stopping chose the number of trees, and the network's epochs in step 6:

<!-- stops:start -->
| Stopped at | Claim | Hospitalised |
|---|---|---|
| XGBoost trees | 422 | 322 |
| ANN epochs | 50 | 450 |
<!-- stops:end -->

![XGBoost early stopping](results/figures/xgboost_early_stopping.png)

## Step 6: Neural network

A multilayer perceptron for each target, with scaled inputs and early stopping. The claim network has layers of 32 and 16 units, and the hospitalisation network has one layer of 8. Both beat every tree model: R² 0.678 against 0.669 for XGBoost, and ROC-AUC 0.746 against 0.737. Neither beats the linear models, which have far fewer parameters and are easier to explain.

sklearn's built-in early stopping watches accuracy, which barely moves when 88% of members are in one class. Ours watches log loss ([src/estimators.py](src/estimators.py)).

![ANN learning curves](results/figures/ann_learning_curves.png)

## Step 7: Evaluation and model selection

Five-fold mean ± standard deviation. RMSE and MAE are in Rs thousand.

**Claim amount**

<!-- claim-table:start -->
| Model | RMSE | MAE | R² |
|---|---|---|---|
| Lasso (log) | 49.1 ± 9.1 | 21.8 ± 1.3 | 0.690 ± 0.088 |
| Elastic Net (log) | 49.1 ± 9.1 | 21.8 ± 1.3 | 0.690 ± 0.088 |
| Ridge (log) | 49.1 ± 9.1 | 21.8 ± 1.3 | 0.690 ± 0.088 |
| Linear (log) | 49.1 ± 9.1 | 21.8 ± 1.3 | 0.690 ± 0.088 |
| Blend | 49.6 ± 9.8 | 21.9 ± 1.3 | 0.686 ± 0.086 |
| ANN (MLP) | 50.2 ± 9.4 | 22.3 ± 1.2 | 0.678 ± 0.084 |
| Polynomial (deg 2) (log) | 50.5 ± 8.7 | 22.2 ± 1.3 | 0.673 ± 0.085 |
| XGBoost | 51.1 ± 10.5 | 22.3 ± 1.5 | 0.669 ± 0.084 |
| Lasso (raw) | 52.1 ± 9.7 | 23.8 ± 1.5 | 0.653 ± 0.088 |
| Elastic Net (raw) | 52.3 ± 9.7 | 24.3 ± 1.5 | 0.651 ± 0.089 |
| Ridge (raw) | 52.4 ± 9.7 | 24.6 ± 1.5 | 0.649 ± 0.089 |
| Polynomial (deg 2) (raw) | 52.5 ± 9.6 | 24.9 ± 1.4 | 0.647 ± 0.090 |
| Random forest | 55.2 ± 9.4 | 24.8 ± 1.8 | 0.612 ± 0.084 |
| Bagging | 55.8 ± 9.7 | 24.6 ± 1.8 | 0.603 ± 0.087 |
| AdaBoost | 56.3 ± 8.9 | 24.4 ± 1.4 | 0.598 ± 0.067 |
| Linear (raw) | 59.5 ± 10.5 | 28.7 ± 1.1 | 0.553 ± 0.078 |
| Decision tree | 61.7 ± 10.1 | 28.4 ± 2.1 | 0.519 ± 0.068 |
<!-- claim-table:end -->

**Hospitalised.** Accuracy, precision, recall and F1 are measured with the riskiest 30% of members flagged, so each model gets the same number of calls. The decision tree gives many members the same score, so its cut-off flags more than 30%.

<!-- hosp-table:start -->
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic regression | 0.731 ± 0.010 | 0.251 ± 0.016 | 0.628 ± 0.041 | 0.359 ± 0.023 | 0.746 ± 0.029 |
| ANN (MLP) | 0.730 ± 0.007 | 0.250 ± 0.011 | 0.626 ± 0.029 | 0.357 ± 0.016 | 0.746 ± 0.029 |
| Blend | 0.728 ± 0.013 | 0.247 ± 0.021 | 0.618 ± 0.053 | 0.353 ± 0.031 | 0.745 ± 0.029 |
| XGBoost | 0.726 ± 0.012 | 0.243 ± 0.020 | 0.610 ± 0.051 | 0.348 ± 0.029 | 0.737 ± 0.029 |
| AdaBoost | 0.724 ± 0.011 | 0.239 ± 0.018 | 0.599 ± 0.044 | 0.342 ± 0.026 | 0.736 ± 0.031 |
| Random forest | 0.727 ± 0.012 | 0.244 ± 0.020 | 0.612 ± 0.050 | 0.349 ± 0.029 | 0.734 ± 0.027 |
| Bagging | 0.728 ± 0.010 | 0.247 ± 0.017 | 0.618 ± 0.042 | 0.353 ± 0.024 | 0.731 ± 0.027 |
| Decision tree | 0.651 ± 0.071 | 0.206 ± 0.036 | 0.641 ± 0.053 | 0.310 ± 0.041 | 0.692 ± 0.031 |
<!-- hosp-table:end -->

**Final models.** We chose log-target Lasso for claims and logistic regression for hospitalisation. The top four claim models differ by less than 0.001 in R², far less than the 0.088 spread between folds, so this is close to a tie. Lasso is also simple and explainable. The ANN ties with logistic regression on AUC, and a blend of three models did not help either target.

**Threshold.** We flag members whose risk is 11% or more. That cut-off has the best F2 score on out-of-fold predictions, and F2 counts recall more than precision because a missed admission costs more than a phone call. It finds 72% of the members who were hospitalised and flags 38% of everyone. About 1 in 4 flagged members is actually hospitalised (precision 0.227), so a flag should lead to a wellness call and never to a refusal.

![ROC](results/figures/roc.png)
![Confusion matrix](results/figures/confusion_matrix.png)
![Threshold](results/figures/threshold.png)
![Residuals](results/figures/residuals.png)

### Explainability

Shuffling one column at a time on held-out members shows what each model relies on. Claims depend most on smoking, BMI, age and chronic conditions. Hospitalisation depends on chronic conditions, exercise, smoking and age.

![Claim importance](results/figures/importance_claim.png)
![Hospitalisation importance](results/figures/importance_hospitalised.png)

### Where the models are wrong

- A small number of members with modest predictions had very large claims, shown as the points far above the line in the residual plot. Nothing in the columns explains them.
- The average error is Rs 89 thousand for obese smokers and 17 for members who are neither. Their average predicted claim is still close to the actual one (324.6 against 321.4).
- The hospitalisation model finds 90% of admissions at ages 51-65 but only 37% at ages 18-35. Younger members need another route into the wellness programme.

Full table: [results/group_errors.csv](results/group_errors.csv).

## Stretch goal: premium suggestion

Premium = predicted claim × (1 + running costs + margin). The defaults, 15% and 10%, are our assumptions, and the app lets you change them.

For the demo member (age 52, smoker, BMI 33, two chronic conditions; the other details are in [src/premium.py](src/premium.py)):

| | Predicted claim | Hospitalisation risk | Suggested premium |
|---|---|---|---|
| As entered | Rs 7.17 lakh | 69% | Rs 8.96 lakh |
| Similar non-smoker | Rs 1.91 lakh | 32% | Rs 2.38 lakh |

The second row describes a similar person who does not smoke. The model has no data on people who quit, so it cannot say how fast one member's costs would fall.

## Team 14

Yuvraj Bidarkote ([Yuvi-007](https://github.com/Yuvi-007)), Atharv Jadhav ([Atharvj104](https://github.com/Atharvj104)), Surabhi Pilane ([surabhi1416](https://github.com/surabhi1416)), Rohit Salunkhe ([Rohit3316](https://github.com/Rohit3316)), Vaishnavi Gade ([vaishnavig90](https://github.com/vaishnavig90))
