"""Every model family for both targets, with the settings each search tries."""
from scipy.stats import loguniform
from sklearn.ensemble import (AdaBoostClassifier, AdaBoostRegressor, BaggingClassifier,
                              BaggingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import (ElasticNet, Lasso, LinearRegression, LogisticRegression,
                                  Ridge)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .config import SEED
from .estimators import (ClaimRegressor, MLPClassifierES, MLPRegressorES, XGBClassifierES,
                         XGBRegressorES)
from .features import make_pipeline

R = "model__regressor__"
C = "model__"
DEGREE = "prep__columns__num__poly__degree"


def _claim(model, degree=1, log=True):
    return make_pipeline(ClaimRegressor(model, log=log), degree)


def regression_family(log):
    """The five linear models, for the raw (log=False) or log target."""
    scale = 1 if log else 60  # raw claims are ~60x larger, so penalties are too
    return {
        "Linear": (_claim(LinearRegression(), log=log), None),
        "Polynomial (deg 2)": (_claim(LinearRegression(), 2, log), None),
        "Ridge": (_claim(Ridge(), log=log),
                  {R + "alpha": [0.1, 1, 10, 50, 200, 1000], DEGREE: [1, 2]}),
        "Lasso": (_claim(Lasso(max_iter=20_000), log=log),
                  {R + "alpha": [a * scale for a in (0.0003, 0.001, 0.003, 0.01)],
                   DEGREE: [1, 2]}),
        "Elastic Net": (_claim(ElasticNet(max_iter=20_000), log=log),
                        {R + "alpha": [a * scale for a in (0.0005, 0.002, 0.006, 0.02)],
                         R + "l1_ratio": [0.2, 0.5, 0.8], DEGREE: [1, 2]}),
    }


def regressors():
    """name -> (pipeline, search space). Trees also choose raw or log target."""
    log = {"model__log": [True, False]}
    models = {f"{k} (log)": v for k, v in regression_family(True).items()}
    models |= {f"{k} (raw)": v for k, v in regression_family(False).items()}
    models |= {
        "Decision tree": (
            _claim(DecisionTreeRegressor(random_state=SEED)),
            {R + "max_depth": [3, 4, 5, 6, 8, 10], R + "min_samples_leaf": [10, 25, 50]} | log),
        "Bagging": (
            _claim(BaggingRegressor(DecisionTreeRegressor(), n_estimators=300,
                                    oob_score=True, random_state=SEED)),
            {R + "estimator__min_samples_leaf": [3, 8, 20], R + "max_features": [0.6, 1.0]} | log),
        "Random forest": (
            _claim(RandomForestRegressor(n_estimators=400, oob_score=True, random_state=SEED)),
            {R + "min_samples_leaf": [3, 5, 10, 20], R + "max_features": [0.3, 0.5, 0.8]} | log),
        "AdaBoost": (
            _claim(AdaBoostRegressor(DecisionTreeRegressor(), random_state=SEED)),
            {R + "estimator__max_depth": [3, 5, 7], R + "n_estimators": [50, 150, 300],
             R + "learning_rate": [0.03, 0.1, 0.3]} | log),
        "XGBoost": (
            _claim(XGBRegressorES()),
            {R + "max_depth": [2, 3, 4, 5], R + "learning_rate": [0.02, 0.05, 0.1],
             R + "min_child_weight": [1, 5, 20], R + "subsample": [0.6, 0.8],
             R + "colsample_bytree": [0.5, 0.8], R + "reg_lambda": [1, 5, 20]} | log),
        "ANN (MLP)": (
            _claim(MLPRegressorES()),
            {R + "hidden": [(16,), (32, 16), (64, 32)], R + "alpha": loguniform(1e-3, 3),
             R + "learning_rate": [5e-4, 1e-3, 3e-3]}),
    }
    return models


def classifiers():
    return {
        "Logistic regression": (
            make_pipeline(LogisticRegression(max_iter=5000)),
            {C + "C": [0.003, 0.01, 0.03, 0.1, 0.3, 1], DEGREE: [1, 2]}),
        "Decision tree": (
            make_pipeline(DecisionTreeClassifier(random_state=SEED)),
            {C + "max_depth": [2, 3, 4, 5, 6, 8], C + "min_samples_leaf": [10, 25, 50, 100]}),
        "Bagging": (
            make_pipeline(BaggingClassifier(DecisionTreeClassifier(), n_estimators=300,
                                            oob_score=True, random_state=SEED)),
            {C + "estimator__min_samples_leaf": [10, 25, 50], C + "max_features": [0.5, 1.0],
             C + "max_samples": [0.5, 1.0]}),
        "Random forest": (
            make_pipeline(RandomForestClassifier(n_estimators=400, oob_score=True,
                                                 random_state=SEED)),
            {C + "min_samples_leaf": [5, 10, 20, 40], C + "max_features": [0.1, 0.3, 0.5]}),
        "AdaBoost": (
            make_pipeline(AdaBoostClassifier(DecisionTreeClassifier(), random_state=SEED)),
            {C + "estimator__max_depth": [1, 2], C + "n_estimators": [50, 150, 300],
             C + "learning_rate": [0.03, 0.1, 0.3]}),
        "XGBoost": (
            make_pipeline(XGBClassifierES()),
            {C + "max_depth": [1, 2, 3, 4], C + "learning_rate": [0.02, 0.05, 0.1],
             C + "min_child_weight": [1, 5, 20], C + "subsample": [0.6, 0.8],
             C + "colsample_bytree": [0.5, 0.8], C + "reg_lambda": [1, 5, 20]}),
        "ANN (MLP)": (
            make_pipeline(MLPClassifierES()),
            {C + "hidden": [(8,), (16,), (32, 16)], C + "alpha": loguniform(1e-2, 10),
             C + "learning_rate": [5e-4, 1e-3, 3e-3]}),
    }
