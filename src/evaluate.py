"""Tuning and scoring. Every model sees exactly the same folds."""
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, f1_score, fbeta_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import ParameterGrid, RandomizedSearchCV

from .config import N_JOBS, SEED
from .data import folds

OUTREACH_SHARE = 0.30  # share of members flagged when comparing models
TUNING_SEED = SEED + 1  # tuning folds differ from the folds used for reporting


def tune(pipe, space, X, y, y_clf, scoring, n_iter=16):
    """Random search (full grid when it is small) with 5-fold CV."""
    if not space:
        return clone(pipe), {}
    try:
        n_iter = min(n_iter, len(ParameterGrid(space)))
    except TypeError:
        pass  # a continuous distribution has no grid size
    search = RandomizedSearchCV(pipe, space, n_iter=n_iter, scoring=scoring,
                                cv=folds(y_clf, TUNING_SEED), n_jobs=N_JOBS,
                                random_state=SEED, refit=False)
    search.fit(X, y)
    return clone(pipe).set_params(**search.best_params_), search.best_params_


def regression_metrics(y, pred):
    return {"RMSE": mean_squared_error(y, pred) ** 0.5,
            "MAE": mean_absolute_error(y, pred), "R2": r2_score(y, pred)}


def classification_metrics(y, prob, threshold):
    flag = prob >= threshold
    return {"Accuracy": accuracy_score(y, flag),
            "Precision": precision_score(y, flag, zero_division=0),
            "Recall": recall_score(y, flag), "F1": f1_score(y, flag),
            "ROC_AUC": roc_auc_score(y, prob)}


def _fit_fold(pipe, X, y, train, valid, classify):
    model = clone(pipe).fit(X.iloc[train], y.iloc[train])
    if classify:
        return model.predict_proba(X.iloc[valid])[:, 1]
    return model.predict(X.iloc[valid])


def cross_validate(pipe, X, y, y_clf, classify):
    """Return out-of-fold predictions and the metrics of each fold.

    Metrics that need a cut-off flag the riskiest 30% of each scoring fold. Every
    model then gets the same number of outreach calls, and models whose scores
    are not true probabilities (AdaBoost) are compared fairly.
    """
    splits = folds(y_clf)
    preds = Parallel(n_jobs=N_JOBS)(  # same size as tuning: resizing the pool can crash on Windows
        delayed(_fit_fold)(pipe, X, y, tr, va, classify) for tr, va in splits)
    oof = np.empty(len(y))
    for (_, va), p in zip(splits, preds):
        oof[va] = p
    return oof, fold_metrics(oof, y, y_clf, classify)


def fold_metrics(oof, y, y_clf, classify):
    rows = []
    for _, va in folds(y_clf):
        if classify:
            cut = np.quantile(oof[va], 1 - OUTREACH_SHARE)
            rows.append(classification_metrics(y.iloc[va], oof[va], cut))
        else:
            rows.append(regression_metrics(y.iloc[va], oof[va]))
    return rows


def summarise(rows):
    """Fold metrics -> {metric: mean, metric_std: std}."""
    out = {}
    for key in rows[0]:
        values = [r[key] for r in rows]
        out[key], out[f"{key}_std"] = np.mean(values), np.std(values)
    return out


def choose_threshold(y, prob, beta=2):
    """Cut-off with the best F2: a missed admission costs more than a phone call."""
    grid = np.round(np.arange(0.04, 0.41, 0.005), 3)
    scores = [fbeta_score(y, prob >= t, beta=beta, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))]), grid, scores


def leaderboard_score(r2, auc):
    return 50 * max(r2, 0) + 50 * max(2 * auc - 1, 0)


def quiet():
    warnings.filterwarnings("ignore", message="Found unknown categories")
