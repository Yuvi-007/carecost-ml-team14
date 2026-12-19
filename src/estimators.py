"""Small sklearn-compatible wrappers: log target, and real early stopping."""
import copy

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from xgboost import XGBClassifier, XGBRegressor


class ClaimRegressor(RegressorMixin, BaseEstimator):
    """Fit on raw or log claims and always predict in thousand rupees.

    exp(mean of logs) underestimates the mean, so log predictions are multiplied
    by one correction factor learnt on the training rows (a smearing estimate).
    """

    def __init__(self, regressor, log=True):
        self.regressor = regressor
        self.log = log

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        self.regressor_ = clone(self.regressor).fit(X, np.log(y) if self.log else y)
        self.smear_ = 1.0
        if self.log:
            self.smear_ = y.sum() / np.exp(self.regressor_.predict(X)).sum()
        return self

    def predict(self, X):
        pred = self.regressor_.predict(X)
        return np.exp(pred) * self.smear_ if self.log else pred


class _XGBEarlyStop(BaseEstimator):
    """Find the number of trees on a held-back slice, then refit on all rows.

    The slice comes out of the rows passed to .fit, so the scoring fold of any
    outer cross-validation is never seen.
    """

    def __init__(self, learning_rate=0.05, max_depth=3, min_child_weight=5,
                 subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                 max_rounds=1500, patience=50, random_state=42):
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.max_rounds = max_rounds
        self.patience = patience
        self.random_state = random_state

    def _params(self):
        skip = ("max_rounds", "patience")
        return {k: v for k, v in self.get_params().items() if k not in skip} | {"n_jobs": 1}

    def fit(self, X, y):
        y = np.asarray(y)
        X_fit, X_stop, y_fit, y_stop = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state,
            stratify=y if self._classifier else None)
        probe = self._model(n_estimators=self.max_rounds, eval_metric=self._metric,
                            early_stopping_rounds=self.patience, **self._params())
        probe.fit(X_fit, y_fit, eval_set=[(X_fit, y_fit), (X_stop, y_stop)], verbose=False)
        self.best_rounds_ = probe.best_iteration + 1
        history = probe.evals_result()
        self.train_curve_ = history["validation_0"][self._metric]
        self.stop_curve_ = history["validation_1"][self._metric]
        self.model_ = self._model(n_estimators=self.best_rounds_, **self._params()).fit(X, y)
        self.feature_importances_ = self.model_.feature_importances_
        if self._classifier:
            self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)


class XGBRegressorES(RegressorMixin, _XGBEarlyStop):
    _model, _metric, _classifier = XGBRegressor, "rmse", False


class XGBClassifierES(ClassifierMixin, _XGBEarlyStop):
    _model, _metric, _classifier = XGBClassifier, "logloss", True

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


class _MLPEarlyStop(BaseEstimator):
    """MLP trained epoch by epoch; keeps the weights with the lowest held-back loss.

    sklearn's own early stopping watches accuracy for classifiers, which is
    useless when 88% of members are in one class, so this watches log loss.
    """

    def __init__(self, hidden=(32, 16), alpha=1e-2, learning_rate=1e-3,
                 max_epochs=2000, patience=25, random_state=42):
        self.hidden = hidden
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.patience = patience
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        X_fit, X_stop, y_fit, y_stop = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state,
            stratify=y if self._classifier else None)
        net = self._model(hidden_layer_sizes=self.hidden, alpha=self.alpha,
                          learning_rate_init=self.learning_rate, batch_size=64,
                          random_state=self.random_state)
        extra = {"classes": np.unique(y)} if self._classifier else {}
        best, since = np.inf, 0
        self.train_curve_, self.stop_curve_ = [], []
        for _ in range(self.max_epochs):
            net.partial_fit(X_fit, y_fit, **extra)
            self.train_curve_.append(self._loss(net, X_fit, y_fit))
            self.stop_curve_.append(self._loss(net, X_stop, y_stop))
            if self.stop_curve_[-1] < best - 1e-5:
                best, since = self.stop_curve_[-1], 0
                self.net_ = copy.deepcopy(net)
            else:
                since += 1
                if since >= self.patience:
                    break
        self.best_epoch_ = int(np.argmin(self.stop_curve_)) + 1
        if self._classifier:
            self.classes_ = self.net_.classes_
        return self

    def predict(self, X):
        return self.net_.predict(np.asarray(X, dtype=float))


class MLPRegressorES(RegressorMixin, _MLPEarlyStop):
    _model, _classifier = MLPRegressor, False

    @staticmethod
    def _loss(net, X, y):
        return mean_squared_error(y, net.predict(X))


class MLPClassifierES(ClassifierMixin, _MLPEarlyStop):
    _model, _classifier = MLPClassifier, True

    @staticmethod
    def _loss(net, X, y):
        return log_loss(y, net.predict_proba(X))

    def predict_proba(self, X):
        return self.net_.predict_proba(np.asarray(X, dtype=float))
