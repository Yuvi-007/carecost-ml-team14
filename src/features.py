"""Feature engineering and preprocessing, all inside one sklearn Pipeline."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from .config import MIN_PLAUSIBLE_BMI

NUMERIC = [
    "age", "bmi", "children", "exercise_days_wk", "chronic_conditions",
    "deductible_10k", "prior_claims", "log_income",
    "smoker_flag", "obese", "smoker_obese", "bmi_missing",
]
CATEGORICAL = [
    "sex", "region", "city_tier", "occupation", "alcohol", "policy_type",
    "age_band", "bmi_band",
]


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Row-by-row features. It learns nothing from the data, so it cannot leak."""

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = X.copy()
        bmi = X["bmi"].astype(float)
        X["bmi"] = bmi.where(bmi >= MIN_PLAUSIBLE_BMI)
        X["bmi_missing"] = X["bmi"].isna().astype(int)
        X["smoker_flag"] = (X["smoker"] == "yes").astype(int)
        X["obese"] = (X["bmi"] >= 30).astype(int)
        X["smoker_obese"] = X["smoker_flag"] * X["obese"]
        X["deductible_10k"] = X["deductible_inr"] / 10_000
        X["log_income"] = np.log1p(X["income_lakh"])
        X["age_band"] = pd.cut(
            X["age"], [0, 25, 35, 45, 55, 120],
            labels=["18-25", "26-35", "36-45", "46-55", "56+"],
        ).astype(str)
        X["bmi_band"] = pd.cut(
            X["bmi"], [0, 18.5, 25, 30, 100], right=False,
            labels=["under", "normal", "over", "obese"],
        ).astype(object).where(X["bmi"].notna(), "unknown").astype(str)
        X["city_tier"] = X["city_tier"].astype(str)
        return X[NUMERIC + CATEGORICAL]


def make_preprocessor(degree=1):
    """Impute, encode and scale. Medians and scales are learnt in .fit only."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("poly", PolynomialFeatures(degree, include_bias=False)),
        ("rescale", StandardScaler()),
    ])
    columns = ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore",
                              sparse_output=False), CATEGORICAL),
    ], verbose_feature_names_out=False)
    return Pipeline([("build", FeatureBuilder()), ("columns", columns)])


def make_pipeline(model, degree=1):
    return Pipeline([("prep", make_preprocessor(degree)), ("model", model)])
