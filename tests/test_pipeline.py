import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import Ridge

from src.config import CLF_TARGET, ID, REG_TARGET, RESULTS
from src.data import folds, load_test, load_train
from src.estimators import ClaimRegressor
from src.features import FeatureBuilder, make_pipeline, make_preprocessor


def test_targets_and_id_are_not_features():
    X, _, _ = load_train()
    assert not {ID, REG_TARGET, CLF_TARGET} & set(X.columns)


def test_folds_cover_every_row_once():
    _, _, hosp = load_train()
    valid = np.concatenate([va for _, va in folds(hosp)])
    assert sorted(valid) == list(range(len(hosp)))


def test_preprocessor_learns_only_from_the_rows_it_is_fitted_on():
    X, _, _ = load_train()
    a = make_preprocessor().fit(X.iloc[:1000])
    changed = X.copy()
    changed.loc[changed.index[1000:], "bmi"] = 44.0
    b = make_preprocessor().fit(changed.iloc[:1000])
    np.testing.assert_allclose(a.transform(X.iloc[:50]), b.transform(X.iloc[:50]))


def test_impossible_bmi_becomes_missing():
    X, _, _ = load_train()
    built = FeatureBuilder().fit_transform(X)
    assert built["bmi"].min() >= 12
    assert built.loc[X["bmi"].isna(), "bmi_band"].eq("unknown").all()


def test_log_model_predicts_positive_claims_with_the_right_total():
    X, claim, _ = load_train()
    model = clone(make_pipeline(ClaimRegressor(Ridge()))).fit(X, claim)
    pred = model.predict(X)
    assert (pred > 0).all()
    assert abs(pred.sum() / claim.sum() - 1) < 1e-6


def test_submission_file_is_valid():
    sub = pd.read_csv(RESULTS / "submission.csv")
    ids, _ = load_test()
    assert list(sub.columns) == [ID, REG_TARGET, CLF_TARGET]
    assert sub[ID].tolist() == ids.tolist()
    assert sub[CLF_TARGET].between(0, 1).all() and sub[REG_TARGET].gt(0).all()
