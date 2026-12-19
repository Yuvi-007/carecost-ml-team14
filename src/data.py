"""Loading and the cross-validation folds shared by every model."""
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .config import CLF_TARGET, DATA, ID, N_SPLITS, REG_TARGET, SEED


def load_train():
    """Return X, y_claim, y_hospitalised. id and both targets never enter X."""
    df = pd.read_csv(DATA / "train.csv")
    X = df.drop(columns=[ID, REG_TARGET, CLF_TARGET])
    return X, df[REG_TARGET], df[CLF_TARGET]


def load_test():
    df = pd.read_csv(DATA / "test.csv")
    return df[ID], df.drop(columns=[ID])


def folds(y_clf, seed=SEED):
    """Five folds, stratified on hospitalised, identical for both targets."""
    cv = StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed)
    return list(cv.split(y_clf, y_clf))
