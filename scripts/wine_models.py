"""
Shared model definitions for Phase 4 (imported by 04_models.py and 04b_interpret.py).

Every model here follows the scikit-learn pattern:  model.fit(X_train, y_train)
then model.predict(X_test). Anything that needs tuning tunes itself INSIDE fit(),
using only the training rows it was given, so the test fold is never seen.
"""

import os

# With all 37 charts the pooled data passes 1,000 rows, where TabPFN refuses to run on CPU by
# default ("slow"). It's still workable on an M1 here, so allow it. Must be set BEFORE tabpfn is
# imported: it reads its settings once, at import time.
os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, LogisticRegressionCV, RidgeCV
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLClassifier, TabICLRegressor
from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn.constants import ModelVersion

SEED = 42

FEATURES = ["gdd", "season_tavg", "harvest_rain", "winter_rain", "flowering_rain",
            "heat_days", "frost_days", "diurnal_range", "winter_min_tmin", "harvest_tmax_max"]
# Satellite fire features (smoke). Only exist from vintage 2001 (MODIS), so they're tested in a
# separate experiment on 2001+ vintages rather than added to every model.
FIRE = ["fire_frp_100km", "fire_days_100km"]
LINEAR3 = ["season_tavg", "harvest_rain", "winter_rain"]  # Ashenfelter-style

# TabPFN: the newest weights need a one-time license acceptance (TABPFN_TOKEN env var).
# Without a token we use TabPFN v2, whose weights are openly downloadable.
TABPFN_VERSION = "latest" if os.environ.get("TABPFN_TOKEN") else "v2"


def _tabpfn(cls, **kw):
    if TABPFN_VERSION == "v2":
        return cls.create_default_for_version(ModelVersion.V2, random_state=SEED, device="cpu", **kw)
    return cls(random_state=SEED, device="cpu", **kw)


class RegionMean(BaseEstimator, RegressorMixin):
    """Baseline for pooled data: predict the training-set average score of the row's region.
    (A global mean is too easy to beat when Napa averages 93 and Bordeaux 86.)"""

    def fit(self, X, y):
        self.cols_ = [c for c in X.columns if c.startswith("region_")]
        reg = X[self.cols_].to_numpy().argmax(axis=1)
        y = np.asarray(y, dtype=float)
        self.means_ = {r: y[reg == r].mean() for r in np.unique(reg)}
        self.global_ = y.mean()
        return self

    def predict(self, X):
        reg = X[self.cols_].to_numpy().argmax(axis=1)
        return np.array([self.means_.get(r, self.global_) for r in reg])


class TunedCatBoost(BaseEstimator):
    """CatBoost, lightly tuned: a small grid (depth x learning rate) scored by 3-fold CV
    grouped by vintage - all inside fit(), so tuning only ever sees training rows (nested CV)."""

    def __init__(self, task="regression"):
        self.task = task

    def fit(self, X, y, groups=None):
        if self.task == "regression":
            base, scoring = CatBoostRegressor(iterations=300, random_seed=SEED, verbose=0,
                                              thread_count=4), "neg_root_mean_squared_error"
        else:
            base, scoring = CatBoostClassifier(iterations=300, random_seed=SEED, verbose=0,
                                               thread_count=4), "roc_auc"
        grid = {"depth": [2, 4], "learning_rate": [0.03, 0.1]}
        if groups is None:
            groups = np.arange(len(y))
        self.search_ = GridSearchCV(base, grid, cv=GroupKFold(n_splits=3), scoring=scoring)
        self.search_.fit(X, y, groups=groups)
        self.classes_ = getattr(self.search_, "classes_", None)
        return self

    def predict(self, X):
        return self.search_.predict(X)

    def predict_proba(self, X):
        return self.search_.predict_proba(X)


# --- Model menus. Each entry: name -> (factory, which feature columns it uses) ------
# Column sets: "weather" = all 9 features, "linear3" = the 3 Ashenfelter features,
# "none" = no weather. Region dummies / vintage year are added by the experiment.

def regressors(pooled):
    models = {
        "Mean": (lambda: DummyRegressor(strategy="mean"), "none"),
        "Linear (3 features)": (lambda: LinearRegression(), "linear3"),
        "Ridge (all features)": (lambda: make_pipeline(StandardScaler(),
                                                       RidgeCV(alphas=np.logspace(-2, 3, 30))), "weather"),
        "CatBoost (tuned)": (lambda: TunedCatBoost("regression"), "weather"),
        "TabICL": (lambda: TabICLRegressor(random_state=SEED), "weather"),
        "TabPFN": (lambda: _tabpfn(TabPFNRegressor), "weather"),
    }
    if pooled:
        models = {"Region mean": (lambda: RegionMean(), "none"), **models}
    return models


def classifiers():
    return {
        "Majority class": (lambda: DummyClassifier(strategy="most_frequent"), "none"),
        "Logistic (3 features)": (lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                                  "linear3"),
        "Logistic L2 (all features)": (lambda: make_pipeline(StandardScaler(),
                                       LogisticRegressionCV(Cs=10, cv=3, max_iter=2000)), "weather"),
        "CatBoost (tuned)": (lambda: TunedCatBoost("classification"), "weather"),
        "TabICL": (lambda: TabICLClassifier(random_state=SEED), "weather"),
        "TabPFN": (lambda: _tabpfn(TabPFNClassifier), "weather"),
    }


def predict_quantiles(name, model, X, alphas=(0.1, 0.5, 0.9)):
    """10th/50th/90th percentile predictions from the foundation models; None for others."""
    if name == "TabICL":
        return model.predict(X, output_type="quantiles", alphas=list(alphas))
    if name == "TabPFN":
        return np.column_stack(model.predict(X, output_type="quantiles", quantiles=list(alphas)))
    return None
