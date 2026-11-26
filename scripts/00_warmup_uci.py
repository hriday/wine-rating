"""
Phase 1 warm-up: replicate the wine example from *Tabular Foundation Models*
(Christoph Molnar, ch. 7 Regression + ch. 8 Quantile regression).

Task: predict a wine's sensory `quality` score (0-10) from 11 lab-chemistry
measurements (acidity, sugar, alcohol, ...). UCI Wine Quality, ~6,500 bottles.

Compares:
  * TabICL   - a tabular *foundation model*: pre-trained on millions of synthetic
               tables; at "fit" time it just stores our training rows and uses
               them as context (in-context learning). No tuning.
  * CatBoost - gradient-boosted decision trees, tuned with RandomizedSearchCV.

Run from the project root:   .venv/bin/python scripts/00_warmup_uci.py
Outputs: outputs/results/warmup_uci_metrics.csv
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.stats import loguniform, randint, uniform
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from tabicl import TabICLRegressor
from ucimlrepo import fetch_ucirepo

SEED = 1  # same split as the book
OUT = Path("outputs/results")
OUT.mkdir(parents=True, exist_ok=True)


def metrics(name, y_true, y_pred, seconds):
    """MAE: average miss in quality points. RMSE: like MAE but punishes big misses more.
    R²: share of the variance in quality we explain (1 = perfect, 0 = no better than the mean)."""
    return {
        "model": name,
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
        "R2": r2_score(y_true, y_pred),
        "seconds": round(seconds, 1),
    }


# --- 1. Data -----------------------------------------------------------------
print("Downloading UCI Wine Quality (id 186)...")
wine = fetch_ucirepo(id=186)
X = wine.data.features
y = wine.data.targets["quality"].astype(float)
print(f"  {len(X)} wines, {X.shape[1]} features: {', '.join(X.columns)}")

# 75% train / 25% test. The test set is never seen during fitting or tuning.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)
print(f"  train {len(X_train)}  test {len(X_test)}\n")

results = []

# --- 2. Baseline: always predict the training mean ---------------------------
# Any real model must beat this. Its R² is ~0 by definition.
results.append(metrics("Mean predictor", y_test, np.full(len(y_test), y_train.mean()), 0))

# --- 3. TabICL (default settings: n_estimators=8 ensemble members) -----------
# The first run downloads the pre-trained model weights (~100 MB) from Hugging Face.
print("TabICL (default, n_estimators=8)...")
t = time.time()
tabicl = TabICLRegressor(random_state=SEED)
tabicl.fit(X_train, y_train)          # "fit" = store the training rows as context
pred = tabicl.predict(X_test)
results.append(metrics("TabICL (8 estimators)", y_test, pred, time.time() - t))

# Quantile regression: instead of one number, ask for the 10th/50th/90th percentile
# of the predicted distribution. If well calibrated, ~80% of real scores should fall
# between the 10th and 90th percentile ("coverage").
q = tabicl.predict(X_test, output_type="quantiles", alphas=[0.1, 0.5, 0.9])
lo, med, hi = q[:, 0], q[:, 1], q[:, 2]
coverage = np.mean((y_test.values >= lo) & (y_test.values <= hi))
width = np.mean(hi - lo)
print(f"  10-90% interval coverage: {coverage:.1%} (target ~80%), mean width {width:.2f} points")

# Speed/accuracy trade-off: one ensemble member instead of 8.
print("TabICL (n_estimators=1)...")
t = time.time()
tabicl1 = TabICLRegressor(n_estimators=1, random_state=SEED).fit(X_train, y_train)
results.append(metrics("TabICL (1 estimator)", y_test, tabicl1.predict(X_test), time.time() - t))

# --- 4. CatBoost, tuned with RandomizedSearchCV ------------------------------
# RandomizedSearchCV tries 40 random hyperparameter combos, scoring each with 5-fold
# cross-validation *inside the training set*, then refits the best one on all of it.
print("CatBoost + RandomizedSearchCV (40 combos x 5 folds = 200 fits, a few minutes)...")
param_dist = {
    "learning_rate": loguniform(0.01, 0.3),     # step size per tree
    "depth": randint(4, 10),                     # how deep each tree is
    "l2_leaf_reg": loguniform(1, 10),            # regularisation (shrinks leaf values)
    "bagging_temperature": uniform(0, 1),        # randomness in row sampling
}
t = time.time()
search = RandomizedSearchCV(
    CatBoostRegressor(iterations=500, random_seed=SEED, verbose=0, thread_count=-1),
    param_distributions=param_dist,
    n_iter=40,
    cv=5,
    scoring="neg_root_mean_squared_error",
    random_state=SEED,
    n_jobs=1,  # CatBoost already uses all cores itself
)
search.fit(X_train, y_train)
results.append(metrics("CatBoost (tuned)", y_test, search.predict(X_test), time.time() - t))
print(f"  best params: { {k: round(v, 3) for k, v in search.best_params_.items()} }")

# --- 5. Report ---------------------------------------------------------------
df = pd.DataFrame(results)
df.to_csv(OUT / "warmup_uci_metrics.csv", index=False)
print("\n=== Test-set results (book: R² ≈ 0.55 TabICL, ≈ 0.51 CatBoost) ===")
print(df.to_string(index=False, float_format="%.3f"))
print(f"\nTabICL 10-90% coverage: {coverage:.1%}  (target ≈ 80%)")
print(f"Saved {OUT / 'warmup_uci_metrics.csv'}")
