"""
Phase 4b: what drives the predictions?

1. Ashenfelter-style linear model per region, fitted on all rated vintages, with
   coefficients in plain units and a 90% confidence interval. If the interval crosses 0,
   the data can't tell whether that effect is real.
2. Permutation importance: shuffle one feature's values and see how much worse the model
   predicts. A big drop = the model relies on that feature. Always measured on HELD-OUT
   vintages (5 folds grouped by vintage), never on the rows a model was trained on.
     - pooled: Ridge, CatBoost, TabICL, TabPFN
     - per region: TabPFN (did the regions learn different things?)

Run from the project root (takes ~15-25 min):   .venv/bin/python scripts/04b_interpret.py
Outputs: outputs/results/linear_coefficients.csv, permutation_importance.csv
"""

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
import wine_models as wm  # noqa: E402

warnings.filterwarnings("ignore")
OUT = Path("outputs/results")

df = pd.read_csv(OUT / "modelling_table.csv")
df = df[df["in_main_chart"] == 1].reset_index(drop=True)
dummies = pd.get_dummies(df["region"], prefix="region", dtype=float)
DUMMIES = list(dummies.columns)
df = pd.concat([df, dummies], axis=1)

# --- 1. Linear coefficients in plain units ----------------------------------------
# Rescale each feature so the coefficient reads naturally, e.g. "points per 10 mm".
UNITS = {"season_tavg": (1, "points per +1 °C growing-season temperature"),
         "harvest_rain": (10, "points per +10 mm harvest rain"),
         "winter_rain": (100, "points per +100 mm winter rain")}


def ols(X, y):
    """Ordinary least squares with standard errors (the textbook formulas)."""
    X = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    sigma2 = resid @ resid / dof
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))
    return beta[1:], se[1:], dof


rows = []
for region, d in df.groupby("region"):
    X = np.column_stack([d[f] / UNITS[f][0] for f in wm.LINEAR3])
    beta, se, dof = ols(X, d["score"].to_numpy(float))
    t90 = stats.t.ppf(0.95, dof)
    for f, b, s in zip(wm.LINEAR3, beta, se):
        rows.append({"region": region, "feature": f, "meaning": UNITS[f][1], "coef": b,
                     "ci90_low": b - t90 * s, "ci90_high": b + t90 * s,
                     "clear": "yes" if (b - t90 * s) * (b + t90 * s) > 0 else "no", "n": len(d)})
coef = pd.DataFrame(rows)
coef.to_csv(OUT / "linear_coefficients.csv", index=False)
print("Linear model (3 features), fitted per region on all rated vintages:")
print(coef.round(2).to_string(index=False))

# --- 2. Permutation importance on held-out folds ----------------------------------


def grouped_importance(d, model_name, cols, n_repeats):
    """Average permutation importance over 5 held-out folds (grouped by vintage), for the
    weather features only. Importance = RMSE points lost when that feature is shuffled."""
    rng = np.random.default_rng(wm.SEED)
    factory = wm.regressors(pooled=True)[model_name][0]
    imps = []
    for tr, te in GroupKFold(n_splits=5).split(d, groups=d["vintage"]):
        Xtr, Xte, yte = d.iloc[tr][cols], d.iloc[te][cols].copy(), d.iloc[te]["score"].to_numpy()
        keep = [c for c in cols if Xtr[c].nunique() > 1]
        model = factory()
        if isinstance(model, wm.TunedCatBoost):
            model.fit(Xtr[keep], d.iloc[tr]["score"], groups=d.iloc[tr]["vintage"])
        else:
            model.fit(Xtr[keep], d.iloc[tr]["score"])
        rmse = lambda X: float(np.sqrt(np.mean((model.predict(X[keep]) - yte) ** 2)))
        base = rmse(Xte)
        imp = {}
        for f in wm.FEATURES:
            if f not in keep:
                imp[f] = 0.0
                continue
            losses = []
            for _ in range(n_repeats):
                Xp = Xte.copy()
                Xp[f] = rng.permutation(Xp[f].to_numpy())
                losses.append(rmse(Xp) - base)
            imp[f] = float(np.mean(losses))
        imps.append(pd.Series(imp))
    return pd.concat(imps, axis=1).mean(axis=1)


rows = []
for model_name in ["Ridge (all features)", "CatBoost (tuned)", "TabICL", "TabPFN"]:
    t0 = time.time()
    imp = grouped_importance(df, model_name, wm.FEATURES + DUMMIES, n_repeats=3)
    for f in wm.FEATURES:  # region dummies are in the model, but we report the weather
        rows.append({"scope": "pooled", "model": model_name, "feature": f, "importance": imp[f]})
    print(f"  pooled {model_name:22} {time.time() - t0:5.0f}s")

for region, d in df.groupby("region"):
    t0 = time.time()
    imp = grouped_importance(d.reset_index(drop=True), "TabPFN", wm.FEATURES, n_repeats=3)
    for f in wm.FEATURES:
        rows.append({"scope": region, "model": "TabPFN", "feature": f, "importance": imp[f]})
    print(f"  {region:8} TabPFN {time.time() - t0:5.0f}s")

pi = pd.DataFrame(rows)
pi.to_csv(OUT / "permutation_importance.csv", index=False)
print("\nPermutation importance (RMSE points lost when shuffled; <= 0 means no help):")
print(pi.pivot_table(index="feature", columns=["scope", "model"], values="importance")
        .round(2).to_string())
