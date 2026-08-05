"""
Step 4 - Forecasting.

Basic requirement : one forecasting model + evaluation metrics.
Advanced         : several models compared, plus a weighted ensemble.

Models
------
Naive (persistence)  - tomorrow = today. The honest baseline every weather model
                       must beat.
Ridge                - linear, on standardised features.
RandomForest         - bagged trees.
XGBoost              - gradient boosted trees.
Ensemble             - inverse-MAE weighted average of the three learners,
                       weights fitted on a *validation* block that the models
                       never trained on.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

import config
from src.data_prep import build_supervised, time_split
from src.utils import banner, info, regression_metrics, save_fig, save_table


def _build_models() -> dict:
    return {
        "Ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0, random_state=None)),
        ]),
        "RandomForest": RandomForestRegressor(
            n_estimators=300,
            max_depth=18,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=600,
            learning_rate=0.05,
            max_depth=7,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            min_child_weight=3,
            objective="reg:squarederror",
            tree_method="hist",
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        ),
    }


def run(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    sup, feats = build_supervised(df)
    train, valid, test = time_split(sup)

    banner("Training and comparing forecasting models")
    X_tr, y_tr = train[feats], train[config.TARGET]
    X_va, y_va = valid[feats], valid[config.TARGET]
    X_te, y_te = test[feats], test[config.TARGET]

    preds_valid, preds_test, rows = {}, {}, []

    # ---------------------------------------------------- baseline
    naive_va = valid["temp_lag_1"].to_numpy()
    naive_te = test["temp_lag_1"].to_numpy()
    preds_valid["Naive (persistence)"] = naive_va
    preds_test["Naive (persistence)"] = naive_te
    rows.append({"model": "Naive (persistence)", **regression_metrics(y_te, naive_te)})
    info(f"Naive (persistence)  MAE={rows[-1]['MAE']:.3f}  R2={rows[-1]['R2']:.3f}")

    # ---------------------------------------------------- learners
    fitted = {}
    for name, model in _build_models().items():
        model.fit(X_tr, y_tr)
        fitted[name] = model
        preds_valid[name] = model.predict(X_va)
        preds_test[name] = model.predict(X_te)
        m = regression_metrics(y_te, preds_test[name])
        rows.append({"model": name, **m})
        info(f"{name:<20} MAE={m['MAE']:.3f}  RMSE={m['RMSE']:.3f}  R2={m['R2']:.3f}")

    # ---------------------------------------------------- ensemble
    members = [n for n in fitted]
    val_mae = np.array([regression_metrics(y_va, preds_valid[n])["MAE"] for n in members])
    weights = (1.0 / np.maximum(val_mae, 1e-6))
    weights = weights / weights.sum()
    ens_te = np.sum([w * preds_test[n] for w, n in zip(weights, members)], axis=0)
    preds_test["Ensemble (weighted)"] = ens_te
    m = regression_metrics(y_te, ens_te)
    rows.append({"model": "Ensemble (weighted)", **m})
    info("ensemble weights: " + ", ".join(f"{n}={w:.3f}" for n, w in zip(members, weights)))
    info(f"{'Ensemble (weighted)':<20} MAE={m['MAE']:.3f}  RMSE={m['RMSE']:.3f}  R2={m['R2']:.3f}")

    # ---------------------------------------------------- leaderboard
    lb = pd.DataFrame(rows)
    base_mae = float(lb.loc[lb["model"] == "Naive (persistence)", "MAE"].iloc[0])
    lb["MAE_gain_vs_naive_%"] = (1 - lb["MAE"] / base_mae) * 100
    lb = lb.sort_values("MAE").reset_index(drop=True)
    lb = lb.round(4)
    save_table(lb, "07_model_leaderboard")
    best = lb.iloc[0]["model"]
    info(f"best model on the hold-out period: {best}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    order = lb.sort_values("MAE")["model"]
    axes[0].barh(order[::-1], lb.set_index("model").loc[order, "MAE"][::-1],
                 color="steelblue")
    axes[0].set_title("Test MAE by model (lower is better)")
    axes[0].set_xlabel("MAE (degC)")
    axes[1].barh(order[::-1], lb.set_index("model").loc[order, "R2"][::-1],
                 color="seagreen")
    axes[1].set_title("Test R2 by model (higher is better)")
    axes[1].set_xlabel("R2")
    fig.tight_layout()
    save_fig(fig, "model_01_leaderboard")

    # ---------------------------------------------------- diagnostics
    best_pred = preds_test[best]
    resid = y_te.to_numpy() - best_pred

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    axes[0].scatter(y_te, best_pred, s=5, alpha=0.25)
    lims = [float(min(y_te.min(), best_pred.min())), float(max(y_te.max(), best_pred.max()))]
    axes[0].plot(lims, lims, "r--", lw=1.5)
    axes[0].set_title(f"Predicted vs actual - {best}")
    axes[0].set_xlabel("Actual (degC)"); axes[0].set_ylabel("Predicted (degC)")

    axes[1].hist(resid, bins=60, color="tab:purple", edgecolor="white")
    axes[1].axvline(0, color="k", lw=1)
    axes[1].set_title(f"Residuals (mean={resid.mean():+.2f}, sd={resid.std():.2f})")
    axes[1].set_xlabel("Actual - predicted (degC)")

    axes[2].scatter(best_pred, resid, s=5, alpha=0.25, color="tab:orange")
    axes[2].axhline(0, color="k", lw=1)
    axes[2].set_title("Residuals vs fitted")
    axes[2].set_xlabel("Predicted (degC)"); axes[2].set_ylabel("Residual")
    fig.tight_layout()
    save_fig(fig, "model_02_diagnostics")

    # ---------------------------------------------------- forecast vs actual in time
    test_plot = test[["date", config.TARGET]].copy()
    test_plot["pred"] = best_pred
    curve = test_plot.groupby("date", as_index=False).mean(numeric_only=True)
    fig, ax = plt.subplots(figsize=config.FIG_SIZE)
    ax.plot(curve["date"], curve[config.TARGET], lw=2, label="Actual")
    ax.plot(curve["date"], curve["pred"], lw=2, ls="--", label=f"Predicted ({best})")
    ax.fill_between(curve["date"], curve[config.TARGET], curve["pred"],
                    alpha=0.18, color="grey")
    ax.set_title("Hold-out period: actual vs predicted global mean temperature")
    ax.set_xlabel("Date"); ax.set_ylabel("Temperature (degC)")
    ax.legend()
    save_fig(fig, "model_03_forecast_vs_actual")

    # a few individual cities
    cities = (test.groupby(config.LOCATION_COL).size().sort_values(ascending=False)
              .head(4).index.tolist())
    if cities:
        fig, axes = plt.subplots(2, 2, figsize=(14, 8))
        axes = np.atleast_1d(axes).ravel()
        tp = test[["date", config.LOCATION_COL, config.TARGET]].copy()
        tp["pred"] = best_pred
        for ax, city in zip(axes, cities):
            sub = tp[tp[config.LOCATION_COL] == city].sort_values("date")
            ax.plot(sub["date"], sub[config.TARGET], lw=1.8, label="Actual")
            ax.plot(sub["date"], sub["pred"], lw=1.8, ls="--", label="Predicted")
            ax.set_title(city, fontsize=11)
            ax.tick_params(axis="x", labelrotation=30)
        for ax in axes[len(cities):]:
            ax.axis("off")
        axes[0].legend()
        fig.suptitle(f"City-level forecasts on the hold-out period ({best})", y=1.0)
        fig.tight_layout()
        save_fig(fig, "model_04_city_forecasts")

    # ---------------------------------------------------- feature importance
    imp = feature_importance(fitted, X_te, y_te, feats)

    summary = {
        "n_features": len(feats),
        "n_train": len(train), "n_valid": len(valid), "n_test": len(test),
        "test_period": f"{test['date'].min().date()} -> {test['date'].max().date()}",
        "best_model": best,
        "best_MAE": float(lb.iloc[0]["MAE"]),
        "best_RMSE": float(lb.iloc[0]["RMSE"]),
        "best_R2": float(lb.iloc[0]["R2"]),
        "naive_MAE": base_mae,
        "gain_vs_naive_pct": float(lb.iloc[0]["MAE_gain_vs_naive_%"]),
        "ensemble_weights": {n: round(float(w), 4) for n, w in zip(members, weights)},
        "leaderboard": lb,
        "top_features": imp.head(10)["feature"].tolist(),
    }
    return lb, summary


def feature_importance(fitted: dict, X_te, y_te, feats: list[str]) -> pd.DataFrame:
    """Three complementary views of feature importance."""
    banner("Feature importance (impurity gain, XGBoost gain, permutation)")
    frames = []

    if "RandomForest" in fitted:
        rf = fitted["RandomForest"]
        frames.append(pd.DataFrame({
            "feature": feats,
            "RandomForest_impurity": rf.feature_importances_,
        }).set_index("feature"))

    if "XGBoost" in fitted:
        xgb = fitted["XGBoost"]
        frames.append(pd.DataFrame({
            "feature": feats,
            "XGBoost_gain": xgb.feature_importances_,
        }).set_index("feature"))

    # permutation importance is model-agnostic and leakage-proof; subsample for speed
    ref_name = "XGBoost" if "XGBoost" in fitted else list(fitted)[0]
    n = min(4000, len(X_te))
    idx = np.random.RandomState(config.RANDOM_STATE).choice(len(X_te), n, replace=False)
    perm = permutation_importance(
        fitted[ref_name], X_te.iloc[idx], y_te.iloc[idx],
        n_repeats=5, random_state=config.RANDOM_STATE, n_jobs=-1,
        scoring="neg_mean_absolute_error",
    )
    frames.append(pd.DataFrame({
        "feature": feats,
        f"Permutation_{ref_name}": perm.importances_mean,
    }).set_index("feature"))

    imp = pd.concat(frames, axis=1).fillna(0.0)
    # rank-average so the three scales are comparable
    imp["mean_rank"] = imp.rank(ascending=False).mean(axis=1)
    imp = imp.sort_values("mean_rank").reset_index()
    save_table(imp.round(5), "08_feature_importance")

    top = imp.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 7))
    score_col = f"Permutation_{ref_name}"
    ax.barh(top["feature"], top[score_col], color="darkslateblue")
    ax.set_title(f"Top 20 features by permutation importance ({ref_name}, MAE drop)")
    ax.set_xlabel("Increase in MAE when the feature is shuffled (degC)")
    save_fig(fig, "model_05_feature_importance")

    info("most important predictors: " + ", ".join(imp.head(5)["feature"]))
    return imp
