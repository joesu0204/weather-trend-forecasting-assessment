"""
Step 3 - Advanced EDA: anomaly detection.

Two complementary views:
  * IsolationForest  - multivariate, unsupervised, "this combination of readings
                       is unusual".
  * Robust z-score   - univariate and per-city, "this temperature is unusual
                       *for this city*".
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest

import config
from src.data_prep import normalise
from src.utils import banner, info, save_fig, save_table

ANOMALY_FEATURES = [
    "temperature_celsius", "humidity", "pressure_mb", "wind_kph",
    "precip_mm", "cloud", "uv_index", "visibility_km",
]


def run(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    banner("Anomaly detection (IsolationForest + robust z-score)")
    d = df.copy()
    feats = [c for c in ANOMALY_FEATURES if c in d.columns]
    info(f"features used: {feats}")

    # ------------------------------------------------ 1. IsolationForest
    X, _ = normalise(d, feats)                      # normalisation requirement
    iso = IsolationForest(
        n_estimators=300,
        contamination=config.ANOMALY_CONTAMINATION,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    d["iforest_label"] = iso.fit_predict(X)          # -1 anomaly, 1 normal
    d["iforest_score"] = iso.decision_function(X)    # lower = more anomalous
    d["is_anomaly_iforest"] = d["iforest_label"] == -1
    n_iso = int(d["is_anomaly_iforest"].sum())
    info(f"IsolationForest flagged {n_iso:,} rows ({n_iso / len(d) * 100:.2f}%)")

    # ------------------------------------------------ 2. per-city robust z-score
    # Use the un-winsorised target if it survived cleaning, otherwise the clipped one.
    zcol = f"{config.TARGET}_raw" if f"{config.TARGET}_raw" in d.columns else config.TARGET
    info(f"z-score computed on '{zcol}'")

    # A city's raw spread is dominated by the seasonal cycle, so a plain z-score
    # would only ever flag mid-winter and mid-summer.  We therefore de-seasonalise
    # first: compare each day against a centred 31-day rolling median for that
    # city, then take a robust (median/MAD) z-score of the residual.
    d = d.sort_values([config.LOCATION_COL, "date"]).reset_index(drop=True)
    by_city = d.groupby(config.LOCATION_COL, sort=False)[zcol]
    baseline = by_city.transform(
        lambda x: x.rolling(31, center=True, min_periods=5).median())
    resid = d[zcol] - baseline
    d["temp_seasonal_residual"] = resid

    rmed = resid.groupby(d[config.LOCATION_COL], sort=False).transform("median")
    rmad = resid.groupby(d[config.LOCATION_COL], sort=False).transform(
        lambda s: (s - s.median()).abs().median())
    scale = (1.4826 * rmad).replace(0, np.nan)
    d["temp_robust_z"] = ((resid - rmed) / scale).fillna(0.0)
    d["is_anomaly_zscore"] = d["temp_robust_z"].abs() > config.ZSCORE_THRESHOLD
    n_z = int(d["is_anomaly_zscore"].sum())
    info(f"robust z-score (|z| > {config.ZSCORE_THRESHOLD}) flagged {n_z:,} rows "
         f"({n_z / len(d) * 100:.2f}%)")

    d["is_anomaly"] = d["is_anomaly_iforest"] | d["is_anomaly_zscore"]
    agree = int((d["is_anomaly_iforest"] & d["is_anomaly_zscore"]).sum())
    info(f"both methods agree on {agree:,} rows")

    # ------------------------------------------------ 3. plots
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(d["iforest_score"], bins=60, color="tab:blue", edgecolor="white")
    thr = d.loc[d["is_anomaly_iforest"], "iforest_score"].max() if n_iso else None
    if thr is not None:
        axes[0].axvline(thr, color="crimson", ls="--", label="anomaly threshold")
        axes[0].legend()
    axes[0].set_title("IsolationForest anomaly score")
    axes[0].set_xlabel("decision_function (lower = more anomalous)")

    normal = d[~d["is_anomaly"]]
    anom = d[d["is_anomaly"]]
    axes[1].scatter(normal[config.TARGET], normal["humidity"], s=5, alpha=0.25,
                    label="normal", color="tab:blue")
    axes[1].scatter(anom[config.TARGET], anom["humidity"], s=14, alpha=0.85,
                    label="anomaly", color="crimson")
    axes[1].set_title("Temperature vs humidity, anomalies highlighted")
    axes[1].set_xlabel("Temperature (degC)"); axes[1].set_ylabel("Humidity (%)")
    axes[1].legend()
    fig.tight_layout()
    save_fig(fig, "anomaly_01_scores_and_scatter")

    # anomalies on the global time series
    daily = d.groupby("date", as_index=False).agg(mean_temp=(config.TARGET, "mean"))
    fig, ax = plt.subplots(figsize=config.FIG_SIZE)
    ax.plot(daily["date"], daily["mean_temp"], lw=1.4, color="tab:blue",
            label="Global mean temperature")
    ax.scatter(anom["date"], anom[config.TARGET], s=10, color="crimson", alpha=0.6,
               label="Anomalous city-day")
    ax.set_title("Anomalous observations in time")
    ax.set_xlabel("Date"); ax.set_ylabel("Temperature (degC)")
    ax.legend()
    save_fig(fig, "anomaly_02_timeline")

    # ------------------------------------------------ 4. who is anomalous?
    summary = {}
    if "country" in d.columns:
        by_country = (d.groupby("country")
                        .agg(n_obs=("is_anomaly", "size"),
                             n_anomaly=("is_anomaly", "sum"))
                        .assign(anomaly_rate_pct=lambda x: x["n_anomaly"] / x["n_obs"] * 100)
                        .query("n_obs >= 20")
                        .sort_values("anomaly_rate_pct", ascending=False))
        save_table(by_country.round(2).reset_index(), "05_anomaly_rate_by_country")
        top = by_country.head(config.TOP_N_COUNTRIES)
        if len(top):
            fig, ax = plt.subplots(figsize=(10, max(4, 0.32 * len(top))))
            ax.barh(top.index[::-1], top["anomaly_rate_pct"][::-1], color="indianred")
            ax.set_title(f"Top {len(top)} countries by anomaly rate")
            ax.set_xlabel("% of observations flagged as anomalous")
            save_fig(fig, "anomaly_03_rate_by_country")
            summary["most_anomalous_countries"] = list(top.index[:5])

    cols = [c for c in ["country", config.LOCATION_COL, "date", config.TARGET,
                        "humidity", "pressure_mb", "wind_kph", "precip_mm",
                        "temp_seasonal_residual", "temp_robust_z",
                        "iforest_score"] if c in d.columns]
    worst = d.nsmallest(30, "iforest_score")[cols]
    save_table(worst.round(2), "06_top30_anomalies")

    summary.update({
        "n_anomalies_iforest": n_iso,
        "n_anomalies_zscore": n_z,
        "n_anomalies_union": int(d["is_anomaly"].sum()),
        "n_agreed": agree,
        "anomaly_rate_pct": round(float(d["is_anomaly"].mean() * 100), 2),
    })
    return d, summary
