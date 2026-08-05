"""
Step 2 - Exploratory Data Analysis.

Trends, correlations, distributions and the temperature / precipitation
visualisations required by the brief.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import config
from src.utils import banner, info, save_fig, save_table

CORE_NUMERIC = [
    "temperature_celsius", "feels_like_celsius", "humidity", "pressure_mb",
    "precip_mm", "wind_kph", "gust_kph", "cloud", "visibility_km", "uv_index",
    "latitude", "longitude",
]


def run(df: pd.DataFrame) -> dict:
    banner("Exploratory Data Analysis")
    findings: dict = {}
    num_cols = [c for c in CORE_NUMERIC if c in df.columns]

    # ---------------------------------------------------------------- 1. summary
    desc = df[num_cols].describe().T.reset_index().rename(columns={"index": "feature"})
    save_table(desc.round(3), "02_numeric_summary")

    # ---------------------------------------------------------------- 2. global trend
    daily = (df.groupby("date", as_index=False)
               .agg(mean_temp=(config.TARGET, "mean"),
                    mean_precip=("precip_mm", "mean") if "precip_mm" in df else (config.TARGET, "size"),
                    n_cities=(config.LOCATION_COL, "nunique")))
    daily["temp_roll_7"] = daily["mean_temp"].rolling(7, min_periods=1).mean()
    daily["temp_roll_30"] = daily["mean_temp"].rolling(30, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=config.FIG_SIZE)
    ax.plot(daily["date"], daily["mean_temp"], lw=0.8, alpha=0.45, label="Daily mean")
    ax.plot(daily["date"], daily["temp_roll_7"], lw=1.8, label="7-day rolling mean")
    ax.plot(daily["date"], daily["temp_roll_30"], lw=2.4, label="30-day rolling mean")
    ax.set_title("Global average temperature over time")
    ax.set_xlabel("Date"); ax.set_ylabel("Temperature (degC)")
    ax.legend()
    save_fig(fig, "eda_01_global_temperature_trend")

    span = (daily["date"].max() - daily["date"].min()).days
    slope = np.polyfit(np.arange(len(daily)), daily["mean_temp"], 1)[0] if len(daily) > 2 else 0.0
    findings["temp_trend_per_100d"] = round(float(slope) * 100, 3)
    findings["date_span_days"] = int(span)
    info(f"global temperature trend: {slope * 100:+.3f} degC per 100 days")

    # ---------------------------------------------------------------- 3. precipitation
    if "precip_mm" in df.columns:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].plot(daily["date"], daily["mean_precip"], lw=1.0, color="tab:blue")
        axes[0].plot(daily["date"], daily["mean_precip"].rolling(7, min_periods=1).mean(),
                     lw=2.2, color="navy", label="7-day mean")
        axes[0].set_title("Global average daily precipitation")
        axes[0].set_xlabel("Date"); axes[0].set_ylabel("Precipitation (mm)")
        axes[0].legend()

        pos = df.loc[df["precip_mm"] > 0, "precip_mm"]
        if len(pos) > 0:
            axes[1].hist(np.log1p(pos), bins=50, color="tab:cyan", edgecolor="white")
        axes[1].set_title("Distribution of non-zero precipitation (log1p mm)")
        axes[1].set_xlabel("log1p(precip_mm)"); axes[1].set_ylabel("Count")
        fig.tight_layout()
        save_fig(fig, "eda_02_precipitation")

        dry = float((df["precip_mm"] <= 0).mean() * 100)
        findings["dry_day_share_%"] = round(dry, 1)
        info(f"{dry:.1f}% of city-days recorded no precipitation")

    # ---------------------------------------------------------------- 4. monthly seasonality
    months = sorted(df["month"].unique())
    monthly = (df.groupby("month", as_index=False)
                 .agg(mean_temp=(config.TARGET, "mean"))
                 .sort_values("month"))
    pos = {m: i for i, m in enumerate(months)}  # seaborn puts categories at 0..n-1
    fig, ax = plt.subplots(figsize=config.FIG_SIZE)
    sns.boxplot(data=df, x="month", y=config.TARGET, order=months, ax=ax, showfliers=False)
    ax.plot(monthly["month"].map(pos), monthly["mean_temp"], "o-", color="crimson",
            lw=2, label="Monthly mean")
    ax.set_title("Temperature seasonality by calendar month (all cities)")
    ax.set_xlabel("Month"); ax.set_ylabel("Temperature (degC)")
    ax.legend()
    save_fig(fig, "eda_03_monthly_seasonality")

    # ---------------------------------------------------------------- 5. correlations
    corr = df[num_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                square=True, cbar_kws={"shrink": 0.75}, annot_kws={"size": 7}, ax=ax)
    ax.set_title("Correlation matrix of core weather variables")
    save_fig(fig, "eda_04_correlation_matrix")
    save_table(corr.round(3).reset_index().rename(columns={"index": "feature"}),
               "03_correlation_matrix")

    tcorr = (corr[config.TARGET].drop(labels=[config.TARGET])
             .sort_values(key=lambda s: s.abs(), ascending=False))
    findings["top_temp_correlations"] = tcorr.head(5).round(3).to_dict()
    info("strongest correlations with temperature: "
         + ", ".join(f"{k} {v:+.2f}" for k, v in list(findings["top_temp_correlations"].items())))

    # ---------------------------------------------------------------- 6. distributions
    plot_cols = [c for c in num_cols if c not in ("latitude", "longitude")][:8]
    ncol = 4
    nrow = int(np.ceil(len(plot_cols) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.1 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, col in zip(axes, plot_cols):
        ax.hist(df[col].dropna(), bins=40, color="tab:blue", edgecolor="white")
        ax.set_title(col, fontsize=10)
    for ax in axes[len(plot_cols):]:
        ax.axis("off")
    fig.suptitle("Distributions of core weather variables", y=1.01)
    fig.tight_layout()
    save_fig(fig, "eda_05_distributions")

    # ---------------------------------------------------------------- 7. country ranking
    if "country" in df.columns:
        by_country = (df.groupby("country")
                        .agg(mean_temp=(config.TARGET, "mean"),
                             n=(config.TARGET, "size"))
                        .query("n >= 10")
                        .sort_values("mean_temp"))
        if len(by_country) >= 2 * config.TOP_N_COUNTRIES:
            sel = pd.concat([by_country.head(config.TOP_N_COUNTRIES),
                             by_country.tail(config.TOP_N_COUNTRIES)])
        else:
            sel = by_country
        fig, ax = plt.subplots(figsize=(10, max(5, 0.28 * len(sel))))
        colors = plt.cm.coolwarm(
            (sel["mean_temp"] - sel["mean_temp"].min())
            / max(1e-9, sel["mean_temp"].max() - sel["mean_temp"].min()))
        ax.barh(sel.index, sel["mean_temp"], color=colors)
        ax.set_title(f"Coldest and warmest countries (mean {config.TARGET})")
        ax.set_xlabel("Mean temperature (degC)")
        save_fig(fig, "eda_06_country_temperature_ranking")
        save_table(by_country.round(2).reset_index(), "04_country_mean_temperature")
        findings["warmest_country"] = str(by_country.index[-1])
        findings["coldest_country"] = str(by_country.index[0])

    return findings
