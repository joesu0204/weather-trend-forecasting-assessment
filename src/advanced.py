"""
Step 5 - Unique analyses required by the advanced assessment.

  * Climate analysis      - long-term patterns by climate zone / hemisphere
  * Environmental impact  - air quality vs weather parameters
  * Spatial analysis      - geographical patterns on a lat/lon map
  * Geographical patterns - how conditions differ by country and continent
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import config
from src.utils import banner, info, save_fig, save_table

AQ_COLS = [
    "air_quality_Carbon_Monoxide", "air_quality_Ozone",
    "air_quality_Nitrogen_dioxide", "air_quality_Sulphur_dioxide",
    "air_quality_PM2.5", "air_quality_PM10",
    "air_quality_us-epa-index", "air_quality_gb-defra-index",
]

WEATHER_COLS = [
    "temperature_celsius", "humidity", "pressure_mb", "wind_kph",
    "precip_mm", "cloud", "visibility_km", "uv_index",
]


# ===========================================================================
def climate_analysis(df: pd.DataFrame) -> dict:
    banner("Climate analysis - long-term patterns by region")
    out = {}

    # monthly profile per climate zone
    prof = (df.groupby(["climate_zone", "month"], as_index=False)
              .agg(mean_temp=(config.TARGET, "mean")))
    fig, ax = plt.subplots(figsize=config.FIG_SIZE)
    for zone, sub in prof.groupby("climate_zone"):
        ax.plot(sub["month"], sub["mean_temp"], "o-", lw=2, label=zone)
    ax.set_title("Monthly temperature profile by climate zone")
    ax.set_xlabel("Month"); ax.set_ylabel("Mean temperature (degC)")
    ax.legend(fontsize=8)
    save_fig(fig, "climate_01_zone_monthly_profile")
    save_table(prof.round(2), "09_climate_zone_monthly_profile")

    # temperature variability (how "continental" a place is)
    var = (df.groupby(["climate_zone"])
             .agg(mean_temp=(config.TARGET, "mean"),
                  sd_temp=(config.TARGET, "std"),
                  p05=(config.TARGET, lambda s: s.quantile(0.05)),
                  p95=(config.TARGET, lambda s: s.quantile(0.95)),
                  n=(config.TARGET, "size"))
             .sort_values("mean_temp"))
    var["range_p05_p95"] = var["p95"] - var["p05"]
    save_table(var.round(2).reset_index(), "10_climate_zone_variability")

    fig, ax = plt.subplots(figsize=config.FIG_SIZE)
    ax.errorbar(var["mean_temp"], range(len(var)),
                xerr=[var["mean_temp"] - var["p05"], var["p95"] - var["mean_temp"]],
                fmt="o", capsize=4, color="tab:red")
    ax.set_yticks(range(len(var))); ax.set_yticklabels(var.index)
    ax.set_title("Temperature level and spread (5th-95th pct) by climate zone")
    ax.set_xlabel("Temperature (degC)")
    save_fig(fig, "climate_02_zone_variability")

    # hemisphere seasonality - the classic sanity check
    hemi = (df.groupby(["hemisphere", "month"], as_index=False)
              .agg(mean_temp=(config.TARGET, "mean")))
    fig, ax = plt.subplots(figsize=config.FIG_SIZE)
    for h, sub in hemi.groupby("hemisphere"):
        ax.plot(sub["month"], sub["mean_temp"], "o-", lw=2.4, label=h)
    ax.set_title("Opposite seasons: mean temperature by hemisphere and month")
    ax.set_xlabel("Month"); ax.set_ylabel("Mean temperature (degC)")
    ax.legend()
    save_fig(fig, "climate_03_hemisphere_seasonality")

    # temperature vs latitude
    if "latitude" in df.columns:
        fig, ax = plt.subplots(figsize=config.FIG_SIZE)
        city = (df.groupby(config.LOCATION_COL)
                  .agg(lat=("latitude", "mean"), temp=(config.TARGET, "mean")))
        ax.scatter(city["lat"], city["temp"], s=14, alpha=0.5)
        if len(city) > 3:
            z = np.polyfit(city["lat"], city["temp"], 2)
            xs = np.linspace(city["lat"].min(), city["lat"].max(), 200)
            ax.plot(xs, np.polyval(z, xs), color="crimson", lw=2.4,
                    label="quadratic fit")
            ax.legend()
        ax.set_title("Mean city temperature vs latitude")
        ax.set_xlabel("Latitude (deg)"); ax.set_ylabel("Mean temperature (degC)")
        save_fig(fig, "climate_04_temperature_vs_latitude")
        out["corr_abs_lat_temp"] = round(
            float(np.corrcoef(city["lat"].abs(), city["temp"])[0, 1]), 3)
        info(f"corr(|latitude|, mean temperature) = {out['corr_abs_lat_temp']}")

    warmest = var.index[-1] if len(var) else "n/a"
    out["most_variable_zone"] = str(var["range_p05_p95"].idxmax()) if len(var) else "n/a"
    out["warmest_zone"] = str(warmest)
    return out


# ===========================================================================
def environmental_impact(df: pd.DataFrame) -> dict:
    banner("Environmental impact - air quality vs weather")
    aq = [c for c in AQ_COLS if c in df.columns]
    wx = [c for c in WEATHER_COLS if c in df.columns]
    out = {}
    if not aq:
        info("no air-quality columns found - section skipped")
        return {"note": "air quality columns not present in this CSV"}
    info(f"air-quality columns: {aq}")

    corr = df[wx + aq].corr(numeric_only=True).loc[wx, aq]
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                annot_kws={"size": 8}, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Correlation: weather parameters vs air-quality pollutants")
    fig.tight_layout()
    save_fig(fig, "environment_01_weather_vs_airquality")
    save_table(corr.round(3).reset_index().rename(columns={"index": "weather_var"}),
               "11_weather_airquality_correlation")

    flat = corr.stack()
    if len(flat):
        strongest = flat.reindex(flat.abs().sort_values(ascending=False).index).head(5)
        out["strongest_weather_airquality_links"] = {
            f"{a} ~ {b}": round(float(v), 3) for (a, b), v in strongest.items()}
        info("strongest links: " + ", ".join(
            f"{k} ({v:+.2f})" for k, v in out["strongest_weather_airquality_links"].items()))

    pm = "air_quality_PM2.5" if "air_quality_PM2.5" in df.columns else aq[0]

    # PM2.5 vs temperature, coloured by humidity
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    s = df.sample(min(6000, len(df)), random_state=config.RANDOM_STATE)
    sc = axes[0].scatter(s[config.TARGET], np.log1p(s[pm].clip(lower=0)),
                         c=s["humidity"] if "humidity" in s else None,
                         cmap="viridis", s=8, alpha=0.5)
    if "humidity" in s:
        plt.colorbar(sc, ax=axes[0], label="Humidity (%)")
    axes[0].set_title(f"{pm} vs temperature")
    axes[0].set_xlabel("Temperature (degC)"); axes[0].set_ylabel(f"log1p({pm})")

    if "country" in df.columns:
        top = (df.groupby("country")[pm].mean()
                 .sort_values(ascending=False).head(config.TOP_N_COUNTRIES))
        axes[1].barh(top.index[::-1], top.values[::-1], color="darkorange")
        axes[1].set_title(f"Top {len(top)} countries by mean {pm}")
        axes[1].set_xlabel(pm)
        out["most_polluted_countries"] = list(top.index[:5])
        save_table(df.groupby("country")[aq].mean().round(2).reset_index(),
                   "12_airquality_by_country")
    fig.tight_layout()
    save_fig(fig, "environment_02_pm25_patterns")

    # AQI category distribution
    if "air_quality_us-epa-index" in df.columns:
        labels = {1: "1 Good", 2: "2 Moderate", 3: "3 Unhealthy (sensitive)",
                  4: "4 Unhealthy", 5: "5 Very unhealthy", 6: "6 Hazardous"}
        cat = (df["air_quality_us-epa-index"].round().astype("Int64")
                 .map(labels).fillna("Unknown").value_counts().sort_index())
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(cat.index.astype(str), cat.values, color="teal")
        ax.set_title("Distribution of US EPA air-quality index")
        ax.set_ylabel("City-days"); ax.tick_params(axis="x", labelrotation=25)
        save_fig(fig, "environment_03_epa_index_distribution")
        good = float((df["air_quality_us-epa-index"].round() <= 2).mean() * 100)
        out["share_good_or_moderate_air_pct"] = round(good, 1)
        info(f"{good:.1f}% of city-days are EPA index 1-2 (good/moderate)")

    return out


# ===========================================================================
def spatial_analysis(df: pd.DataFrame) -> dict:
    banner("Spatial analysis - geographical patterns")
    out = {}
    if not {"latitude", "longitude"}.issubset(df.columns):
        info("latitude/longitude missing - section skipped")
        return {"note": "coordinates not available"}

    city = (df.groupby([config.LOCATION_COL], as_index=False)
              .agg(lat=("latitude", "mean"), lon=("longitude", "mean"),
                   temp=(config.TARGET, "mean"),
                   precip=("precip_mm", "mean") if "precip_mm" in df else (config.TARGET, "size"),
                   humidity=("humidity", "mean") if "humidity" in df else (config.TARGET, "size")))

    fig, axes = plt.subplots(2, 1, figsize=(13, 11))
    sc0 = axes[0].scatter(city["lon"], city["lat"], c=city["temp"], cmap="coolwarm",
                          s=26, edgecolor="none", alpha=0.9)
    plt.colorbar(sc0, ax=axes[0], label="Mean temperature (degC)")
    axes[0].set_title("World map of mean temperature by city")

    sc1 = axes[1].scatter(city["lon"], city["lat"], c=np.log1p(city["precip"].clip(lower=0)),
                          cmap="YlGnBu", s=26, edgecolor="none", alpha=0.9)
    plt.colorbar(sc1, ax=axes[1], label="log1p(mean precipitation mm)")
    axes[1].set_title("World map of mean precipitation by city")

    for ax in axes:
        ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
        ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
        ax.axhline(0, color="grey", lw=0.6, ls="--")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    save_fig(fig, "spatial_01_world_maps")

    # gridded heatmap (10 deg cells)
    g = city.copy()
    g["lat_bin"] = (g["lat"] // 10 * 10).astype(int)
    g["lon_bin"] = (g["lon"] // 20 * 20).astype(int)
    grid = g.pivot_table(index="lat_bin", columns="lon_bin", values="temp", aggfunc="mean")
    grid = grid.sort_index(ascending=False)
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.heatmap(grid, cmap="coolwarm", ax=ax, cbar_kws={"label": "Mean temp (degC)"})
    ax.set_title("Mean temperature on a 10 deg x 20 deg lat/lon grid")
    save_fig(fig, "spatial_02_latlon_grid")

    save_table(city.round(2), "13_city_level_spatial_summary")
    out["n_cities_mapped"] = int(len(city))
    return out


# ===========================================================================
def geographical_patterns(df: pd.DataFrame) -> dict:
    banner("Geographical patterns - countries and continents")
    out = {}

    cont = (df.groupby("continent")
              .agg(mean_temp=(config.TARGET, "mean"),
                   sd_temp=(config.TARGET, "std"),
                   mean_humidity=("humidity", "mean") if "humidity" in df else (config.TARGET, "size"),
                   mean_precip=("precip_mm", "mean") if "precip_mm" in df else (config.TARGET, "size"),
                   n_cities=(config.LOCATION_COL, "nunique"),
                   n_obs=(config.TARGET, "size"))
              .sort_values("mean_temp", ascending=False))
    save_table(cont.round(2).reset_index(), "14_continent_summary")
    info("continent coverage: " + ", ".join(f"{i}({int(r.n_cities)})"
                                            for i, r in cont.iterrows()))

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    axes[0].bar(cont.index, cont["mean_temp"], color="tab:red", alpha=0.85)
    axes[0].errorbar(cont.index, cont["mean_temp"], yerr=cont["sd_temp"].fillna(0),
                     fmt="none", ecolor="black", capsize=4)
    axes[0].set_title("Mean temperature by continent (+/- 1 sd)")
    axes[0].set_ylabel("Temperature (degC)")
    axes[0].tick_params(axis="x", labelrotation=25)

    order = cont.index.tolist()
    sns.boxplot(data=df[df["continent"].isin(order)], x="continent", y=config.TARGET,
                order=order, showfliers=False, ax=axes[1])
    axes[1].set_title("Temperature distribution by continent")
    axes[1].tick_params(axis="x", labelrotation=25)
    axes[1].set_ylabel("Temperature (degC)")
    fig.tight_layout()
    save_fig(fig, "geo_01_continent_comparison")

    # monthly continent trends
    ct = (df.groupby(["continent", "month"], as_index=False)
            .agg(mean_temp=(config.TARGET, "mean")))
    fig, ax = plt.subplots(figsize=config.FIG_SIZE)
    for c, sub in ct.groupby("continent"):
        ax.plot(sub["month"], sub["mean_temp"], "o-", lw=2, label=c)
    ax.set_title("Monthly mean temperature by continent")
    ax.set_xlabel("Month"); ax.set_ylabel("Temperature (degC)")
    ax.legend(fontsize=8, ncol=2)
    save_fig(fig, "geo_02_continent_monthly")

    if "country" in df.columns:
        cty = (df.groupby("country")
                 .agg(mean_temp=(config.TARGET, "mean"),
                      temp_range=(config.TARGET, lambda s: s.quantile(0.95) - s.quantile(0.05)),
                      mean_humidity=("humidity", "mean") if "humidity" in df else (config.TARGET, "size"),
                      n_obs=(config.TARGET, "size"))
                 .query("n_obs >= 20"))
        save_table(cty.round(2).reset_index(), "15_country_summary")
        if len(cty):
            top = cty.sort_values("temp_range", ascending=False).head(config.TOP_N_COUNTRIES)
            fig, ax = plt.subplots(figsize=(10, max(4, 0.32 * len(top))))
            ax.barh(top.index[::-1], top["temp_range"][::-1], color="slateblue")
            ax.set_title(f"Most variable countries (95th - 5th pct {config.TARGET})")
            ax.set_xlabel("Temperature range (degC)")
            save_fig(fig, "geo_03_country_temperature_range")
            out["most_variable_countries"] = list(top.index[:5])

    out["warmest_continent"] = str(cont.index[0]) if len(cont) else "n/a"
    out["coldest_continent"] = str(cont.index[-1]) if len(cont) else "n/a"
    return out


def run(df: pd.DataFrame) -> dict:
    return {
        "climate": climate_analysis(df),
        "environment": environmental_impact(df),
        "spatial": spatial_analysis(df),
        "geography": geographical_patterns(df),
    }
