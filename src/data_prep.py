"""
Step 1 - Data loading, cleaning, preprocessing.

Covers the "Data Cleaning & Preprocessing" requirement:
  * missing values
  * outliers
  * normalisation
plus the feature engineering needed downstream (calendar, geography, lags).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import config
from src.utils import banner, info, latitude_band, latlon_to_continent, save_table

# Columns that are identifiers / text and must never be treated as measurements.
ID_COLS = [
    "country", "location_name", "timezone", "condition_text",
    "wind_direction", "sunrise", "sunset", "moonrise", "moonset", "moon_phase",
]

# Physically impossible values -> treated as missing before anything else.
PLAUSIBLE_RANGE = {
    "temperature_celsius": (-90, 60),
    "feels_like_celsius": (-100, 80),
    "humidity": (0, 100),
    "cloud": (0, 100),
    "pressure_mb": (800, 1100),
    "precip_mm": (0, 800),
    "wind_kph": (0, 500),
    "gust_kph": (0, 600),
    "visibility_km": (0, 100),
    "uv_index": (0, 20),
    "latitude": (-90, 90),
    "longitude": (-180, 180),
}


def load_raw(path: str | None = None) -> pd.DataFrame:
    """Read GlobalWeatherRepository.csv with a clear error if the path is wrong."""
    banner("Loading raw data")
    path = path or config.resolve_data_path()
    info(f"reading {path}")
    df = pd.read_csv(path)
    info(f"rows={len(df):,}  columns={df.shape[1]}")
    info(f"first 5 columns: {list(df.columns[:5])}")
    return df


def _numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.select_dtypes(include=[np.number]).columns]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Full cleaning pipeline. Returns a tidy, daily, per-city dataframe."""
    banner("Cleaning & preprocessing")
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # -- 1. timestamps -----------------------------------------------------
    if config.TIME_COL not in df.columns:
        raise KeyError(f"Expected time column '{config.TIME_COL}' not found in the CSV.")
    df[config.TIME_COL] = pd.to_datetime(df[config.TIME_COL], errors="coerce")
    bad_time = df[config.TIME_COL].isna().sum()
    df = df.dropna(subset=[config.TIME_COL])
    info(f"dropped {bad_time:,} rows with an unparsable '{config.TIME_COL}'")
    df["date"] = df[config.TIME_COL].dt.normalize()

    # -- 2. exact duplicates ----------------------------------------------
    before = len(df)
    df = df.drop_duplicates()
    info(f"removed {before - len(df):,} exact duplicate rows")

    # -- 3. impossible values -> NaN --------------------------------------
    flagged = 0
    for col, (lo, hi) in PLAUSIBLE_RANGE.items():
        if col in df.columns:
            bad = ~df[col].between(lo, hi)
            flagged += int(bad.sum())
            df.loc[bad, col] = np.nan
    info(f"set {flagged:,} physically-impossible readings to NaN")

    # -- 4. outlier winsorising (IQR, per city) ---------------------------
    # Extreme-but-possible values are clipped rather than deleted so we keep the
    # time series contiguous.  The *raw* extremes are still analysed later by
    # the anomaly-detection module.
    numeric = _numeric_columns(df)
    clip_cols = [c for c in ["temperature_celsius", "precip_mm", "wind_kph",
                             "pressure_mb", "humidity"] if c in numeric]
    # keep an un-winsorised copy of the target so the anomaly module can still
    # see the genuine extremes (they are diagnostics, not model inputs)
    if config.TARGET in df.columns:
        df[f"{config.TARGET}_raw"] = df[config.TARGET]
    clipped = 0
    for col in clip_cols:
        q1 = df.groupby(config.LOCATION_COL)[col].transform(lambda s: s.quantile(0.25))
        q3 = df.groupby(config.LOCATION_COL)[col].transform(lambda s: s.quantile(0.75))
        iqr = q3 - q1
        lo, hi = q1 - 3.0 * iqr, q3 + 3.0 * iqr
        mask = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
        clipped += int(mask.sum())
        df[col] = df[col].clip(lower=lo, upper=hi)
    info(f"winsorised {clipped:,} extreme values (IQR x 3, per city)")

    # -- 5. collapse to one row per city per day --------------------------
    key = ["country", config.LOCATION_COL, "date"]
    key = [k for k in key if k in df.columns]
    numeric = _numeric_columns(df)
    agg = {c: "mean" for c in numeric}
    for c in ["condition_text", "wind_direction", "moon_phase", "timezone"]:
        if c in df.columns:
            agg[c] = "first"
    daily = df.sort_values(config.TIME_COL).groupby(key, as_index=False).agg(agg)
    info(f"aggregated {len(df):,} readings -> {len(daily):,} city-day rows")

    # -- 6. missing values -------------------------------------------------
    miss_before = daily.isna().sum().sum()
    numeric = _numeric_columns(daily)
    # (a) within a city: forward/backward fill along time (weather is autocorrelated)
    daily = daily.sort_values([config.LOCATION_COL, "date"])
    daily[numeric] = (
        daily.groupby(config.LOCATION_COL)[numeric]
        .transform(lambda s: s.ffill().bfill())
    )
    # (b) still missing (a city with no reading at all for that column): global median
    daily[numeric] = daily[numeric].fillna(daily[numeric].median(numeric_only=True))
    # (c) columns that are entirely empty
    daily[numeric] = daily[numeric].fillna(0.0)
    for c in ID_COLS:
        if c in daily.columns:
            daily[c] = daily[c].fillna("Unknown").astype(str)
    info(f"filled {miss_before:,} missing cells (ffill/bfill within city -> global median)")

    # -- 7. drop cities with too little history ---------------------------
    counts = daily.groupby(config.LOCATION_COL)["date"].transform("size")
    keep = counts >= config.MIN_HISTORY_DAYS
    info(f"dropped {int((~keep).sum()):,} rows from cities with < "
         f"{config.MIN_HISTORY_DAYS} days of history")
    daily = daily[keep].reset_index(drop=True)
    if daily.empty:
        raise ValueError(
            "No city has enough history after cleaning. "
            "Lower config.MIN_HISTORY_DAYS and re-run."
        )

    # -- 8. calendar + geography features ---------------------------------
    daily["year"] = daily["date"].dt.year
    daily["month"] = daily["date"].dt.month
    daily["day_of_year"] = daily["date"].dt.dayofyear
    daily["day_of_week"] = daily["date"].dt.dayofweek
    daily["week_of_year"] = daily["date"].dt.isocalendar().week.astype(int)
    daily["doy_sin"] = np.sin(2 * np.pi * daily["day_of_year"] / 365.25)
    daily["doy_cos"] = np.cos(2 * np.pi * daily["day_of_year"] / 365.25)
    daily["month_name"] = daily["date"].dt.strftime("%b")
    daily["hemisphere"] = np.where(daily.get("latitude", 0) >= 0, "Northern", "Southern")

    if {"latitude", "longitude"}.issubset(daily.columns):
        daily["continent"] = [
            latlon_to_continent(a, b)
            for a, b in zip(daily["latitude"], daily["longitude"])
        ]
        daily["climate_zone"] = daily["latitude"].map(latitude_band)
    else:
        daily["continent"] = "Unknown"
        daily["climate_zone"] = "Unknown"

    info(f"final clean dataset: {len(daily):,} rows x {daily.shape[1]} columns, "
         f"{daily[config.LOCATION_COL].nunique():,} cities, "
         f"{daily['date'].min().date()} -> {daily['date'].max().date()}")

    quality = pd.DataFrame({
        "metric": ["rows", "cities", "countries", "columns", "date_min", "date_max",
                   "missing_cells_after_cleaning"],
        "value": [len(daily), daily[config.LOCATION_COL].nunique(),
                  daily["country"].nunique() if "country" in daily else 0,
                  daily.shape[1], str(daily["date"].min().date()),
                  str(daily["date"].max().date()), int(daily.isna().sum().sum())],
    })
    save_table(quality, "01_data_quality_summary")
    return daily


def normalise(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, StandardScaler]:
    """Standard-scale the requested columns; returns a new frame + the fitted scaler."""
    cols = [c for c in cols if c in df.columns]
    scaler = StandardScaler()
    scaled = pd.DataFrame(
        scaler.fit_transform(df[cols].astype(float)),
        columns=cols,
        index=df.index,
    )
    return scaled, scaler


def build_supervised(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Turn the panel of city-day rows into a supervised forecasting table.

    Every predictor is shifted by at least one day, so predicting day *t* only
    ever uses information available at the end of day *t-1*.  No leakage.
    """
    banner("Building supervised forecasting features (lags / rolling stats)")
    d = df.sort_values([config.LOCATION_COL, "date"]).copy()
    grp = d.groupby(config.LOCATION_COL, sort=False)[config.TARGET]

    feat_cols: list[str] = []

    for lag in config.LAGS:
        name = f"temp_lag_{lag}"
        d[name] = grp.shift(lag)
        feat_cols.append(name)

    # rolling statistics of *yesterday and before* -> shift first, then roll
    # (the second groupby keeps windows from spilling across cities)
    shifted = grp.shift(1)
    by_city = shifted.groupby(d[config.LOCATION_COL], sort=False)
    for w in config.ROLL_WINDOWS:
        m, s = f"temp_roll_mean_{w}", f"temp_roll_std_{w}"
        mp = max(2, w // 2)
        d[m] = by_city.transform(lambda x, w=w, mp=mp: x.rolling(w, min_periods=mp).mean())
        d[s] = by_city.transform(lambda x, w=w, mp=mp: x.rolling(w, min_periods=mp).std())
        feat_cols += [m, s]

    d["temp_diff_1"] = d["temp_lag_1"] - d["temp_lag_2"]
    d["temp_diff_7"] = d["temp_lag_1"] - d["temp_lag_7"]
    feat_cols += ["temp_diff_1", "temp_diff_7"]

    # yesterday's other weather drivers
    exo = [c for c in ["humidity", "pressure_mb", "wind_kph", "cloud", "precip_mm",
                       "uv_index", "visibility_km", "air_quality_PM2.5"] if c in d.columns]
    for c in exo:
        name = f"{c}_lag_1".replace(".", "_")
        d[name] = d.groupby(config.LOCATION_COL, sort=False)[c].shift(1)
        feat_cols.append(name)

    # static / calendar
    static = [c for c in ["latitude", "longitude", "doy_sin", "doy_cos",
                          "month", "day_of_week"] if c in d.columns]
    feat_cols += static

    before = len(d)
    d = d.dropna(subset=feat_cols + [config.TARGET]).reset_index(drop=True)
    info(f"dropped {before - len(d):,} warm-up rows without a full lag window")
    info(f"{len(feat_cols)} predictors, {len(d):,} usable observations")
    if d.empty:
        raise ValueError("No rows left after lag construction - the history is too short.")
    return d, feat_cols


def time_split(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological train / validation / test split (never random for time series)."""
    dates = np.sort(d["date"].unique())
    n = len(dates)
    test_start = dates[int(n * (1 - config.TEST_SIZE))]
    valid_start = dates[int(n * (1 - config.TEST_SIZE - config.VALID_SIZE))]

    train = d[d["date"] < valid_start]
    valid = d[(d["date"] >= valid_start) & (d["date"] < test_start)]
    test = d[d["date"] >= test_start]

    if len(valid) == 0 or len(test) == 0:
        # fall back to a plain 80/20 row split for very short histories
        cut = int(len(d) * (1 - config.TEST_SIZE))
        vcut = int(cut * (1 - config.VALID_SIZE))
        train, valid, test = d.iloc[:vcut], d.iloc[vcut:cut], d.iloc[cut:]

    info(f"train {len(train):,} rows (< {pd.Timestamp(valid_start).date()}) | "
         f"valid {len(valid):,} | test {len(test):,} "
         f"(>= {pd.Timestamp(test_start).date()})")
    return train, valid, test
