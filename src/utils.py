"""Small shared helpers: logging, figure saving, table saving, metrics."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe: works on Kaggle, servers and laptops
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import config

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = config.FIG_DPI
plt.rcParams["savefig.bbox"] = "tight"

_STEP = {"n": 0}


def banner(text: str) -> None:
    """Print a numbered section header so the console log is easy to follow."""
    _STEP["n"] += 1
    line = "=" * 78
    print(f"\n{line}\n[{_STEP['n']:02d}] {text}\n{line}", flush=True)


def info(text: str) -> None:
    print(f"     - {text}", flush=True)


def save_fig(fig: plt.Figure, name: str) -> Path:
    """Save a matplotlib figure into outputs/figures and close it."""
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURE_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    info(f"figure saved -> {path.relative_to(config.PROJECT_ROOT)}")
    return path


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> Path:
    """Save a dataframe into outputs/tables as CSV."""
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = config.TABLE_DIR / f"{name}.csv"
    df.to_csv(path, index=index)
    info(f"table  saved -> {path.relative_to(config.PROJECT_ROOT)}")
    return path


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def regression_metrics(y_true, y_pred) -> dict:
    """MAE / RMSE / R2 / sMAPE.

    sMAPE is used instead of MAPE because temperatures cross 0 degC, which makes
    plain MAPE explode towards infinity.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]

    if y_true.size == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "R2": np.nan, "sMAPE_%": np.nan}

    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    smape = float(np.mean(np.abs(err)[denom > 1e-9] / denom[denom > 1e-9]) * 100) if np.any(denom > 1e-9) else np.nan

    return {"MAE": mae, "RMSE": rmse, "R2": r2, "sMAPE_%": smape}


# ---------------------------------------------------------------------------
# Geography
# ---------------------------------------------------------------------------
def latlon_to_continent(lat: float, lon: float) -> str:
    """Approximate continent from coordinates (ordered bounding-box rules).

    Deliberately dependency-free.  It is an approximation, good enough for
    continent-level aggregation and clearly documented as such in the report.
    """
    if not np.isfinite(lat) or not np.isfinite(lon):
        return "Unknown"
    if lat < -60:
        return "Antarctica"
    if -56 <= lat <= 14 and -82 <= lon <= -33:
        return "South America"
    if 7 <= lat <= 84 and -170 <= lon <= -50:
        return "North America"
    if -50 <= lat <= 0 and 110 <= lon <= 180:
        return "Oceania"
    if -35 <= lat <= 37 and -20 <= lon <= 52:
        return "Africa"
    if 34 <= lat <= 72 and -25 <= lon <= 45:
        return "Europe"
    if -12 <= lat <= 82 and 25 <= lon <= 180:
        return "Asia"
    if -50 <= lat <= 0 and -180 <= lon <= -120:
        return "Oceania"
    return "Other"


def latitude_band(lat: float) -> str:
    """Coarse climate zone from absolute latitude."""
    if not np.isfinite(lat):
        return "Unknown"
    a = abs(lat)
    if a < 23.5:
        return "Tropical (0-23.5 deg)"
    if a < 35:
        return "Subtropical (23.5-35 deg)"
    if a < 55:
        return "Temperate (35-55 deg)"
    if a < 66.5:
        return "Subpolar (55-66.5 deg)"
    return "Polar (>66.5 deg)"
