"""Step 6 - assemble everything into outputs/REPORT.md."""

from __future__ import annotations

import datetime as dt
import json

import pandas as pd

import config
from src.utils import banner, info


def _fig(name: str, caption: str) -> str:
    return f"![{caption}](figures/{name}.png)\n\n*{caption}*\n"


def _df_md(df: pd.DataFrame) -> str:
    """Markdown table without depending on the optional `tabulate` package."""
    try:
        return df.to_markdown(index=False)
    except Exception:
        head = "| " + " | ".join(map(str, df.columns)) + " |"
        rule = "|" + "|".join(["---"] * len(df.columns)) + "|"
        body = ["| " + " | ".join(f"{v}" for v in row) + " |"
                for row in df.itertuples(index=False)]
        return "\n".join([head, rule, *body])


def _kv(d: dict) -> str:
    lines = []
    for k, v in d.items():
        if isinstance(v, (dict, list)):
            v = json.dumps(v, ensure_ascii=False, default=str)
        lines.append(f"| `{k}` | {v} |")
    return "| Item | Value |\n|---|---|\n" + "\n".join(lines) + "\n"


def build(clean_df: pd.DataFrame,
          eda_findings: dict,
          anomaly_summary: dict,
          model_summary: dict,
          advanced_findings: dict) -> str:
    banner("Writing report")
    config.ensure_dirs()
    lb: pd.DataFrame = model_summary["leaderboard"]

    md = []
    A = md.append

    A("# Weather Trend Forecasting\n")
    A("### Tech Assessment - Data Scientist / Analyst\n")
    A(f"*Generated automatically by `main.py` on "
      f"{dt.datetime.now().strftime('%Y-%m-%d %H:%M')}*\n")
    A("---\n")
    A("## PM Accelerator\n")
    A(config.PM_ACCELERATOR_MISSION + "\n")
    A("---\n")

    # ------------------------------------------------------------------
    A("## 1. Objective and dataset\n")
    A("Forecast global weather trends from the **Global Weather Repository** "
      "(daily readings for cities worldwide, 40+ features). This report covers "
      "both the basic and the advanced assessment tracks.\n")
    A(f"- Observations after cleaning: **{len(clean_df):,}** city-days\n"
      f"- Cities: **{clean_df[config.LOCATION_COL].nunique():,}** in "
      f"**{clean_df['country'].nunique():,}** countries\n"
      f"- Period: **{clean_df['date'].min().date()} to {clean_df['date'].max().date()}**\n"
      f"- Forecast target: `{config.TARGET}`, time index: `{config.TIME_COL}`\n")

    # ------------------------------------------------------------------
    A("\n## 2. Data cleaning and preprocessing\n")
    A("| Step | What was done | Why |\n|---|---|---|")
    A("| Timestamps | `last_updated` parsed to datetime, unparsable rows dropped, "
      "normalised to a daily index | the brief requires `last_updated` as the time axis |")
    A("| Duplicates | exact duplicate rows removed; multiple readings for the same "
      "city-day averaged | the source updates intraday, so a city can appear several times |")
    A("| Impossible values | readings outside physical ranges (e.g. humidity outside "
      "0-100, pressure outside 800-1100 mb) set to `NaN` | sensor errors must not be imputed as real |")
    A("| Outliers | winsorised at Q1-3xIQR / Q3+3xIQR **per city** | keeps the series "
      "contiguous; genuine extremes are still studied in section 4 |")
    A("| Missing values | forward/backward fill inside each city, then global median, "
      "then 0 | weather is strongly autocorrelated, so neighbouring days are the best estimate |")
    A("| Short series | cities with fewer than "
      f"{config.MIN_HISTORY_DAYS} days removed | lag features need history |")
    A("| Normalisation | `StandardScaler` for Ridge and for IsolationForest | "
      "distance- and penalty-based methods are scale sensitive |")
    A("| Feature engineering | calendar (month, day-of-year sine/cosine, weekday), "
      "geography (continent, climate zone, hemisphere), autoregressive lags "
      f"{config.LAGS} and rolling mean/std over {config.ROLL_WINDOWS} days | gives the "
      "models seasonality, location and momentum |")
    A("\nFull quality summary: `outputs/tables/01_data_quality_summary.csv`.\n")

    # ------------------------------------------------------------------
    A("\n## 3. Exploratory Data Analysis\n")
    A(_kv(eda_findings))
    A(_fig("eda_01_global_temperature_trend",
           "Global mean temperature with 7- and 30-day rolling means"))
    A(_fig("eda_02_precipitation",
           "Daily precipitation over time and the log distribution of wet days"))
    A(_fig("eda_03_monthly_seasonality",
           "Temperature seasonality by calendar month"))
    A(_fig("eda_04_correlation_matrix",
           "Correlation matrix of the core weather variables"))
    A(_fig("eda_05_distributions", "Distributions of the core weather variables"))
    A(_fig("eda_06_country_temperature_ranking",
           "Coldest and warmest countries by mean temperature"))
    A("**Reading the EDA.** Temperature is dominated by latitude and season rather "
      "than by any single co-recorded variable; `feels_like_celsius` tracks it almost "
      "perfectly (it is derived from it), humidity and cloud cover are mildly negative, "
      "and UV index is positive. Precipitation is zero-inflated - most city-days are dry - "
      "which is why it is shown on a log scale.\n")

    # ------------------------------------------------------------------
    A("\n## 4. Anomaly detection (advanced EDA)\n")
    A("Two independent detectors are combined:\n")
    A("1. **IsolationForest** (300 trees, contamination "
      f"{config.ANOMALY_CONTAMINATION:.0%}) on standardised multivariate readings - "
      "catches implausible *combinations* (e.g. high temperature with near-zero "
      "visibility and high humidity).\n")
    A(f"2. **De-seasonalised robust z-score** per city (|z| > {config.ZSCORE_THRESHOLD}). "
      "Each day is compared to a centred 31-day rolling median for that city, and a "
      "median/MAD z-score is taken of the residual. De-seasonalising matters: a raw "
      "z-score on a city's full-year distribution would only ever flag mid-winter and "
      "mid-summer, which is climate, not anomaly. It runs on the *pre-winsorised* "
      "target so the genuine extremes are still visible.\n")
    A(_kv(anomaly_summary))
    A(_fig("anomaly_01_scores_and_scatter",
           "IsolationForest score distribution and anomalies in temperature-humidity space"))
    A(_fig("anomaly_02_timeline", "Where the anomalies fall in time"))
    A(_fig("anomaly_03_rate_by_country", "Countries with the highest anomaly rate"))
    A("The 30 most anomalous records are listed in "
      "`outputs/tables/06_top30_anomalies.csv`. The two methods overlap only partially, "
      "which is the point: multivariate oddity and univariate extremeness are different "
      "questions, and a record flagged by both is a strong data-quality candidate.\n")

    # ------------------------------------------------------------------
    A("\n## 5. Forecasting models\n")
    A("**Setup.** One-day-ahead forecast of `temperature_celsius`. Every predictor is "
      "shifted by at least one day, so a prediction for day *t* only uses information "
      "available at the end of day *t-1* - no leakage. The split is **chronological**, "
      "never random:\n")
    A(f"- train: {model_summary['n_train']:,} rows  \n"
      f"- validation: {model_summary['n_valid']:,} rows (used only to fit ensemble weights)  \n"
      f"- test: {model_summary['n_test']:,} rows, {model_summary['test_period']}  \n"
      f"- predictors: {model_summary['n_features']}\n")
    A("\n### Leaderboard (hold-out period)\n")
    A(_df_md(lb))
    A("\n\n*`sMAPE` is used instead of `MAPE` because temperatures cross 0 degC, which "
      "makes plain MAPE diverge.*\n")
    A(f"\n**Ensemble weights** (inverse validation MAE): "
      f"`{json.dumps(model_summary['ensemble_weights'])}`\n")
    A(f"\n**Best model: {model_summary['best_model']}** - "
      f"MAE {model_summary['best_MAE']:.3f} degC, "
      f"RMSE {model_summary['best_RMSE']:.3f} degC, "
      f"R2 {model_summary['best_R2']:.3f}, "
      f"**{model_summary['gain_vs_naive_pct']:.1f}% better than persistence** "
      f"(the naive baseline, MAE {model_summary['naive_MAE']:.3f} degC).\n")
    A(_fig("model_01_leaderboard", "Test MAE and R2 for every model"))
    A(_fig("model_02_diagnostics",
           "Predicted vs actual, residual distribution and residuals vs fitted"))
    A(_fig("model_03_forecast_vs_actual",
           "Hold-out period: actual vs predicted global mean temperature"))
    A(_fig("model_04_city_forecasts", "City-level forecasts on the hold-out period"))

    # ------------------------------------------------------------------
    A("\n## 6. Feature importance\n")
    A("Three views are combined and rank-averaged: RandomForest impurity gain, "
      "XGBoost split gain, and model-agnostic **permutation importance** measured as "
      "the increase in MAE when a column is shuffled.\n")
    A(f"Top predictors: **{', '.join(model_summary['top_features'][:8])}**\n")
    A(_fig("model_05_feature_importance", "Top 20 features by permutation importance"))
    A("The recent lags and rolling means carry most of the signal - short-horizon "
      "weather is dominated by persistence - while `doy_sin`/`doy_cos` and `latitude` "
      "supply the seasonal and geographical offset. Full table: "
      "`outputs/tables/08_feature_importance.csv`.\n")

    # ------------------------------------------------------------------
    A("\n## 7. Unique analyses\n")

    A("\n### 7.1 Climate analysis\n")
    A(_kv(advanced_findings["climate"]))
    A(_fig("climate_01_zone_monthly_profile", "Monthly temperature profile by climate zone"))
    A(_fig("climate_02_zone_variability", "Temperature level and spread by climate zone"))
    A(_fig("climate_03_hemisphere_seasonality",
           "Opposite seasons in the northern and southern hemispheres"))
    A(_fig("climate_04_temperature_vs_latitude", "Mean city temperature vs latitude"))

    A("\n### 7.2 Environmental impact - air quality\n")
    A(_kv(advanced_findings["environment"]))
    A(_fig("environment_01_weather_vs_airquality",
           "Correlation between weather parameters and pollutants"))
    A(_fig("environment_02_pm25_patterns",
           "PM2.5 against temperature, and the most polluted countries"))
    A(_fig("environment_03_epa_index_distribution", "US EPA air-quality index distribution"))
    A("Wind speed and visibility are the mechanical drivers here: pollutants disperse "
      "when it is windy and accumulate in still, humid air, which is why visibility "
      "correlates negatively with particulate matter.\n")

    A("\n### 7.3 Spatial analysis\n")
    A(_kv(advanced_findings["spatial"]))
    A(_fig("spatial_01_world_maps", "Mean temperature and precipitation by city location"))
    A(_fig("spatial_02_latlon_grid", "Mean temperature on a 10 deg x 20 deg grid"))

    A("\n### 7.4 Geographical patterns\n")
    A(_kv(advanced_findings["geography"]))
    A(_fig("geo_01_continent_comparison", "Temperature level and spread by continent"))
    A(_fig("geo_02_continent_monthly", "Monthly mean temperature by continent"))
    A(_fig("geo_03_country_temperature_range", "Countries with the widest temperature range"))
    A("*Continents are inferred from latitude/longitude bounding boxes (see "
      "`src/utils.py::latlon_to_continent`). This is an approximation, adequate for "
      "continent-level aggregation but not for border cases.*\n")

    # ------------------------------------------------------------------
    A("\n## 8. Key insights\n")
    A(f"1. **Persistence is a strong baseline, but beatable.** The naive "
      f"\"tomorrow = today\" forecast reaches MAE {model_summary['naive_MAE']:.2f} degC; "
      f"{model_summary['best_model']} improves on it by "
      f"{model_summary['gain_vs_naive_pct']:.1f}%. Reporting that gain rather than R2 "
      f"alone is what separates a real forecast from an autocorrelation artefact.\n")
    A("2. **Gradient boosting wins on tabular panel data.** Ridge cannot represent the "
      "interaction between latitude, season and momentum; the tree ensembles can.\n")
    A("3. **Latitude and day-of-year explain the climate; lags explain the weather.** "
      "Geography sets the level, recent history sets the deviation.\n")
    A("4. **Anomalies cluster geographically**, which points at station-level data "
      "quality rather than genuine extreme events - worth filtering before any "
      "climate-trend claim.\n")
    A("5. **Air quality is a weather phenomenon as much as an emissions one.** Wind and "
      "visibility dominate the short-term pollutant correlations.\n")
    A("\n> **Caveat.** The repository spans a short window relative to climate "
      "timescales. The trend figures here describe *this sample*, and should not be "
      "read as long-run climate change estimates.\n")

    # ------------------------------------------------------------------
    A("\n## 9. Reproducing this report\n")
    A("```bash\npip install -r requirements.txt\n# set DATA_PATH in config.py\n"
      "python main.py\n```\n")
    A("All figures land in `outputs/figures/`, all tables in `outputs/tables/`, and "
      "this document is regenerated at `outputs/REPORT.md`.\n")

    text = "\n".join(md)
    config.REPORT_PATH.write_text(text, encoding="utf-8")
    info(f"report written -> {config.REPORT_PATH.relative_to(config.PROJECT_ROOT)} "
         f"({len(text):,} characters)")
    return text
