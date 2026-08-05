# Weather Trend Forecasting

**Tech Assessment — Data Scientist / Analyst (PM Accelerator)**

An end-to-end, reproducible pipeline over the
[Global Weather Repository](https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository)
dataset (daily weather for cities worldwide, 40+ features). It covers **both** the
basic and the advanced assessment tracks and finishes by writing a full Markdown
report with every figure and metric embedded.

---

## PM Accelerator Mission

> By making industry-leading tools and education available to individuals from all
> backgrounds, PM Accelerator levels the playing field for future PM leaders.
> Through its non-profit **PMA Kids**, it offers free Product Management education to
> teenagers from underserved families: *"Our mission is to break down financial
> barriers and achieve educational fairness. With the goal of establishing 200 schools
> worldwide over the next 20 years, we aim to empower more kids for a better future in
> their life and career, simultaneously fostering a diverse landscape in the tech
> industry."*

<https://www.pmaccelerator.io/> · <https://www.linkedin.com/school/pmaccelerator/>

---

## Quick start

```bash
# 1. install
pip install -r requirements.txt

# 2. get the data
#    Kaggle: https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository
#    -> GlobalWeatherRepository.csv

# 3. run
python main.py
```

### Where does it look for the CSV?

`DATA_PATH` in `config.py` is `None` by default, which means **auto-detect**. The
pipeline checks, in order:

1. the `WEATHER_CSV` environment variable
2. `DATA_PATH` in `config.py`, if you set it
3. `./data/`, the project folder, the current directory
4. `/kaggle/input/` (so it works unchanged inside a Kaggle notebook)
5. the local **kagglehub** cache, `~/.cache/kagglehub/...`, including the nested
   `versions/<n>/files/` layout
6. as a last resort, `kagglehub.dataset_download(...)` if kagglehub is installed

So the simplest setup is: drop `GlobalWeatherRepository.csv` into `data/` and run.

If you prefer to be explicit, set it and the loader will still be forgiving — it
accepts a folder, and it recovers from a missing `.csv` suffix:

```python
DATA_PATH = r"C:\Users\you\.cache\kagglehub\datasets\nelgiriyewithana\global-weather-repository\versions\1033"
```

Note the `r"..."` prefix on Windows paths, otherwise `\U`, `\n` etc. are read as
escape sequences.

Runtime is roughly **1–3 minutes** on a laptop.

Everything is written to `outputs/`:

```
outputs/
├── REPORT.md                    <- the deliverable, read this first
├── cleaned_weather_daily.csv    <- tidy analysis-ready dataset
├── figures/   (26 PNGs)
└── tables/    (15 CSVs)
```

---

## Project structure

```
weather-trend-forecasting/
├── main.py              orchestrates the 6 stages, prints a progress log
├── config.py            every knob in one place (DATA_PATH, lags, split sizes, ...)
├── requirements.txt
└── src/
    ├── utils.py         logging, figure/table saving, metrics, geo helpers
    ├── data_prep.py     loading, cleaning, feature engineering, time split
    ├── eda.py           exploratory data analysis
    ├── anomaly.py       IsolationForest + de-seasonalised robust z-score
    ├── forecasting.py   4 models + ensemble + feature importance
    ├── advanced.py      climate / environmental / spatial / geographic analyses
    └── report.py        assembles outputs/REPORT.md
```

---

## Methodology

### 1. Data cleaning & preprocessing

| Step | What | Why |
|---|---|---|
| Timestamps | `last_updated` → datetime, unparsable rows dropped, normalised to a daily index | the brief requires `last_updated` as the time axis |
| Duplicates | exact duplicates dropped; multiple intraday readings for one city-day averaged | the source updates several times a day |
| Impossible values | readings outside physical ranges (humidity ∉ [0,100], pressure ∉ [800,1100] mb, …) → `NaN` | sensor errors must not be imputed as real |
| Outliers | winsorised at Q1−3·IQR / Q3+3·IQR **per city** | keeps the time series contiguous; the raw extremes are preserved in a shadow column for the anomaly module |
| Missing values | ffill/bfill inside each city → global median → 0 | weather is strongly autocorrelated, so neighbouring days are the best estimate |
| Short series | cities with < 30 days of history removed | lag features need history |
| Normalisation | `StandardScaler` for Ridge and IsolationForest | penalty- and distance-based methods are scale sensitive |
| Features | calendar (month, day-of-year sin/cos, weekday), geography (continent, climate zone, hemisphere), lags 1/2/3/7/14, rolling mean & std over 3/7/14 days | gives the models seasonality, location and momentum |

### 2. EDA

Global temperature trend with 7- and 30-day rolling means, precipitation over time
and its (zero-inflated) distribution, monthly seasonality boxplots, a correlation
matrix of the core variables, per-variable histograms, and a coldest/warmest country
ranking.

### 3. Anomaly detection (advanced)

Two independent detectors, deliberately answering different questions:

- **IsolationForest** (300 trees, 2 % contamination) on standardised multivariate
  readings — catches implausible *combinations*.
- **De-seasonalised robust z-score** per city (|z| > 3). Each day is compared to a
  centred 31-day rolling median for that city, then a median/MAD z-score is taken of
  the residual. Without de-seasonalising, a plain z-score only ever flags mid-winter
  and mid-summer — that is climate, not anomaly.

Their union is reported, along with the overlap, the per-country anomaly rate, and the
30 most anomalous records.

### 4. Forecasting

One-day-ahead forecast of `temperature_celsius`. **Every predictor is shifted by at
least one day**, so a prediction for day *t* only uses information available at the end
of day *t−1* — no leakage. The split is **chronological**, never random:

```
|<----------- train ----------->|<-- valid -->|<--- test --->|
                                 (ensemble weights only)
```

| Model | Role |
|---|---|
| **Naive (persistence)** | tomorrow = today — the baseline every weather model must beat |
| **Ridge** | linear, on standardised features |
| **RandomForest** | bagged trees |
| **XGBoost** | gradient boosted trees |
| **Ensemble** | inverse-MAE weighted average of the three learners, weights fitted on the validation block |

Metrics: **MAE, RMSE, R², sMAPE**, plus **% MAE improvement over persistence** — the
number that actually matters, because a high R² on an autocorrelated series is
almost free.

> sMAPE is used instead of MAPE because temperatures cross 0 °C, which makes plain
> MAPE diverge.

### 5. Feature importance

Three complementary views, rank-averaged: RandomForest impurity gain, XGBoost split
gain, and model-agnostic **permutation importance** (increase in MAE when a column is
shuffled).

### 6. Unique analyses

- **Climate** — monthly profiles and spread by climate zone, opposite-hemisphere
  seasonality, temperature vs latitude.
- **Environmental impact** — correlation of every weather parameter against every
  air-quality pollutant, PM2.5 patterns, EPA index distribution.
- **Spatial** — world maps of mean temperature and precipitation by city, plus a
  10°×20° gridded heatmap.
- **Geographical** — continent and country comparisons, monthly continent trends,
  most temperature-variable countries.

---

## Design notes & honest caveats

- **Continents are inferred from lat/lon bounding boxes** (`src/utils.py::latlon_to_continent`)
  to avoid an extra dependency. Adequate for continent-level aggregation, not for
  border cases.
- **The repository spans a short window** relative to climate timescales. Trend
  figures describe *this sample*; they are not long-run climate-change estimates.
- **Winsorising happens before modelling, anomaly detection reads the raw values.**
  The two goals conflict — models want a stable series, anomaly detection wants the
  extremes — so the target is kept in both forms.
- **The ensemble weights are fitted on a held-out validation block**, not on the test
  set, so the reported test metrics stay honest.

---

## Requirements

```
numpy, pandas, matplotlib, seaborn, scikit-learn, xgboost
```

Pinned minimums in `requirements.txt`. No GPU, no internet access required at runtime.
