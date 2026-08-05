#!/usr/bin/env python3
"""
Weather Trend Forecasting - end-to-end pipeline.

Tech Assessment for Data Scientists / Analysts (PM Accelerator).
Covers both the BASIC and the ADVANCED tracks:

    1. Load + clean + preprocess       (basic)
    2. Exploratory Data Analysis       (basic)
    3. Anomaly detection               (advanced)
    4. Multi-model forecasting + ensemble + feature importance
                                       (basic + advanced)
    5. Climate / environmental / spatial / geographical analyses
                                       (advanced)
    6. Auto-generated Markdown report  (deliverable)

Run:
    pip install -r requirements.txt
    # point config.DATA_PATH at your copy of GlobalWeatherRepository.csv
    python main.py

Everything is written to ./outputs/ (figures/, tables/, REPORT.md).
"""

from __future__ import annotations

import sys
import time
import traceback

import numpy as np
import pandas as pd

import config
from src import advanced, anomaly, data_prep, eda, forecasting, report
from src.utils import banner, info


def main() -> int:
    t0 = time.time()
    np.random.seed(config.RANDOM_STATE)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 60)
    config.ensure_dirs()

    print("=" * 78)
    print(" WEATHER TREND FORECASTING - Tech Assessment pipeline")
    print(" target :", config.TARGET)
    print(" data   :", config.DATA_PATH or "(auto-detect)")
    print(" output :", config.OUTPUT_DIR)
    print("=" * 78)

    # 1 -------------------------------------------------- data
    raw = data_prep.load_raw()
    clean_df = data_prep.clean(raw)
    clean_df.to_csv(config.OUTPUT_DIR / "cleaned_weather_daily.csv", index=False)
    info(f"clean dataset saved -> outputs/cleaned_weather_daily.csv")

    # 2 -------------------------------------------------- EDA
    eda_findings = eda.run(clean_df)

    # 3 -------------------------------------------------- anomalies
    flagged_df, anomaly_summary = anomaly.run(clean_df)

    # 4 -------------------------------------------------- forecasting
    # models are trained on the clean panel (anomaly flags are diagnostics, not filters)
    leaderboard, model_summary = forecasting.run(clean_df)

    # 5 -------------------------------------------------- advanced analyses
    advanced_findings = advanced.run(flagged_df)

    # 6 -------------------------------------------------- report
    report.build(clean_df, eda_findings, anomaly_summary, model_summary, advanced_findings)

    banner("Done")
    print(leaderboard.to_string(index=False))
    print()
    info(f"best model    : {model_summary['best_model']}")
    info(f"test MAE      : {model_summary['best_MAE']:.3f} degC")
    info(f"vs persistence: {model_summary['gain_vs_naive_pct']:+.1f}%")
    info(f"report        : {config.REPORT_PATH}")
    info(f"total runtime : {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except FileNotFoundError as exc:
        print(f"\n[DATA ERROR] {exc}\n", file=sys.stderr)
        sys.exit(2)
    except Exception:
        traceback.print_exc()
        print("\n[PIPELINE ERROR] see traceback above.", file=sys.stderr)
        sys.exit(1)
