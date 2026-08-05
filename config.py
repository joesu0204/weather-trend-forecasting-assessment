"""
Global configuration for the Weather Trend Forecasting project.

The only line you normally need to touch is DATA_PATH.
"""

import os
from pathlib import Path

# --------------------------------------------------------------------------
# 1. DATA
# --------------------------------------------------------------------------
# Set this to your copy of GlobalWeatherRepository.csv and you are done, e.g.
#   DATA_PATH = r"C:\Users\me\Downloads\GlobalWeatherRepository.csv"
#   DATA_PATH = "data/GlobalWeatherRepository.csv"
#
# Leave it as None (the default) and the pipeline finds the file by itself:
# it checks the WEATHER_CSV environment variable, the Kaggle notebook input
# folder, ./data/, the current directory, and the local kagglehub cache.
DATA_PATH = None

# The dataset slug, used for the kagglehub lookup and the download hint.
KAGGLE_DATASET = "nelgiriyewithana/global-weather-repository"
CSV_NAME = "GlobalWeatherRepository.csv"


def _candidate_roots():
    """Directories that are worth searching for the CSV, most likely first."""
    here = Path(__file__).resolve().parent
    roots = [
        here / "data",
        here,
        Path.cwd() / "data",
        Path.cwd(),
        Path("/kaggle/input"),                       # Kaggle notebook
        Path.home() / ".cache" / "kagglehub" / "datasets" / KAGGLE_DATASET,
        Path.home() / ".cache" / "kagglehub",
    ]
    seen, out = set(), []
    for r in roots:
        key = str(r)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def resolve_data_path() -> str:
    """Return a usable path to GlobalWeatherRepository.csv or raise a clear error.

    Order of precedence:
      1. the WEATHER_CSV environment variable
      2. DATA_PATH above, if it is set
      3. automatic search through _candidate_roots()
    """
    explicit = os.environ.get("WEATHER_CSV") or DATA_PATH
    if explicit:
        p = Path(str(explicit).strip().strip('"').strip("'")).expanduser()
        if p.is_file():
            return str(p)
        # a directory was given, or the .csv suffix was forgotten
        if p.is_dir():
            hits = sorted(p.rglob("*.csv"))
            if hits:
                return str(hits[0])
        if p.with_suffix(".csv").is_file():
            return str(p.with_suffix(".csv"))
        raise FileNotFoundError(
            f"DATA_PATH points at something that does not exist:\n    {p}\n\n"
            "Check for a missing '.csv' suffix or a typo, or set DATA_PATH = None "
            "in config.py to let the pipeline search for the file automatically."
        )

    for root in _candidate_roots():
        try:
            if not root.exists():
                continue
            exact = root / CSV_NAME
            if exact.is_file():
                return str(exact)
            # kagglehub nests the file under versions/<n>/[files/]
            hits = sorted(root.rglob(CSV_NAME))
            if hits:
                # highest version number wins
                return str(sorted(hits, key=lambda q: str(q))[-1])
        except (OSError, PermissionError):
            continue

    # last resort: let kagglehub download it, if the user has it installed
    try:
        import kagglehub

        folder = Path(kagglehub.dataset_download(KAGGLE_DATASET))
        hits = sorted(folder.rglob("*.csv"))
        if hits:
            return str(hits[0])
    except Exception:
        pass

    searched = "\n".join(f"    {r}" for r in _candidate_roots())
    raise FileNotFoundError(
        f"Could not find {CSV_NAME}.\n\nSearched:\n{searched}\n\n"
        "Fix it either way:\n"
        f"  a) download the CSV and set DATA_PATH in config.py, or\n"
        f"  b) pip install kagglehub  and run:\n"
        f'     python -c "import kagglehub; print(kagglehub.dataset_download(\'{KAGGLE_DATASET}\'))"\n'
        f"     then paste the printed folder into DATA_PATH.\n\n"
        f"Dataset: https://www.kaggle.com/datasets/{KAGGLE_DATASET}"
    )

# --------------------------------------------------------------------------
# 2. OUTPUT LOCATIONS
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
REPORT_PATH = OUTPUT_DIR / "REPORT.md"

# --------------------------------------------------------------------------
# 3. MODELLING
# --------------------------------------------------------------------------
TARGET = "temperature_celsius"          # variable we forecast
TIME_COL = "last_updated"               # required by the assessment brief
LOCATION_COL = "location_name"

RANDOM_STATE = 42
TEST_SIZE = 0.20                        # fraction of the *time span* held out
VALID_SIZE = 0.15                       # carved out of train, used for ensemble weights
MIN_HISTORY_DAYS = 30                   # drop cities with less history than this
LAGS = [1, 2, 3, 7, 14]                 # autoregressive lags (days)
ROLL_WINDOWS = [3, 7, 14]               # rolling statistics windows (days)

# IsolationForest
ANOMALY_CONTAMINATION = 0.02            # expected share of anomalies
ZSCORE_THRESHOLD = 3.0

# Plotting
FIG_DPI = 120
FIG_SIZE = (11, 6)
TOP_N_COUNTRIES = 15

# --------------------------------------------------------------------------
# 4. PM ACCELERATOR (required on the deliverable)
# --------------------------------------------------------------------------
PM_ACCELERATOR_MISSION = (
    "**PM Accelerator Mission** - By making industry-leading tools and education "
    "available to individuals from all backgrounds, PM Accelerator levels the playing "
    "field for future PM leaders. Through its non-profit *PMA Kids*, it offers free "
    "Product Management education to teenagers from underserved families: \"Our mission "
    "is to break down financial barriers and achieve educational fairness. With the goal "
    "of establishing 200 schools worldwide over the next 20 years, we aim to empower more "
    "kids for a better future in their life and career, simultaneously fostering a diverse "
    "landscape in the tech industry.\"\n\n"
    "Learn more: https://www.pmaccelerator.io/  |  "
    "https://www.linkedin.com/school/pmaccelerator/"
)


def ensure_dirs() -> None:
    """Create every output folder if it does not exist yet."""
    for d in (OUTPUT_DIR, FIGURE_DIR, TABLE_DIR):
        d.mkdir(parents=True, exist_ok=True)
