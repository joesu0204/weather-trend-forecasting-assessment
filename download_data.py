"""Download GlobalWeatherRepository.csv from Kaggle into ./data/.

    pip install kagglehub
    python download_data.py

config.py finds the file on its own afterwards, so nothing else needs editing.
"""

import shutil
from pathlib import Path

import kagglehub

folder = Path(kagglehub.dataset_download("nelgiriyewithana/global-weather-repository"))
print("Kaggle cache:", folder)

target = Path(__file__).resolve().parent / "data"
target.mkdir(exist_ok=True)

for csv in folder.rglob("*.csv"):
    shutil.copy2(csv, target / csv.name)
    print("copied ->", target / csv.name)
