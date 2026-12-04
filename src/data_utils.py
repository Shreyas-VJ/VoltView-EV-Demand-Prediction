from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "models"

def find_raw_csv():
    candidates = [
        p for p in DATA_DIR.glob("*.csv")
        if p.name.lower() != "hourly_demand.csv"
    ]
    if not candidates:
        raise FileNotFoundError(
            "No raw CSV found in dataset/. Run `python download_dataset.py` first."
        )
    # Prefer the largest raw CSV if more than one is present.
    return max(candidates, key=lambda p: p.stat().st_size)

def load_hourly_data():
    path = DATA_DIR / "hourly_demand.csv"
    if not path.exists():
        raise FileNotFoundError(
            "Prepared hourly data not found. Run `python -m src.train_model` first."
        )
    return pd.read_csv(path, parse_dates=["timestamp"])
