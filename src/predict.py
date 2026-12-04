"""Load the trained pipeline and make one-hour energy-demand predictions."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from .data_utils import MODEL_DIR

def load_model():
    path = MODEL_DIR / "best_model.joblib"
    if not path.exists():
        raise FileNotFoundError("Trained model not found. Run `python -m src.train_model`.")
    return joblib.load(path)

def make_features(date_value, hour, location, charger_type, ac_dc, capacity_kw):
    timestamp = pd.Timestamp(date_value) + pd.Timedelta(hours=int(hour))
    day = timestamp.dayofweek
    return pd.DataFrame([{
        "hour": int(hour),
        "day_of_week": int(day),
        "month": int(timestamp.month),
        "is_weekend": int(day >= 5),
        "hour_sin": float(np.sin(2 * np.pi * int(hour) / 24)),
        "hour_cos": float(np.cos(2 * np.pi * int(hour) / 24)),
        "day_sin": float(np.sin(2 * np.pi * day / 7)),
        "day_cos": float(np.cos(2 * np.pi * day / 7)),
        "charger_capacity_kw": float(capacity_kw),
        "location": str(location),
        "charger_type": str(charger_type),
        "ac_dc": str(ac_dc),
    }])

def predict_demand(model, date_value, hour, location, charger_type, ac_dc, capacity_kw):
    features = make_features(date_value, hour, location, charger_type, ac_dc, capacity_kw)
    prediction = float(model.predict(features)[0])
    return max(0.0, prediction)
