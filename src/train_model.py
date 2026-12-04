"""Train and compare regression models using a chronological hold-out test set."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    confusion_matrix, accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data_utils import MODEL_DIR
from .preprocessing import prepare_hourly_data

TARGET = "demand_kwh"
NUMERIC = [
    "hour", "day_of_week", "month", "is_weekend",
    "hour_sin", "hour_cos", "day_sin", "day_cos",
    "charger_capacity_kw",
]
CATEGORICAL = ["location", "charger_type", "ac_dc"]

def build_pipeline(model):
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC),
        ("categorical", categorical_pipe, CATEGORICAL),
    ])
    return Pipeline([("preprocessor", preprocessor), ("model", model)])

def main():
    print("Preparing hourly demand data...")
    hourly, dataset_info = prepare_hourly_data()
    hourly = hourly.sort_values("timestamp").reset_index(drop=True)

    if len(hourly) < 30:
        raise ValueError("Not enough hourly records to train. Check the selected CSV.")

    # Chronological split avoids training on later timestamps and testing on earlier ones.
    unique_times = np.sort(hourly["timestamp"].dropna().unique())
    split_time = unique_times[int(len(unique_times) * 0.80)]
    train_df = hourly[hourly["timestamp"] < split_time].copy()
    test_df = hourly[hourly["timestamp"] >= split_time].copy()

    X_train = train_df[NUMERIC + CATEGORICAL]
    y_train = train_df[TARGET]
    X_test = test_df[NUMERIC + CATEGORICAL]
    y_test = test_df[TARGET]

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=120, max_depth=18, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=120, learning_rate=0.05, max_depth=3,
            loss="huber", random_state=42
        ),
    }

    results = {}
    fitted = {}
    for name, estimator in candidates.items():
        print(f"Training {name}...")
        pipeline = build_pipeline(estimator)
        pipeline.fit(X_train, y_train)
        predictions = np.maximum(0, pipeline.predict(X_test))
        rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
        results[name] = {
            "MAE": float(mean_absolute_error(y_test, predictions)),
            "RMSE": rmse,
            "R2": float(r2_score(y_test, predictions)),
        }
        fitted[name] = pipeline
        print(f"  MAE={results[name]['MAE']:.3f} | RMSE={rmse:.3f} | R²={results[name]['R2']:.3f}")

    best_name = min(results, key=lambda name: results[name]["MAE"])
    best_predictions = np.maximum(0, fitted[best_name].predict(X_test))

    # Create a transparent high-demand vs normal-demand evaluation view.
    # The cutoff is learned from training data only to avoid test-data leakage.
    demand_threshold = float(y_train.quantile(0.75))
    y_test_high = (y_test.to_numpy() >= demand_threshold).astype(int)
    predicted_scores = np.asarray(best_predictions, dtype=float)
    y_pred_high = (predicted_scores >= demand_threshold).astype(int)

    cm = confusion_matrix(y_test_high, y_pred_high, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    specificity = float(tn / (tn + fp)) if (tn + fp) else None
    class_metrics = {
        "demand_threshold_kwh": demand_threshold,
        "accuracy": float(accuracy_score(y_test_high, y_pred_high)),
        "precision": float(precision_score(y_test_high, y_pred_high, zero_division=0)),
        "recall": float(recall_score(y_test_high, y_pred_high, zero_division=0)),
        "specificity": specificity,
        "f1_score": float(f1_score(y_test_high, y_pred_high, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "roc_auc": None,
        "roc_curve": None,
    }
    if len(np.unique(y_test_high)) == 2:
        fpr, tpr, thresholds = roc_curve(y_test_high, predicted_scores)
        class_metrics["roc_auc"] = float(roc_auc_score(y_test_high, predicted_scores))
        # Store compact curve coordinates for the dashboard.
        class_metrics["roc_curve"] = {
            "fpr": [float(v) for v in fpr],
            "tpr": [float(v) for v in tpr],
        }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[best_name], MODEL_DIR / "best_model.joblib")

    metadata = {
        "best_model": best_name,
        "metrics": results,
        "classification_metrics": class_metrics,
        "dataset": dataset_info,
        "features": NUMERIC + CATEGORICAL,
        "target": TARGET,
        "target_description": "Hourly energy demand per charger, in kWh",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "test_start": str(test_df["timestamp"].min()),
        "test_end": str(test_df["timestamp"].max()),
    }
    (MODEL_DIR / "model_metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nBest model: {best_name}")
    print(f"Saved model to: {MODEL_DIR / 'best_model.joblib'}")
    print(f"Saved metrics to: {MODEL_DIR / 'model_metrics.json'}")
    print("Next run: streamlit run dashboard/app.py")

if __name__ == "__main__":
    main()
