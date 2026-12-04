"""Clean raw session records and aggregate energy demand into charger-hour rows."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from .data_utils import DATA_DIR, find_raw_csv

def _normalise_columns(df):
    df = df.copy()
    df.columns = [
        re.sub(r"[^a-z0-9]", "", str(c).strip().lower())
        for c in df.columns
    ]
    return df

def _numeric(series):
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False).str.extract(r"(-?\d+(?:\.\d+)?)", expand=False),
        errors="coerce"
    )

def _parse_start_datetime(df):
    # The original paper's CSV schema contains the typo "SrartDatetime".
    for candidate in ("srartdatetime", "startdatetime", "startdateTime".lower()):
        if candidate in df.columns:
            parsed = pd.to_datetime(df[candidate], errors="coerce")
            if parsed.notna().any():
                return parsed

    if "startday" in df.columns and "starttime" in df.columns:
        combined = df["startday"].astype(str).str.strip() + " " + df["starttime"].astype(str).str.strip()
        parsed = pd.to_datetime(combined, errors="coerce")
        if parsed.notna().any():
            return parsed

    raise ValueError(
        "Could not identify a start datetime column. Expected SrartDatetime/StartDatetime "
        "or a combination of StartDay and StartTime."
    )

def prepare_hourly_data(csv_path=None):
    csv_path = Path(csv_path) if csv_path else find_raw_csv()
    raw = pd.read_csv(csv_path, low_memory=False)
    df = _normalise_columns(raw)

    required = {"demand"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(sorted(missing))}")

    df["timestamp"] = _parse_start_datetime(df)
    df["demand"] = _numeric(df["demand"])

    # Dataset demand is the session's energy demand; invalid/non-positive rows are removed.
    df = df.dropna(subset=["timestamp", "demand"])
    df = df[df["demand"] > 0].copy()

    if "chargerid" not in df.columns:
        df["chargerid"] = "unknown_charger"
    if "location" not in df.columns:
        df["location"] = "Unknown"
    if "chargertype" not in df.columns:
        df["chargertype"] = "Unknown"
    if "chargeracdc" not in df.columns:
        df["chargeracdc"] = "Unknown"
    if "chargercapacity" not in df.columns:
        df["chargercapacity"] = np.nan

    df["chargerid"] = df["chargerid"].fillna("unknown_charger").astype(str)
    for col in ("location", "chargertype", "chargeracdc"):
        df[col] = df[col].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
    df["chargercapacity"] = _numeric(df["chargercapacity"])

    # Aggregate sessions to one row per charger and hour.
    df["timestamp"] = df["timestamp"].dt.floor("h")
    hourly = (
        df.groupby(["chargerid", "timestamp"], as_index=False)
          .agg(
              demand_kwh=("demand", "sum"),
              location=("location", "first"),
              charger_type=("chargertype", "first"),
              ac_dc=("chargeracdc", "first"),
              charger_capacity_kw=("chargercapacity", "median"),
              session_count=("demand", "size"),
          )
    )

    hourly = hourly[hourly["demand_kwh"] > 0].copy()
    hourly["hour"] = hourly["timestamp"].dt.hour
    hourly["day_of_week"] = hourly["timestamp"].dt.dayofweek
    hourly["month"] = hourly["timestamp"].dt.month
    hourly["is_weekend"] = (hourly["day_of_week"] >= 5).astype(int)
    hourly["hour_sin"] = np.sin(2 * np.pi * hourly["hour"] / 24)
    hourly["hour_cos"] = np.cos(2 * np.pi * hourly["hour"] / 24)
    hourly["day_sin"] = np.sin(2 * np.pi * hourly["day_of_week"] / 7)
    hourly["day_cos"] = np.cos(2 * np.pi * hourly["day_of_week"] / 7)

    capacity_median = hourly["charger_capacity_kw"].median()
    if pd.isna(capacity_median):
        capacity_median = 7.0
    hourly["charger_capacity_kw"] = hourly["charger_capacity_kw"].fillna(capacity_median)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    output = DATA_DIR / "hourly_demand.csv"
    hourly.to_csv(output, index=False)
    return hourly, {
        "raw_rows": int(len(raw)),
        "clean_sessions": int(len(df)),
        "hourly_records": int(len(hourly)),
        "stations": int(hourly["chargerid"].nunique()),
        "start_date": str(hourly["timestamp"].min()),
        "end_date": str(hourly["timestamp"].max()),
        "locations": sorted(hourly["location"].dropna().unique().tolist()),
        "charger_types": sorted(hourly["charger_type"].dropna().unique().tolist()),
        "ac_dc_types": sorted(hourly["ac_dc"].dropna().unique().tolist()),
        "median_capacity": float(capacity_median),
    }
