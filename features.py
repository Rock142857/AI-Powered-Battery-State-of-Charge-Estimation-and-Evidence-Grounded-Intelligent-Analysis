from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_BASE = ["Time", "Voltage", "Current", "Temperature"]
LAG_COLS = ["Voltage", "Current", "Temperature", "Power"]
ROLL_COLS = ["Voltage", "Current", "Temperature", "Power"]
LAGS = [1, 5, 10, 20, 50]
ROLL_WINDOWS = [10, 50, 100]


def _safe_dt(df: pd.DataFrame) -> pd.Series:
    dt = df["Time"].diff().fillna(0.0)
    return dt.clip(lower=0.0)


def make_features_one_file(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    dt = _safe_dt(out)
    dt_nonzero = dt.replace(0.0, np.nan)

    out["Power"] = out["Voltage"] * out["Current"]
    out["dV_dt"] = out["Voltage"].diff().fillna(0.0) / dt_nonzero
    out["dI_dt"] = out["Current"].diff().fillna(0.0) / dt_nonzero
    out["dT_dt"] = out["Temperature"].diff().fillna(0.0) / dt_nonzero
    out[["dV_dt", "dI_dt", "dT_dt"]] = out[["dV_dt", "dI_dt", "dT_dt"]].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    out["cum_Ah"] = (out["Current"] * dt).cumsum() / 3600.0
    out["cum_abs_Ah"] = (out["Current"].abs() * dt).cumsum() / 3600.0

    for col in LAG_COLS:
        for lag in LAGS:
            out[f"{col}_lag_{lag}"] = out[col].shift(lag)

    for col in ROLL_COLS:
        for window in ROLL_WINDOWS:
            rolling = out[col].rolling(window=window, min_periods=window)
            out[f"{col}_roll_mean_{window}"] = rolling.mean()
            out[f"{col}_roll_std_{window}"] = rolling.std()
            out[f"{col}_roll_min_{window}"] = rolling.min()
            out[f"{col}_roll_max_{window}"] = rolling.max()

    out = out.dropna().reset_index(drop=True)

    # reduce memory footprint
    float_cols = out.select_dtypes(include=["float64", "int64"]).columns
    out[float_cols] = out[float_cols].astype("float32")
    return out


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    exclude = {"SOC", "file_name"}
    return [c for c in df.columns if c not in exclude]
