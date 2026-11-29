from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, max_error

try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None


def infer_cc_sign(frames: dict[str, pd.DataFrame]) -> float:
    scores = []
    for df in frames.values():
        dsoc = df["SOC"].diff()
        mask = dsoc.notna() & df["Current"].notna()
        if mask.sum() < 10:
            continue
        corr = np.corrcoef(df.loc[mask, "Current"], dsoc.loc[mask])[0, 1]
        if np.isfinite(corr):
            scores.append(corr)
    if not scores:
        return -1.0
    avg_corr = float(np.nanmean(scores))
    return +1.0 if avg_corr > 0 else -1.0


def coulomb_count_soc(df: pd.DataFrame, capacity_ah: float = 4.93, sign: float = -1.0) -> np.ndarray:
    current = df["Current"].to_numpy()
    dt = df["Time"].diff().fillna(0.0).clip(lower=0.0).to_numpy()
    soc0 = float(df["SOC"].iloc[0])
    soc_hat = soc0 + sign * np.cumsum(current * dt) / (3600.0 * capacity_ah)
    return np.clip(soc_hat, 0.0, 1.0)


def maybe_subsample(X: pd.DataFrame, y: pd.Series, max_rows: int = 200000, random_state: int = 42):
    if len(X) <= max_rows:
        return X, y
    rng = np.random.default_rng(random_state)
    idx = np.sort(rng.choice(len(X), size=max_rows, replace=False))
    return X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)


def train_random_forest(X: pd.DataFrame, y: pd.Series, **kwargs):
    params = dict(
        n_estimators=30,
        max_depth=8,
        min_samples_leaf=5,
        n_jobs=1,
        random_state=42,
    )
    params.update(kwargs)
    model = RandomForestRegressor(**params)
    model.fit(X, y)
    return model


def train_xgboost(X: pd.DataFrame, y: pd.Series, **kwargs):
    if XGBRegressor is None:
        raise ImportError("xgboost is not installed")
    params = dict(
        objective="reg:squarederror",
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.0,
        reg_lambda=1.0,
        random_state=42,
        tree_method="hist",
        n_jobs=1,
    )
    params.update(kwargs)
    model = XGBRegressor(**params)
    model.fit(X, y)
    return model


def evaluate_predictions(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    mxe = max_error(y_true, y_pred)
    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "max_error": float(mxe),
        "mae_pct": float(mae * 100.0),
        "rmse_pct": float(rmse * 100.0),
        "max_error_pct": float(mxe * 100.0),
    }


def evaluate_by_file(df: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    rows = []
    for file_name, g in df.groupby("file_name"):
        metrics = evaluate_predictions(g["SOC"], g[pred_col])
        rows.append({"file_name": file_name, **metrics})
    return pd.DataFrame(rows).sort_values("file_name").reset_index(drop=True)


def plot_predictions(df: pd.DataFrame, pred_col: str, out_dir: str | Path, prefix: str) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for file_name, g in df.groupby("file_name"):
        plt.figure(figsize=(8, 4.5))
        plt.plot(g["Time"].to_numpy(), g["SOC"].to_numpy(), label="Reference SOC")
        plt.plot(g["Time"].to_numpy(), g[pred_col].to_numpy(), label=pred_col)
        plt.xlabel("Time (s)")
        plt.ylabel("SOC")
        plt.title(f"{prefix} - {file_name}")
        plt.legend()
        plt.tight_layout()
        safe_name = file_name.replace('.csv','').replace('/','_')
        plt.savefig(out_dir / f"{prefix}_{safe_name}.png", dpi=160)
        plt.close()
