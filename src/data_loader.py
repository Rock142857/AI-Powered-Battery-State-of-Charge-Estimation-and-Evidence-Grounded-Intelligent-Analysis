from __future__ import annotations

from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = ["Time", "Voltage", "Current", "Temperature", "SOC"]


def load_csv_file(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} missing required columns: {missing}")
    df = df[REQUIRED_COLUMNS].copy()
    df = df.sort_values("Time").reset_index(drop=True)
    return df


def load_folder(folder: str | Path) -> dict[str, pd.DataFrame]:
    folder = Path(folder)
    files = sorted(folder.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {folder}")
    return {f.name: load_csv_file(f) for f in files}


def pick_files(all_frames: dict[str, pd.DataFrame], file_names: list[str]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for name in file_names:
        if name not in all_frames:
            raise KeyError(f"Expected file not found: {name}")
        out[name] = all_frames[name]
    return out
