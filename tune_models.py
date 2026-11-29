from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_baselines import TRAIN_FILES, VAL_FILES, TEST_FILES, build_feature_dataset
from src.baselines import evaluate_predictions, maybe_subsample, train_random_forest, train_xgboost
from src.data_loader import load_folder, pick_files
from src.features import get_feature_columns

# Defaults used in the updated reproducible project
RF_DEFAULT = {
    "n_estimators": 30,
    "max_depth": 8,
    "min_samples_leaf": 5,
    "n_jobs": 1,
    "random_state": 42,
}

XGB_DEFAULT = {
    "objective": "reg:squarederror",
    "n_estimators": 100,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "n_jobs": 1,
    "random_state": 42,
    "tree_method": "hist",
}


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def prepare_datasets(data_dir: str | Path, max_train_rows: int):
    all_frames = load_folder(data_dir)
    train_frames = pick_files(all_frames, TRAIN_FILES)
    val_frames = pick_files(all_frames, VAL_FILES)
    test_frames = pick_files(all_frames, TEST_FILES)

    train_feat = build_feature_dataset(train_frames)
    val_feat = build_feature_dataset(val_frames)
    test_feat = build_feature_dataset(test_frames)
    feature_cols = get_feature_columns(train_feat)

    X_train = train_feat[feature_cols]
    y_train = train_feat["SOC"]
    X_val = val_feat[feature_cols]
    y_val = val_feat["SOC"]
    X_test = test_feat[feature_cols]
    y_test = test_feat["SOC"]

    X_train_small, y_train_small = maybe_subsample(X_train, y_train, max_rows=max_train_rows)
    return {
        "train_feat": train_feat,
        "test_feat": test_feat,
        "feature_cols": feature_cols,
        "X_train": X_train_small,
        "y_train": y_train_small,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
    }


def rf_grid():
    grid = {
        "n_estimators": [30, 50],
        "max_depth": [8, 10, 12],
        "min_samples_leaf": [2, 5],
    }
    keys = list(grid)
    for values in product(*[grid[k] for k in keys]):
        yield dict(zip(keys, values))


def xgb_grid():
    grid = {
        "n_estimators": [100, 200],
        "max_depth": [4, 6],
        "learning_rate": [0.03, 0.05, 0.08],
        "subsample": [0.8],
        "colsample_bytree": [0.8],
        "reg_lambda": [1.0, 2.0],
    }
    keys = list(grid)
    for values in product(*[grid[k] for k in keys]):
        yield dict(zip(keys, values))


def evaluate_model(model_name: str, params: dict, X_train, y_train, X_val, y_val, X_test, y_test) -> dict:
    if model_name == "RandomForest":
        model = train_random_forest(X_train, y_train, **params)
    elif model_name == "XGBoost":
        model = train_xgboost(X_train, y_train, **params)
    else:
        raise ValueError(model_name)

    val_pred = np.clip(model.predict(X_val), 0.0, 1.0)
    test_pred = np.clip(model.predict(X_test), 0.0, 1.0)
    val_metrics = evaluate_predictions(y_val, val_pred)
    test_metrics = evaluate_predictions(y_test, test_pred)

    return {
        **params,
        "val_mae_pct": val_metrics["mae_pct"],
        "val_rmse_pct": val_metrics["rmse_pct"],
        "test_mae_pct": test_metrics["mae_pct"],
        "test_rmse_pct": test_metrics["rmse_pct"],
    }


def make_heatmap(df: pd.DataFrame, row_key: str, col_key: str, title: str, out_file: Path):
    pivot_source = df.groupby([row_key, col_key], as_index=False)["val_rmse_pct"].min()
    table = pivot_source.pivot(index=row_key, columns=col_key, values="val_rmse_pct").sort_index()

    plt.figure(figsize=(6.2, 4.6))
    plt.imshow(table.values, aspect="auto")
    plt.colorbar(label="Validation RMSE (%)")
    plt.xticks(range(len(table.columns)), [f"{c}" if not isinstance(c, float) else f"{c:.2f}" for c in table.columns])
    plt.yticks(range(len(table.index)), table.index)
    plt.xlabel(col_key)
    plt.ylabel(row_key)
    plt.title(title)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            plt.text(j, i, f"{table.values[i, j]:.3f}", ha="center", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_file, dpi=180)
    plt.close()


def make_default_vs_best_plot(compare_df: pd.DataFrame, out_file: Path):
    models = ["RandomForest", "XGBoost"]
    x = np.arange(len(models))
    width = 0.17

    plt.figure(figsize=(7.6, 4.8))
    for i, metric in enumerate(["val_rmse_pct", "test_rmse_pct"]):
        default_vals = [compare_df[(compare_df["model"] == m) & (compare_df["setting"] == "default")][metric].iloc[0] for m in models]
        best_vals = [compare_df[(compare_df["model"] == m) & (compare_df["setting"] == "best")][metric].iloc[0] for m in models]
        plt.bar(x + (i * 2 - 1.5) * width, default_vals, width=width, label=f"Default {'val' if i == 0 else 'test'}")
        plt.bar(x + (i * 2 - 0.5) * width, best_vals, width=width, label=f"Best {'val' if i == 0 else 'test'}")

    plt.xticks(x, models)
    plt.ylabel("RMSE (%)")
    plt.title("Default vs tuned parameters")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_file, dpi=180)
    plt.close()


def make_prediction_plot(df: pd.DataFrame, pred_col: str, title: str, out_file: Path):
    plt.figure(figsize=(7.6, 3.8))
    plt.plot(df["Time"].to_numpy(), df["SOC"].to_numpy(), label="Reference SOC")
    plt.plot(df["Time"].to_numpy(), df[pred_col].to_numpy(), label=title)
    plt.xlabel("Time (s)")
    plt.ylabel("SOC")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_file, dpi=180)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/JY_SOC_25deg")
    parser.add_argument("--output_dir", type=str, default="outputs/tuning")
    parser.add_argument("--max_train_rows", type=int, default=3000)
    args = parser.parse_args()

    out_dir = ensure_dir(args.output_dir)
    plots_dir = ensure_dir(out_dir / "plots")
    bundle = prepare_datasets(args.data_dir, args.max_train_rows)
    X_train = bundle["X_train"]
    y_train = bundle["y_train"]
    X_val = bundle["X_val"]
    y_val = bundle["y_val"]
    X_test = bundle["X_test"]
    y_test = bundle["y_test"]

    rf_rows = []
    for params in rf_grid():
        result = evaluate_model("RandomForest", {**params, "n_jobs": 1}, X_train, y_train, X_val, y_val, X_test, y_test)
        rf_rows.append(result)
        print("RF", params, f"val_rmse={result['val_rmse_pct']:.3f}%", f"test_rmse={result['test_rmse_pct']:.3f}%")
    rf_df = pd.DataFrame(rf_rows).sort_values("val_rmse_pct").reset_index(drop=True)
    rf_df.to_csv(out_dir / "rf_tuning_results.csv", index=False)

    xgb_rows = []
    for params in xgb_grid():
        result = evaluate_model("XGBoost", {**params, "n_jobs": 1}, X_train, y_train, X_val, y_val, X_test, y_test)
        xgb_rows.append(result)
        print("XGB", params, f"val_rmse={result['val_rmse_pct']:.3f}%", f"test_rmse={result['test_rmse_pct']:.3f}%")
    xgb_df = pd.DataFrame(xgb_rows).sort_values("val_rmse_pct").reset_index(drop=True)
    xgb_df.to_csv(out_dir / "xgb_tuning_results.csv", index=False)

    rf_default_row = rf_df[(rf_df["n_estimators"] == RF_DEFAULT["n_estimators"]) & (rf_df["max_depth"] == RF_DEFAULT["max_depth"]) & (rf_df["min_samples_leaf"] == RF_DEFAULT["min_samples_leaf"])].iloc[0].to_dict()
    xgb_default_row = xgb_df[(xgb_df["n_estimators"] == XGB_DEFAULT["n_estimators"]) & (xgb_df["max_depth"] == XGB_DEFAULT["max_depth"]) & (xgb_df["learning_rate"] == XGB_DEFAULT["learning_rate"]) & (xgb_df["reg_lambda"] == XGB_DEFAULT["reg_lambda"])].iloc[0].to_dict()
    rf_best = rf_df.iloc[0].to_dict()
    xgb_best = xgb_df.iloc[0].to_dict()

    compare_df = pd.DataFrame([
        {"model": "RandomForest", "setting": "default", **rf_default_row},
        {"model": "RandomForest", "setting": "best", **rf_best},
        {"model": "XGBoost", "setting": "default", **xgb_default_row},
        {"model": "XGBoost", "setting": "best", **xgb_best},
    ])
    compare_df.to_csv(out_dir / "best_vs_default_summary.csv", index=False)

    best_params_df = pd.DataFrame([
        {
            "model": "RandomForest",
            "default_params": json.dumps({k: RF_DEFAULT[k] for k in ["n_estimators", "max_depth", "min_samples_leaf"]}, sort_keys=True),
            "best_params": json.dumps({k: int(rf_best[k]) for k in ["n_estimators", "max_depth", "min_samples_leaf"]}, sort_keys=True),
            "default_val_rmse_pct": rf_default_row["val_rmse_pct"],
            "best_val_rmse_pct": rf_best["val_rmse_pct"],
            "default_test_rmse_pct": rf_default_row["test_rmse_pct"],
            "best_test_rmse_pct": rf_best["test_rmse_pct"],
        },
        {
            "model": "XGBoost",
            "default_params": json.dumps({k: XGB_DEFAULT[k] for k in ["n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree", "reg_lambda"]}, sort_keys=True),
            "best_params": json.dumps({
                "n_estimators": int(xgb_best["n_estimators"]),
                "max_depth": int(xgb_best["max_depth"]),
                "learning_rate": float(xgb_best["learning_rate"]),
                "subsample": float(xgb_best["subsample"]),
                "colsample_bytree": float(xgb_best["colsample_bytree"]),
                "reg_lambda": float(xgb_best["reg_lambda"]),
            }, sort_keys=True),
            "default_val_rmse_pct": xgb_default_row["val_rmse_pct"],
            "best_val_rmse_pct": xgb_best["val_rmse_pct"],
            "default_test_rmse_pct": xgb_default_row["test_rmse_pct"],
            "best_test_rmse_pct": xgb_best["test_rmse_pct"],
        },
    ])
    best_params_df.to_csv(out_dir / "best_params_table.csv", index=False)

    results_summary = pd.DataFrame([
        {"model": "RandomForest", "setting": "default", "val_rmse_pct": rf_default_row["val_rmse_pct"], "test_rmse_pct": rf_default_row["test_rmse_pct"]},
        {"model": "RandomForest", "setting": "tuned", "val_rmse_pct": rf_best["val_rmse_pct"], "test_rmse_pct": rf_best["test_rmse_pct"]},
        {"model": "XGBoost", "setting": "default", "val_rmse_pct": xgb_default_row["val_rmse_pct"], "test_rmse_pct": xgb_default_row["test_rmse_pct"]},
        {"model": "XGBoost", "setting": "tuned", "val_rmse_pct": xgb_best["val_rmse_pct"], "test_rmse_pct": xgb_best["test_rmse_pct"]},
    ])
    results_summary.to_csv(out_dir / "results_summary.csv", index=False)

    with open(out_dir / "selected_params.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "RandomForest_default": {k: RF_DEFAULT[k] for k in ["n_estimators", "max_depth", "min_samples_leaf"]},
                "RandomForest_best": {k: int(rf_best[k]) for k in ["n_estimators", "max_depth", "min_samples_leaf"]},
                "XGBoost_default": {k: XGB_DEFAULT[k] for k in ["n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree", "reg_lambda"]},
                "XGBoost_best": {
                    "n_estimators": int(xgb_best["n_estimators"]),
                    "max_depth": int(xgb_best["max_depth"]),
                    "learning_rate": float(xgb_best["learning_rate"]),
                    "subsample": float(xgb_best["subsample"]),
                    "colsample_bytree": float(xgb_best["colsample_bytree"]),
                    "reg_lambda": float(xgb_best["reg_lambda"]),
                },
            },
            f,
            indent=2,
        )

    make_heatmap(rf_df, "max_depth", "n_estimators", "Random Forest tuning heatmap", plots_dir / "rf_tuning_heatmap.png")
    make_heatmap(xgb_df, "max_depth", "learning_rate", "XGBoost tuning heatmap", plots_dir / "xgb_tuning_heatmap.png")
    make_default_vs_best_plot(compare_df, plots_dir / "default_vs_best_rmse.png")

    # Example prediction curves on one held-out test cycle
    test_feat = bundle["test_feat"].copy()
    feature_cols = bundle["feature_cols"]
    rf_default_model = train_random_forest(X_train, y_train, **{k: RF_DEFAULT[k] for k in ["n_estimators", "max_depth", "min_samples_leaf", "n_jobs"]})
    rf_best_model = train_random_forest(X_train, y_train, n_estimators=int(rf_best["n_estimators"]), max_depth=int(rf_best["max_depth"]), min_samples_leaf=int(rf_best["min_samples_leaf"]), n_jobs=1)
    xgb_default_model = train_xgboost(X_train, y_train, **{k: XGB_DEFAULT[k] for k in ["n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree", "reg_lambda", "n_jobs", "objective", "random_state", "tree_method"]})
    xgb_best_model = train_xgboost(
        X_train,
        y_train,
        n_estimators=int(xgb_best["n_estimators"]),
        max_depth=int(xgb_best["max_depth"]),
        learning_rate=float(xgb_best["learning_rate"]),
        subsample=float(xgb_best["subsample"]),
        colsample_bytree=float(xgb_best["colsample_bytree"]),
        reg_lambda=float(xgb_best["reg_lambda"]),
        n_jobs=1,
        objective="reg:squarederror",
        random_state=42,
        tree_method="hist",
    )
    test_feat["rf_default"] = np.clip(rf_default_model.predict(test_feat[feature_cols]), 0.0, 1.0)
    test_feat["rf_tuned"] = np.clip(rf_best_model.predict(test_feat[feature_cols]), 0.0, 1.0)
    test_feat["xgb_default"] = np.clip(xgb_default_model.predict(test_feat[feature_cols]), 0.0, 1.0)
    test_feat["xgb_tuned"] = np.clip(xgb_best_model.predict(test_feat[feature_cols]), 0.0, 1.0)
    octbc = test_feat[test_feat["file_name"] == "12_OCTBC_25deg.csv"]
    make_prediction_plot(octbc, "rf_default", "Random Forest default on 12_OCTBC", plots_dir / "rf_default_12_OCTBC_25deg.png")
    make_prediction_plot(octbc, "rf_tuned", "Random Forest tuned on 12_OCTBC", plots_dir / "rf_tuned_12_OCTBC_25deg.png")
    make_prediction_plot(octbc, "xgb_default", "XGBoost default on 12_OCTBC", plots_dir / "xgb_default_12_OCTBC_25deg.png")
    make_prediction_plot(octbc, "xgb_tuned", "XGBoost tuned on 12_OCTBC", plots_dir / "xgb_tuned_12_OCTBC_25deg.png")

    print(f"Done. Outputs saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
