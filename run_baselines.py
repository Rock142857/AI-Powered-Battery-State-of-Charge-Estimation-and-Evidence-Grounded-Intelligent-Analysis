from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.baselines import (
    coulomb_count_soc,
    evaluate_by_file,
    evaluate_predictions,
    infer_cc_sign,
    maybe_subsample,
    plot_predictions,
    train_random_forest,
    train_xgboost,
)
from src.data_loader import load_folder, pick_files
from src.features import get_feature_columns, make_features_one_file

TRAIN_FILES = [
    "1_BCDC_25deg.csv",
    "2_LA92_25deg.csv",
    "3_HHDDT_25deg.csv",
    "4_CSHVC_25deg.csv",
    "5_FTP-72_25deg.csv",
    "6_FTP-75_25deg.csv",
    "7_HWFET_25deg.csv",
    "8_IM_25deg.csv",
]
VAL_FILES = ["9_US06_25deg.csv", "10_PDTCB_25deg.csv"]
TEST_FILES = ["11_PDMHC_25deg.csv", "12_OCTBC_25deg.csv"]


def build_feature_dataset(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for file_name, df in frames.items():
        feat = make_features_one_file(df)
        feat["file_name"] = file_name
        rows.append(feat)
    return pd.concat(rows, axis=0, ignore_index=True)


def save_metrics(name: str, split_name: str, y_true, y_pred, out_dir: Path) -> None:
    metrics = evaluate_predictions(y_true, y_pred)
    metrics_df = pd.DataFrame([{**metrics, "model": name, "split": split_name}])
    metrics_df.to_csv(out_dir / f"metrics_{name}_{split_name}.csv", index=False)


def print_metrics(name: str, split_name: str, y_true, y_pred) -> None:
    metrics = evaluate_predictions(y_true, y_pred)
    print(
        f"[{name} | {split_name}] "
        f"MAE={metrics['mae_pct']:.3f}%  "
        f"RMSE={metrics['rmse_pct']:.3f}%  "
        f"MaxE={metrics['max_error_pct']:.3f}%"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/JY_SOC_25deg")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--max_train_rows", type=int, default=3000)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_frames = load_folder(args.data_dir)
    train_frames = pick_files(all_frames, TRAIN_FILES)
    val_frames = pick_files(all_frames, VAL_FILES)
    test_frames = pick_files(all_frames, TEST_FILES)

    print("Loaded files:")
    print(f"  train={len(train_frames)}  val={len(val_frames)}  test={len(test_frames)}")

    cc_sign = infer_cc_sign(train_frames)
    print(f"Inferred Coulomb-counting sign: {cc_sign:+.1f}")

    for split_name, split_frames in [("val", val_frames), ("test", test_frames)]:
        cc_rows = []
        for file_name, df in split_frames.items():
            tmp = df.copy()
            tmp["SOC_pred_cc"] = coulomb_count_soc(tmp, capacity_ah=4.93, sign=cc_sign)
            tmp["file_name"] = file_name
            cc_rows.append(tmp)
        cc_df = pd.concat(cc_rows, ignore_index=True)
        print_metrics("CoulombCounting", split_name, cc_df["SOC"], cc_df["SOC_pred_cc"])
        save_metrics("CoulombCounting", split_name, cc_df["SOC"], cc_df["SOC_pred_cc"], out_dir)
        evaluate_by_file(cc_df, "SOC_pred_cc").to_csv(out_dir / f"per_file_CoulombCounting_{split_name}.csv", index=False)
        plot_predictions(cc_df, "SOC_pred_cc", out_dir / "plots", f"CoulombCounting_{split_name}")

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

    X_train_small, y_train_small = maybe_subsample(X_train, y_train, max_rows=args.max_train_rows)
    print(f"Training rows used for RF/XGB: {len(X_train_small)} / {len(X_train)}")

    rf = train_random_forest(X_train_small, y_train_small)
    val_feat["SOC_pred_rf"] = rf.predict(X_val).clip(0.0, 1.0)
    test_feat["SOC_pred_rf"] = rf.predict(X_test).clip(0.0, 1.0)

    print_metrics("RandomForest", "val", y_val, val_feat["SOC_pred_rf"])
    print_metrics("RandomForest", "test", y_test, test_feat["SOC_pred_rf"])
    save_metrics("RandomForest", "val", y_val, val_feat["SOC_pred_rf"], out_dir)
    save_metrics("RandomForest", "test", y_test, test_feat["SOC_pred_rf"], out_dir)
    evaluate_by_file(val_feat, "SOC_pred_rf").to_csv(out_dir / "per_file_RandomForest_val.csv", index=False)
    evaluate_by_file(test_feat, "SOC_pred_rf").to_csv(out_dir / "per_file_RandomForest_test.csv", index=False)
    plot_predictions(test_feat, "SOC_pred_rf", out_dir / "plots", "RandomForest_test")

    xgb = train_xgboost(X_train_small, y_train_small)
    val_feat["SOC_pred_xgb"] = xgb.predict(X_val).clip(0.0, 1.0)
    test_feat["SOC_pred_xgb"] = xgb.predict(X_test).clip(0.0, 1.0)

    print_metrics("XGBoost", "val", y_val, val_feat["SOC_pred_xgb"])
    print_metrics("XGBoost", "test", y_test, test_feat["SOC_pred_xgb"])
    save_metrics("XGBoost", "val", y_val, val_feat["SOC_pred_xgb"], out_dir)
    save_metrics("XGBoost", "test", y_test, test_feat["SOC_pred_xgb"], out_dir)
    evaluate_by_file(val_feat, "SOC_pred_xgb").to_csv(out_dir / "per_file_XGBoost_val.csv", index=False)
    evaluate_by_file(test_feat, "SOC_pred_xgb").to_csv(out_dir / "per_file_XGBoost_test.csv", index=False)
    plot_predictions(test_feat, "SOC_pred_xgb", out_dir / "plots", "XGBoost_test")

    print(f"Done. Results saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
