# SOC Baseline + Tuning Project for TU Berlin drive-cycle dataset (25C)

## Files
- `run_baselines.py`: run Coulomb Counting, Random Forest, and XGBoost baselines.
- `tune_models.py`: hyperparameter search for Random Forest and XGBoost with CSV + plots.
- `src/data_loader.py`: load and validate input CSV files.
- `src/features.py`: feature engineering.
- `src/baselines.py`: models, metrics, and plotting.

## Data split
- Train: files 1 to 8
- Validation: files 9 to 10
- Test: files 11 to 12

## Run baselines
```bash
python run_baselines.py --data_dir data/JY_SOC_25deg --output_dir outputs/baselines
```

## Run tuning
```bash
python tune_models.py --data_dir data/JY_SOC_25deg --output_dir outputs/tuning --max_train_rows 3000
```

## Tuning outputs
- `rf_tuning_results.csv`
- `xgb_tuning_results.csv`
- `best_vs_default_summary.csv`
- `best_params_table.csv`
- `selected_params.json`
- `plots/rf_tuning_heatmap.png`
- `plots/xgb_tuning_heatmap.png`
- `plots/default_vs_best_rmse.png`
