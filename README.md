# Spatiotemporal Daily PM2.5 Forecasting in the Mediterranean Basin

Complete end-to-end Master 1 AI & Data Science mini project covering **Part 1 (Steps 1–8: Dataset Audit, Cleaning, Leakage-Free Preprocessing, Feature Engineering, Spatiotemporal Validation Splits)** and **Part 2 (Steps 9–12: Multi-Model Benchmarking, Hyperparameter Optimization, Statistical Hypothesis Testing, Controlled Ablations, and Explainability Stability)**.

## Dataset & Cleaning Summary

- **Source**: Kaggle [Air Quality - Mediterranean Basin (2016–2026)](https://www.kaggle.com/datasets/sarahameziane/air-quality-mediterranean-basin20162026/) (`data/raw/combined_gee_pm25.csv`).
- **Raw dimensions**: `41,718` rows × `15` columns (`98` physical sensor IDs across `94` station names; 4 locations contain co-located dual IDs ~100 m apart).
- **Cleaned dimensions**: `40,393` valid rows across `80` physical sensor IDs (`76` unique station names) after removing `727` sentinel/non-physical values (`pm25 <= 0`), `8` sensor saturation faults (`pm25 >= 500`), and `15` sparse stations (`< 100` valid rows, `590` rows total) plus `3` dummy sensors with zero valid readings.
- **Chronological Partitions**:
  - `data/processed/dev.csv`: `31,172` rows (`< 2025`)
  - `data/processed/test.csv`: `8,036` rows (`2025` complete holdout year)
  - `data/processed/post_test_2026.csv`: `1,185` rows (partial `2026` drift check)

## Project Structure

```text
.
├── main.py                                  # Full end-to-end pipeline runner (Part 1 + Part 2 + Deliverables)
├── show_results.py                          # Clean terminal viewer for all audit & benchmark results
├── requirements.txt                         # Reproducible Python dependencies
├── data/
│   ├── raw/                                 # Raw Kaggle datasets (combined_gee_pm25.csv)
│   └── processed/                           # Cleaned data, dev/test splits, engineered features, feature_groups.json
├── folds/                                   # Deterministic 5-fold JSON splits (temporal, spatial, standard)
├── src/
│   ├── config.py                            # Central paths, catalog, SEED=42, BINOME_ID=B01-02
│   ├── preprocessing.py                     # Steps 1-4 & 7: audits, outlier detection (IQR/Z/IF/LOF), sklearn pipelines
│   ├── features.py                          # Steps 5 & 8: gap-safe past-only lags, rolling stats, cyclical calendar features
│   ├── splits.py                            # Step 6: chronological partitioning & 5-fold Temporal/Spatial/Random CV
│   ├── metrics.py                           # RMSE, MAE, R2, MAPE, SMAPE, NRMSE, MASE, bootstrap CI, Wilcoxon, Holm-Bonferroni
│   ├── models.py                            # Steps 9-10: G0-G25 model registry (Linear, KNN, SVR, Trees, Boosting, SARIMAX, MLP, LSTM, Voting/Stacking)
│   └── analysis.py                          # Steps 11-12: statistical tests, ablations, Permutation Importance, TreeSHAP, ranking stability
├── scripts/
│   ├── run_eda.py                           # Part 1 pipeline (Steps 1-8)
│   ├── run_experiments.py                   # Part 2 pipeline (Steps 9-12)
│   ├── build_notebooks.py                   # Programmatic notebook builder
│   └── generate_deliverables.py             # Generates reports/technical_report.pdf and presentation/*.pptx
├── notebooks/
│   ├── 01_eda.ipynb                         # Steps 1-4 interactive exploration
│   ├── 02_timeseries.ipynb                  # Steps 5-8 time-series diagnostics & feature engineering
│   └── 03_modeling_and_explainability.ipynb # Steps 9-12 benchmark, ablations, & explainability
├── results/                                 # Standardized CSV deliverables (+ results/B01-02/)
├── figures/                                 # High-resolution diagnostic & presentation plots
├── models/                                  # Serialized best model artifact
├── reports/technical_report.pdf             # Full academic technical report (PDF)
└── presentation/                            # Oral defense slide deck (PPTX)
```

## Quick Reproduction

Run the entire project end-to-end with fixed `SEED = 42`:

```bash
python main.py
```

Or run individual stages:

```bash
python scripts/run_eda.py               # Part 1 (Steps 1-8)
python scripts/run_experiments.py       # Part 2 (Steps 9-12)
python scripts/generate_deliverables.py # PDF report & PPTX slides
python show_results.py                  # Print full summary tables to terminal
```

## Team

- **Imad Ben Chernine** (Group 1)
- **Mohamed Abderraouf AOUF** (Group 1)
- **Youcef DADDI ADDOUNE** (Group 2)
- **Anes ZIDANE** (Group 2)
