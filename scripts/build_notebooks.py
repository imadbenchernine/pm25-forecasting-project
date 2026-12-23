"""Build clean, reproducible Jupyter notebooks for Part 1 (01_eda, 02_timeseries) and Part 2 (03_modeling_and_explainability)."""

import json
import sys
from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import NOTEBOOKS_DIR, ensure_directories


def _md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def _code(text):
    return nbf.v4.new_code_cell(text.strip())


def build_01_eda():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        _md("# Part 1A — Steps 1 to 4: Data Verification, Missingness, Outliers, and Spatiotemporal Consistency\n\n"
            "This notebook executes and documents **Steps 1–4** of the protocol on `data/raw/combined_gee_pm25.csv` with deterministic seed `42`."),
        _code(
            "import sys\nfrom pathlib import Path\nimport pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "if str(PROJECT_ROOT) not in sys.path:\n    sys.path.insert(0, str(PROJECT_ROOT))\n\n"
            "from src.config import RAW_DIR, RESULTS_DIR, SEED\n"
            "from src.preprocessing import load_combined_data, verify_dataset_integrity, clean_pm25_and_stations, audit_outliers\n\n"
            "sns.set_theme(style='whitegrid')\n"
            "raw_df = load_combined_data(RAW_DIR / 'combined_gee_pm25.csv')\n"
            "print('Raw dataset dimensions:', raw_df.shape)"
        ),
        _md("## Step 1: Data Verification & Understanding\n"
            "1. **Method**: Inspect shape, variable types, duplicates across full rows, `(date, id)`, `(date, sensor_name)`, and coordinate bounds.\n"
            "2. **Result & Interpretation**: 41,718 rows x 15 columns (2016-11-25 to 2026-04-06). 98 physical IDs map to 94 sensor names; 4 stations have dual co-located sensor IDs (~100m apart).\n"
            "3. **Decision**: Use physical sensor `id` as the unique observation unit and `sensor_name` as the spatial grouping key."),
        _code(
            "integrity = verify_dataset_integrity(raw_df)\n"
            "for k, v in integrity.items():\n    print(f'{k}: {v}')"
        ),
        _md("## Step 2: Missing Values Analysis\n"
            "1. **Method**: Compute missing count/percentage overall, by month, and by station. Never impute target `pm25`.\n"
            "2. **Result & Interpretation**: Target `pm25`, `AOD`, and ERA5 weather have 0% missingness. Sentinel-5P gases (`NO2`, `CO`, `O3`) have ~5.8% missingness due to cloud masking/swaths.\n"
            "3. **Decision**: Use training-fold median imputation + binary missingness indicators; avoid forward-fill across days."),
        _code(
            "miss = pd.DataFrame({'n_missing': raw_df.isna().sum(), 'pct_missing': 100 * raw_df.isna().mean()})\n"
            "display(miss[miss['n_missing'] > 0])"
        ),
        _md("## Steps 3–4: Sentinel Filtering, Outlier Comparison, and Station Regularity\n"
            "1. **Method**: Remove sentinel readings (`pm25 <= 0` and `pm25 >= 500`) and sparse/dummy stations (`< 100` valid obs). Compare IQR, Z-score, Isolation Forest, and LOF.\n"
            "2. **Decision**: Retain plausible atmospheric extremes (up to 484.98 ug/m3) and exclude 15 sparse IDs (590 rows) + 3 zero-valid dummy sensors -> **40,393 rows across 80 IDs / 76 stations**."),
        _code(
            "clean_df, cleaning_counts, excluded_st = clean_pm25_and_stations(raw_df)\n"
            "display(cleaning_counts)\n"
            "display(excluded_st)\n"
            "outlier_summary, extremes, _ = audit_outliers(clean_df, seed=SEED)\n"
            "display(outlier_summary)\n"
            "print('Top 5 extreme plausible pollution episodes:')\n"
            "display(extremes.head(5))"
        ),
    ]
    nbf.write(nb, NOTEBOOKS_DIR / "01_eda.ipynb")


def build_02_timeseries():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        _md("# Part 1B — Steps 5 to 8: Feature Engineering, Validation Splits, and Leakage-Free Pipeline\n\n"
            "This notebook verifies time-series diagnostics, builds 49 past-only gap-safe features, and serializes Temporal, Spatial, and Random K-Fold splits."),
        _code(
            "import sys, json\nfrom pathlib import Path\nimport pandas as pd\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "if str(PROJECT_ROOT) not in sys.path:\n    sys.path.insert(0, str(PROJECT_ROOT))\n\n"
            "from src.config import PROCESSED_DIR, RESULTS_DIR, FOLDS_DIR\n"
            "exp_temp = pd.read_csv(RESULTS_DIR / 'Exploratory_temporal.csv')\n"
            "display(exp_temp[exp_temp['node_id'] == 'ALL_STATIONS'].T)"
        ),
        _md("## Step 6 & 8: Partitioning and Feature Families\n"
            "- **Development (<2025)**: 31,172 rows\n"
            "- **Test Year (2025)**: 8,036 rows\n"
            "- **Post-Test Drift (2026)**: 1,185 rows\n"
            "- **Temporal CV**: 5 expanding folds with 1-day embargo gap (`folds_temporal.json`)\n"
            "- **Spatial CV**: 5 station-grouped folds by `sensor_name` (`folds_spatial.json`, lat/lon excluded)"),
        _code(
            "dev = pd.read_csv(PROCESSED_DIR / 'dev.csv')\n"
            "test = pd.read_csv(PROCESSED_DIR / 'test.csv')\n"
            "with open(PROCESSED_DIR / 'feature_groups.json') as f:\n    fg = json.load(f)\n"
            "print(f'Dev: {dev.shape} | Test 2025: {test.shape}')\n"
            "for fam, cols in fg.items():\n    print(f'  {fam} ({len(cols)}): {cols[:6]}')"
        ),
    ]
    nbf.write(nb, NOTEBOOKS_DIR / "02_timeseries.ipynb")


def build_03_modeling():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        _md("# Part 2 — Steps 9 to 12: Multi-Model Benchmark, Statistical Tests, Ablations, and Explainability\n\n"
            "Summarizes the results produced by `scripts/run_experiments.py` across all model families, validation schemes, and explainability methods."),
        _code(
            "import sys, json\nfrom pathlib import Path\nimport pandas as pd\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "if str(PROJECT_ROOT) not in sys.path:\n    sys.path.insert(0, str(PROJECT_ROOT))\n\n"
            "from src.config import RESULTS_DIR\n"
            "results_df = pd.read_csv(RESULTS_DIR / 'results.csv')\n"
            "g_rmse = results_df[(results_df['niveau']=='global') & (results_df['metric']=='rmse') & (results_df['robustness_variant']=='reference')]\n"
            "piv = g_rmse.pivot_table(index='model_id', columns='cv_scheme', values='value').sort_values('temporal')\n"
            "display(piv.round(4))"
        ),
        _md("## Step 11: Paired Statistical Comparisons & Ablations\n"
            "Paired Wilcoxon signed-rank tests with Holm-Bonferroni correction, Optimism Gaps, and Feature-Group/Preprocessing Ablations."),
        _code(
            "comp_df = pd.read_csv(RESULTS_DIR / 'comparisons.csv')\n"
            "display(comp_df[comp_df['comparison_type']=='paired_wilcoxon'][['model_a','model_b','delta','delta_ci_lower','delta_ci_upper','effect_size','p_value_corrected','notes']].head(12))\n"
            "abl_df = pd.read_csv(RESULTS_DIR / 'ablation.csv')\n"
            "display(abl_df.groupby(['ablation_axis','model_id','variant'])['delta_vs_full'].mean().unstack().round(4))"
        ),
        _md("## Step 12: Explainability, Ranking Stability & Local Case Studies"),
        _code(
            "fi_df = pd.read_csv(RESULTS_DIR / 'feature_importance.csv')\n"
            "display(fi_df[fi_df['method']=='shap'].head(15))\n"
            "stab_df = pd.read_csv(RESULTS_DIR / 'ranking_stability.csv')\n"
            "display(stab_df.head(15))\n"
            "local_df = pd.read_csv(RESULTS_DIR / 'local_explanations.csv')\n"
            "display(local_df)"
        ),
    ]
    nbf.write(nb, NOTEBOOKS_DIR / "03_modeling_and_explainability.ipynb")


def main():
    ensure_directories()
    build_01_eda()
    build_02_timeseries()
    build_03_modeling()
    print("Generated notebooks 01_eda.ipynb, 02_timeseries.ipynb, 03_modeling_and_explainability.ipynb")


if __name__ == "__main__":
    main()
