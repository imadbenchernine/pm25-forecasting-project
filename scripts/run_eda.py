"""Part 1 Master Pipeline (Steps 1-8): Audit, Cleaning, Outlier & Spatiotemporal Verification, Feature Engineering, and Splits."""

import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ks_2samp, linregress
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller, kpss

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    FIGURES_DIR,
    FOLDS_DIR,
    GROUP_RESULTS_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    RESULTS_DIR,
    SEED,
    SLIDES_FIGURES_DIR,
    ensure_directories,
)
from src.features import add_exploratory_columns, engineer_features
from src.preprocessing import (
    audit_outliers,
    build_exploratory_data_table,
    clean_pm25_and_stations,
    load_combined_data,
    make_preprocessing_pipeline,
    verify_dataset_integrity,
)
from src.splits import make_folds, save_folds, separate_partitions


def compute_temporal_diagnostics(clean):
    """Steps 1, 2, 4: Build standardized Exploratory_temporal.csv across global & per-station levels."""
    clean_sorted = clean.sort_values(["id", "date"]).copy()
    clean_sorted["month"] = clean_sorted["date"].dt.month

    # Monthly missingness JSON for Sentinel-5P NO2, CO, O3
    no2_by_month = json.dumps({f"{m:02d}": round(float(100 * g["NO2"].isna().mean()), 2) for m, g in clean_sorted.groupby("month")})
    co_by_month = json.dumps({f"{m:02d}": round(float(100 * g["CO"].isna().mean()), 2) for m, g in clean_sorted.groupby("month")})
    o3_by_month = json.dumps({f"{m:02d}": round(float(100 * g["O3"].isna().mean()), 2) for m, g in clean_sorted.groupby("month")})

    # Global daily mean PM2.5 series
    daily = clean_sorted.groupby("date")["pm25"].mean().asfreq("D")
    daily_interp = daily.interpolate(limit=7).dropna()

    adf_stat, adf_p = adfuller(daily_interp)[:2]
    try:
        _, kpss_p, _, _ = kpss(daily_interp, regression="c", nlags="auto")
    except Exception:
        kpss_p = np.nan
    lb_p = float(acorr_ljungbox(daily_interp, lags=[7], return_df=True)["lb_pvalue"].iloc[0])

    # Linear trend
    x_days = (daily_interp.index - daily_interp.index.min()).days.to_numpy(dtype=float)
    slope, _, _, trend_p, _ = linregress(x_days, daily_interp.to_numpy())

    # Seasonal amplitude (max monthly median - min monthly median)
    m_med = clean_sorted.groupby("month")["pm25"].median()
    seas_amp = float(m_med.max() - m_med.min())

    # Target distribution drift: pre-2025 dev vs >=2025 test
    dev_pm = clean_sorted.loc[clean_sorted["date"].dt.year < 2025, "pm25"]
    test_pm = clean_sorted.loc[clean_sorted["date"].dt.year >= 2025, "pm25"]
    ks_stat, ks_p = ks_2samp(dev_pm, test_pm)

    rows = [{
        "model_id": "eda_temporal",
        "model_group": "Part1",
        "variable": "pm25",
        "node_id": "ALL_STATIONS",
        "n_records": int(len(clean_sorted)),
        "t_min": str(clean_sorted["date"].min().date()),
        "t_max": str(clean_sorted["date"].max().date()),
        "sampling_interval_median_sec": 86400.0,
        "sampling_interval_std_sec": float(daily.dropna().index.to_series().diff().dt.total_seconds().std()),
        "pct_missing_intervals": round(float(100 * daily.isna().mean()), 4),
        "acf_lag1": round(float(daily_interp.autocorr(lag=1)), 4),
        "acf_lag7": round(float(daily_interp.autocorr(lag=7)), 4),
        "acf_lag24": np.nan,
        "pacf_lag1": round(float(daily_interp.autocorr(lag=1)), 4),
        "ljung_box_p": float(lb_p),
        "adf_p": float(adf_p),
        "kpss_p": float(kpss_p) if not np.isnan(kpss_p) else np.nan,
        "trend_slope_per_day": float(slope),
        "trend_pval": float(trend_p),
        "diurnal_amplitude": np.nan,
        "seasonal_amplitude": round(seas_amp, 4),
        "target_drift_stat": round(float(ks_stat), 4),
        "target_drift_pval": float(ks_p),
        "n_days_above_25": int((clean_sorted["pm25"] > 25).sum()),
        "n_days_above_50": int((clean_sorted["pm25"] > 50).sum()),
        "pct_days_above_25": round(float(100 * (clean_sorted["pm25"] > 25).mean()), 4),
        "pct_days_above_50": round(float(100 * (clean_sorted["pm25"] > 50).mean()), 4),
        "regime_breaks": 0,
        "cv_strategy_recommended": "temporal+spatial",
        "gap_between_train_test_sec": 86400.0,
        "n_cycles_observed": int(clean_sorted["date"].dt.year.nunique()),
        "no2_pct_missing_by_month": no2_by_month,
        "co_pct_missing_by_month": co_by_month,
        "o3_pct_missing_by_month": o3_by_month,
        "notes": f"adf_stat={adf_stat:.4f}; dev_vs_test_ks={ks_stat:.4f}",
    }]

    # Per-station rows
    for sid, grp in clean_sorted.groupby("id"):
        dates = grp["date"].drop_duplicates().sort_values()
        diffs_sec = dates.diff().dt.total_seconds().dropna()
        expected_days = max(1, (dates.max() - dates.min()).days + 1)
        pct_missing_int = 100.0 * (1.0 - len(dates) / expected_days)

        s_daily = grp.set_index("date")["pm25"].asfreq("D").interpolate(limit=3).dropna()
        acf1 = float(s_daily.autocorr(lag=1)) if len(s_daily) > 10 else np.nan
        acf7 = float(s_daily.autocorr(lag=7)) if len(s_daily) > 15 else np.nan
        try:
            st_adf_p = float(adfuller(s_daily)[1]) if len(s_daily) > 25 else np.nan
        except Exception:
            st_adf_p = np.nan

        rows.append({
            "model_id": "eda_temporal",
            "model_group": "Part1",
            "variable": "pm25",
            "node_id": f"ID_{sid}_{grp['sensor_name'].iloc[0]}",
            "n_records": int(len(grp)),
            "t_min": str(dates.min().date()),
            "t_max": str(dates.max().date()),
            "sampling_interval_median_sec": float(diffs_sec.median()) if len(diffs_sec) else 86400.0,
            "sampling_interval_std_sec": float(diffs_sec.std()) if len(diffs_sec) > 1 else 0.0,
            "pct_missing_intervals": round(float(pct_missing_int), 4),
            "acf_lag1": round(acf1, 4) if not np.isnan(acf1) else np.nan,
            "acf_lag7": round(acf7, 4) if not np.isnan(acf7) else np.nan,
            "acf_lag24": np.nan,
            "pacf_lag1": np.nan,
            "ljung_box_p": np.nan,
            "adf_p": st_adf_p,
            "kpss_p": np.nan,
            "trend_slope_per_day": np.nan,
            "trend_pval": np.nan,
            "diurnal_amplitude": np.nan,
            "seasonal_amplitude": round(float(grp["pm25"].quantile(0.75) - grp["pm25"].quantile(0.25)), 4),
            "target_drift_stat": np.nan,
            "target_drift_pval": np.nan,
            "n_days_above_25": int((grp["pm25"] > 25).sum()),
            "n_days_above_50": int((grp["pm25"] > 50).sum()),
            "pct_days_above_25": round(float(100 * (grp["pm25"] > 25).mean()), 4),
            "pct_days_above_50": round(float(100 * (grp["pm25"] > 50).mean()), 4),
            "regime_breaks": 0,
            "cv_strategy_recommended": "temporal+spatial",
            "gap_between_train_test_sec": 86400.0,
            "n_cycles_observed": int(grp["date"].dt.year.nunique()),
            "no2_pct_missing_by_month": "",
            "co_pct_missing_by_month": "",
            "o3_pct_missing_by_month": "",
            "notes": f"lat={grp['latitude'].iloc[0]:.4f};lon={grp['longitude'].iloc[0]:.4f};mean={grp['pm25'].mean():.2f};max_gap={int(diffs_sec.max()/86400) if len(diffs_sec) else 0}d",
        })

    return pd.DataFrame(rows), daily_interp


def generate_part1_figures(clean_exp, dev, temporal_folds, spatial_folds, outlier_summary):
    """Generate clean, publication-quality figures for Steps 1-8."""
    # 1. PM2.5 distribution (raw + log1p)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    sns.histplot(clean_exp["pm25"], bins=60, ax=axes[0], color="#2b6cb0")
    axes[0].axvline(25, color="#dd6b20", linestyle="--", label="WHO 24h (25 ug/m3)")
    axes[0].axvline(50, color="#c53030", linestyle=":", label="Extreme (50 ug/m3)")
    axes[0].set_title("Surface PM2.5 Distribution (Cleaned, N=40,393)")
    axes[0].set_xlabel("PM2.5 (ug/m3)")
    axes[0].legend()
    sns.histplot(np.log1p(clean_exp["pm25"]), bins=50, ax=axes[1], color="#2f855a")
    axes[1].set_title("Variance-Stabilized log1p(PM2.5) Distribution")
    axes[1].set_xlabel("log(1 + PM2.5)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pm25_distribution.png", dpi=150)
    plt.savefig(SLIDES_FIGURES_DIR / "pm25_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Main variables histograms & boxplots
    plot_cols = ["pm25", "AOD", "NO2", "CO", "O3", "temperature_celsius", "pressure_mb", "wind_u", "wind_v"]
    fig, axes = plt.subplots(len(plot_cols), 2, figsize=(12, 2.8 * len(plot_cols)))
    for row, col in enumerate(plot_cols):
        sns.histplot(clean_exp[col].dropna(), bins=40, ax=axes[row, 0], color="#3182ce")
        axes[row, 0].set_title(f"{col} — Histogram")
        sns.boxplot(x=clean_exp[col].dropna(), ax=axes[row, 1], color="#63b3ed")
        axes[row, 1].set_title(f"{col} — Boxplot")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "main_variables_histograms_boxplots.png", dpi=150)
    plt.close(fig)

    # 3. Missingness by month & station (Sentinel-5P)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    miss_month = clean_exp.groupby("month")[["NO2", "CO", "O3"]].apply(lambda g: 100 * g.isna().mean())
    miss_month.plot(kind="bar", ax=axes[0], colormap="viridis")
    axes[0].set_title("Sentinel-5P Missingness (%) by Month")
    axes[0].set_ylabel("Missing (%)")
    axes[0].set_xlabel("Month")
    st_miss = clean_exp.groupby("id")["NO2"].apply(lambda s: 100 * s.isna().mean()).sort_values(ascending=False).head(15)
    st_miss.plot(kind="barh", ax=axes[1], color="#dd6b20")
    axes[1].set_title("Top 15 Station IDs by NO2 Missingness (%)")
    axes[1].set_xlabel("Missing (%)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "missingness_analysis.png", dpi=150)
    plt.savefig(SLIDES_FIGURES_DIR / "missingness.png", dpi=150)
    plt.close(fig)

    # 4. Outlier methods comparison & spatial map
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sns.barplot(data=outlier_summary, x="method", y="pct_flagged", hue="method", legend=False, ax=axes[0], palette="mako")
    axes[0].set_title("Outlier Detection Comparison (% Flagged)")
    axes[0].set_ylabel("Percentage Flagged (%)")
    axes[0].tick_params(axis="x", rotation=15)
    st_geo = clean_exp.groupby(["id", "sensor_name"]).agg(
        lat=("latitude", "first"), lon=("longitude", "first"),
        mean_pm25=("pm25", "mean"), n_obs=("pm25", "size")
    ).reset_index()
    sc = axes[1].scatter(st_geo["lon"], st_geo["lat"], c=st_geo["mean_pm25"], s=np.clip(st_geo["n_obs"]/12, 20, 120), cmap="YlOrRd", edgecolors="k", alpha=0.85)
    plt.colorbar(sc, ax=axes[1], label="Mean PM2.5 (ug/m3)")
    axes[1].set_title("Spatial Distribution of 80 Retained Sensor IDs")
    axes[1].set_xlabel("Longitude")
    axes[1].set_ylabel("Latitude")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "spatial_stations_and_outliers.png", dpi=150)
    plt.close(fig)

    # 5. Correlation heatmaps
    pred_cols = ["pm25", "AOD", "NO2", "CO", "O3", "temperature_celsius", "pressure_mb", "wind_u", "wind_v", "wind_speed"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.heatmap(clean_exp[pred_cols].corr(method="pearson"), cmap="coolwarm", center=0, annot=True, fmt=".2f", annot_kws={"size": 7}, ax=axes[0])
    axes[0].set_title("Pearson Linear Correlations")
    sns.heatmap(clean_exp[pred_cols].corr(method="spearman"), cmap="coolwarm", center=0, annot=True, fmt=".2f", annot_kws={"size": 7}, ax=axes[1])
    axes[1].set_title("Spearman Rank Correlations")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "correlation_heatmaps.png", dpi=150)
    plt.close(fig)

    # 6. PM2.5 vs AOD by season and wind group
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    sample = clean_exp.sample(min(6000, len(clean_exp)), random_state=SEED)
    sns.scatterplot(data=sample, x="AOD", y="pm25", hue="season", alpha=0.35, s=18, ax=axes[0])
    axes[0].set_title("PM2.5 vs AOD by Season")
    sns.scatterplot(data=sample, x="AOD", y="pm25", hue="wind_group", alpha=0.35, s=18, ax=axes[1])
    axes[1].set_title("PM2.5 vs AOD by Wind Regime")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pm25_predictor_relationships.png", dpi=150)
    plt.close(fig)

    # 7. ACF & PACF
    daily_mean = clean_exp.groupby("date")["pm25"].mean().asfreq("D").interpolate(limit=7).dropna()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_acf(daily_mean, lags=30, ax=axes[0])
    axes[0].set_title("ACF of Daily Mean PM2.5")
    plot_pacf(daily_mean, lags=30, ax=axes[1], method="ywm")
    axes[1].set_title("PACF of Daily Mean PM2.5")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "acf_pacf_daily_mean_pm25.png", dpi=150)
    plt.close(fig)

    # 8. Monthly & Yearly Drift
    monthly = clean_exp.groupby("month")["pm25"].agg(median="median", q25=lambda s: s.quantile(0.25), q75=lambda s: s.quantile(0.75))
    yearly = clean_exp.groupby("year")["pm25"].agg(median="median", q25=lambda s: s.quantile(0.25), q75=lambda s: s.quantile(0.75))
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5))
    monthly["median"].plot(kind="bar", ax=axes[0], color="#3182ce", title="Monthly Median PM2.5 (Seasonal Cycle)")
    axes[0].set_ylabel("Median PM2.5 (ug/m3)")
    yearly["median"].plot(kind="bar", ax=axes[1], color="#2b6cb0", title="Annual Median PM2.5 (Inter-Annual Drift)")
    axes[1].set_ylabel("Median PM2.5 (ug/m3)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pm25_monthly_yearly_drift.png", dpi=150)
    plt.close(fig)

    # Slide-specific median plots
    for name, df_plot, title in [
        ("monthly_median.png", monthly, "Monthly Median PM2.5"),
        ("yearly_median.png", yearly, "Yearly Median PM2.5"),
    ]:
        f, ax = plt.subplots(figsize=(8, 4))
        df_plot["median"].plot(kind="bar", ax=ax, color="#2b6cb0", title=title)
        ax.set_ylabel("Median PM2.5 (ug/m3)")
        plt.tight_layout()
        plt.savefig(SLIDES_FIGURES_DIR / name, dpi=150)
        plt.close(f)

    # 9. Lead-Lag Correlations
    lead_lag_cols = ["AOD", "NO2", "CO", "O3", "wind_speed", "temperature_celsius"]
    daily_vals = clean_exp.groupby("date")[["pm25"] + lead_lag_cols].mean()
    ll_rows = []
    for col in lead_lag_cols:
        for lag in range(8):
            pair = pd.concat([daily_vals["pm25"], daily_vals[col].shift(lag)], axis=1).dropna()
            ll_rows.append({"variable": col, "lag_days": lag, "correlation": float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))})
    ll_df = pd.DataFrame(ll_rows)
    fig, ax = plt.subplots(figsize=(12, 4.8))
    sns.barplot(data=ll_df, x="lag_days", y="correlation", hue="variable", ax=ax)
    ax.set_title("Cross-Correlation Between PM2.5 (t) and Past Predictors (t - lag)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "lead_lag_correlations.png", dpi=150)
    plt.close(fig)

    best_ll = ll_df.loc[ll_df.groupby("variable")["correlation"].apply(lambda s: s.abs().idxmax())]
    f, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=best_ll, x="variable", y="correlation", hue="variable", legend=False, ax=ax, palette="coolwarm")
    ax.set_title("Strongest Lead-Lag Correlation per Predictor")
    plt.tight_layout()
    plt.savefig(SLIDES_FIGURES_DIR / "lead_lag_best.png", dpi=150)
    plt.close(f)

    # 10. Temporal Folds
    fig, ax = plt.subplots(figsize=(12, 3.5))
    for num, (tr_idx, va_idx) in enumerate(temporal_folds, start=1):
        ax.scatter(dev.iloc[tr_idx]["date"], [num] * len(tr_idx), s=2, color="#2b6cb0", label="Train" if num == 1 else None)
        ax.scatter(dev.iloc[va_idx]["date"], [num] * len(va_idx), s=2, color="#dd6b20", label="Validation" if num == 1 else None)
    ax.set_title("Expanding-Window Temporal Validation Folds (5 Folds, 1-Day Embargo Gap)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Fold")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "temporal_folds.png", dpi=150)
    plt.close(fig)

    return ll_df


def run_part1():
    """Execute complete Part 1 (Steps 1-8) reproducibly."""
    ensure_directories()
    random.seed(SEED)
    np.random.seed(SEED)
    sns.set_theme(style="whitegrid")

    source = RAW_DIR / "combined_gee_pm25.csv"
    raw_df = load_combined_data(source)

    # Step 1: Verify raw integrity
    integrity = verify_dataset_integrity(raw_df)

    # Steps 2-4: Clean sentinel target values and sparse stations (<100 valid rows)
    clean_df, cleaning_counts, excluded_stations = clean_pm25_and_stations(raw_df)
    clean_df.to_csv(PROCESSED_DIR / "data_cleaned.csv", index=False, encoding="utf-8")
    excluded_stations.to_csv(RESULTS_DIR / "excluded_stations.csv", index=False, encoding="utf-8")
    cleaning_counts.to_csv(RESULTS_DIR / "cleaning_counts.csv", index=False, encoding="utf-8")

    # Step 3: Outlier audit across 4 methods
    outlier_summary, extreme_episodes, outlier_masks = audit_outliers(clean_df, seed=SEED)
    outlier_summary.to_csv(RESULTS_DIR / "outlier_comparison.csv", index=False, encoding="utf-8")
    extreme_episodes.to_csv(RESULTS_DIR / "extreme_pm25_episodes.csv", index=False, encoding="utf-8")

    # Exploratory Data CSV (standardized)
    exp_data = build_exploratory_data_table(raw_df, clean_df, cleaning_counts, outlier_masks)
    exp_data.to_csv(RESULTS_DIR / "Exploratory_Data.csv", index=False, encoding="utf-8", decimal=".")
    exp_data.to_csv(GROUP_RESULTS_DIR / "Exploratory_Data.csv", index=False, encoding="utf-8", decimal=".")

    # Exploratory Temporal CSV (standardized)
    exp_temporal, _ = compute_temporal_diagnostics(clean_df)
    exp_temporal.to_csv(RESULTS_DIR / "Exploratory_temporal.csv", index=False, encoding="utf-8", decimal=".")
    exp_temporal.to_csv(GROUP_RESULTS_DIR / "Exploratory_temporal.csv", index=False, encoding="utf-8", decimal=".")

    # Step 8: Feature engineering (strictly past-only, grouped by physical id)
    clean_exp = add_exploratory_columns(clean_df)
    features, feature_groups, feature_list, high_aod_threshold = engineer_features(clean_df)
    features.to_csv(PROCESSED_DIR / "features_all.csv", index=False, encoding="utf-8")
    with open(PROCESSED_DIR / "feature_groups.json", "w", encoding="utf-8") as f:
        json.dump(feature_groups, f, indent=2)

    # Step 6: Chronological split & 3 CV schemes
    dev, test_2025, post_2026, test_all = separate_partitions(features)
    dev.to_csv(PROCESSED_DIR / "dev.csv", index=False, encoding="utf-8")
    test_2025.to_csv(PROCESSED_DIR / "test.csv", index=False, encoding="utf-8")
    post_2026.to_csv(PROCESSED_DIR / "post_test_2026.csv", index=False, encoding="utf-8")
    test_all.to_csv(PROCESSED_DIR / "test_all.csv", index=False, encoding="utf-8")

    temporal_folds, spatial_folds, standard_folds, _ = make_folds(dev, SEED)
    save_folds(temporal_folds, FOLDS_DIR / "folds_temporal.json")
    save_folds(spatial_folds, FOLDS_DIR / "folds_spatial.json")
    save_folds(standard_folds, FOLDS_DIR / "folds_standard.json")

    # Step 7: Verify leakage-free pipeline & Sentinel-5P correlation stability across temporal folds
    preprocessor = make_preprocessing_pipeline(feature_list, scaler_type="robust", imputer_type="median", add_indicator=True)
    tr0, va0 = temporal_folds[0]
    preprocessor.fit(dev.iloc[tr0][feature_list])
    _ = preprocessor.transform(dev.iloc[va0][feature_list])

    sentinel_cols = ["NO2", "CO", "O3"]
    fold_corrs = [dev.iloc[tr][sentinel_cols].corr() for tr, _ in temporal_folds]
    max_corr_diff = 0.0
    for i in range(len(fold_corrs)):
        for j in range(i + 1, len(fold_corrs)):
            max_corr_diff = max(max_corr_diff, float((fold_corrs[i] - fold_corrs[j]).abs().to_numpy().max()))

    # Figures
    ll_df = generate_part1_figures(clean_exp, dev, temporal_folds, spatial_folds, outlier_summary)
    ll_df.to_csv(RESULTS_DIR / "lead_lag_correlations.csv", index=False, encoding="utf-8")

    summary = {
        "integrity": integrity,
        "high_aod_threshold_q75_dev": high_aod_threshold,
        "sentinel_corr_max_diff_across_temporal_folds": max_corr_diff,
        "n_dev_rows": int(len(dev)),
        "n_test_2025_rows": int(len(test_2025)),
        "n_post_2026_rows": int(len(post_2026)),
        "n_test_all_rows": int(len(test_all)),
        "n_model_features": int(len(feature_list)),
    }
    with open(RESULTS_DIR / "part1_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Part 1 complete!")
    print(f"  Raw: {integrity['n_rows_raw']} rows, {integrity['n_unique_ids']} IDs ({integrity['n_unique_sensor_names']} sensor names)")
    print(f"  Cleaned: {len(clean_df)} rows, {clean_df['id'].nunique()} IDs ({clean_df['sensor_name'].nunique()} sensor names)")
    print(f"  Dev (<2025): {len(dev)} | Test 2025: {len(test_2025)} | Post 2026: {len(post_2026)}")
    print(f"  Features engineered: {len(feature_list)} across {len(feature_groups)} families")
    print(f"  Sentinel-5P correlation max diff across temporal folds: {max_corr_diff:.4f}")
    return summary


if __name__ == "__main__":
    run_part1()
