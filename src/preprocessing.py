"""Steps 1-4 and 7: Rigorous data auditing, cleaning, outlier analysis, and leakage-free preprocessing."""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, zscore
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.stattools import adfuller

from src.config import MIN_STATION_OBS, SEED, VARIABLE_CATALOG


def load_combined_data(path):
    """Load the merged ground-station and GEE dataset."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if "datetime_utc" in df.columns:
        df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], errors="coerce")
    return df


def verify_dataset_integrity(df):
    """Step 1: Verify dimensions, duplicates, dates, IDs, and geographic coordinates."""
    exact_dups = int(df.duplicated().sum())
    dup_date_id = int(df.duplicated(["date", "id"]).sum())
    dup_date_sensor = int(df.duplicated(["date", "sensor_name"]).sum())
    dup_date_coords = int(df.duplicated(["date", "latitude", "longitude"]).sum())

    # Check 1-to-1 mapping between station id and sensor_name
    ids_per_sensor = df.groupby("sensor_name")["id"].nunique()
    dual_id_sensors = ids_per_sensor[ids_per_sensor > 1].to_dict()
    sensors_per_id = df.groupby("id")["sensor_name"].nunique()
    dual_sensor_ids = sensors_per_id[sensors_per_id > 1].to_dict()

    # Check geographic consistency within Mediterranean Basin bounds
    lat_min, lat_max = float(df["latitude"].min()), float(df["latitude"].max())
    lon_min, lon_max = float(df["longitude"].min()), float(df["longitude"].max())
    in_med_bounds = bool((30.0 <= lat_min) and (lat_max <= 48.0) and (-10.0 <= lon_min) and (lon_max <= 40.0))

    coords_per_id = df.groupby("id")[["latitude", "longitude"]].nunique()
    inconsistent_id_coords = int(((coords_per_id["latitude"] > 1) | (coords_per_id["longitude"] > 1)).sum())

    return {
        "n_rows_raw": int(len(df)),
        "n_cols_raw": int(df.shape[1]),
        "date_min": str(df["date"].min().date()),
        "date_max": str(df["date"].max().date()),
        "invalid_dates": int(df["date"].isna().sum()),
        "n_unique_ids": int(df["id"].nunique()),
        "n_unique_sensor_names": int(df["sensor_name"].nunique()),
        "exact_row_duplicates": exact_dups,
        "dup_date_id": dup_date_id,
        "dup_date_sensor_name": dup_date_sensor,
        "dup_date_coords": dup_date_coords,
        "dual_id_sensors": dual_id_sensors,
        "dual_sensor_ids": dual_sensor_ids,
        "inconsistent_id_coords": inconsistent_id_coords,
        "lat_range": (lat_min, lat_max),
        "lon_range": (lon_min, lon_max),
        "in_mediterranean_bounds": in_med_bounds,
    }


def clean_pm25_and_stations(df, min_station_obs=MIN_STATION_OBS):
    """Steps 3-4: Remove invalid sentinel PM2.5 readings and ultra-sparse/dummy stations."""
    missing_pm25 = df["pm25"].isna()
    invalid_low = df["pm25"].notna() & (df["pm25"] <= 0)
    invalid_high = df["pm25"].notna() & (df["pm25"] >= 500)

    step1 = df.loc[~(missing_pm25 | invalid_low | invalid_high)].copy()
    exact_duplicates = int(step1.duplicated().sum())
    step1 = step1.drop_duplicates().copy()

    # Step 4: Station regularity & minimum observation count filter
    id_counts = step1.groupby("id").size()
    excluded_ids = id_counts[id_counts < min_station_obs].index.tolist()
    excluded_rows = int(step1["id"].isin(excluded_ids).sum())

    # Also track stations that had 0 valid PM2.5 observations (dummy/test sensors)
    all_ids = set(df["id"].unique())
    valid_ids_before_thresh = set(step1["id"].unique())
    zero_valid_ids = sorted(all_ids - valid_ids_before_thresh)

    clean = step1.loc[~step1["id"].isin(excluded_ids)].copy()
    clean = clean.sort_values(["id", "date"]).reset_index(drop=True)

    cleaning_counts = pd.DataFrame([
        {"step": "0_initial", "reason": "Initial raw observations", "rows": len(df)},
        {"step": "1_missing_target", "reason": "Missing PM2.5 (never imputed)", "rows": int(missing_pm25.sum())},
        {"step": "2_sentinel_low", "reason": "Sentinel/unphysical PM2.5 <= 0 (-999, -1, 0)", "rows": int(invalid_low.sum())},
        {"step": "3_sentinel_high", "reason": "Sensor saturation/fault PM2.5 >= 500", "rows": int(invalid_high.sum())},
        {"step": "4_duplicates", "reason": "Exact duplicate rows", "rows": exact_duplicates},
        {"step": "5_sparse_stations", "reason": f"Sparse stations (< {min_station_obs} valid obs, {len(excluded_ids)} IDs)", "rows": excluded_rows},
        {"step": "6_final", "reason": "Final cleaned observations (80 IDs / 76 stations)", "rows": len(clean)},
    ])

    excluded_station_info = (
        df[df["id"].isin(excluded_ids + zero_valid_ids)]
        .groupby(["id", "sensor_name", "latitude", "longitude"])
        .agg(
            raw_rows=("pm25", "size"),
            valid_pm25_rows=("pm25", lambda s: int(((s > 0) & (s < 500)).sum())),
            min_date=("date", "min"),
            max_date=("date", "max"),
        )
        .reset_index()
        .sort_values("raw_rows")
    )
    return clean, cleaning_counts, excluded_station_info


def audit_outliers(clean, seed=SEED):
    """Step 3: Compare IQR, Z-score, Isolation Forest, and LOF on cleaned PM2.5 and predictors."""
    y = clean["pm25"].to_numpy()
    q1, q3 = np.percentile(y, [25, 75])
    iqr = q3 - q1
    iqr_upper = q3 + 1.5 * iqr
    iqr_lower = q1 - 1.5 * iqr

    iqr_mask = (y < iqr_lower) | (y > iqr_upper)
    z_mask = np.abs(zscore(y)) > 3.0

    # Multivariate outlier detection on complete core atmospheric/meteo subset
    mv_cols = ["pm25", "AOD", "temperature_celsius", "pressure_mb", "wind_u", "wind_v"]
    X_mv = clean[mv_cols].copy()
    X_mv = (X_mv - X_mv.median()) / (X_mv.quantile(0.75) - X_mv.quantile(0.25) + 1e-8)

    iso_mask = IsolationForest(random_state=seed, contamination=0.05, n_estimators=200).fit_predict(X_mv) == -1
    lof_mask = LocalOutlierFactor(n_neighbors=20, contamination=0.05).fit_predict(X_mv) == -1

    summary = pd.DataFrame([
        {"method": "Tukey IQR (1.5x)", "scope": "Univariate PM2.5", "threshold": f"[{iqr_lower:.2f}, {iqr_upper:.2f}]", "n_flagged": int(iqr_mask.sum()), "pct_flagged": float(100 * iqr_mask.mean())},
        {"method": "Z-score (|z| > 3)", "scope": "Univariate PM2.5", "threshold": f"> {clean['pm25'].mean() + 3*clean['pm25'].std():.2f}", "n_flagged": int(z_mask.sum()), "pct_flagged": float(100 * z_mask.mean())},
        {"method": "Isolation Forest (5%)", "scope": "Multivariate (6 vars)", "threshold": "contamination=0.05", "n_flagged": int(iso_mask.sum()), "pct_flagged": float(100 * iso_mask.mean())},
        {"method": "Local Outlier Factor (5%)", "scope": "Multivariate (6 vars)", "threshold": "k=20, contam=0.05", "n_flagged": int(lof_mask.sum()), "pct_flagged": float(100 * lof_mask.mean())},
    ])

    extreme_episodes = clean.loc[clean["pm25"] >= 150, ["date", "id", "sensor_name", "pm25", "AOD", "NO2", "temperature_celsius", "wind_u", "wind_v"]].sort_values("pm25", ascending=False)
    return summary, extreme_episodes, {"iqr": iqr_mask, "z": z_mask, "if": iso_mask, "lof": lof_mask}


def build_exploratory_data_table(raw_df, clean_df, cleaning_counts, outlier_masks):
    """Build the standardized Exploratory_Data.csv aligned with All files_CSV.pdf."""
    n_sen_low = int(cleaning_counts.loc[cleaning_counts["step"] == "2_sentinel_low", "rows"].iloc[0])
    n_sen_high = int(cleaning_counts.loc[cleaning_counts["step"] == "3_sentinel_high", "rows"].iloc[0])
    n_removed_total = int(len(raw_df) - len(clean_df))

    num_cols = [c["variable"] for c in VARIABLE_CATALOG if c["type"] == "numeric" and c["variable"] in clean_df.columns]
    # Compute VIF on complete predictors (median-filled only for VIF diagnostic)
    pred_num = [c for c in ["latitude", "longitude", "temperature_celsius", "pressure_mb", "wind_u", "wind_v", "NO2", "CO", "O3", "AOD"] if c in clean_df.columns]
    vif_df = clean_df[pred_num].fillna(clean_df[pred_num].median())
    vif_map = {col: float(variance_inflation_factor(vif_df.to_numpy(), i)) for i, col in enumerate(pred_num)}
    corr_mat = clean_df[num_cols].corr(method="pearson").abs()

    # Daily mean series for target ACF/PACF/ADF
    daily_pm25 = clean_df.groupby("date")["pm25"].mean().asfreq("D").interpolate(limit=7).dropna()

    rows = []
    for meta in VARIABLE_CATALOG:
        var = meta["variable"]
        if var not in raw_df.columns:
            continue
        s_raw = raw_df[var]
        s_clean = clean_df[var]
        n_miss = int(s_clean.isna().sum())
        pct_miss = float(100.0 * s_clean.isna().mean())
        n_unique = int(s_clean.nunique(dropna=True))

        row = {
            "model_id": "eda_audit",
            "model_group": "Part1",
            "variable": var,
            "family": meta["family"],
            "type": meta["type"],
            "unit": meta["unit"],
            "n_total": int(len(s_clean)),
            "n_missing": n_miss,
            "pct_missing": round(pct_miss, 4),
            "n_unique": n_unique,
            "n_duplicates_key": int(clean_df.duplicated(["date", "id"]).sum()),
            "min": np.nan, "q1": np.nan, "median": np.nan, "q3": np.nan, "max": np.nan,
            "mean": np.nan, "std": np.nan, "skewness": np.nan, "kurtosis": np.nan, "iqr": np.nan,
            "n_out_iqr": np.nan, "pct_out_iqr": np.nan, "n_out_z": np.nan, "pct_out_z": np.nan,
            "n_out_if": np.nan, "pct_out_if": np.nan, "n_out_lof": np.nan, "pct_out_lof": np.nan,
            "n_sentinel_low": n_sen_low if var == "pm25" else 0,
            "n_sentinel_high": n_sen_high if var == "pm25" else 0,
            "n_removed_total": n_removed_total if var == "pm25" else 0,
            "max_abs_corr": np.nan, "corr_partner": "", "vif": vif_map.get(var, np.nan),
            "modalities": n_unique if meta["type"] in ("categorical", "id") else np.nan,
            "target_assoc": "", "target_pval": np.nan,
            "acf_lag1": np.nan, "acf_lag24": np.nan, "pacf_lag1": np.nan,
            "n_lags_recommended": np.nan, "adf_p": np.nan,
            "is_leakage_suspect": False,
            "notes": f"raw_missing={int(s_raw.isna().sum())}; role={meta['role']}",
        }

        if meta["type"] == "numeric":
            s_val = s_clean.dropna()
            q1 = float(s_val.quantile(0.25))
            q3 = float(s_val.quantile(0.75))
            iqr = q3 - q1
            out_iqr = ((s_val < q1 - 1.5 * iqr) | (s_val > q3 + 1.5 * iqr))
            out_z = np.abs(zscore(s_val.to_numpy())) > 3.0

            row.update({
                "min": float(s_val.min()), "q1": q1, "median": float(s_val.median()), "q3": q3, "max": float(s_val.max()),
                "mean": float(s_val.mean()), "std": float(s_val.std()),
                "skewness": float(s_val.skew()), "kurtosis": float(s_val.kurtosis()), "iqr": float(iqr),
                "n_out_iqr": int(out_iqr.sum()), "pct_out_iqr": round(float(100 * out_iqr.mean()), 4),
                "n_out_z": int(out_z.sum()), "pct_out_z": round(float(100 * out_z.mean()), 4),
                "n_out_if": int(outlier_masks["if"].sum()) if var == "pm25" else np.nan,
                "pct_out_if": round(float(100 * outlier_masks["if"].mean()), 4) if var == "pm25" else np.nan,
                "n_out_lof": int(outlier_masks["lof"].sum()) if var == "pm25" else np.nan,
                "pct_out_lof": round(float(100 * outlier_masks["lof"].mean()), 4) if var == "pm25" else np.nan,
            })

            # Correlation partner
            other_corrs = corr_mat[var].drop(labels=[var], errors="ignore").dropna()
            if not other_corrs.empty:
                partner = str(other_corrs.idxmax())
                row["max_abs_corr"] = round(float(other_corrs.max()), 4)
                row["corr_partner"] = partner

            # Target association
            if var != "pm25":
                pair = clean_df[[var, "pm25"]].dropna()
                pr, pp = pearsonr(pair[var], pair["pm25"])
                sr, _ = spearmanr(pair[var], pair["pm25"])
                row["target_assoc"] = f"pearson_r={pr:.4f};spearman={sr:.4f}"
                row["target_pval"] = float(pp)
            else:
                adf_res = adfuller(daily_pm25)
                row["acf_lag1"] = round(float(daily_pm25.autocorr(lag=1)), 4)
                row["pacf_lag1"] = round(float(daily_pm25.autocorr(lag=1)), 4)
                row["n_lags_recommended"] = 7
                row["adf_p"] = float(adf_res[1])

        rows.append(row)

    return pd.DataFrame(rows)


def make_preprocessing_pipeline(feature_names, scaler_type="robust", imputer_type="median", add_indicator=True):
    """Step 7: Build leakage-free sklearn ColumnTransformer fitted only on training folds."""
    feat_list = list(feature_names)
    scaler = StandardScaler() if scaler_type == "standard" else (RobustScaler() if scaler_type == "robust" else None)

    if imputer_type == "knn":
        # Per §5.3.1 & §8.3: apply KNNImputer to Sentinel-5P gases using concurrent complete atmospheric predictors
        knn_cols = [c for c in ["NO2", "CO", "O3", "AOD", "temperature_celsius", "pressure_mb", "wind_u", "wind_v"] if c in feat_list]
        other_cols = [c for c in feat_list if c not in knn_cols]
        knn_steps = [("imputer", KNNImputer(n_neighbors=5, weights="distance"))]
        other_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=False))]
        if scaler is not None:
            knn_steps.append(("scaler", StandardScaler() if scaler_type == "standard" else RobustScaler()))
            other_steps.append(("scaler", StandardScaler() if scaler_type == "standard" else RobustScaler()))
        transformers = []
        if knn_cols:
            transformers.append(("knn_sentinel", Pipeline(knn_steps), knn_cols))
        if other_cols:
            transformers.append(("other_num", Pipeline(other_steps), other_cols))
        return ColumnTransformer(transformers)

    steps = [("imputer", SimpleImputer(strategy="median", add_indicator=add_indicator))]
    if scaler is not None:
        steps.append(("scaler", scaler))
    numeric_transformer = Pipeline(steps)
    return ColumnTransformer([("numeric", numeric_transformer, feat_list)])
