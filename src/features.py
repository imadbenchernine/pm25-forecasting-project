"""Steps 5 & 8: Strictly past-only, station-isolated, gap-safe feature engineering."""

import numpy as np
import pandas as pd

from src.config import TEST_YEAR


def add_exploratory_columns(clean):
    """Add calendar and wind speed columns for EDA visualization."""
    df = clean.copy()
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["season"] = df["month"].map({
        12: "winter", 1: "winter", 2: "winter",
        3: "spring", 4: "spring", 5: "spring",
        6: "summer", 7: "summer", 8: "summer",
        9: "autumn", 10: "autumn", 11: "autumn",
    })
    df["wind_speed"] = np.sqrt(df["wind_u"] ** 2 + df["wind_v"] ** 2)
    df["wind_group"] = pd.qcut(df["wind_speed"], q=2, labels=["low wind", "high wind"])
    return df


def add_gap_safe_lags(df, column, lags, group_col="id"):
    """Create lag features only when station dates are strictly consecutive (no gap jumping)."""
    for lag in lags:
        name = f"{column}_lag_{lag}"
        df[name] = df.groupby(group_col)[column].shift(lag)
        day_diff = df.groupby(group_col)["date"].diff(lag).dt.days
        df.loc[day_diff != lag, name] = np.nan
    return df


def engineer_features(clean, development_year=TEST_YEAR):
    """Create all justified past-only features grouped by physical station ID."""
    features = clean.copy().sort_values(["id", "date"]).reset_index(drop=True)
    if "wind_speed" not in features.columns:
        features["wind_speed"] = np.sqrt(features["wind_u"] ** 2 + features["wind_v"] ** 2)

    feature_groups = {
        "AOD": ["AOD"],
        "NO2_CO_O3": ["NO2", "CO", "O3"],
        "meteorological": ["temperature_celsius", "pressure_mb", "wind_u", "wind_v", "wind_speed"],
        "calendar": [],
        "lag_rolling": [],
    }

    # 1. Gap-safe autoregressive & atmospheric lags (t-1..t-3, t-7)
    lag_specs = {
        "pm25": [1, 2, 3, 7],
        "AOD": [1, 2, 3],
        "NO2": [1],
        "temperature_celsius": [1],
    }
    for col, lags in lag_specs.items():
        add_gap_safe_lags(features, col, lags, group_col="id")
        feature_groups["lag_rolling"].extend([f"{col}_lag_{lag}" for lag in lags])

    # 2. Past-only day-to-day differences (computed strictly from t-1 to t-2 or t vs t-1 for exogenous)
    # Note: pm25_diff_past = pm25_lag_1 - pm25_lag_2 (strictly past, zero target leakage)
    features["pm25_past_diff_1"] = features["pm25_lag_1"] - features["pm25_lag_2"]
    feature_groups["lag_rolling"].append("pm25_past_diff_1")

    for col in ["AOD", "temperature_celsius", "NO2", "pressure_mb"]:
        name = f"{col}_diff_1"
        features[name] = features.groupby("id")[col].diff(1)
        day_diff = features.groupby("id")["date"].diff(1).dt.days
        features.loc[day_diff != 1, name] = np.nan
        feature_groups["lag_rolling"].append(name)

    # 3-day AOD change
    features["AOD_change_3"] = features.groupby("id")["AOD"].diff(3)
    day_diff_3 = features.groupby("id")["date"].diff(3).dt.days
    features.loc[day_diff_3 != 3, "AOD_change_3"] = np.nan
    feature_groups["lag_rolling"].append("AOD_change_3")

    # 3. Past-only rolling statistics (shifted by 1 day, invalidated across missing date gaps)
    for _, group in features.groupby("id"):
        idx = group.index
        dates = group["date"]
        for col in ["pm25", "AOD", "temperature_celsius", "NO2"]:
            shifted = group[col].shift(1)
            for window in [3, 7]:
                mean_name = f"{col}_past_mean_{window}"
                std_name = f"{col}_past_std_{window}"
                features.loc[idx, mean_name] = shifted.rolling(window).mean().to_numpy()
                features.loc[idx, std_name] = shifted.rolling(window).std().to_numpy()
                complete_days = (dates.diff(window).dt.days == window).fillna(False)
                features.loc[idx[~complete_days], [mean_name, std_name]] = np.nan
                feature_groups["lag_rolling"].extend([mean_name, std_name])

        # Past 7-day maximum AOD
        features.loc[idx, "AOD_past_max_7"] = group["AOD"].shift(1).rolling(7).max().to_numpy()
        complete_7 = (dates.diff(7).dt.days == 7).fillna(False)
        features.loc[idx[~complete_7], "AOD_past_max_7"] = np.nan
    feature_groups["lag_rolling"].append("AOD_past_max_7")

    # 4. Days since last high-AOD day (Q75 threshold fitted strictly on pre-2025 development set)
    dev_aod = features.loc[features["date"].dt.year < development_year, "AOD"]
    high_aod_threshold = float(dev_aod.quantile(0.75))
    features["previous_high_aod_date"] = pd.NaT
    for _, group in features.groupby("id"):
        prev_high = group["date"].where(group["AOD"] >= high_aod_threshold).shift(1).ffill()
        features.loc[group.index, "previous_high_aod_date"] = prev_high
    features["days_since_high_AOD"] = (features["date"] - features["previous_high_aod_date"]).dt.days
    features = features.drop(columns=["previous_high_aod_date"])
    feature_groups["lag_rolling"].append("days_since_high_AOD")

    # 5. Cyclical calendar encodings & weekend indicator
    doy = features["date"].dt.dayofyear
    month = features["date"].dt.month
    dow = features["date"].dt.dayofweek
    features["day_of_year_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    features["day_of_year_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    features["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    features["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
    features["day_of_week_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    features["day_of_week_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    features["is_weekend"] = (dow >= 5).astype(int)

    feature_groups["calendar"] = [
        "day_of_year_sin", "day_of_year_cos",
        "month_sin", "month_cos",
        "day_of_week_sin", "day_of_week_cos",
        "is_weekend",
    ]

    for k in feature_groups:
        feature_groups[k] = sorted(set(c for c in feature_groups[k] if c in features.columns))

    all_features = sorted(set(c for cols in feature_groups.values() for c in cols))
    return features, feature_groups, all_features, high_aod_threshold
