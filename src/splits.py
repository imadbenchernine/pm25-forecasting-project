"""Step 6: Chronological splitting and Temporal / Spatial / Diagnostic Random CV folds."""

import json
import numpy as np
from sklearn.model_selection import GroupKFold, KFold, TimeSeriesSplit

from src.config import SEED, TEST_YEAR


def separate_partitions(features, test_year=TEST_YEAR):
    """Separate pre-test development rows, full test year (2025), and post-2025 (2026) rows."""
    dev = features.loc[features["date"].dt.year < test_year].copy().reset_index(drop=True)
    test_2025 = features.loc[features["date"].dt.year == test_year].copy().reset_index(drop=True)
    post_2026 = features.loc[features["date"].dt.year > test_year].copy().reset_index(drop=True)
    test_all = features.loc[features["date"].dt.year >= test_year].copy().reset_index(drop=True)
    return dev, test_2025, post_2026, test_all


def make_folds(dev, seed=SEED):
    """Generate 5-fold Temporal (1-day gap), Spatial (by sensor_name), and Random KFold splits."""
    unique_dates = np.array(sorted(dev["date"].dropna().unique()))
    temporal_folds = []
    for train_date_idx, val_date_idx in TimeSeriesSplit(n_splits=5, gap=1).split(unique_dates):
        train_dates = set(unique_dates[train_date_idx])
        val_dates = set(unique_dates[val_date_idx])
        tr_idx = np.where(dev["date"].isin(train_dates))[0]
        va_idx = np.where(dev["date"].isin(val_dates))[0]
        temporal_folds.append((tr_idx, va_idx))

    y = dev["pm25"]
    # Group Spatial CV by sensor_name so co-located dual-ID sensors never leak across train/val
    spatial_folds = list(GroupKFold(n_splits=5).split(dev, y, groups=dev["sensor_name"]))
    standard_folds = list(KFold(n_splits=5, shuffle=True, random_state=seed).split(dev, y))
    return temporal_folds, spatial_folds, standard_folds, unique_dates


def save_folds(folds, path):
    """Serialize fold train/validation indices cleanly to JSON."""
    payload = [
        {
            "fold": int(i),
            "train_idx": [int(v) for v in tr],
            "val_idx": [int(v) for v in va],
        }
        for i, (tr, va) in enumerate(folds)
    ]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def load_folds(path):
    """Load serialized fold train/validation indices from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return [(np.array(item["train_idx"], dtype=int), np.array(item["val_idx"], dtype=int)) for item in payload]
