"""Part 2 Master Pipeline (Steps 9-12): Tuning, CV Evaluation, Test 2025, Ablations, Stats, & Explainability."""

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis import (
    run_ablation_studies,
    run_explainability_and_stability,
    run_statistical_comparisons,
)
from src.config import (
    BINOME_ID,
    FIGURES_DIR,
    FOLDS_DIR,
    GROUP_RESULTS_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    RESULTS_DIR,
    SEED,
    SLIDES_FIGURES_DIR,
    ensure_directories,
)
from src.metrics import bootstrap_ci, compute_regression_metrics
from src.models import (
    build_ensembles,
    build_pipeline,
    evaluate_estimator_on_split,
    get_model_catalog,
)
from src.splits import load_folds


def get_hardware_info():
    cpu = platform.processor() or platform.machine() or "CPU"
    cores = os.cpu_count() or 1
    return f"{cpu} ({cores} logical cores, {platform.system()})"


def get_library_versions():
    import scipy, sklearn, statsmodels
    vers = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "statsmodels": statsmodels.__version__,
    }
    for pkg in ["xgboost", "lightgbm", "catboost", "optuna", "shap", "torch"]:
        try:
            m = __import__(pkg)
            vers[pkg] = getattr(m, "__version__", "installed")
        except ImportError:
            pass
    return json.dumps(vers)


def make_result_row(
    model_id, model_group, model_family, dataset_split, cv_scheme, cv_purpose,
    cv_fold, niveau, metric, is_primary, value, std=np.nan, ci_lower=np.nan, ci_upper=np.nan,
    n_samples=0, train_size=1.0, baseline_metric_value=np.nan, config_rank=1,
    robustness_variant="reference", delta_vs_reference=0.0, fit_time_sec=np.nan,
    search_time_sec=np.nan, inference_time_sec=np.nan, model_size_mb=np.nan,
    n_parameters=np.nan, n_trees=np.nan, hardware="", n_features=0, fold_file="", notes=""
):
    return {
        "model_id": model_id,
        "model_group": model_group,
        "model_family": model_family,
        "dataset_split": dataset_split,
        "cv_scheme": cv_scheme,
        "cv_purpose": cv_purpose,
        "cv_repetition": 0,
        "cv_fold": int(cv_fold),
        "niveau": niveau,
        "metric": metric,
        "is_primary": bool(is_primary),
        "value": float(value) if pd.notna(value) else np.nan,
        "std": float(std) if pd.notna(std) else np.nan,
        "ci_lower": float(ci_lower) if pd.notna(ci_lower) else np.nan,
        "ci_upper": float(ci_upper) if pd.notna(ci_upper) else np.nan,
        "n_samples": int(n_samples),
        "train_size": float(train_size),
        "horizon_step": 1,
        "forecast_origin": "",
        "baseline_metric_value": float(baseline_metric_value) if pd.notna(baseline_metric_value) else np.nan,
        "config_rank": int(config_rank),
        "robustness_variant": robustness_variant,
        "delta_vs_reference": float(delta_vs_reference),
        "random_state": SEED,
        "seed_group": "seed_42",
        "fit_time_sec": float(fit_time_sec) if pd.notna(fit_time_sec) else np.nan,
        "search_time_sec": float(search_time_sec) if pd.notna(search_time_sec) else np.nan,
        "inference_time_sec": float(inference_time_sec) if pd.notna(inference_time_sec) else np.nan,
        "model_size_mb": float(model_size_mb) if pd.notna(model_size_mb) else np.nan,
        "n_parameters": float(n_parameters) if pd.notna(n_parameters) else np.nan,
        "n_trees": float(n_trees) if pd.notna(n_trees) else np.nan,
        "hardware": hardware,
        "n_features": int(n_features),
        "fold_file": fold_file,
        "notes": notes,
    }


def tune_model_on_inner_temporal(model_name, spec, dev, temporal_folds, feats):
    """Tune hyperparameters strictly on training data (inner temporal holdout inside dev training folds)."""
    t0 = time.perf_counter()
    # Use the training indices of folds 2, 3, 4 cleanly: inner split on fold 4's train set (2016..early 2024)
    outer_tr_idx, _ = temporal_folds[-1]
    tr_sub = dev.iloc[outer_tr_idx]
    unique_dates = np.array(sorted(tr_sub["date"].unique()))
    split_cut = int(0.80 * len(unique_dates))
    inner_tr_dates = set(unique_dates[:split_cut])
    inner_va_dates = set(unique_dates[split_cut + 1:])  # 1-day gap

    in_tr = outer_tr_idx[tr_sub["date"].isin(inner_tr_dates).to_numpy()]
    in_va = outer_tr_idx[tr_sub["date"].isin(inner_va_dates).to_numpy()]

    X_tr = dev.iloc[in_tr][feats] if not spec.get("raw_df_input") else dev.iloc[in_tr]
    y_tr = dev.iloc[in_tr]["pm25"].to_numpy()
    X_va = dev.iloc[in_va][feats] if not spec.get("raw_df_input") else dev.iloc[in_va]
    y_va = dev.iloc[in_va]["pm25"].to_numpy()

    scored_configs = []
    for cfg in spec["configs"]:
        pipe = build_pipeline(spec, cfg, feats)
        res = evaluate_estimator_on_split(pipe, X_tr, y_tr, X_va, y_va)
        scored_configs.append((res["metrics"]["rmse"], cfg))

    scored_configs.sort(key=lambda x: x[0])
    top3 = scored_configs[:3]
    best_rmse, best_cfg = top3[0]

    # Robustness check (§6.5 step 5): vary best config 1 step up and down
    robustness_results = []
    if spec.get("up_down") is not None:
        up_cfg, dn_cfg = spec["up_down"](best_cfg)
        for v_label, v_cfg in [("hp_up", up_cfg), ("hp_down", dn_cfg)]:
            pipe = build_pipeline(spec, v_cfg, feats)
            res = evaluate_estimator_on_split(pipe, X_tr, y_tr, X_va, y_va)
            v_rmse = res["metrics"]["rmse"]
            robustness_results.append((v_label, v_cfg, v_rmse, v_rmse - best_rmse))

    search_time = float(time.perf_counter() - t0)
    return best_cfg, top3, robustness_results, search_time


def generate_part2_figures(results_df, ablation_df, fi_df, learning_df, test_preds_df, monthly_df, station_df):
    """Create crisp Part 2 diagnostic and presentation figures."""
    # 1. Model Comparison across Temporal, Spatial, and Random CV
    g_rmse = results_df[
        (results_df["niveau"] == "global")
        & (results_df["metric"] == "rmse")
        & (results_df["dataset_split"] == "validation")
        & (results_df["robustness_variant"] == "reference")
    ].copy()
    order = g_rmse[g_rmse["cv_scheme"] == "temporal"].sort_values("value")["model_id"].tolist()
    fig, ax = plt.subplots(figsize=(13, 5.5))
    sns.barplot(data=g_rmse, x="model_id", y="value", hue="cv_scheme", order=order, ax=ax, palette="Set2")
    ax.set_title("Model Benchmark RMSE Across Validation Schemes (Temporal vs Spatial vs Diagnostic Random)")
    ax.set_ylabel("Validation RMSE (ug/m3)")
    ax.set_xlabel("Model")
    ax.tick_params(axis="x", rotation=25)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison_temporal_spatial.png", dpi=150)
    plt.savefig(SLIDES_FIGURES_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Learning Curve (Sensitivity to training set size)
    if not learning_df.empty:
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        sns.lineplot(data=learning_df, x="train_size", y="rmse", hue="model_id", marker="o", linewidth=2, ax=ax)
        ax.set_title("Learning Curve: Validation RMSE vs Chronological Training Fraction")
        ax.set_xlabel("Development Training Fraction")
        ax.set_ylabel("RMSE (ug/m3)")
        ax.set_xticks([0.10, 0.25, 0.50, 0.75, 1.00])
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "learning_curve_rmse.png", dpi=150)
        plt.close(fig)

    # 3. Test 2025 Monthly RMSE & Predicted vs Observed
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.lineplot(data=monthly_df, x="month", y="rmse", hue="model_id", marker="o", ax=axes[0])
    axes[0].set_title("2025 Independent Holdout Test: Monthly RMSE by Model")
    axes[0].set_xlabel("Month (2025)")
    axes[0].set_ylabel("RMSE (ug/m3)")
    axes[0].set_xticks(range(1, 13))

    best_m = test_preds_df.columns[1]  # first prediction column after observed
    for col in test_preds_df.columns:
        if col not in ("observed", "Persistence"):
            best_m = col
            break
    # Pick lowest RMSE model on 2025
    best_m = min(
        [c for c in test_preds_df.columns if c != "observed"],
        key=lambda c: np.sqrt(np.mean((test_preds_df["observed"] - test_preds_df[c]) ** 2)),
    )
    axes[1].scatter(test_preds_df["observed"], test_preds_df[best_m], alpha=0.25, s=12, color="#2b6cb0")
    lim = min(150.0, float(max(test_preds_df["observed"].max(), test_preds_df[best_m].max())))
    axes[1].plot([0, lim], [0, lim], "r--", label="Ideal y = x")
    axes[1].set_xlim(0, lim)
    axes[1].set_ylim(0, lim)
    axes[1].set_title(f"Test 2025 Predicted vs Observed ({best_m})")
    axes[1].set_xlabel("Observed PM2.5 (ug/m3)")
    axes[1].set_ylabel("Predicted PM2.5 (ug/m3)")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "test_2025_evaluation.png", dpi=150)
    plt.savefig(SLIDES_FIGURES_DIR / "test_2025_evaluation.png", dpi=150)
    plt.close(fig)

    # 4. Ablation Feature Groups Heatmap (Temporal CV)
    fg_abl = ablation_df[(ablation_df["ablation_axis"] == "feature_group") & (ablation_df["cv_scheme"] == "temporal") & (ablation_df["variant"] != "full")]
    if not fg_abl.empty:
        piv = fg_abl.groupby(["model_id", "variant"])["delta_vs_full"].mean().unstack()
        fig, ax = plt.subplots(figsize=(10.5, 4.5))
        sns.heatmap(piv, annot=True, fmt="+.3f", cmap="RdYlGn_r", center=0, ax=ax)
        ax.set_title("Feature-Group Ablation (Temporal CV): Mean Delta RMSE (Ablated - Full)")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "ablation_feature_groups.png", dpi=150)
        plt.savefig(SLIDES_FIGURES_DIR / "ablation_heatmap.png", dpi=150)
        plt.close(fig)

    # 5. Permutation Importance & SHAP Top 15
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    pi_sub = fi_df[(fi_df["method"] == "permutation_temporal") & (fi_df["model_id"].isin(["XGBoost", "LightGBM", "ExtraTrees"]))]
    if not pi_sub.empty:
        top_pi = pi_sub.groupby("feature")["importance"].mean().sort_values(ascending=False).head(15)
        top_pi.sort_values().plot(kind="barh", ax=axes[0], color="#2b6cb0")
        axes[0].set_title("Top 15 Features: Permutation Importance (Temporal CV)")
        axes[0].set_xlabel("Mean RMSE Increase on Permutation")

    shap_sub = fi_df[fi_df["method"] == "shap"]
    if not shap_sub.empty:
        top_sh = shap_sub.groupby("feature")["importance"].mean().sort_values(ascending=False).head(15)
        top_sh.sort_values().plot(kind="barh", ax=axes[1], color="#2f855a")
        axes[1].set_title("Top 15 Features: Mean |SHAP| (Test 2025)")
        axes[1].set_xlabel("Mean |SHAP value| (ug/m3)")
    else:
        axes[1].text(0.5, 0.5, "SHAP unavailable", ha="center", va="center")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance_and_shap.png", dpi=150)
    plt.savefig(SLIDES_FIGURES_DIR / "feature_importance_shap.png", dpi=150)
    plt.close(fig)

    # 6. Station-level Test 2025 RMSE map
    if not station_df.empty:
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        sc = ax.scatter(station_df["longitude"], station_df["latitude"], c=station_df["rmse"], s=np.clip(station_df["n_obs"] / 3, 25, 130), cmap="plasma_r", edgecolors="k", alpha=0.85)
        plt.colorbar(sc, ax=ax, label="Station RMSE (ug/m3)")
        ax.set_title("Test 2025 Spatial Error Distribution by Monitoring Station")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "station_test_errors_map.png", dpi=150)
        plt.close(fig)


def run_all_experiments():
    """Execute Steps 9-12 cleanly and save all standardized CSV artifacts."""
    ensure_directories()
    random.seed(SEED)
    np.random.seed(SEED)
    sns.set_theme(style="whitegrid")

    exp_start = datetime.now().isoformat(timespec="seconds")
    hw = get_hardware_info()
    lib_vers = get_library_versions()

    dev = pd.read_csv(PROCESSED_DIR / "dev.csv")
    test_2025 = pd.read_csv(PROCESSED_DIR / "test.csv")
    post_2026 = pd.read_csv(PROCESSED_DIR / "post_test_2026.csv")
    with open(PROCESSED_DIR / "feature_groups.json", "r", encoding="utf-8") as f:
        feature_groups = json.load(f)

    all_features = sorted(set(c for cols in feature_groups.values() for c in cols))
    temp_features = sorted(set(all_features + ["latitude", "longitude"]))
    spat_features = sorted(set(all_features))  # §6.4.3: strictly exclude coords & IDs in Spatial CV

    temporal_folds = load_folds(FOLDS_DIR / "folds_temporal.json")
    spatial_folds = load_folds(FOLDS_DIR / "folds_spatial.json")
    standard_folds = load_folds(FOLDS_DIR / "folds_standard.json")

    catalog = get_model_catalog()
    results_rows = []
    hp_rows = []
    exp_rows = []
    best_params_map = {}

    # Compute persistence MAE per fold for MASE normalization
    def get_fold_baseline_mae(df_src, folds):
        maes = []
        for tr_idx, va_idx in folds:
            med = float(df_src.iloc[tr_idx]["pm25"].median())
            lag1 = df_src.iloc[va_idx]["pm25_lag_1"].fillna(med).to_numpy()
            y_va = df_src.iloc[va_idx]["pm25"].to_numpy()
            maes.append(float(np.mean(np.abs(y_va - lag1))))
        return maes

    base_mae_map = {
        "temporal": get_fold_baseline_mae(dev, temporal_folds),
        "spatial": get_fold_baseline_mae(dev, spatial_folds),
        "random_diagnostic": get_fold_baseline_mae(dev, standard_folds),
    }

    print(f"Loaded dev={len(dev)}, test_2025={len(test_2025)}, post_2026={len(post_2026)}")
    print(f"Models in catalog: {list(catalog.keys())}")

    # --- STEP 9: Hyperparameter Optimization (inner temporal on training data only) ---
    search_times = {}
    for m_name, spec in catalog.items():
        m_start = datetime.now().isoformat(timespec="seconds")
        print(f"[Tuning & CV] {m_name} ({spec['group']})...", flush=True)
        best_cfg, top3, rob_res, s_time = tune_model_on_inner_temporal(m_name, spec, dev, temporal_folds, temp_features)
        best_params_map[m_name] = best_cfg
        search_times[m_name] = s_time

        for rank_i, (val_rmse, cfg) in enumerate(top3, start=1):
            for hp_k, hp_v in (cfg.items() if cfg else [("none", "default")]):
                hp_rows.append({
                    "model_id": m_name, "model_group": spec["group"],
                    "cv_repetition": 0, "cv_fold": -1,
                    "config_rank": rank_i, "is_selected": bool(rank_i == 1),
                    "hyperparameter": hp_k, "value": str(hp_v),
                    "val_rmse": val_rmse, "robustness_variant": "reference", "delta_vs_reference": 0.0,
                })
        for v_label, v_cfg, v_rmse, v_delta in rob_res:
            for hp_k, hp_v in v_cfg.items():
                hp_rows.append({
                    "model_id": m_name, "model_group": spec["group"],
                    "cv_repetition": 0, "cv_fold": -1,
                    "config_rank": 1, "is_selected": False,
                    "hyperparameter": hp_k, "value": str(hp_v),
                    "val_rmse": v_rmse, "robustness_variant": v_label, "delta_vs_reference": v_delta,
                })

        # Evaluate across all 3 CV schemes
        schemes = [
            ("temporal", "selection", temporal_folds, temp_features, "folds_temporal.json"),
            ("spatial", "generalization", spatial_folds, spat_features, "folds_spatial.json"),
            ("random_diagnostic", "diagnostic", standard_folds, temp_features, "folds_standard.json"),
        ]
        for scheme_name, purpose, folds, feat_cols, fold_fn in schemes:
            # Classical SARIMAX evaluates naturally on temporal & random; run on spatial too for completeness
            fold_metrics = {k: [] for k in ["rmse", "mae", "r2", "mape", "smape", "nrmse", "mase"]}
            fit_times, inf_times, sizes = [], [], []
            n_params_last, n_trees_last = np.nan, np.nan

            for f_idx, (tr_idx, va_idx) in enumerate(folds):
                pipe = build_pipeline(spec, best_cfg, feat_cols)
                X_tr = dev.iloc[tr_idx][feat_cols] if not spec.get("raw_df_input") else dev.iloc[tr_idx]
                y_tr = dev.iloc[tr_idx]["pm25"].to_numpy()
                X_va = dev.iloc[va_idx][feat_cols] if not spec.get("raw_df_input") else dev.iloc[va_idx]
                y_va = dev.iloc[va_idx]["pm25"].to_numpy()

                res = evaluate_estimator_on_split(pipe, X_tr, y_tr, X_va, y_va, baseline_mae=base_mae_map[scheme_name][f_idx])
                fit_times.append(res["fit_time_sec"])
                inf_times.append(res["inference_time_sec"])
                sizes.append(res["model_size_mb"])
                n_params_last, n_trees_last = res["n_parameters"], res["n_trees"]

                for mk, mv in res["metrics"].items():
                    fold_metrics[mk].append(mv)
                    results_rows.append(make_result_row(
                        m_name, spec["group"], spec["family"], "validation", scheme_name, purpose,
                        f_idx, "fold", mk, mk == "rmse", mv, n_samples=len(y_va),
                        baseline_metric_value=base_mae_map[scheme_name][f_idx],
                        fit_time_sec=res["fit_time_sec"], search_time_sec=s_time,
                        inference_time_sec=res["inference_time_sec"], model_size_mb=res["model_size_mb"],
                        n_parameters=n_params_last, n_trees=n_trees_last, hardware=hw,
                        n_features=len(feat_cols), fold_file=fold_fn,
                    ))

            for mk, vals in fold_metrics.items():
                m_val, s_val, ci_lo, ci_hi = bootstrap_ci(vals, seed=SEED)
                results_rows.append(make_result_row(
                    m_name, spec["group"], spec["family"], "validation", scheme_name, purpose,
                    -1, "global", mk, mk == "rmse", m_val, std=s_val, ci_lower=ci_lo, ci_upper=ci_hi,
                    n_samples=len(dev), fit_time_sec=np.mean(fit_times), search_time_sec=s_time,
                    inference_time_sec=np.mean(inf_times), model_size_mb=np.mean(sizes),
                    n_parameters=n_params_last, n_trees=n_trees_last, hardware=hw,
                    n_features=len(feat_cols), fold_file=fold_fn,
                ))

        exp_rows.append({
            "model_id": m_name, "model_group": spec["group"],
            "description": f"{m_name} ({spec['family']}) daily PM2.5 t+1",
            "pipeline_hash": hashlib.md5(f"{m_name}_{best_cfg}_{len(temp_features)}".encode()).hexdigest()[:12],
            "library_versions": lib_vers, "python_version": platform.python_version(),
            "hardware": hw, "search_strategy": spec["strategy"],
            "n_trials": len(spec["configs"]), "search_space_id": f"{spec['group']}_v1",
            "fold_file": "folds_temporal.json;folds_spatial.json;folds_standard.json",
            "start_time": m_start, "end_time": datetime.now().isoformat(timespec="seconds"),
            "git_commit": "local", "notes": json.dumps({k: str(v) for k, v in best_cfg.items()}),
        })

    # --- Voting (G24) & Stacking (G25) Ensembles ---
    for ens_name, ens_group, ens_idx in [("Voting", "G24", 0), ("Stacking", "G25", 1)]:
        print(f"[Ensemble] {ens_name} ({ens_group})...")
        for scheme_name, purpose, folds, feat_cols, fold_fn in [
            ("temporal", "selection", temporal_folds, temp_features, "folds_temporal.json"),
            ("spatial", "generalization", spatial_folds, spat_features, "folds_spatial.json"),
            ("random_diagnostic", "diagnostic", standard_folds, temp_features, "folds_standard.json"),
        ]:
            fold_metrics = {k: [] for k in ["rmse", "mae", "r2", "mape", "smape", "nrmse", "mase"]}
            fit_times, inf_times, sizes = [], [], []
            for f_idx, (tr_idx, va_idx) in enumerate(folds):
                ens = build_ensembles(best_params_map, feat_cols)[ens_idx]
                res = evaluate_estimator_on_split(
                    ens, dev.iloc[tr_idx][feat_cols], dev.iloc[tr_idx]["pm25"].to_numpy(),
                    dev.iloc[va_idx][feat_cols], dev.iloc[va_idx]["pm25"].to_numpy(),
                    baseline_mae=base_mae_map[scheme_name][f_idx],
                )
                fit_times.append(res["fit_time_sec"])
                inf_times.append(res["inference_time_sec"])
                sizes.append(res["model_size_mb"])
                for mk, mv in res["metrics"].items():
                    fold_metrics[mk].append(mv)
                    results_rows.append(make_result_row(
                        ens_name, ens_group, "meta", "validation", scheme_name, purpose,
                        f_idx, "fold", mk, mk == "rmse", mv, n_samples=len(va_idx),
                        baseline_metric_value=base_mae_map[scheme_name][f_idx],
                        fit_time_sec=res["fit_time_sec"], inference_time_sec=res["inference_time_sec"],
                        model_size_mb=res["model_size_mb"], hardware=hw, n_features=len(feat_cols), fold_file=fold_fn,
                    ))
            for mk, vals in fold_metrics.items():
                m_val, s_val, ci_lo, ci_hi = bootstrap_ci(vals, seed=SEED)
                results_rows.append(make_result_row(
                    ens_name, ens_group, "meta", "validation", scheme_name, purpose,
                    -1, "global", mk, mk == "rmse", m_val, std=s_val, ci_lower=ci_lo, ci_upper=ci_hi,
                    n_samples=len(dev), fit_time_sec=np.mean(fit_times), inference_time_sec=np.mean(inf_times),
                    model_size_mb=np.mean(sizes), hardware=hw, n_features=len(feat_cols), fold_file=fold_fn,
                ))

    # --- STEP 10: Final Holdout Test 2025 & Post-2026 Drift Evaluation ---
    print("[Test 2025] Evaluating all models on independent complete 2025 holdout year...")
    test_med_fallback = float(dev["pm25"].median())
    test_base_mae = float(np.mean(np.abs(test_2025["pm25"].to_numpy() - test_2025["pm25_lag_1"].fillna(test_med_fallback).to_numpy())))
    test_preds_dict = {"observed": test_2025["pm25"].to_numpy()}

    all_model_names = list(catalog.keys()) + ["Voting", "Stacking"]
    best_model_obj = None
    best_test_rmse = float("inf")
    best_test_name = ""

    for m_name in all_model_names:
        if m_name in ("Voting", "Stacking"):
            idx = 0 if m_name == "Voting" else 1
            pipe = build_ensembles(best_params_map, temp_features)[idx]
            grp, fam = ("G24" if idx == 0 else "G25"), "meta"
            raw_in = False
        else:
            spec = catalog[m_name]
            grp, fam = spec["group"], spec["family"]
            raw_in = spec.get("raw_df_input", False)
            pipe = build_pipeline(spec, best_params_map[m_name], temp_features)

        X_tr_full = dev[temp_features] if not raw_in else dev
        y_tr_full = dev["pm25"].to_numpy()
        X_te = test_2025[temp_features] if not raw_in else test_2025
        y_te = test_2025["pm25"].to_numpy()

        res = evaluate_estimator_on_split(pipe, X_tr_full, y_tr_full, X_te, y_te, baseline_mae=test_base_mae)
        test_preds_dict[m_name] = res["preds"]
        for mk, mv in res["metrics"].items():
            results_rows.append(make_result_row(
                m_name, grp, fam, "test", "holdout_2025", "generalization",
                -1, "global", mk, mk == "rmse", mv, n_samples=len(y_te),
                baseline_metric_value=test_base_mae, fit_time_sec=res["fit_time_sec"],
                inference_time_sec=res["inference_time_sec"], model_size_mb=res["model_size_mb"],
                n_parameters=res["n_parameters"], n_trees=res["n_trees"], hardware=hw,
                n_features=len(temp_features), fold_file="test.csv",
            ))

        if res["metrics"]["rmse"] < best_test_rmse and m_name != "Persistence":
            best_test_rmse = res["metrics"]["rmse"]
            best_test_name = m_name
            best_model_obj = pipe

        # Also evaluate partial 2026 drift
        if len(post_2026) > 0:
            X_26 = post_2026[temp_features] if not raw_in else post_2026
            preds_26 = np.clip(pipe.predict(X_26), 0.0, None)
            m26 = compute_regression_metrics(post_2026["pm25"].to_numpy(), preds_26)
            for mk, mv in m26.items():
                results_rows.append(make_result_row(
                    m_name, grp, fam, "future_test_2026", "holdout_2026_partial", "generalization",
                    -1, "global", mk, mk == "rmse", mv, n_samples=len(post_2026),
                    hardware=hw, n_features=len(temp_features), fold_file="post_test_2026.csv",
                ))

    if best_model_obj is not None:
        joblib.dump(best_model_obj, MODELS_DIR / f"best_model_{best_test_name}.joblib")

    test_preds_df = pd.DataFrame(test_preds_dict)
    # Monthly breakdown on 2025 for top models + Persistence
    test_meta = test_2025[["date", "id", "sensor_name", "latitude", "longitude", "pm25"]].copy()
    test_meta["month"] = pd.to_datetime(test_meta["date"]).dt.month
    monthly_rows = []
    top_plot_models = [m for m in ["Persistence", "ElasticNet", "ExtraTrees", "XGBoost", "LightGBM", "CatBoost", "MLP", "Stacking"] if m in test_preds_dict]
    for m_name in top_plot_models:
        test_meta["pred"] = test_preds_dict[m_name]
        for month_i, grp in test_meta.groupby("month"):
            met = compute_regression_metrics(grp["pm25"], grp["pred"])
            monthly_rows.append({"model_id": m_name, "month": int(month_i), "n_obs": len(grp), **met})
    monthly_df = pd.DataFrame(monthly_rows)
    monthly_df.to_csv(RESULTS_DIR / "monthly_test_errors.csv", index=False)

    # Station-level Test 2025 errors for best model
    test_meta["best_pred"] = test_preds_dict[best_test_name]
    st_rows = []
    for (sid, sname, lat, lon), grp in test_meta.groupby(["id", "sensor_name", "latitude", "longitude"]):
        met = compute_regression_metrics(grp["pm25"], grp["best_pred"])
        st_rows.append({"id": sid, "sensor_name": sname, "latitude": lat, "longitude": lon, "n_obs": len(grp), **met})
    station_df = pd.DataFrame(st_rows)
    station_df.to_csv(RESULTS_DIR / "station_test_errors.csv", index=False)

    # --- Learning Curve (§6.4.2): 10%, 25%, 50%, 75%, 100% of dev ---
    print("[Learning Curve] Evaluating sensitivity to chronological training size...")
    lc_models = [m for m in ["ElasticNet", "ExtraTrees", "XGBoost", "LightGBM", "MLP"] if m in catalog]
    tr_full_idx, va_last_idx = temporal_folds[-1]
    X_lc_va, y_lc_va = dev.iloc[va_last_idx][temp_features], dev.iloc[va_last_idx]["pm25"].to_numpy()
    lc_rows = []
    for frac in [0.10, 0.25, 0.50, 0.75, 1.00]:
        cut = max(200, int(frac * len(tr_full_idx)))
        sub_idx = tr_full_idx[:cut]  # chronological prefix
        X_lc_tr, y_lc_tr = dev.iloc[sub_idx][temp_features], dev.iloc[sub_idx]["pm25"].to_numpy()
        for m_name in lc_models:
            spec = catalog[m_name]
            pipe = build_pipeline(spec, best_params_map[m_name], temp_features)
            res = evaluate_estimator_on_split(pipe, X_lc_tr, y_lc_tr, X_lc_va, y_lc_va)
            lc_rows.append({"model_id": m_name, "train_size": frac, "n_train": cut, **res["metrics"]})
    learning_df = pd.DataFrame(lc_rows)
    learning_df.to_csv(RESULTS_DIR / "learning_curve.csv", index=False)

    # --- Save results.csv, hyperparameters.csv, experiments.csv ---
    results_df = pd.DataFrame(results_rows)
    hp_df = pd.DataFrame(hp_rows)
    exp_df = pd.DataFrame(exp_rows)

    # --- STEP 11: Statistical Comparisons & Ablations ---
    print("[Step 11] Running paired statistical tests & ablation studies...")
    ref_comp_models = [m for m in ["Persistence", "Lasso", "ElasticNet", "Huber", "KNN", "SVR", "ExtraTrees", "GradientBoosting", "XGBoost", "LightGBM", "CatBoost", "SARIMAX", "MLP", "LSTM", "Voting", "Stacking"] if m in all_model_names]
    primary_ref = "LightGBM" if "LightGBM" in all_model_names else best_test_name
    # Find best Temporal CV model
    temp_g = results_df[(results_df["niveau"] == "global") & (results_df["cv_scheme"] == "temporal") & (results_df["metric"] == "rmse") & (results_df["dataset_split"] == "validation")]
    if not temp_g.empty:
        primary_ref = temp_g.sort_values("value").iloc[0]["model_id"]

    comparisons_df = run_statistical_comparisons(results_df, ref_comp_models, primary_model=primary_ref)
    ablation_df = run_ablation_studies(dev, temporal_folds, spatial_folds, feature_groups, all_features, best_params_map)

    # --- STEP 12: Explainability (Permutation + SHAP), Stability & Local Cases ---
    print("[Step 12] Running Permutation Importance, TreeSHAP, Ranking Stability & Local Cases...")
    fi_df, stability_df, local_df, shap_runtimes = run_explainability_and_stability(
        dev, test_2025, temporal_folds, spatial_folds, all_features, best_params_map
    )

    # Save all standardized CSV outputs to both results/ and results/B01-02/
    outputs = {
        "results.csv": results_df,
        "hyperparameters.csv": hp_df,
        "experiments.csv": exp_df,
        "comparisons.csv": comparisons_df,
        "ablation.csv": ablation_df,
        "feature_importance.csv": fi_df,
        "ranking_stability.csv": stability_df,
        "local_explanations.csv": local_df,
    }
    for fname, df_out in outputs.items():
        df_out.to_csv(RESULTS_DIR / fname, index=False, encoding="utf-8", decimal=".")
        df_out.to_csv(GROUP_RESULTS_DIR / fname, index=False, encoding="utf-8", decimal=".")

    # Generate Part 2 Figures
    generate_part2_figures(results_df, ablation_df, fi_df, learning_df, test_preds_df, monthly_df, station_df)

    part2_meta = {
        "best_temporal_cv_model": primary_ref,
        "best_test_2025_model": best_test_name,
        "best_test_2025_rmse": best_test_rmse,
        "shap_runtimes_sec": shap_runtimes,
        "n_models_evaluated": len(all_model_names),
        "completed_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(RESULTS_DIR / "part2_summary.json", "w", encoding="utf-8") as f:
        json.dump(part2_meta, f, indent=2)

    print("\nPart 2 complete!")
    print(f"  Best Temporal CV model: {primary_ref}")
    print(f"  Best Test 2025 model  : {best_test_name} (RMSE = {best_test_rmse:.4f})")
    print(f"  Saved standardized CSVs to {RESULTS_DIR} and {GROUP_RESULTS_DIR}")


if __name__ == "__main__":
    run_all_experiments()
