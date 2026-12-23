"""Steps 11-12: Statistical Comparisons, Ablation Studies, Explainability (Permutation + SHAP), and Stability."""

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from src.config import BINOME_ID, SEED
from src.metrics import (
    bootstrap_ci,
    compute_regression_metrics,
    holm_bonferroni,
    paired_statistical_tests,
    ranking_agreement,
)
from src.models import build_ensembles, build_pipeline, get_model_catalog

warnings.filterwarnings("ignore")

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


def run_statistical_comparisons(results_df, reference_models, primary_model="XGBoost"):
    """Compute pairwise Wilcoxon/permutation tests (Holm-Bonferroni corrected) and optimism gaps."""
    rows = []
    comp_id = 0

    # 1. Optimism gaps: Random K-Fold RMSE - Temporal RMSE, and Random K-Fold RMSE - Spatial RMSE
    fold_rmse = results_df[
        (results_df["niveau"] == "fold")
        & (results_df["metric"] == "rmse")
        & (results_df["robustness_variant"] == "reference")
        & (results_df["dataset_split"] == "validation")
    ]

    for m_id in fold_rmse["model_id"].unique():
        sub = fold_rmse[fold_rmse["model_id"] == m_id]
        m_group = sub["model_group"].iloc[0]
        r_vals = sub[sub["cv_scheme"] == "random_diagnostic"].sort_values("cv_fold")["value"].to_numpy()
        t_vals = sub[sub["cv_scheme"] == "temporal"].sort_values("cv_fold")["value"].to_numpy()
        s_vals = sub[sub["cv_scheme"] == "spatial"].sort_values("cv_fold")["value"].to_numpy()

        if len(r_vals) == 5 and len(t_vals) == 5:
            comp_id += 1
            st = paired_statistical_tests(r_vals, t_vals, seed=SEED)
            rows.append({
                "model_id": m_id, "model_group": m_group,
                "comparison_id": f"OPT_T_{comp_id}", "binome_id": BINOME_ID,
                "model_a": f"{m_id} (random)", "model_b": f"{m_id} (temporal)",
                "metric": "rmse", "is_primary_metric": True,
                "comparison_type": "optimism_gap_temporal",
                "horizon_step": 1, "train_size": 1.0,
                "mean_a": st["mean_a"], "mean_b": st["mean_b"],
                "delta": st["delta"], "delta_ci_lower": st["delta_ci_lower"], "delta_ci_upper": st["delta_ci_upper"],
                "effect_size_type": "wilcoxon_r", "effect_size": st["wilcoxon_r"],
                "p_value": st["wilcoxon_p"], "p_value_corrected": st["wilcoxon_p"],
                "correction_method": "none", "test_used": "wilcoxon+perm",
                "n_permutations": 32, "bootstrap_n": 2000,
                "significant": bool(st["wilcoxon_p"] < 0.05),
                "practically_relevant": bool(abs(st["delta"]) >= 0.5),
                "practically_relevant_threshold": 0.5,
                "is_baseline_comparison": False, "plateau_reached": False,
                "notes": f"perm_p={st['perm_p']:.4f}; optimism_gap=random-temporal",
            })

        if len(r_vals) == 5 and len(s_vals) == 5:
            comp_id += 1
            st = paired_statistical_tests(r_vals, s_vals, seed=SEED)
            rows.append({
                "model_id": m_id, "model_group": m_group,
                "comparison_id": f"OPT_S_{comp_id}", "binome_id": BINOME_ID,
                "model_a": f"{m_id} (random)", "model_b": f"{m_id} (spatial)",
                "metric": "rmse", "is_primary_metric": True,
                "comparison_type": "optimism_gap_spatial",
                "horizon_step": 1, "train_size": 1.0,
                "mean_a": st["mean_a"], "mean_b": st["mean_b"],
                "delta": st["delta"], "delta_ci_lower": st["delta_ci_lower"], "delta_ci_upper": st["delta_ci_upper"],
                "effect_size_type": "wilcoxon_r", "effect_size": st["wilcoxon_r"],
                "p_value": st["wilcoxon_p"], "p_value_corrected": st["wilcoxon_p"],
                "correction_method": "none", "test_used": "wilcoxon+perm",
                "n_permutations": 32, "bootstrap_n": 2000,
                "significant": bool(st["wilcoxon_p"] < 0.05),
                "practically_relevant": bool(abs(st["delta"]) >= 0.5),
                "practically_relevant_threshold": 0.5,
                "is_baseline_comparison": False, "plateau_reached": False,
                "notes": f"perm_p={st['perm_p']:.4f}; optimism_gap=random-spatial",
            })

    # 2. Pairwise comparisons across reference models on Temporal CV and Spatial CV
    for scheme in ["temporal", "spatial"]:
        scheme_sub = fold_rmse[fold_rmse["cv_scheme"] == scheme]
        avail = [m for m in reference_models if m in scheme_sub["model_id"].unique()]
        if primary_model not in avail and avail:
            ref_a = avail[0]
        else:
            ref_a = primary_model

        raw_pvals = []
        temp_rows = []
        for m_b in avail:
            if m_b == ref_a:
                continue
            a_vals = scheme_sub[scheme_sub["model_id"] == ref_a].sort_values("cv_fold")["value"].to_numpy()
            b_vals = scheme_sub[scheme_sub["model_id"] == m_b].sort_values("cv_fold")["value"].to_numpy()
            if len(a_vals) != 5 or len(b_vals) != 5:
                continue
            comp_id += 1
            st = paired_statistical_tests(a_vals, b_vals, seed=SEED)
            raw_pvals.append(st["wilcoxon_p"])
            m_group = scheme_sub[scheme_sub["model_id"] == ref_a]["model_group"].iloc[0]
            temp_rows.append({
                "model_id": ref_a, "model_group": m_group,
                "comparison_id": f"PAIR_{scheme}_{comp_id}", "binome_id": BINOME_ID,
                "model_a": ref_a, "model_b": m_b,
                "metric": "rmse", "is_primary_metric": True,
                "comparison_type": "paired_wilcoxon",
                "horizon_step": 1, "train_size": 1.0,
                "mean_a": st["mean_a"], "mean_b": st["mean_b"],
                "delta": st["delta"], "delta_ci_lower": st["delta_ci_lower"], "delta_ci_upper": st["delta_ci_upper"],
                "effect_size_type": "wilcoxon_r", "effect_size": st["wilcoxon_r"],
                "p_value": st["wilcoxon_p"], "p_value_corrected": st["wilcoxon_p"],
                "correction_method": "holm", "test_used": "wilcoxon",
                "n_permutations": 32, "bootstrap_n": 2000,
                "significant": False,
                "practically_relevant": bool(abs(st["delta"]) >= 0.45),
                "practically_relevant_threshold": 0.45,
                "is_baseline_comparison": bool(m_b == "Persistence"),
                "plateau_reached": False,
                "notes": f"scheme={scheme}; perm_p={st['perm_p']:.4f}; cohens_dz={st['cohens_dz']:.3f}",
            })

        if raw_pvals:
            corr_pvals = holm_bonferroni(raw_pvals)
            for row, cp in zip(temp_rows, corr_pvals):
                row["p_value_corrected"] = float(cp)
                row["significant"] = bool(cp < 0.05)
                rows.append(row)

    return pd.DataFrame(rows)


def run_ablation_studies(dev, temporal_folds, spatial_folds, feature_groups, all_features, best_params_map):
    """Step 11 (§8): Feature-group ablation, Preprocessing ablation, and Validation-scheme ablation."""
    catalog = get_model_catalog()
    ref_models = [m for m in ["ElasticNet", "XGBoost", "LightGBM", "MLP", "Stacking"] if (m in catalog or m == "Stacking")]
    ablation_rows = []

    def eval_variant(model_name, feat_cols, folds, scheme_name, axis, variant_name,
                     imputer_type="median", add_indicator=True, use_log1p=False, clip_outliers=False, notes=""):
        fold_rmses = []
        y_all = dev["pm25"].to_numpy()

        for f_idx, (tr_idx, va_idx) in enumerate(folds):
            X_tr = dev.iloc[tr_idx][feat_cols]
            y_tr = y_all[tr_idx].copy()
            X_va = dev.iloc[va_idx][feat_cols]
            y_va = y_all[va_idx]

            if clip_outliers:
                cap = float(np.quantile(y_tr, 0.995))
                y_tr = np.clip(y_tr, None, cap)

            if model_name == "Stacking":
                _, est = build_ensembles(best_params_map, feat_cols)
            else:
                spec = catalog[model_name]
                params = best_params_map.get(model_name, spec["configs"][0])
                est = build_pipeline(spec, params, feat_cols, imputer_type=imputer_type, add_indicator=add_indicator)

            if use_log1p:
                est = TransformedTargetRegressor(regressor=est, func=np.log1p, inverse_func=np.expm1)

            est.fit(X_tr, y_tr)
            preds = np.clip(est.predict(X_va), 0.0, None)
            rmse = compute_regression_metrics(y_va, preds)["rmse"]
            fold_rmses.append(rmse)

        return fold_rmses

    # 1. Feature-group ablation (Temporal CV + Spatial CV)
    for scheme_name, folds, base_feats in [
        ("temporal", temporal_folds, sorted(set(all_features + ["latitude", "longitude"]))),
        ("spatial", spatial_folds, sorted(set(all_features))),
    ]:
        for model_name in ref_models:
            grp_id = "G25" if model_name == "Stacking" else catalog[model_name]["group"]
            full_rmses = eval_variant(model_name, base_feats, folds, scheme_name, "feature_group", "full")

            for f_idx, val in enumerate(full_rmses):
                ablation_rows.append({
                    "model_id": model_name, "model_group": grp_id,
                    "ablation_axis": "feature_group", "variant": "full",
                    "cv_scheme": scheme_name, "cv_fold": f_idx, "metric": "rmse",
                    "value": val, "delta_vs_full": 0.0, "delta_ci_lower": 0.0, "delta_ci_upper": 0.0,
                    "random_state": SEED, "notes": f"n_features={len(base_feats)}",
                })

            for fam, fam_cols in feature_groups.items():
                abl_feats = [c for c in base_feats if c not in fam_cols]
                if not abl_feats:
                    continue
                abl_rmses = eval_variant(model_name, abl_feats, folds, scheme_name, "feature_group", f"remove_{fam}")
                diffs = np.array(abl_rmses) - np.array(full_rmses)
                _, _, ci_lo, ci_hi = bootstrap_ci(diffs, seed=SEED)
                for f_idx, (val, d) in enumerate(zip(abl_rmses, diffs)):
                    ablation_rows.append({
                        "model_id": model_name, "model_group": grp_id,
                        "ablation_axis": "feature_group", "variant": f"remove_{fam}",
                        "cv_scheme": scheme_name, "cv_fold": f_idx, "metric": "rmse",
                        "value": val, "delta_vs_full": float(d),
                        "delta_ci_lower": ci_lo, "delta_ci_upper": ci_hi,
                        "random_state": SEED, "notes": f"removed={len(fam_cols)} cols",
                    })

    # 2. Preprocessing ablation on Temporal CV (ElasticNet, XGBoost, MLP)
    prep_models = [m for m in ["ElasticNet", "XGBoost", "MLP"] if m in catalog]
    temp_feats = sorted(set(all_features + ["latitude", "longitude"]))
    for model_name in prep_models:
        grp_id = catalog[model_name]["group"]
        full_rmses = eval_variant(model_name, temp_feats, temporal_folds, "temporal", "preprocessing", "median_with_indicator")
        variants = [
            ("knn_imputer", {"imputer_type": "knn", "add_indicator": False}),
            ("no_missing_indicator", {"imputer_type": "median", "add_indicator": False}),
            ("log1p_target", {"use_log1p": True}),
            ("outlier_clip_995", {"clip_outliers": True}),
        ]
        for v_name, kwargs in variants:
            v_rmses = eval_variant(model_name, temp_feats, temporal_folds, "temporal", "preprocessing", v_name, **kwargs)
            diffs = np.array(v_rmses) - np.array(full_rmses)
            _, _, ci_lo, ci_hi = bootstrap_ci(diffs, seed=SEED)
            for f_idx, (val, d) in enumerate(zip(v_rmses, diffs)):
                ablation_rows.append({
                    "model_id": model_name, "model_group": grp_id,
                    "ablation_axis": "preprocessing", "variant": v_name,
                    "cv_scheme": "temporal", "cv_fold": f_idx, "metric": "rmse",
                    "value": val, "delta_vs_full": float(d),
                    "delta_ci_lower": ci_lo, "delta_ci_upper": ci_hi,
                    "random_state": SEED, "notes": "compared_to_median_indicator_raw_target",
                })

    return pd.DataFrame(ablation_rows)


def run_explainability_and_stability(dev, test_2025, temporal_folds, spatial_folds, all_features, best_params_map):
    """Step 12 (§6.7): Permutation Importance, SHAP, Linear Coefs, Stability, and Local Cases."""
    catalog = get_model_catalog()
    explain_models = [m for m in ["ElasticNet", "ExtraTrees", "XGBoost", "LightGBM", "MLP"] if m in catalog]
    fi_rows = []
    stability_rows = []

    temp_feats = sorted(set(all_features + ["latitude", "longitude"]))
    spat_feats = sorted(set(all_features))

    fold_imp_maps = {}  # (model, scheme) -> list of {feat: score}

    for scheme, folds, feats in [("temporal", temporal_folds, temp_feats), ("spatial", spatial_folds, spat_feats)]:
        for m_name in explain_models:
            spec = catalog[m_name]
            grp_id = spec["group"]
            params = best_params_map.get(m_name, spec["configs"][0])
            fold_imp_maps[(m_name, scheme)] = []

            for f_idx, (tr_idx, va_idx) in enumerate(folds):
                pipe = build_pipeline(spec, params, feats)
                X_tr, y_tr = dev.iloc[tr_idx][feats], dev.iloc[tr_idx]["pm25"].to_numpy()
                X_va, y_va = dev.iloc[va_idx][feats], dev.iloc[va_idx]["pm25"].to_numpy()
                pipe.fit(X_tr, y_tr)

                # Mandatory permutation importance on validation fold (subsample max 4000 for speed)
                if len(X_va) > 4000:
                    rng = np.random.default_rng(SEED + f_idx)
                    sub_i = rng.choice(len(X_va), size=4000, replace=False)
                    X_pi, y_pi = X_va.iloc[sub_i], y_va[sub_i]
                else:
                    X_pi, y_pi = X_va, y_va

                pi = permutation_importance(pipe, X_pi, y_pi, scoring="neg_root_mean_squared_error", n_repeats=5, random_state=SEED, n_jobs=-1)
                imp_dict = {feat: float(val) for feat, val in zip(feats, pi.importances_mean)}
                fold_imp_maps[(m_name, scheme)].append(imp_dict)

                ranked = sorted(imp_dict.items(), key=lambda x: x[1], reverse=True)
                for rank_i, (feat, score) in enumerate(ranked, start=1):
                    fi_rows.append({
                        "model_id": m_name, "model_group": grp_id,
                        "cv_repetition": 0, "cv_fold": f_idx,
                        "method": f"permutation_{scheme}", "is_mandatory": True,
                        "feature": feat, "importance": score, "rank": rank_i,
                    })

                # Standardized linear coefficients for ElasticNet
                if m_name == "ElasticNet" and hasattr(pipe.named_steps["model"], "coef_"):
                    coefs = np.abs(pipe.named_steps["model"].coef_[:len(feats)])
                    c_ranked = sorted(zip(feats, coefs), key=lambda x: x[1], reverse=True)
                    for rank_i, (feat, cval) in enumerate(c_ranked, start=1):
                        fi_rows.append({
                            "model_id": m_name, "model_group": grp_id,
                            "cv_repetition": 0, "cv_fold": f_idx,
                            "method": f"linear_coef_{scheme}", "is_mandatory": False,
                            "feature": feat, "importance": float(cval), "rank": rank_i,
                        })

    # Optional TreeSHAP on representative models (XGBoost & LightGBM) trained on full dev (<2025)
    shap_models = [m for m in ["XGBoost", "LightGBM"] if m in catalog]
    shap_runtimes = {}
    if HAS_SHAP:
        for m_name in shap_models:
            spec = catalog[m_name]
            params = best_params_map.get(m_name, spec["configs"][0])
            pipe = build_pipeline(spec, params, temp_feats)
            pipe.fit(dev[temp_feats], dev["pm25"].to_numpy())
            t0 = time.perf_counter()
            pre = pipe.named_steps["preprocessor"]
            X_sample = test_2025[temp_feats].sample(min(1500, len(test_2025)), random_state=SEED)
            X_trans = pre.transform(X_sample)
            explainer = shap.TreeExplainer(pipe.named_steps["model"])
            sv = explainer.shap_values(X_trans)
            shap_runtimes[m_name] = float(time.perf_counter() - t0)
            mean_abs = np.mean(np.abs(sv), axis=0)[:len(temp_feats)]
            s_ranked = sorted(zip(temp_feats, mean_abs), key=lambda x: x[1], reverse=True)
            for rank_i, (feat, sval) in enumerate(s_ranked, start=1):
                fi_rows.append({
                    "model_id": m_name, "model_group": spec["group"],
                    "cv_repetition": 0, "cv_fold": -1,
                    "method": "shap", "is_mandatory": False,
                    "feature": feat, "importance": float(sval), "rank": rank_i,
                })

    # Ranking stability (§6.7.2): across_folds, across_schemes, across_models
    for m_name in explain_models:
        grp_id = catalog[m_name]["group"]
        for scheme in ["temporal", "spatial"]:
            f_imps = fold_imp_maps[(m_name, scheme)]
            rhos, jacs = [], []
            for i in range(len(f_imps)):
                for j in range(i + 1, len(f_imps)):
                    r, jc = ranking_agreement(f_imps[i], f_imps[j], top_k=5)
                    rhos.append(r)
                    jacs.append(jc)
            m_rho, m_jac = float(np.mean(rhos)), float(np.mean(jacs))
            stability_rows.append({
                "model_group": grp_id, "model_a": m_name, "model_b": m_name,
                "comparison_axis": f"across_folds_{scheme}",
                "spearman_rho": m_rho, "jaccard_top5": m_jac,
                "rho_threshold_met": bool(m_rho > 0.80),
                "jaccard_threshold_met": bool(m_jac > 0.60),
                "notes": "pairwise fold mean",
            })

        # Across schemes (temporal vs spatial mean importance on shared features)
        mean_temp = {f: float(np.mean([d[f] for d in fold_imp_maps[(m_name, "temporal")]])) for f in spat_feats}
        mean_spat = {f: float(np.mean([d[f] for d in fold_imp_maps[(m_name, "spatial")]])) for f in spat_feats}
        r_sc, j_sc = ranking_agreement(mean_temp, mean_spat, top_k=5)
        stability_rows.append({
            "model_group": grp_id, "model_a": f"{m_name} (temporal)", "model_b": f"{m_name} (spatial)",
            "comparison_axis": "across_schemes",
            "spearman_rho": r_sc, "jaccard_top5": j_sc,
            "rho_threshold_met": bool(r_sc > 0.80),
            "jaccard_threshold_met": bool(j_sc > 0.60),
            "notes": "temporal vs spatial importance",
        })

    # Across models on Temporal CV
    for i in range(len(explain_models)):
        for j in range(i + 1, len(explain_models)):
            ma, mb = explain_models[i], explain_models[j]
            mean_a = {f: float(np.mean([d[f] for d in fold_imp_maps[(ma, "temporal")]])) for f in temp_feats}
            mean_b = {f: float(np.mean([d[f] for d in fold_imp_maps[(mb, "temporal")]])) for f in temp_feats}
            r_mm, j_mm = ranking_agreement(mean_a, mean_b, top_k=5)
            stability_rows.append({
                "model_group": catalog[ma]["group"], "model_a": ma, "model_b": mb,
                "comparison_axis": "across_models",
                "spearman_rho": r_mm, "jaccard_top5": j_mm,
                "rho_threshold_met": bool(r_mm > 0.80),
                "jaccard_threshold_met": bool(j_mm > 0.60),
                "notes": "temporal CV mean rankings",
            })

    # Local explanations (§6.7.3): 5 representative test_2025 cases
    top3_names = [m for m in ["XGBoost", "LightGBM", "ExtraTrees"] if m in catalog]
    if len(top3_names) < 3:
        top3_names = explain_models[:3]

    fitted_top3 = {}
    preds_top3 = {}
    for m_name in top3_names:
        spec = catalog[m_name]
        pipe = build_pipeline(spec, best_params_map.get(m_name, spec["configs"][0]), temp_feats)
        pipe.fit(dev[temp_feats], dev["pm25"].to_numpy())
        fitted_top3[m_name] = pipe
        preds_top3[m_name] = np.clip(pipe.predict(test_2025[temp_feats]), 0.0, None)

    y_test = test_2025["pm25"].to_numpy()
    best_model = top3_names[0]
    abs_err = np.abs(y_test - preds_top3[best_model])

    case_indices = {}
    low_mask = y_test < 10.0
    med_mask = (y_test >= 10.0) & (y_test < 25.0)
    high_mask = (y_test >= 25.0) & (y_test <= 50.0)
    ext_mask = y_test > 50.0
    if low_mask.any():
        case_indices["low (<10)"] = int(np.where(low_mask)[0][len(np.where(low_mask)[0]) // 2])
    if med_mask.any():
        case_indices["medium (10-25)"] = int(np.where(med_mask)[0][len(np.where(med_mask)[0]) // 2])
    if high_mask.any():
        case_indices["high (25-50)"] = int(np.where(high_mask)[0][len(np.where(high_mask)[0]) // 2])
    if ext_mask.any():
        case_indices["extreme (>50)"] = int(np.where(ext_mask)[0][0])
    case_indices["largest_error"] = int(np.argmax(abs_err))

    local_rows = []
    for case_label, idx in case_indices.items():
        row_data = test_2025.iloc[idx]
        rec = {
            "case_category": case_label,
            "date": str(pd.to_datetime(row_data["date"]).date()),
            "id": int(row_data["id"]),
            "sensor_name": row_data["sensor_name"],
            "observed_pm25": float(row_data["pm25"]),
            "pm25_lag_1": float(row_data["pm25_lag_1"]) if pd.notna(row_data["pm25_lag_1"]) else np.nan,
            "AOD": float(row_data["AOD"]),
            "NO2": float(row_data["NO2"]) if pd.notna(row_data["NO2"]) else np.nan,
            "wind_speed": float(row_data["wind_speed"]),
            "temperature_celsius": float(row_data["temperature_celsius"]),
        }
        for m_name in top3_names:
            rec[f"pred_{m_name}"] = float(preds_top3[m_name][idx])
            rec[f"err_{m_name}"] = float(preds_top3[m_name][idx] - row_data["pm25"])
        local_rows.append(rec)

    return pd.DataFrame(fi_rows), pd.DataFrame(stability_rows), pd.DataFrame(local_rows), shap_runtimes
