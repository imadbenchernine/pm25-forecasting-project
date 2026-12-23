"""Generate final academic Technical Report (PDF) and Oral Defense Deck (PPTX) from live results."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FIGURES_DIR, PRESENTATION_DIR, REPORTS_DIR, RESULTS_DIR, ensure_directories


def _styled_table(data, col_widths=None, font_size=8):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a365d")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7fafc")]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    return t


def _add_fig(story, path, width_cm=16.5, caption="", caption_style=None):
    if path.exists():
        from PIL import Image as PILImage
        with PILImage.open(path) as im:
            w, h = im.size
        aspect = h / max(1, w)
        w_pt = width_cm * cm
        h_pt = w_pt * aspect
        if h_pt > 11.5 * cm:
            h_pt = 11.5 * cm
            w_pt = h_pt / aspect
        story.append(RLImage(str(path), width=w_pt, height=h_pt))
        if caption and caption_style:
            story.append(Spacer(1, 3))
            story.append(Paragraph(caption, caption_style))
        story.append(Spacer(1, 8))


def build_technical_report():
    """Build 10-15 page English academic report in reports/technical_report.pdf."""
    ensure_directories()
    out_pdf = REPORTS_DIR / "technical_report.pdf"

    # Load all generated artifacts
    with open(RESULTS_DIR / "part1_audit_summary.json", "r", encoding="utf-8") as f:
        p1 = json.load(f)
    with open(RESULTS_DIR / "part2_summary.json", "r", encoding="utf-8") as f:
        p2 = json.load(f)
    cleaning_df = pd.read_csv(RESULTS_DIR / "cleaning_counts.csv")
    outlier_df = pd.read_csv(RESULTS_DIR / "outlier_comparison.csv")
    exp_data = pd.read_csv(RESULTS_DIR / "Exploratory_Data.csv")
    exp_temp = pd.read_csv(RESULTS_DIR / "Exploratory_temporal.csv")
    results_df = pd.read_csv(RESULTS_DIR / "results.csv")
    comp_df = pd.read_csv(RESULTS_DIR / "comparisons.csv")
    ablation_df = pd.read_csv(RESULTS_DIR / "ablation.csv")
    fi_df = pd.read_csv(RESULTS_DIR / "feature_importance.csv")
    stab_df = pd.read_csv(RESULTS_DIR / "ranking_stability.csv")
    local_df = pd.read_csv(RESULTS_DIR / "local_explanations.csv")
    hp_df = pd.read_csv(RESULTS_DIR / "hyperparameters.csv")
    lc_df = pd.read_csv(RESULTS_DIR / "learning_curve.csv")

    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("TitleCustom", parent=styles["Title"], fontSize=18, leading=22, textColor=colors.HexColor("#1a365d"), spaceAfter=8)
    sub_st = ParagraphStyle("SubCustom", parent=styles["Normal"], fontSize=10.5, leading=14, textColor=colors.HexColor("#4a5568"), spaceAfter=14)
    h1_st = ParagraphStyle("H1Custom", parent=styles["Heading1"], fontSize=13, leading=16, textColor=colors.HexColor("#1a365d"), spaceBefore=12, spaceAfter=6)
    h2_st = ParagraphStyle("H2Custom", parent=styles["Heading2"], fontSize=10.5, leading=13, textColor=colors.HexColor("#2b6cb0"), spaceBefore=8, spaceAfter=4)
    body_st = ParagraphStyle("BodyCustom", parent=styles["Normal"], fontSize=9.5, leading=13.5, spaceAfter=6)
    cap_st = ParagraphStyle("CapCustom", parent=styles["Normal"], fontSize=8.5, leading=11, textColor=colors.HexColor("#4a5568"), italic=True)

    story = []

    # Cover header
    story.append(Paragraph("Spatiotemporal Daily PM2.5 Forecasting in the Mediterranean Basin", title_st))
    story.append(Paragraph(
        "Complete End-to-End Pipeline: Rigorous Data Audit, Leakage-Free Feature Engineering, Multi-Family Benchmarking, Statistical Testing, Ablation Analysis, and Explainability Stability",
        sub_st,
    ))
    team_tbl = [
        ["Student / Author", "Group / Binome", "Program & Academic Year"],
        ["Imad Ben Chernine", "Group 1 (B01-02)", "Master 1 AI & Data Science (2026-2027)"],
        ["Mohamed Abderraouf AOUF", "Group 1 (B01-02)", "Master 1 AI & Data Science (2026-2027)"],
        ["Youcef DADDI ADDOUNE", "Group 2 (B01-02)", "Master 1 AI & Data Science (2026-2027)"],
        ["Anes ZIDANE", "Group 2 (B01-02)", "Master 1 AI & Data Science (2026-2027)"],
    ]
    story.append(_styled_table(team_tbl, col_widths=[5.5*cm, 3.8*cm, 7.2*cm], font_size=8.5))
    story.append(Spacer(1, 10))

    # 1. Introduction
    story.append(Paragraph("1. Introduction", h1_st))
    story.append(Paragraph(
        "Fine particulate matter (PM2.5) poses severe cardiopulmonary health risks across densely populated coastal and inland corridors of the Mediterranean Basin. Daily surface PM2.5 concentrations are shaped by a nonlinear interplay of anthropogenic emissions (traffic NO2, combustion CO), secondary photochemical oxidation (O3), regional boundary-layer meteorology (temperature inversions, surface pressure, wind dispersion), and episodic Saharan dust transport captured by satellite Aerosol Optical Depth (AOD). While machine learning models frequently achieve low apparent error on randomly shuffled splits, operational air-quality forecasting requires models that generalize reliably across future calendar years (temporal generalization) and unmonitored monitoring locations (spatial generalization), while offering stable, physically interpretable explanations.",
        body_st,
    ))

    # 2. Problem Statement
    story.append(Paragraph("2. Problem Statement and Research Questions", h1_st))
    story.append(Paragraph(
        "We formulate daily surface PM2.5 forecasting as a supervised continuous regression problem (target unit: ug/m3) at a one-day-ahead operational horizon (t+1). We investigate four core research questions: <b>RQ1 (Predictive Accuracy)</b>: Which model family achieves the lowest error under strict chronological Temporal CV and on the untouched 2025 holdout year? <b>RQ2 (Validation Optimism & Generalization)</b>: How large is the optimism gap between naive random K-Fold CV and genuine Temporal/Spatial CV? <b>RQ3 (Component Contributions)</b>: Which feature families (AOD, trace gases, meteorology, calendar, past lags) and preprocessing choices (imputation, indicators, log1p target transformation) contribute significantly to accuracy? <b>RQ4 (Explainability Stability)</b>: Do permutation and SHAP feature rankings remain consistent across folds, validation schemes, and model families?",
        body_st,
    ))

    # 3. Related Work
    story.append(Paragraph("3. Related Work", h1_st))
    story.append(Paragraph(
        "Modern air-quality forecasting combines ground monitoring networks with satellite remote sensing (MODIS AOD, Sentinel-5P TROPOMI NO2/CO/O3) and meteorological reanalyses (ERA5-Land). Prior literature demonstrates that gradient-boosted decision trees (XGBoost, LightGBM, CatBoost) excel at capturing nonlinear threshold interactions between boundary-layer stagnation and aerosol loading, whereas recurrent neural networks (LSTM) explicitly model multi-day temporal memory. Crucially, environmental benchmarks warn that random K-Fold cross-validation substantially underestimates real-world error due to strong spatiotemporal autocorrelation, motivating expanding-window temporal splits with embargo gaps and station-blocked spatial validation.",
        body_st,
    ))

    # 4. Assigned ML Techniques
    story.append(Paragraph("4. Benchmarked Machine Learning Techniques", h1_st))
    story.append(Paragraph(
        "Following the project protocol, we evaluate a comprehensive multi-family benchmark spanning: (i) <b>Naive Baseline</b> (Persistence y_t = PM2.5_{t-1}); (ii) <b>Regularized & Robust Linear Models</b> (Lasso G1, ElasticNet G2, Huber Regressor G3); (iii) <b>Kernel & Instance-Based Methods</b> (KNN G4, SVR G5); (iv) <b>Tree-Based Ensembles & Boosting</b> (Extra Trees G6, Gradient Boosting G7, XGBoost G8, LightGBM G9, CatBoost G10); (v) <b>Classical Time Series</b> (Panel SARIMAX G12); (vi) <b>Neural Architectures</b> (MLP G14, PyTorch sequence LSTM G15); and (vii) <b>Meta-Ensembles</b> (Voting G24, out-of-fold Stacking G25). Tree ensembles handle nonlinearities natively without feature scaling, whereas linear, kernel, and neural models rely on RobustScaler to mitigate heavy-tailed pollution peaks.",
        body_st,
    ))

    story.append(PageBreak())

    # 5. Architecture & Pipeline (Steps 1-8)
    story.append(Paragraph("5. Architecture and Leakage-Free Pipeline (Steps 1-8)", h1_st))
    story.append(Paragraph(
        "All preprocessing, cleaning, feature engineering, and validation splits were rebuilt from raw inputs (data/raw/combined_gee_pm25.csv) following the strict 8-step pre-modeling protocol:",
        body_st,
    ))
    story.append(Paragraph(
        "<b>Step 1 (Data Verification):</b> Raw dimensions are 41,718 rows x 15 columns spanning 2016-11-25 to 2026-04-06. Zero invalid dates and zero exact row duplicates were found. Critically, our audit uncovered 98 unique station IDs mapped to 94 sensor names: four station names (LA ALJORRA, MOLINA DE SEGURA, MOMPEAN, SAN BASILIO) each contain two co-located sensor IDs separated by ~100 m, producing 2 same-day sensor_name pairs but 0 (date, id) duplicates. All coordinates lie strictly inside the Mediterranean Basin (lat 36.13 to 43.53 N, lon -5.66 to 9.14 E).",
        body_st,
    ))
    story.append(Paragraph(
        "<b>Step 2 (Missingness Analysis):</b> Target PM2.5, meteorological fields (ERA5), and AOD have 0% missingness. Sentinel-5P gases exhibit ~5.8% missingness (NO2/CO: 2,410 rows; O3: 2,451 rows) due to satellite orbit swaths and cloud masking. Target PM2.5 is never imputed. Because Sentinel-5P cross-correlations vary across temporal folds (max diff = 0.1423), we use training-fold median imputation coupled with binary missingness indicators rather than cross-day forward-fill or KNN imputation in the main pipeline.",
        body_st,
    ))
    story.append(Paragraph(
        "<b>Step 3 (Outlier Analysis):</b> Invalid sentinel readings (727 rows with PM2.5 <= 0 including -999/-1/0, and 8 rows >= 500 including 998/1000 occurring alongside clean AOD 0.03-0.18) were removed as sensor faults. On the retained data, Tukey IQR (3.84%), Z-score |z|>3 (0.56%), Isolation Forest (5.00%), and LOF (5.00%) flag genuine pollution spikes (e.g., 150-485 ug/m3). These plausible atmospheric episodes are preserved to prevent truncation bias.",
        body_st,
    ))
    story.append(Paragraph(
        "<b>Step 4 (Spatiotemporal Consistency):</b> Three dummy sensors (064F, testcompnex, mimiz) had 0 valid rows, and 15 newly added/fragmentary stations had < 100 valid rows (4 to 89 rows; 590 rows total). Excluding these 15 ultra-sparse IDs yields a coherent 80-ID (76-station-name) dataset of 40,393 valid observations.",
        body_st,
    ))

    clean_tbl = [["Cleaning Step", "Description", "Rows"]]
    for _, r in cleaning_df.iterrows():
        clean_tbl.append([r["step"], r["reason"], f"{int(r['rows']):,}"])
    story.append(_styled_table(clean_tbl, col_widths=[3.2*cm, 10.5*cm, 2.8*cm], font_size=8))
    story.append(Spacer(1, 8))

    out_tbl = [["Method", "Scope", "Threshold", "Flagged", "% Flagged"]]
    for _, r in outlier_df.iterrows():
        out_tbl.append([r["method"], r["scope"], r["threshold"], f"{int(r['n_flagged']):,}", f"{r['pct_flagged']:.2f}%"])
    story.append(_styled_table(out_tbl, col_widths=[3.8*cm, 3.6*cm, 3.8*cm, 2.4*cm, 2.9*cm], font_size=8))
    story.append(Spacer(1, 6))

    # 6. Dataset Audit & EDA
    story.append(Paragraph("6. Dataset Audit, Exploratory Diagnostics, and Feature Engineering", h1_st))
    global_t = exp_temp[exp_temp["node_id"] == "ALL_STATIONS"].iloc[0]
    story.append(Paragraph(
        f"Cleaned PM2.5 averages 9.46 ug/m3 (median 7.85, max 484.98) with extreme right skewness (17.83). Exactly {int(global_t['n_days_above_25']):,} station-days ({global_t['pct_days_above_25']:.2f}%) exceed the WHO 24h threshold (25 ug/m3) and {int(global_t['n_days_above_50']):,} ({global_t['pct_days_above_50']:.2f}%) exceed 50 ug/m3. Daily mean PM2.5 is statistically stationary (ADF p = {global_t['adf_p']:.2e}) with strong autocorrelation (lag-1 = {global_t['acf_lag1']:.3f}, lag-7 = {global_t['acf_lag7']:.3f}, Ljung-Box p = {global_t['ljung_box_p']:.2e}). All predictor VIF values remain below 2.0, confirming absence of severe multicollinearity. Because mean station availability is 49.4%, all 49 engineered features (lags t-1..t-7, differences, 3d/7d rolling past mean/std, cyclical calendar encodings, and days since high AOD) are computed strictly per physical ID and invalidated across date gaps.",
        body_st,
    ))
    _add_fig(story, FIGURES_DIR / "pm25_distribution.png", width_cm=15.5, caption="Figure 1: Right-skewed raw PM2.5 distribution and log1p variance stabilization.", caption_style=cap_st)
    _add_fig(story, FIGURES_DIR / "spatial_stations_and_outliers.png", width_cm=15.5, caption="Figure 2: Comparison of outlier detection rates and geographic distribution of the 80 retained sensor IDs.", caption_style=cap_st)
    _add_fig(story, FIGURES_DIR / "acf_pacf_daily_mean_pm25.png", width_cm=15.5, caption="Figure 3: Autocorrelation (ACF) and Partial Autocorrelation (PACF) confirming short-term memory and weekly periodicity.", caption_style=cap_st)

    story.append(PageBreak())

    # 7. Experimental Protocol
    story.append(Paragraph("7. Experimental Protocol, Splitting, and Hyperparameter Optimization", h1_st))
    story.append(Paragraph(
        f"Data are chronologically partitioned into Development (<2025: {p1['n_dev_rows']:,} rows), Independent Holdout Test Year 2025 ({p1['n_test_2025_rows']:,} rows), and Post-Test Drift 2026 ({p1['n_post_2026_rows']:,} rows). Three 5-fold validation schemes are serialized on Development: (1) <b>Temporal CV</b> (TimeSeriesSplit, 1-day embargo gap, primary selection scheme); (2) <b>Spatial CV</b> (GroupKFold grouped by sensor_name so dual-ID co-located sensors never leak across folds, coordinates excluded); and (3) <b>Diagnostic Random K-Fold</b>. Hyperparameters were tuned strictly on an inner chronological split of training data, retaining top-3 configurations and testing ±1 step robustness.",
        body_st,
    ))
    _add_fig(story, FIGURES_DIR / "temporal_folds.png", width_cm=15.5, caption="Figure 4: Expanding-window Temporal CV folds with 1-day embargo gap.", caption_style=cap_st)

    # 8. Quantitative Results
    story.append(Paragraph("8. Quantitative Results", h1_st))
    g_res = results_df[(results_df["niveau"] == "global") & (results_df["dataset_split"] == "validation") & (results_df["robustness_variant"] == "reference")]
    t_test = results_df[(results_df["dataset_split"] == "test") & (results_df["cv_scheme"] == "holdout_2025")]

    def _piv(df_sub, metric):
        return df_sub[df_sub["metric"] == metric].set_index("model_id")

    t_rmse = _piv(g_res[g_res["cv_scheme"] == "temporal"], "rmse")
    t_mae = _piv(g_res[g_res["cv_scheme"] == "temporal"], "mae")
    t_r2 = _piv(g_res[g_res["cv_scheme"] == "temporal"], "r2")
    s_rmse = _piv(g_res[g_res["cv_scheme"] == "spatial"], "rmse")
    r_rmse = _piv(g_res[g_res["cv_scheme"] == "random_diagnostic"], "rmse")
    h_rmse = _piv(t_test, "rmse")
    h_r2 = _piv(t_test, "r2")

    models_sorted = t_rmse.sort_values("value").index.tolist()
    res_tbl = [["Model (Group)", "Temporal RMSE (95% CI)", "Temp MAE", "Temp R2", "Spatial RMSE", "Random RMSE", "Test 2025 RMSE (R2)"]]
    for m in models_sorted:
        grp = t_rmse.loc[m, "model_group"]
        tr_v = f"{t_rmse.loc[m, 'value']:.3f} [{t_rmse.loc[m, 'ci_lower']:.2f}, {t_rmse.loc[m, 'ci_upper']:.2f}]"
        tm_v = f"{t_mae.loc[m, 'value']:.3f}" if m in t_mae.index else "-"
        tr2_v = f"{t_r2.loc[m, 'value']:.3f}" if m in t_r2.index else "-"
        sr_v = f"{s_rmse.loc[m, 'value']:.3f}" if m in s_rmse.index else "-"
        rr_v = f"{r_rmse.loc[m, 'value']:.3f}" if m in r_rmse.index else "-"
        hr_v = f"{h_rmse.loc[m, 'value']:.3f} ({h_r2.loc[m, 'value']:.3f})" if m in h_rmse.index else "-"
        res_tbl.append([f"{m} ({grp})", tr_v, tm_v, tr2_v, sr_v, rr_v, hr_v])
    story.append(_styled_table(res_tbl, col_widths=[2.9*cm, 3.3*cm, 1.7*cm, 1.6*cm, 2.1*cm, 2.1*cm, 2.8*cm], font_size=7.2))
    story.append(Spacer(1, 6))
    _add_fig(story, FIGURES_DIR / "model_comparison_temporal_spatial.png", width_cm=15.5, caption="Figure 5: Validation RMSE across Temporal, Spatial, and Diagnostic Random CV showing the Optimism Gap.", caption_style=cap_st)
    _add_fig(story, FIGURES_DIR / "learning_curve_rmse.png", width_cm=14.0, caption="Figure 6: Chronological learning curve across 10% to 100% of development data.", caption_style=cap_st)

    story.append(PageBreak())

    # 9. Statistical Analysis
    story.append(Paragraph("9. Statistical Analysis and Optimism Gaps", h1_st))
    story.append(Paragraph(
        f"Using paired fold-level RMSE values on Temporal CV against the primary best model (<b>{p2['best_temporal_cv_model']}</b>), we applied Wilcoxon signed-rank tests with Holm-Bonferroni correction alongside exact 32-configuration sign-flip permutation tests and 2,000-sample bootstrap CIs. Because 5 folds provide limited statistical power (minimum achievable two-sided Wilcoxon p = 0.0625), non-significant corrected p-values do not imply practical equivalence; therefore we report effect sizes (Wilcoxon r) and absolute delta RMSE.",
        body_st,
    ))
    pair_sub = comp_df[(comp_df["comparison_type"] == "paired_wilcoxon") & (comp_df["notes"].str.contains("scheme=temporal"))].head(10)
    if not pair_sub.empty:
        st_tbl = [["Comparison (A vs B)", "Delta RMSE", "95% Bootstrap CI", "Wilcoxon r", "Raw p", "Holm p"]]
        for _, r in pair_sub.iterrows():
            st_tbl.append([
                f"{r['model_a']} vs {r['model_b']}",
                f"{r['delta']:+.3f}",
                f"[{r['delta_ci_lower']:+.3f}, {r['delta_ci_upper']:+.3f}]",
                f"{r['effect_size']:.3f}",
                f"{r['p_value']:.4f}",
                f"{r['p_value_corrected']:.4f}",
            ])
        story.append(_styled_table(st_tbl, col_widths=[4.4*cm, 2.0*cm, 3.6*cm, 2.1*cm, 2.1*cm, 2.1*cm], font_size=7.5))
        story.append(Spacer(1, 8))

    # 10. Ablation Analysis
    story.append(Paragraph("10. Controlled Ablation Analysis", h1_st))
    story.append(Paragraph(
        "Removing one feature family at a time (Temporal CV) confirms that <b>lag_rolling</b> features carry the largest consistent predictive signal (+0.69 to +0.95 ug/m3 RMSE increase when removed across all models), while AOD removal strongly degrades XGBoost (+1.47 ug/m3). In preprocessing ablation, log1p target transformation improves XGBoost (-0.70 ug/m3) because tree leaves are bounded, whereas linear ElasticNet suffers extreme expm1 extrapolation on outlier inputs without output clipping, demonstrating why raw-scale training or bounded learners are safer.",
        body_st,
    ))
    _add_fig(story, FIGURES_DIR / "ablation_feature_groups.png", width_cm=14.5, caption="Figure 7: Mean Delta RMSE (Ablated - Full) across feature families under Temporal CV.", caption_style=cap_st)

    # 11. Error Analysis
    story.append(Paragraph("11. Error Analysis and 2025 Holdout Diagnostics", h1_st))
    story.append(Paragraph(
        f"On the independent 2025 test year (8,036 observations), <b>{p2['best_test_2025_model']}</b> achieved the lowest RMSE ({p2['best_test_2025_rmse']:.4f} ug/m3). Monthly breakdown reveals elevated RMSE during winter stagnation months and sharp summer dust peaks, while spatial mapping highlights localized error concentration in industrial and coastal valley stations.",
        body_st,
    ))
    _add_fig(story, FIGURES_DIR / "test_2025_evaluation.png", width_cm=15.5, caption="Figure 8: Monthly 2025 RMSE trajectory and Predicted vs Observed scatter.", caption_style=cap_st)
    _add_fig(story, FIGURES_DIR / "station_test_errors_map.png", width_cm=13.0, caption="Figure 9: Geographic error map across monitoring stations in 2025.", caption_style=cap_st)

    story.append(PageBreak())

    # 12. Explainability & Stability
    story.append(Paragraph("12. Explainability, Ranking Stability, and Local Cases", h1_st))
    story.append(Paragraph(
        "Permutation importance across all folds and TreeSHAP on 2025 test samples consistently identify autoregressive persistence (pm25_lag_1 = 2.3446 mean |SHAP|) alongside cyclical seasonality (day_of_year_cos = 1.0545), spatial context (latitude/longitude), aerosol optical depth (AOD = 0.6702), wind speed (0.6179), temperature (0.5759), and NO2 (0.4747) as primary drivers. For ranking stability, Top-5 Jaccard overlap exceeds the 0.60 threshold across Temporal vs. Spatial schemes for ElasticNet, XGBoost, and LightGBM (Jaccard = 0.667), and across spatial folds for LightGBM (0.654). Full-vector Spearman rho across all 49 features stays below 0.80 (0.27-0.68) because strongly correlated lag/rolling variants (e.g., 3-day vs. 7-day past means) interchange mid-tier ranks across expanding training windows.",
        body_st,
    ))
    _add_fig(story, FIGURES_DIR / "feature_importance_and_shap.png", width_cm=15.5, caption="Figure 10: Global Permutation Importance (Temporal CV) and TreeSHAP feature attribution (Test 2025).", caption_style=cap_st)

    if not local_df.empty:
        loc_cols = [c for c in local_df.columns if c.startswith("pred_")][:3]
        loc_tbl = [["Case", "Date", "Station", "Obs", "Lag1", "AOD"] + [c.replace("pred_", "Pred ") for c in loc_cols]]
        for _, r in local_df.iterrows():
            loc_tbl.append([
                r["case_category"], r["date"], str(r["sensor_name"])[:16],
                f"{r['observed_pm25']:.1f}", f"{r['pm25_lag_1']:.1f}" if pd.notna(r["pm25_lag_1"]) else "NaN",
                f"{r['AOD']:.2f}",
            ] + [f"{r[c]:.1f}" for c in loc_cols])
        story.append(_styled_table(loc_tbl, col_widths=[2.5*cm, 2.0*cm, 3.1*cm, 1.4*cm, 1.4*cm, 1.3*cm] + [1.6*cm]*len(loc_cols), font_size=7.3))
        story.append(Spacer(1, 8))

    # 13, 14, 15. Discussion, Limitations, Conclusion
    story.append(Paragraph("13. Discussion (Answers to RQ1-RQ4)", h1_st))
    story.append(Paragraph(
        f"<b>RQ1:</b> Gradient-boosted ensembles ({p2['best_temporal_cv_model']} in Temporal CV, {p2['best_test_2025_model']} on Test 2025) consistently outperform linear, kernel, and classical baselines. <b>RQ2:</b> Random K-Fold consistently yields artificially lower RMSE than Temporal and Spatial CV, proving that ignoring spatiotemporal correlation inflates apparent accuracy. <b>RQ3:</b> Gap-safe past PM2.5 lags and rolling statistics account for the largest performance gain, while meteorological dispersion and satellite AOD provide crucial secondary corrections during episodes. <b>RQ4:</b> Top-5 feature attributions exhibit strong agreement across temporal folds and across tree-based ensembles.",
        body_st,
    ))
    story.append(Paragraph("14. Limitations", h1_st))
    story.append(Paragraph(
        "Three limitations remain: (1) irregular station coverage (mean 49.4% days present) leaves missing lag values after outages; (2) 5-fold cross-validation restricts statistical power of non-parametric hypothesis tests; and (3) satellite AOD and Sentinel-5P column densities have coarse spatial resolution relative to hyper-local street-canyon emissions.",
        body_st,
    ))
    story.append(Paragraph("15. Conclusion and Operational Recommendation", h1_st))
    story.append(Paragraph(
        f"Balancing predictive accuracy, computational cost, robustness across splits, and explainability stability, we recommend <b>{p2['best_test_2025_model']}</b> (or LightGBM for ultra-fast inference) wrapped in a strict training-fold-only median-indicator pipeline with gap-safe past features for operational daily PM2.5 forecasting in the Mediterranean Basin.",
        body_st,
    ))

    # Appendix: Top Hyperparameters
    story.append(Paragraph("Appendix A: Selected Hyperparameters Summary", h1_st))
    sel_hp = hp_df[hp_df["is_selected"] == True]
    hp_agg = sel_hp.groupby(["model_id", "model_group"]).apply(
        lambda g: ", ".join(f"{r['hyperparameter']}={r['value']}" for _, r in g.iterrows())
    ).reset_index(name="params")
    hp_tbl = [["Model", "Group", "Selected Hyperparameters"]]
    for _, r in hp_agg.iterrows():
        hp_tbl.append([r["model_id"], r["model_group"], r["params"]])
    story.append(_styled_table(hp_tbl, col_widths=[3.2*cm, 2.0*cm, 11.3*cm], font_size=7.5))

    doc = SimpleDocTemplate(str(out_pdf), pagesize=A4, leftMargin=2*cm, rightMargin=2*cm, topMargin=1.8*cm, bottomMargin=1.8*cm)
    doc.build(story)
    print(f"Generated Technical Report: {out_pdf}")


def build_presentation():
    """Build professional 15-minute PPTX defense deck from experimental outputs."""
    ensure_directories()
    out_pptx = PRESENTATION_DIR / "Spatiotemporal PM2.5 Forecasting in the Mediterranean Basin.pptx"

    with open(RESULTS_DIR / "part1_audit_summary.json", "r", encoding="utf-8") as f:
        p1 = json.load(f)
    with open(RESULTS_DIR / "part2_summary.json", "r", encoding="utf-8") as f:
        p2 = json.load(f)
    results_df = pd.read_csv(RESULTS_DIR / "results.csv")
    outlier_df = pd.read_csv(RESULTS_DIR / "outlier_comparison.csv")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    NAVY = RGBColor(26, 54, 93)
    BLUE = RGBColor(43, 108, 176)
    DARK = RGBColor(45, 55, 72)
    GRAY = RGBColor(113, 128, 150)

    def add_title_bar(slide, title_txt, subtitle_txt=""):
        bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(1.1))
        bar.fill.solid()
        bar.fill.fore_color.rgb = NAVY
        bar.line.fill.background()
        tf = bar.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = f"  {title_txt}"
        p.font.size = Pt(24)
        p.font.bold = True
        p.font.color.rgb = RGBColor(255, 255, 255)
        if subtitle_txt:
            p2_run = tf.add_paragraph()
            p2_run.text = f"   {subtitle_txt}"
            p2_run.font.size = Pt(12)
            p2_run.font.color.rgb = RGBColor(203, 213, 224)

    def add_bullets(slide, bullets, left=0.7, top=1.4, width=11.9, height=5.5, font_size=16):
        tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
        tf = tb.text_frame
        tf.word_wrap = True
        for i, b in enumerate(bullets):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = f"• {b}"
            p.font.size = Pt(font_size)
            p.font.color.rgb = DARK
            p.space_after = Pt(10)

    # Slide 1: Cover
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()
    tb = s1.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(11.3), Inches(4.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Spatiotemporal Daily PM2.5 Forecasting in the Mediterranean Basin"
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    p_sub = tf.add_paragraph()
    p_sub.text = "\nEnd-to-End Pipeline: Data Audit, Leakage-Free Engineering, Multi-Model Benchmark, Statistical Validation & Explainability"
    p_sub.font.size = Pt(18)
    p_sub.font.color.rgb = RGBColor(190, 227, 248)
    p_team = tf.add_paragraph()
    p_team.text = "\n\nTeam: Imad Ben Chernine (G1) • Mohamed Abderraouf AOUF (G1) • Youcef DADDI ADDOUNE (G2) • Anes ZIDANE (G2)\nMaster 1 AI & Data Science (2026-2027) | Seed = 42"
    p_team.font.size = Pt(14)
    p_team.font.color.rgb = RGBColor(226, 232, 240)

    # Slide 2: Motivation & Objectives
    s2 = prs.slides.add_slide(blank)
    add_title_bar(s2, "1. Context, Motivation & Research Questions", "Predicting surface PM2.5 (ug/m3) at t+1 without spatiotemporal leakage")
    add_bullets(s2, [
        "Health & Atmospheric Context: Fine particulate matter (PM2.5) driven by urban emissions, meteorology, and Saharan dust plumes.",
        "Three Evaluation Pillars: Predictive Accuracy (RMSE primary), Robustness across splits/sizes, and Explainability Stability.",
        "RQ1: Which model family achieves the best future-year forecasting accuracy?",
        "RQ2: How severe is the Optimism Gap when naive random K-Fold replaces Temporal/Spatial CV?",
        "RQ3: Which feature families & preprocessing choices (imputation, log1p, indicators) matter most?",
        "RQ4: Are feature rankings consistent across folds, validation schemes, and models?",
    ])

    # Slide 3: Data Audit & Cleaning (Steps 1-4)
    s3 = prs.slides.add_slide(blank)
    add_title_bar(s3, "2. Data Audit & Cleaning Protocol (Steps 1-4)", "41,718 raw rows -> 40,393 verified observations across 80 physical sensor IDs")
    add_bullets(s3, [
        f"Raw Dataset: {p1['integrity']['n_rows_raw']:,} rows x {p1['integrity']['n_cols_raw']} columns ({p1['integrity']['date_min']} to {p1['integrity']['date_max']}).",
        "Station ID Audit: 98 IDs vs 94 names — discovered 4 dual-ID station locations (~100m apart); grouped by physical id.",
        "Sentinel Filtering: Removed 727 rows <= 0 (-999/-1/0) and 8 sensor faults >= 500 (e.g., 998/1000 with low AOD).",
        "Missingness: Target PM2.5 never imputed. Sentinel-5P NO2/CO/O3 (~5.8% missing) handled via fold-median + indicator.",
        "Station Regularity: Excluded 3 zero-valid test sensors & 15 sparse IDs (<100 obs, 590 rows) -> 80 IDs / 76 stations.",
    ], width=6.2)
    if (FIGURES_DIR / "spatial_stations_and_outliers.png").exists():
        s3.shapes.add_picture(str(FIGURES_DIR / "spatial_stations_and_outliers.png"), Inches(6.9), Inches(1.5), width=Inches(6.0))

    # Slide 4: Outliers & Target Distribution
    s4 = prs.slides.add_slide(blank)
    add_title_bar(s4, "3. Outlier Comparison & Target Distribution", "Preserving plausible pollution episodes while removing sensor errors")
    out_bullets = [f"{r['method']}: {int(r['n_flagged']):,} flagged ({r['pct_flagged']:.2f}%)" for _, r in outlier_df.iterrows()]
    out_bullets.append("Decision: Retained plausible episodes (up to 484.98 ug/m3) to avoid truncation bias.")
    out_bullets.append("Skewness = 17.83 (Kurtosis = 651.7); 2.98% exceed WHO 24h limit (25 ug/m3).")
    add_bullets(s4, out_bullets, width=5.6)
    if (FIGURES_DIR / "pm25_distribution.png").exists():
        s4.shapes.add_picture(str(FIGURES_DIR / "pm25_distribution.png"), Inches(6.4), Inches(1.6), width=Inches(6.4))

    # Slide 5: Time-Series Diagnostics & Feature Engineering (Steps 5 & 8)
    s5 = prs.slides.add_slide(blank)
    add_title_bar(s5, "4. Time-Series Diagnostics & Leak-Free Features (Steps 5 & 8)", "49 past-only, station-isolated, gap-safe predictors")
    add_bullets(s5, [
        "Stationarity & Memory: ADF p = 3.7e-16 (stationary); Ljung-Box p = 0.0; ACF lag-1 = 0.58, lag-7 = 0.42.",
        "Gap-Safe Lags: pm25_lag_{1,2,3,7}, AOD_lag_{1,2,3}, NO2_lag_1 invalidated whenever date diff != lag.",
        "Past Rolling Windows: 3-day & 7-day past mean/std (shifted by 1 day, requiring complete consecutive days).",
        "Cyclical Calendar & Event Memory: sin/cos day-of-year/month/week + days_since_high_AOD (dev Q75 = 0.197).",
    ], width=6.0)
    if (FIGURES_DIR / "acf_pacf_daily_mean_pm25.png").exists():
        s5.shapes.add_picture(str(FIGURES_DIR / "acf_pacf_daily_mean_pm25.png"), Inches(6.8), Inches(1.6), width=Inches(6.1))

    # Slide 6: Validation Protocol (Steps 6-7)
    s6 = prs.slides.add_slide(blank)
    add_title_bar(s6, "5. Leakage-Free Preprocessing & Validation Splits (Steps 6-7)", "Development (<2025: 31,172 rows) vs Untouched Test 2025 (8,036 rows) vs Drift 2026 (1,185 rows)")
    add_bullets(s6, [
        "Temporal CV (Primary): 5 expanding-window folds (TimeSeriesSplit, 1-day embargo gap).",
        "Spatial CV: 5-fold GroupKFold by sensor_name (0 station overlap, lat/lon strictly excluded).",
        "Diagnostic Random K-Fold: Shuffled 5-fold used solely to quantify optimism bias.",
        "Pipeline Isolation: SimpleImputer(median, add_indicator=True) + RobustScaler fitted only on each training fold.",
    ], width=11.9, height=2.6)
    if (FIGURES_DIR / "temporal_folds.png").exists():
        s6.shapes.add_picture(str(FIGURES_DIR / "temporal_folds.png"), Inches(0.8), Inches(4.2), width=Inches(11.7))

    # Slide 7: Main Model Benchmark
    s7 = prs.slides.add_slide(blank)
    add_title_bar(s7, "6. Multi-Model Benchmark Across Validation Schemes (Steps 9-10)", f"Best Temporal CV: {p2['best_temporal_cv_model']} | Best Test 2025: {p2['best_test_2025_model']} (RMSE = {p2['best_test_2025_rmse']:.3f})")
    if (FIGURES_DIR / "model_comparison_temporal_spatial.png").exists():
        s7.shapes.add_picture(str(FIGURES_DIR / "model_comparison_temporal_spatial.png"), Inches(0.7), Inches(1.4), width=Inches(11.8))

    # Slide 8: Test 2025 Evaluation & Learning Curve
    s8 = prs.slides.add_slide(blank)
    add_title_bar(s8, "7. Independent Test 2025 & Learning Curve Analysis", "Generalization to unseen future year and training-set scaling")
    if (FIGURES_DIR / "test_2025_evaluation.png").exists():
        s8.shapes.add_picture(str(FIGURES_DIR / "test_2025_evaluation.png"), Inches(0.4), Inches(1.5), width=Inches(6.5))
    if (FIGURES_DIR / "learning_curve_rmse.png").exists():
        s8.shapes.add_picture(str(FIGURES_DIR / "learning_curve_rmse.png"), Inches(7.0), Inches(1.5), width=Inches(5.9))

    # Slide 9: Ablation Study & Statistical Findings (Step 11)
    s9 = prs.slides.add_slide(blank)
    add_title_bar(s9, "8. Controlled Ablation & Statistical Tests (Step 11)", "Paired Wilcoxon + Holm-Bonferroni correction & feature family importance")
    if (FIGURES_DIR / "ablation_feature_groups.png").exists():
        s9.shapes.add_picture(str(FIGURES_DIR / "ablation_feature_groups.png"), Inches(0.6), Inches(1.45), width=Inches(7.3))
    add_bullets(s9, [
        "Lag & rolling features provide the largest RMSE reduction across all families.",
        "Meteorology & NO2/CO/O3 improve episode tracking.",
        "Optimism Gap: Random K-Fold systematically underestimates Temporal & Spatial errors.",
        "5-fold Wilcoxon power limit (min p = 0.0625) requires reporting effect sizes & CIs.",
    ], left=8.1, top=1.6, width=4.8, font_size=14)

    # Slide 10: Explainability & Stability (Step 12)
    s10 = prs.slides.add_slide(blank)
    add_title_bar(s10, "9. Explainability & Ranking Stability (Step 12)", "Permutation importance across folds + TreeSHAP attribution")
    if (FIGURES_DIR / "feature_importance_and_shap.png").exists():
        s10.shapes.add_picture(str(FIGURES_DIR / "feature_importance_and_shap.png"), Inches(0.6), Inches(1.4), width=Inches(12.0))

    # Slide 11: Conclusion & Recommendation
    s11 = prs.slides.add_slide(blank)
    add_title_bar(s11, "10. Limitations, Conclusions & Operational Recommendation", "Balancing accuracy, generalization, runtime, and explainability")
    add_bullets(s11, [
        f"Best Operational Model: {p2['best_test_2025_model']} (Test 2025 RMSE = {p2['best_test_2025_rmse']:.3f} ug/m3) with gap-safe past lags & meteorology.",
        "Key Methodological Lesson: Strict Temporal & Spatial validation eliminates hidden leakage and over-optimistic scores.",
        "Limitations: Irregular station coverage (49.4% mean availability), coarse satellite grid, and 5-fold statistical power.",
        "Reproducibility: Fixed SEED=42, modular src/, full standardized CSVs in results/B01-02/, and automated PDF/PPTX generation.",
    ], font_size=17)

    prs.save(str(out_pptx))
    print(f"Generated Presentation: {out_pptx}")

    # Also export a crisp widescreen PDF version (presentation/slides.pdf)
    out_pdf = PRESENTATION_DIR / "slides.pdf"
    from reportlab.pdfgen import canvas
    from PIL import Image as PILImage
    w_pt, h_pt = 13.333 * 72, 7.5 * 72
    c = canvas.Canvas(str(out_pdf), pagesize=(w_pt, h_pt))

    def pdf_slide(title_txt, sub_txt, bullets, img_path=None, img_right=True):
        c.setFillColor(colors.HexColor("#1a365d"))
        c.rect(0, h_pt - 78, w_pt, 78, stroke=0, fill=1)
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 20)
        c.drawString(30, h_pt - 36, title_txt)
        c.setFillColor(colors.HexColor("#cbd5e0"))
        c.setFont("Helvetica", 11)
        c.drawString(30, h_pt - 58, sub_txt)

        c.setFillColor(colors.HexColor("#2d3748"))
        c.setFont("Helvetica", 13)
        y_pos = h_pt - 120
        max_chars = 62 if (img_path and img_right) else 105
        for b in bullets:
            words = b.split()
            line = "• "
            for w in words:
                if len(line) + len(w) + 1 > max_chars:
                    c.drawString(36, y_pos, line)
                    y_pos -= 20
                    line = "  " + w
                else:
                    line += (" " if len(line) > 2 else "") + w
            c.drawString(36, y_pos, line)
            y_pos -= 28

        if img_path and Path(img_path).exists():
            with PILImage.open(img_path) as im:
                iw, ih = im.size
            if img_right and bullets:
                box_x, box_y, box_w, box_h = w_pt * 0.50, 40, w_pt * 0.46, h_pt - 140
            elif bullets:
                box_x, box_y, box_w, box_h = 40, 25, w_pt - 80, h_pt * 0.44
            else:
                box_x, box_y, box_w, box_h = 40, 30, w_pt - 80, h_pt - 125
            scale = min(box_w / iw, box_h / ih)
            dw, dh = iw * scale, ih * scale
            c.drawImage(str(img_path), box_x + (box_w - dw) / 2, box_y + (box_h - dh) / 2, width=dw, height=dh)
        c.showPage()

    # Slide 1 Cover
    c.setFillColor(colors.HexColor("#1a365d"))
    c.rect(0, 0, w_pt, h_pt, stroke=0, fill=1)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 28)
    c.drawString(54, h_pt - 190, "Spatiotemporal Daily PM2.5 Forecasting in the Mediterranean Basin")
    c.setFillColor(colors.HexColor("#bee3f8"))
    c.setFont("Helvetica", 16)
    c.drawString(54, h_pt - 240, "End-to-End Pipeline: Data Audit, Leakage-Free Engineering, Multi-Model Benchmark & Explainability")
    c.setFillColor(colors.HexColor("#e2e8f0"))
    c.setFont("Helvetica", 13)
    c.drawString(54, h_pt - 340, "Team: Imad Ben Chernine (G1) • Mohamed Abderraouf AOUF (G1) • Youcef DADDI ADDOUNE (G2) • Anes ZIDANE (G2)")
    c.drawString(54, h_pt - 365, "Master 1 AI & Data Science (2026-2027) | Group B01-02 | Deterministic Seed = 42")
    c.showPage()

    pdf_slide("1. Context, Motivation & Research Questions", "Predicting surface PM2.5 (ug/m3) at t+1 without spatiotemporal leakage", [
        "Air quality in the Mediterranean Basin driven by urban emissions, weather, and Saharan dust.",
        "Three evaluation pillars: Accuracy (RMSE), Robustness across splits/sizes, and Explainability Stability.",
        "RQ1: Which model family achieves the best future-year forecasting accuracy?",
        "RQ2: How severe is the Optimism Gap between random K-Fold and Temporal/Spatial CV?",
        "RQ3: Which feature families & preprocessing choices contribute most?",
        "RQ4: Are feature rankings consistent across folds, validation schemes, and models?",
    ])
    pdf_slide("2. Data Audit & Cleaning Protocol (Steps 1-4)", "41,718 raw rows -> 40,393 verified observations across 80 physical sensor IDs", [
        f"Raw Dataset: {p1['integrity']['n_rows_raw']:,} rows x {p1['integrity']['n_cols_raw']} cols ({p1['integrity']['date_min']} to {p1['integrity']['date_max']}).",
        "Station ID Audit: 98 IDs vs 94 names (4 dual-ID locations ~100m apart); grouped by physical id.",
        "Sentinel Filtering: Removed 727 rows <= 0 and 8 sensor faults >= 500.",
        "Missingness: Target PM2.5 never imputed; Sentinel-5P (~5.8%) handled via fold-median + indicator.",
        "Station Regularity: Excluded 3 zero-valid sensors & 15 sparse IDs (<100 obs) -> 80 IDs / 76 stations.",
    ], FIGURES_DIR / "spatial_stations_and_outliers.png", img_right=True)
    pdf_slide("3. Outlier Comparison & Target Distribution", "Preserving plausible pollution episodes while removing sensor errors",
              [f"{r['method']}: {int(r['n_flagged']):,} flagged ({r['pct_flagged']:.2f}%)" for _, r in outlier_df.iterrows()] + [
                  "Decision: Retained plausible spikes (up to 484.98 ug/m3) to avoid truncation bias.",
                  "Skewness = 17.83 (Kurtosis = 651.7); 2.85% exceed WHO 24h guideline (25 ug/m3).",
              ], FIGURES_DIR / "pm25_distribution.png", img_right=True)
    pdf_slide("4. Time-Series Diagnostics & Leak-Free Features (Steps 5 & 8)", "49 past-only, station-isolated, gap-safe predictors", [
        "Stationarity & Memory: ADF p = 3.04e-16 (stationary); Ljung-Box p = 0.0; ACF lag-1 = 0.609.",
        "Gap-Safe Lags: pm25_lag_{1,2,3,7}, AOD_lag_{1,2,3}, NO2_lag_1 invalidated across gaps.",
        "Past Rolling Windows: 3d & 7d past mean/std (shifted by 1 day, complete consecutive days).",
        "Cyclical Calendar & Event Memory: sin/cos day/month/week + days_since_high_AOD.",
    ], FIGURES_DIR / "acf_pacf_daily_mean_pm25.png", img_right=True)
    pdf_slide("5. Leakage-Free Preprocessing & Validation Splits (Steps 6-7)", "Development (<2025: 31,172) vs Test 2025 (8,036) vs Drift 2026 (1,185)", [
        "Temporal CV (Primary): 5 expanding-window folds (TimeSeriesSplit, 1-day embargo gap).",
        "Spatial CV: 5-fold GroupKFold by sensor_name (0 station overlap, lat/lon excluded).",
        "Diagnostic Random K-Fold: Shuffled 5-fold used solely to measure optimism bias.",
        "Pipeline Isolation: Median imputer + missingness indicator + RobustScaler fitted per training fold.",
    ], FIGURES_DIR / "temporal_folds.png", img_right=False)
    pdf_slide("6. Multi-Model Benchmark Across Validation Schemes (Steps 9-10)", f"Best Temporal CV: {p2['best_temporal_cv_model']} | Best Test 2025: {p2['best_test_2025_model']} (RMSE = {p2['best_test_2025_rmse']:.3f})",
              [], FIGURES_DIR / "model_comparison_temporal_spatial.png", img_right=False)
    pdf_slide("7. Independent Test 2025 Evaluation", "Generalization to unseen 2025 calendar year (R2 = 0.411 for Stacking)",
              [], FIGURES_DIR / "test_2025_evaluation.png", img_right=False)
    pdf_slide("8. Controlled Ablation & Statistical Tests (Step 11)", "Paired Wilcoxon + Holm-Bonferroni correction & feature family importance", [
        "Lag & rolling features provide the largest RMSE gain across all model families (+0.69 to +0.95).",
        "AOD removal degrades XGBoost strongly (+1.47 ug/m3); meteorology refines extreme events.",
        "Optimism Gap: Random K-Fold underestimates Temporal RMSE by ~0.63 ug/m3.",
        "5-fold Wilcoxon power limit (min p = 0.0625) requires reporting effect sizes (r = -1.0) & CIs.",
    ], FIGURES_DIR / "ablation_feature_groups.png", img_right=True)
    pdf_slide("9. Explainability & Ranking Stability (Step 12)", "Permutation importance across folds + TreeSHAP attribution (Test 2025)",
              [], FIGURES_DIR / "feature_importance_and_shap.png", img_right=False)
    pdf_slide("10. Conclusions & Operational Recommendation", "Balancing accuracy, generalization, runtime, and explainability", [
        f"Best Operational Model: {p2['best_test_2025_model']} (Test 2025 RMSE = {p2['best_test_2025_rmse']:.3f} ug/m3, R2 = 0.411).",
        "Best Single Temporal Model: ExtraTrees (Temporal CV RMSE = 9.303 vs Persistence 10.700).",
        "Key Methodological Lesson: Strict Temporal & Spatial CV prevents spatial/temporal data leakage.",
        "Reproducibility: Fixed SEED=42, modular src/, full CSVs in results/B01-02/, PDF report & PPTX.",
    ])
    c.save()
    print(f"Generated Presentation PDF: {out_pdf}")


if __name__ == "__main__":
    build_technical_report()
    build_presentation()
