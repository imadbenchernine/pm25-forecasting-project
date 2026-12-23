"""Display complete Part 1 and Part 2 PM2.5 project results in the terminal."""

import json
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "figures"


def print_header(title):
    print("\n" + "=" * 84)
    print(f"  {title}")
    print("=" * 84)


def main():
    print_header("PM2.5 FORECASTING PROJECT - COMPLETE RESULTS (PART 1 & PART 2)")

    # 1. Cleaning & Audit
    clean_csv = RESULTS_DIR / "cleaning_counts.csv"
    if clean_csv.exists():
        print_header("1. DATASET VERIFICATION & CLEANING (STEPS 1-4)")
        df_c = pd.read_csv(clean_csv)
        for _, r in df_c.iterrows():
            print(f"  {r['step']:<20} {r['reason']:<48} {int(r['rows']):>10,}")

    out_csv = RESULTS_DIR / "outlier_comparison.csv"
    if out_csv.exists():
        print_header("2. OUTLIER DETECTION COMPARISON (STEP 3)")
        df_o = pd.read_csv(out_csv)
        print(f"  {'Method':<28} {'Scope':<24} {'Flagged':>10} {'Percent':>10}")
        print("  " + "-" * 76)
        for _, r in df_o.iterrows():
            print(f"  {r['method']:<28} {r['scope']:<24} {int(r['n_flagged']):>10,} {r['pct_flagged']:>9.2f}%")

    # 3. Exploratory Temporal
    et_csv = RESULTS_DIR / "Exploratory_temporal.csv"
    if et_csv.exists():
        print_header("3. TIME-SERIES DIAGNOSTICS (ALL STATIONS)")
        g = pd.read_csv(et_csv)
        g = g[g["node_id"] == "ALL_STATIONS"].iloc[0]
        print(f"  Date Span             : {g['t_min']} to {g['t_max']} ({int(g['n_records']):,} rows)")
        print(f"  ACF lag-1 / lag-7     : {g['acf_lag1']:.4f} / {g['acf_lag7']:.4f}")
        print(f"  ADF p-value           : {g['adf_p']:.3e} (Stationary)")
        print(f"  Ljung-Box p (lag 7)   : {g['ljung_box_p']:.3e} (Strong autocorrelation)")
        print(f"  WHO >25 / >50 ug/m3   : {int(g['n_days_above_25']):,} ({g['pct_days_above_25']:.2f}%) / {int(g['n_days_above_50']):,} ({g['pct_days_above_50']:.2f}%)")

    # 4. Model Benchmark Leaderboard
    res_csv = RESULTS_DIR / "results.csv"
    if res_csv.exists():
        print_header("4. MULTI-MODEL BENCHMARK LEADERBOARD (RMSE in ug/m3)")
        res = pd.read_csv(res_csv)
        g = res[(res["niveau"] == "global") & (res["metric"] == "rmse") & (res["robustness_variant"] == "reference")]
        piv = g.pivot_table(index="model_id", columns="cv_scheme", values="value")
        r2_g = res[(res["niveau"] == "global") & (res["metric"] == "r2") & (res["robustness_variant"] == "reference") & (res["cv_scheme"] == "temporal")].set_index("model_id")["value"]
        piv["temp_r2"] = r2_g
        if "temporal" in piv.columns:
            piv = piv.sort_values("temporal")
        cols = [c for c in ["temporal", "spatial", "random_diagnostic", "holdout_2025", "holdout_2026_partial", "temp_r2"] if c in piv.columns]
        print(piv[cols].round(4).to_string())

    # 5. Statistical Comparisons
    comp_csv = RESULTS_DIR / "comparisons.csv"
    if comp_csv.exists():
        print_header("5. STATISTICAL COMPARISONS (PAIRED WILCOXON + HOLM-BONFERRONI)")
        comp = pd.read_csv(comp_csv)
        pair = comp[(comp["comparison_type"] == "paired_wilcoxon") & (comp["notes"].str.contains("scheme=temporal"))].head(10)
        if not pair.empty:
            print(f"  {'Model A vs Model B':<28} {'Delta':>8} {'95% CI':>20} {'Wilcoxon r':>11} {'Holm p':>10}")
            print("  " + "-" * 80)
            for _, r in pair.iterrows():
                ci_str = f"[{r['delta_ci_lower']:+.3f}, {r['delta_ci_upper']:+.3f}]"
                print(f"  {r['model_a']+' vs '+r['model_b']:<28} {r['delta']:>+8.3f} {ci_str:>20} {r['effect_size']:>11.3f} {r['p_value_corrected']:>10.4f}")

    # 6. Ablation Summary
    abl_csv = RESULTS_DIR / "ablation.csv"
    if abl_csv.exists():
        print_header("6. ABLATION STUDY (MEAN DELTA RMSE vs FULL ON TEMPORAL CV)")
        abl = pd.read_csv(abl_csv)
        sub = abl[(abl["cv_scheme"] == "temporal") & (abl["variant"] != "full") & (abl["variant"] != "median_with_indicator")]
        piv_a = sub.groupby(["model_id", "variant"])["delta_vs_full"].mean().unstack()
        print(piv_a.round(4).to_string())

    # 7. Explainability & Stability
    fi_csv = RESULTS_DIR / "feature_importance.csv"
    if fi_csv.exists():
        print_header("7. TOP 10 FEATURES (PERMUTATION IMPORTANCE & TREESHAP)")
        fi = pd.read_csv(fi_csv)
        sh = fi[fi["method"] == "shap"]
        if not sh.empty:
            top_sh = sh.groupby("feature")["importance"].mean().sort_values(ascending=False).head(10)
            print("  Top 10 by Mean |SHAP|:")
            for feat, val in top_sh.items():
                print(f"    - {feat:<34} {val:.4f}")

    stab_csv = RESULTS_DIR / "ranking_stability.csv"
    if stab_csv.exists():
        print_header("8. EXPLAINABILITY RANKING STABILITY (SPEARMAN RHO & JACCARD TOP-5)")
        st = pd.read_csv(stab_csv)
        print(st[["comparison_axis", "model_a", "model_b", "spearman_rho", "jaccard_top5", "rho_threshold_met", "jaccard_threshold_met"]].head(12).to_string(index=False))

    print("\n" + "=" * 84)


if __name__ == "__main__":
    main()
