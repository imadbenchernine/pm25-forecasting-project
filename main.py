"""
Main entry point to execute the complete PM2.5 forecasting project (Part 1 + Part 2 + Deliverables).
"""
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_notebooks import main as build_notebooks_main
from scripts.generate_deliverables import build_presentation, build_technical_report
from scripts.run_eda import run_part1
from scripts.run_experiments import run_all_experiments
from src.config import FIGURES_DIR, FOLDS_DIR, PRESENTATION_DIR, PROCESSED_DIR, REPORTS_DIR, RESULTS_DIR


def main():
    start = time.time()
    print("=" * 76)
    print("  PM2.5 FORECASTING MINI PROJECT - COMPLETE PIPELINE (PART 1 & PART 2)")
    print("=" * 76)

    print("\n[1/4] Executing Part 1 (Steps 1-8: Audit, Cleaning, Features, Splits)...")
    run_part1()

    print("\n[2/4] Executing Part 2 (Steps 9-12: Tuning, CV, Test 2025, Stats, Ablations, SHAP)...")
    run_all_experiments()

    print("\n[3/4] Generating Academic Technical Report (PDF), Defense Slides (PPTX), & Notebooks...")
    build_notebooks_main()
    build_technical_report()
    build_presentation()

    print("\n[4/4] Verification Summary:")
    key_outputs = [
        PROCESSED_DIR / "data_cleaned.csv",
        PROCESSED_DIR / "dev.csv",
        PROCESSED_DIR / "test.csv",
        PROCESSED_DIR / "features_all.csv",
        FOLDS_DIR / "folds_temporal.json",
        FOLDS_DIR / "folds_spatial.json",
        FOLDS_DIR / "folds_standard.json",
        RESULTS_DIR / "Exploratory_Data.csv",
        RESULTS_DIR / "Exploratory_temporal.csv",
        RESULTS_DIR / "results.csv",
        RESULTS_DIR / "hyperparameters.csv",
        RESULTS_DIR / "comparisons.csv",
        RESULTS_DIR / "ablation.csv",
        RESULTS_DIR / "feature_importance.csv",
        RESULTS_DIR / "ranking_stability.csv",
        RESULTS_DIR / "experiments.csv",
        REPORTS_DIR / "technical_report.pdf",
        PRESENTATION_DIR / "Spatiotemporal PM2.5 Forecasting in the Mediterranean Basin.pptx",
    ]
    for p in key_outputs:
        status = "OK" if p.exists() else "MISSING"
        kb = f"{p.stat().st_size / 1024:9.1f} KB" if p.exists() else "-"
        print(f"  {p.name:<62} {status:<8} {kb}")

    print(f"\nDiagnostic Figures: {len(list(FIGURES_DIR.glob('*.png')))} PNGs in figures/")
    print(f"Completed full pipeline in {time.time() - start:.1f}s")
    print("=" * 76)


if __name__ == "__main__":
    main()
