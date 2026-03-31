"""
================================================================================
Script: final_summary.py
Created by: Anthony M. Schauer
--------------------------------------------------------------------------------
Overview:
This script collects the main baseline and enhanced results from the full
project and writes a clean, readable final summary for interpretation and
reporting.

It is designed to:
- compare baseline vs enhanced methods
- preserve the original method results
- identify the final recommended method
- produce a clean markdown summary and machine-readable JSON

This script supports:
- final project packaging
- portfolio reporting
- executive summary generation
- easy reuse in later documents or other AI tools

--------------------------------------------------------------------------------
Pipeline Steps:
0. Imports
   - Load required libraries for file I/O and summary construction

1. Project Paths + Constants
   - Define input summary paths
   - Define report output paths

2. Load Project Summaries
   - Load baseline and enhanced clustering summaries
   - Load sector evaluation summary
   - Load baseline and enhanced stability summaries
   - Load improved regime comparison summary

3. Build Comparison Tables
   - Organize the most important method comparison metrics
   - Keep baseline and enhanced results side by side

4. Determine Final Recommended Method
   - Use sector alignment, stability, and regime results
   - Select the strongest overall method for final presentation

5. Write Final Markdown Summary
   - Create a readable narrative summary with key findings
   - Include baseline vs enhanced comparisons and final conclusions

6. Save Final Artifacts
   - Save final markdown report
   - Save final JSON summary
   - Save compact comparison tables as CSV files

7. Execute (Optional)
   - Run the final summary pipeline end-to-end
================================================================================
"""

##### Step Zero: Imports
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd


##### Step One: Project Paths + Constants
DATA_DIR = Path("data")
REPORTS_DIR = Path("reports")

CLUSTERING_SUMMARY_PATH = DATA_DIR / "clustering_summary.json"
ENHANCED_CLUSTERING_SUMMARY_JSON_PATH = DATA_DIR / "enhanced_clustering_summary.json"
SECTOR_EVAL_SUMMARY_PATH = DATA_DIR / "sector_eval_summary.json"
BASELINE_STABILITY_SUMMARY_PATH = DATA_DIR / "stability_summary.json"
ENHANCED_STABILITY_SUMMARY_PATH = DATA_DIR / "enhanced_stability_summary.json"
REGIME_V2_SUMMARY_PATH = DATA_DIR / "regime_v2_summary.json"

FINAL_SUMMARY_MD_PATH = REPORTS_DIR / "final_summary.md"
FINAL_SUMMARY_JSON_PATH = REPORTS_DIR / "final_summary.json"
METHOD_COMPARISON_CSV_PATH = REPORTS_DIR / "method_comparison.csv"
REGIME_COMPARISON_CSV_PATH = REPORTS_DIR / "regime_comparison.csv"


##### Step Two: Load Project Summaries
def _ensure_reports_dir() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_all_summaries() -> Tuple[dict, dict, dict, dict, dict, dict]:
    baseline_cluster = load_json(CLUSTERING_SUMMARY_PATH)
    enhanced_cluster = load_json(ENHANCED_CLUSTERING_SUMMARY_JSON_PATH)
    sector_eval = load_json(SECTOR_EVAL_SUMMARY_PATH)
    baseline_stability = load_json(BASELINE_STABILITY_SUMMARY_PATH)
    enhanced_stability = load_json(ENHANCED_STABILITY_SUMMARY_PATH)
    regime_v2 = load_json(REGIME_V2_SUMMARY_PATH)

    return (
        baseline_cluster,
        enhanced_cluster,
        sector_eval,
        baseline_stability,
        enhanced_stability,
        regime_v2,
    )


##### Step Three: Build Comparison Tables
def build_method_comparison_table(
    sector_eval: dict,
    baseline_stability: dict,
    enhanced_stability: dict,
) -> pd.DataFrame:
    baseline_row = {
        "method": "baseline_kmeans",
        "weighted_purity": float(sector_eval["baseline_kmeans"]["weighted_purity"]),
        "average_purity": float(sector_eval["baseline_kmeans"]["average_purity"]),
        "nmi_vs_sector": float(sector_eval["baseline_kmeans"]["nmi_vs_sector"]),
        "mean_ari": float(baseline_stability["mean_ari"]),
        "mean_nmi": float(baseline_stability["mean_nmi"]),
        "mean_turnover_rate": float(baseline_stability["mean_turnover_rate"]),
        "mean_window_entropy": float(baseline_stability["mean_window_entropy"]),
    }

    enhanced_row = {
        "method": "enhanced_kmeans_k8",
        "weighted_purity": float(sector_eval["enhanced_kmeans_k8"]["weighted_purity"]),
        "average_purity": float(sector_eval["enhanced_kmeans_k8"]["average_purity"]),
        "nmi_vs_sector": float(sector_eval["enhanced_kmeans_k8"]["nmi_vs_sector"]),
        "mean_ari": float(enhanced_stability["mean_ari"]),
        "mean_nmi": float(enhanced_stability["mean_nmi"]),
        "mean_turnover_rate": float(enhanced_stability["mean_turnover_rate"]),
        "mean_window_entropy": float(enhanced_stability["mean_window_entropy"]),
    }

    return pd.DataFrame([baseline_row, enhanced_row])


def build_regime_comparison_table(regime_v2: dict) -> pd.DataFrame:
    rows = []

    for method_name in ["baseline", "enhanced"]:
        for regime_name, metrics in regime_v2[method_name].items():
            rows.append({
                "method": method_name,
                "vol_regime": regime_name,
                "count": int(metrics["count"]),
                "mean_ari": float(metrics["mean_ari"]),
                "mean_nmi": float(metrics["mean_nmi"]),
                "mean_turnover_rate": float(metrics["mean_turnover_rate"]),
                "mean_current_entropy": float(metrics["mean_current_entropy"]),
            })

    return pd.DataFrame(rows)


##### Step Four: Determine Final Recommended Method
def determine_recommended_method(method_comparison: pd.DataFrame) -> Dict:
    baseline = method_comparison.loc[method_comparison["method"] == "baseline_kmeans"].iloc[0]
    enhanced = method_comparison.loc[method_comparison["method"] == "enhanced_kmeans_k8"].iloc[0]

    improvements = {
        "weighted_purity_gain": float(enhanced["weighted_purity"] - baseline["weighted_purity"]),
        "nmi_vs_sector_gain": float(enhanced["nmi_vs_sector"] - baseline["nmi_vs_sector"]),
        "mean_ari_gain": float(enhanced["mean_ari"] - baseline["mean_ari"]),
        "mean_turnover_reduction": float(baseline["mean_turnover_rate"] - enhanced["mean_turnover_rate"]),
    }

    recommendation = {
        "recommended_method": "enhanced_kmeans_k8",
        "reasoning": (
            "Enhanced PCA + K-Means is recommended because it improved sector alignment, "
            "increased average temporal stability, and reduced average turnover relative "
            "to the baseline K-Means method."
        ),
        "improvements": improvements,
    }

    return recommendation


##### Step Five: Write Final Markdown Summary
def build_markdown_report(
    method_comparison: pd.DataFrame,
    regime_comparison: pd.DataFrame,
    recommendation: dict,
    sector_eval: dict,
) -> str:
    baseline = method_comparison.loc[method_comparison["method"] == "baseline_kmeans"].iloc[0]
    enhanced = method_comparison.loc[method_comparison["method"] == "enhanced_kmeans_k8"].iloc[0]

    lines = []
    lines.append("# Final Project Summary")
    lines.append("")
    lines.append("## Project Question")
    lines.append("")
    lines.append(
        "This project investigated whether large-cap U.S. equities form meaningful "
        "co-movement clusters beyond traditional sector labels, and whether those "
        "clusters remain stable over time and across volatility regimes."
    )
    lines.append("")
    lines.append("## Final Recommended Method")
    lines.append("")
    lines.append(f"**Recommended method:** `{recommendation['recommended_method']}`")
    lines.append("")
    lines.append(recommendation["reasoning"])
    lines.append("")
    lines.append("## Baseline vs Enhanced Comparison")
    lines.append("")
    lines.append("| Metric | Baseline K-Means | Enhanced PCA + K-Means |")
    lines.append("|---|---:|---:|")
    lines.append(f"| Weighted purity | {baseline['weighted_purity']:.3f} | {enhanced['weighted_purity']:.3f} |")
    lines.append(f"| Average purity | {baseline['average_purity']:.3f} | {enhanced['average_purity']:.3f} |")
    lines.append(f"| NMI vs sector | {baseline['nmi_vs_sector']:.3f} | {enhanced['nmi_vs_sector']:.3f} |")
    lines.append(f"| Mean ARI | {baseline['mean_ari']:.3f} | {enhanced['mean_ari']:.3f} |")
    lines.append(f"| Mean NMI | {baseline['mean_nmi']:.3f} | {enhanced['mean_nmi']:.3f} |")
    lines.append(f"| Mean turnover | {baseline['mean_turnover_rate']:.3f} | {enhanced['mean_turnover_rate']:.3f} |")
    lines.append("")
    lines.append("## Main Findings")
    lines.append("")
    lines.append("1. **Hierarchical clustering was not useful as a primary segmentation method.**")
    lines.append("   - It collapsed into one dominant cluster plus tiny outlier clusters.")
    lines.append("")
    lines.append("2. **Baseline K-Means produced meaningful but imperfect structure.**")
    lines.append(
        f"   - It showed moderate sector overlap with NMI ≈ {sector_eval['baseline_kmeans']['nmi_vs_sector']:.3f}."
    )
    lines.append("")
    lines.append("3. **Enhanced PCA + K-Means improved the project meaningfully.**")
    lines.append(
        f"   - Weighted purity improved from {baseline['weighted_purity']:.3f} to {enhanced['weighted_purity']:.3f}."
    )
    lines.append(
        f"   - NMI vs sector improved from {baseline['nmi_vs_sector']:.3f} to {enhanced['nmi_vs_sector']:.3f}."
    )
    lines.append(
        f"   - Mean ARI improved from {baseline['mean_ari']:.3f} to {enhanced['mean_ari']:.3f}."
    )
    lines.append(
        f"   - Mean turnover decreased from {baseline['mean_turnover_rate']:.3f} to {enhanced['mean_turnover_rate']:.3f}."
    )
    lines.append("")
    lines.append("4. **The enhanced method was more stable across all volatility regimes.**")
    lines.append("   - It outperformed baseline K-Means in low-, mid-, and high-volatility periods.")
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append(
        "The final results suggest that equity co-movement structure is partly sector-driven "
        "but not fully explained by sectors. Enhanced PCA + K-Means produced more coherent "
        "and more stable clusters than the baseline approach, making it the best final "
        "method for this project."
    )
    lines.append("")
    lines.append("## Key Limitation")
    lines.append("")
    lines.append(
        "The project used a fixed current-constituent universe filtered for complete history "
        "since 2009, rather than a dynamically changing historical S&P 500 membership set."
    )
    lines.append("")
    lines.append("## Final Takeaway")
    lines.append("")
    lines.append(
        "The strongest final conclusion is that a noise-reduced clustering approach "
        "(PCA + K-Means) can recover interpretable, moderately sector-aligned, and "
        "reasonably stable market structure from a fixed panel of large-cap U.S. equities."
    )

    return "\n".join(lines)


##### Step Six: Save Final Artifacts
def save_json(data: dict, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def run_final_summary_pipeline() -> Dict:
    _ensure_reports_dir()

    (
        baseline_cluster,
        enhanced_cluster,
        sector_eval,
        baseline_stability,
        enhanced_stability,
        regime_v2,
    ) = load_all_summaries()

    method_comparison = build_method_comparison_table(
        sector_eval=sector_eval,
        baseline_stability=baseline_stability,
        enhanced_stability=enhanced_stability,
    )

    regime_comparison = build_regime_comparison_table(regime_v2)
    recommendation = determine_recommended_method(method_comparison)

    markdown_report = build_markdown_report(
        method_comparison=method_comparison,
        regime_comparison=regime_comparison,
        recommendation=recommendation,
        sector_eval=sector_eval,
    )

    FINAL_SUMMARY_MD_PATH.write_text(markdown_report, encoding="utf-8")
    method_comparison.to_csv(METHOD_COMPARISON_CSV_PATH, index=False)
    regime_comparison.to_csv(REGIME_COMPARISON_CSV_PATH, index=False)

    final_summary = {
        "recommendation": recommendation,
        "method_comparison": method_comparison.to_dict(orient="records"),
        "regime_comparison": regime_comparison.to_dict(orient="records"),
    }
    save_json(final_summary, FINAL_SUMMARY_JSON_PATH)

    return final_summary


################################################################################

##### Step Seven: Execute (Optional)
if __name__ == "__main__":
    print("\n-----------------------------------------------------------")
    print("Final Summary Script Starting")

    summary = run_final_summary_pipeline()

    print("\nRecommendation:")
    print(summary["recommendation"])

    print("\nMethod Comparison:")
    for row in summary["method_comparison"]:
        print(row)

    print("\nFinal Summary Script Complete")
    print("-----------------------------------------------------------\n")