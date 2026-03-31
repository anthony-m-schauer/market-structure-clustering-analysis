# Final Project Summary

## Project Question

This project investigated whether large-cap U.S. equities form meaningful co-movement clusters beyond traditional sector labels, and whether those clusters remain stable over time and across volatility regimes.

## Final Recommended Method

**Recommended method:** `enhanced_kmeans_k8`

Enhanced PCA + K-Means is recommended because it improved sector alignment, increased average temporal stability, and reduced average turnover relative to the baseline K-Means method.

## Baseline vs Enhanced Comparison

| Metric | Baseline K-Means | Enhanced PCA + K-Means |
|---|---:|---:|
| Weighted purity | 0.501 | 0.562 |
| Average purity | 0.683 | 0.679 |
| NMI vs sector | 0.454 | 0.507 |
| Mean ARI | 0.477 | 0.502 |
| Mean NMI | 0.582 | 0.612 |
| Mean turnover | 0.325 | 0.304 |

## Main Findings

1. **Hierarchical clustering was not useful as a primary segmentation method.**
   - It collapsed into one dominant cluster plus tiny outlier clusters.

2. **Baseline K-Means produced meaningful but imperfect structure.**
   - It showed moderate sector overlap with NMI ≈ 0.454.

3. **Enhanced PCA + K-Means improved the project meaningfully.**
   - Weighted purity improved from 0.501 to 0.562.
   - NMI vs sector improved from 0.454 to 0.507.
   - Mean ARI improved from 0.477 to 0.502.
   - Mean turnover decreased from 0.325 to 0.304.

4. **The enhanced method was more stable across all volatility regimes.**
   - It outperformed baseline K-Means in low-, mid-, and high-volatility periods.

## Interpretation

The final results suggest that equity co-movement structure is partly sector-driven but not fully explained by sectors. Enhanced PCA + K-Means produced more coherent and more stable clusters than the baseline approach, making it the best final method for this project.

## Key Limitation

The project used a fixed current-constituent universe filtered for complete history since 2009, rather than a dynamically changing historical S&P 500 membership set.

## Final Takeaway

The strongest final conclusion is that a noise-reduced clustering approach (PCA + K-Means) can recover interpretable, moderately sector-aligned, and reasonably stable market structure from a fixed panel of large-cap U.S. equities.