# Market Structure Analysis of S&P 500 Equities

## Overview

This project analyzes whether large-cap U.S. equities form meaningful co-movement clusters beyond traditional sector classifications, and whether those clusters remain stable over time and across different market conditions.

Using a strictly filtered panel of 414 S&P 500 stocks from 2009 onward, this project builds an end-to-end data pipeline covering data ingestion, return construction, similarity modeling, clustering, temporal stability analysis, and regime-based evaluation.

## Key Result

A PCA-enhanced clustering approach (PCA + K-Means) produces a more stable, interpretable, and robust representation of market structure than baseline methods.

Improvements over baseline:
- **Sector alignment (NMI):** 0.454 → 0.507  
- **Temporal stability (ARI):** 0.477 → 0.502  
- **Cluster turnover:** 0.325 → 0.304  

These improvements hold consistently across low-, medium-, and high-volatility regimes.

---

## Project Files

### Source Code
- `src/load_data.py`
- `src/returns.py`
- `src/similarity.py`
- `src/clustering.py`
- `src/stability.py`
- `src/regime.py`
- `src/regime_v2.py`
- `src/sector_eval.py`
- `src/plots.py`
- `src/final_summary.py`
- `src/build_final_report_notebook.py`
- `src/tickers_list.py`

#### Enhanced Clustering
- `src/enhanced_clustering/` *(PCA + K-Means pipeline and variants)*

---

### Reports & Visualizations
- `reports/final_summary.md`
- `reports/final_summary.json`
- `reports/method_comparison.csv`
- `reports/regime_comparison.csv`

#### Figures
- `reports/figures/correlation_heatmap.png`
- `reports/figures/cluster_size_comparison_k8.png`
- `reports/figures/cluster_purity_comparison_k8.png`
- `reports/figures/kmeans_cluster_sizes.png`
- `reports/figures/kmeans_cluster_purity.png`
- `reports/figures/kmeans_cluster_sector_heatmap.png`
- `reports/figures/hierarchical_dendrogram.png`
- `reports/figures/stability_comparison.png`
- `reports/figures/stability_metrics_over_time.png`
- `reports/figures/regime_overlay.png`
- `reports/figures/regime_mean_ari_comparison.png`
- `reports/figures/regime_mean_turnover_comparison.png`
- `reports/figures/entropy_comparison.png`
- `reports/figures/cluster_entropy_over_time.png`
- `reports/figures/sector_alignment_comparison.png`
- `reports/figures/realized_volatility.png`
- `reports/figures/realized_volatility_v2.png`

---

### Notebooks
- `notebooks/analysis.ipynb`
- `notebooks/final_report.ipynb`

---

### Documents (Portfolio Deliverables)
- `1.Documents/Market_Structure_Executive_Report_Final_Full.pdf`
- `1.Documents/Market_Structure_Executive_Slides_Exec_Level.pptx`
- `1.Documents/Market_Structure_Technical_Showcase_Report_Final_Full.pdf`

---

### Configuration & Metadata
- `requirements.txt`
- `.gitignore`
- `README.md`


---

## Data Pipeline

### Universe Construction
- Source: S&P 500 constituent list (curated)
- Time range: 2009–present
- Strict completeness filter applied

Final dataset:
- **414 stocks**
- **4307 daily observations**

---

### Processing Steps

#### 1. Data Ingestion
- Downloaded adjusted close prices via `yfinance`
- Stored as structured parquet files

#### 2. Return Construction
- Computed daily percentage/log returns
- Enforced strict completeness across all assets

#### 3. Similarity Modeling
- Pearson correlation matrix
- Converted to distance:
d = sqrt(0.5 * (1 - correlation))


---

## Methodology

### Baseline Methods

#### K-Means Clustering
- k = 8
- Produced moderately balanced clusters
- Captured partial sector alignment

#### Hierarchical Clustering
- Average linkage
- Collapsed into one dominant cluster (~406 stocks)
- Not useful for segmentation

---

### Sector Evaluation

Clusters were compared against sector labels using:
- Weighted purity
- Average purity
- Normalized Mutual Information (NMI)

Baseline results:
- Weighted purity: 0.501
- NMI: 0.454

---

### Temporal Stability

Rolling window analysis:
- Window: 252 trading days
- Step: 21 days

Metrics:
- Adjusted Rand Index (ARI)
- NMI
- Turnover rate
- Cluster entropy

Baseline stability:
- Mean ARI: 0.477  
- Mean turnover: 0.325  

---

### Regime Analysis

Volatility regimes defined using rolling realized volatility:
- Low volatility
- Medium volatility
- High volatility

Baseline clustering showed moderate instability across all regimes.

---

## Enhanced Method: PCA + K-Means

To improve clustering quality:
- Applied PCA for noise reduction
- Performed K-Means on reduced feature space
- Evaluated multiple k values (4–12)

Final selection: **k = 8**

---

### Enhanced Results

**Sector alignment**
- Weighted purity: 0.562  
- NMI: 0.507  

**Stability**
- Mean ARI: 0.502  
- Mean turnover: 0.304  

**Regime performance**
- Improved stability across all volatility regimes
- Lower turnover across all regimes

---

## Visual Outputs

The project produces a range of visual diagnostics and comparisons:

- Correlation heatmap of equity returns  
- Cluster size comparisons (baseline vs enhanced)  
- Temporal stability plots (ARI, turnover)  
- Regime-based performance comparisons  
- Sector alignment heatmaps  

All figures are available in: reports/figures/


---

## How to Run

### 1. Set up environment

```bash
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # Mac/Linux

pip install -r requirements.txt
```

### 2. Run Pipeline
```bash
python src/load_data.py
python src/returns.py
python src/similarity.py
python src/clustering.py
python src/stability.py
python src/regime.py
python src/sector_eval.py
python src/enhanced_clustering/*
python src/final_summary.py
```

### 3. View Results
```bash
Processed outputs → data/
Figures → reports/figures/
Final summaries → reports/
Notebook walkthrough → notebooks/final_report.ipynb
```

## Key Insights

- Equity markets exhibit latent structure beyond sector classifications
- Sector labels partially explain clustering, but not fully
- Clustering stability is non-trivial and must be validated over time
- Data representation (PCA) matters more than model complexity
- A noise-reduced approach produces more reliable and interpretable structure

## Final Conclusion 

A PCA-enhanced clustering framework provides a more coherent, stable, and robust representation of market structure than standard clustering approaches.

This project demonstrates not just clustering implementation, but a full evaluation framework across:
- interpretability 
- temporal stability
- regime robustness

## Notes
- The data/ folder is excluded from version control due to size and reproducibility
- All results can be regenerated using the pipeline scripts
- Final reports and slides are included in 1.Documents/ for presentation use

## Author

Anthony M. Schauer