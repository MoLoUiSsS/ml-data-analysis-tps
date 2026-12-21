# Machine Learning & Data Analysis Labs

Coursework collection from **ESI Sidi Bel Abbès** covering unsupervised clustering, supervised classification, Principal Component Analysis (PCA) from scratch, and geospatial data analysis.

## Contents

| Folder | Topic | Stack | Highlights |
|---|---|---|---|
| `01_kmeans_knn_naoum/` | K-Means clustering (`supermarket_sales.csv`) & K-NN classification (`bank-full.csv`) | R, Python, Jupyter, scikit-learn, caret | Complete R/Python/Notebook implementations + 9-page study & oral defense guide PDF |
| `02_pca_wisconsin/` | PCA from scratch on Wisconsin dataset | Python, HTML | Scree plot, correlation circle, factor map, CSV outputs, and interactive step-by-step HTML explainers (steps 1–13) |
| `03_pca_breast_cancer/` | Breast Cancer PCA notebook | Python, Jupyter | `ACP_BreastCancer.ipynb` |
| `04_geospatial_lab/` | Geospatial vector & raster foundations | Python, Jupyter, GeoPackage, GeoJSON, GeoTIFF | `lab03_geospatial.ipynb` with Algeria & Palestine administrative boundaries and synthetic DEM datasets |

## Quick Start

```bash
# Run Python ML solutions
python 01_kmeans_knn_naoum/TP_Machine_Learning_Solutions.py

# Or explore any notebook interactively
jupyter notebook
```

For the R version of lab 01:

```r
setwd("01_kmeans_knn_naoum")
source("TP_Machine_Learning_Solutions.R")
```

## Notes

Datasets (`supermarket_sales.csv`, `bank-full.csv`, synthetic DEMs) are included for reproducibility of coursework results.
