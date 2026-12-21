# Higher School of Computer Science (ESI Sidi Bel-Abbès)
## Machine Learning and Data Mining — Lab Solutions & Defense Guide
**Course Instructor:** Mme H. Naoum  
**Lab Modules:** Sequence 04 & Sequence 05 (TP3) — Supervised & Unsupervised Machine Learning  

---

### 📁 Folder Contents Overview

1. **`NAOUM_TPS_Complete_Solutions_and_Study_Guide.pdf`** *(Main Document)*
   - A complete 9-page guide with step-by-step walkthroughs, mathematical formulations, high-resolution plots, and detailed interpretations.
   - **Section 7 contains the Oral Defense Guide**: 15 essential questions Mme Naoum is very likely to ask you, with model answers, plus 5 critical exam traps.

2. **`TP_Machine_Learning_Solutions.R`** *(Full R Implementation)*
   - Standalone, fully commented R script solving everything requested in Sequence 04 and Sequence 05.
   - Features automatic package loading/installation, data cleaning, ggplot2 visualizations, K-Means clustering (Sales & Ratings), and supervised K-NN on `bank-full.csv` using `caret`.

3. **`TP_Machine_Learning_Solutions.py`** *(Python Implementation)*
   - Python alternative built with `pandas`, `scikit-learn`, and `matplotlib`.

4. **`TP_Machine_Learning_Solutions.ipynb`** *(Jupyter Notebook)*
   - Interactive notebook version suitable for VS Code or JupyterLab.

5. **`supermarket_sales.csv`**
   - The supermarket transactions dataset (1,000 observations, 17 initial attributes).

6. **`bank-full.csv`**
   - The UCI Bank Marketing dataset (45,211 instances) for supervised K-NN classification.

---

### 🚀 How to Run the Solutions

#### Option A: Running in R / RStudio (Recommended for Class)
1. Open **RStudio** or **RGui (64-bit)**.
2. Set the working directory to this folder:
   ```R
   setwd("C:/Users/DELL/OneDrive/Desktop/NAOUM TPS")
   ```
3. Open and run `TP_Machine_Learning_Solutions.R` line-by-line or run:
   ```R
   source("TP_Machine_Learning_Solutions.R")
   ```

#### Option B: Running in Python
```bash
python TP_Machine_Learning_Solutions.py
```

---

### 🎓 Key Answers to Remember for Your Teacher

- **Q: What can we deduct from the Sales Elbow graph?**
  - **Answer:** The within-cluster SSE drops sharply from $k=1$ (60.4M) to $k=3$ (7.37M). Past $k=3$, the curve flattens (diminishing returns). Thus, **$k = 3$ is the optimal number of clusters**.
  - **Cluster Insights:** Cluster 3 (high spending ~$760) is dominated by **Members and Females**. Cluster 1 & 2 (low/medium spending) are dominated by Normal customers and Males.
  - **Business Action:** Incentivize non-members with loyalty cards to boost their spending; tailor promotions to male shoppers to increase basket size.

- **Q: What can we deduct from the Rating Elbow graph?**
  - **Answer:** The elbow forms at **$k = 2$** (SSE drops from 3450 to 1267).
  - **Cluster Insights:** Cluster 1 (moderate rating ~5.5) has a higher proportion of **Members and Males**. Cluster 2 (high rating ~8.5) is dominated by non-members and females.
  - **Business Action:** Investigate member dissatisfaction, provide loyalty perks, and expand male-oriented product lines.

- **Q: Why is feature normalization mandatory for K-NN?**
  - **Answer:** K-NN relies on **Euclidean distance**. If variables are unscaled, high-magnitude features (e.g. `balance` up to $100,000 or `duration` up to 4,900s) overpower small features (e.g. binary flags or `campaign` 1-10). Min-Max scaling maps all predictors into $[0, 1]$ so each feature contributes fairly.

- **Q: In Bank Marketing, why is ~89% accuracy misleading?**
  - **Answer:** **Severe Class Imbalance!** 88.3% of clients belong to class `no`. A naive dummy classifier predicting `no` for everyone gets 88.3% accuracy while failing 100% of subscribers. For imbalanced data, **Sensitivity (Recall = 23.5%)** and **F1-Score (0.33)** are the true performance metrics.
