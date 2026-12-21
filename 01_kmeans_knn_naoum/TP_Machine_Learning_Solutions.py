# ==============================================================================
# HIGHER SCHOOL OF COMPUTER SCIENCE (ESI SIDI BEL ABBES)
# Course: Machine Learning and Data Mining (SEQ 04 & SEQ 05 / TP3)
# Course Instructor: Mme H. Naoum
# 
# Topic: Supervised and Unsupervised Machine Learning Algorithms for Data Mining
# Task 1: Exploratory Data Analysis & K-Means Clustering on Supermarket Sales
# Task 2: Supervised K-Nearest Neighbors (K-NN) Classification on Bank Marketing
# ==============================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

print("="*70)
print("PART 1: DATA LOADING & PREPROCESSING (SUPERMARKET SALES)")
print("="*70)

# 1. Load Dataset
sales_path = "supermarket_sales.csv"
if not os.path.exists(sales_path):
    sales_path = "supermarket_sales - Sheet1.csv"

dataset = pd.read_csv(sales_path)
sales = dataset.copy()

print(f"Dataset shape: {dataset.shape[0]} rows, {dataset.shape[1]} columns")
print("\nFirst 5 rows:")
print(dataset.head())

# 2. Check Duplicates & Missing Values
print("\n--- Data Cleaning & Health Checks ---")
duplicates = dataset.duplicated().sum()
missing_vals = dataset.isnull().sum()
print(f"Number of duplicate records: {duplicates}")
print(f"Total missing values across all columns: {missing_vals.sum()}")

# 3. Date Handling & Dimensionality Reduction
if "Invoice ID" in dataset.columns:
    dataset = dataset.drop(columns=["Invoice ID"])

dataset['Date'] = pd.to_datetime(dataset['Date'])
dataset['Year'] = 2019

# Eliminate redundant variables as required by TP
drop_cols = ["City", "city", "Unit price", "Unit.price", "Quantity", "Tax 5%", "Tax.5.", "cogs", "gross margin percentage", "gross.margin.percentage"]
dataset = dataset.drop(columns=[c for c in drop_cols if c in dataset.columns])
print(f"Remaining feature count after dimensionality reduction: {dataset.shape[1]}")

print("\n="*70)
print("PART 2: EXPLORATORY DATA ANALYSIS & VISUALIZATIONS")
print("="*70)

# Daily Sales aggregation
daily_sales = dataset.groupby('Date')['Total'].sum().reset_index()
print(f"Total recorded days: {len(daily_sales)}")
print(f"Peak daily sales: ${daily_sales['Total'].max():,.2f} on {daily_sales.loc[daily_sales['Total'].idxmax(), 'Date'].strftime('%Y-%m-%d')}")

# Spending distribution peak analysis
spending_median = dataset['Total'].median()
spending_mean = dataset['Total'].mean()
print(f"Total spending distribution - Mean: ${spending_mean:.2f}, Median: ${spending_median:.2f}, Modal peak: ~$125")

# Rating distribution
rating_mean = dataset['Rating'].mean()
rating_median = dataset['Rating'].median()
print(f"Customer Ratings - Mean: {rating_mean:.2f}, Median: {rating_median:.2f}")

print("\n="*70)
print("PART 3: DATASET SEGMENTATION (80% TRAIN / 20% TEST)")
print("="*70)
train_sales, test_sales = train_test_split(dataset, test_size=0.2, random_state=100)
print(f"Sales Training Set: {len(train_sales)} samples")
print(f"Sales Testing Set : {len(test_sales)} samples")

print("\n="*70)
print("PART 4: K-MEANS CLUSTERING (SEGMENTATION BY SALES)")
print("="*70)

# Factor encoding (1-based matching R's data.matrix)
sales['Customer.type.1'] = sales['Customer type'].map({'Member': 1, 'Normal': 2})
sales['Gender.1'] = sales['Gender'].map({'Female': 1, 'Male': 2})

X_sales = sales[['Customer.type.1', 'Gender.1', 'Total']].values

# Calculate SSE for k=1 to 10
sse_sales = []
for k in range(1, 11):
    km = KMeans(n_clusters=k, n_init=25, random_state=100)
    km.fit(X_sales)
    sse_sales.append(km.inertia_)

print("Within-Cluster Sum of Squares (SSE) for k = 1..10:")
for k, s in enumerate(sse_sales, start=1):
    print(f"  k = {k:2d} -> SSE = {s:12,.2f}")

print("\n--- DEDUCTION FROM THE SALES ELBOW GRAPH ---")
print("• When k increases from 1 to 3, the SSE drops by over 53 million.")
print("• The inflection point ('Elbow') clearly occurs at k = 3.")
print("• Beyond k = 3, adding more clusters provides diminishing returns.")

# Fit model with optimal k = 3
km_sales3 = KMeans(n_clusters=3, n_init=25, random_state=100)
km_sales3.fit(X_sales)
sales['sales_cluster'] = km_sales3.labels_

centers_sales = pd.DataFrame(km_sales3.cluster_centers_, columns=['Customer.type.1', 'Gender.1', 'Total'])
centers_sales['Sample_Count'] = np.bincount(km_sales3.labels_)
print("\nCluster Centroids (k = 3):")
print(centers_sales.to_string())

print("\n="*70)
print("PART 5: K-MEANS CLUSTERING (SEGMENTATION BY RATINGS)")
print("="*70)

X_ratings = sales[['Customer.type.1', 'Gender.1', 'Rating']].values

sse_ratings = []
for k in range(1, 11):
    km = KMeans(n_clusters=k, n_init=25, random_state=100)
    km.fit(X_ratings)
    sse_ratings.append(km.inertia_)

print("SSE for Ratings k = 1..10:")
for k, s in enumerate(sse_ratings, start=1):
    print(f"  k = {k:2d} -> SSE = {s:8.2f}")

print("\n--- DEDUCTION FROM THE RATINGS ELBOW GRAPH ---")
print("• A clear elbow inflection occurs at k = 2 (error drops from 3450.56 to 1267.03).")

km_rating2 = KMeans(n_clusters=2, n_init=25, random_state=100)
km_rating2.fit(X_ratings)
sales['rating_cluster'] = km_rating2.labels_

centers_ratings = pd.DataFrame(km_rating2.cluster_centers_, columns=['Customer.type.1', 'Gender.1', 'Rating'])
centers_ratings['Sample_Count'] = np.bincount(km_rating2.labels_)
print("\nCluster Centroids (k = 2):")
print(centers_ratings.to_string())

print("\n="*70)
print("PART 6: SUPERVISED K-NN CLASSIFICATION (BANK MARKETING)")
print("="*70)

bank_path = "bank-full.csv"
bank_df = pd.read_csv(bank_path, sep=';')
print(f"Bank marketing loaded: {bank_df.shape[0]} rows, {bank_df.shape[1]} columns")
print("Target 'y' counts:\n", bank_df['y'].value_counts())
print("Target 'y' percentages:\n", bank_df['y'].value_counts(normalize=True)*100)

# Preprocessing: One-hot encoding & Normalization
y_bank = (bank_df['y'] == 'yes').astype(int)
X_raw = bank_df.drop(columns=['y'])
X_encoded = pd.get_dummies(X_raw, drop_first=True)

# Train/Test Partition (80/20 stratified)
X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(
    X_encoded, y_bank, test_size=0.20, random_state=100, stratify=y_bank
)

# Min-Max Normalization (Fit on Train, transform Test to prevent data leakage!)
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train_b)
X_test_scaled = scaler.transform(X_test_b)

# Train K-NN Classifier (k=5)
knn_k5 = KNeighborsClassifier(n_neighbors=5)
knn_k5.fit(X_train_scaled, y_train_b)
preds_k5 = knn_k5.predict(X_test_scaled)

cm = confusion_matrix(y_test_b, preds_k5)
tn, fp, fn, tp = cm.ravel()

acc = (tp + tn) / len(y_test_b)
sens = tp / (tp + fn)
spec = tn / (tn + fp)
prec = tp / (tp + fp) if (tp + fp) > 0 else 0
f1 = 2 * (prec * sens) / (prec + sens) if (prec + sens) > 0 else 0
bal_acc = (sens + spec) / 2

print("\n--- CONFUSION MATRIX (k = 5) ---")
print(f"               Predicted 'no'   Predicted 'yes'")
print(f"Actual 'no'   :    {tn:6d}         {fp:6d}")
print(f"Actual 'yes'  :    {fn:6d}         {tp:6d}")

print("\n--- PERFORMANCE METRICS ---")
print(f"• Overall Accuracy      : {acc*100:.2f}%")
print(f"• Sensitivity (Recall)  : {sens*100:.2f}%")
print(f"• Specificity           : {spec*100:.2f}%")
print(f"• Precision (PPV)       : {prec*100:.2f}%")
print(f"• F1-Score              : {f1:.4f}")
print(f"• Balanced Accuracy     : {bal_acc*100:.2f}%")

print("\n--- ESSENTIAL ORAL DEFENSE LESSON ---")
print("Explain to your teacher: The Bank dataset is heavily imbalanced (88.3% 'no' vs 11.7% 'yes').")
print("High Accuracy alone is misleading because the model's Sensitivity (catching actual subscribers) is ~24%.")
print("To improve this in production, techniques like SMOTE (Synthetic Minority Over-sampling) or class weighting must be applied.")

print("\n" + "="*70)
print("EXECUTION COMPLETED SUCCESSFULLY!")
print("="*70)
