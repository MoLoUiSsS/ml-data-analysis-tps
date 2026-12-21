import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import os

# Load data
df = pd.read_csv('wisc_data.csv', index_col=0)
variables = df.columns
individuals = df.index

# Standardize data (Centered and Reduced - for Standardized PCA)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# Perform PCA
pca = PCA()
pca_result = pca.fit_transform(X_scaled)

# 1. Correlation Matrix
cor_matrix = df.corr()
print("\n--- Correlation Matrix ---")
print(cor_matrix)

# 2. Eigenvalues and Inertia
eigenvalues = pca.explained_variance_
pct_inertia = pca.explained_variance_ratio_ * 100
cum_pct_inertia = np.cumsum(pct_inertia)

eig_df = pd.DataFrame({
    'Eigenvalue': eigenvalues,
    'Percentage': pct_inertia,
    'Cumulative Percentage': cum_pct_inertia
}, index=[f'PC{i+1}' for i in range(len(eigenvalues))])

print("\n--- Eigenvalues and Inertia ---")
print(eig_df)

# 3. Individual Analysis
# Coordinates
ind_coord = pd.DataFrame(pca_result, index=individuals, columns=[f'PC{i+1}' for i in range(X_scaled.shape[1])])

# Contributions (in percentage)
ind_contrib = (pca_result**2 / (len(individuals) * eigenvalues)) * 100
ind_contrib_df = pd.DataFrame(ind_contrib, index=individuals, columns=[f'PC{i+1}' for i in range(X_scaled.shape[1])])

# Cos2 (Quality of representation)
row_sq_dist = np.sum(X_scaled**2, axis=1)
ind_cos2 = (ind_coord.values**2).T / row_sq_dist
ind_cos2 = ind_cos2.T
ind_cos2_df = pd.DataFrame(ind_cos2, index=individuals, columns=[f'PC{i+1}' for i in range(X_scaled.shape[1])])

print("\n--- Individuals Coordinates (First 2 PC) ---")
print(ind_coord.iloc[:, :2])

# 4. Variable Analysis
# Loadings (Correlation variables vs PCs)
# loadings = eigenvectors * sqrt(eigenvalues)
loadings = pca.components_.T * np.sqrt(eigenvalues)
var_coord = pd.DataFrame(loadings, index=variables, columns=[f'PC{i+1}' for i in range(len(eigenvalues))])

# Contributions
var_contrib = (var_coord**2 / eigenvalues) * 100
var_cos2 = var_coord**2 # Since variables are standardized, sum of cos2 across all dimensions is 1

print("\n--- Variables Coordinates (Correlation circle) ---")
print(var_coord.iloc[:, :2])

# --- Visualizations ---

# A. Scree Plot (Eigenvalue histogram)
plt.figure(figsize=(10, 6))
plt.bar(eig_df.index, eig_df['Eigenvalue'], color='skyblue')
plt.plot(eig_df.index, eig_df['Eigenvalue'], marker='o', color='blue')
plt.title('Scree Plot (Eigenvalues)')
plt.xlabel('Principal Components')
plt.ylabel('Eigenvalue')
plt.axhline(y=1, color='r', linestyle='--', label='Kaiser Criterion (λ=1)')
plt.legend()
plt.savefig('scree_plot.png')
plt.close()

# B. Individual Factor Map (PC1, PC2)
plt.figure(figsize=(10, 8))
plt.scatter(ind_coord.iloc[:, 0], ind_coord.iloc[:, 1], color='coral')
for i, txt in enumerate(individuals):
    plt.annotate(txt, (ind_coord.iloc[i, 0], ind_coord.iloc[i, 1]), xytext=(5, 5), textcoords='offset points')
plt.axhline(0, color='grey', lw=1)
plt.axvline(0, color='grey', lw=1)
plt.title('Individual Factor Map (PC1 vs PC2)')
plt.xlabel(f'PC1 ({pct_inertia[0]:.2f}%)')
plt.ylabel(f'PC2 ({pct_inertia[1]:.2f}%)')
plt.grid(alpha=0.3)
plt.savefig('factor_map_ind.png')
plt.close()

# C. Correlation Circle
plt.figure(figsize=(8, 8))
circle = plt.Circle((0, 0), 1, color='blue', fill=False, linestyle='--')
plt.gca().add_artist(circle)
plt.xlim(-1.1, 1.1)
plt.ylim(-1.1, 1.1)
plt.axhline(0, color='grey', lw=1)
plt.axvline(0, color='grey', lw=1)

for i in range(len(variables)):
    plt.arrow(0, 0, var_coord.iloc[i, 0], var_coord.iloc[i, 1], head_width=0.03, head_length=0.03, color='red')
    plt.annotate(variables[i], (var_coord.iloc[i, 0], var_coord.iloc[i, 1]), xytext=(5, 5), textcoords='offset points')

plt.title('Correlation Circle (Variable Factor Map)')
plt.xlabel(f'PC1 ({pct_inertia[0]:.2f}%)')
plt.ylabel(f'PC2 ({pct_inertia[1]:.2f}%)')
plt.grid(alpha=0.3)
plt.savefig('correlation_circle.png')
plt.close()

# Save detailed results to CSV for reporting
ind_results = pd.concat([ind_coord, ind_contrib_df, ind_cos2_df], axis=1, keys=['Coord', 'Contrib', 'Cos2'])
var_results = pd.concat([var_coord, var_contrib, var_cos2], axis=1, keys=['Coord', 'Contrib', 'Cos2'])

ind_results.to_csv('individual_results.csv')
var_results.to_csv('variable_results.csv')

print("\nPCA results and plots generated successfully.")
