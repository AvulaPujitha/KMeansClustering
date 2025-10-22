# Import necessary libraries
import numpy as np # type: ignore
import matplotlib.pyplot as plt # pyright: ignore[reportMissingModuleSource]
import pandas as pd # pyright: ignore[reportMissingModuleSource]
from sklearn.cluster import KMeans # type: ignore
from sklearn.datasets import load_iris # type: ignore
from sklearn.preprocessing import StandardScaler # type: ignore
from sklearn.decomposition import PCA # pyright: ignore[reportMissingModuleSource]
from sklearn.metrics import silhouette_score # type: ignore

# --- 1. Data Loading and Preprocessing ---
print("--- 1. Data Loading and Preprocessing ---")
# Load the Iris dataset (4 features)
iris = load_iris()
X = iris.data
feature_names = iris.feature_names

# The true number of clusters in this dataset is 3 (for verification)
TRUE_K = 3 

# K-Means is sensitive to scale, so we must standardize the features.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"Data loaded and scaled. Original features: {feature_names}")

# --- 2. Determining Optinal K using the Elbow Method ---
print("\n--- 2. Elbow Method for Optimal K ---")
wcss = []
k_range = range(1, 11)

# Calculate WCSS (Inertia) for K=1 to 10
for i in k_range:
    kmeans = KMeans(n_clusters=i, init='k-means++', max_iter=300, n_init=10, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Plotting the Elbow Method
plt.figure(figsize=(8, 5))
plt.plot(k_range, wcss, marker='o', linestyle='--')
plt.title('Elbow Method: WCSS vs. Number of Clusters')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS / Inertia')
plt.grid(True)
plt.show()

# Based on the plot (where the bend is steepest), we choose K=3.
K_OPTIMAL = 3 
print(f"Optimal K determined by Elbow Method: {K_OPTIMAL}")

# --- 3. Applying K-Means with Optimal K ---
print(f"\n--- 3. Applying K-Means with K = {K_OPTIMAL} ---")

kmeans_final = KMeans(n_clusters=K_OPTIMAL, init='k-means++', max_iter=300, n_init=10, random_state=42)
# y_kmeans holds the cluster assignment for each data point
y_kmeans = kmeans_final.fit_predict(X_scaled)

# Get the coordinates of the final cluster centers (in scaled space)
centers = kmeans_final.cluster_centers_

# --- 4. Cluster Evaluation (Silhouette Score) ---
# A score closer to +1 indicates better defined, well-separated clusters.
print("\n--- 4. Cluster Evaluation (Silhouette Score) ---")
score = silhouette_score(X_scaled, y_kmeans)
print(f"Silhouette Score for K={K_OPTIMAL}: {score:.4f}")

# --- 5. Dimensionality Reduction (PCA) for Visualization ---
# Since Iris has 4 features, we must reduce it to 2D for plotting.
print("\n--- 5. Dimensionality Reduction (PCA) for Visualization ---")
pca = PCA(n_components=2)
# Apply PCA to the SCALED data
X_pca = pca.fit_transform(X_scaled)

# Create a DataFrame for easy plotting with cluster labels
pca_df = pd.DataFrame(data=X_pca, columns=['Principal Component 1', 'Principal Component 2'])
pca_df['Cluster'] = y_kmeans

# --- 6. Visualizing the Clusters ---
plt.figure(figsize=(10, 7))

# Plot the data points, colored by their assigned cluster
colors = ['red', 'blue', 'green', 'purple', 'orange']
for i in range(K_OPTIMAL):
    subset = pca_df[pca_df['Cluster'] == i]
    plt.scatter(subset['Principal Component 1'], 
                subset['Principal Component 2'], 
                s=100, c=colors[i], label=f'Cluster {i+1}')

# Calculate and plot the centroids in the PCA space
# Note: The centroid projection can be complex, but for visualization, 
# we can simplify by calculating the mean of the PCA components for each cluster.
pca_centers = pca_df.groupby('Cluster').mean().values
plt.scatter(pca_centers[:, 0], pca_centers[:, 1], s=300, c='black', marker='X', label='Centroids')

plt.title(f'K-Means Clustering on Iris Dataset (K={K_OPTIMAL}) after PCA')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend()
plt.grid(True)
plt.show()

print("\nComprehensive K-Means analysis complete.")