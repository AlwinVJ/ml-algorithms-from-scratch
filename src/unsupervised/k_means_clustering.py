import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from IPython.display import clear_output


class KMeansClustering:

    def __init__(self, k=3, max_iterations=100, tolerance=1e-4):
        self.k = k
        self.max_iterations = max_iterations
        self.tolerance = tolerance

        self.centroids = None
        self.labels = None

    # 1. Random Centroid Initialization
    def random_centroids(self, data):

        centroids = []

        for i in range(self.k):
            centroid = data.apply(lambda x: float(x.sample().iloc[0]))
            centroids.append(centroid)

        return pd.concat(centroids, axis=1)

    # 2. Calculate Distance and Assign Labels
    def get_labels(self, data, centroids):

        distances = centroids.apply(
            lambda centroid: np.sqrt(
                ((data - centroid) ** 2).sum(axis=1)
            )
        )

        return distances.idxmin(axis=1)

    # 3. Calculate New Centroids
    def new_centroids(self, data, labels):

        return data.groupby(labels).mean().T

    # 4. Visualize Clusters Using PCA
    def plot_clusters(self, data, labels, centroids, iteration):

        pca = PCA(n_components=2)

        data_2d = pca.fit_transform(data)

        centroids_2d = pca.transform(centroids.T)

        clear_output(wait=True)

        plt.figure(figsize=(10, 6))

        plt.title(f"K-Means Clustering - Iteration {iteration}")

        plt.scatter(
            data_2d[:, 0],
            data_2d[:, 1],
            c=labels,
            cmap="viridis",
            alpha=0.6
        )

        plt.scatter(
            centroids_2d[:, 0],
            centroids_2d[:, 1],
            marker="X",
            s=250,
            c="red",
            edgecolors="black",
            label="Centroids"
        )

        plt.xlabel("Principal Component 1")
        plt.ylabel("Principal Component 2")

        plt.legend()
        plt.show()

    # 5. Fit the K-Means Model
    def fit(self, data):

        data = data.copy()

        # Initialize centroids
        centroids = self.random_centroids(data)

        for iteration in range(self.max_iterations):

            # Assign data points to nearest centroid
            labels = self.get_labels(data, centroids)

            # Recalculate centroids
            new_centroids = self.new_centroids(data, labels)

            # Handle empty clusters
            new_centroids = new_centroids.reindex(
                centroids.columns,
                axis=1
            )

            new_centroids = new_centroids.fillna(centroids)

            # Calculate centroid movement
            centroid_shift = np.sqrt(
                ((centroids - new_centroids) ** 2)
                .sum()
                .sum()
            )

            # Update centroids
            centroids = new_centroids

            # Visualize current iteration
            self.plot_clusters(
                data,
                labels,
                centroids,
                iteration + 1
            )

            # Check convergence
            if centroid_shift < self.tolerance:
                print(f"Converged after {iteration + 1} iterations.")
                break

        self.centroids = centroids
        self.labels = self.get_labels(data, centroids)

        return self

    # 6. Predict Cluster for New Data
    def predict(self, data):

        if self.centroids is None:
            raise ValueError("Model has not been fitted yet.")

        return self.get_labels(data, self.centroids)