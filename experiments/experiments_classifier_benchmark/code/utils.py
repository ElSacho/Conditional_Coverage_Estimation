import random
import numpy as np
import torch

class KMeans:
    def __init__(self, n_clusters=3, max_iter=300, tol=1e-4, random_state=None):
        """
        Initialize the KMeans class.

        Parameters:
        - n_clusters (int): Number of clusters to form.
        - max_iter (int): Maximum number of iterations of the algorithm.
        - tol (float): Tolerance for convergence. The algorithm stops if the centroids change less than this.
        - random_state (int): Seed for random number generator (for reproducibility).
        """
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.centroids = None

    def fit(self, X):
        """
        Fit the KMeans model to the data.

        Parameters:
        - X (numpy.ndarray): Data to cluster, of shape (n_samples, n_features).
        """
        np.random.seed(self.random_state)
        # Randomly initialize the centroids
        random_indices = np.random.choice(X.shape[0], self.n_clusters, replace=False)
        self.centroids = X[random_indices]

        for i in range(self.max_iter):
            # Assign each point to the nearest centroid
            labels = self._assign_clusters(X)

            # Compute new centroids
            new_centroids = np.array([X[labels == k].mean(axis=0) for k in range(self.n_clusters)])

            # Check for convergence
            if np.linalg.norm(new_centroids - self.centroids) < self.tol:
                break

            self.centroids = new_centroids

    def predict(self, X):
        """
        Predict the closest cluster for each sample in X.

        Parameters:
        - X (numpy.ndarray): Data to predict, of shape (n_samples, n_features).

        Returns:
        - labels (numpy.ndarray): Index of the cluster each sample belongs to.
        """
        return self._assign_clusters(X)

    def _assign_clusters(self, X):
        """
        Assign each point in X to the nearest centroid.

        Parameters:
        - X (numpy.ndarray): Data to cluster, of shape (n_samples, n_features).

        Returns:
        - labels (numpy.ndarray): Index of the cluster each sample belongs to.
        """
        distances = np.linalg.norm(X[:, np.newaxis] - self.centroids, axis=2)
        return np.argmin(distances, axis=1)

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False  