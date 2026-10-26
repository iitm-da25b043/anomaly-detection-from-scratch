import numpy as np
import pandas as pd


class LocalOutlierFactor:
    """Local Outlier Factor (LOF) algorithm (Breunig et al., 2000)."""

    def __init__(self, k: int = 20, metric: str = "euclidean"):
        self.k = k
        self.metric = metric
        self.X_train = None
        self.distances_ = None
        self.k_distances_ = None
        self.k_neighborhoods_ = None
        self.lrd_ = None
        self.lof_ = None

    def _pairwise_distances(self, X: np.ndarray, Y: np.ndarray = None) -> np.ndarray:
        """Compute pairwise distance matrix using vectorized NumPy operations."""
        if Y is None:
            Y = X
        # Vectorized Euclidean distance: sqrt(||X||^2 + ||Y||^2 - 2 X Y^T)
        X_norms = np.sum(X**2, axis=1).reshape(-1, 1)
        Y_norms = np.sum(Y**2, axis=1).reshape(-1, 1)
        dists_sq = X_norms + Y_norms.T - 2 * X @ Y.T
        return np.sqrt(np.maximum(dists_sq, 0))

    def fit(self, X: np.ndarray) -> "LocalOutlierFactor":
        """Compute k-distances, k-neighborhoods, LRD, and LOF scores for training set."""
        # Cast X as an array
        self.X_train = np.asarray(X, dtype=np.float64)
        n_samples = self.X_train.shape[0]

        if self.k >= n_samples:
            raise ValueError(
                f"k ({self.k}) must be strictly less than sample size ({n_samples})."
            )

        # 1. Pairwise Distances
        self.distances_ = self._pairwise_distances(self.X_train)

        # 2. Determine k-distance and k-neighborhoods N_k(p)
        self.k_distances_ = np.zeros(n_samples)
        self.k_neighborhoods_ = []

        for i in range(n_samples):
            dists = self.distances_[i]
            sorted_dists = np.sort(dists)

            # k-distance is at index k (since index 0 is distance to self = 0.0)
            k_dist = sorted_dists[self.k]
            self.k_distances_[i] = k_dist

            # N_k(p): all neighbors within k-distance (excluding self)
            # use a tol of 1e-12 if required
            neighbors = np.where((dists <= k_dist) & (dists > 0.0))[0]
            if len(neighbors) < self.k:
                # Handle edge case where zero distances cause exclusion
                neighbors = np.argsort(dists)[1 : self.k + 1]  # Exclude self (index 0)
            self.k_neighborhoods_.append(neighbors)

        # 3. Compute Local Reachability Density (lrd)
        self.lrd_ = np.zeros(n_samples)
        for i in range(n_samples):
            neighbors = self.k_neighborhoods_[i]
            reach_dists = self.distances_[i, neighbors]
            sum_reach_dist = np.sum(reach_dists)

            if sum_reach_dist == 0.0:
                self.lrd_[i] =  0
            else:
                self.lrd_[i] = len(neighbors) / sum_reach_dist

        # 4. Compute Local Outlier Factor (LOF)
        self.lof_ = np.zeros(n_samples)
        for i in range(n_samples):
            neighbors = self.k_neighborhoods_[i]
            valid_lrd_neighbors = self.lrd_[neighbors]

            if self.lrd_[i] == 0.0 or None:
                self.lof_[i] = 0
            else:
                self.lof_[i] = np.sum(valid_lrd_neighbors / self.lrd_[i]) / len(neighbors)

        return self

    def fit_predict_anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Fit model and return LOF scores for input array X."""
        self.fit(X)
        return self.lof_

######################################################################################
# DO NOT MODIFY THIS FUNCTION
######################################################################################
def load_dataset(csv_path: str):
    """Load credit card dataset using pandas."""
    df = pd.read_csv(csv_path)
    feature_cols = [f"V{i}" for i in range(1, 29)] + ["Amount"]
    X = df[feature_cols].values.astype(np.float64)
    y = df["Class"].values.astype(int) if "Class" in df.columns else None
    return X, y