import numpy as np
import pandas as pd


class PCADetector:

    def __init__(self, n_components: int):
        """Initialize PCA Anomaly Detector with target principal components."""
        self.n_components = n_components
        self.mean = None
        self.components = None  # Eigenvectors shape: (n_components, n_features)

    def fit(self, X: np.ndarray) -> "PCADetector":
        """Compute mean and top principal components using pure NumPy.

        Steps:
        1. Calculate feature-wise mean and center data: X_centered = X - mean
        2. Compute Covariance Matrix: Cov = (1 / (N - 1)) * (X_centered^T @ X_centered)
        3. Compute eigenvalues & eigenvectors using np.linalg.eigh or np.linalg.eig
        4. Sort eigenvectors descending by eigenvalues and select top n_components
        """
        X = np.asarray(X, dtype=np.float64)

        # 1. Center the data
        self.mean = X.mean(axis=0)
        X_centered = X - self.mean

        # 2. Covariance matrix
        n_samples = X_centered.shape[0]
        cov_matrix = (1 / (n_samples - 1)) * (X_centered.T @ X_centered)

        # 3. Eigen decomposition
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

        # 4. Sort in descending order and select top components
        top_indices = np.argsort(eigenvalues)[::-1][: self.n_components]
        self.components = eigenvectors[:, top_indices].T

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project centered data into low-dimensional space.

        Returns shape: (N, n_components)
        """
        X = np.asarray(X, dtype=np.float64)
        if self.mean is None or self.components is None:
            raise ValueError("Model has not been fitted yet.")

        X_centered = X - self.mean
        return X_centered @ self.components.T

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        """Reconstruct high-dimensional data back from low-dimensional projection.

        Returns shape: (N, n_features)
        """
        X = np.asarray(X, dtype=np.float64)
        if self.components is None:
            raise ValueError("Model has not been fitted yet.")

        if self.mean is None:
            raise ValueError("Model has not been fitted yet.")
        if X.shape[-1] == self.mean.shape[0]:
            X = (X - self.mean) @ self.components.T
        elif X.shape[-1] != self.components.shape[0]:
            raise ValueError(
                "Input must have either n_features or n_components columns."
            )

        return X @ self.components + self.mean

    def compute_reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        """Compute Mean Squared Error per sample between original and reconstructed vectors.

        Returns 1D array of shape (N,) containing sample-wise errors.
        """
        X = np.asarray(X, dtype=np.float64)
        X_proj = self.transform(X)
        X_rec = self.reconstruct(X_proj)
        return np.mean((X - X_rec) ** 2, axis=1)

###############################################################################
# DO NOT MODIFY THIS FUNCTION
###############################################################################
def load_dataset(csv_path: str):
    """Load credit card data using Pandas and separate features from labels."""
    df = pd.read_csv(csv_path)

    # Drop class column if present, select v1..v28 + amount
    feature_cols = [f"V{i}" for i in range(1, 29)] + ["Amount"]
    X = df[feature_cols].values.astype(np.float64)
    y = df["Class"].values.astype(int) if "Class" in df.columns else None

    return X, y