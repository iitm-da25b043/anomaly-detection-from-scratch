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
        self.mean = None
        X_centered = None

        # 2. Covariance matrix
        n_samples = None
        cov_matrix = None

        # 3. Eigen decomposition - decompose into eigen values and vectors using numpy linalg
        eigenvalues, eigenvectors = None 

        # 4. Sort in descending order
        idx = None
        top_indices = None 

        # Eigenvectors as rows: shape (n_components, n_features)
        self.components = None 
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project centered data into low-dimensional space.

        Returns shape: (N, n_components)
        """
        # cast X as array
        X = None
        # center it around mean 
        
        X_centered = None
        
        # project onto eigen vectors to find components
        return None 

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        """Reconstruct high-dimensional data back from low-dimensional projection.

        Returns shape: (N, n_features)
        """
        # get projects
        X_proj = None 
        # reconstruct from projections
        return None

    def compute_reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        """Compute Mean Squared Error per sample between original and reconstructed vectors.

        Returns 1D array of shape (N,) containing sample-wise errors.
        """
        # cast X as array
        X = None 
        # reconstruct X from principal components
        X_rec = None
        # return reconstruction error
        return None 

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