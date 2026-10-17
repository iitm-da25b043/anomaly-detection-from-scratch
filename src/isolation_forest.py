import numpy as np
import pandas as pd


def c_factor(n: int) -> float:
    """Compute average path length of unsuccessful searches in a BST for sample size n.

    Formula from Liu et al. (2008):
    c(n) = 2 * (ln(n - 1) + Euler's constant) - 2 * (n - 1) / n

    euler_constant = 0.5772156649
    """
    if n <= 1:
        return None 
    if n == 2:
        return None
    
    return None


class IsolationTreeNode:
    """A single node in an Isolation Tree."""

    def __init__(
        self,
        left=None,
        right=None,
        split_feature: int = None,
        split_value: float = None,
        size: int = 0,
        is_leaf: bool = False,
    ):
        self.left = left
        self.right = right
        self.split_feature = split_feature
        self.split_value = split_value
        self.size = size
        self.is_leaf = is_leaf


class IsolationTree:
    """A single Isolation Tree trained on a subsample of data."""

    def __init__(self, max_depth: int):
        self.max_depth = max_depth
        self.root = None

    def fit(self, X: np.ndarray, current_depth: int = 0) -> IsolationTreeNode:
        """Recursively build isolation tree using random splits."""
        n_samples, n_features = X.shape

        # Terminate if depth limit reached, sample size <= 1, or all features identical
        if current_depth >= self.max_depth or n_samples <= 1:
            return None 

        # Randomly select a feature
        feature_idx = None 
        feat_min = None
        feat_max = None

        # if both features have same value, return this a leaf node
        if feat_min == feat_max:
            return None 

        # Randomly select split point uniformly between min and max
        split_val = None

        left_mask = None
        right_mask = None 

        left_child = None
        right_child = None

        return IsolationTreeNode(
            left=left_child,
            right=right_child,
            split_feature=feature_idx,
            split_value=split_val,
            size=n_samples,
            is_leaf=False,
        )

    def path_length(self, x: np.ndarray, node: IsolationTreeNode, current_depth: int) -> float:
        """Compute path length h(x) for sample x with unbuilt node c(size) compensation."""
        if node.is_leaf:
            return None

        if x[node.split_feature] < node.split_value:
            return None
        else:
            return None


class IsolationForest:
    """Isolation Forest ensemble estimator (Liu et al. 2008)."""

    def __init__(self, n_estimators: int = 100, max_samples: int = 256, random_state: int = None):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state
        self.trees = []
        self.c_subsample = 0.0

    def fit(self, X: np.ndarray) -> "IsolationForest":
        """Build ensemble of isolation trees."""
        if self.random_state is not None:
            np.random.seed(self.random_state)

        # cast X as array and get sample size
        X = None
        n_samples = None

        subsample_size = None
        max_depth = None
        self.c_subsample = None

        self.trees = []
        for _ in range(self.n_estimators):
            # Draw subsample without replacement
            indices = None
            X_sub = None
            tree = None
            tree.root = None
            self.trees.append(tree)

        return self

    def compute_path_lengths(self, X: np.ndarray) -> np.ndarray:
        """Compute average path lengths across all trees for each sample in X."""
        X = np.asarray(X, dtype=np.float64)
        n_samples = X.shape[0]
        paths = None

        for i, tree in enumerate(self.trees):
            for j in range(n_samples):
                paths[j, i] = None 

        return np.mean(paths, axis=1)

    def predict_anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Compute anomaly score s(x, n) = 2^(- E(h(x)) / c(n_subsample))."""
        X = np.asarray(X, dtype=np.float64)
        mean_paths = None 

        if self.c_subsample == 0.0:
            return None

        return None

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