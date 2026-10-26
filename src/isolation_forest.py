import numpy as np
import pandas as pd


def c_factor(n: int) -> float:
    """Compute average path length of unsuccessful searches in a BST for sample size n.

    Formula from Liu et al. (2008):
    c(n) = 2 * (ln(n - 1) + Euler's constant) - 2 * (n - 1) / n

    euler_constant = 0.5772156649
    """
    if n <= 0:
        return 0.0
    if n == 1:
        return 0.0
    if n == 2:
        return 1.0

    euler_constant = 0.5772156649
    return 2.0 * (np.log(n - 1) + euler_constant) - 2.0 * (n - 1) / n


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
            return IsolationTreeNode(size=n_samples, is_leaf=True)

        # Randomly select a feature
        feature_idx = np.random.randint(n_features)
        feature_values = X[:, feature_idx]
        feat_min = feature_values.min()
        feat_max = feature_values.max()

        # if both features have same value, return this a leaf node
        if feat_min == feat_max:
            return IsolationTreeNode(size=n_samples, is_leaf=True)

        # Randomly select split point uniformly between min and max
        split_val = np.random.uniform(feat_min, feat_max)

        left_mask = X[:, feature_idx] < split_val
        right_mask = X[:, feature_idx] >= split_val

        left_child = self.fit(X[left_mask], current_depth + 1) if np.any(left_mask) else IsolationTreeNode(size=0, is_leaf=True)
        right_child = self.fit(X[right_mask], current_depth + 1) if np.any(right_mask) else IsolationTreeNode(size=0, is_leaf=True)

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
        if node is None:
            return float(current_depth)

        if node.is_leaf:
            return float(current_depth + c_factor(node.size))

        if x[node.split_feature] < node.split_value:
            return self.path_length(x, node.left, current_depth + 1)
        else:
            return self.path_length(x, node.right, current_depth + 1)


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

        X = np.asarray(X, dtype=np.float64)
        n_samples = X.shape[0]

        if n_samples == 0:
            self.trees = []
            self.c_subsample = 0.0
            return self

        subsample_size = min(self.max_samples, n_samples)
        max_depth = int(np.ceil(np.log2(subsample_size))) if subsample_size > 1 else 0
        self.c_subsample = c_factor(subsample_size)

        self.trees = []
        for _ in range(self.n_estimators):
            indices = np.random.choice(n_samples, size=subsample_size, replace=False)
            X_sub = X[indices]
            tree = IsolationTree(max_depth=max_depth)
            tree.root = tree.fit(X_sub)
            self.trees.append(tree)

        return self

    def compute_path_lengths(self, X: np.ndarray) -> np.ndarray:
        """Compute average path lengths across all trees for each sample in X."""
        X = np.asarray(X, dtype=np.float64)
        n_samples = X.shape[0]
        paths = np.zeros((n_samples, len(self.trees)), dtype=np.float64)

        for i, tree in enumerate(self.trees):
            for j in range(n_samples):
                paths[j, i] = tree.path_length(X[j], tree.root, 0)

        return np.mean(paths, axis=1)

    def predict_anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Compute anomaly score s(x, n) = 2^(- E(h(x)) / c(n_subsample))."""
        X = np.asarray(X, dtype=np.float64)
        mean_paths = self.compute_path_lengths(X)

        if self.c_subsample == 0.0:
            return np.zeros(X.shape[0], dtype=np.float64)

        return 2.0 ** (-mean_paths / self.c_subsample)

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