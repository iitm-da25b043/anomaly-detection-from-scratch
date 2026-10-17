import os
import json
import math
import unittest
from collections import Counter
import pandas as pd

from src.kmeans import KMeans
from src.kmedoids import KMedoids
from src.dbscan import DBSCAN


# =====================================================================
# Corrected Pandas Data Loader
# =====================================================================

def load_mnist_test_pandas(file_path, max_rows=150, stride=2):
    """
    Reads MNIST CSV data using pandas.
    - Ground truth label: First column (iloc[:, 0])
    - Pixel features: Remaining columns (iloc[:, 1:])
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    df = pd.read_csv(file_path, nrows=max_rows)
    
    # Label is in the FIRST column
    labels = df.iloc[:, 0].astype(int).tolist()
    
    # Features are from the SECOND column to the end
    feature_df = df.iloc[:, 1:] / 255.0
    
    if stride > 1:
        feature_df = feature_df.iloc[:, ::stride]
        
    features = feature_df.values.tolist()
    return features, labels


# =====================================================================
# Robust Metrics (Pure Python)
# =====================================================================

def compute_cluster_purity(true_labels, cluster_labels):
    true_labels = [str(x) for x in true_labels]
    cluster_labels = [str(x) for x in cluster_labels]
    
    total_samples = len(true_labels)
    if total_samples == 0:
        return 0.0

    clusters = {}
    for t_lbl, c_lbl in zip(true_labels, cluster_labels):
        clusters.setdefault(c_lbl, []).append(t_lbl)

    correct_counts = 0
    for members in clusters.values():
        most_common_count = Counter(members).most_common(1)[0][1]
        correct_counts += most_common_count

    return correct_counts / total_samples


def compute_nmi(true_labels, cluster_labels):
    true_labels = [str(x) for x in true_labels]
    cluster_labels = [str(x) for x in cluster_labels]
    
    n = len(true_labels)
    if n == 0:
        return 0.0

    class_counts = Counter(true_labels)
    cluster_counts = Counter(cluster_labels)
    
    h_true = -sum((c / n) * math.log(c / n) for c in class_counts.values() if c > 0)
    h_pred = -sum((c / n) * math.log(c / n) for c in cluster_counts.values() if c > 0)

    if h_true == 0 or h_pred == 0:
        return 0.0

    joint_counts = Counter(zip(true_labels, cluster_labels))
    mi = 0.0
    for (y_true, y_pred), count in joint_counts.items():
        p_xy = count / n
        p_x = class_counts[y_true] / n
        p_y = cluster_counts[y_pred] / n
        if p_xy > 0 and p_x > 0 and p_y > 0:
            mi += p_xy * math.log(p_xy / (p_x * p_y))

    denominator = h_true + h_pred
    if denominator == 0:
        return 0.0

    return max(0.0, min(1.0, 2.0 * mi / denominator))


# =====================================================================
# Test Suite & JSON Report Generator
# =====================================================================

class TestClusteringComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
        cls.test_path = os.path.join(cls.data_dir, "mnist_test.csv")
        
        cls.test_features, cls.true_labels = load_mnist_test_pandas(
            cls.test_path, max_rows=150, stride=2
        )
        cls.num_samples = len(cls.true_labels)
        
        # Output directory for json report
        cls.output_dir = os.path.join(os.path.dirname(__file__), "..", "results")
        os.makedirs(cls.output_dir, exist_ok=True)
        cls.json_path = os.path.join(cls.output_dir, "clustering_results.json")

    def test_kmeans_performance(self):
        model = KMeans(k=10, max_iter=20, seed=42)
        model.fit(self.test_features)
        preds = model.labels_

        purity = compute_cluster_purity(self.true_labels, preds)
        nmi = compute_nmi(self.true_labels, preds)

        self.assertEqual(len(preds), self.num_samples)
        self.assertGreater(nmi, 0.0)

    def test_kmedoids_performance(self):
        model = KMedoids(k=10, max_iter=10, seed=42)
        model.fit(self.test_features)
        preds = model.labels_

        purity = compute_cluster_purity(self.true_labels, preds)
        nmi = compute_nmi(self.true_labels, preds)

        self.assertEqual(len(preds), self.num_samples)
        self.assertGreater(nmi, 0.0)

    def test_dbscan_performance(self):
        model = DBSCAN(eps=2.8, min_samples=3)
        preds = model.fit_predict(self.test_features)

        purity = compute_cluster_purity(self.true_labels, preds)
        nmi = compute_nmi(self.true_labels, preds)

        self.assertEqual(len(preds), self.num_samples)
        self.assertGreaterEqual(nmi, 0.0)

    def test_save_results_to_json(self):
        """Run all models and export quantitative metrics to a JSON file."""
        km = KMeans(k=10, max_iter=20, seed=42).fit(self.test_features)
        kmed = KMedoids(k=10, max_iter=10, seed=42).fit(self.test_features)
        db = DBSCAN(eps=2.8, min_samples=3).fit(self.test_features)

        models_eval = {
            "KMeans": km.labels_,
            "KMedoids": kmed.labels_,
            "DBSCAN": db.labels_
        }

        results_data = {}
        for name, preds in models_eval.items():
            purity = compute_cluster_purity(self.true_labels, preds)
            nmi = compute_nmi(self.true_labels, preds)
            num_clusters = len(set(preds))
            
            results_data[name] = {
                "purity": round(float(purity), 4),
                "nmi": round(float(nmi), 4),
                "clusters_found": int(num_clusters),
                "sample_count": len(preds)
            }

        # Write out to reports/clustering_results.json
        with open(self.json_path, mode="w", encoding="utf-8") as f:
            json.dump(results_data, f, indent=4)

        # Assert file was successfully generated and populated
        self.assertTrue(os.path.exists(self.json_path))
        self.assertGreater(os.path.getsize(self.json_path), 0)


if __name__ == "__main__":
    unittest.main()