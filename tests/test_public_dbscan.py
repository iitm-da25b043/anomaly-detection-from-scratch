import os
import csv
import unittest
from src.dbscan import DBSCAN, euclidean_distance

def load_fast_mnist_subset(file_path, max_rows=30, stride=4):
    features, labels = [], []
    with open(file_path, mode="r", encoding="utf-8") as f:
        reader = csv.reader(f)
        _ = next(reader)
        for i, row in enumerate(reader):
            if i >= max_rows:
                break
            subsampled_pixels = [float(x) / 255.0 for x in row[:-1][::stride]]
            features.append(subsampled_pixels)
            labels.append(int(row[-1]))
    return features, labels

class TestDBSCANPublic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
        cls.train_path = os.path.join(cls.data_dir, "mnist_train.csv")
        cls.train_data, cls.train_labels = load_fast_mnist_subset(cls.train_path, max_rows=30)

    def test_pub_1_distance_metric_utility(self):
        """Public Test 1: Verify distance function calculation accuracy."""
        p1 = [0.0, 0.0]
        p2 = [3.0, 4.0]
        self.assertAlmostEqual(euclidean_distance(p1, p2), 5.0)

    def test_pub_2_output_dimensions(self):
        """Public Test 2: Label length matches input length."""
        model = DBSCAN(eps=2.0, min_samples=3).fit(self.train_data)
        self.assertEqual(len(model.labels_), len(self.train_data))

    def test_pub_3_fit_predict_equivalence(self):
        """Public Test 3: fit_predict output matches model.labels_."""
        model = DBSCAN(eps=2.0, min_samples=3)
        labels = model.fit_predict(self.train_data)
        self.assertEqual(labels, model.labels_)

    def test_pub_4_noise_points_allowed(self):
        """Public Test 4: Extremely strict eps causes points to be labeled as noise (-1)."""
        # Very small eps ensures no points meet min_samples neighbor criteria
        model = DBSCAN(eps=0.001, min_samples=5).fit(self.train_data)
        self.assertTrue(all(label == -1 for label in model.labels_))
        self.assertEqual(len(model.core_sample_indices_), 0)

    def test_pub_5_core_sample_indices_type(self):
        """Public Test 5: core_sample_indices_ returns a list of valid integer indices."""
        model = DBSCAN(eps=3.0, min_samples=2).fit(self.train_data)
        self.assertIsInstance(model.core_sample_indices_, list)
        for idx in model.core_sample_indices_:
            self.assertIsInstance(idx, int)
            self.assertTrue(0 <= idx < len(self.train_data))

if __name__ == "__main__":
    unittest.main()