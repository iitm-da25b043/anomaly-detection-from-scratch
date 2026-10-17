import os
import csv
import unittest
from src.kmeans import KMeans, euclidean_distance

def load_mnist_sample(file_path, num_rows=100):
    """Utility to load a small subset of MNIST CSV data."""
    features, labels = [], []
    with open(file_path, mode="r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)  # Skip header
        for i, row in enumerate(reader):
            if i >= num_rows:
                break
            # Features are 1X1 to 28X28, last column is label
            features.append([float(x) for x in row[:-1]])
            labels.append(int(row[-1]))
    return features, labels

class TestKMeansPublic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
        cls.train_path = os.path.join(cls.data_dir, "mnist_train.csv")
        cls.test_path = os.path.join(cls.data_dir, "mnist_test.csv")
        
        cls.train_data, cls.train_labels = load_mnist_sample(cls.train_path, num_rows=50)
        cls.test_data, cls.test_labels = load_mnist_sample(cls.test_path, num_rows=20)

    def test_distance_metric(self):
        a = [0.0, 0.0, 0.0]
        b = [3.0, 4.0, 0.0]
        self.assertAlmostEqual(euclidean_distance(a, b), 5.0)

    def test_fit_and_centroid_shape(self):
        k = 5
        model = KMeans(k=k, max_iter=10, seed=42)
        model.fit(self.train_data)
        
        self.assertEqual(len(model.centroids), k)
        self.assertEqual(len(model.centroids[0]), len(self.train_data[0]))
        self.assertEqual(len(model.labels_), len(self.train_data))

    def test_predict_dimensions(self):
        model = KMeans(k=3, max_iter=10, seed=42)
        model.fit(self.train_data)
        preds = model.predict(self.test_data)
        
        self.assertEqual(len(preds), len(self.test_data))
        self.assertTrue(all(0 <= p < 3 for p in preds))

    def test_inertia_decrease(self):
        model_short = KMeans(k=3, max_iter=1, seed=42).fit(self.train_data)
        model_long = KMeans(k=3, max_iter=20, seed=42).fit(self.train_data)
        
        inertia_short = model_short.compute_inertia(self.train_data)
        inertia_long = model_long.compute_inertia(self.train_data)
        
        self.assertLessEqual(inertia_long, inertia_short)

if __name__ == "__main__":
    unittest.main()