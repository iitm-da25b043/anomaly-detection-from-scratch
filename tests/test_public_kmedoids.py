import os
import csv
import unittest
from src.kmedoids import KMedoids

def load_mnist_sample(file_path, num_rows=40):
    features, labels = [], []
    with open(file_path, mode="r", encoding="utf-8") as f:
        reader = csv.reader(f)
        _ = next(reader)
        for i, row in enumerate(reader):
            if i >= num_rows:
                break
            features.append([float(x) / 255.0 for x in row[:-1]])
            labels.append(int(row[-1]))
    return features, labels

class TestKMedoidsPublic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
        cls.train_path = os.path.join(cls.data_dir, "mnist_train.csv")
        cls.test_path = os.path.join(cls.data_dir, "mnist_test.csv")
        
        cls.train_data, cls.train_labels = load_mnist_sample(cls.train_path, num_rows=30)
        cls.test_data, cls.test_labels = load_mnist_sample(cls.test_path, num_rows=15)

    def test_pub_1_medoids_are_actual_dataset_points(self):
        """Public Test 1: Medoids must be actual data points from training data."""
        k = 3
        model = KMedoids(k=k, max_iter=5, seed=42).fit(self.train_data)
        for medoid in model.medoids:
            self.assertIn(medoid, self.train_data)

    def test_pub_2_medoid_count_and_dimensions(self):
        """Public Test 2: Check medoid shape and label vector length."""
        k = 4
        model = KMedoids(k=k, max_iter=5, seed=42).fit(self.train_data)
        self.assertEqual(len(model.medoids), k)
        self.assertEqual(len(model.medoid_indices), k)
        self.assertEqual(len(model.medoids[0]), len(self.train_data[0]))
        self.assertEqual(len(model.labels_), len(self.train_data))

    def test_pub_3_prediction_range(self):
        """Public Test 3: Predictions must fall within cluster index range [0, k-1]."""
        k = 3
        model = KMedoids(k=k, max_iter=5, seed=42).fit(self.train_data)
        preds = model.predict(self.test_data)
        self.assertEqual(len(preds), len(self.test_data))
        self.assertTrue(all(0 <= p < k for p in preds))

    def test_pub_4_swap_cost_monotonicity(self):
        """Public Test 4: Running more iterations should not increase total cost."""
        model_1iter = KMedoids(k=3, max_iter=0, seed=42).fit(self.train_data)
        model_full = KMedoids(k=3, max_iter=10, seed=42).fit(self.train_data)
        
        cost_initial = model_1iter.compute_cost(self.train_data)
        cost_final = model_full.compute_cost(self.train_data)
        self.assertLessEqual(cost_final, cost_initial)

    def test_pub_5_predict_matches_fit_labels(self):
        """Public Test 5: Model predictions on train data match model.labels_."""
        model = KMedoids(k=3, max_iter=5, seed=42).fit(self.train_data)
        preds = model.predict(self.train_data)
        self.assertEqual(model.labels_, preds)

if __name__ == "__main__":
    unittest.main()