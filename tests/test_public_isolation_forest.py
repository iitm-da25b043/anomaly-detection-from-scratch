import os
import unittest
import numpy as np
from src.isolation_forest import IsolationForest, c_factor, load_dataset


class TestPublicIsolationForest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data_path = os.path.join("data", "creditcard.csv")
        if os.path.exists(cls.data_path):
            cls.X, cls.y = load_dataset(cls.data_path)
            cls.X_sub = cls.X[:100]
        else:
            np.random.seed(42)
            cls.X_sub = np.random.randn(100, 29)
            cls.y = None

    def test_c_factor_known_values(self):
        """Verify c(n) computation against theoretical values."""
        self.assertEqual(c_factor(1), 0.0)
        self.assertEqual(c_factor(2), 1.0)
        self.assertAlmostEqual(c_factor(256), 2.0 * (np.log(255) + 0.5772156649) - 2.0 * 255 / 256, places=5)

    def test_score_range_bounds(self):
        """Ensure anomaly scores s(x, n) are strictly bounded in interval (0, 1]."""
        model = IsolationForest(n_estimators=10, max_samples=32, random_state=42)
        model.fit(self.X_sub)
        scores = model.predict_anomaly_score(self.X_sub)

        self.assertEqual(scores.shape, (len(self.X_sub),))
        self.assertTrue(np.all(scores > 0.0) and np.all(scores <= 1.0), "Anomaly scores must lie within (0, 1].")

    def test_reproducibility_with_seed(self):
        """Verify identical outputs when using fixed random_state."""
        model1 = IsolationForest(n_estimators=15, max_samples=64, random_state=123).fit(self.X_sub)
        model2 = IsolationForest(n_estimators=15, max_samples=64, random_state=123).fit(self.X_sub)

        scores1 = model1.predict_anomaly_score(self.X_sub)
        scores2 = model2.predict_anomaly_score(self.X_sub)

        np.testing.assert_allclose(scores1, scores2, err_msg="Model predictions failed to replicate with same random seed.")

    def test_subsample_size_clamping(self):
        """Verify max_samples is properly capped if larger than input row count."""
        model = IsolationForest(n_estimators=5, max_samples=500, random_state=42)
        model.fit(self.X_sub)  # X_sub length is 100

        self.assertAlmostEqual(model.c_subsample, c_factor(100), places=5)


if __name__ == "__main__":
    unittest.main()