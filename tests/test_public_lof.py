import os
import unittest
import numpy as np
from src.lof import LocalOutlierFactor, load_dataset


class TestPublicLOF(unittest.TestCase):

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

    def test_lof_output_shape_and_range(self):
        """Verify LOF scores output 1D array matching row count and strictly positive values."""
        lof = LocalOutlierFactor(k=10)
        scores = lof.fit_predict_anomaly_score(self.X_sub)

        self.assertEqual(
            scores.shape,
            (len(self.X_sub),),
            "LOF score output array shape mismatch.",
        )
        self.assertTrue(
            np.all(scores >= 0.0),
            "Local Outlier Factor values must be strictly non-negative.",
        )

    def test_k_neighborhood_cardinality(self):
        """Verify each point's k-neighborhood contains at least k neighbors."""
        k = 5
        lof = LocalOutlierFactor(k=k).fit(self.X_sub)

        for i, neighbors in enumerate(lof.k_neighborhoods_):
            self.assertGreaterEqual(
                len(neighbors),
                k,
                f"Neighborhood for point {i} contains fewer than k={k} elements.",
            )

    def test_invalid_k_exception(self):
        """Verify ValueError is raised if k >= n_samples."""
        lof = LocalOutlierFactor(k=len(self.X_sub))
        with self.assertRaises(ValueError):
            lof.fit(self.X_sub)


if __name__ == "__main__":
    unittest.main()