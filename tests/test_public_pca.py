import os
import unittest
import numpy as np
from src.pca import PCADetector, load_dataset


class TestPublicPCA(unittest.TestCase):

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

    def test_fit_and_dimensions(self):
        """Verify principal component shapes and output projections dynamically."""
        detector = PCADetector(n_components=5)
        detector.fit(self.X_sub)

        self.assertIsNotNone(detector.mean, "Mean vector was not set.")
        self.assertEqual(
            detector.mean.shape,
            (29,),
            "Mean array shape mismatch.",
        )
        self.assertEqual(
            detector.components.shape,
            (5, 29),
            "Components matrix shape mismatch.",
        )

        X_proj = detector.transform(self.X_sub)
        self.assertEqual(
            X_proj.shape,
            (len(self.X_sub), 5),
            "Transformed projections shape mismatch.",
        )

    def test_reconstruction_error_shape(self):
        """Ensure sample-wise reconstruction error returns correct array length and non-negativity."""
        detector = PCADetector(n_components=10).fit(self.X_sub)
        errors = detector.compute_reconstruction_error(self.X_sub)

        self.assertEqual(
            errors.shape,
            (len(self.X_sub),),
            "Reconstruction error output must be 1D with length N.",
        )
        self.assertTrue(
            np.all(errors >= -1e-12),
            "Reconstruction errors cannot be negative.",
        )

    def test_reconstruct_shape_matches_input(self):
        """Verify that high-dimensional reconstruction returns shape (N, n_features)."""
        detector = PCADetector(n_components=7).fit(self.X_sub)
        X_rec = detector.reconstruct(self.X_sub)

        self.assertEqual(
            X_rec.shape,
            self.X_sub.shape,
            "Reconstructed array shape must match original input array shape.",
        )

    def test_mean_centering_property(self):
        """Verify that low-dimensional projections of training data have near-zero feature means."""
        detector = PCADetector(n_components=4).fit(self.X_sub)
        X_proj = detector.transform(self.X_sub)
        proj_means = np.mean(X_proj, axis=0)

        np.testing.assert_allclose(
            proj_means,
            np.zeros(4),
            atol=1e-5,
            err_msg="Mean of projected training features should be zero.",
        )

    def test_zero_variance_feature_handling(self):
        """Ensure fit and transform do not raise errors or NaN when a zero-variance column exists."""
        X_zero_var = self.X_sub.copy()
        X_zero_var[:, 0] = 5.0  # Constant column

        detector = PCADetector(n_components=3)
        try:
            detector.fit(X_zero_var)
            X_proj = detector.transform(X_zero_var)
        except Exception as e:
            self.fail(f"PCA failed on data with a zero-variance column: {e}")

        self.assertFalse(
            np.isnan(X_proj).any(),
            "Transformed output contains NaN values.",
        )


if __name__ == "__main__":
    unittest.main()