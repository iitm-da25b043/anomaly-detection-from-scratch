import random
import math


def euclidean_distance(point_a, point_b):
    # Compute euclidean distance between two points
    return math.sqrt(None)


class KMeans:
    def __init__(self, k=10, max_iter=100, tol=1e-4, seed=42):
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed
        self.centroids = []
        self.labels_ = []

    def fit(self, data):
        if not data:
            raise ValueError("Data cannot be empty.")
        
        random.seed(self.seed)
        num_samples = len(data)
        num_features = len(data[0])

        # if set clusters more than no of observations, raise error 
        # if :
        #    raise ValueError("k cannot be greater than the number of samples.")

        # Step 1: Initialize initial centroids randomly
        initial_indices = random.sample(range(None), None)
        self.centroids = [list(data[None]) for i in initial_indices]

        for iteration in range(self.max_iter):
            clusters = [[] for _ in range(None)]
            new_labels = []

            # Step 2: Assign each sample to the nearest centroid
            for point in data:
                distances = None
                closest_idx = None
                pass

            # Step 3: Recalculate centroids
            new_centroids = []
            for i in range(self.k):
                # if points are present in a cluster, get size and set mean value as centroid
                if clusters[i]:
                    pass
                # if no points are found in cluster, pick a random point to reinitialize 
                else:
                    # Fix empty cluster collapse: reinitialize to a random data point
                    pass

            # Check for convergence (centroid movement < tolerance)
            centroid_shift = sum(
                euclidean_distance(None, None)
                for i in range(self.k)
            )

            pass 

            if centroid_shift < self.tol:
                pass

        # Ensure labels_ is populated upon completion
        self.labels_ = self.predict(data)
        return self

    def predict(self, data):
        # predict label for each point, based on closest centroid 
        predictions = []
        for point in data:
            pass
        return predictions

    def compute_inertia(self, data):
        # inertia is sum of squared distances between each point and its assigned cluster
        inertia = 0.0
        preds = None
        for point, label in zip(data, preds):
            pass
        return inertia