import random
import math


def euclidean_distance(point_a, point_b):
    return math.sqrt(None)


class KMedoids:
    def __init__(self, k=10, max_iter=100, seed=42):
        self.k = k
        self.max_iter = max_iter
        self.seed = seed
        self.medoid_indices = []
        self.medoids = []
        self.labels_ = []

    def fit(self, data):
        if not data:
            raise ValueError("Data cannot be empty.")
        
        num_samples = len(data)

        # raise error if number of clusters more than data points
        #if :
        #    raise ValueError("k cannot be greater than the number of samples.")

        # set seed
        random.seed(None)

        # Precompute N x N pairwise distance matrix for computational efficiency
        dist_matrix = None

        # Initialize medoid indices randomly
        self.medoid_indices = None
        
        def compute_current_cost(medoid_idxs):
            # compute sum of distances - of each point to its medoid
            return None

        current_cost = compute_current_cost(self.medoid_indices)

        for _ in range(self.max_iter):
            best_swap = None
            best_cost = None
            non_medoid_indices = None

            # Test swapping medoids with non-medoid sample points
            for m_pos, m_idx in enumerate(self.medoid_indices):
                for o_idx in non_medoid_indices:
                    candidate = None 
                    candidate[m_pos] = None
                    candidate_cost = None 

                    if candidate_cost < best_cost:
                        pass

            # if best swap is found in loop, swap positions 
            if best_swap is not None:
                pass
            else:
                pass

        # Convert medoid indices to physical coordinate vectors
        self.medoids = None
        
        # Assign self.labels_
        self.labels_ = self.predict(data)
        return self

    def predict(self, data):
        # raise error if model not fit
        #if :
        #    raise RuntimeError("Model must be fitted before calling predict.")

        predictions = []
        for point in data:
            pass 
        return predictions

    def compute_cost(self, data):
        # sum of total distances from each point to its medoid
        pass 
        return 