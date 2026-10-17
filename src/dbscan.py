import math

def euclidean_distance(point_a, point_b):
    pass
    return

class DBSCAN:
    def __init__(self, eps=0.5, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples
        self.labels_ = []
        self.core_sample_indices_ = []

    def _region_query(self, data, point_idx):
        """Find all points within eps-neighborhood of data[point_idx]."""
        target = data[point_idx]
        pass
        return 

    def fit(self, data):
        if not data:
            raise ValueError("Data cannot be empty.")

        num_samples = len(data)
        # Labeling nomenclature
        # UNVISITED = -2, NOISE = -1, Cluster IDs >= 0
        # Give an initial label
        self.labels_ = [None] * num_samples
        self.core_sample_indices_ = []
        
        # Precompute neighborhoods - for each point
        neighborhoods = [None]
        
        # Identify all core points upfront 
        # if a point has more min_samples of neighbours, it is a core point 
        for i in range(num_samples):
            pass 

        cluster_id = 0

        # loop over all points in data
        for i in range(num_samples):
            # point is already visited, continue
            if self.labels_[i] != -2:
                # Already processed
                pass 

            # otherwise, check no of samples in neighborhood 
            N = neighborhoods[i]

            # mark as noise if no of points less than min samples
            if len(N) < self.min_samples:
                pass 
            # otherwise, assign a cluster ID to the point 
            else:
                # Expand cluster from core point i
                self.labels_[i] = cluster_id
                
                # creates queue excluding the root core point itself
                seeds = None
                seed_set = set(seeds)

                idx = 0
                while idx < len(seeds):
                    curr_p = seeds[idx]
                    idx += 1

                    # Change NOISE to Border point
                    if self.labels_[curr_p] == -1:
                        pass

                    # if point already has label, continue
                    if self.labels_[curr_p] != -2:
                        pass 

                    self.labels_[curr_p] = None
                    
                    # If curr_p is also a core point, expand seeds
                    # by using neighborhood of curr_p
                    curr_N = None
                    if len(curr_N) >= self.min_samples:
                        for nbr in curr_N:
                            pass

                # increment cluster ID
                pass 

        return self

    def fit_predict(self, data):
        self.fit(data)
        return self.labels_