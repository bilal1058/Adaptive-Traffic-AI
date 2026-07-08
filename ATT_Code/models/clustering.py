import pickle
import os
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
import numpy as np

class ClusteringModel:
    def __init__(self, method='kmeans', n_clusters=3):
        self.method = method
        self.n_clusters = n_clusters
        self.is_fitted = False
        if method == 'kmeans':
            self.model = KMeans(n_clusters=n_clusters, n_init=10)
        else:
            self.model = DBSCAN()

    def fit(self, X):
        if len(X) < self.n_clusters and self.method == 'kmeans':
            return # Not enough data
        self.model.fit(X)
        self.is_fitted = True
        
        # Build cluster map to consistently order clusters: 0: Light, 1: Medium, 2: Heavy
        if self.method == 'kmeans':
            centers = self.model.cluster_centers_
            volumes = centers[:, 4]
            sorted_indices = np.argsort(volumes)
            self.cluster_map = {old: new for new, old in enumerate(sorted_indices)}

    def predict(self, X):
        if not self.is_fitted:
            return np.zeros(len(X))
        if self.method == 'kmeans':
            raw_labels = self.model.predict(X)
            # Map raw cluster indices to consistently ordered indices
            cmap = getattr(self, 'cluster_map', None)
            if cmap is not None:
                return np.array([cmap.get(l, l) for l in raw_labels])
            return raw_labels
        else:
            return getattr(self.model, 'labels_', np.array([-1] * len(X)))

    def evaluate(self, X):
        if not self.is_fitted or len(np.unique(getattr(self.model, 'labels_', []))) < 2:
            return 0
        labels = self.predict(X) if self.method == 'kmeans' else self.model.labels_
        if len(np.unique(labels)) < 2:
            return 0
        return silhouette_score(X, labels)

    def get_cluster_centers(self):
        if self.method == 'kmeans' and self.is_fitted:
            return self.model.cluster_centers_
        return None

    def save_model(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'is_fitted': self.is_fitted,
                'method': self.method,
                'cluster_map': getattr(self, 'cluster_map', None)
            }, f)

    def load_model(self, filepath):
        if os.path.exists(filepath):
            try:
                with open(filepath, 'rb') as f:
                    data = pickle.load(f)
                    if isinstance(data, dict) and 'model' in data:
                        model = data['model']
                        # Verify feature count to prevent shape mismatch crash on outdated models
                        if hasattr(model, "n_features_in_") and model.n_features_in_ != 6:
                            return False
                        self.model = model
                        self.is_fitted = data['is_fitted']
                        self.method = data.get('method', 'kmeans')
                        self.cluster_map = data.get('cluster_map', None)
                        
                        # Reconstruct cluster_map if missing from older saved file
                        if self.is_fitted and self.method == 'kmeans' and self.cluster_map is None:
                            try:
                                centers = self.model.cluster_centers_
                                volumes = centers[:, 4]
                                sorted_indices = np.argsort(volumes)
                                self.cluster_map = {old: new for new, old in enumerate(sorted_indices)}
                            except Exception:
                                pass
                        return True
            except Exception as e:
                print(f"Error loading Clustering model: {e}")
        return False
