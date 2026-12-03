import pickle
import numpy as np


class KNN:
  

    METRICS = ("euclidean", "manhattan", "minkowski")
    WEIGHTS = ("uniform", "distance")

    def __init__(self, k=5, metric="euclidean", p=2, weights="uniform", distance_power=1.0,
                 max_batch_bytes=64_000_000):
        if metric not in self.METRICS:
            raise ValueError(f"metric harus salah satu dari {self.METRICS}")
        if weights not in self.WEIGHTS:
            raise ValueError(f"weights harus salah satu dari {self.WEIGHTS}")
        self.k = k
        self.metric = metric
        self.p = p
        self.weights = weights
        self.distance_power = distance_power  # bobot tetangga = 1 / jarak^distance_power
        self.max_batch_bytes = max_batch_bytes  # batas memori matriks selisih per batch

        self.X_train_ = None
        self._train_sq_ = None  # ||x||^2 tiap data latih (cache untuk euclidean)
        self.y_train_ = None   # label hasil encoding 0..n_kelas-1
        self.classes_ = None
        self.feature_names_ = None

    # utilitas
    def _to_array(self, X):
        if hasattr(X, "columns"):
            X = X.to_numpy()
        return np.asarray(X, dtype=float)

    def _pairwise_distance(self, Q):
        #Jarak antara batch query Q (b, d) dan seluruh data latih (n, d) -> (b, n)."""
        X = self.X_train_
        if self.metric == "euclidean" or (self.metric == "minkowski" and self.p == 2):
            # ||q - x||^2 = ||q||^2 + ||x||^2 - 2 q.x  (lebih cepat daripada broadcast selisih)
            sq = (Q**2).sum(axis=1)[:, None] + self._train_sq_[None, :] - 2.0 * Q @ X.T
            return np.sqrt(np.clip(sq, 0.0, None))
        diff = np.abs(Q[:, None, :] - X[None, :, :])  # (b, n, d)
        if self.metric == "manhattan" or (self.metric == "minkowski" and self.p == 1):
            return diff.sum(axis=2)
        return (diff**self.p).sum(axis=2) ** (1.0 / self.p)

    def _batch_size(self):
        n, d = self.X_train_.shape
        if self.metric == "euclidean" or (self.metric == "minkowski" and self.p == 2):
            per_row = n * 8 * 2          # matriks (b, n) beberapa kali
        else:
            per_row = n * d * 8          # matriks selisih (b, n, d)
        return max(1, int(self.max_batch_bytes // per_row))

    #  training
    def fit(self, X, y):
        if hasattr(X, "columns"):
            self.feature_names_ = list(X.columns)
        self.X_train_ = self._to_array(X)
        y = np.asarray(y)
        self.classes_, self.y_train_ = np.unique(y, return_inverse=True)
        if self.k > len(self.X_train_):
            raise ValueError("k tidak boleh lebih besar dari jumlah data latih")
        self._train_sq_ = (self.X_train_**2).sum(axis=1)
        return self

    #  prediksi
    def kneighbors(self, X, k=None):
       
        if self.X_train_ is None:
            raise RuntimeError("Panggil fit() terlebih dahulu.")
        k = self.k if k is None else k
        Q = self._to_array(X)
        bs = self._batch_size()
        all_dist = np.empty((len(Q), k))
        all_idx = np.empty((len(Q), k), dtype=int)
        for s in range(0, len(Q), bs):
            D = self._pairwise_distance(Q[s:s + bs])
            # argsort stabil: jika jarak sama, data latih dengan indeks lebih kecil didahulukan
            idx = np.argsort(D, axis=1, kind="stable")[:, :k]
            all_idx[s:s + bs] = idx
            all_dist[s:s + bs] = np.take_along_axis(D, idx, axis=1)
        return all_dist, all_idx

    def _neighbor_weights(self, dist):
        if self.weights == "uniform":
            return np.ones_like(dist)
        # Bobot 1/jarak^g, dihitung relatif terhadap tetangga terdekat (dist terurut naik)
        # agar tidak overflow untuk g besar; hasil setelah normalisasi sama.
        # Jika ada tetangga dengan jarak 0, hanya tetangga itu yang dipakai
        # (bobot 1), sama seperti scikit-learn.
        with np.errstate(divide="ignore", invalid="ignore"):
            w = (dist[:, :1] / dist) ** self.distance_power
        zero = dist == 0
        rows = zero.any(axis=1)
        w[rows] = zero[rows].astype(float)
        return w

    def predict_proba(self, X):
        return self.proba_from_neighbors(*self.kneighbors(X))

    def proba_from_neighbors(self, dist, idx):
        # voting (berbobot) dari tetangga yang sudah dihitung -> probabilitas tiap kelas."""
        w = self._neighbor_weights(dist)
        labels = self.y_train_[idx]                       # (m, k)
        n_classes = len(self.classes_)
        proba = np.zeros((len(labels), n_classes))
        for c in range(n_classes):
            proba[:, c] = (w * (labels == c)).sum(axis=1)
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X):
        # Jika seri, argmax memilih kelas dengan indeks terkecil (sama seperti scikit-learn)
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    # save/load
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)
