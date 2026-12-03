import copy

import numpy as np

from src.persistence import Persistable


class SegmentedRegression(Persistable):
    """Satu model regresi per segmen data (misalnya per posisi pemain).

    Model dasar (`base_model`) cukup punya fit(X, y) dan predict(X), jadi bisa
    LinearRegression buatan sendiri maupun model scikit-learn. Setiap segmen
    mendapat salinan model dasar yang dilatih hanya pada barisnya sendiri.

    Fitur distandarisasi ulang di dalam tiap segmen, dan fitur yang di segmen itu
    konstan atau merupakan kombinasi linear fitur lain dibuang (misalnya kolom
    one-hot yang kategorinya tidak pernah muncul di segmen tersebut). Ini membuat
    masalah least squares tiap segmen well-posed dan gradient descent konvergen
    jauh lebih cepat, tanpa mengubah prediksi solusi optimalnya.

    Baris dengan segmen kosong atau tidak dikenal diprediksi dengan nilai
    maksimum dari prediksi semua segmen (`fallback="max"`) atau rata-ratanya
    (`fallback="mean"`).
    """

    def __init__(self, base_model, group_map=None, fallback="max", min_samples=30):
        if fallback not in ("max", "mean"):
            raise ValueError("fallback harus 'max' atau 'mean'")
        self.base_model = base_model
        self.group_map = dict(group_map or {})
        self.fallback = fallback
        self.min_samples = min_samples
        self.segments_ = {}

    def _labels(self, groups):
        labels = []
        for g in groups:
            if g is None or (isinstance(g, float) and np.isnan(g)):
                labels.append(None)
            else:
                labels.append(self.group_map.get(g, g))
        return np.array(labels, dtype=object)

    def fit(self, X, y, groups):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        labels = self._labels(groups)

        self.segments_ = {}
        for seg in sorted({s for s in labels if s is not None}):
            mask = labels == seg
            if mask.sum() < self.min_samples:
                continue
            Xs = X[mask]
            mean, std = Xs.mean(axis=0), Xs.std(axis=0)
            keep = self._independent_columns(Xs, mean, std)
            model = copy.deepcopy(self.base_model)
            model.fit((Xs[:, keep] - mean[keep]) / std[keep], y[mask])
            self.segments_[seg] = (keep, mean[keep], std[keep], model)
        if not self.segments_:
            raise ValueError("Tidak ada segmen dengan sampel yang cukup.")
        return self

    @staticmethod
    def _independent_columns(Xs, mean, std, tol=1e-6):
        """Pilih kolom yang bebas linear (Gram-Schmidt), dengan intercept sebagai basis awal."""
        n = len(Xs)
        basis = [np.ones(n) / np.sqrt(n)]
        keep = np.zeros(Xs.shape[1], dtype=bool)
        for j in range(Xs.shape[1]):
            if std[j] <= 1e-12:
                continue
            v = (Xs[:, j] - mean[j]) / std[j]
            r = v - np.column_stack(basis) @ (np.column_stack(basis).T @ v)
            norm = np.linalg.norm(r)
            if norm > tol * np.sqrt(n):
                basis.append(r / norm)
                keep[j] = True
        return keep

    def predict_all(self, X):
        """Prediksi setiap model segmen untuk semua baris: matriks (n_baris, n_segmen)."""
        X = np.asarray(X, dtype=float)
        return np.column_stack([
            np.asarray(model.predict((X[:, keep] - mean) / std), dtype=float)
            for keep, mean, std, model in self.segments_.values()
        ])

    def predict(self, X, groups):
        labels = self._labels(groups)
        all_pred = self.predict_all(X)
        reduce = np.max if self.fallback == "max" else np.mean
        pred = reduce(all_pred, axis=1)
        for i, seg in enumerate(self.segments_):
            mask = labels == seg
            pred[mask] = all_pred[mask, i]
        return pred
