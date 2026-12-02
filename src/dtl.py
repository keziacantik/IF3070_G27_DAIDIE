import pickle
import numpy as np


class Node:
    __slots__ = ("feature", "threshold", "is_cat", "left", "right",
                 "missing_left", "proba", "n_samples", "impurity", "gain")

    def __init__(self):
        self.feature = None       
        self.threshold = None     
        self.is_cat = False
        self.left = None
        self.right = None
        self.missing_left = True  
        self.proba = None         
        self.n_samples = 0
        self.impurity = 0.0
        self.gain = 0.0           

    @property
    def is_leaf(self):
        return self.feature is None


class DecisionTreeCART:
    def __init__(self, max_depth=10, min_samples_split=10, min_samples_leaf=5,
                 min_gain=1e-7, max_thresholds=64, categorical_features=None,
                 random_state=42):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_gain = min_gain
        self.max_thresholds = max_thresholds
        self.categorical_features = set(categorical_features or [])
        self.random_state = random_state

        self.root = None
        self.classes_ = None
        self.n_features_ = None
        self.feature_names_ = None
        self.feature_importances_ = None

    # ----------------------------------------------------------- utilitas
    @staticmethod
    def _gini_from_counts(counts):
        """counts: array (..., n_kelas). Mengembalikan Gini untuk setiap baris."""
        total = counts.sum(axis=-1, keepdims=True)
        p = np.divide(counts, total, out=np.zeros_like(counts, dtype=float), where=total > 0)
        return 1.0 - np.sum(p**2, axis=-1)

    def _to_array(self, X):
        if hasattr(X, "columns"):
            self.feature_names_ = list(X.columns) if self.feature_names_ is None else self.feature_names_
            X = X.to_numpy()
        return np.asarray(X, dtype=object if self.categorical_features else float)

    # ------------------------------------------------------------- training
    def fit(self, X, y):
        X = self._to_array(X)
        y = np.asarray(y)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        self.n_features_ = X.shape[1]
        self.feature_importances_ = np.zeros(self.n_features_)
        self.root = self._build(X, y_enc, depth=0)
        total = self.feature_importances_.sum()
        if total > 0:
            self.feature_importances_ /= total
        return self

    def _build(self, X, y, depth):
        n_classes = len(self.classes_)
        counts = np.bincount(y, minlength=n_classes).astype(float)

        node = Node()
        node.n_samples = len(y)
        node.proba = counts / counts.sum()
        node.impurity = float(self._gini_from_counts(counts))

        # Kriteria berhenti
        if (depth >= self.max_depth or len(y) < self.min_samples_split
                or node.impurity == 0.0):
            return node

        best = self._best_split(X, y, counts, node.impurity)
        if best is None:
            return node

        feat, thr, is_cat, gain, left_mask_known, nan_mask = best

        # Data null ikut ke cabang yang lebih besar
        n_left = left_mask_known.sum()
        n_right = (~left_mask_known & ~nan_mask).sum()
        missing_left = n_left >= n_right
        left_mask = left_mask_known | (nan_mask & missing_left)
        right_mask = ~left_mask

        if left_mask.sum() < self.min_samples_leaf or right_mask.sum() < self.min_samples_leaf:
            return node

        node.feature, node.threshold, node.is_cat = feat, thr, is_cat
        node.missing_left = bool(missing_left)
        node.gain = gain
        self.feature_importances_[feat] += gain * len(y)

        node.left = self._build(X[left_mask], y[left_mask], depth + 1)
        node.right = self._build(X[right_mask], y[right_mask], depth + 1)
        return node

    def _best_split(self, X, y, parent_counts, parent_gini):
        n_classes = len(self.classes_)
        n = len(y)
        best_gain, best = self.min_gain, None

        for f in range(self.n_features_):
            col = X[:, f]
            is_cat = f in self.categorical_features
            nan_mask = self._isnan(col)
            known = ~nan_mask
            n_known = known.sum()
            if n_known < 2 * self.min_samples_leaf:
                continue
            
            frac_known = n_known / n
            y_k = y[known]
            col_k = col[known]
            known_counts = np.bincount(y_k, minlength=n_classes).astype(float)
            gini_known = float(self._gini_from_counts(known_counts))

            if is_cat:
                for cat in np.unique(col_k):
                    left = col_k == cat
                    lc = np.bincount(y_k[left], minlength=n_classes).astype(float)
                    rc = known_counts - lc
                    nl, nr = lc.sum(), rc.sum()
                    if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                        continue
                    child = (nl * self._gini_from_counts(lc) + nr * self._gini_from_counts(rc)) / n_known
                    gain = frac_known * (gini_known - child)
                    if gain > best_gain:
                        lm = np.zeros(n, dtype=bool)
                        lm[np.where(known)[0][left]] = True
                        best_gain, best = gain, (f, cat, True, gain, lm, nan_mask)
                continue

            # Numerik: urutkan, hitung jumlah kelas kumulatif -> Gini semua threshold sekaligus
            col_k = col_k.astype(float)
            order = np.argsort(col_k, kind="mergesort")
            xs, ys = col_k[order], y_k[order]
            onehot = np.zeros((len(ys), n_classes))
            onehot[np.arange(len(ys)), ys] = 1
            cum = np.cumsum(onehot, axis=0)                 # jumlah kelas di kiri untuk split setelah i
            valid = np.where(xs[:-1] != xs[1:])[0]          # hanya di antara nilai yang berbeda
            valid = valid[(valid + 1 >= self.min_samples_leaf) & (n_known - valid - 1 >= self.min_samples_leaf)]
            if len(valid) == 0:
                continue
            if len(valid) > self.max_thresholds:
                pick = np.linspace(0, len(valid) - 1, self.max_thresholds).astype(int)
                valid = valid[pick]

            lc = cum[valid]
            rc = known_counts - lc
            nl = lc.sum(axis=1)
            nr = rc.sum(axis=1)
            child = (nl * self._gini_from_counts(lc) + nr * self._gini_from_counts(rc)) / n_known
            gains = frac_known * (gini_known - child)
            i = int(np.argmax(gains))
            if gains[i] > best_gain:
                thr = (xs[valid[i]] + xs[valid[i] + 1]) / 2.0
                lm = np.zeros(n, dtype=bool)
                lm[known] = col_k <= thr
                best_gain, best = float(gains[i]), (f, thr, False, float(gains[i]), lm, nan_mask)

        return best

    @staticmethod
    def _isnan(col):
        if col.dtype == object:
            return np.array([v is None or (isinstance(v, float) and np.isnan(v)) for v in col])
        return np.isnan(col)

    # ------------------------------------------------------------ prediksi
    def _goes_left(self, node, x):
        v = x[node.feature]
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return node.missing_left
        if node.is_cat:
            return v == node.threshold
        return float(v) <= node.threshold

    def predict_proba(self, X):
        X = X.to_numpy() if hasattr(X, "columns") else np.asarray(X)
        out = np.empty((len(X), len(self.classes_)))
        for i, x in enumerate(X):
            node = self.root
            while not node.is_leaf:
                node = node.left if self._goes_left(node, x) else node.right
            out[i] = node.proba
        return out

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    # ------------------------------------------------------------ info tree
    def get_depth(self, node=None):
        node = node or self.root
        if node.is_leaf:
            return 0
        return 1 + max(self.get_depth(node.left), self.get_depth(node.right))

    def get_n_leaves(self, node=None):
        node = node or self.root
        if node.is_leaf:
            return 1
        return self.get_n_leaves(node.left) + self.get_n_leaves(node.right)

    def print_tree(self, node=None, depth=0, max_depth=3):
        """Menampilkan tree dalam bentuk teks (sampai max_depth)."""
        node = node or self.root
        pad = "  " * depth
        if node.is_leaf or depth >= max_depth:
            pred = self.classes_[np.argmax(node.proba)]
            print(f"{pad}-> kelas {pred} (n={node.n_samples}, gini={node.impurity:.3f})")
            return
        name = self.feature_names_[node.feature] if self.feature_names_ else f"x[{node.feature}]"
        op = "==" if node.is_cat else "<="
        thr = node.threshold if node.is_cat else f"{node.threshold:.4f}"
        print(f"{pad}[{name} {op} {thr}] (n={node.n_samples}, gini={node.impurity:.3f})")
        self.print_tree(node.left, depth + 1, max_depth)
        self.print_tree(node.right, depth + 1, max_depth)

    # ------------------------------------------------------------ save/load
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)