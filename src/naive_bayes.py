import pickle
import numpy as np


class _BaseNaiveBayes:


    def __init__(self):
        self.classes_ = None
        self.class_log_prior_ = None
        self.feature_names_ = None

    def _to_array(self, X):
        if hasattr(X, "columns"):
            X = X.to_numpy()
        return np.asarray(X, dtype=float)

    def fit(self, X, y):
        if hasattr(X, "columns"):
            self.feature_names_ = list(X.columns)
        X = self._to_array(X)
        y = np.asarray(y)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        counts = np.bincount(y_enc, minlength=len(self.classes_)).astype(float)
        self.class_log_prior_ = np.log(counts / counts.sum())
        self._fit_likelihood(X, y_enc)
        return self

    def _fit_likelihood(self, X, y_enc):
        raise NotImplementedError

    def _joint_log_likelihood(self, X):
        #log P(c) + Σ_j log P(x_j | c) untuk setiap kelas -> (m, n_kelas)."""
        raise NotImplementedError

    def predict_log_proba(self, X):
        jll = self._joint_log_likelihood(self._to_array(X))
        # log-sum-exp: log Σ_c exp(jll_c) dihitung stabil dengan mengurangi nilai maksimum
        m = jll.max(axis=1, keepdims=True)
        log_norm = m + np.log(np.exp(jll - m).sum(axis=1, keepdims=True))
        return jll - log_norm

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        jll = self._joint_log_likelihood(self._to_array(X))
        return self.classes_[np.argmax(jll, axis=1)]

    # save/load
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)

    # helper
    @staticmethod
    def _gaussian_log_pdf(X, mean, var):
        #Σ_j log N(x_j; mean_cj, var_cj) untuk setiap kelas. X: (m, d), mean/var: (C, d)."""
        out = np.empty((len(X), len(mean)))
        for c in range(len(mean)):
            out[:, c] = -0.5 * np.sum(np.log(2.0 * np.pi * var[c])) \
                        - 0.5 * np.sum((X - mean[c]) ** 2 / var[c], axis=1)
        return out


class GaussianNaiveBayes(_BaseNaiveBayes):

    def __init__(self, var_smoothing=1e-9):
        super().__init__()
        self.var_smoothing = var_smoothing
        self.theta_ = None   # mean per kelas  (C, d)
        self.var_ = None     # variansi per kelas (C, d)
        self.epsilon_ = None

    def _fit_likelihood(self, X, y_enc):
        n_classes = len(self.classes_)
        self.epsilon_ = self.var_smoothing * np.var(X, axis=0).max()
        self.theta_ = np.array([X[y_enc == c].mean(axis=0) for c in range(n_classes)])
        self.var_ = np.array([X[y_enc == c].var(axis=0) for c in range(n_classes)]) + self.epsilon_

    def _joint_log_likelihood(self, X):
        return self.class_log_prior_ + self._gaussian_log_pdf(X, self.theta_, self.var_)


class DiscretizedNaiveBayes(_BaseNaiveBayes):
   

    def __init__(self, n_bins=10, alpha=1.0):
        super().__init__()
        self.n_bins = n_bins
        self.alpha = alpha
        self.bin_edges_ = None       # list batas bin interior tiap fitur
        self.n_categories_ = None    # K_j
        self.feature_log_prob_ = None  # (C, d, K_max), entri di luar K_j tidak dipakai

    def discretize(self, X):
        #Mengubah X menjadi kode bin 0..K_j-1 memakai batas dari data latih."""
        X = self._to_array(X)
        return np.column_stack([
            np.searchsorted(self.bin_edges_[j], X[:, j], side="right") for j in range(X.shape[1])
        ])

    def _fit_likelihood(self, X, y_enc):
        n_classes, d = len(self.classes_), X.shape[1]
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.bin_edges_ = [np.unique(np.quantile(X[:, j], qs)) for j in range(d)]
        self.n_categories_ = np.array([len(e) + 1 for e in self.bin_edges_])
        codes = self.discretize(X)

        k_max = self.n_categories_.max()
        self.feature_log_prob_ = np.zeros((n_classes, d, k_max))
        for c in range(n_classes):
            Xc = codes[y_enc == c]
            for j in range(d):
                K = self.n_categories_[j]
                cnt = np.bincount(Xc[:, j], minlength=K)[:K] + self.alpha
                self.feature_log_prob_[c, j, :K] = np.log(cnt / cnt.sum())

    def mutual_information(self):
        # I(X_j; C) per fitur, dihitung dari parameter model yang sudah di-fit:
        # sum_c sum_b P(c) P(b|c) log(P(b|c) / P(b)), dengan P(b) = sum_c P(c) P(b|c).
        # Dipakai untuk menggambar graf hubungan fitur dan kelas.
        prior = np.exp(self.class_log_prior_)
        mi = np.empty(len(self.n_categories_))
        for j, K in enumerate(self.n_categories_):
            cond = np.exp(self.feature_log_prob_[:, j, :K])        # P(bin | kelas), (C, K)
            joint = prior[:, None] * cond
            mi[j] = float((joint * np.log(cond / joint.sum(axis=0))).sum())
        return mi

    def _joint_log_likelihood(self, X):
        codes = self.discretize(X)                                  # (m, d)
        # feature_log_prob_[c, j, codes[i, j]] -> (C, m, d), lalu dijumlah atas fitur
        lp = self.feature_log_prob_[:, np.arange(codes.shape[1]), codes]
        return self.class_log_prior_ + lp.sum(axis=2).T
