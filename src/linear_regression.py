import numpy as np

from src.penalties import NoPenalty
from src.persistence import Persistable


class LinearRegression(Persistable):
    """Regresi linear from scratch (NumPy).

    Dilatih dengan gradient descent: batch (batch_size=None) atau mini-batch.
    Regularisasi diberikan lewat objek Penalty (NoPenalty, L1, L2, ...).
    Normal equation tersedia sebagai pembanding untuk penalti yang punya solusi
    tertutup (NoPenalty dan L2).

    Fitur diharapkan sudah distandarisasi (Preprocessor melakukannya). Intercept
    disimpan terpisah dari koefisien sehingga tidak ikut diregularisasi.
    """

    def __init__(self, penalty=None, lr=None, epochs=2000, batch_size=None,
                 tol=1e-10, shuffle=True, random_state=42):
        self.penalty = penalty if penalty is not None else NoPenalty()
        self.lr = lr                  # None -> dipilih otomatis (1 / konstanta Lipschitz)
        self.epochs = epochs
        self.batch_size = batch_size  # None -> batch gradient descent
        self.tol = tol
        self.shuffle = shuffle
        self.random_state = random_state

        self.coef_ = None
        self.intercept_ = 0.0
        self.loss_history_ = []
        self.n_iter_ = 0
        self.feature_names_ = None

    # ------------------------------------------------------------- utilitas
    def _to_array(self, X):
        if hasattr(X, "columns"):
            X = X.to_numpy()
        return np.asarray(X, dtype=float)

    def _loss(self, X, y, w, b):
        r = X @ w + b - y
        return 0.5 * float(np.mean(r ** 2)) + self.penalty.value(w)

    def _auto_lr(self, X):
        # Learning rate aman = 1 / L, L = nilai eigen terbesar Hessian loss data.
        A = np.c_[X, np.ones(len(X))]
        lam = np.linalg.eigvalsh(A.T @ A / len(X))[-1]
        return 1.0 / (lam + self.penalty.lipschitz())

    # ------------------------------------------------------ gradient descent
    def fit(self, X, y):
        if hasattr(X, "columns"):
            self.feature_names_ = list(X.columns)
        X = self._to_array(X)
        y = np.asarray(y, dtype=float).ravel()
        n, d = X.shape
        rng = np.random.default_rng(self.random_state)

        lr = self.lr if self.lr is not None else self._auto_lr(X)
        bs = n if self.batch_size is None else min(self.batch_size, n)

        w = np.zeros(d)
        b = float(y.mean())  # titik awal: prediksi rata-rata (optimum b saat w = 0)
        prev = self._loss(X, y, w, b)
        history = [prev]

        for epoch in range(self.epochs):
            order = rng.permutation(n) if (self.shuffle and bs < n) else np.arange(n)
            for s in range(0, n, bs):
                idx = order[s:s + bs]
                r = X[idx] @ w + b - y[idx]
                grad_w = X[idx].T @ r / len(idx) + self.penalty.grad(w)
                grad_b = r.mean()
                w = w - lr * grad_w
                b = b - lr * grad_b
                w = self.penalty.prox(w, lr)

            cur = self._loss(X, y, w, b)
            if not np.isfinite(cur):
                raise FloatingPointError("Loss tidak terhingga: learning rate terlalu besar.")
            history.append(cur)
            self.n_iter_ = epoch + 1
            if abs(prev - cur) <= self.tol * max(1.0, abs(prev)):
                break
            prev = cur

        self.coef_, self.intercept_, self.loss_history_ = w, b, history
        return self

    # --------------------------------------------------------- normal equation
    def fit_normal_equation(self, X, y):
        """Solusi tertutup (pembanding). Hanya untuk NoPenalty dan L2."""
        ridge = self.penalty.ridge_strength()
        if ridge is None:
            raise ValueError(f"{type(self.penalty).__name__} tidak punya solusi tertutup; gunakan fit().")
        if hasattr(X, "columns"):
            self.feature_names_ = list(X.columns)
        X = self._to_array(X)
        y = np.asarray(y, dtype=float).ravel()
        n, d = X.shape

        x_mean, y_mean = X.mean(axis=0), y.mean()
        Xc, yc = X - x_mean, y - y_mean
        A = Xc.T @ Xc / n + ridge * np.eye(d)
        # lstsq memberi solusi norma minimum bila A singular (mis. kolom dummy kolinear)
        w = np.linalg.lstsq(A, Xc.T @ yc / n, rcond=None)[0]

        self.coef_, self.intercept_ = w, float(y_mean - x_mean @ w)
        self.loss_history_ = [self._loss(X, y, self.coef_, self.intercept_)]
        self.n_iter_ = 0
        return self

    # --------------------------------------------------------------- prediksi
    def predict(self, X):
        if self.coef_ is None:
            raise RuntimeError("Panggil fit() terlebih dahulu.")
        return self._to_array(X) @ self.coef_ + self.intercept_
