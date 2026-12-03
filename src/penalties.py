import numpy as np


class Penalty:
    """Antarmuka regularisasi untuk LinearRegression.

    Fungsi objektif yang diminimalkan:
        J(w, b) = 1/(2n) * sum((X w + b - y)^2) + value(w)

    Intercept b tidak pernah diregularisasi: penalti hanya menerima w.
    Regularisasi baru cukup dibuat sebagai subkelas, tanpa mengubah LinearRegression.

    Setiap penalti mengisi tiga hal:
      - grad(w)           gradien bagian halus (smooth) dari penalti
      - prox(w, step)     langkah proximal untuk bagian tidak halus (L1)
      - lipschitz()       kehalusan bagian halus, untuk memilih learning rate otomatis
    ridge_strength() dipakai normal equation: None berarti tidak punya solusi tertutup.
    """

    def value(self, w):
        raise NotImplementedError

    def grad(self, w):
        return np.zeros_like(w)

    def prox(self, w, step):
        return w

    def lipschitz(self):
        return 0.0

    def ridge_strength(self):
        return None


class NoPenalty(Penalty):
    """Tanpa regularisasi (regresi linear biasa)."""

    def value(self, w):
        return 0.0

    def ridge_strength(self):
        return 0.0


class L2(Penalty):
    """Ridge: value(w) = alpha/2 * ||w||^2.

    Setara dengan sklearn Ridge(alpha = alpha_ini * n_sampel), karena loss data
    di sini dirata-ratakan dengan 1/n.
    """

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def value(self, w):
        return 0.5 * self.alpha * float(np.dot(w, w))

    def grad(self, w):
        return self.alpha * w

    def lipschitz(self):
        return self.alpha

    def ridge_strength(self):
        return self.alpha


class L1(Penalty):
    """Lasso: value(w) = alpha * ||w||_1, setara dengan sklearn Lasso(alpha).

    Tidak terdiferensialkan di 0, jadi dipakai langkah proximal (soft-thresholding)
    agar koefisien bisa tepat bernilai 0, bukan sekadar mendekati 0.
    """

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def value(self, w):
        return self.alpha * float(np.abs(w).sum())

    def prox(self, w, step):
        return np.sign(w) * np.maximum(np.abs(w) - step * self.alpha, 0.0)
