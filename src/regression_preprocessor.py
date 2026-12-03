import numpy as np

from src.encoders import OneHotEncoder
from src.preprocessor import Preprocessor


class RegressionPreprocessor(Preprocessor):
    """Preprocessor untuk dataset regresi rating pemain (prediksi_bola).

    Memakai ulang seluruh pipeline Preprocessor (imputasi median + indikator
    missing, log1p, seleksi fitur, standarisasi, PCA) dan hanya mengganti dua hal:
      1. kolom kategorikal di-one-hot encode sebelum dibersihkan, dan
      2. split train-validasi acak biasa, karena target kontinu tidak bisa
         di-stratify per kelas.
    """

    DEFAULT_CATEGORICAL = ("posisi_utama", "kaki_dominan", "tipe_badan")

    def __init__(self, categorical_cols=DEFAULT_CATEGORICAL,
                 data_dir="data/prediksi_bola", drop_first=True, **kwargs):
        super().__init__(data_dir=data_dir, **kwargs)
        # drop_first menghindari dummy trap: kolom one-hot satu fitur selalu berjumlah 1,
        # sehingga kolinear sempurna dengan intercept dan membuat OLS tidak well-posed.
        self.drop_first = drop_first
        self.sentinel_cols = []  # dataset ini tidak memakai -1 sebagai penanda kosong
        self.categorical_cols = list(categorical_cols)
        self.encoder_ = None

    def split(self, df):
        """Train-validation split acak (reproducible lewat random_state)."""
        rng = np.random.default_rng(self.random_state)
        n_val = int(round(len(df) * self.val_size))
        val_mask = np.zeros(len(df), dtype=bool)
        val_mask[rng.permutation(len(df))[:n_val]] = True

        y = df[self.target_col].to_numpy()
        X = df.drop(columns=[self.target_col])
        return (
            X[~val_mask].reset_index(drop=True),
            X[val_mask].reset_index(drop=True),
            y[~val_mask],
            y[val_mask],
        )

    def fit(self, X):
        self.encoder_ = OneHotEncoder(self.categorical_cols, drop_first=self.drop_first).fit(X)
        return super().fit(X)

    def _clean(self, df):
        if self.encoder_ is not None:
            df = self.encoder_.transform(df)
        return super()._clean(df)
