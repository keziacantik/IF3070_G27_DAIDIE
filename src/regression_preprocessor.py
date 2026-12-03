import numpy as np

from src.encoders import OneHotEncoder
from src.preprocessor import Preprocessor


class RegressionPreprocessor(Preprocessor):
    """Preprocessor untuk dataset regresi rating pemain (prediksi_bola).

    Memakai ulang seluruh pipeline Preprocessor (imputasi median + indikator
    missing, seleksi fitur, standarisasi, PCA) dan mengganti tiga hal:
      1. kolom kategorikal di-one-hot encode sebelum dibersihkan,
      2. log1p hanya untuk kolom uang yang dipilih (`log1p_cols`), bukan
         berdasarkan skewness, karena atribut skill (misalnya kiper_*) masuk
         ke rating secara linear dan rusak bila di-log, dan
      3. split train-validasi acak biasa, karena target kontinu tidak bisa
         di-stratify per kelas.

    Secara default filter korelasi dimatikan (corr_threshold=1.0): atribut yang
    saling berkorelasi tinggi (misalnya tekel_berdiri dan tekel_meluncur) tetap
    punya bobot sendiri-sendiri di rumus rating tiap posisi.
    """

    DEFAULT_CATEGORICAL = ("posisi_utama", "kaki_dominan", "tipe_badan")
    DEFAULT_LOG1P = ("nilai_pasar", "gaji", "klausul_pelepasan")

    def __init__(self, categorical_cols=DEFAULT_CATEGORICAL,
                 data_dir="data/prediksi_bola", drop_first=True,
                 log1p_cols=DEFAULT_LOG1P, **kwargs):
        kwargs.setdefault("log_skew_threshold", np.inf)  # log otomatis dimatikan
        kwargs.setdefault("corr_threshold", 1.0)
        super().__init__(data_dir=data_dir, **kwargs)
        # drop_first menghindari dummy trap: kolom one-hot satu fitur selalu berjumlah 1,
        # sehingga kolinear sempurna dengan intercept dan membuat OLS tidak well-posed.
        self.drop_first = drop_first
        self.sentinel_cols = []  # dataset ini tidak memakai -1 sebagai penanda kosong
        self.categorical_cols = list(categorical_cols)
        self.log1p_cols = list(log1p_cols)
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
        df = super()._clean(df)
        for c in self.log1p_cols:
            if c in df.columns:
                df[c] = np.log1p(df[c].clip(lower=0))  # NaN tetap NaN, lalu diimputasi
        return df
