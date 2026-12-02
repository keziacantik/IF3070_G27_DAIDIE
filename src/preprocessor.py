import pickle
import numpy as np
import pandas as pd


class Preprocessor:
    def __init__(
        self,
        data_dir="data",
        target_col="target",
        id_col="id",
        random_state=42,
        val_size=0.2,
        log_skew_threshold=1.0,   
        var_threshold=1e-8,       
        corr_threshold=0.95,      
        scale=True,               
        pca_components=None,      
    ):
        self.data_dir = data_dir
        self.target_col = target_col
        self.id_col = id_col
        self.random_state = random_state
        self.val_size = val_size
        self.log_skew_threshold = log_skew_threshold
        self.var_threshold = var_threshold
        self.corr_threshold = corr_threshold
        self.scale = scale
        self.pca_components = pca_components

        # Kolom yang memakai -1 sebagai penanda "tidak diketahui" (hasil EDA)
        self.sentinel_cols = ["durasi_registrasi_domain", "usia_domain"]

        # Diisi saat fit()
        self.fitted_ = False
        self.missing_cols_ = []
        self.medians_ = {}
        self.log_cols_ = []
        self.selected_cols_ = []
        self.means_ = None
        self.stds_ = None
        self.pca_mean_ = None
        self.pca_components_ = None
        self.pca_explained_ratio_ = None

    # ------------------------------------------------------------------ data
    def load_data(self):
        """Membaca train.csv dan test.csv dari data_dir."""
        train = pd.read_csv(f"{self.data_dir}/train.csv")
        test = pd.read_csv(f"{self.data_dir}/test.csv")
        return train, test

    def split(self, df):
        """Train-validation split stratified (proporsi kelas tetap sama)."""
        rng = np.random.default_rng(self.random_state)
        y = df[self.target_col].to_numpy()
        val_idx = []
        for cls in np.unique(y):
            idx = np.where(y == cls)[0]
            rng.shuffle(idx)
            val_idx.extend(idx[: int(round(len(idx) * self.val_size))])
        val_mask = np.zeros(len(df), dtype=bool)
        val_mask[val_idx] = True

        X = df.drop(columns=[self.target_col])
        return (
            X[~val_mask].reset_index(drop=True),
            X[val_mask].reset_index(drop=True),
            y[~val_mask],
            y[val_mask],
        )

    # ------------------------------------------------------- data cleaning
    def _clean(self, df):
        df = df.copy()
        if self.id_col in df.columns:
            df = df.drop(columns=[self.id_col])
        if self.target_col in df.columns:
            df = df.drop(columns=[self.target_col])
        # Nilai -1 pada kolom domain = data tidak tersedia -> jadikan NaN
        for c in self.sentinel_cols:
            if c in df.columns:
                df[c] = df[c].where(df[c] >= 0, np.nan)
        return df.astype(float)

    # ------------------------------------------------------------------- fit
    def fit(self, X):
        df = self._clean(X)

        # Data cleaning:  kolom yang punya missing value, hitung median dari train.
        # Median dipilih (bukan mean) karena banyak fitur sangat skewed (misal jumlah_hyperlink).
        self.missing_cols_ = [c for c in df.columns if df[c].isna().any()]
        self.medians_ = df.median().to_dict()
        df = self._impute(df)

        # Data transformation: log1p untuk fitur non-negatif yang sangat skewed
        skew = df.skew()
        self.log_cols_ = [
            c for c in df.columns
            if abs(skew[c]) > self.log_skew_threshold and df[c].min() >= 0 and df[c].nunique() > 2
        ]
        df = self._log(df)

        
        variances = df.var()
        cols = [c for c in df.columns if variances[c] > self.var_threshold]
        corr = df[cols].corr().abs().to_numpy()
        drop = set()
        for i in range(len(cols)):
            if cols[i] in drop:
                continue
            for j in range(i + 1, len(cols)):
                if cols[j] not in drop and corr[i, j] > self.corr_threshold:
                    drop.add(cols[j])
        self.selected_cols_ = [c for c in cols if c not in drop]
        df = df[self.selected_cols_]

        # Standarisasi
        if self.scale:
            self.means_ = df.mean()
            self.stds_ = df.std(ddof=0).replace(0, 1.0)
            df = (df - self.means_) / self.stds_

        if self.pca_components is not None:
            A = df.to_numpy()
            self.pca_mean_ = A.mean(axis=0)
            _, S, Vt = np.linalg.svd(A - self.pca_mean_, full_matrices=False)
            ratio = S**2 / np.sum(S**2)
            if isinstance(self.pca_components, float):
                k = int(np.searchsorted(np.cumsum(ratio), self.pca_components) + 1)
            else:
                k = int(self.pca_components)
            self.pca_components_ = Vt[:k]
            self.pca_explained_ratio_ = ratio[:k]

        self.fitted_ = True
        return self

    # ------------------------------------------------------------- transform
    def transform(self, X):
        if not self.fitted_:
            raise RuntimeError("Panggil fit() dengan data train terlebih dahulu.")
        df = self._clean(X)
        df = self._impute(df)
        df = self._log(df)
        df = df[self.selected_cols_]
        if self.scale:
            df = (df - self.means_) / self.stds_
        if self.pca_components_ is not None:
            Z = (df.to_numpy() - self.pca_mean_) @ self.pca_components_.T
            return pd.DataFrame(Z, columns=[f"PC{i+1}" for i in range(Z.shape[1])])
        return df.reset_index(drop=True)

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    # --------------------------------------------------------------- helpers
    def _impute(self, df):
        for c in self.missing_cols_:
            df[c + "_hilang"] = df[c].isna().astype(float)  # indikator missing
        return df.fillna(self.medians_)

    def _log(self, df):
        for c in self.log_cols_:
            df[c] = np.log1p(df[c].clip(lower=0))
        return df

    def summary(self):
        """Ringkasan hasil fit, berguna untuk laporan."""
        return {
            "kolom_missing": self.missing_cols_,
            "kolom_log1p": self.log_cols_,
            "jumlah_fitur_terpilih": len(self.selected_cols_),
            "pca_komponen": None if self.pca_components_ is None else len(self.pca_components_),
        }

    # ------------------------------------------------------------ save/load
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)