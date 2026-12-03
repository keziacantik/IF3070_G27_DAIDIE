import numpy as np
import pandas as pd


class OneHotEncoder:
    """One-hot encoding untuk kolom kategorikal (DataFrame -> DataFrame numerik).

    - Kategori dipelajari hanya dari data train (fit).
    - Nilai kosong dijadikan kategori tersendiri (missing_label), karena
      "tidak diketahui" bisa jadi informasi (hasil EDA: tipe_badan kosong ~11%).
    - Kategori yang tidak pernah muncul di train -> semua kolom indikatornya 0.
    - drop_first=True membuang satu kategori per kolom (menghindari dummy trap
      pada model linear yang memakai intercept).
    """

    def __init__(self, columns, missing_label="tidak_diketahui", drop_first=False):
        self.columns = list(columns)
        self.missing_label = missing_label
        self.drop_first = drop_first
        self.categories_ = {}
        self.fitted_ = False

    def _as_text(self, series):
        return series.fillna(self.missing_label).astype(str)

    def fit(self, df):
        for c in self.columns:
            cats = sorted(self._as_text(df[c]).unique())
            self.categories_[c] = cats[1:] if self.drop_first else cats
        self.fitted_ = True
        return self

    def transform(self, df):
        if not self.fitted_:
            raise RuntimeError("Panggil fit() dengan data train terlebih dahulu.")
        out = df.drop(columns=self.columns).copy()
        for c in self.columns:
            values = self._as_text(df[c])
            for cat in self.categories_[c]:
                out[f"{c}={cat}"] = (values == cat).astype(float).to_numpy()
        return out

    def fit_transform(self, df):
        return self.fit(df).transform(df)

    def feature_names(self):
        return [f"{c}={cat}" for c in self.columns for cat in self.categories_[c]]
